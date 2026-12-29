# torchrec.sparse —— 稀疏张量与 Jagged Tensor 体系

> 分析对象：`torchrec/sparse/`（仓库 `/data/ruiqinchen/torchrec`，版本 1.11.0a0，分支 `feat/learning`，commit `23ccabed`）。
> 本文所有行号均来自实际读取源码（`Read` / `Grep -n`）；凡标注【运行验证】的结论，均在本机用独立加载 `jagged_tensor.py` / `jagged_tensor_validator.py` 的方式实际执行过（环境：torch 2.9.1+cu128，无 `fbgemm_gpu`，无 GPU）。

---

## 1. 模块定位与设计目标

推荐系统的稀疏特征天然是**变长**的：一个 batch 内，特征 `f1` 的第 0 个样本可能有 3 个 ID，第 1 个样本可能一个都没有。若用 dense 张量表达，必须 padding 到最长长度，既浪费显存/算力，又会让 pooling 逻辑必须显式屏蔽 padding。`torchrec.sparse` 给出的答案是 **jagged（锯齿）张量**：把所有样本的 ID 拼成一条一维 `values`，再用 `lengths`（或等价的 `offsets`）描述每个"切片"有多长。

【源码确认】模块只有 3 个核心类，见 `torchrec/sparse/__init__.py:10-33` 的模块文档：`JaggedTensor`（可选带权重的锯齿张量）、`KeyedJaggedTensor`（第一维带 key 的锯齿张量）、`KeyedTensor`（按 key 索引的 dense 拼接张量）。

它们各自的定位是：

| 类 | 角色 | 典型位置 |
| --- | --- | --- |
| `JaggedTensor` (JT) | 单个特征的变长 ID 序列 | EBC 内部逐特征查表入参；序列 embedding 输出 |
| `KeyedJaggedTensor` (KJT) | 多特征 + batch 的变长 ID | 模型输入、input_dist / all2all 的通信载体 |
| `KeyedTensor` (KT) | pooling 后的 dense 输出 | EBC/EC 输出，喂给上层 MLP |

【设计推断】整套设计同时要满足四个互相牵制的约束，这也是代码里大量"看似绕"的写法的原因：

1. **TorchScript 可脚本化**：类与函数大量使用 `torch.jit.annotate`、`List[int]` 显式类型、`@torch.jit.unused` 标注非脚本路径（例如 `JaggedTensor.record_stream` 前的 `@torch.jit.unused`，`jagged_tensor.py:1337-1340`）。
2. **PT2 / torch.compile / torch.export 兼容**：`__init__` 只做属性赋值（`jagged_tensor.py:2255-2260` 注释明确说明），所有"会引发 device sync 或动态分支"的逻辑被拆到 `_maybe_compute_*` 辅助函数，并配合 `is_pt2_compiling()` / `is_non_strict_exporting()` / `pt2_guard_or_true()` 分流（`jagged_tensor.py:18-27`、`1450-1464`、`1841-1848`）。
3. **FX 可追踪**：关键函数用 `@torch.fx.wrap` 包起来（`_kjt_concat:604`、`_maybe_compute_kjt_to_jt_dict:1815`、`_kjt_empty_like_stride:1914` 等），元类 `JaggedTensorMeta` 继承 `ProxyableClassMeta`（`jagged_tensor.py:681-682`）使实例可被 proxy 化。
4. **热路径不做输入校验**：`JaggedTensor` 的 docstring 直接声明 "We will NOT do input validation as it's expensive"（`jagged_tensor.py:694-696`）。校验被下沉到独立的 `jagged_tensor_validator.py`，由调用方按需开启。

另一个贯穿全局的设计是 **Pipelineable / Multistreamable**：`torchrec/streamable.py:15-48` 定义了 `Multistreamable.record_stream(stream)` 与 `Pipelineable.to(device, non_blocking)` 两个抽象方法，JT/KJT/KT 全部实现（JT：`1298-1335`/`1337-1353`；KJT：`3366-3432`/`3351-3364`；KT：`4039-4058`/`4033-4037`）。训练流水线正是靠这两个方法把 batch 搬到 GPU、并把张量"登记"到正确的 CUDA stream 上（见 §6）。

---

## 2. 目录与文件组织

| 文件 | 行数 | 作用 |
| --- | --- | --- |
| `torchrec/sparse/__init__.py` | 35 | 仅 `from . import jagged_tensor`（`:35`），模块文档说明三大类 |
| `torchrec/sparse/jagged_tensor.py` | 4108 | JT / KJT / KT 的全部定义与算子，另有 regroup 系列函数与 pytree 注册 |
| `torchrec/sparse/jagged_tensor_validator.py` | 309 | KJT 输入校验（长度/偏移一致性、key 唯一性、权重形状、VBE 属性、特征值域） |
| `torchrec/sparse/tensor_dict.py` | 45 | `maybe_td_to_kjt`：`TensorDict` → KJT 的适配 |
| `torchrec/sparse/triton_batch_index_select.py` | 786 | 多特征表按行 gather 的 Triton 实现（前向 + 三种反向策略） |
| `torchrec/sparse/triton_jagged_to_padded_dense.py` | 253 | jagged → padded dense 及其反向 |
| `torchrec/sparse/triton_keyed_jagged_index_select.py` | 495 | fbgemm `keyed_jagged_index_select_dim1` 的 Triton 替代 |
| `torchrec/sparse/triton_pack_segments.py` | 231 | 变长段打包成 `[B, max_length, ...]` 及反向 |
| `torchrec/sparse/triton_permute_2d.py` | 312 | fbgemm `permute_2D_sparse_data` 的 Triton 替代（两套 kernel + 形状路由） |
| `torchrec/sparse/triton_permute_multi_embedding.py` | 405 | KeyedTensor regroup 的融合 Triton 实现（前向 + 沿 jump 链的反向） |
| `torchrec/sparse/triton_quantized_comm.py` | 393 | 通信量化编解码：fused 8bit rowwise / bf16 / mx4 |
| `torchrec/sparse/tests/`、`torchrec/sparse/test_utils/` | — | 单测与 benchmark（`keyed_jagged_tensor_benchmark.py`、`permute_2d_benchmark.py` 等） |

---

## 3. 核心数据结构

### 3.1 JaggedTensor

【源码确认】构造签名与字段（`jagged_tensor.py:716-734`）：

```python
def __init__(self, values, weights=None, lengths=None, offsets=None, reverse_indices=None):
    self._values = values
    self._weights = weights
    _assert_offsets_or_lengths_is_provided(offsets, lengths)   # :727
    ...
    self._lengths = lengths; self._offsets = offsets; self._reverse_indices = reverse_indices
```

不变量：

- `lengths` 与 `offsets` **至少给一个**（`:245-248` 的 `_assert_offsets_or_lengths_is_provided`），给出任一个即可推另一个（`lengths()`/`offsets()` 见 `:1182-1211`，实现为 `torch.diff(offsets)` 或 `fbgemm.asynchronous_complete_cumsum(lengths)`，见 `:186-214`）。
- `lengths` / `offsets` 必须是整数类型或空张量（`_assert_tensor_has_no_elements_or_has_integers`，`:1450-1464`）。【运行验证】传 `lengths=torch.tensor([1.0])` 抛 `AssertionError: lengths must be of integer type, but got torch.float32`。
- `weights` 若存在，逻辑上与 `values` 同形（docstring `:701-702`）；`weights()` 在为 `None` 时抛 `AssertionError`（`:217-219`），`weights_or_none()` 才是安全访问器（`:1289-1296`）。

**packed（去重存储）模式**是本版本的新增能力：`reverse_indices` 描述"逻辑行 → packed 存储行"的映射，此时 `_values` 存的是**去重后的 packed 值**（docstring `:699-709`）。语义边界：

- `values()` 在 packed 状态下**直接抛 ValueError**（`:1222-1236`）；`packed_values()`（`:1238-1242`）、`reverse_indices()`（`:1265-1270`）在非 packed 状态下抛 ValueError；`is_packed()`（`:1276-1278`）是判别式。
- `materialize()`（`:1244-1263`）用 `torch.index_select(self._values, 0, reverse_indices)` 还原"每个逻辑值一行"的普通 JT。注释里解释了两条 TorchScript 限制（早返回 + `with` + 自类构造会触发 exit transform 内部断言；构造器 schema 在类编译期无默认值），因此写成单出口、显式传全参。
- `copy_()` 拒绝 packed 与 materialized 互拷（`:885-890`）。【运行验证】`packed.copy_(materialized)` 抛 `ValueError: Cannot copy between packed and materialized JaggedTensors`；`pjt.values()` 抛 `ValueError: Packed JaggedTensor does not expose logical values directly; call materialize() first`；`materialize()` 对 `packed_values=[[1,1],[2,2]]`、`reverse_indices=[1,0,1]` 得到 `[[2,2],[1,1],[2,2]]`。

pytree 注册（`:1390-1447`）：普通 JT 展平为 4 个字段（`_JT_LEGACY_FIELDS`，`:51`），packed JT 展平为 5 个（`_JT_PACKED_FIELDS`，`:53`）；`_jt_flatten_spec` 对"legacy spec + packed 实例"的组合显式报错（`:1424-1436`），`_jt_unflatten` 对字段数非法报错（`:1412-1416`）。

构造与转换 API 一览（均已读源码）：

| API | 行号 | 说明 |
| --- | --- | --- |
| `empty` / `empty_like` | `:760-789` / `:808-871` | 空 JT；`empty_like(device=None)` 保持 dtype，`device!=None` 时按原形状在新 device 上分配 |
| `from_dense_lengths` | `:914-941` | 2D dense + lengths，用 `arange < lengths` 的 2D mask 抽取 |
| `from_dense` | `:943-995` | `List[Tensor]` → JT，lengths 由各段长度生成 |
| `to_dense` / `to_dense_weights` | `:997-1026` / `:1028-1060` | 按 offsets 切片回 list（会 `.item()` 同步） |
| `to_padded_dense` / `to_padded_dense_weights` | `:1062-1113` / `:1115-1171` | 调 `torch.ops.fbgemm.jagged_to_padded_dense`；`desired_length=None` 时取 `max(lengths)` |
| `to` / `record_stream` | `:1298-1335` / `:1337-1353` | Pipelineable 实现；`record_stream` 覆盖 values/weights/lengths/offsets/reverse_indices |
| `size_in_bytes` | `:741-758` | 逐张量 `element_size()*numel()` 累加 |

### 3.2 KeyedJaggedTensor

【源码确认】KJT 的"必填字段"被显式收敛为 6 个（`:2224-2233`）：

```python
_fields = ["_values", "_weights", "_lengths", "_offsets",
           "_stride_per_key_per_rank", "_inverse_indices"]
```

注释写明："This is the subset of fields on KJT which are required (all other fields can be derived from these fields, and are only cached)"。构造器（`:2235-2296`）除此之外还接受一批"为 TorchScript 暴露"的派生字段：`stride`、`stride_per_key`、`length_per_key`、`lengths_offset_per_key`、`offset_per_key`、`index_per_key`、`jt_dict`、`inverse_indices`。

数据布局（docstring `:2201-2222`）：

```
#              0       1        2  <-- dim_1 (batch)
# "Feature0"   [V0,V1] None    [V2]
# "Feature1"   [V3]    [V4]    [V5,V6,V7]
values  = [V0..V7]                 # 一维拼接
lengths = [2, 0, 1, 1, 1, 3]      # key-major：先 Feature0 的 3 个 batch，再 Feature1
offsets = [0, 2, 2, 3, 4, 5, 8]
offset_per_key = [0, 3, 8]        # 每个 key 在 values 中的起点 + 末尾哨兵
```

【运行验证】以该例构造（`values=[1..8]`、`lengths=[2,0,1,1,1,3]`、`weights` 同形）得到：`stride()=3`、`stride_per_key()=[3,3]`、`length_per_key()=[3,5]`、`offset_per_key()=[0,3,8]`、`lengths_offset_per_key()=[0,3,6]`、`variable_stride_per_key()=False`、`inverse_indices_or_none()=None`；`to_dict()` 得到 `f1: values=[1,2,3], lengths=[2,0,1], offsets=[0,2,2,3]`、`f2: values=[4..8], lengths=[1,1,3], offsets=[0,1,2,5]`；`split([1,1])` 得到两个单 key KJT；`kjt["f2"]` 得到对应 JT。

**VBE（Variable Batch Embeddings）**：`stride_per_key_per_rank` 是 2D `IntTensor`，形状 `[num_keys, world_size]`（`:2187-2191`）。`variable_stride_per_key()`（`:2801-2813`）默认以"该字段非 None"为判据，但允许外部把 `_variable_stride_per_key` 显式置 False（注释 `:2804-2806` 说明这通常发生在 stride_per_key_per_rank 是平凡值时）。`stride()` 的推导（`_maybe_compute_stride_kjt`，`:1476-1506`）在 VBE 情况下优先取 `inverse_indices` 的最后一维，否则 `stride_per_key_per_rank.sum(dim=1).max()`；非 VBE 时用 `(offsets.numel()-1)//len(keys)` 或 `lengths.numel()//len(keys)`，空 key 时为 0。

**`inverse_indices`**：类型是 `Tuple[List[str], torch.Tensor]`（`:2198-2199`），用于 VBE 场景下把去重后的 embedding 输出展开回每个样本。它**不是惰性计算**的字段——只能由构造器传入，`inverse_indices()` 在缺失时抛 `AssertionError`（`:238-242`、`:2815-2823`）。【运行验证】未设置时调用 `inverse_indices()` 抛 `AssertionError: This KJT doesn't have inverse indices.`

**惰性字段与缓存**（全部为"首次访问计算并写回"模式）：

| 访问器 | 缓存字段 | 计算函数 | 行号 |
| --- | --- | --- | --- |
| `lengths()` / `offsets()` | `_lengths` / `_offsets` | `_maybe_compute_lengths` / `_maybe_compute_offsets` | `:2655-2695` / `:199-214` |
| `stride()` | `_stride` | `_maybe_compute_stride_kjt` | `:2734-2751` / `:1476-1506` |
| `stride_per_key()` | `_stride_per_key` | `_maybe_compute_stride_per_key` | `:2753-2768` / `:2147-2166` |
| `length_per_key()` | `_length_per_key` | `_maybe_compute_length_per_key` | `:2842-2861` / `:1566-1616` |
| `offset_per_key()` | `_offset_per_key`（同时回填 `_length_per_key`） | `_maybe_compute_offset_per_key` | `:2872-2893` / `:1619-1684` |
| `lengths_offset_per_key()` | `_lengths_offset_per_key` | `_maybe_compute_lengths_offset_per_key` | `:2904-2925` / `:2131-2144` |
| `_key_indices()` / `index_per_key()` | `_index_per_key` | `_maybe_compute_index_per_key` | `:2834-2840` / `:1467-1473` |
| `to_dict()` | `_jt_dict` | `_maybe_compute_kjt_to_jt_dict` | `:3317-3349` / `:1815-1911` |
| `stride_per_key_per_rank()` | `_pt2_stride_per_key_per_rank`（仅 dynamo） | 内联 `.tolist()` + `pt2_checks_all_is_size` | `:2770-2795` |

> 说明：任务清单中提到的 `_lengths_offset_cumsum` 在本版本**不存在**（全仓 `Grep` 无匹配）；对应能力由 `_lengths_offset_per_key: Optional[List[int]]`（"每个 key 在 lengths 张量中的起始下标"，`:2131-2144`）承担，它是纯 Python list 的 `_cumsum`，不是 device 张量。

**缓存失效策略**是"构造新对象时显式置空"而非版本号：

- `split()`（`:2936-3098`）产出的子 KJT 显式传 `stride_per_key=None, length_per_key=..., lengths_offset_per_key=None, offset_per_key=None, index_per_key=None, jt_dict=None, inverse_indices=None`（`:3003-3009`、`:3050-3056`、`:3087-3093`）。
- `permute()`（`:3200-3216`）与 `flatten_lengths()`（`:3219-3238`）同样把 `jt_dict/offset_per_key/index_per_key/inverse_indices` 置 None。
- `unsync()`（`:2635-2644`）手动清掉 `_length_per_key`/`_offset_per_key`；`sync()`（`:2623-2633`）在非 dynamo 下强制算好这两个字段。
- `pin_memory()`（`:3458-3484`）显式 `jt_dict=None`；`copy_()`（`:2478-2530`）则把源 KJT 的 host 侧元数据整体拷过来（`:2492-2500`）。
- 【源码确认】+【待验证】`to()`（`:3366-3432`）在搬迁 device 时**沿用了 `self._jt_dict`**（`:3394`、`:3430`）。若调用方先 `to_dict()` 再 `to(cuda)`，缓存字典里的 JT 仍是旧 device 上的视图。仓库内未见显式防护，建议二次开发时注意（见 §12）。

### 3.3 KeyedTensor

【源码确认】`KeyedTensor` 表达"按 key 索引的 dense 拼接张量"（`:3805-3852`）：`keys` + `length_per_key` + `values` + `key_dim`（默认 1，即 batch 在 dim 0）。`values` 形状 `[B, sum(length_per_key)]`，`kt[key]` 用 `narrow` 取出对应列段（`:3971-3979`），`to_dict()` 用 `split(lengths, dim=key_dim)` 还原字典（`:3981-3989`）。【运行验证】`from_tensor_list(["a","b"], [ones(2,3), ones(2,2)])` 得到 `length_per_key=[3,2]`、`offset_per_key=[0,3,5]`、`values.shape=(2,5)`、`kt["b"].shape=(2,2)`。

`regroup` 是 KT 最重要的算子（`:3991-4009`）：

```python
if _all_keys_used_once(keyed_tensors, groups) is True:
    return _fbgemm_permute_pooled_embs(keyed_tensors, groups)   # 快路径
else:
    return _regroup_keyed_tensors(keyed_tensors, groups)         # 慢路径
```

`_all_keys_used_once`（`:281-294`）判断"groups 里的 key 恰好不重不漏地覆盖所有 KT 的 key"（用 dict 代替 set，因为 jit.script 不支持 set；`:291-293`）。【运行验证】`groups=[["a","b"]]` 与 `groups=[["a"],["b"]]` 都返回 True；一旦出现重复或缺失就走 `_regroup_keyed_tensors`（`:251-278`，基于 `to_dict()` + 一次 `torch.cat` + `split`）。

另有两条与 fbgemm 新算子对接的入口：`permute_multi_embedding()`（`:297-312`，`fbgemm.kt_regroup_arguments` + `fbgemm.permute_multi_embedding`）与 `regroup_kts()`（`:315-325`，`fbgemm.regroup_keyed_tensor`）。`torchrec::triton_permute_multi_embedding` 消费的正是同一套 `[P, 6]` permute 描述，其 CPU 侧生成逻辑在 `_kt_regroup_arguments`（`:404-485`）：

```
permute 行 = [input_tensor_idx, output_tensor_idx, input_start, output_start, length, jump]
```

其中 `jump` 字段编码"同一 key 被多次使用时，下一条 permute 的下标"：正数表示跳转起点、负数表示已在跳转链中、`-total_permutes` 表示链尾（`:444-459`）。这正是 Triton 反向 kernel 能无原子操作累加重复 key 梯度的基础（见 §9）。

### 3.4 类关系图

```mermaid
classDiagram
    class Multistreamable {
        <<abstract>>
        +record_stream(stream)
    }
    class Pipelineable {
        <<abstract>>
        +to(device, non_blocking)
    }
    Multistreamable <|-- Pipelineable
    Pipelineable <|-- JaggedTensor
    Pipelineable <|-- KeyedJaggedTensor
    Pipelineable <|-- KeyedTensor
    JaggedTensorMeta <|.. JaggedTensor : metaclass
    JaggedTensorMeta <|.. KeyedJaggedTensor : metaclass
    JaggedTensorMeta <|.. KeyedTensor : metaclass

    class JaggedTensor {
        -_values, _weights, _lengths, _offsets, _reverse_indices
        +values() / packed_values() / materialize()
        +lengths() / offsets() / weights()
        +to_dense() / to_padded_dense()
        +to() / record_stream()
    }
    class KeyedJaggedTensor {
        -_keys, _values, _weights, _lengths, _offsets
        -_stride, _stride_per_key, _stride_per_key_per_rank
        -_length_per_key, _offset_per_key, _lengths_offset_per_key
        -_index_per_key, _jt_dict, _inverse_indices
        +split() / permute() / flatten_lengths()
        +to_dict() / __getitem__()
        +dist_labels() / dist_splits() / dist_tensors() / dist_init()
        +sync() / unsync() / clear_storage()
    }
    class KeyedTensor {
        -_keys, _length_per_key, _values, _key_dim
        +regroup() / regroup_as_dict() / to_dict()
    }
    KeyedJaggedTensor ..> JaggedTensor : to_dict / __getitem__ 产出
    JaggedTensor ..> KeyedJaggedTensor : from_jt_dict 聚合
    KeyedTensor ..> KeyedJaggedTensor : EBC 输出对应其输入
```

---

## 4. 核心函数与关键实现

### 4.1 惰性推导家族 `_maybe_compute_*`

`_maybe_compute_length_per_key`（`:1566-1616`）是理解 KJT 成本模型的关键：

```python
if length_per_key is not None:            # :1576 命中缓存直接返回
    return length_per_key
if len(keys) and values is not None and values.is_meta and not is_non_strict_exporting():
    ...                                   # :1579-1588 meta device 造 dummy 值
elif len(keys) and lengths is not None:
    _length = _length_per_key_from_stride_per_key(lengths, stride_per_key) \
        if variable_stride_per_key else \
        _safe_tolist(torch.sum(pt2_check_size_nonzero(lengths.view(len(keys), stride)), dim=1)) \
        if pt2_guard_or_true(lengths.numel() != 0) else [0] * len(keys)     # :1590-1603
elif len(keys) and offsets is not None and len(offsets) > 0:
    ...                                   # :1604-1609 走 torch.diff(offsets)
```

要点：非 VBE 时把 `lengths` reshape 成 `[num_keys, stride]` 再按行求和，一次 kernel 拿到所有 key 的长度；**结果必须落回 Python list**（后续 `split`/`to_dict` 都要 Python 整数），因此这里必然产生一次 device→host 同步——这正是 `TORCHREC_KJT_SPLIT_WHOLE_FAST_PATH`（`:55-67`）与 `_safe_tolist`（`:128-173`）要优化的地方。

VBE 路径 `_length_per_key_from_stride_per_key`（`:1535-1563`）在两种实现间切换：fbgemm `segment_sum_csr` vs `torch.split + torch.sum + cat`，判据是 `_use_segment_sum_csr`（`:1509-1532`）——一个由二次回归拟合出来的经验阈值：

```python
elements_per_segment = sum(stride_per_key) / len(stride_per_key)
segment_threshold = 1.39771 + 0.0000312222 * eps + 1.63949e-10 * eps**2
return len(stride_per_key) >= segment_threshold
```

【源码确认】+【运行验证】该函数对 `len(stride_per_key)=2, eps=2` 返回 True，因此 VBE KJT 的 `length_per_key()` 会走 `fbgemm.segment_sum_csr`；本机无 fbgemm 时该路径直接抛 `AttributeError: '_OpNamespace' 'fbgemm' object has no attribute 'asynchronous_complete_cumsum'`，说明 `_to_offsets`（`:186-187`）是硬依赖。

### 4.2 `split`：按 key 切分

`split(segments)`（`:2936-3098`）是 input_dist 的入口操作。三条分支：

- `segment == len(self._keys)`：直接 `append(self)`，零拷贝（`:2972-2974`）。
- `segment == 0`：构造全空 KJT，values/weights/lengths/offsets 都是空张量（`:2975-3011`）。
- 其他：用 `offset_per_key` 切 `values`/`weights`，用 `lengths_offset_per_key` 切 `lengths`（`:3012-3095`）。非导出路径带 `pt2_checks_tensor_slice` 断言（`:3060-3067`），non-strict export 路径改用 `torch.narrow` + 一串 `torch._check`（`:3015-3058`）。

另有环境变量快路径（`:2946-2954`）：单段覆盖全部 key 时直接返回 `[self]`，避免触发 `length_per_key()` 的 device sync，默认关闭。

### 4.3 `permute`：按 key 重排

`permute(indices, indices_tensor=None)`（`:3100-3217`）三条实现路径：

1. **VBE**：用 `_permute_tensor_by_segments`（`:552-601`）分别对 lengths（段大小=stride_per_key）和 values（段大小=length_per_key）做段级 permute。CUDA 且 weights 为 `None` 或 1D float32 时走 `fbgemm.keyed_jagged_index_select_dim1`，否则退回 `fbgemm.permute_1D_sparse_data`（`:575-601`，docstring 明确说明非 float / 多维 weights 不支持）。
2. **dynamo 编译中**：`fbgemm.permute_2D_sparse_data_input1D`（`:3174-3186`）。
3. **常规**：`fbgemm.permute_2D_sparse_data`（`:3187-3198`，`lengths.view(len(keys), -1)`）。

输出 KJT 保留 `permuted_length_per_key`（若 key 非空）、`permuted_stride_per_key`、`permuted_stride_per_key_per_rank`，其余缓存置空（`:3200-3216`）。`use_known_output_size` 由 `_use_known_kjt_output_size`（`:535-549`）决定（默认仅 TPU 开启，justknob `ai_infra/apf:torchrec_kjt_known_output_size`），用于避免为求输出长度而同步。

### 4.4 `to_dict` / `_maybe_compute_kjt_to_jt_dict`

`to_dict(compute_offsets=True)`（`:3317-3349`）会：① 对 non-strict export 打 warning（`:3328-3331`）；② 容忍 `length_per_key` 是 Tensor 的"错误用法"（`:3333-3335`）；③ 把结果缓存进 `self._jt_dict`（`:3348`）。【运行验证】连续两次 `to_dict()` 返回同一 dict 对象（`is` 为 True）。

`_maybe_compute_kjt_to_jt_dict`（`:1815-1911`）的实现要点：

- `length_per_key` 为空直接返回 `{}`（`:1828-1829`）；`jt_dict` 非 None 直接返回（`:1831-1832`）——这就是缓存命中。
- TPU 上会把 `values`/`weights` 截断到 `sum(length_per_key)`（`:1835-1840`）。
- PT2 编译期插入 `torch._check` 断言拼接总长等于 values 长度（`:1841-1848`）。
- VBE 分支：`torch.split(lengths, stride_per_key)` 后逐段 cumsum；非 scripting/PT2/export、key>1 且 device 为 cuda/cpu 时改用 `_vbe_split_offsets`（`:1786-1812`）——把每段 lengths 与 `-length_per_key[i]` 交错拼接后做**一次** `asynchronous_complete_cumsum`，再用 `offsets[:-1].split([s+1 ...])` 切回，等价于逐 key complete cumsum 但少 N-1 次 kernel launch。
- 非 VBE 分支：`lengths.view(len(keys), stride)` + `_batched_lengths_to_offsets`（`:190-196`，`torch.jit.script_if_tracing`）批量生成每 key 的 offsets。
- 空 lengths 分支：每 key 发一个空 lengths 与 `[0]` offsets（`:1882-1892`）。

### 4.5 分布式协议：`dist_labels` / `dist_splits` / `dist_tensors` / `dist_init`

这四个方法构成 KJT 在 all2all 中的"序列化/反序列化"契约：

- `dist_labels()`（`:3486-3492`）：`["lengths", "values"]`，VBE 追加 `"strides"`，有权重追加 `"weights"`。
- `dist_splits(key_splits)`（`:3494-3502`）：返回每个张量按 rank 的切分长度 `[batch_size_per_split, length_per_split, (key_splits), (length_per_split)]`。
- `dist_tensors()`（`:3526-3533`）：实际发出的张量列表，顺序与 labels 对应；strides 用 `_pin_and_move` 搬到 device。
- `dist_init(keys, tensors, variable_stride_per_key, num_workers, recat, stride_per_rank, stagger=1)`（`:3535-3682`）：接收端重建 KJT。

【运行验证】对 `keys=["f","g"], values=[1,2,3], lengths=[1,1,0,1]`：`dist_labels() == ['lengths','values']`、`dist_tensors() == [tensor([1,1,0,1]), tensor([1,2,3])]`、`dist_splits([1,1]) == [[2,2],[2,1]]`。

`dist_init` 的两条分支：

- **VBE**（`:3556-3620`）：`stride_per_rank_per_key.view(num_workers, len(keys)).T.cpu()` 得到 `[num_keys, world_size]`；`strides_cumsum` 刻意留在 device 上（注释 `:3562-3564` 说明避免 D2H 同步）；用 `cumsum_lengths[strides_cumsum[1:]] - cumsum_lengths[strides_cumsum[:-1]]` 一次算出每 key 长度（TPU 走 `segment_sum_csr`）；随后用 `recat` 对 lengths/values/weights 做段级重排（`:3581-3601`）；`stagger > 1` 时按 `arange(num_workers).view(stagger,-1).T.reshape(-1)` 重排列（`:3608-3610`）。
- **非 VBE**（`:3621-3682`）：`single_batch_per_rank` 时用 `permute_2D_sparse_data`（`lengths.view(-1, stride)`），否则用 `permute_1D_sparse_data`；最终 `stride=sum(stride_per_rank)`。

调用方在 `torchrec/distributed/dist_data.py:1104-1112`（`KJTAllToAllTensorsAwaitable._wait_impl`），且注释说明 `dist_init` 内部的 `sync()` 已经阻塞过当前 stream，因此可以安全丢弃接收缓冲（`dist_data.py:1114-1119`）。

### 4.6 设备同步的两条"安全"路径

`_safe_tolist`（`:128-173`）与 `_cuda_to_cpu_safe`（`:85-125`）解决的是 AMD/HIP 上的死锁问题：普通 `.tolist()` / `.cpu()` 走 `memcpy_and_sync`，在 HIP 上会同步**所有** stream（包括对端 NCCL stream），跨 PG 互等时表现为循环死锁（docstring `:87-106`）。替代方案是 `copy_(non_blocking=True)` + 仅同步当前 stream；killswitch 为 justknob `pytorch/torchrec:killswitch_safe_tolist`（`:168-170`），`TORCHREC_PINNED_SAFE_TOLIST=1` 选择 pinned 目标缓冲（`:113`）。TorchScript 调用方与 PT2 编译期直接回退到 `.tolist()`（`:153-154`、`:168-171`）。

`_pin_and_move`（`:70-82`）：CPU→CUDA 时先 `pin_memory()` 再 `to(non_blocking=True)`；PT2 编译期退化为普通 `to()`（FakeTensor 不支持 pin_memory）。

### 4.7 `_kjt_concat` 的合并规则

`KeyedJaggedTensor.concat` → `_kjt_concat`（`:604-678`）：

- 空列表抛 `ValueError("Can't concat empty KJT list")`（`:608-609`）。【运行验证】确认。
- 加权/不加权混用抛 `ValueError("Can't merge weighted KJT with unweighted KJT")`（`:631-633`）。【运行验证】确认。
- `variable_stride_per_key` 必须全一致（`:624-628`，`assert`）；非 VBE 时 `stride` 必须一致（`:651`，`assert "strides must be consistent for all KJTs"`）；`inverse_indices` 必须全有或全无（`:652-661`）。
- 任一输入缺 `_length_per_key` 就整体放弃缓存（`has_length_per_key=False`，`:634-640`），避免半吊子缓存。
【运行验证】`concat([k1, k1])` 得到 `keys=['f','f']`、`values=[1,2,1,2]`、`lengths=[1,1,1,1]`、`stride=2`、`length_per_key=[2,2]`。

### 4.8 其它值得注意的实现

- `clear_storage()`（`:3504-3524`）：`untyped_storage().resize_(0)` 提前释放 GPU HBM，Python 对象仍存活；返回释放字节数。
- `size_in_bytes()`（`:2298-2317`）：统计 values/weights/lengths/offsets/stride_per_key_per_rank。
- `__str__`（`:3434-3456`）：空 key 或既无 lengths 又无 offsets 时返回 `"KeyedJaggedTensor()"`；否则按 key 逐段打印（依赖 `stride_per_key()` 的前缀和）。
- `_kjt_flatten/_kjt_unflatten`（`:3685-3739`）：pytree 展平为 6 个张量 + context=keys；`inverse_indices` 的 key 列表在 unflatten 时用 `context`（即 KJT keys）重建（`:3738`）。【运行验证】`flatten` 得到 6 个字段（`values`, `None`, `lengths`, `None`, `None`, `None`），`unflatten` 还原出等价的 KJT；`flatten_kjt_list([k,k])` 得到 12 个张量，`unflatten_kjt_list` 还原 2 个 KJT。
- `_kt_flatten_spec`（`:4088-4097`）：export 场景下用 `permute_multi_embedding` 重新对齐 key 顺序，并打 warning 说明 KT 的 key 顺序可能与 spec 不一致、会影响性能。

---

## 5. 内部调用关系与惰性计算机制

```mermaid
flowchart TD
    A["构造 KJT(keys, values, lengths/offsets, ...)"] --> B["_fields: 6 个必填字段"]
    B --> C1["lengths()"]
    B --> C2["offsets()"]
    B --> C3["stride()"]
    B --> C4["stride_per_key()"]
    C1 --> D1["_maybe_compute_lengths<br/>torch.diff(offsets)"]
    C2 --> D2["_maybe_compute_offsets<br/>fbgemm.asynchronous_complete_cumsum"]
    C3 --> D3["_maybe_compute_stride_kjt<br/>VBE: spkpr.sum(1).max() / inverse_indices.shape[-1]"]
    C4 --> D4["_maybe_compute_stride_per_key<br/>spkpr.sum(dim=1).tolist() 或 [stride]*len(keys)"]
    D3 --> E["length_per_key()"]
    D4 --> E
    E --> E1["_maybe_compute_length_per_key"]
    E1 --> E2["VBE: _length_per_key_from_stride_per_key<br/>segment_sum_csr vs split+sum (经验阈值)"]
    E1 --> E3["非 VBE: lengths.view(K, stride).sum(1) + _safe_tolist"]
    E --> F["offset_per_key() = _cumsum(length_per_key)"]
    F --> G["split() / __getitem__()"]
    E --> H["to_dict()"]
    H --> H1["_maybe_compute_kjt_to_jt_dict<br/>VBE: _vbe_split_offsets 单次 cumsum"]
    H1 --> I["缓存 self._jt_dict"]
    G --> J["新 KJT: 派生缓存全部置 None"]
    K["permute()"] --> L["_permute_tensor_by_segments<br/>keyed_jagged_index_select_dim1 / permute_1D_sparse_data"]
    K --> M["fbgemm.permute_2D_sparse_data(_input1D)"]
    N["dist_init()"] --> L
    N --> M
```

缓存失效的三条铁律（【源码确认】）：

1. **只写回、不回滚**：所有 `*_or_none()` 访问器都只读不写（`lengths_or_none:2667-2674`、`offsets_or_none:2688-2695`、`length_per_key_or_none:2863-2870`、`offset_per_key_or_none:2895-2902`），因此"是否已计算"是可观测的；`unsync()` 是唯一的显式失效入口（`:2635-2644`）。
2. **派生对象重新计算**：`split`/`permute`/`flatten_lengths` 产出的新 KJT 一律把 `jt_dict/index_per_key/offset_per_key/lengths_offset_per_key` 置 None（见 §3.2）。
3. **host 元数据随 `copy_` 迁移**：pipeline 复用同一 batch 对象时，`copy_`（`:2492-2500`）直接接管源对象的 `_length_per_key` 等缓存，避免重复同步。

---

## 6. 与其他模块的交互

**谁产生 KJT**

- 数据集：`torchrec/datasets/criteo.py:968` 直接 `KeyedJaggedTensor(...)` 构造稀疏特征；`torchrec/datasets/utils.py`、`torchrec/datasets/random.py` 亦依赖 KJT。
- 对象池：`torchrec/modules/keyed_jagged_tensor_pool.py:69` 用 `KeyedJaggedTensor.from_lengths_sync(...)` 从 id 张量构造 KJT（`:39` 返回类型标注、`:77` 的 `ObjectPool[KeyedJaggedTensor]`）。
- `TensorDict` 适配：`torchrec/sparse/tensor_dict.py:17-45` 的 `maybe_td_to_kjt` 在非 scripting 下把 `TensorDict` 逐 key 取 `_values`/`_lengths`（缺 lengths 时 `torch.diff(_offsets)`）拼成 KJT；scripting 下断言输入已是 KJT（`:20-22`）。
- 反向聚合：`ComputeJTDictToKJT`（`:1756-1783`）→ `KeyedJaggedTensor.from_jt_dict`（`:2532-2621`，自动 `sync()`）。

**谁消费 KJT**

- `EmbeddingBagCollection.forward`：`torchrec/modules/embedding_modules.py:256-295`——`maybe_td_to_kjt` → `features.to_dict()`（`:278`）→ 逐特征 `embedding_bag(values, offsets, per_sample_weights)`（`:282-286`）→ 组装 `KeyedTensor`（`:288-295`）。注意它还会用 `inverse_indices_or_none()` 做 VBE 展开（`:273-276`）。
- 分布式：`torchrec/distributed/dist_data.py:883` 的 `KJTAllToAllTensorsAwaitable` 用 `dist_tensors/dist_splits/dist_labels` 发起 all2all，并在 `_wait_impl` 里 `type(self._input).dist_init(...)`（`:1104-1112`）；`KJTOneToAll` 等用 `kjt.split(self._splits)`（`dist_data.py:1558`）。
- 训练流水线：`torchrec/distributed/train_pipeline/utils.py:178-205` 的 `_to_device` 断言 batch 是 `torch.Tensor` 或 `Pipelineable`，然后调 `batch.to(device, non_blocking)`；`postproc.py:279-295` 的 `recursive_record_stream` 递归调用 `record_stream`；`pec_train_pipeline.py:297` 直接 `kjt.record_stream(main_stream)`。这正是 KJT 实现 `to`/`record_stream` 的原因——**KJT 是流水线里被跨 stream 搬来搬去的一等公民**。
- 通信算子：`torchrec/distributed/comm_ops.py:45-70` 的 `_permute_2D_sparse_data` 在 `get_use_triton_permute_2d()` 打开且 `should_use_triton(...)` 命中时，把 all2all-sequence 的三处 permute（`comm_ops.py:1273`、`2403`、`2662`）路由到 `torchrec.sparse.triton_permute_2d`。开关默认关闭（`comm_ops.py:85` `USE_TRITON_PERMUTE_2D = False`），通过 `set_use_triton_permute_2d`（`:114-123`）打开。
- 序列 embedding 输出：`torchrec/modules/utils.py:410-459` 的 `construct_packed_jagged_tensors` 用 `JaggedTensor.from_packed_values`（`utils.py:452`）产出 packed JT；它拒绝列切分（重复 embedding name，`:426-429`）且强制要求 `reverse_indices`（`:430-431`）。

---

## 7. 端到端数据流

```mermaid
sequenceDiagram
    participant DS as Dataset / KJT Pool
    participant KJT as KeyedJaggedTensor
    participant PL as TrainPipeline
    participant ID as input_dist (dist_data)
    participant EBC as EmbeddingBagCollection
    participant KT as KeyedTensor

    DS->>KJT: 构造(keys, values, lengths)
    KJT->>KJT: sync() 预计算 length/offset_per_key
    PL->>KJT: to(device, non_blocking=True)  (Pipelineable)
    PL->>KJT: record_stream(stream)          (Multistreamable)
    PL->>ID: kjt.split(splits) / kjt.permute(indices)
    ID->>KJT: dist_labels / dist_splits / dist_tensors
    ID->>ID: all_to_all_single(lengths, values, [strides], [weights])
    ID->>KJT: dist_init(keys, tensors, vbe, num_workers, recat, stride_per_rank, stagger)
    KJT->>KJT: _permute_tensor_by_segments(recat) + sync()
    ID->>EBC: 重建后的 KJT
    EBC->>KJT: to_dict() -> {feature: JaggedTensor}
    EBC->>EBC: embedding_bag(jt.values(), jt.offsets(), jt.weights())
    EBC->>KT: KeyedTensor(keys, values, length_per_key)
    KT->>KT: regroup(kts, groups) -> _all_keys_used_once ? fbgemm permute_pooled_embs : 慢路径
    KT-->>PL: to(device) / record_stream
```

---

## 8. 异常处理与边界条件

### 8.1 构造期

| 条件 | 行为 | 位置 |
| --- | --- | --- |
| JT 既无 lengths 也无 offsets | `AssertionError("Must provide lengths or offsets")` | `:245-248`，调用点 `:727` |
| KJT 既无 lengths 也无 offsets | **不报错**；`stride()` 返回 0，`lengths_or_none()` 为 None | 【运行验证】`KeyedJaggedTensor(keys=["f"], values=tensor([1]))` 构造成功 |
| lengths/offsets 非整数 dtype | `AssertionError("... must be of integer type, but got ...")` | `:1450-1464`；【运行验证】float32 lengths 触发 |
| dynamo 下 `stride_per_key_per_rank` 传 list | `assert not isinstance(..., list)` | `:2267-2270` |
| KJT 校验在 scripting 下被跳过 | `if not torch.jit.is_scripting():` | `:2293-2296` |

### 8.2 访问期

- `weights()` / `stride_per_key()` / `lengths_offset_per_key()` / `inverse_indices()` 在字段缺失时抛 `AssertionError`（`:217-242`；KJT 侧 `:2723`、`:2768`、`:2925`、`:2823`）。【运行验证】未加权 KJT 调 `weights()` → `AssertionError: This (Keyed)JaggedTensor doesn't have weights.`
- packed JT：`values()` 抛 ValueError（`:1231-1235`），`packed_values()`/`reverse_indices()` 在 materialized 上抛 ValueError（`:1240-1241`、`:1268-1269`），`copy_` 跨态抛 ValueError（`:885-890`）。均已【运行验证】。
- `_values_string` 对 >2 维 values 抛 `ValueError("the values dimension is larger than 2, we don't support printing")`（`:497-500`）。

### 8.3 操作期

- `split`：空段产出全空 KJT（`:2975-3011`）；【运行验证】`KeyedJaggedTensor.empty().split([0])` 返回一个 key 为空的 KJT。
- `permute`：non-strict export 下插入 `torch._check(permuted_length_per_key_sum >= 0 / != -1 / != 0)`（`:3140-3143`）。
- `_kjt_concat`：见 §4.7。
- `to_dict`：non-strict export 下 `logger.warning("... extremely slow and not recommended!")`（`:3328-3331`）。
- pytree：`_jt_unflatten` 字段数非法 ValueError（`:1412-1416`）；`_kjt_unflatten` 字段过多 ValueError（`:3727-3730`）；`_jt_flatten_spec` 对 legacy spec + packed 实例 ValueError（`:1424-1436`）。

### 8.4 `jagged_tensor_validator.py` 校验规则

【源码确认】`validate_keyed_jagged_tensor(kjt, configs=None)`（`jagged_tensor_validator.py:20-44`）依次执行：lengths/offsets → keys → weights，可选特征值域；**硬错误抛 `ValueError`，软错误（值域、VBE 属性）只 warning 并返回 False**。

| 规则 | 位置 | 备注 |
| --- | --- | --- |
| lengths 与 offsets 不能同时为空 | `:63-66` | |
| 二者同时存在时：`lengths.numel() == offsets.numel()-1` 且 `lengths == diff(offsets)` | `:76-90` | |
| `sum(lengths) == values.numel()`（TPU 放宽为 `>`） | `:93-112` | TPU 分支 `:104-108` |
| `offsets` 非空、首元素为 0、末元素等于 `values.numel()` | `:115-135` | |
| keys 必须唯一 | `:153-154` | |
| `keys` 为空但 lengths 非空 → 报错 | `:164-165` | |
| 非 VBE：`lengths_size % len(keys) == 0` | `:168-172` | VBE 走 `_validate_vbe_properties`（`:196-266`），只 warning：非 None、2D、`size(0)==num_features`、`size(1)==1`（input_dist 之前）、总和等于 lengths 数 |
| `weights.numel() == values.numel()` | `:178-193` | |
| 特征值域：`min>=0` 且 `max < config.num_embeddings` | `:269-309` | 空 lengths 提前返回 True（`:291-293`）；`kjt.keys() & feature_to_range_map.keys()` 为空时 info + True（`:283-287`） |

【运行验证】全部规则实测：合法 KJT 返回 True；无 lengths/offsets → `ValueError: lengths and offsets cannot be both empty in KeyedJaggedTensor`；长度和不等 → `ValueError: Sum of lengths must equal the number of values, but got 3 and 2`；重复 key → `ValueError: keys must be unique`；lengths 数不能被 key 数整除 → `ValueError: lengths size must be divisible by keys size, but got 3 and 2`；权重长度不符 → `ValueError: weights size must equal to values size, but got 1 and 2`；值域越界（`num_embeddings=2`，值 1..3）→ 返回 False 并打 warning。

### 8.5 Triton 内核的入参校验

每个 Triton 文件都有独立的 `_validate_inputs`，统一抛 `ValueError`（而不是 assert），且都要求 CUDA + contiguous：

- `triton_batch_index_select.py:510-532`：rows/columns 长度一致、CUDA 同 device、contiguous、`inputs.numel()` 与 `rows*columns` 匹配、`indices.numel() == batch_size*len(columns)`、行列数必须为正。
- `triton_jagged_to_padded_dense.py:84-104`：values 至少 1 维、offsets 1D、dtype 限 fp16/bf16/fp32 与 int32/int64、offsets 非空、`max_length >= 0`。
- `triton_pack_segments.py:87-103`、`triton_keyed_jagged_index_select.py:158-189`（后者还检查 `offsets.numel() == lengths.numel()+1`、`input_batch_size` 整除 lengths、weights 1D 且与 values 等长）。
- `triton_permute_multi_embedding.py:194-221`：values 至少一个、CUDA、2D、device/dtype/batch 一致、`permutes.shape[1]==6`、`in_shapes`/`out_shapes` 元素数对齐。
- `triton_quantized_comm.py:130-167`：量化输入必须 fp32 + CUDA + contiguous + 行宽 ≤ 4096；反量化输入必须 uint8 且行宽 ≥8 且是 4 的倍数；mx4 的 `group_size` 必须等于 32（`:165-167`）。

---

## 9. 性能优化手段与设计取舍

### 9.1 Python 层

1. **惰性 + 缓存**：所有派生量"用到才算、算完就存"（§3.2 表），避免在构造路径上做无谓的 device sync。
2. **减少同步**：`_safe_tolist` 只同步当前 stream（`:128-173`）；`_vbe_split_offsets` 把 N 次 cumsum 压成 1 次（`:1786-1812`）；`use_known_output_size` 用调用方已知的输出长度换取零同步（`:535-549`、`:3153-3173`）；`TORCHREC_KJT_SPLIT_WHOLE_FAST_PATH` 让"整段 split"零成本（`:55-67`）。
3. **Pinned H2D**：`_pin_and_move`（`:70-82`）用于 CPU 侧元数据张量（stride、permute 索引等）上卡。
4. **算子选择经验阈值**：`segment_sum_csr` vs `split+sum`（`:1509-1532`）、`keyed_jagged_index_select_dim1` vs `permute_1D_sparse_data`（`:552-601`）、`permute_2D_sparse_data` vs `permute_1D_sparse_data`（`:3649-3674`，依据 `single_batch_per_rank`）。
5. **早释放显存**：`clear_storage()`（`:3504-3524`）。
6. **零拷贝快路径**：`split` 的整段分支（`:2972-2974`）、`regroup` 的 `_all_keys_used_once` 快路径（`:4005-4009`）。

### 9.2 Triton 内核总览

| 文件 / custom op | 输入 → 输出 | 解决什么问题 | grid / block 要点 |
| --- | --- | --- | --- |
| `triton_batch_index_select.py`<br/>`torchrec::triton_batch_index_select_dim0`（`:687-705`） | 扁平拼接的多特征表 `inputs` + `indices[num_features, batch_size]` → `output[batch_size, sum(columns)]` | 把"逐特征 `index_select` + 拼接"融成一个 kernel；反向避免原子冲突 | grid=(`num_features * cdiv(B, BLOCK_BATCH)`, `cdiv(max_cols, BLOCK_COLUMNS)`)（`:562-565`）；按列数 2 的幂分桶（`:352-366`），每桶独立 launch 参数（`:330-337`）；元数据 `lru_cache(32)`（`:340-385`） |
| `triton_jagged_to_padded_dense.py`<br/>`torchrec::triton_jagged_to_padded_dense`（`:170-184`） | `values[N, *cell]` + `offsets[B+1]` → `[B, max_length, *cell]` | jagged→padded 的带宽型拷贝，替代 fbgemm | grid=(`B`, `cdiv(max_length*cell_size, 1024)`)（`:121-123`）；用 `other=padding_value` 一次性完成填充（`:43-48`）；反向对称（`:56-81`） |
| `triton_pack_segments.py`<br/>`torchrec::triton_pack_segments`（`:164-174`） | `input[total, *cell]` + `lengths[B]` → `[B, max_length, *cell]` | 变长段打包（padding 由 kernel 填 0） | 一维 grid 覆盖输出元素（`:119`）；由 `offsets // cell_size`、`// max_length` 反解 batch/position（`:36-39`）；反向解包（`:53-84`） |
| `triton_keyed_jagged_index_select.py`<br/>`torchrec::triton_keyed_jagged_index_select_dim1`（`:301-327`） | `values/lengths/offsets/indices(/weights)` → `(values, lengths, weights)` | VBE permute 的核心算子（`_permute_tensor_by_segments` CUDA 分支） | 元数据 kernel 单 program 做前缀扫描，段数 ≤4096 时融合（`:192-224`），否则回退 torch（`:226-248`）；主 kernel 一维 grid + 对 `selected_block_offsets` 二分查找，使每个 program 的工作量恒为 `BLOCK_SIZE=4096`（`:72-105`）；反向无原子操作（`:108-155`） |
| `triton_permute_2d.py`<br/>`triton_permute_2d_sparse_data`（`:200-312`，非 custom op） | `permute` + `lengths[T,B]` + `values(/weights)` → `(permuted_lengths, values, weights)` | fbgemm `permute_2D_sparse_data` 在"段极多"和"key 间长度严重倾斜"两种形态下劣化 | 两套 kernel：per-segment（`:79-118`，`n_out >= n_seg*128` 时用）与 load-balanced blocked（`:121-173`，每 program 固定 BLOCK 输出、每 lane 在 `[seg_lo, seg_hi]` 内二分）；`should_use_triton`（`:176-197`）只看形状、不读 device 内存，段数 ≥70 万或 gfx950 长段才启用 |
| `triton_permute_multi_embedding.py`<br/>`torchrec::triton_permute_multi_embedding`（`:324-336`） | `values: List[Tensor]` + `permutes[P,6]` + `in/out_shapes` → `List[Tensor]` | KT regroup 的多输入多输出融合，替代多次 `cat`/`split` | grid=`cdiv(B, BLOCK_BATCH) * P`（`:255-258`）；`triton.autotune` 以 `(batch_size, num_permutes)` 为 key（`:24-33`）；两输入两输出时走"特化指针"免去指针数组（`:65-72`、`:249-253`）；反向沿 `permute[5]` 的 jump 链累加重复 key，无原子操作（`:128-186`） |
| `triton_quantized_comm.py` | fp32 ↔ uint8(fused8bit rowwise) / bf16 / mx4 | 通信量化编解码，压缩 all2all 载荷 | 见 §9.3 |

【源码确认】接入状态（本 commit）：`triton_permute_2d` 已通过 `comm_ops._permute_2D_sparse_data` 接入生产路径（默认关闭）；其余 6 个文件**仅被各自单测与 `torchrec/distributed/benchmark/benchmark_triton_ops.py:58-79` 引用**，尚未接入生产路径（`Grep` 全仓确认）。

### 9.3 `triton_quantized_comm` 与通信量化

该文件提供三对编解码 custom op，均注册了 `register_fake` 以便 torch.compile 追踪：

1. **fused 8bit rowwise**（`:170-217` / `:220-260`）：每行独立求 min/max，`inverse_scale = 255/(range+1e-20)`，量化值 `floor((v-min)*scale+0.5)`（`:50-54`）。输出行宽 = `ceil(D/4)*4 + 8`——尾部 8 字节以 float32 形式存放 `scale=range/255` 与 `bias=min`（`:61-71`），因此 payload 与 qparams 在**同一张量**里，通信时无需额外元数据。`BLOCK_COLUMNS = next_pow2(D)`，`BLOCK_ROWS = clamp(256/BLOCK_COLUMNS, 1, 8)`（`:192-193`），`num_warps = clamp(BLOCK_COLUMNS/32, 1, 8)`。
2. **bf16**（`:263-287` / `:290-314`）：`_float_to_bfloat16_kernel` 先 `clamp` 到 `±3.3895e38` 再转换，并**保留 NaN**（`values != values` 时不 clamp，`:112-113`），避免溢出成 inf 污染对端；反向是纯类型提升。
3. **mx4**（`:317-352` / `:355-393`）：本身不写 kernel，直接委托 `fbgemm_gpu.triton.quantize` 的 `triton_quantize_mx4` / `triton_dequantize_mx4`（`:15-18`、`:336-340`、`:378-382`），只做 dtype/形状校验与空张量的形状推导；`group_size` 固定 32（`:23`、`:165-167`），packed 组大小 `group_size//2+1 = 17`（`:370`）。

【设计推断】与通信量化的关系：这三档精度（8bit rowwise / bf16 / mx4）对应 all2all 载荷的三种压缩比，编解码必须与 NCCL 发送缓冲布局一致（因此 fused8bit 把 qparams 内联在行尾、mx4 强制整组）。之所以放在 `torchrec/sparse/` 而不是 `distributed/`，推测是因为它们是**纯张量算子**、不依赖进程组，且与其它 Triton kernel 共享测试/benchmark 基础设施；实际接入点预计在 `comm_ops` 的量化分支（当前 commit 未接入）。

### 9.4 取舍与代价

- **不校验换性能**：JT/KJT 构造期几乎不校验（`:694-696`），把风险转移给 `jagged_tensor_validator`（需调用方显式开启）与单测。
- **缓存换内存**：`_jt_dict` 会持有所有 per-key JT（视图，额外 Python 对象开销），`to()` 还会跨 device 沿用它（见 §12）。
- **同步不可避免**：`length_per_key()` 等必须回到 Python list，因此 `sync()`/`unsync()` 是显式 API；流水线通过"尽早 sync、后续复用"来摊平成本。
- **Triton 覆盖 CPU/非 CUDA 场景**：所有 Triton 路径都要求 CUDA，CPU 上自动回退到 fbgemm/torch 实现（`_permute_tensor_by_segments:575-601`）。

---

## 10. 可扩展点 / 二次开发入口

1. **新增 Triton 算子**：照抄 `triton_batch_index_select.py` 的骨架——`@triton.jit` kernel → `_validate_inputs`（抛 ValueError）→ `_forward_impl/_backward_impl` → `@torch.library.custom_op` + `register_fake` + `register_autograd(setup_context=...)`。注意 fake 实现必须与真实实现形状一致（否则 compile 期静默错误）。
2. **替换 fbgemm 算子**：`torchrec/distributed/comm_ops.py:45-70` 的 `_permute_2D_sparse_data` 是"形状路由 + 开关"的范式——判定函数不得读 device 内存（`should_use_triton` 的 docstring `:181-187` 明确说明：缺 `permuted_lengths_sum` 就意味着一次 D2H 同步，得不偿失）。
3. **新增 KJT 派生量**：写一个 `_maybe_compute_xxx(...)` 纯函数 + 一个 `xxx()`/`xxx_or_none()` 访问器对，构造新 KJT 的地方记得把缓存置 None（参考 `split`/`permute` 的写法）。
4. **校验策略**：需要严格校验时调用 `validate_keyed_jagged_tensor(kjt, configs)`；注意 VBE 与值域是 soft warning，返回值语义要区分。
5. **pytree / export**：新增字段需同步 `_fields`（`:2226-2233`）、`_kjt_flatten`（`:3685-3707`）、`_kjt_flatten_spec`（`:3742-3748`）与 `_kjt_unflatten`（`:3721-3739`），否则序列化/编译会错位。
6. **packed JT**：若要支持列切分或缺 `reverse_indices`，需改 `torchrec/modules/utils.py:426-431` 的限制与 `JaggedTensor.materialize`（`:1244-1263`）。
7. **环境变量/开关**：`TORCHREC_KJT_SPLIT_WHOLE_FAST_PATH`、`TORCHREC_PINNED_SAFE_TOLIST`、justknob `pytorch/torchrec:killswitch_safe_tolist` / `ai_infra/apf:torchrec_kjt_known_output_size`、`comm_ops.set_use_triton_permute_2d(val, gfx950_long_segments=...)`。

---

## 11. 关键源码索引

| 主题 | 文件:行 | 说明 |
| --- | --- | --- |
| JT 字段与构造 | `torchrec/sparse/jagged_tensor.py:685-758` | docstring + `__init__` + `size_in_bytes` |
| JT packed 模式 | `jagged_tensor.py:1222-1278` | `values/packed_values/materialize/reverse_indices/is_packed` |
| JT 构造/转换 | `jagged_tensor.py:760-1171` | `empty/empty_like/from_packed_values/copy_/from_dense*/to_dense*/to_padded_dense*` |
| JT pytree | `jagged_tensor.py:1390-1447` | 4/5 字段双 spec |
| KJT `_fields` | `jagged_tensor.py:2224-2233` | 6 个必填字段 |
| KJT 构造 | `jagged_tensor.py:2235-2296` | 只赋值 + 轻量校验 |
| KJT 惰性访问器 | `jagged_tensor.py:2655-2934` | lengths/offsets/keys/values/weights/stride/stride_per_key*/inverse_indices/length_per_key/offset_per_key/lengths_offset_per_key/index_per_key |
| `split` | `jagged_tensor.py:2936-3098` | 三分支 + 整段快路径 |
| `permute` | `jagged_tensor.py:3100-3217` | VBE / dynamo / 常规三路径 |
| `to_dict` 与缓存 | `jagged_tensor.py:3317-3349`、`1815-1911` | `_jt_dict` 缓存 |
| `_vbe_split_offsets` | `jagged_tensor.py:1786-1812` | 单次 cumsum 批量生成 per-key offsets |
| `dist_*` 协议 | `jagged_tensor.py:3486-3682` | labels/splits/tensors/init |
| `_kjt_concat` | `jagged_tensor.py:604-678` | 合并规则与异常 |
| `_safe_tolist` / `_cuda_to_cpu_safe` | `jagged_tensor.py:128-173` / `85-125` | 避免 device-wide sync |
| `_use_segment_sum_csr` | `jagged_tensor.py:1509-1532` | 经验阈值 |
| `KeyedTensor` | `jagged_tensor.py:3805-4073` | 结构、索引、regroup |
| `_kt_regroup_arguments` | `jagged_tensor.py:404-485` | `[P,6]` permute 描述与 jump 编码 |
| KT pytree | `jagged_tensor.py:4076-4108` | flatten/unflatten/flatten_spec |
| KJT 校验 | `torchrec/sparse/jagged_tensor_validator.py:20-309` | 全部规则 |
| TensorDict 适配 | `torchrec/sparse/tensor_dict.py:17-45` | `maybe_td_to_kjt` |
| Pipelineable 接口 | `torchrec/streamable.py:15-48` | `record_stream` / `to` |
| all2all 调用点 | `torchrec/distributed/dist_data.py:1104-1119` | `dist_init` + 缓冲释放 |
| Triton permute 路由 | `torchrec/distributed/comm_ops.py:45-70`、`114-123` | 开关与形状判定 |
| EBC 消费 KJT | `torchrec/modules/embedding_modules.py:256-295` | `to_dict` → pooling → KT |
| packed JT 产出 | `torchrec/modules/utils.py:410-459` | `construct_packed_jagged_tensors` |
| 流水线搬运 | `torchrec/distributed/train_pipeline/utils.py:178-205`、`postproc.py:279-295` | `_to_device` / `recursive_record_stream` |
| Triton: batch index select | `triton_batch_index_select.py:177-227`(fwd)、`230-304`(bwd)、`330-426`(路由)、`510-532`(校验) | 多特征 gather + 三种反向 |
| Triton: jagged→padded | `triton_jagged_to_padded_dense.py:22-53`、`84-136` | 前向/校验/launch |
| Triton: pack segments | `triton_pack_segments.py:22-50`、`87-132` | 打包前向 |
| Triton: keyed jagged index select | `triton_keyed_jagged_index_select.py:23-105`、`158-298` | 元数据融合 + 二分定位 |
| Triton: permute 2d | `triton_permute_2d.py:79-197`、`200-312` | 双 kernel + 形状路由 |
| Triton: permute multi embedding | `triton_permute_multi_embedding.py:24-191`、`194-321` | autotune + jump 链反向 |
| Triton: 通信量化 | `triton_quantized_comm.py:27-127`、`130-393` | 三对编解码 + 校验 |

---

## 12. 待验证与未解决问题

1. 【待验证】`KeyedJaggedTensor.to()`（`:3366-3432`）沿用 `self._jt_dict`（`:3394`、`:3430`）。若先 `to_dict()` 再 `to(cuda)`，缓存的 JT 仍指向旧 device 张量；`ComputeKJTToJTDict.forward`（`:1743-1753`）也会把 `_jt_dict` 直接透传给 `_maybe_compute_kjt_to_jt_dict`，因此该缓存不会因 device 变化而失效。仓库内未见显式防护，实际是否有调用方踩坑需在 GPU 环境复现确认。
2. 【待验证】`permute()`（`:3100-3217`）在 VBE 分支把 `inverse_indices=None` 传入新 KJT（`:3215`），`split()` 同样置空（`:3009`、`:3056`、`:3093`）。若上游 KJT 携带 `inverse_indices`，permute/split 之后信息丢失——是否由调用方（input_dist / EBC 的 `reorder_inverse_indices`）负责重挂，需结合分布式路径确认。
3. 【待验证】`_kjt_concat` 对 `inverse_indices` 的合并用 `torch.cat(inv_idx_tensors)`（`:673-677`），但 `inv_idx_keys` 直接拼接（`:656`）；当不同 KJT 的 inverse-index key 列表不同或顺序不一致时语义是否正确，未见测试覆盖说明。
4. 【待验证】`variable_stride_per_key()` 允许外部把 `_variable_stride_per_key` 置 False（`:2801-2813`），此时 `_stride_per_key_per_rank` 仍非 None；`to()`/`pin_memory()`/`split()` 都以 `variable_stride_per_key()` 决定是否携带该张量（`:3386-3388`、`:3462-3464`、`:2966-2971`），存在"字段被丢弃"的路径，需确认是否有调用方依赖该组合。
5. 【待验证】`_use_segment_sum_csr` 的经验阈值（`:1509-1532`）来自特定硬件上的二次回归拟合，换 GPU 型号后是否仍最优未验证。
6. 【待验证】`triton_permute_2d` 的 `MIN_SEGMENTS=700_000`（`:43`）与 `PERSEG_MIN_MEAN=128`（`:76`）注释里给出了 AMD gfx950 上的实测数据（`:10-29`、`:73-76`），但未给出 NVIDIA 平台数据；`set_use_gfx950_long_segments` 默认 False（`:48`）。
7. 【待验证】除 `triton_permute_2d` 外的 6 个 Triton 算子尚未接入生产路径（§9.2），其性能收益目前只有 benchmark 脚本 `torchrec/distributed/benchmark/benchmark_triton_ops.py` 的数据，缺少端到端验证。
8. 【待验证】本文的【运行验证】在**无 fbgemm、无 GPU** 的环境下完成，因此以下路径未能实际执行：`offsets()`（依赖 `fbgemm.asynchronous_complete_cumsum`）、`to_padded_dense`、`permute`、`regroup` 快路径、VBE 的 `length_per_key`、全部 Triton 内核、`jt_is_equal/kjt_is_equal`（会强制计算 offsets）。这些路径的结论均标注为【源码确认】。
9. 【待验证】`dist_init` 中 `stagger > 1` 的列重排（`:3608-3610`）与 `stride_per_key_per_rank` 形状 `[num_keys, world_size]` 的对应关系，需要结合具体 sharding 拓扑确认（本模块无测试覆盖该参数）。
