# torchrec.optim / quant / inference / ir —— 优化器、量化与推理部署

> 分析基准：`/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 所有结论均来自对工作区源码的实际读取。标签约定：【源码确认】【运行验证】【设计推断】【待验证】。
> 运行环境说明：本机 `torch==2.9.1+cu128`，但 **未安装 `fbgemm_gpu`**，因此 `import torchrec` 会在 `torchrec/distributed/types.py:32` 处失败；本文中标注【运行验证】的部分，是通过在 `sys.modules` 中注入 `torchrec` / `torchrec.optim` 命名空间桩（绕过 `torchrec/__init__.py`）后直接加载 `torchrec/optim/*.py` 得到的真实执行结果。量化 / 推理 / IR 路径依赖 FBGEMM，未能本地执行，标注为【待验证】。

---

## 1. 各模块定位与设计目标

这五个目录围绕同一条主线：**把训练态的 TorchRec 模型，变成可以低精度、可脚本化、可在 C++ 侧高效执行的服务形态**，同时保证训练侧优化器在"参数被切分到多卡"的前提下仍能正确 checkpoint / 恢复。

| 模块 | 一句话定位 | 关键设计目标 |
| --- | --- | --- |
| `torchrec/optim/` | 以 **参数名（key）** 而非参数下标组织优化器状态 | 支持 ShardedTensor / DTensor 原地加载、支持优化器状态 re-shard、让"反向即更新"的融合优化器与外部 `step()` 优化器能在同一接口下共存 |
| `torchrec/quant/` | 训练态 EBC/EC 的**量化推理替身** | 用 `IntNBitTableBatchedEmbeddingBagsCodegen` 做表批处理 + 低比特查表；对外仍暴露与 `nn.EmbeddingBag` 一致的 `state_dict` 视图 |
| `torchrec/inference/` | 从 Python 模型到 C++ gRPC 服务的**打包与部署**参考实现 | `torch.fx` 捕获图 + `torch.jit.script` 落盘 + C++ 加载 + protobuf 协议 |
| `torchrec/ir/` | 面向 `torch.export` 的**模块级序列化协议** | 把 EBC/FPEBC/PWM/KTRegroupAsDict 编码成 JSON 元数据放进 buffer，并换成 meta forward，使导出图里只剩自定义算子 |
| `torchrec/fx/` | TorchRec 专用 `torch.fx.Tracer` | 处理 `LazyAwaitable`/`NoWait`、未注册子模块（TBE）、DMP 包装 |
| `torchrec/pt2/` | 编译期判定与断言工具 | 在 dynamo / export 路径下注入 `torch._check` 与 guard，TorchScript 路径下完全无开销 |
| `torchrec/schema/` | 公共 API 签名兼容性检查 | 用 `inspect.Signature` 判定"旧调用方是否仍能跑在新签名上"，用于 API 稳定性测试 |

【源码确认】`torchrec/optim/__init__.py:10-18` 的模块 docstring 直接点明了 KeyedOptimizer 的两个核心约束："exposes the state_dict with meaningful keys — it enables loading both torch.tensor and ShardedTensor **in place**"，以及"prohibits loading an empty state into already initialized KeyedOptimizer and vice versa"。

---

## 2. 目录与文件组织

### 2.1 `torchrec/optim/`（8 个源文件，1794 行）

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| `keyed.py` | 517 | `KeyedOptimizer` / `CombinedOptimizer` / `KeyedOptimizerWrapper` / `OptimizerWrapper` |
| `clipping.py` | 671 | `GradientClipping` 枚举、`GradientClippingOptimizer`、全局范数跨 PG 归约的 fast 路径 |
| `optimizers.py` | 167 | `in_backward_optimizer_filter` + 6 个 **占位** 优化器（SGD/LarsSGD/LAMB/PartialRowWiseLAMB/Adam/PartialRowWiseAdam/Adagrad） |
| `rowwise_adagrad.py` | 231 | `RowWiseAdagrad` 及其 functional API |
| `semi_sync.py` | 347 | `SemisyncOptimizer`（跨地域半同步训练） |
| `warmup.py` | 183 | `WarmupPolicy` / `WarmupStage` / `WarmupOptimizer` |
| `fused.py` | 56 | `FusedOptimizer` / `EmptyFusedOptimizer` / `FusedOptimizerModule` |
| `apply_optimizer_in_backward.py` | 59 | 已废弃，转发到 PT-D 的 `_apply_optimizer_in_backward` |

### 2.2 `torchrec/quant/`（1573 行）

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| `embedding_modules.py` | 1421 | 量化 `EmbeddingBagCollection` / `EmbeddingCollection` / `FeatureProcessedEmbeddingBagCollection` / `QuantManagedCollisionEmbedding(Bag)Collection`，以及 `quantize_state_dict`、一组 `quant_prep_*` 钩子 |
| `utils.py` | 116 | `populate_fx_names` / `recursive_populate_fx_names` / `meta_to_cpu_placement` |
| `__init__.py` | 36 | 仅导出 `EmbeddingBagCollection`，docstring 给出 `quantize_dynamic` 用法 |

### 2.3 `torchrec/inference/`

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| `modules.py` | 664 | `PredictFactory` / `PredictModule` / `quantize_inference_model` / `shard_quant_model` / `quantize_embeddings` / `quantize_dense` |
| `model_packager.py` | 123 | `PredictFactoryPackager`（`torch.package` 路线） |
| `dlrm_predict.py` | 256 | `DLRMPredictModule` / `DLRMPredictFactory`（TorchScript 路线） |
| `dlrm_packager.py` | 111 | CLI：生成 `/tmp/model.pt` |
| `client.py` | 121 | gRPC Python 客户端 |
| `state_dict_transform.py` | 108 | `state_dict_gather` / `state_dict_all_gather_keys` / `state_dict_to_device` |
| `server.cpp` | 179 | C++ gRPC 推理服务 |
| `protos/predictor.proto` | 46 | `PredictionRequest` / `PredictionResponse` / `Predictor` service |
| `CMakeLists.txt` | 68 | 构建 server + protobuf |
| `include/torchrec/inference/*.h` | 13 个头文件 | Batching / GPUExecutor / ShardedTensor 等 C++ 组件（当前 `server.cpp` 未使用） |
| `inference_legacy/` | — | 旧 `torch.package` + `torch.deploy` 方案，保留作参考 |

### 2.4 `torchrec/ir/` / `fx/` / `pt2/` / `schema/`

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| `ir/serializer.py` | 464 | `JsonSerializer` 基类 + 5 个具体序列化器 + 3 个 meta forward |
| `ir/schema.py` | 57 | 5 个 `@dataclass` 元数据（`EBCMetadata` 等） |
| `ir/types.py` | 42 | `SerializerInterface` 抽象 |
| `ir/utils.py` | 1124 | 4 个 `torchrec::*` 自定义算子、`encapsulate/decapsulate_ir_modules`、`mark_dynamic_kjt`、pytree 剪枝、TBE 参数重排、`_SimpleTensorRegroup` |
| `fx/tracer.py` | 168 | `Tracer` / `symbolic_trace` |
| `fx/utils.py` | 151 | `dmp_fx_trace_forward` / `fx_marker` / `assert_fx_safe` |
| `pt2/checks.py` | 136 | `is_pt2_compiling` / `pt2_checks_*` / `pt2_guard_or_*` |
| `pt2/utils.py` | 183 | `kjt_for_pt2_tracing` / fake class 注册 / `pt2_compile_callable` |
| `schema/utils.py` | 116 | `is_signature_compatible` |
| `schema/test_schema_utils.py` | 211 | 兼容性判定单测 |
| `schema/api_tests/*.py` | 7 个文件 | 对 `optim` / `inference` / `modules` / `planner` 等公共 API 做签名冻结比对 |

---

## 3. 优化器体系

### 3.1 为什么需要按 key 管理状态

【设计推断 + 源码确认】`torch.optim.Optimizer.state_dict()` 的 `state` 是**按下标**索引的（`state[0]`、`state[1]`…）。这在模型并行下会立刻失效：

- 每个 rank 只持有部分 embedding 分片，**参数在 `param_groups` 中的顺序在不同 rank 上不一致**，下标无法跨 rank 对齐；
- 重新分片（re-shard）后同一张表可能被切成不同数量/形状的分片，下标更是毫无意义。

`KeyedOptimizer` 的做法是把 `state` 的 key 从"参数下标"换成"参数 FQN"，并强制 `state` 的 key **必须是参数对象本身**：

【源码确认】`torchrec/optim/keyed.py:71-78`：

```python
params_set = set(params.values())
non_param_state_keys = [key for key in self.state if key not in params_set]
if len(non_param_state_keys) > 0:
    raise ValueError("All state keys must be params. The following keys are not: {}.".format(...))
```

`state_dict()` 在 `keyed.py:168-201` 完成反向映射：`param_to_key = {param: key for key, param in params.items()}`，输出 `{"state": {fqn: {...}}}`。**`param_groups` 默认不进 state_dict**（`keyed.py:199-200`），原因写在类 docstring `keyed.py:42-47`：分布式训练下并非所有 rank 都持有全部参数，param_group 靠参数集合来标识；而且 param_groups 在训练初始化时通常会被重设，保存它意义不大。需要时用 `save_param_groups(True)`（`keyed.py:314-315`）打开。

【运行验证】本地构造 `KeyedOptimizerWrapper({"dense":..., "sparse":...}, SGD(momentum=0.1))` 并 `init_state({"sparse"})` 后：

```
top-level keys: ['state']
state keys: ['dense', 'sparse']
sparse grad is_sparse: True
```

即 `state_dict()` 只有 `state` 一层，键是参数名，且稀疏参数的梯度确实被构造成 sparse 张量。

### 3.2 `state_dict` 如何与 sharded 参数对齐（in-place load）

这是 KeyedOptimizer 最关键的能力：**加载时不新建张量、不做字典替换，而是把 checkpoint 里的值 `copy_` 进已有张量**，从而天然支持 re-shard。

【源码确认】`torchrec/optim/keyed.py:106-166` 的 `_update_param_state_dict_object` 按值类型分派：

| 当前 state 中的值类型 | 处理 | 源码 |
| --- | --- | --- |
| `dict` | 递归 | `keyed.py:119-124` |
| 有 `load_state_dict` 方法 | 调用它（stateful protocol） | `keyed.py:125-126` |
| `ShardedTensor` | 校验 local shard 数一致；**逐 shard 比较形状，不一致则 `resize_`** 后 `copy_`（注释说明 CW 分片会产生不同尺寸） | `keyed.py:127-140` |
| `DTensor` + `LocalShardsWrapper` | 同样逐 shard `copy_`，shard 数不一致报错 | `keyed.py:141-159` |
| `DTensor`（普通 local） | `v.detach().copy_(new_v)` | `keyed.py:160-162` |
| `torch.Tensor` | `v.detach().copy_(new_v)` | `keyed.py:163-164` |
| 其它（标量等） | `deepcopy` 替换 | `keyed.py:165-166` |

`load_state_dict`（`keyed.py:206-285`）在调用它之前先做**严格校验**：state 条目数必须相等（`keyed.py:226-229`）、每个参数必须在 checkpoint 中存在（`keyed.py:233-234`）、每个参数的 state 字段数必须相等（`keyed.py:235-238`）。这正是 docstring `keyed.py:207-218` 所说"strictness 带来的好处"——可以做兼容性检查、避免状态重复，并且允许下面这种三段式用法：

```python
optimizer.step()               # 先让 state 初始化
sd = optimizer.state_dict()
load_checkpoint(sd)            # 直接 copy 进张量，可 re-shard
optimizer.load_state_dict(sd)  # 只替换 param_groups
```

`param_groups` 的加载用 **"/" 拼接的排序参数名** 作为 group 的唯一标识（`keyed.py:261`、`keyed.py:267`），因此对参数顺序变化鲁棒。

【源码确认】`add_param_group` 被显式禁用（`keyed.py:287-288` 抛 `NotImplementedError`），因此 `KeyedOptimizer.__init__` 也没有调用 `super().__init__()`，而是手工补齐 `_optimizer_step_pre_hooks` / `_optimizer_step_post_hooks`（`keyed.py:58-62`）。

### 3.3 `init_state`：用 dummy step 强制状态初始化

【源码确认】`keyed.py:290-312`：

```python
for key, param in self.params.items():
    if param.requires_grad:
        grad_dtype = getattr(param, "grad_dtype", None) or param.dtype
        t = torch.zeros_like(param, dtype=grad_dtype)
        if sparse_grad_parameter_names is not None and key in sparse_grad_parameter_names:
            t = t.to_sparse()
        param.grad = torch.autograd.Variable(t)
self.step(closure=None)
```

三个细节：

1. `grad_dtype` 优先取 `param.grad_dtype`——注释（`keyed.py:301-303`）说明 FP16 DATA_PARALLEL embedding 权重上的 FP32 梯度需要 dtype 一致的 dummy 梯度；
2. `sparse_grad_parameter_names` 让**指定 key** 的梯度变成 sparse，从而让优化器走稀疏分支初始化状态（这是"按 key"设计的直接收益）；
3. 最后真的执行一次 `step()`，把 lazy state 物化。

【运行验证】`test_keyed.py:183-198` 的等价用例在本机复现：`dense.grad.is_sparse == False`、`sparse.grad.is_sparse == True`，且 `state_dict()["state"]["dense"]` 含 `momentum_buffer`。

### 3.4 `CombinedOptimizer`：多优化器拼装

【源码确认】`keyed.py:321-428`。构造时接受 `List[Union[KeyedOptimizer, Tuple[str, KeyedOptimizer]]]`，未给 key 的补 `""`（`keyed.py:334-337`）；随后把每个子优化器的参数 key 用 `prepend_opt_key` 加前缀（`keyed.py:381-385`：`opt_key + ("." if opt_key else "") + name`），**重名直接报错**（`keyed.py:351-355`）。所有子优化器的 `_save_param_groups` 必须一致，否则 `assert` 失败（`keyed.py:345-349`）。

`step()` / `zero_grad()` 只是顺序遍历子优化器（`keyed.py:368-375`）；`params` / `state` / `param_groups` 是**每次访问都重新合并**的 property（`keyed.py:387-409`），不是缓存。

【运行验证】`CombinedOptimizer([("d", o1), ("s", o2)])` 的 `params` 键为 `['d.a', 's.b']`，`repr` 为 `"d: KeyedOptimizerWrapper (...)\n,s: KeyedOptimizerWrapper (...)"`。

`set_optimizer_step` / `update_hyper_parameters` 用 `hasattr` 做能力探测后转发（`keyed.py:420-428`），因此子优化器可以不实现这两个钩子。

【源码确认】DMP 侧正是用它把所有 `FusedOptimizerModule.fused_optimizer` 收集起来：`torchrec/distributed/model_parallel.py:666-703`。注意 `_fused_optim_impl` 用 `module_id_cache` 去重——同一个稀疏模块被挂在多个 FQN 时只收集一次，否则 `CombinedOptimizer` 里会出现重复参数 key，进而造成 save/load 不对称（`model_parallel.py:683-691`）。

### 3.5 `KeyedOptimizerWrapper` 与 `OptimizerWrapper`

- `KeyedOptimizerWrapper`（`keyed.py:431-463`）：把任意 `torch.optim.Optimizer` 工厂包装成 KeyedOptimizer。`pass_params_dict=True` 时把 `{name: param}` 字典原样传给工厂（`keyed.py:445-447`），用于需要按名字区分参数的优化器。
- `OptimizerWrapper`（`keyed.py:466-517`）：装饰器基类，`GradientClippingOptimizer` 与 `WarmupOptimizer` 的父类。它**共享**被包装者的 `params` / `state` / `param_groups` 引用（`keyed.py:475-477`），并在 `load_state_dict` 后**重新取一次引用**（`keyed.py:501-504`），因为底层优化器会换掉 state 与 param_groups 对象。

### 3.6 `step` 的语义：外部 step vs 反向内更新

这是理解 TorchRec 优化器最关键的一点——**同一个模型里同时存在两种更新时机**：

| 类型 | 更新时机 | `step()` 语义 | 典型实现 |
| --- | --- | --- | --- |
| 稠密参数 | 反向之后，外部显式调用 | 真正执行更新 | `KeyedOptimizerWrapper` 包 `torch.optim.Adam` |
| 稀疏 embedding（TBE 融合） | **反向过程中**（autograd hook 里） | no-op | `FusedOptimizer` 子类 |

【源码确认】`torchrec/optim/fused.py:17-31`：`FusedOptimizer` 的 docstring 就是 "Assumes that weight update is done during backward pass, thus step() is a no-op"，`step` 与 `zero_grad` 都是 `@abc.abstractmethod`。`EmptyFusedOptimizer`（`fused.py:34-46`）是空实现，`__init__` 传 `({}, {}, {})`。`FusedOptimizerModule`（`fused.py:49-56`）是模块侧接口，只要求暴露 `fused_optimizer` 属性。

【源码确认】具体融合优化器在 `torchrec/distributed/batched_embedding_kernel.py`：`EmbeddingFusedOptimizer`（`:1888`）、`KeyValueEmbeddingFusedOptimizer`（`:1310`）、`ZeroCollisionKeyValueEmbeddingFusedOptimizer`（`:1745`）、`TritonEmbeddingFusedOptimizer`（`:5161`）。它们通过给权重挂 `param._in_backward_optimizers = [...]` 与 PT-D 的 in-backward 机制对接（`batched_embedding_kernel.py:2349`、`:2404`、`:5073`、`:5829` 等），未启用融合时挂 `EmptyFusedOptimizer()`。

`EmbeddingFusedOptimizer.__init__` 里有一个值得注意的点：它为优化器状态**构造与权重分片对齐的 ShardedTensor 元数据**（`batched_embedding_kernel.py:1917-2007`）。对"单值"状态（如 step 计数）用 `shard_sizes=[1]`、offset 逐 shard 递增；对 rowwise 状态（momentum），CW 分片时会**按列 offset 排序后重新计算行 offset**（`:1963-1992`），grid 分片则用 rolling offset（`:1977-1980`）。这保证了"优化器状态的 shard 布局与权重的 shard 布局可互推"，是 KeyedOptimizer in-place load 能跨 re-shard 工作的前提。

【源码确认】`torchrec/optim/optimizers.py:19-34` 的 `in_backward_optimizer_filter` 用来把参数分成"反向内更新"和"外部 step"两类：默认 `include=False` 只 yield **没有** `_in_backward_optimizers` 属性的参数，即需要外部优化器管理的稠密参数。docstring 明确说明只支持 PT-D 的 API，torchrec 自己的同名 API 已废弃。

【源码确认】`apply_optimizer_in_backward.py:16-59` 已整体废弃：发出 `DeprecationWarning`（`:51-54`）后转发 `torch.distributed.optim._apply_optimizer_in_backward`（`:55-59`）。其 docstring 说明语义："gradients for these parameters will be set to None after backwards()"，因此**任何其它（非 in-backward）优化器对这些参数都是 no-op**——这也解释了为什么需要 `in_backward_optimizer_filter` 把它们排除掉。

`torchrec/optim/optimizers.py` 里的 `SGD` / `LarsSGD` / `LAMB` / `PartialRowWiseLAMB` / `Adam` / `PartialRowWiseAdam` / `Adagrad` 全部是 **Placeholder**：`step()` 直接 `raise NotImplementedError`（如 `:50-53`、`:164-167`）。它们存在的意义是给分片内核/`apply_optimizer_in_backward` 提供一个"类型标识"——即"这个模块想用 Adagrad"，真正的计算由 FBGEMM TBE 融合算子完成，而不是 Python 实现。

### 3.7 梯度裁剪：`GradientClippingOptimizer`

【源码确认】`torchrec/optim/clipping.py:25-29` 定义三种模式：`NORM` / `VALUE` / `NONE`。

**参数分组**（`clipping.py:86-103`）：构造时按 `param_to_pgs`（`Dict[Parameter, List[ProcessGroup]]`）把参数分成
- `_replicate_params`：副本参数（DP/FSDP 复制），本地裁剪即可；
- `_sharded_params`：`Dict[Tuple[ProcessGroup, ...], List[Tensor]]`，按模型并行 PG 元组分组，裁剪需跨 rank 归约。

`enable_global_grad_clip=False` 或 `param_to_pgs` 为空时全部归入 replicate（`clipping.py:88-93`）。

**稀疏梯度**：【源码确认】当前 `clipping.py` **没有**任何 sparse 梯度专门分支。`_get_grads`（`clipping.py:332-341`）只做 `p.grad is not None and p.grad.numel() > 0` 过滤和 DTensor→local 转换，对 sparse grad 会原样返回，后续 `torch._foreach_norm` 并不支持 sparse 张量。【设计推断】这是刻意的：稀疏 embedding 走融合优化器，梯度在反向内就被消费掉（`param.grad` 为 None 或不落到外部优化器），根本不会进入 `GradientClippingOptimizer`；唯一与 sparse 相关的接口是 `KeyedOptimizer.init_state(sparse_grad_parameter_names)`（`keyed.py:290-312`），那是为了让外部优化器**初始化**状态，而非裁剪。

**step 主流程**（`clipping.py:144-205`）：

1. 取出并复位 `_step_grad_scale`（`:145-146`）；若 scale≠1 但 `can_fold_step_grad_scale` 为 False，直接 `ValueError`（`:147-151`）。
2. meta 设备检查：存在 meta 参数则**跳过裁剪**直接 `super().step()`（`:152-158`）。这是为了支持"先在 meta 上建模再物化"的流程。
3. `NORM` 且无 sharded 参数 → 走 `torch.nn.utils.clip_grad_norm_`（`:180-184`），会先过滤掉空梯度以避免 `_foreach_norm` 在 inf 范数下失败（`:167-174`）；有 sharded 参数 → 走自定义 `clip_grad_norm_`（`:188`）。
4. `VALUE` → `torch.nn.utils.clip_grad_value_`，仅对 replicate 参数；构造时已禁止 sharded + VALUE（`:106-110` 抛 `NotImplementedError`）。
5. `NONE` → 只在 `track_grad_norm` 时算范数供监控（`:200-202`）。

【运行验证】`p.grad = 10 * ones(4)`、`max_gradient=1.0`、`NORM(2.0)`：裁剪后 `p.grad == [0.5, 0.5, 0.5, 0.5]`，`last_total_grad_norm == tensor(20.)`。与 `clip_coef = 1/(20+1e-6) ≈ 0.05` 一致。

**全局范数的跨 PG 计算**（`clipping.py:344-449`）：

- `_compute_total_norm`（`:344-400`）对每个 PG 桶调 `_batch_cal_norm` 做 `all_reduce`（`inf` 范数用 `ReduceOp.MAX`，否则 `SUM`，见 `:441-444`），再把各桶与 replicate 范数用 `torch.maximum`/`torch.add` 合并，最后 `pow(1/p)`（`:396-398`）。
- 跨设备问题有显式处理：`sharded_grad_norm` 初值是 CPU 上的 `torch.tensor(0.0)`，代码显式 `.to(current_shard_norm.device, non_blocking=True)`（`:378-381`），注释（`:367-370`）说明 MTIA 上 CPU+GPU 张量相加会报错。
- `_local_norm_power`（`:403-425`）支持 `use_64bit_grad_norm` 全局开关（`:22`），开启时用 `dtype=torch.float64` 累加。
- `clip_grad_norm_`（`:309-329`）拿到 total norm 后算 `clip_coef = max_grad / (norm + 1e-6)`，`clamp(max=1.0)`，然后 **一次** `torch._foreach_mul_(all_grads, clip_coef_clamped)` 原地缩放全部梯度。

**fast 路径**（`clipping.py:452-654`，`fast_grad_clip=True` 时启用）做了两件优化：

1. `_coalesce_contiguous_base_tensors`（`:498-535`）：FSDP2 的梯度视图共享同一个 flat base buffer，把**严格相邻、互不重叠**的连续视图合并成一个大 slice，从而把几百次 multi-tensor kernel launch 折叠成每段一次。`_merge_contiguous_runs`（`:472-495`）在检测到重叠时**放弃合并**退回原张量，保证数值安全。
2. `_compute_total_norm_fast`（`:571-654`）：对每个 sharded PG 桶先发起 `async_op=True` 的 `all_reduce`，再算 replicate 范数，让集合通信与计算重叠。多 PG 桶会 `deferred_pgs` 延后 `pgs[1:]`（`:628-629`），并在后续桶碰到被延后的 PG 时先 `_flush_pending()`（`:615-617`），**保证每个 PG 上的集合通信入队顺序与慢路径完全一致**——这是一个容易踩坑的正确性细节。
3. `_bucket_reduce_dtype`（`:549-554`）计算"rank 间一致的实数归约 dtype"，并以 FP32 为下限（`:551`），避免 bf16 累加精度损失和 rank 间 dtype 不一致导致的 hang。

【源码确认】两个死代码：模块级 `log_grad_norm`（`clipping.py:21`）与 `_dedup_to_base_tensors`（`clipping.py:657-671`）在全仓库均无调用方（Grep 全仓仅命中定义处）。

### 3.8 `RowWiseAdagrad`

【源码确认】`torchrec/optim/rowwise_adagrad.py:22-41` docstring 说明动机：EmbeddingBag 参数希望"同一 embedding 行内自适应学习率相同"，因此状态只需按行存储，**内存节省一个 embedding_dim 因子**。同时明确 "does not currently support sparse gradients"。

- 状态形状：`state["sum"] = full_like(p).mean(axis=1).view(-1, 1)`（`:89-93`），即 `(num_rows, 1)`；`state["step"]` 是 0 维 tensor（`:83`）。
- `step()`（`:114-155`）收集 `p.grad is not None` 的参数，调用 functional `adagrad`（`:158-191`），后者强制要求 `state_steps` 是单元素 tensor 列表（`:176-179`）。
- `_single_tensor_adagrad`（`:194-231`）：
  - 稀疏梯度直接 `RuntimeError`（`:215-216`）；
  - 首次 step 且 `weight_decay != 0` 时打 warning，说明与 FBGEMM TBE 的 rowwise adagrad 结果可能不同——因为 **TBE 版本是稀疏的，只更新有非零梯度的行**（`:206-212`），这是理解"Python 版与融合版数值差异"的关键；
  - 更新：`state_sum += grad.pow(2).mean(axis=1).view(-1, 1)`（`:226`），`std = sqrt(state_sum) + eps`（`:227`），`param.addcdiv_(grad, std, value=-clr)`（`:231`），`clr = lr / (1 + (step-1)*lr_decay)`（`:229`）。
- `__setstate__`（`:95-106`）做旧 checkpoint 的 `step` 标量→tensor 迁移；`share_memory()`（`:108-112`）用于多进程共享状态。

### 3.9 `SemisyncOptimizer`：半同步（跨地域）训练

【源码确认】`torchrec/optim/semi_sync.py:32-52` docstring 描述模型：local optimizer（如 Shampoo/Adam）做本地步，global optimizer（如 DiLoCo）周期性做全局聚合，`num_local_steps` 控制周期。

关键设计是**把两个优化器的 state 合并进同一个 KeyedOptimizer 视图**，用前缀避免冲突：

- 常量（`:21-29`）：`semi_sync_local_` / `semi_sync_global_` 是 state key 前缀；`__semisync_global_step_counter__` / `__semisync_local_step_counter__` 是两个特殊的"伪参数"名。
- `params`（`:125-147`）：先取 local 的 params，再合并 global 的；**同名 key 必须指向同一张量**，否则 `assert` 失败（`:136-139`）；最后把两个 step counter 作为伪参数塞进 params（`:144-145`）。
- `state`（`:149-186`）：local state 的每个字段加 `semi_sync_local_` 前缀，global state 加 `semi_sync_global_` 前缀；**step counter 被写进每一个 global 参数的 state**（`:178-184`），这样 checkpoint 里一定有它们。
- `step()`（`:188-226`）：`_local_step_counter += 1`；`trigger_global_step = counter % num_local_steps == 0`；**永远先做 local step**，触发时再 `_global_step_counter += 1` → `global_optimizer.zero_grad()` → `self._global_optimizer._optimizer.global_step(local_counter, closure)`。
- `post_load_state_dict()`（`:232-280`）：先 `_post_load_state_dict_step_counter` 从任意参数 state 里捞回两个 counter（`:324-347`，缺任何一个都 `RuntimeError`），再用 `_extract_prefixed_state`（`:304-322`）按前缀拆分回两个优化器，并 `opt.state.clear()` + `update`（`:269-272`）。
- docstring 里的 TODO（`:196-201`）列了三个未做项：metrics logger、CPU cache（非阻塞传输）、global optimizer 的梯度裁剪。

【源码确认】`torchrec/optim/tests/test_semi_sync.py:54` 显式 mock 了 `mock_global_optimizer._optimizer.global_step`——说明 global optimizer 必须是一个 `KeyedOptimizerWrapper`（或类似）包裹、且内层 `_optimizer` 提供 `global_step(local_step_counter, closure)` 方法。这是**隐式契约，没有类型检查**。

### 3.10 `WarmupOptimizer`

【源码确认】`torchrec/optim/warmup.py`：

- 8 种策略（`:22-31`）：`NONE` / `LINEAR` / `CONSTANT` / `POLY` / `STEP` / `INVSQRT` / `COSINE_ANNEALING_WARM_RESTARTS` / `INTERPOLATE`。
- `_lr_stages`（`:51-80`）在末尾追加一个 `max_iters=1<<63` 的 `NONE` 兜底 stage（`:52`），并断言 stage 的 `max_iters` 严格递增（`:58-61`）；`INTERPOLATE` 额外断言 `start_interpolating_iters` / `end_value` 已设置且 `max_iters > start_interpolating_iters`（避免除零，`:62-73`）；`decay_iters <= 0` 时默认取 `max_iters`（`STEP` 取 1）（`:75-79`）。
- `_get_multiplier`（`:83-111`）是纯函数：LINEAR 为 `value + (1-value)*iter/max_iters`；POLY 为 `(1 - iter/decay_iters)^value`；STEP 为 `value^(iter//decay_iters)`；INVSQRT 为 `1/sqrt(iter)`；SGDR 按 `sgdr_period` 取模做余弦（注释 `:96-99` 说明放弃 period multiplier `T_mult`，因为这是无状态计算）；最后统一乘 `lr_scale`（`:111`）。
- `WarmupOptimizer`（`:114-183`）：
  - 用一个**假参数** `__warmup`（默认名）承载 warmup 状态（`:132`、`:138-140`），这样状态能自动随 KeyedOptimizer 的 state_dict 存取；
  - 构造时立刻 `_set_lr(0, 0)`（`:142`），注释说明 "for fused optimizer we will do first backward() pass before calling step()"——即融合优化器第一次反向就可能用到 lr；
  - `_set_lr`（`:144-148`）遍历 **所有 param_group** 写入 `lr_param`（默认 `"lr"`）；
  - `step()`（`:163-183`）**先 `super().step()` 再推进 lr**，因此第 N 次 step 用的是第 N-1 次算出的 lr；stage 切换时打日志（`:172-177`）；
  - `post_load_state_dict()`（`:158-161`）从 checkpoint 恢复 `(iter, stage_id)` 并重设 lr。

【运行验证】`WarmupOptimizer(o1, [WarmupStage(LINEAR, max_iters=10, value=0.1)], lr=1.0)`：构造后 `lr == 0.1`（iter=0），一次 `step()` 后 `lr == 0.19`（`0.1 + 0.9*1/10`），`state_dict()["state"]["__warmup"] == {'warmup': tensor([1, 0])}`。与源码公式完全吻合。

---

## 4. 量化模块

### 4.1 量化 EBC 如何构造

`torchrec/quant/embedding_modules.py:346` 的 `EmbeddingBagCollection` 是 `torchrec/modules/embedding_modules.py` 同名类的量化重写版，继承 `EmbeddingBagCollectionInterface` + `ModuleNoCopyMixin`。

【源码确认】构造流程（`:357-520`）：

1. **按 `(PoolingType, use_virtual_table)` 分组**（`:402-406`）。同一组共用一个 TBE，因为 TBE 的 `pooling_mode` 是 kernel 级参数。表名重复直接 `ValueError`（`:393-396`）；pooled 表上出现 `grouped_int4_group_size` 也报错（`:397-401`）。
2. 每组生成 `embedding_specs`：`[(name, rows, dim, SparseType, EmbeddingLocation)]`（`:419-434`）。行数优先取 `num_embeddings_post_pruning`（`:423-428`）。
3. 选择 kernel 类（`:441-445`）：虚拟表用 `KVEmbeddingInference`，否则 `IntNBitTableBatchedEmbeddingBagsCodegen`。构造参数含 `pooling_mode`、`weight_lists`、`output_dtype`、`row_alignment`、`feature_table_map`（`:446-456`）。若没传 `weight_lists`（即不是从 checkpoint 量化而来），调 `initialize_weights()`（`:457-458`）。
4. `EmbeddingLocation` 由 device 决定：CPU → `HOST`，否则 `DEVICE`（`:408-410`）。
5. **对外面板**（`:475-509`）：把 TBE 的 `split_embedding_weights_with_scale_bias(split_scale_bias_mode=2 if split_scale_bias else 0)` 拆出的 `(weight, qscale, qbias)` 挂到 `self.embedding_bags[name]` 这个空 `nn.Module` 上，**用 `register_buffer` 而非 parameter**。注释（`:490-493`）说明原因：推理不需要暴露为参数，且 uint8 权重因 autograd 限制不能作为 parameter。
6. INT4/INT2 的权重被包成 `UInt4Tensor` / `UInt2Tensor`（`:495-498`），让 `state_dict` 里能看到"逻辑 dtype"。
7. `register_tbes=True` 时把 TBE 放进 `self.tbes: ModuleList`（`:518-519`）——这是 fx 能生成 `call_module` 的前提。

`forward`（`:522-585`）：

```python
kjt_keys = _get_kjt_keys(features)
kjt_permute = _permute_kjt(features, order)      # 缓存 order，见下
kjts_per_key = kjt_permute.split(self._feature_splits)
for i, (emb_op, _) in enumerate(zip(self._emb_modules, self._key_to_tables.keys())):
    indices, offsets = _fx_trec_unwrap_kjt(f)
    embeddings.append(emb_op(...) if self.register_tbes else emb_op.forward(...))
return KeyedTensor(keys=self._embedding_names, values=_cat_embeddings(embeddings), ...)
```

- `_fx_trec_unwrap_kjt`（`:329-343`）强制 dtype：CPU 上 offsets 跟随 indices dtype；GPU 上强制 `.int()`。注释说明这是 TBE 的硬性要求。
- `register_tbes` 决定调 `emb_op(...)` 还是 `emb_op.forward(...)`——注释（`:567`）点明这是为了让 fx 生成 `call_module` 而不是 `call_function`，从而 TBE 原样拷进 GraphModule。
- `cache_features_order`（`MODULE_ATTR_CACHE_FEATURES_ORDER`）开启时，第一次 forward 计算 permute order 并注册成非持久 buffer（`:537-554`），之后直接复用——推理场景下特征顺序固定，这个优化省掉每次的 `list.index`。

### 4.2 权重如何量化 / 反量化

【源码确认】核心是 `quantize_state_dict`（`:217-294`），在 `from_float` 里被调用：

1. 遍历 `module.state_dict()`，从 key `ebc.embedding_bags.t1.weight` 解析出表名（`splits[-2]`，`:227-232`）。
2. 行数可被 `table_name_to_num_embeddings_post_pruning` 覆盖（`:237-238`），非 meta 时会真的截断 `tensor[:num_rows, :]`（`:262-263`）。
3. **meta 设备分支**（`:243-260`）：只造形状正确的空 uint8 张量，`(num_rows, dim*num_bits//8)`；INT8/INT4/INT2 额外造 `(num_rows, 4)` 的 `scale_shift`。这让"先在 meta 上构建量化模型再物化"成为可能。
4. **真实量化分支**（`:261-291`）：
   - `FP16`：float→half 后 `.view(torch.uint8)`；
   - `FP32`：half→float 后 `.view(torch.uint8)`；
   - 其余（INT8/INT4/INT2…）：`torch.ops.fbgemm.FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf(tensor, num_bits)`（`:274-278`）；
   - 非 float/float16 输入直接 `raise Exception(f"Unsupported dtype: {tensor.dtype}")`（`:280`）。
5. **scale/bias 拆分**：INT8/INT4/INT2 时 `quant_res[:, :-4]` 是权重、**最后 4 列是 scale+shift**（`:281-289`）。这正是 `split_embedding_weights_with_scale_bias(split_scale_bias_mode=2)` 能在运行时把 qscale/qbias 拆出来的原因——它们在量化时就被拼在每行尾部。
6. 非 float dtype 时 `scale_shift = None`（`:291`）。

**反量化**发生在 TBE kernel 内部：`output_dtype` 参数决定查表结果是 FP32/FP16 还是保持量化态（`:453`）。查表后若输出是 `quint4x2`，需要 `_maybe_quint4x2_to_int8` 重新解释为 uint8（`torchrec/modules/utils.py:27-47`）——docstring 说明原因：quint4x2 是 sub-byte dtype，`torch.split`/`torch.cat`/H2D copy 和下游 dequant kernel 都不接受；**注意函数名是 load-bearing 的**，下游 fx graph pass 靠这个 op 名来启用 on-device INT4 dequant 分派（`modules/utils.py:44-47`）。

`_update_embedding_configs`（`:306-326`）决定每张表最终的 `data_type`：`QuantConfig.per_table_weight_dtype` 优先，否则用 `quant_config.weight().dtype`；同时把 pruning 后的行数写进 `config.num_embeddings_post_pruning`。

### 4.3 int8 / int4 kernel 的选择

【源码确认】选择链条：

```
torch.dtype  --dtype_to_data_type-->  DataType  --data_type_to_sparse_type-->  fbgemm SparseType  -->  TBE kernel
```

- `dtype_to_data_type`（`torchrec/modules/embedding_configs.py:82-100`）：`torch.quint8/qint8/int8 → INT8`，`torch.quint4x2 → INT4`，`torch.quint2x4 → INT2`。
- `data_type_to_sparse_type`（`embedding_configs.py:136-152`）：`INT8` **和** `UINT8` 都映射到 `SparseType.INT8`；`INT4 → SparseType.INT4`；`INT2 → SparseType.INT2`；另有 `FP32/FP16/BF16/NFP8`。非法值抛 `ValueError`。
- `DATA_TYPE_NUM_BITS`（`embedding_configs.py:70-79`）给出每种类型的比特数，量化时的输出宽度 `(dim*num_bits)//8` 由它决定。

**默认量化 dtype 是 int8**：`torchrec/inference/modules.py:115` `DEFAULT_QUANTIZATION_DTYPE: torch.dtype = torch.int8`。要 int4 需要显式传 `quantization_dtype=torch.quint4x2` 或用 `per_table_weight_dtype` 逐表指定（`inference/modules.py:373-380`）。

【设计推断】"kernel 选择"在 TorchRec 侧实际上就是 **SparseType 的选择**：FBGEMM 的 `IntNBitTableBatchedEmbeddingBagsCodegen` 按每张表的 SparseType 在内部选择 int8/int4/int2 反量化 kernel，TorchRec 只负责把 dtype 映射过去，并把 `row_alignment`（默认 16，`quant/embedding_modules.py:125`）传给 kernel 以保证内存对齐。

### 4.4 `QuantEmbeddingCollection`（序列 embedding）

【源码确认】`:753-1109`。与 EBC 的差异：

- 分组 key 更细：`(data_type, use_virtual_table, enable_embedding_update, grouped_int4_group_size)`（`:810-829`），因为 EC 用 `PoolingMode.NONE`（`:869`），需要按 dtype / 虚拟表 / 更新开关 / int4 group size 拆分 TBE。
- **所有表必须同 `embedding_dim`**，否则 `ValueError`（`:804-809`）。
- `grouped_int4_group_size` 只支持由 `KVEmbeddingInference` 服务的虚拟表（`:878-886`）。
- `forward` 走 `_forward_lookup`（`:969-1046`）：额外做 `_apply_maybe_quint4x2_to_int8`（`:1015`）、`_get_batching_hinted_output`（`:1016-1022`）、`construct_jagged_tensors_inference`（`:1024-1031`）把 2D 输出拆回 `Dict[str, JaggedTensor]`。
- `forward_with_cache_hits`（`:964-967`）只对 `KVEmbeddingInference` 有效，否则 `ValueError`（`:1009-1010`）。
- `MODULE_ATTR_REMOVE_STBE_PADDING_BOOL`（`:1023`）控制是否按 lengths 去掉 padding。

### 4.5 `quant/utils.py`：fx 路径与 device 迁移

【源码确认】`quant/utils.py:23-59` `populate_fx_names`：给**未注册**的 lookup 模块手工打 `_fx_path`，让 `torchrec.fx.Tracer.path_of_module`（`fx/tracer.py:130-140`）能定位它们。量化 EBC 走 `emb_module.<table1>,<table2>`；sharded 版本逐层展开到 `embedding_lookup.sharding_{i}.rank_{r}.group_{g}.tbe`。

`meta_to_cpu_placement`（`:72-116`）：把 `device.type == "meta"` 的量化 EBC/EC **重建**成 CPU 版本（DMP 包装时先取 `.module` 读、`.dmp_wrapped_module` 写，`:73-77`）。注意重建时**没有传 `table_name_to_quantized_weights`**，即权重会被重新 `initialize_weights()`——所以这个函数只适用于"占位/形状准备"阶段，不适用于已加载权重的模型。

### 4.6 `quant_state.py`（distributed 侧，仅接口说明）

【源码确认】`torchrec/distributed/quant_state.py`（654 行）负责**分片量化模块**的 state_dict 视图：

- `ShardedQuantEmbeddingModuleState._initialize_torch_state`（`:103-`）维护三套映射：`_table_name_to_local_shards` / `_table_name_to_sharded_tensor`（weight），以及 `_qscale` / `_qbias` 两套。
- 它**只在 `quant_state_dict_split_scale_bias` 模式下工作**（`:110-114` 断言 `tables_weights_prefix` 为 `embedding_bags` 或 `embeddings`）。
- weight 来自 `tbe.split_embedding_weights_with_scale_bias(split_scale_bias_mode=2)`（`:147`），INT4/INT2 同样包成 `UInt4Tensor`/`UInt2Tensor`（`:150-153`）。
- **qscale/qbias 必须同时存在或同时为 None**，否则 `RuntimeError`（`:179-185`）。
- RW 分片用 `ShardedTensorBase`，**CW 分片用 `List[Tensor]`**（注释 `:189-190`："For CW - List[Tensor] that logically corresponds to the same unsharded Tensor, but present on each sharded rank"）。
- 另有 `post_state_dict_hook`（`:57`）、`sharded_tbes_weights_spec`（`:444`）、`get_bucket_offsets_per_virtual_table`（`:397`）等导出辅助。

---

## 5. 推理打包、预测与 C++ 服务

### 5.1 两条打包路线

【源码确认】`torchrec/inference/README.md:4-6` 明确区分：

- **现行方案**（`torchrec/inference/`）：`torch.fx` 捕获图 + `TorchScript` 执行 + C++ 加载；
- **旧方案**（`torchrec/inference/inference_legacy/`）：`torch.package` 打包 + `torch.deploy` 多解释器绕 GIL。`README.md` 直言后者 "old and deprecated"，仅保留参考。

### 5.2 `PredictFactory` / `PredictModule` 抽象

【源码确认】`torchrec/inference/modules.py`：

- `PredictFactory`（`:190-264`）是抽象工厂，5 个抽象方法：
  - `create_predict_module()`（`:195-203`）：返回**已分片、已分配权重**的模型，且 `state_dict()` 必须与 `TransformModule.transform_state_dict()` 对齐；假定 `init_process_group` 已调用；
  - `batching_metadata()`（`:205-210`）：输入名 → `BatchingMetadata`，供批处理用；`BatchingMetadata`（`:176-187`）注释强调 "should be kept in sync with the C++ definition"；
  - `result_metadata()`（`:220-225`）：结果类型字符串，供结果切分；
  - `run_weights_independent_tranformations()`（`:227-235`）：与权重无关的变换（fx tracing、模型切分）；
  - `run_weights_dependent_transformations()`（`:237-244`）：与权重相关的变换（lowering 到后端）。
  - 两个默认实现：`qualname_metadata()`（`:246-250`）、`model_inputs_data()`（`:260-264`）；各有一个 `*_json()` 序列化版本（`:212-218`、`:252-258`）方便 C++/torch::deploy 解析。
- `PredictModule`（`:267-322`）：包装真实模块的推理外壳。`forward`（`:308-312`）在 `torch.inference_mode()` 下调 `predict_forward`，device 惰性从当前 CUDA 设备取（`:309-310`）；构造时强制 `self._module.eval()`（`:296`）。`state_dict` 被重写为直接转发给内层模块（`:314-322`）。

### 5.3 `quantize_inference_model`：模块替换

【源码确认】`inference/modules.py:373-488`：

1. `quantization_mapping` 默认 `DEFAULT_QUANT_MAPPING`（`:106-113`），由 `trim_torch_package_prefix_from_typename(torch.typename(...))` 生成 key——`trim_torch_package_prefix_from_typename`（`:75-79`）剥掉 `<torch_package_x>.` 前缀，因此**从 torch.package 加载的模型也能被正确匹配**。
2. 遍历 `named_modules()`，按 typename 匹配：
   - 命中映射 → 记入 `additional_qconfig_spec_keys` / `additional_mapping`（`:454-456`）；
   - 命中 `FEATURE_PROCESSED_EBC_TYPE` → 走 `_quantize_fp_module`（`:417-446`），**直接模块替换**而非 `quantize_dynamic`，因为 FP-EBC 含 feature processor，量化 dtype 可能不同（`fp_weight_dtype` 参数，`:377`）。
3. `quant_prep_enable_register_tbes`（`:470`）与 `quant_prep_enable_cache_features_order`（`:471-473`）打开 TBE 注册与特征顺序缓存。
4. `quantize_embeddings`（`:138-168`）构造 `QuantConfig(activation=PlaceholderObserver(output_dtype), weight=PlaceholderObserver(dtype), per_table_weight_dtype)`，然后 `torch.quantization.quantize_dynamic(module, qconfig_spec, mapping, inplace=True)`。

`quantize_dense`（`:325-351`）：非 embedding 子模块只支持 `torch.half`（否则 `NotImplementedError`，`:346-348`），转 half 后注册 `quantize_feature` 作为 forward pre-hook（`:122-135`、`:343`），把 FP32/FP64 输入转 half。

`set_pruning_data`（`:354-370`）：把 `tables_to_rows_post_pruning` 挂到模块属性上，供 `from_float` 读取。

### 5.4 `shard_quant_model`：推理分片

【源码确认】`inference/modules.py:491-632`：

- 若给定 `sharding_plan`，直接 `_shard_modules`（`:540-552`）；
- 否则默认约束是 **TABLE_WISE + QUANT kernel**（`:567-573`），表 FQN 从 `module.embedding_bags` 收集（`:561-565`）；
- 拓扑 `hbm_cap` 取 `device_memory_size` 或当前 GPU 总显存（`:575-582`）；
- 规划器用 `EmbeddingShardingPlanner` + `EmbeddingEnumerator` + `[EmbeddingPerfEstimator(is_inference=True), EmbeddingStorageEstimator]` + `FixedPercentageStorageReservation(percentage=0.0)`（`:594-619`），`batch_size` 固定为 1（`:592`）；
- 默认 sharders `DEFAULT_SHARDERS`（`:89-104`）：`QuantEmbeddingBagCollectionSharder` / `QuantEmbeddingCollectionSharder` / `QuantFeatureProcessedEmbeddingBagCollectionSharder`，全部带 `DEFAULT_FUSED_PARAMS`（`:82-87`）：`register_tbes=True`、`quant_state_dict_split_scale_bias=True`、`bounds_check_mode=NONE`、`lengths_to_offsets_lookup=False`。

配套的 `get_table_to_weights_from_tbe` / `assign_weights_to_tbe`（`:635-664`）用于在 TBE 之间搬运权重（`split_embedding_weights` / `assign_embedding_weights`）。

### 5.5 DLRM 端到端：TorchScript 产物

【源码确认】`torchrec/inference/dlrm_predict.py:162-233` 的 `DLRMPredictFactory.create_predict_module` 是完整流水线：

```python
ebc = EmbeddingBagCollection(tables=eb_configs, device=torch.device("meta"))   # 181
module = DLRMPredictModule(ebc, ...)                                          # 183
quant_model = quantize_inference_model(module)                                 # 193
sharder = QuantEmbeddingBagCollectionSharder(fused_params={
    **DEFAULT_FUSED_PARAMS, FUSED_PARAM_BOUNDS_CHECK_MODE: BoundsCheckMode.WARNING})  # 196-204
sharded_model, _ = shard_quant_model(quant_model, compute_device=device,
                                     sharding_device=device, sharders=[sharder])      # 205-210
sharded_model(batch)                                                           # 223  warm-up
tracer = Tracer(leaf_modules=["IntNBitTableBatchedEmbeddingBagsCodegen"])      # 225
graph = tracer.trace(sharded_model); gm = torch.fx.GraphModule(sharded_model, graph)  # 227-228
gm(batch)                                                                      # 230
scripted_gm = torch.jit.script(gm); scripted_gm(batch)                          # 231-232
return scripted_gm
```

要点：

- **meta device 建模**（`:181`）：先在 meta 上建表，量化与分片阶段再物化，避免一次性分配全量显存；
- **bounds check 显式打开为 WARNING**（`:194-202`），注释说明 "Ids come straight from the request, so keep embedding bounds checks on: out-of-range ids are logged and looked up as row 0"——这是推理服务的安全兜底；
- **`leaf_modules=["IntNBitTableBatchedEmbeddingBagsCodegen"]`**（`:225`）：让 fx 把 TBE 当叶子节点，**不 trace 进去**，否则 FBGEMM 内部实现无法符号化；
- 三次 warm-up 调用（`:223`、`:230`、`:232`）分别验证 eager / fx GraphModule / TorchScript 三个阶段都能跑通。

`DLRMPredictModule.predict_forward`（`:109-146`）把 `batch["float_features"]` 和 `batch["id_list_features.lengths"/".values"]` 组装成 `KeyedJaggedTensor`，输出 `{"default": predictions}`，并 `reshape` 成 1D 后 `.to("cpu", non_blocking=True).float()`（`:136-146`）。

### 5.6 `dlrm_packager.py`：产物格式

【源码确认】`dlrm_packager.py:74-107`：

```python
args.batch_size = 10; args.num_embedding_features = 26
batch = create_training_batch(args)                     # RandomRecDataset 造样本
model_config = DLRMModelConfig(..., sample_input=batch)
script_module = DLRMPredictFactory(model_config).create_predict_module(world_size=1)
script_module.save(args.output_path)                    # -> /tmp/model.pt
```

注意 `create_predict_module` 的签名是 `(self, world_size: int, device: str)`（`dlrm_predict.py:162`），但 `dlrm_packager.py:104` 只传了 `world_size=1`——**`device` 是必填位置参数，这里会 TypeError**。【源码确认】这是当前源码中一个实际存在的不一致（`README.md:46` 的 `python3 dlrm_packager.py --output_path /tmp/model.pt` 命令在当前代码下无法跑通）。见第 13 节。

产物就是 **`torch.jit.save` 的 TorchScript archive**（`.pt`），C++ 侧用 `torch::jit::load` 加载。

### 5.7 `server.cpp`：C++ gRPC 服务

【源码确认】`torchrec/inference/server.cpp`：

- `main`（`:133-179`）：`argc != 2` 直接退出（`:136-139`）；`torch::jit::load(argv[1])` 失败则报错退出（`:144-150`）；`torch::NoGradGuard` + `module.eval()`（`:152-153`）；用 dummy 输入做一次 sanity forward（`:155-174`）；最后 `RunServer`。
- `PredictorServiceHandler::Predict`（`:50-106`）：
  - 从 `float_features.values()` 的字节数反推 batch size：`blob.size() / (4 * numFloatFeatures)`（`:60-61`，`NUM_BYTES_FLOAT_FEATURES=4`，`:30`）；
  - `torch::from_blob` 零拷贝构造 float32 / int32 张量（`:65-68`、`:81-88`）；
  - `assert(batchSize == lengthsBlob.size() / (4 * numIdListFeatures))`（`:77-79`）；
  - 三个张量全部 `.to(torch::kCUDA)`（`:90-92`），装进 `c10::Dict<std::string, at::Tensor>`；
  - `module_.forward(input).toGenericDict().at("default").toTensor()`（`:97-98`），把结果写进 `reply->predictions()["default"]`（`:100-104`）。
- `RunServer`（`:112-131`）：`grpc::EnableDefaultHealthCheckService(true)` + reflection 插件 + `InsecureServerCredentials` + `server->Wait()`。

【源码确认】`server.cpp` 的 sanity check 用 `torch::kLong` 构造 lengths/values（`:161-166`），而 `Predict` 路径用 `torch::kInt32`（`:81-88`）——两处 dtype 不一致，说明 sanity check 并不覆盖真实请求路径的 dtype 组合。

`include/torchrec/inference/` 下的 13 个头文件（`Batching.h`、`GPUExecutor.h`、`ShardedTensor.h` 等）**当前 `server.cpp` 一个都没 include**（`:9-28` 只 include 了 absl / grpc / torch / 生成的 pb.h）。它们属于更完整的多 GPU 推理框架骨架，但尚未接入示例 server。

### 5.8 协议与客户端

【源码确认】`protos/predictor.proto`（46 行）：

- `SparseFeatures{num_features, lengths(bytes), values(bytes), weights(bytes)}`（注释标注 `int32: T x B` / `T x B x L (jagged)`）；
- `FloatFeatures{num_features, values(bytes)}`；
- `PredictionRequest{batch_size, float_features, id_list_features, id_score_list_features, embedding_features, unary_features}`；
- `PredictionResponse{map<string, FloatVec> predictions}`；
- `service Predictor { rpc Predict(PredictionRequest) returns (PredictionResponse) {} }`，注释 "Synchronous for now"。

【源码确认】`client.py:34-62` 把 `Batch` 序列化：dense→`FloatFeatures`，sparse→`SparseFeatures`（`values`/`lengths` 各自 `tensor.cpu().numpy().tobytes()`），其余三个特征类型传 `num_features=0` 的空消息；`:115-118` 建立 `grpc.insecure_channel` 并打印 `response.predictions["default"].data`。

注意 `client.py` **没有** protoc 生成步骤，依赖 `README.md:56` 的 `python -m grpc_tools.protoc -I protos --python_out=. --grpc_python_out=. protos/predictor.proto` 产出 `predictor_pb2` / `predictor_pb2_grpc`；文件末尾 `:120-121` 还留了一段重复的 `if __name__ == "__main__": logging.basicConfig()` 死代码。

### 5.9 `state_dict_transform.py`：跨 rank 汇聚

【源码确认】三个函数：

- `state_dict_gather`（`:18-39`）：对 `dst` 中的每个 key，从 `src` 取值；`ShardedTensor` 用 `.gather(out=dst if rank==0 else None, dtype=dst.dtype)`，普通张量 `copy_`，其它类型 `ValueError`。
- `state_dict_all_gather_keys`（`:42-61`）：`dist.all_gather_object` 收集所有 rank 的 key，去重后 `sorted`——保证所有 rank 后续遍历顺序一致。
- `state_dict_to_device`（`:64-108`）：先 all-gather keys，再逐 key 搬 device；`ShardedTensor` 用 `Shard.from_tensor_and_offsets` 重建；**本 rank 没有该 key 时构造一个空 `ShardedTensor._init_from_local_shards([], [], process_group=pg)`**（`:100-107`），注释说明这是为了 table-wise 分片下仍能参与 full-sync。

### 5.10 `model_packager.py`：torch.package 路线

【源码确认】`model_packager.py`（123 行）是 `PredictFactoryPackager`：

- 常量：`LOADER_MODULE = "__module_loader"`、`LOADER_FACTORY = "MODULE_FACTORY"`、`CONFIG_MODULE = "__configs"`（`:18-25`）；`LOADER_CODE` 模板 `import %PACKAGE%\nMODULE_FACTORY=%PACKAGE%.%CLASS%`（`:20-24`）。
- `save_predict_factory`（`:61-92`）：`PackageExporter(output, importer=package_importer)` → `set_extern_modules` / `set_mocked_modules`（子类实现）→ `pe.extern(["sys"])` + `pe.intern("**")`（`:81-82`）→ `extra_files` 按 `str`/`bytes` 分别 `save_text`/`save_binary`，其它类型 `ValueError`（`:83-89`）。
- `_save_predict_factory`（`:94-123`）：剥掉 `<torch_package_x>` 前缀（`:106-108`）→ `save_source_string(LOADER_MODULE, code)`（`:113`）→ configs 按 str/pickle 分别 `save_text`/`save_pickle`（`:116-120`）→ `pe.save_module(predict_factory.__module__)`（`:123`）。
- `load_config_text` / `load_pickle_config`（`:37-46`）依赖 Meta 内部的 `torch_package_importer`（`:30-34` try-import，OSS 下不可用）。

【源码确认】`torchrec/inference/inference_legacy/model_packager.py` 的前 60 行与新版**逐字相同**——说明 `model_packager.py` 是从 legacy 目录原样搬过来的，仍然服务于 torch.package 路线，与当前 README 描述的 fx+TorchScript 路线并不耦合。

---

## 6. IR 序列化与 fx / pt2 支持

### 6.1 `torchrec/ir`：把模块导出为可复现 schema

**问题**：`torch.export` 无法直接处理 `EmbeddingBagCollection` 这类含 Python 逻辑 + 大量小张量的模块；导出图里会充满 pytree flatten/unflatten 和逐表查找。

**方案**：**封装（encapsulate）→ 导出 → 解封装（decapsulate）**。

【源码确认】`ir/serializer.py:161-239` 的 `JsonSerializer`：

```python
@classmethod
def encapsulate_module(cls, module):                      # 192-213
    typename = qualname(module)
    serializer = cls.module_to_serializer_cls[typename]   # 未注册 → ValueError
    metadata_dict = serializer.serialize_to_dict(module)
    raw_dict = {"typename": typename, "metadata_dict": metadata_dict}
    ir_metadata_tensor = torch.frombuffer(json.dumps(raw_dict).encode(), dtype=torch.uint8)
    module.register_buffer("ir_metadata", ir_metadata_tensor, persistent=False)  # 211
    serializer.swap_meta_forward(module)                   # 212
    return serializer.children(module)

@classmethod
def decapsulate_module(cls, module, device=None):         # 216-239
    raw_bytes = module.get_buffer("ir_metadata").numpy().tobytes()
    raw_dict = json.loads(raw_bytes.decode())
    module = serializer.deserialize_from_dict(raw_dict["metadata_dict"], device, module)
```

关键点：

- **元数据以 `uint8` buffer 形式随图一起走**（`:208-211`），`persistent=False` 所以不进 `state_dict`；
- **`ir_metadata` buffer 的存在是"可解封装模块"的唯一判据**（`ir/utils.py:188-190`）；
- `swap_meta_forward` 把模块 forward 换成只调用自定义算子的 meta 版本。

【源码确认】三个 meta forward（`serializer.py:94-158`）：

| 模块 | 替换的 forward | 自定义算子 |
| --- | --- | --- |
| `EmbeddingBagCollection` | `ebc_meta_forward`（`:94-111`） | `torch.ops.torchrec.ir_emb_lookup(arg_list, batch_size, dims)` |
| `FeatureProcessedEmbeddingBagCollection` | `fpebc_meta_forward`（`:114-132`） | 同上 |
| `KTRegroupAsDict` | `kt_regroup_meta_forward`（`:135-158`） | `torch.ops.torchrec.ir_kt_regroup(arg_list, batch_size, out_lengths, dtype=dtype)` |

`arg_list` 固定为 `[values, weights_or_none, lengths_or_none, offsets_or_none]`（`:100-105`），注释说明若要把权重带上需 `+ [bag.weight for bag in self.embedding_bags.values()]`。

【源码确认】`ir/utils.py:54-132` 注册了 4 个 custom op，每个都配 `@torch.library.register_fake`：
- `torchrec::ir_emb_lookup`（`:54-69`）
- `torchrec::ir_kt_regroup`（`:72-93`）
- `torchrec::ir_dynamic_batch_emb_lookup`（`:96-114`）——fake 实现用 `torch.library.get_ctx().new_dynamic_size()` 造**动态 batch 维**（`:112`）
- `torchrec::ir_tbe_lookup`（`:117-132`）

它们的 eager impl 只返回 `torch.empty(batch_size, dim, device=device)` 占位（`:60`），真实计算在解封装后由真模块完成。

【源码确认】5 个已注册序列化器：`EBCJsonSerializer`（`:242-296`）、`PWMJsonSerializer`（`:299-323`）、`PWMCJsonSerializer`（`:326-357`）、`FPEBCJsonSerializer`（`:360-412`）、`KTRegroupAsDictJsonSerializer`（`:415-463`），每个都在文件末尾把自己注册进 `JsonSerializer.module_to_serializer_cls[qualname(...)]`。

`qualname`（`ir/utils.py:37-41`）返回 `type(m).__module__ + "." + type(m).__qualname__`，是注册表的 key 形式。

`get_deserialized_device`（`serializer.py:80-91`）：反序列化时若显式传了 device 且与元数据里的 device **type 不同**，打 warning 并以传入的为准——允许"导出在 cuda、加载到 cpu"。

### 6.2 遍历封装与图修复

【源码确认】`encapsulate_ir_modules`（`ir/utils.py:135-164`）：当前模块在注册表里就封装它并返回 `serializer.children(module)`（**不再下钻**）；否则递归所有 `named_children()`。返回 `preserve_fqns` 列表——这个列表要传给 `torch.export(..., preserve_module_fqns=...)`，否则 buffer 会被内联掉。

`decapsulate_ir_modules`（`:167-201`）**先递归子模块再处理自己**（`:178-185`），保证父模块拿到的是已解封装的子模块。

**解封装后还有一串图修复**，`decapsulate_and_fixup_ir_modules`（`:1078-1124`）是推荐入口，docstring 列了 9 步：

1. `_capture_tbe_arg_mappings`（`:666`）——记录 TBE 参数映射；
2. `_capture_kt_regroup_dims`（`:756`）——记录 regroup 维度；
3. `trim_call_module_args`（`:820`）——裁掉多余 call_module 参数（**必须在 pytree 剪枝之前**）；
4. `decapsulate_ir_modules(..., finalize_interpreter_modules=False, short_circuit_pytree_ebc_regroup=False)`；
5. `_short_circuit_pytree_ebc_regroup`（`:335-376`）；
6. `InterpreterModule.finalize()`；
7. `_reorder_tbe_args`（`:911`）；
8. `_replace_kt_regroup_modules`（`:999-1051`）；
9. `trim_call_module_args` + `remove_metadata_assertions`（`:1054-1075`）+ `module.finalize()`。

其中：

- **pytree 剪枝**（`prune_pytree_flatten_unflatten`，`:379-470`）：删除 EBC 输出侧 `tree_flatten_spec` 与 KTRegroup 输入侧 `tree_unflatten`。`_short_circuit_pytree_ebc_regroup`（`:335-376`）会先检查 EBC 与 KTRegroupAsDict 是否成对出现——只有 EBC 没有 regroup 会打 warning "Expect perf impact"（`:363-368`）；有 regroup 但不在图里也会 warning（`:354-358`）。剪枝时对节点形状有严格 assert（`:423-437`、`:451-463`），不满足会直接失败。
- **`_SimpleTensorRegroup`**（`:478-559`）：pytree 被剪掉后，父图传给 KTRegroupAsDict 的是**融合后的普通张量**而不是 `List[KeyedTensor]`，所以要换成用 `torch.split` 实现的替身。它支持 1~2 个输入张量（两个时先 `cat`，`:536`）、支持 `used_indices` 只返回被用到的输出（`:553-554`）、单输出时直接返回张量而非 tuple（`:557-558`）；维度对不上时会按比例缩放 splits（`:544-550`）。
- `_is_pytree_pruned`（`:953-996`）通过在输入链上找 `tree_unflatten`（最多回溯 5 层）判断是否真的剪过枝，避免误替换。
- `remove_metadata_assertions`（`:1054-1075`）删除 `_assert_tensor_metadata` 节点——docstring 说明原因：导出时基于 fake tensor 插入的断言，在解封装后可能与真实张量元数据不符（例如 `ir_tbe_lookup` 的 fake impl 与真实 TBE 的 dtype 差异）。

### 6.3 `mark_dynamic_kjt`：动态形状

【源码确认】`ir/utils.py:217-296`。给 KJT 的 values/weights/lengths/offsets 打 `torch.export` 动态维：

- `vlen` 默认 `min=2`（`:256-259`），注释说明两个原因：空 KJT 会被 pad 到 2；避免基于观测 batch size 加 guard 时的约束冲突。
- **values 为空时会被替换成 `torch.ones(2)`**（`:262-269`），因为 0-size 动态形状会让 `torch.export` 报错。
- `variable_length=True` → lengths 标 `llen`，offsets 标 `llen+1`（`:273-278`）；
- `variable_batch=True`（**只能与 `variable_length=False` 搭配**，`:279-295`）→ lengths 标 `batch_size * num_keys`，offsets 标 `batch_size * num_keys + 1`；
- `_get_dim`（`:204-210`）用全局 `DYNAMIC_DIMS` 计数器给同名 dim 加后缀，避免重名。

### 6.4 `torchrec/fx`：自定义 Tracer

【源码确认】`fx/tracer.py:27-140`，`Tracer(torch.fx.Tracer)` 覆盖了 4 个方法：

| 方法 | 作用 | 源码 |
| --- | --- | --- |
| `is_leaf_module` | 把 `_leaf_modules` 里的类名（如 `IntNBitTableBatchedEmbeddingBagsCodegen`）当叶子 | `:42-48` |
| `trace` | DMP 包装时替换 forward 签名；维护全局 `_is_fx_tracing_flag` | `:50-93` |
| `create_arg` | 支持 `NoWait`（生成 `call_function` 节点）与 `LazyAwaitable`（**提前 `wait()`**） | `:95-128` |
| `path_of_module` | 优先用 `mod._fx_path`，让未注册模块（TBE）可 trace | `:130-140` |

**为什么 TorchRec 需要自定义 Tracer**，逐条对应：

1. **KJT / KeyedTensor 是"带 Python 逻辑的数据容器"**，`__init__` 里有大量惰性缓存（`_lengths`/`_offsets`/`_values` 的按需计算）。`torch.fx` 的默认 `create_arg` 遇到非 Tensor 对象会报错或把它们当常量。TorchRec 的做法是把这些容器上的操作包成 `@torch.fx.wrap` 的函数——例如 `quant/embedding_modules.py:128-160` 的 `_get_feature_length` / `_get_kjt_keys` / `_permute_kjt` / `_cat_embeddings` / `_get_unflattened_lengths`，以及 `:87-89` 顶层 `torch.fx.wrap("_get_batching_hinted_output")` / `torch.fx.wrap("len")` / `torch.fx.wrap("_maybe_quint4x2_to_int8")`。这些 wrap 让 fx 把它们记成单个 `call_function` 节点而不是把内部 Python 展开。
2. **`LazyAwaitable` / `NoWait`**：`torchrec/distributed/types.py` 的稀疏输出是异步通信的 Future-like 对象。`create_arg`（`:123-126`）在 trace 时若 `_result is None` 就**立即 `a.wait()`**，把异步变成同步。注释（`:121-122`）坦承这与 eager 下 `LazyAwaitable.wait()` 的时机**不等价**（"Here can be called earlier"），是已知妥协。
3. **TBE 不在 `named_modules()` 里**：量化 EBC 把 `_emb_modules` 放在 `List`（不是 `ModuleList`）中刻意避免自动注册（`quant/embedding_modules.py:381-383`）。`path_of_module` 回退到 `_fx_path`，而 `_fx_path` 由 `quant/utils.py:populate_fx_names` 提前打好。
4. **DMP 包装**：`fx/utils.py:27-125` 的 `dmp_fx_trace_forward` 用 `inspect.signature` + `torch.jit.annotations.try_ann_to_type` 推导参数类型，再用 `exec` 动态生成一个**签名显式、类型标注完整**的 wrapper 函数（`:111-123`）。注释（`fx/tracer.py:65-69`）解释两个原因：fx 无法处理可变参数（`*args`）；tracing 函数时 fx 会用空模块当 root，导致 `path_of_module` / `named_buffers` 出问题。若类型推导失败（`except`，`:105-109`），退化为无标注签名并打印异常，"hoping that jit will infer correct types"。
5. `fx/utils.py:128-151` 还提供 `fx_marker`（在图里插一个"书签"节点供后续 pass 定位）与 `assert_fx_safe`（`@torch.jit.ignore`，仅在非 tracing 时断言，避免污染 TorchScript）。

### 6.5 `torchrec/pt2/checks.py`

【源码确认】核心是回答"我现在是否在编译中"，并在编译时注入 `torch._check` 断言，让 dynamo 能把 Python 条件固化成图内约束：

- 开关：`USE_TORCHDYNAMO_COMPILING_PATH` 全局变量 + `set_use_torchdynamo_compiling_path` / `get_use_torchdynamo_compiling_path`（`:45-55`）。注释（`:71-72`）说明为什么 `is_torchdynamo_compiling` 里不能直接读全局变量——TorchScript 会解析整个方法源码，即使有 `torch.jit.is_scripting()` 守卫。
- `is_torchdynamo_compiling`（`:67-73`）：`torch.jit.is_scripting()` → False；否则 `get_use_torchdynamo_compiling_path() or _is_torchdynamo_compiling()`。
- `is_non_strict_exporting`（`:75-76`）：`not is_torchdynamo_compiling() and is_compiler_compiling()`。
- `is_pt2_compiling`（`:89-90`）：两者之一。
- 4 个检查函数（`:93-136`）全部以 `if torch.jit.is_scripting() or not is_pt2_compiling(): return` 开头——**TorchScript 路径零开销**：
  - `pt2_checks_tensor_slice`：slice 边界非负、不越界、`end >= start`；
  - `pt2_checks_all_is_size`：所有 size ≥ 0；
  - `pt2_check_size_nonzero`：每一维 > 0；
  - `pt2_guard_or_false` / `pt2_guard_or_true`：转发到 `guard_or_false` / `guard_or_true`。
- 兼容性 fallback（`:14-42`）：老 torch 没有 `guard_or_false/guard_or_true` 时退回 `guard_size_oblivious`。长注释说明这个 fallback **实际不会被调用**（老 torch 只存在于反序列化/lowering 后端，那里 `is_pt2_compiling()` 为 False），并且明确指出 `guard_size_oblivious` 不是通用等价物（`guard_or_false` 偏 False、`guard_or_true` 偏 True）；放在模块作用域而不是函数内，是因为 TorchScript 拒绝函数内 import。

### 6.6 `torchrec/pt2/utils.py`

- `kjt_for_pt2_tracing`（`:28-91`）：docstring（`:17-25`）说明目的——KJT 有缓存/惰性计算逻辑，tracing 前必须**丢弃所有缓存**，用最小数据重建 KJT，让所有计算逻辑都出现在图里。实现上用 `torch._dynamo.decorators.mark_static` / `mark_unbacked` 标注维度：inverse_indices 两维 static（`:43-44`、`:70-71`），values 的第 0 维 `mark_unbacked`（`:50`、`:78`）。`convert_to_vb=True` 时会把非 VB 的 KJT 重建成 variable-batch 形式（`:36-59`）。
- `default_pipeline_input_transformer`（`:94-100`）：对 `id_list_features` / `id_score_list_features` 字段做上面的转换。
- `register_fake_classes` / `deregister_fake_classes`（`:103-159`）：为 `fbgemm::AtomicCounter` 和 `fbgemm::TensorQueue` 注册 fake class（含 `__obj_unflatten__`），让 dynamo 能 trace 过 FBGEMM 的 C++ 对象。
- `pt2_compile_callable`（`:162-183`）：装饰 metric 的 `update`/`compute`，仅当 `ref.enable_pt2_compile` 为真时才 `torch.compile`，并把编译产物缓存到 `_{name}_pt2_compiled`。

### 6.7 `torchrec/schema/utils.py`

【源码确认】`is_signature_compatible`（`:38-116`）实现 API 向后兼容判定，规则：

1. 旧签名参数更多 → 直接不兼容（`:55-56`）；
2. 逐位置比较，kind 不同则不兼容，**唯一例外是旧签名该位是 `VAR_KEYWORD`**（`:82-87`，"Any arg can be inserted before `**kwargs` and still maintain BC"）；
3. `POSITIONAL_OR_KEYWORD` 要求**名字、类型标注、默认值**全等（`:91-102`）；
4. `KEYWORD_ONLY` 只要求名字存在于新签名（`:103-109`），顺序可变；
5. 返回值标注用 `_is_annot_compatible`（`:14-35`）递归比较泛型 origin 与 args。

`torchrec/schema/api_tests/` 下 7 个文件对公共 API 做"稳定签名"冻结（每个文件里定义 `Stable*` 类和 `STABLE_*` 常量，再与当前实现比对），覆盖 `optim`（`test_optimizer_schema.py`）、`inference`（`test_inference_schema.py`）、`modules`、`planner`、`jagged_tensor`、`model_parallel`、`embedding_config`。

---

## 7. 内部调用关系

### 7.1 优化器类关系

```mermaid
classDiagram
    class torch_optim_Optimizer {
        +state
        +param_groups
        +step(closure)
        +zero_grad(set_to_none)
    }
    class KeyedOptimizer {
        +Mapping params
        +Mapping state
        +Collection param_groups
        +Dict defaults
        +state_dict()
        +load_state_dict(sd)
        +post_load_state_dict()
        +init_state(sparse_grad_parameter_names)
        +save_param_groups(save)
        +add_param_group(pg)
    }
    class CombinedOptimizer {
        -List~Tuple~ _optims
        +optimizers
        +prepend_opt_key(name, opt_key)
        +set_optimizer_step(step)
        +update_hyper_parameters(d)
    }
    class KeyedOptimizerWrapper {
        -optim_Optimizer _optimizer
        +set_optimizer_step(step)
    }
    class OptimizerWrapper {
        -KeyedOptimizer _optimizer
    }
    class FusedOptimizer {
        <<abstract>>
        +step(closure)
        +zero_grad(set_to_none)
    }
    class EmptyFusedOptimizer
    class GradientClippingOptimizer {
        -GradientClipping _clipping
        -List _replicate_params
        -Dict _sharded_params
        +clip_grad_norm_(scale)
        +compute_total_grad_norm()
        +last_total_grad_norm
    }
    class WarmupOptimizer {
        -List~WarmupStage~ _stages
        -Parameter _warmup_param
        -_set_lr(iter, stage_id)
    }
    class SemisyncOptimizer {
        -KeyedOptimizer _optimizer
        -KeyedOptimizer _global_optimizer
        -Tensor _local_step_counter
        -Tensor _global_step_counter
    }
    class FusedOptimizerModule {
        <<abstract>>
        +fused_optimizer
    }
    class RowWiseAdagrad

    torch_optim_Optimizer <|-- KeyedOptimizer
    torch_optim_Optimizer <|-- RowWiseAdagrad
    KeyedOptimizer <|-- CombinedOptimizer
    KeyedOptimizer <|-- KeyedOptimizerWrapper
    KeyedOptimizer <|-- OptimizerWrapper
    KeyedOptimizer <|-- FusedOptimizer
    KeyedOptimizer <|-- SemisyncOptimizer
    FusedOptimizer <|-- EmptyFusedOptimizer
    OptimizerWrapper <|-- GradientClippingOptimizer
    OptimizerWrapper <|-- WarmupOptimizer
    FusedOptimizerModule ..> KeyedOptimizer : exposes
    CombinedOptimizer o-- KeyedOptimizer : 聚合多个
    OptimizerWrapper o-- KeyedOptimizer : 包装
    SemisyncOptimizer o-- KeyedOptimizer : local + global
```

### 7.2 训练期优化器组装（分布式侧）

```mermaid
flowchart TD
    A[DistributedModelParallel.__init__] --> B["_init_optim (model_parallel.py:666)"]
    B --> C["_fused_optim_impl 递归 named_children"]
    C --> D{是 FusedOptimizerModule?}
    D -- 是 --> E["module_id_cache 去重<br/>(model_parallel.py:681-692)"]
    E --> F["fused_optims.append((path, module.fused_optimizer))"]
    D -- 否 --> C
    F --> G["CombinedOptimizer(optims)"]
    G --> H["params/state/param_groups 合并视图"]
    H --> I["dmp.fused_optimizer"]
    I --> J["外部稠密优化器: KeyedOptimizerWrapper<br/>+ in_backward_optimizer_filter 过滤"]
    J --> K["可选包装: GradientClippingOptimizer<br/>WarmupOptimizer / SemisyncOptimizer"]
```

### 7.3 推理部署流程

```mermaid
flowchart TD
    A["EBC(device=meta) + DLRMPredictModule"] --> B["quantize_inference_model<br/>(inference/modules.py:373)"]
    B --> B1["trim_torch_package_prefix_from_typename 匹配"]
    B1 --> B2["quantize_dynamic + QuantConfig<br/>默认 int8"]
    B2 --> C["shard_quant_model<br/>(inference/modules.py:491)"]
    C --> C1["EmbeddingShardingPlanner<br/>TABLE_WISE + QUANT"]
    C1 --> C2["_shard_modules -> ShardedQuantEBC"]
    C2 --> D["warm-up: sharded_model(batch)"]
    D --> E["Tracer(leaf_modules=[IntNBit...])<br/>.trace()"]
    E --> F["torch.fx.GraphModule"]
    F --> G["warm-up: gm(batch)"]
    G --> H["torch.jit.script(gm)"]
    H --> I["scripted_gm(batch)"]
    I --> J["script_module.save('/tmp/model.pt')"]
    J --> K["C++: torch::jit::load<br/>(server.cpp:146)"]
    K --> L["NoGradGuard + eval + sanity forward"]
    L --> M["gRPC PredictorServiceHandler::Predict<br/>(server.cpp:50)"]
    M --> N["from_blob -> to(kCUDA) -> c10::Dict"]
    N --> O["module.forward -> predictions['default']"]
    O --> P["client.py: grpc PredictorStub.Predict"]
```

### 7.4 IR 序列化 / 反序列化流程

```mermaid
flowchart LR
    subgraph Export["导出前：封装"]
        A1["encapsulate_ir_modules<br/>(ir/utils.py:135)"] --> A2["JsonSerializer.encapsulate_module<br/>(serializer.py:192)"]
        A2 --> A3["register_buffer('ir_metadata')<br/>uint8 JSON"]
        A2 --> A4["swap_meta_forward<br/>-> ir_emb_lookup / ir_kt_regroup"]
        A4 --> A5["mark_dynamic_kjt<br/>(ir/utils.py:217)"]
        A5 --> A6["torch.export(preserve_module_fqns)"]
    end
    subgraph Restore["导出后：解封装 + 修复"]
        B1["decapsulate_and_fixup_ir_modules<br/>(ir/utils.py:1078)"] --> B2["_capture_tbe_arg_mappings<br/>_capture_kt_regroup_dims"]
        B2 --> B3["trim_call_module_args"]
        B3 --> B4["decapsulate_ir_modules<br/>读回 ir_metadata"]
        B4 --> B5["_short_circuit_pytree_ebc_regroup<br/>剪 tree_flatten/unflatten"]
        B5 --> B6["InterpreterModule.finalize"]
        B6 --> B7["_reorder_tbe_args"]
        B7 --> B8["_replace_kt_regroup_modules<br/>-> _SimpleTensorRegroup"]
        B8 --> B9["remove_metadata_assertions"]
    end
    A6 --> B1
```

---

## 8. 与其他模块的交互

| 方向 | 对端 | 交互内容 | 证据 |
| --- | --- | --- | --- |
| optim ← distributed | `model_parallel.py` | DMP 用 `CombinedOptimizer` 聚合所有 `fused_optimizer` | `model_parallel.py:84`、`:666-703` |
| optim ← distributed | `batched_embedding_kernel.py` | `EmbeddingFusedOptimizer` 等继承 `FusedOptimizer`；给权重挂 `_in_backward_optimizers` | `batched_embedding_kernel.py:1888`、`:2349`、`:2404` |
| optim → distributed | `embedding.py` / `embeddingbag.py` | 用 `EmptyFusedOptimizer` 占位、用 `FusedOptimizerModule` 判定 | `embedding.py:124`、`:624`；`embeddingbag.py:144`、`:923` |
| optim → distributed | `sharding_plan.py` | 按 `_in_backward_optimizers` 属性判断参数归属 | `sharding_plan.py:382` |
| quant → modules | `modules/embedding_configs.py` | `data_type_to_sparse_type` / `DATA_TYPE_NUM_BITS` / `QuantConfig` | `quant/embedding_modules.py:36-47` |
| quant → modules | `modules/utils.py` | `_get_batching_hinted_output` / `_maybe_quint4x2_to_int8` / `construct_jagged_tensors_inference` | `quant/embedding_modules.py:64-68` |
| quant → sparse | `sparse/jagged_tensor.py` | KJT / JT / KT / `ComputeKJTToJTDict` | `quant/embedding_modules.py:69-74` |
| quant ← distributed | `quant_embedding.py` / `quant_embeddingbag.py` | `Quant*Sharder`、`ShardedQuant*` | `inference/modules.py:43-47` |
| quant ← distributed | `quant_state.py` | 分片量化 state_dict 视图 | `quant_state.py:100` |
| inference → quant | `quant/embedding_modules.py` | `quant_prep_enable_register_tbes` 等钩子 + 量化模块类 | `inference/modules.py:63-70` |
| inference → planner | `distributed/planner/*` | `EmbeddingShardingPlanner` / `EmbeddingPerfEstimator(is_inference=True)` | `inference/modules.py:33-42`、`:594-619` |
| inference → fx | `fx/tracer.py` | `Tracer(leaf_modules=[...])` | `dlrm_predict.py:25`、`:225` |
| fx → distributed | `distributed/types.py` | `LazyAwaitable` / `NoWait` | `fx/tracer.py:17` |
| ir → modules | `modules/embedding_modules.py` 等 | EBC / FPEBC / PWM / KTRegroupAsDict | `ir/serializer.py:25-40` |
| ir → export | `torch.export` | `Dim` / `ShapesCollection` / `InterpreterModule` | `ir/utils.py:20-22` |
| pt2 → sparse | `sparse/jagged_tensor.py` | `kjt_for_pt2_tracing` 重建 KJT | `pt2/utils.py:15` |
| schema → 全仓 | `inspect.Signature` | 冻结公共 API 签名 | `schema/api_tests/*.py` |

---

## 9. 异常处理与边界条件

### 9.1 优化器

| 条件 | 行为 | 源码 |
| --- | --- | --- |
| `state` 的 key 不是参数对象 | `ValueError("All state keys must be params...")` | `keyed.py:71-78` |
| `load_state_dict` state 条目数不等 | `ValueError("Different parameter count: X vs Y")` | `keyed.py:226-229` |
| 参数不在 checkpoint 中 | `ValueError(f"Parameter {key} not found")` | `keyed.py:233-234` |
| 参数 state 字段数不等 | `ValueError("Different state size: ...")` | `keyed.py:235-238` |
| ShardedTensor / LocalShardsWrapper 的 local shard 数不一致 | `ValueError("Different number of shards ...")`，路径用 `json.dumps(parent_keys)` 定位 | `keyed.py:131-134`、`:149-152` |
| param_group 数量 / key / 大小不匹配 | 三种不同 `ValueError` | `keyed.py:251-280` |
| 调用 `add_param_group` | `NotImplementedError` | `keyed.py:287-288`、`:490-491` |
| `CombinedOptimizer` 参数 key 重复 | `ValueError(f"Duplicate param key {new_param}")` | `keyed.py:353-354` |
| `SemisyncOptimizer` local/global 同名 key 指向不同张量 | `assert` 失败 | `semi_sync.py:136-139` |
| checkpoint 缺 step counter | `RuntimeError("Missing ... step counter(s) in checkpoint.")` | `semi_sync.py:343-347` |
| `RowWiseAdagrad` 遇稀疏梯度 | `RuntimeError("RowWise adagrad cannot be used with sparse gradients")` | `rowwise_adagrad.py:215-216` |
| `state_steps` 不是单元素 tensor | `RuntimeError("API has changed, ...")` | `rowwise_adagrad.py:176-179` |
| `WarmupStage.max_iters` 非递增 | `assert` 失败 | `warmup.py:58-61` |
| `INTERPOLATE` 缺参数或会除零 | `assert` 失败 | `warmup.py:62-73` |

### 9.2 梯度裁剪

| 条件 | 行为 | 源码 |
| --- | --- | --- |
| `VALUE` 裁剪 + 存在 sharded 参数 | `NotImplementedError("clip_grad_value_ for sharded parameters is not supported yet")`；注释说明 "this path is currently not used in any production" | `clipping.py:105-110` |
| `set_step_grad_scale(≠1)` 但 `can_fold_step_grad_scale` 为 False | `ValueError`，提示需要 NORM 裁剪且参数可缩放 | `clipping.py:147-151` |
| 存在 meta 设备参数 | **跳过裁剪**，`_last_total_grad_norm = None`，直接 step | `clipping.py:152-157` |
| 梯度为 `None` 或 `numel()==0` | 过滤掉（避免 `_foreach_norm` 在 inf 范数下对空张量失败） | `clipping.py:167-174`、`:332-341`、`:452-469` |
| `_local_norm_power` 在 inf 范数下全部为空 | 返回 `None`，`_batch_cal_norm` 返回 `tensor(-inf)` | `clipping.py:409-411`、`:438-439` |
| `_coalesce_contiguous_base_tensors` 检测到视图重叠 | 放弃合并，退回原始张量列表 | `clipping.py:479-481` |
| 张量非 contiguous / dtype 不匹配 / base 有 storage_offset | 不参与合并，原样输出 | `clipping.py:513-523` |

### 9.3 量化

| 条件 | 行为 | 源码 |
| --- | --- | --- |
| 表名重复 | `ValueError(f"Duplicate table name {name}")` | `quant/embedding_modules.py:393-396`、`:797-800` |
| pooled 表设置 `grouped_int4_group_size` | `ValueError`（仅 EC 虚拟表支持） | `quant/embedding_modules.py:397-401` |
| 非 `KVEmbeddingInference` 设置 `grouped_int4_group_size` | `ValueError` | `quant/embedding_modules.py:882-886` |
| EC 各表 `embedding_dim` 不一致 | `ValueError` | `quant/embedding_modules.py:804-809` |
| `from_float` 时模块没有 `qconfig` | `assert hasattr(module, "qconfig")` 失败 | `quant/embedding_modules.py:596-598`、`:1054-1056` |
| `quantize_state_dict` 遇非 float/half 权重 | `raise Exception(f"Unsupported dtype: {tensor.dtype}")` | `quant/embedding_modules.py:280` |
| `forward_with_cache_hits` 用在非 KV 表 | `ValueError("Cache hit status requires a KV embedding")` | `quant/embedding_modules.py:1009-1010` |
| MC-EC/MC-EBC 的 `managed_collision_collection` 为 None | `assert` 失败 | `quant/embedding_modules.py:1157-1159`、`:1314-1316` |
| MC 与 EBC 的 embedding config 不一致 | `assert str(...) == str(...)` 失败 | `quant/embedding_modules.py:1165-1167`、`:1322-1324` |
| 分片量化表的 qscale/qbias 只存在其一 | `RuntimeError("Quantized table must provide both qscale and qbias: ...")` | `quant_state.py:179-185` |

### 9.4 推理 / IR

| 条件 | 行为 | 源码 |
| --- | --- | --- |
| 非 embedding 模块 lowering 到非 half | `NotImplementedError("only fp16 is supported for non-embedding module lowering")` | `inference/modules.py:346-348` |
| `extra_files` 值既非 str 也非 bytes | `ValueError(f"Unsupported type {type(v)}")` | `model_packager.py:89` |
| `load_pickle_config` 类型不符 | `assert isinstance(...)` 失败 | `model_packager.py:43-45` |
| `state_dict_gather` / `state_dict_to_device` 遇未知类型 | `ValueError(f"Unsupported tensor {key} type ...")` | `state_dict_transform.py:39`、`:99` |
| `encapsulate_module` 遇未注册 typename | `ValueError(f"Expected typename to be one of ...")` | `ir/serializer.py:196-198`、`:223-226` |
| 模块类型与序列化器声明不符 | `ValueError` | `ir/serializer.py:201-205`、`:235-238` |
| `decapsulate_ir_modules(short_circuit_pytree_ebc_regroup=True)` 但 `finalize_interpreter_modules=False` | `assert` 失败 | `ir/utils.py:194` |
| pytree 剪枝时图节点形状不符 | `assert` 失败 | `ir/utils.py:423-437`、`:451-463` |
| `_SimpleTensorRegroup` 收到 0 或 >2 个张量 | `ValueError("_SimpleTensorRegroup expects 1 or 2 tensors, got N")` | `ir/utils.py:532-535` |
| `dmp_fx_trace_forward` 类型推导失败 | `print(f"Exception:{e}")` 后退化为无标注签名 | `fx/utils.py:105-109` |
| `server.cpp` 模型加载失败 | 捕获 `c10::Error`，打印 "Error loading model"，返回 -1 | `server.cpp:145-150` |
| `server.cpp` 参数个数不对 | 打印 usage，返回 -1 | `server.cpp:136-139` |

---

## 10. 性能优化与设计取舍

### 10.1 优化器

| 优化 | 机制 | 代价 / 取舍 | 源码 |
| --- | --- | --- | --- |
| 融合优化器 | 反向内更新，省掉 grad 物化与额外 kernel launch | `step()` 变 no-op，梯度被消费后外部优化器不可见；不能与外部优化器混用同一参数 | `fused.py:17-31` |
| 状态按 key 组织 | 支持 in-place load、免去 re-shard 时的张量重建 | 必须保证 state key 是参数对象（强校验） | `keyed.py:71-78`、`:106-166` |
| RowWise 状态 | 状态从 `(rows, dim)` 压到 `(rows, 1)`，内存省 `dim` 倍 | 不支持稀疏梯度；weight decay 语义与 FBGEMM 稀疏版不同 | `rowwise_adagrad.py:23-29`、`:206-212` |
| 全局范数 fast path | base buffer 合并 + async all_reduce 与计算重叠 | 代码复杂度显著上升；必须保证每 PG 通信入队顺序与慢路径一致 | `clipping.py:498-535`、`:571-654` |
| 64-bit 范数 | `use_64bit_grad_norm` 用 float64 累加 | 通信量翻倍 | `clipping.py:22`、`:412-417` |
| 半同步 | 每 `num_local_steps` 才做一次全局聚合，跨地域带宽需求大降 | 收敛性依赖 global optimizer（DiLoCo 等）的设计；metrics / CPU cache / 全局裁剪尚未实现 | `semi_sync.py:196-201` |
| 稀疏梯度裁剪 | **不做** | 稀疏参数由融合优化器处理，裁剪只覆盖稠密/副本参数 | `clipping.py:332-341`（无 sparse 分支） |

### 10.2 量化与推理

| 优化 | 机制 | 代价 / 取舍 | 源码 |
| --- | --- | --- | --- |
| int8/int4 权重 | 显存与带宽降到 1/4 ~ 1/8 | 精度损失；INT4 输出需 `quint4x2 → uint8` 重解释 | `quant/embedding_modules.py:274-291`、`modules/utils.py:27-47` |
| 表批处理（TBE） | 一次 kernel launch 处理一组表 | 同组必须同 pooling（EBC）/ 同 dtype（EC），表被分组打散 | `quant/embedding_modules.py:402-456`、`:810-887` |
| row alignment | 默认 16 字节对齐 | 对齐浪费少量显存 | `quant/embedding_modules.py:125`、`:454` |
| `cache_features_order` | 首次 forward 计算 permute order 并缓存 | 推理特征顺序必须固定，否则会错 | `quant/embedding_modules.py:537-554` |
| meta device 建模 | 建模/量化/分片阶段不占显存 | 需要后续物化步骤；`meta_to_cpu_placement` 重建时不带权重 | `dlrm_predict.py:181`、`quant/utils.py:72-116` |
| TBE 作为 fx leaf | 不 trace FBGEMM 内部 | 图里是黑盒 call_module，无法进一步融合 | `dlrm_predict.py:225`、`fx/tracer.py:42-48` |
| warm-up 三连 | eager / fx / script 各跑一次 | 启动时间变长，但提前暴露三类错误 | `dlrm_predict.py:223`、`:230`、`:232` |
| C++ `from_blob` | 零拷贝构造输入张量 | blob 生命周期必须覆盖 forward；`.to(kCUDA)` 才真正拷贝 | `server.cpp:65-92` |

### 10.3 IR / fx / pt2

| 优化 | 机制 | 代价 / 取舍 | 源码 |
| --- | --- | --- | --- |
| 元数据塞 buffer | `ir_metadata` uint8 buffer 随图走，`persistent=False` | 需要 `preserve_module_fqns` 防止被内联 | `ir/serializer.py:208-211`、`ir/utils.py:135-164` |
| meta forward | 导出图里只剩 4 个 custom op | 导出图不能直接执行，必须解封装 | `ir/serializer.py:94-158`、`ir/utils.py:54-132` |
| pytree 剪枝 | 删掉 EBC→KTRegroup 之间的 flatten/unflatten | 节点形状必须严格匹配，否则 assert 失败 | `ir/utils.py:379-470` |
| `_SimpleTensorRegroup` | 用 `torch.split` 替代 KeyedTensor 语义 | 维度不匹配时按比例缩放（启发式） | `ir/utils.py:516-559` |
| 删除 metadata assert | 避免 fake/real dtype 差异导致运行时断言失败 | 失去一层元数据校验 | `ir/utils.py:1054-1075` |
| `pt2_checks_*` 提前 return | TorchScript / 非编译路径零开销 | 编译路径上多出 `torch._check` 节点 | `pt2/checks.py:93-136` |
| KJT 重建 | 丢弃缓存，保证图完整 | 重建本身有一次性开销 | `pt2/utils.py:28-91` |

---

## 11. 可扩展点 / 二次开发入口

### 11.1 优化器

1. **自定义 KeyedOptimizer**：继承 `KeyedOptimizer`，实现 `step()` / `zero_grad()`，并保证 `state` 的 key 是参数对象、`state_dict`/`load_state_dict` 无需重写（基类已按 key 处理）。参考 `torchrec/distributed/batched_embedding_kernel.py:1888` 的 `EmbeddingFusedOptimizer`。
2. **自定义优化器包装器**：继承 `OptimizerWrapper`，只需覆盖 `step()`；`state_dict`/`load_state_dict` 已自动转发（`keyed.py:493-506`）。
3. **自定义学习率调度**：继承 `WarmupOptimizer` 或新增 `WarmupPolicy` 枚举值 + `_get_multiplier` 分支（`warmup.py:83-111`）。
4. **自定义裁剪策略**：`GradientClipping` 枚举 + `step()` 分支（`clipping.py:25-29`、`:160-202`）。
5. **接入新的融合 kernel**：实现 `FusedOptimizerModule`，让 DMP 的 `_fused_optim_impl` 能收集到（`model_parallel.py:680-694`）。

### 11.2 量化

1. **新量化模块**：继承量化 `EmbeddingBagCollection` / `EmbeddingCollection`，实现 `from_float` classmethod（参考 `quant/embedding_modules.py:590-635`）。
2. **新量化 dtype**：在 `DataType` + `DATA_TYPE_NUM_BITS` + `data_type_to_sparse_type` 三处扩展（`modules/embedding_configs.py:70-79`、`:136-152`），并在 `quantize_state_dict` 的分支里决定是否拆 scale/shift（`quant/embedding_modules.py:281-291`）。
3. **自定义 `_maybe_quint4x2_to_int8`**：`QuantEmbeddingCollection._apply_maybe_quint4x2_to_int8`（`:946-950`）是显式留的"可覆盖 seam"，注释说明子类可以换零拷贝变体，但**必须保持 fx op 名不变**。
4. **导出前置钩子**：`quant_prep_*` 系列函数（`:173-214`）是标准的"给模块打属性"入口，可照此新增。

### 11.3 推理

1. **自定义 PredictFactory**：实现 `PredictFactory` 的 5 个抽象方法（`inference/modules.py:190-264`）。`DLRMPredictFactory`（`dlrm_predict.py:149-256`）是最小可用范例。
2. **自定义 PredictModule**：继承并实现 `predict_forward`，把 batch dict 转成模块输入（`inference/modules.py:267-312`）。
3. **自定义 sharder / 分片约束**：`shard_quant_model(sharders=..., constraints=..., partitioner=..., sharding_plan=...)`（`inference/modules.py:491-538`）。
4. **扩展协议**：修改 `protos/predictor.proto` 后需同时更新 `server.cpp` 与 `client.py`；`BatchingMetadata` 的注释提醒必须与 C++ 定义保持同步（`inference/modules.py:179`）。

### 11.4 IR / fx / pt2

1. **新模块序列化器**：继承 `JsonSerializer`，实现 `serialize_to_dict` / `deserialize_from_dict`（可选 `swap_meta_forward` / `_children`），最后注册到 `JsonSerializer.module_to_serializer_cls[qualname(Cls)]`。`ir/tests/test_serializer.py:71` 的 `CompoundModuleSerializer` 是自定义范例。
2. **新 custom op**：用 `@torch.library.custom_op` + `@torch.library.register_fake` 注册（`ir/utils.py:54-132`）。
3. **自定义 fx 叶子**：`Tracer(leaf_modules=[...])`（`fx/tracer.py:38-48`）。
4. **图内书签**：`fx_marker(name, any)` / `is_marker_node(node, name)`（`fx/utils.py:128-145`）。
5. **新的编译期断言**：`pt2/checks.py:93-136` 的模式（先 `is_scripting()/is_pt2_compiling()` 短路，再 `torch._check`）。

---

## 12. 关键源码索引

### 12.1 `torchrec/optim/`

| 符号 | 位置 | 说明 |
| --- | --- | --- |
| `KeyedOptimizer.__init__` | `keyed.py:50-78` | state key 必须是参数对象 |
| `KeyedOptimizer._extract_state_dict_content` | `keyed.py:80-104` | 递归展开 stateful 对象 |
| `KeyedOptimizer._update_param_state_dict_object` | `keyed.py:106-166` | in-place load，分派 ShardedTensor/DTensor/Tensor |
| `KeyedOptimizer.state_dict` | `keyed.py:168-201` | 参数名索引，默认不存 param_groups |
| `KeyedOptimizer.load_state_dict` | `keyed.py:206-285` | 严格校验 + group 按参数名集合匹配 |
| `KeyedOptimizer.init_state` | `keyed.py:290-312` | dummy step 初始化，支持 sparse 梯度 |
| `CombinedOptimizer.__init__` | `keyed.py:328-360` | key 前缀 + 重名检查 |
| `CombinedOptimizer.prepend_opt_key` | `keyed.py:381-385` | `opt_key + "." + name` |
| `CombinedOptimizer.params/state/param_groups` | `keyed.py:387-409` | 每次访问重新合并 |
| `KeyedOptimizerWrapper` | `keyed.py:431-463` | 包装任意 `torch.optim.Optimizer` |
| `OptimizerWrapper` | `keyed.py:466-517` | 装饰器基类，load 后重取引用 |
| `GradientClipping` | `clipping.py:25-29` | NORM / VALUE / NONE |
| `GradientClippingOptimizer.__init__` | `clipping.py:53-110` | 按 PG 分组，VALUE 禁 sharded |
| `GradientClippingOptimizer.step` | `clipping.py:144-205` | meta 短路 + 三种模式分派 |
| `GradientClippingOptimizer.clip_grad_norm_` | `clipping.py:309-329` | 一次 `_foreach_mul_` 缩放 |
| `_compute_total_norm` | `clipping.py:344-400` | 跨 PG 归约 + 设备对齐 |
| `_batch_cal_norm` | `clipping.py:428-449` | all_reduce（MAX/SUM） |
| `_coalesce_contiguous_base_tensors` | `clipping.py:498-535` | FSDP2 base buffer 合并 |
| `_compute_total_norm_fast` | `clipping.py:571-654` | async all_reduce + 顺序保序 |
| `_dedup_to_base_tensors` | `clipping.py:657-671` | **无调用方（死代码）** |
| `in_backward_optimizer_filter` | `optimizers.py:19-34` | 过滤反向内更新参数 |
| Placeholder 优化器 | `optimizers.py:37-167` | `step()` 抛 `NotImplementedError` |
| `RowWiseAdagrad` | `rowwise_adagrad.py:22-155` | 行级状态，`(rows, 1)` |
| `_single_tensor_adagrad` | `rowwise_adagrad.py:194-231` | 禁稀疏梯度；weight decay 差异告警 |
| `SemisyncOptimizer` | `semi_sync.py:32-347` | local/global 合并视图 + 计数器 |
| `WarmupPolicy` / `WarmupStage` | `warmup.py:22-48` | 8 种策略 |
| `_get_multiplier` | `warmup.py:83-111` | 纯函数倍率 |
| `WarmupOptimizer` | `warmup.py:114-183` | 假参数承载状态，先 step 后改 lr |
| `FusedOptimizer` / `EmptyFusedOptimizer` / `FusedOptimizerModule` | `fused.py:17-56` | 反向内更新契约 |
| `apply_optimizer_in_backward` | `apply_optimizer_in_backward.py:16-59` | 已废弃，转发 PT-D |

### 12.2 `torchrec/quant/`

| 符号 | 位置 | 说明 |
| --- | --- | --- |
| `MODULE_ATTR_*` 常量 | `embedding_modules.py:103-125` | 模块属性约定 + `DEFAULT_ROW_ALIGNMENT=16` |
| `quantize_state_dict` | `embedding_modules.py:217-294` | 量化核心；meta 分支 / FBGEMM NBit / 尾 4 列 scale+shift |
| `_update_embedding_configs` | `embedding_modules.py:306-326` | 决定每表 `data_type` 与 pruning 行数 |
| `_fx_trec_unwrap_kjt` | `embedding_modules.py:329-343` | TBE dtype 强制转换 |
| 量化 `EmbeddingBagCollection.__init__` | `embedding_modules.py:357-520` | 按 pooling 分组 + TBE 构造 + buffer 面板 |
| 量化 `EmbeddingBagCollection.forward` | `embedding_modules.py:522-585` | permute / split / TBE / KeyedTensor |
| 量化 `EmbeddingBagCollection.from_float` | `embedding_modules.py:590-635` | 训练态 → 量化态 |
| 量化 `EmbeddingCollection.__init__` | `embedding_modules.py:764-944` | 按 (dtype, vb, update, int4 group) 分组 |
| `_forward_lookup` | `embedding_modules.py:969-1046` | 序列输出 + cache hits |
| `QuantManagedCollisionEmbedding(Bag)Collection` | `embedding_modules.py:1112-1421` | MC 前置重映射 |
| `populate_fx_names` | `utils.py:23-59` | 给未注册 TBE 打 `_fx_path` |
| `meta_to_cpu_placement` | `utils.py:72-116` | meta → CPU 重建（不带权重） |

### 12.3 `torchrec/inference/`

| 符号 | 位置 | 说明 |
| --- | --- | --- |
| `trim_torch_package_prefix_from_typename` | `modules.py:75-79` | 剥 `<torch_package_x>.` 前缀 |
| `DEFAULT_FUSED_PARAMS` | `modules.py:82-87` | 推理 TBE 默认参数 |
| `DEFAULT_SHARDERS` | `modules.py:89-104` | 3 个量化 sharder |
| `DEFAULT_QUANT_MAPPING` / `DEFAULT_QUANTIZATION_DTYPE` | `modules.py:106-115` | 默认 int8 |
| `quantize_embeddings` | `modules.py:138-168` | `quantize_dynamic` 入口 |
| `BatchingMetadata` / `QualNameMetadata` | `modules.py:171-188` | 需与 C++ 同步 |
| `PredictFactory` | `modules.py:190-264` | 5 个抽象方法 |
| `PredictModule` | `modules.py:267-322` | `inference_mode` + 惰性 device |
| `quantize_dense` | `modules.py:325-351` | 非 embedding 模块转 half |
| `quantize_inference_model` | `modules.py:373-488` | 模块替换主流程 |
| `shard_quant_model` | `modules.py:491-632` | 推理分片 |
| `get_table_to_weights_from_tbe` / `assign_weights_to_tbe` | `modules.py:635-664` | TBE 权重搬运 |
| `PredictFactoryPackager` | `model_packager.py:49-123` | torch.package 路线 |
| `DLRMPredictModule` | `dlrm_predict.py:71-146` | batch dict → KJT |
| `DLRMPredictFactory.create_predict_module` | `dlrm_predict.py:162-233` | 量化+分片+fx+script 全流程 |
| `dlrm_packager.main` | `dlrm_packager.py:74-107` | 生成 `.pt` |
| `client.create_request` | `client.py:34-62` | Batch → protobuf |
| `state_dict_gather` / `_all_gather_keys` / `_to_device` | `state_dict_transform.py:18-108` | 跨 rank state_dict |
| `PredictorServiceHandler::Predict` | `server.cpp:50-106` | from_blob + forward |
| `RunServer` / `main` | `server.cpp:112-179` | 加载 + sanity + gRPC |
| `predictor.proto` | `protos/predictor.proto:1-46` | 请求/响应/服务定义 |

### 12.4 `torchrec/ir/` / `fx/` / `pt2/` / `schema/`

| 符号 | 位置 | 说明 |
| --- | --- | --- |
| `JsonSerializer` | `ir/serializer.py:161-239` | 封装/解封装协议 |
| `ebc_meta_forward` / `fpebc_meta_forward` / `kt_regroup_meta_forward` | `ir/serializer.py:94-158` | 三个 meta forward |
| 5 个具体序列化器 | `ir/serializer.py:242-463` | EBC / PWM / PWMC / FPEBC / KTRegroupAsDict |
| `*Metadata` dataclass | `ir/schema.py:17-57` | 可序列化元数据 |
| `SerializerInterface` | `ir/types.py:19-42` | 抽象接口 |
| 4 个 custom op | `ir/utils.py:54-132` | `ir_emb_lookup` / `ir_kt_regroup` / `ir_dynamic_batch_emb_lookup` / `ir_tbe_lookup` |
| `encapsulate_ir_modules` / `decapsulate_ir_modules` | `ir/utils.py:135-201` | 遍历封装/解封装 |
| `mark_dynamic_kjt` | `ir/utils.py:217-296` | KJT 动态维 |
| `_short_circuit_pytree_ebc_regroup` / `prune_pytree_flatten_unflatten` | `ir/utils.py:335-470` | pytree 剪枝 |
| `_SimpleTensorRegroup` | `ir/utils.py:478-559` | 剪枝后的 KTRegroup 替身 |
| `_replace_kt_regroup_modules` | `ir/utils.py:999-1051` | 按 fqn 替换 |
| `remove_metadata_assertions` | `ir/utils.py:1054-1075` | 删 `_assert_tensor_metadata` |
| `decapsulate_and_fixup_ir_modules` | `ir/utils.py:1078-1124` | 9 步修复入口 |
| `Tracer` | `fx/tracer.py:27-140` | 4 个覆盖方法 |
| `symbolic_trace` | `fx/tracer.py:143-168` | 便捷入口 |
| `dmp_fx_trace_forward` | `fx/utils.py:27-125` | 动态生成显式签名 wrapper |
| `fx_marker` / `assert_fx_safe` | `fx/utils.py:128-151` | 图内书签 / 安全断言 |
| `is_pt2_compiling` / `pt2_checks_*` / `pt2_guard_or_*` | `pt2/checks.py:89-136` | 编译期断言 |
| `kjt_for_pt2_tracing` | `pt2/utils.py:28-91` | KJT 去缓存重建 |
| `register_fake_classes` | `pt2/utils.py:103-159` | FBGEMM C++ 对象 fake |
| `pt2_compile_callable` | `pt2/utils.py:162-183` | metric 方法按需编译 |
| `is_signature_compatible` | `schema/utils.py:38-116` | API BC 判定 |

---

## 13. 待验证与未解决问题

| # | 问题 | 状态 | 说明 |
| --- | --- | --- | --- |
| 1 | `dlrm_packager.py:104` 调用 `create_predict_module(world_size=1)`，但 `dlrm_predict.py:162` 的签名是 `(self, world_size: int, device: str)`，`device` 为必填 | 【源码确认】存在 | `README.md:46` 的 `python3 dlrm_packager.py --output_path /tmp/model.pt` 在当前代码下会 `TypeError`。需确认是 packager 漏传还是 factory 签名应给默认值。 |
| 2 | `torchrec/inference/` 能否端到端跑通 | 【待验证】 | 依赖 `fbgemm_gpu`，本机未安装；`import torchrec` 在 `torchrec/distributed/types.py:32` 即失败。 |
| 3 | 量化 EBC 的 `quantize_state_dict` 尾 4 列 scale+shift 的字节布局 | 【待验证】 | `split_embedding_weights_with_scale_bias(split_scale_bias_mode=2)` 是 FBGEMM API，本仓库无实现，无法核对 4 字节的内部切分（scale/shift 各 2 字节 half 是常见约定，但未在本仓库中确认）。 |
| 4 | 稀疏梯度在 `GradientClippingOptimizer` 下的行为 | 【设计推断】 | 代码无 sparse 分支；推断稀疏参数由融合优化器在反向内消费，不进入裁剪。但**未找到显式断言或测试**来保证这一点。 |
| 5 | `_compute_total_norm_fast` 的"每 PG 通信入队顺序一致"保证 | 【源码确认】逻辑存在 | 注释 `clipping.py:584-588` 与 `deferred_pgs` 机制（`:615-629`）明确，但未做运行时验证（本机无多卡）。 |
| 6 | `clipping.py:21` `log_grad_norm` 与 `:657-671` `_dedup_to_base_tensors` 无调用方 | 【源码确认】 | 全仓 Grep 仅命中定义处，疑似遗留死代码。 |
| 7 | `server.cpp` sanity check 用 `kLong`（`:161-166`）而 `Predict` 路径用 `kInt32`（`:81-88`） | 【源码确认】不一致 | 意味着启动自检不能覆盖真实请求的 dtype 组合。 |
| 8 | `torchrec/inference/include/torchrec/inference/*.h`（13 个）未被 `server.cpp` 使用 | 【源码确认】 | 属未接入的框架骨架。 |
| 9 | `client.py:120-121` 重复的 `if __name__ == "__main__": logging.basicConfig()` | 【源码确认】 | 死代码。 |
| 10 | `inference/CMakeLists.txt:14` 硬编码 `/home/paulzhan/torchrec/...` 绝对路径 | 【源码确认】 | 开箱即用性差，`README.md:62` 的 cmake 命令需先改路径。 |
| 11 | `SemisyncOptimizer` 依赖 `global_optimizer._optimizer.global_step(...)` 私有属性 | 【源码确认】 | 隐式契约，无类型检查；仅 `torchrec/optim/tests/test_semi_sync.py:54` 用 Mock 覆盖。 |
| 12 | `meta_to_cpu_placement` 重建量化模块时不传 `table_name_to_quantized_weights` | 【源码确认】 | 会触发 `initialize_weights()`，即**丢弃已有权重**。调用方需自行保证只在占位阶段使用。 |
| 13 | `_SimpleTensorRegroup` 维度不匹配时的比例缩放（`ir/utils.py:544-550`） | 【设计推断】 | 启发式兜底，语义正确性依赖上游 `_capture_kt_regroup_dims` 提供的 dims 准确。 |
| 14 | `decapsulate_and_fixup_ir_modules` 的 9 步顺序依赖 | 【源码确认】 | docstring 明确 "Trim extra call_module args (**needed before pytree pruning**)"，但顺序约束仅靠注释维系，无断言保护。 |
| 15 | `pt2/checks.py:36-42` 的 `guard_size_oblivious` fallback | 【源码确认】注释声明"实际不会被调用" | 属于纯前向兼容垫片；若将来在老 torch 上真的走到编译路径，语义会有偏差。 |
| 16 | `torchrec/quant/embedding_modules.py:78-85` 尝试 import Meta 内部 `torchrec.fb.modules.utils` | 【源码确认】 | OSS 下走 `modules/utils.py` 的 `int_repr()` 拷贝版本；两条路径的 fx op 名一致是下游 pass 的硬依赖。 |
