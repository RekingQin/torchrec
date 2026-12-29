# 工作流：单个训练 step 内的 forward / backward 数据流与控制流

> 分析基准：`/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 标签约定：【源码确认】【运行验证】【设计推断】【待验证】。所有行号来自本次实际读取，未做推断性标注。
> 模块内部细节不在本文展开，见：
> - DMP 骨架与 sharder 契约 → [../modules/distributed-dmp.md](../modules/distributed-dmp.md)
> - 分片策略与通信编排（TW/RW/CW/TWRW/Grid、dist_data） → [../modules/distributed-sharding.md](../modules/distributed-sharding.md)
> - 融合 kernel / lookup / offload → [../modules/distributed-kernels.md](../modules/distributed-kernels.md)
> - 流水线调度与显存复用 → [../modules/distributed-train-pipeline.md](../modules/distributed-train-pipeline.md)
> - 优化器与 fused optimizer → [../modules/optim-quant-inference.md](../modules/optim-quant-inference.md)
> - KJT / JaggedTensor / KeyedTensor → [../modules/sparse.md](../modules/sparse.md)

---

## 0. 范围与前提

本文只回答一个问题：**一个 sharded embedding 模块在一个训练 step 内，数据和控制是怎么流动的**。

【源码确认】本文主线取 **非流水线（plain）路径**，即 `ShardedModule.forward` 的默认三段式（`torchrec/distributed/types.py:1373-1386`）。流水线路径（`torchrec/distributed/train_pipeline/`）只是把 `input_dist` 提前到上一个 batch、并用独立 CUDA stream 跑，从而把本文描述的同一批算子重排；本文在 §7.2、§8 说明差异点，细节交给 `distributed-train-pipeline.md`。

【源码确认】`ShardedEmbeddingBagCollection` **没有**覆写 `forward`（在 `torchrec/distributed/embeddingbag.py` 中 `^    def forward` 无匹配），因此它直接继承 `ShardedModule.forward`。这一点很关键：说明 EBC 的"三段式"是框架强制的，而不是模块自己写的。

【运行验证】本次分析环境未安装 `fbgemm_gpu`（`python -c "import fbgemm_gpu"` 报 `ModuleNotFoundError`），因此所有 FBGEMM 算子（`block_bucketize_sparse_features`、`permute_2D_sparse_data`、`batch_index_select_dim0`、TBE lookup/backward）**只做调用点确认，不做语义验证**，相关结论标【待验证】。

---

## 1. 三段式契约：`ShardedModule`

### 1.1 类型参数与四个抽象方法

【源码确认】`torchrec/distributed/types.py:1295-1450`。泛型签名为 `ShardedModule(CompIn, DistOut, Out, ShrdCtx)`：

| 抽象方法 | 签名 | 语义 | 行号 |
| --- | --- | --- | --- |
| `create_context` | `() -> ShrdCtx` | 每个 forward 新建一个 context | `types.py:1329-1331` |
| `input_dist` | `(ctx, *input, **kwargs) -> Awaitable[Awaitable[CompIn]]` | 数据并行 → 模型并行 | `types.py:1337-1344` |
| `compute` | `(ctx, dist_input: CompIn) -> DistOut` | 本地查表 | `types.py:1346-1348` |
| `output_dist` | `(ctx, output: DistOut) -> LazyAwaitable[Out]` | 模型并行 → 数据并行 | `types.py:1350-1352` |

【源码确认】`ShrdCtx` 被约束为 `Multistreamable`（`types.py:1292`），即 context 必须实现 `record_stream(stream)`（抽象声明在 `torchrec/streamable.py:15-27`）。这是流水线跨 stream 复用 context 时的内存安全前提。

### 1.2 `forward` 的两处 `wait()`

【源码确认】`torchrec/distributed/types.py:1373-1386`：

```python
def forward(self, *input, **kwargs) -> LazyAwaitable[Out]:
    ctx = self.create_context()
    dist_input = self.input_dist(ctx, *input, **kwargs).wait().wait()
    return self.compute_and_output_dist(ctx, dist_input)
```

三点必须说清楚：

1. `input_dist` 返回的是 **双层 awaitable**（`Awaitable[Awaitable[CompIn]]`），所以 `.wait().wait()` 是两次不同语义等待：第一次等 splits 交换，第二次等张量交换（§3.2/§3.3）。
2. `compute_and_output_dist` 的返回值是 `LazyAwaitable`，**不在这里 wait**。真正 wait 的时机被推迟到下游第一次把它当 tensor 用（§5.5）。这就是 TorchRec 在非流水线路径下也能拿到"通信/计算重叠"的主要来源。
3. `compute_and_output_dist` 默认实现就是 `compute` + `output_dist`（`types.py:1362-1371`），但 EBC 覆写了它（`embeddingbag.py:2230-2310`），为的是"每个 sharding 的 lookup 一完成就立刻发起它自己的 output dist"，而不是等所有 lookup 都做完。

### 1.3 `Awaitable` 与 `LazyAwaitable`

【源码确认】`Awaitable`（`types.py:367-384`）：

- 抽象方法只有 `_wait_impl()`（`types.py:371-373`）。
- `wait()` 在 `record_function(f"## {self.__class__.__name__} wait() ##")` 内先调 `_wait_impl()`，再**依次执行 `callbacks`**（`types.py:375-380`）。回调是 mean pooling 等后处理能"自动发生"的机制（§5.6）。

【源码确认】`LazyAwaitable`（`types.py:414-498`）的三条延迟机制：

- `__torch_function__`（`types.py:459-481`）：任何 PyTorch 函数只要参数里出现 `LazyAwaitable`，就先用 `map_aggregate` + `_wait_async` 把它们全部 wait 成真实值再调用。这实现了"模型作者不写 `wait()` 也能自动重叠"。
- `__getattr__`（`types.py:483-498`）：访问任意属性前先 wait。
- 魔术方法批量安装（`types.py:571-609`）：把 `torch.fx.graph.magic_methods` / `reflectable_magic_methods` 全部映射为"先 wait 再运算"。

【源码确认】`_wait_async` 会把结果缓存到 `self._result`（`types.py:446-457`），因此 **wait 是幂等的**；同一 awaitable 多次 wait 只会真正等一次。

【源码确认】`LazyGetItemMixin.__getitem__` 不触发 wait，而是返回 `GetItemLazyAwaitable`（`types.py:533-568`），使得 `kt["feature_name"]` 这种写法也能继续延迟。两个 EBC awaitable 都混入了它（`embeddingbag.py:446`、`embeddingbag.py:528`）。

【源码确认】`NoWait` / `LazyNoWait`（`types.py:387-393`、`501-507`）用于 world_size==1 或同步 collective 场景，直接返回对象。

【源码确认】docstring 自陈的限制（`types.py:428-437`）：一个函数有两个以上 `LazyAwaitable` 参数时，重叠不保证最优；以及只对 PyTorch 函数有效、任意 Python 操作需要自己实现魔术方法。

### 1.4 EBC 的具体类型绑定

【源码确认】`ShardedEmbeddingBagCollection(ShardedEmbeddingModule[KJTList, List[torch.Tensor], KeyedTensor, EmbeddingBagCollectionContext], FusedOptimizerModule)`（`embeddingbag.py:600-609`）：`CompIn = KJTList`（每 sharding 一个本地 KJT）、`DistOut = List[torch.Tensor]`（每 sharding 一个本地 pooled embedding）、`Out = KeyedTensor`（拼接后的数据并行输出）、`ShrdCtx = EmbeddingBagCollectionContext`。

---

## 2. 单 step 时序图

### 2.1 完整时序（Mermaid）

【源码确认】下图每个箭头都能在 §3–§6 找到对应行号。**stream 标注说明**：非流水线路径下 Python 侧不做 stream 切换，全部算子在 current stream 上发起；NCCL 内部会在自己的 comm stream 上执行 collective，因此图中用 `NCCL` 泳道表示"集合通信的实际执行体"，它与 `compute` 泳道的重叠是靠 `async_op=True` + 延后 wait 得到的，而不是 TorchRec 显式建的 stream。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户模型 / DMP
    participant EBC as ShardedEmbeddingBagCollection
    participant ID as input_dist (Tw/RwSparseFeaturesDist)
    participant A2A as KJTAllToAll / SplitsAllToAll
    participant NCCL as NCCL 通信流
    participant LK as GroupedPooledEmbeddingsLookup
    participant TBE as FBGEMM TBE
    participant OD as output_dist (Pooled a2a / ReduceScatter)
    participant AW as EmbeddingBagCollectionAwaitable
    participant AG as autograd engine

    U->>EBC: forward(features)
    EBC->>EBC: create_context() -> EmbeddingBagCollectionContext
    EBC->>EBC: input_dist(ctx, features)  [torch.no_grad()]
    Note over EBC: ① features.permute(_features_order)<br/>② _create_mean_pooling_divisor -> ctx.divisor<br/>③ features.split(_feature_splits)
    loop 每个 sharding type
        EBC->>ID: input_dist(features_by_shard)  [KJT_SPLITS_DIST]
        ID->>ID: (RW only) bucketize_kjt_before_all2all
        ID->>A2A: KJTAllToAll.forward
        A2A->>NCCL: splits a2a (async_op=True)
        A2A-->>EBC: KJTAllToAllSplitsAwaitable
    end
    EBC-->>U: KJTListSplitsAwaitable
    U->>U: .wait()  ← 第 1 次 wait
    Note over U,A2A: KJTListSplitsAwaitable._wait_impl<br/>等 splits a2a，回填 ctx.sharding_contexts.input_splits/output_splits/recat/batch_size_per_rank
    A2A->>NCCL: tensors a2a (lengths/values[/strides][/weights]) (async_op=True)
    A2A-->>U: KJTListAwaitable
    U->>U: .wait()  ← 第 2 次 wait
    Note over U,A2A: KJTAllToAllTensorsAwaitable._wait_impl<br/>等 tensors a2a -> KJT.dist_init(recat) -> _set_sharding_context_post_a2a
    U->>EBC: compute_and_output_dist(ctx, KJTList)
    loop 每个 sharding type
        EBC->>LK: lookup(features)  [LOOKUP]
        LK->>TBE: emb_module(indices, offsets, per_sample_weights, [vbe args])
        TBE-->>LK: local pooled embs
        LK-->>EBC: embs
        EBC->>EBC: lookup.wait_for_forward() (Triton only)
        EBC->>OD: dist(embs, sharding_context)  [OUTPUT_DIST]
        OD->>NCCL: All2All_Pooled_Req / ReduceScatterV_Req (async_op=True)
        OD-->>EBC: PooledEmbeddingsAwaitable(Request)
    end
    EBC-->>U: EmbeddingBagCollectionAwaitable (LazyAwaitable, 未 wait)
    U->>AW: 下游首次把结果当 tensor 用 -> __torch_function__ 触发 wait()
    AW->>NCCL: All2All_Pooled_Wait / ReduceScatterV_Wait -> req.wait()
    AW->>AW: callbacks（_apply_mean_pooling）
    AW-->>U: KeyedTensor
    U->>AG: loss.backward()
    AG->>OD: All2All_Pooled_Wait.backward -> 反向 a2a (async_op=True)
    AG->>OD: All2All_Pooled_Req.backward -> req.wait(), view, div_(world_size)
    AG->>TBE: TBE backward（fused optimizer 在此更新权重）
    AG->>U: 稠密参数 grad 累积 + DDP 分桶 allreduce
    U->>U: optimizer.step()（稀疏侧只 set_learning_rate）
```

### 2.2 控制流要点（对应上图编号）

【源码确认】最容易记错的三条时序：**splits a2a 在 `input_dist()` 调用时就发起**（构造即发，`dist_data.py:703-717`、`1232-1237`）；**tensors a2a 在第 1 次 wait 里才发起**（`dist_data.py:1281-1293` → `dist_data.py:990-1048`）；**最终 pooled 结果的 wait 由下游张量运算隐式触发**（`types.py:459-481`）。lookup 与 output dist 是"逐 sharding 串行、但 output dist 紧跟自己的 lookup"（`embeddingbag.py:2219-2228`、`2245-2269`）。反向是 `Req` / `Wait` 两个 autograd Function 配对（`comm_ops.py:1780-2112`）。其余细节见 §3–§6。

---

## 3. `input_dist` 阶段

### 3.1 EBC.input_dist 逐步拆解

【源码确认】`torchrec/distributed/embeddingbag.py:2023-2120`。执行顺序固定：

1. **TensorDict 归一化**（`embeddingbag.py:2032-2039`）：若输入是 `TensorDict`，按 `_features_order` 取 key 后转 KJT，并置 `_has_features_permute = False`（说明 key 已就序）。
2. **记录 VBE 元信息到 ctx**（`embeddingbag.py:2040-2041`）：
   ```python
   ctx.variable_batch_per_feature = features.variable_stride_per_key()
   ctx.inverse_indices = features.inverse_indices_or_none()
   ```
3. **懒初始化分支**（`embeddingbag.py:2043-2052`）：仅当 `_has_uninitialized_input_dist` 为真（构造函数里置 `True`，`embeddingbag.py:899`）才执行，依次做：
   - `validate_keyed_jagged_tensor(features, self._embedding_bag_configs)`（实现见 `torchrec/sparse/jagged_tensor_validator.py:20-44`，会校验 lengths/offsets 一致性、keys、weights，非法直接 `ValueError`）；
   - `_create_input_dist(features.keys())`（`embeddingbag.py:1819-1840`）；
   - 若 VBE：`_create_inverse_indices_permute_indices(ctx.inverse_indices)`（`embeddingbag.py:1990-2007`）；
   - 若需要 mean pooling：`_init_mean_pooling_callback(features.keys(), ctx.inverse_indices)`（`embeddingbag.py:1842-1890`）。
4. **`torch.no_grad()` 块**（`embeddingbag.py:2054-2118`）：
   - `features.permute(self._features_order, self._features_order_tensor)`（`embeddingbag.py:2055-2062`）——把特征重排成"按目标 rank 分组"的顺序；
   - 若 `_free_features_storage_early`，把**原始** KJT 放进 `ctx.early_releasable_inputs`（`embeddingbag.py:2063-2067`），延迟到所有模块 input_dist 完成后统一释放（§7.3）；
   - `_create_mean_pooling_divisor(...)` → `ctx.divisor`（`embeddingbag.py:2068-2089`）；
   - `features.split(self._feature_splits)`（`embeddingbag.py:2091-2093`）——`_feature_splits` 是"每个 sharding type 拥有多少个特征"；
   - 逐 sharding 调 `input_dist(features_by_shard)`，包在 `EmbeddingEvent.KJT_SPLITS_DIST` 标注里（`embeddingbag.py:2100-2110`），并向 `ctx.sharding_contexts` 追加一个 `EmbeddingShardingContext(batch_size_per_feature_pre_a2a=..., variable_batch_per_feature=...)`（`embeddingbag.py:2112-2117`）。
5. 返回 `KJTListSplitsAwaitable(awaitables, ctx, self._module_fqn, self._sharding_types)`（`embeddingbag.py:2118-2120`）。

【源码确认】`_create_input_dist`（`embeddingbag.py:1819-1840`）决定 `_has_features_permute`：只有当"按 sharding 排好的特征名序列"与"输入 KJT 的 key 序列"**完全相同**时才置 `False`，否则注册 `_features_order_tensor` buffer（`persistent=False`，不污染 state_dict）。

### 3.2 splits all2all（第一阶段）

【源码确认】`KJTAllToAll.forward`（`dist_data.py:1474-1507`）：

- 断言 `len(input.keys()) == sum(self._splits)`（`dist_data.py:1491`）；
- `local_keys = input.keys()[cumsum[rank] : cumsum[rank+1]]`（`dist_data.py:1493-1495`）——本 rank 收到的 key 集合；
- 构造 `KJTAllToAllSplitsAwaitable`，传入 `labels=input.dist_labels()`、`tensor_splits=input.dist_splits(self._splits)`、`input_tensors=input.dist_tensors()`。

【源码确认】**labels / splits / tensors 三者严格对应**（`torchrec/sparse/jagged_tensor.py:3486-3533`）：

| label | splits 含义 | tensor |
| --- | --- | --- |
| `lengths` | `sum(stride_per_key)` per split（batch 维） | `lengths()` |
| `values` | `sum(length_per_key)` per split | `values()` |
| `strides`（仅 VBE） | `key_splits` 本身 | `torch.tensor(stride_per_key())`（pinned + move） |
| `weights`（仅加权） | `sum(length_per_key)` per split | `weights()` |

【源码确认】`KJTAllToAllSplitsAwaitable.__init__`（`dist_data.py:1141-1237`）：

- `_stride_per_rank` 在非 VBE 下初始化为 `[input.stride()] * world_size`（`dist_data.py:1165-1169`）；
- 把每个 splits 列表变成 device tensor；非 VBE 时**额外追加一个 stride 张量**（`dist_data.py:1187-1193`）；
- 构造 `SplitsAllToAllAwaitable`（`dist_data.py:1232-1237`），而后者在 `__init__` 里就把所有 splits tensor `torch.stack(..., dim=1).flatten()` 后 `dist.all_to_all_single(..., async_op=True)` 发出去（`dist_data.py:703-717`）。

【源码确认】`_wait_impl`（`dist_data.py:1239-1293`）：

- `world_size == 1` 时**完全短路**，不发起任何 collective（`dist_data.py:1247`）；
- 等 splits a2a 完成后，VBE 下 `output_splits = output_list`，非 VBE 下 `output_splits = output_list[:-1]` 且 `stride_per_rank = output_list[-1]`（`dist_data.py:1249-1253`）；
- 最后**返回 `KJTAllToAllTensorsAwaitable`**（`dist_data.py:1281-1293`）——注意这里才真正发起第二阶段。

### 3.3 tensors all2all（第二阶段）

【源码确认】`KJTAllToAllTensorsAwaitable.__init__`（`dist_data.py:907-1048`）：

- 先算 `_recat`：`self.__recat = _get_recat(local_split=splits[pg.rank()], num_splits=len(splits), stagger=stagger, device=device, batch_size_per_rank=self._stride_per_rank, cached=self._use_cached_recat)`（`dist_data.py:953-960`）。`_get_recat` 的实现在 `dist_data.py:478-544`，`local_split == 0`（本 rank 不持有任何特征）时返回 `None`。
- `world_size == 1` 直接 return（`dist_data.py:961-962`），不再分配输出缓冲。
- 对每个 `(input_split, output_split, input_tensor, label)` 调 `dist.all_to_all_single(..., async_op=True)`，输出缓冲用 `torch.empty` 预分配（`dist_data.py:1029-1048`）。每个 label 的 a2a 包在 `record_function(f"## all2all_data:kjt {label} ##")` 里（`dist_data.py:1036`）。

【源码确认】`_wait_impl`（`dist_data.py:1086-1120`）：

- `world_size == 1` 时 `self._input.sync()` 后原样返回输入（`dist_data.py:1094-1096`）；
- 否则逐个 `awaitable.wait()`（`dist.Work.wait()` 幂等，`dist_data.py:1098-1102`）；
- 用 `type(self._input).dist_init(keys=..., tensors=self._output_tensors, variable_stride_per_key=..., num_workers=..., recat=self.__recat, stride_per_rank=..., stagger=...)` 组装本地 KJT（`dist_data.py:1104-1112`）。`dist_init`（`jagged_tensor.py:3535-3615`）在 VBE 下会用 `stride_per_rank_per_key` + `asynchronous_complete_cumsum` 算 `length_per_key_tensor`，再用 `_permute_tensor_by_segments` 按 `recat` 重排 lengths/values/weights（`jagged_tensor.py:3581-3601`）。
- 最后**清空 `_output_tensors` / `_awaitables`**，避免 `dist.Work` 持有接收缓冲（`dist_data.py:1114-1119`）。

【源码确认】`clear_inputs()`（`dist_data.py:1050-1070`）是流水线用的提前释放入口：先等所有 a2a 完成，再把输入张量 `storage().resize_(0)`，返回释放字节数。

### 3.4 RW 的 bucketize 在哪一步

【源码确认】`RwSparseFeaturesDist.forward`（`torchrec/distributed/sharding/rw_sharding.py:500-540`）：

```python
(bucketized_features, self.unbucketize_permute_tensor) = bucketize_kjt_before_all2all(
    sparse_features, num_buckets=self._world_size,
    block_sizes=self._feature_block_sizes_tensor, ...)
return self._dist(bucketized_features)
```

- bucketize 发生在 **splits a2a 之前**、input_dist 调用时，属于 CPU 侧发起的一次 GPU kernel；
- `output_permute=self._is_sequence`：只有 sequence（EC）路径才需要 `unbucketize_permute_tensor`，pooled（EBC）路径为 `False`（`rw_sharding.py:530`）；
- `bucketize_pos` 的取值规则：`self._has_feature_processor if weights is None else self._need_pos`（`rw_sharding.py:531-535`）——即"把 bucketize 后的位置塞进 weights 通道"的两种来源；
- `bucketize_kjt_before_all2all`（`embedding_sharding.py:280-365`）底层是 `torch.ops.fbgemm.block_bucketize_sparse_features`，并把 keys 复制 `num_buckets` 份（注释明确说"duplicate keys will be resolved by AllToAll"，`embedding_sharding.py:352-353`）。

【源码确认】TW 路径没有 bucketize：`TwSparseFeaturesDist.forward` 直接 `return self._dist(sparse_features)`（`tw_sharding.py:308-322`）。

### 3.5 两次 wait 之间 ctx 发生了什么

【源码确认】`KJTListSplitsAwaitable._wait_impl`（`embedding_sharding.py:922-944`）：

```python
for i, w in enumerate(self.awaitables):
    with maybe_annotate_embedding_event(EmbeddingEvent.OUTPUT_DIST_WAIT, ...):
        tensors_awaitables.append(w.wait())
_set_sharding_context_intra_a2a(tensors_awaitables, self.ctx)
return KJTListAwaitable(tensors_awaitables, self.ctx)
```

`_set_sharding_context_intra_a2a`（`embedding_sharding.py:799-818`）在 **splits 之后、tensors 之前** 往每个 sharding context 写：

| 字段 | 来源 |
| --- | --- |
| `input_splits` | `awaitable._input_splits["values"]` |
| `output_splits` | `awaitable._output_splits["values"]` |
| `sparse_features_recat` | `awaitable._recat` |
| `batch_size_per_rank` | `awaitable._stride_per_rank` |

【源码确认】`KJTListAwaitable._wait_impl`（`embedding_sharding.py:765-779`）等完 tensors 后调 `_set_sharding_context_post_a2a`（`embedding_sharding.py:782-796`），仅在 VBE 且有 `stride_per_key_per_rank` 时填 `batch_size_per_rank_per_feature`（把 `strides[feature][rank]` 转置成 `strides[rank][feature]`）。

【源码确认】**埋点不一致（值得记录）**：`KJTListSplitsAwaitable` 用的标注是 `EmbeddingEvent.OUTPUT_DIST_WAIT`（`embedding_sharding.py:936-941`），语义上其实是"input dist 的 splits wait"，不是 output dist。`EmbeddingEvent.KJT_TENSORS_DIST` 只在融合 splits 路径 `FusedKJTListSplitsAwaitable` 中使用（`embedding_sharding.py:1111-1113`），默认路径**不会**产生 `tensors_dist` 标注。

### 3.6 variable batch / inverse_indices 的处理链

【源码确认】完整链路：

1. `ctx.variable_batch_per_feature = features.variable_stride_per_key()`（`embeddingbag.py:2040`）；
2. `ctx.inverse_indices = features.inverse_indices_or_none()`（`embeddingbag.py:2041`，实现 `jagged_tensor.py:2825`）；
3. 懒初始化时 `_create_inverse_indices_permute_indices`（`embeddingbag.py:1990-2007`）：
   - 断言 `inverse_indices is not None`（`embeddingbag.py:1993-1995`）；
   - 按 `self._uncombined_embedding_names`（去掉 `@` 后缀）算出 permute 序列；
   - **只有**当长度不等于特征数或序列不是已排序时，才 pin+move 成 `self._inverse_indices_permute_indices`（`embeddingbag.py:2001-2007`）——已经是恒等序时保持 `None`，省一次 index_select；
4. KJT a2a 会额外传 `strides` 张量（`jagged_tensor.py:3488-3489`、`3528-3530`），并把 `key_splits` 作为它的 splits（`jagged_tensor.py:3498-3499`）；
5. `dist_init` 用 `stride_per_rank_per_key` 重建 `stride_per_key_per_rank`（`jagged_tensor.py:3556-3560`），`stagger > 1`（TWRW）时还会按 `torch.arange(num_workers).view(stagger, -1).T.reshape(-1)` 重排列（`jagged_tensor.py:3608-3610`）；
6. `output_dist` / `compute_and_output_dist` 在 VBE 下断言 `ctx.inverse_indices is not None`，否则抛 `"inverse indices must be provided from KJT if using variable batch size per feature."`（`embeddingbag.py:2151-2154`、`2276-2279`）。

【源码确认】VBE 的 inverse_indices 最终在 `VariableBatchEmbeddingBagCollectionAwaitable._wait_impl` 里被用来把"每特征各自的 batch 维"重新对齐回统一 batch（`embeddingbag.py:491-524`）：

```python
batch_size = self._inverse_indices[1].numel() // len(self._inverse_indices[0])
indices = torch.index_select(self._inverse_indices[1], 0, permute_indices) if permute_indices is not None else self._inverse_indices[1]
reindex_output = torch.ops.fbgemm.batch_index_select_dim0(
    inputs=embeddings[0] if len(embeddings) == 1 else torch.cat(embeddings),
    indices=indices.view(-1),
    input_num_indices=[batch_size] * len(self._uncombined_embedding_dims),
    input_rows=self._batch_size_per_feature_pre_a2a,
    input_columns=self._uncombined_embedding_dims,
    permute_output_dim_0_1=True,
).view(batch_size, -1)
```

注意 `batch_size` 是从 `inverse_indices` 张量形状反推的（`embeddingbag.py:500`），不是从 `stride` 来的。

---

## 4. `compute` 阶段

### 4.1 `compute` 与 `compute_and_output_dist` 的分工

【源码确认】`compute`（`embeddingbag.py:2122-2131`）注释自陈"this function is not used in general practice, it's only called by the base class `ShardedModule.compute_and_output_dist`"，实现就是 `[lookup(features) for lookup, features in zip(self._lookups, dist_input)]`。真正走的是覆写版 `compute_and_output_dist`（`embeddingbag.py:2230-2310`）。

【源码确认】`compute_and_output_dist` 的三个特性：

- **按 sharding 逐个 lookup + 立刻 output dist**（`embeddingbag.py:2245-2269` + `2181-2228`）；
- **`defer_dp_lookup` 延迟 DP 分片**（`embeddingbag.py:2239`、`2249-2260`）：若 `ctx.defer_dp_lookup` 且 `self._dp_index is not None`，DP 那个 sharding 被包成 `DPLookupAwaitable(partial(self._compute_and_output_dist_per_sharding, ...))`。`DPLookupAwaitable`（`torchrec/distributed/embedding_types.py:455-466`）在 `_wait_impl` 里才真正执行 lookup + output dist：
  ```python
  def _wait_impl(self) -> DPLookupResult:
      if self._awaitable is None:
          self._awaitable = self._lookup()
      return self._awaitable.wait()
  ```
  【设计推断】动机是 DP 分片没有跨卡通信、只吃本地 batch，把它推迟到最后可以先让有通信的 sharding 把 collective 发出去。
- **`resize_awaitables` 共享累加器**（`embeddingbag.py:2242`、`2264-2267`）：每个 lookup 的 `get_resize_awaitables()` 结果塞进同一个 list，最终由结果 awaitable 在 wait 时统一 wait（`embeddingbag.py:515-518`、`567-570`）。

### 4.2 `_compute_and_output_dist_per_sharding` 的完整动作

【源码确认】`embeddingbag.py:2181-2228`，在 `EmbeddingEvent.LOOKUP` 标注内（`embeddingbag.py:2192-2196`）：

1. `embs = lookup(features)`（`embeddingbag.py:2198`）；
2. `if hasattr(lookup, "wait_for_forward"): lookup.wait_for_forward()`（`embeddingbag.py:2203-2205`）。注释说明动机：Triton kernel 异步执行、NCCL 可能用独立 stream，需要用 CUDA event 同步（实现 `embedding_lookup.py:1191-1206`，对非 Triton 模块是 no-op）；
3. `MemoryStashingManager` 启用时，把 `await_restore` 注册成 `embs` 的 autograd hook（`embeddingbag.py:2206-2212`）——权重 stash 的恢复被挂到反向；
4. `lookup.get_resize_awaitables()`（`embeddingbag.py:2213-2215`，实现 `embedding_lookup.py:1208-1216`）——2D fully-sharded 的 reduce-scatter + resize 延迟包（`batched_embedding_kernel.py:188-234`）；
5. `post_lookup_tracker_fn`（`embeddingbag.py:2216-2217`）。

随后在 `EmbeddingEvent.OUTPUT_DIST` 标注内（`embeddingbag.py:2219-2226`）调 `dist(embs, sharding_context)` 并触发 `post_odist_tracker_fn`。

### 4.3 lookup forward

【源码确认】`GroupedPooledEmbeddingsLookup.forward`（`torchrec/distributed/embedding_lookup.py:1134-1189`），被 `@EventLoggingHandler.event_logger(TorchrecComponent.LOOKUP, n=1000, add_wait_counter=True)` 装饰（`embedding_lookup.py:1131-1133`）：

- `is_vbe_enabled = sparse_features.variable_stride_per_key()`（`embedding_lookup.py:1138`）；
- `len(self._emb_modules) == 0` 时返回 dummy embedding（`embedding_lookup.py:1148-1150`）——本 rank 不持有该 sharding 的任何表；
- `features_by_group = sparse_features.split(self._feature_splits)`（`embedding_lookup.py:1152`）——一个 group 对应一个 TBE；
- VBE + 多 TBE 时走三分支（`embedding_lookup.py:1158-1182`）：含 Triton/TPU → `_merge_variable_batch_embeddings`；全 Dense → `torch.cat(dim=0)`；混合 Dense 与 Split/SSD → **直接 `ValueError`**（`embedding_lookup.py:1174-1179`）；否则 → `_forward_with_vbe_merging`（预分配 1D 输出 + `vbe_output` / `vbe_output_offsets`，`embedding_lookup.py:1068-1109`）；
- 非 VBE 走 `self._forward(features_by_group)` + `embeddings_cat_empty_rank_handle(embeddings, dummy_embedding, dim=1)`（`embedding_lookup.py:1184-1189`）。

【源码确认】`_forward`（`embedding_lookup.py:1043-1066`）对每个 group 先 `_apply_feature_processor_and_gradient_scaling`，再 `emb_op(features)`。

【源码确认】`_apply_feature_processor_and_gradient_scaling`（`embedding_lookup.py:1011-1041`）：

- 若 group 有 feature processor，先 `features = self._feature_processor(features)`；
- 若 `config.is_weighted`，把 `features._weights` 过一遍 `CommOpGradientScaling.apply(features._weights, self._scale_gradient_factor)`（`embedding_lookup.py:1026-1028`、`1038-1040`）；
- 若同时开启 feature score 自动采集，则把 `feature_weights` 与 `score_weights` 拼成 float64 的 2 列（`embedding_lookup.py:1029-1036`）。

【源码确认】`_scale_gradient_factor = world_size if scale_weight_gradients and get_gradient_division() else 1`（`embedding_lookup.py:693-697`）。`CommOpGradientScaling`（`embedding_lookup.py:598-619`）前向是恒等，反向 `grad_output.mul_(ctx.scale_gradient_factor)`。注释解释得很清楚：a2a 反向已经除过一次 world_size，而 per-sample weight 的梯度是 DDP 管的（已经除过），所以要乘回来。

### 4.4 TBE 调用：weighted / VBE 参数

【源码确认】`BaseBatchedEmbeddingBag.forward`（`torchrec/distributed/batched_embedding_kernel.py:4039-4087`）：

```python
weights = features.weights_or_none()
if weights is not None and not torch.is_floating_point(weights):
    weights = None                      # 非浮点 weights 被丢弃
if features.variable_stride_per_key():
    # Dense TBE: 只加 batch_size_per_feature_per_rank
    # Split / SSD TBE: 再加 vbe_output / vbe_output_offsets
return self.emb_module(
    indices=features.values().to(self._embedding_table_index_type),
    offsets=features.offsets().to(self._embedding_table_offset_type),
    per_sample_weights=weights,
    **forward_args,
)
```

【源码确认】`BatchedFusedEmbeddingBag` 持有 `SplitTableBatchedEmbeddingBagsCodegen`（`batched_embedding_kernel.py:4808-4829`），pooling mode 来自 `self._pooling`，`fused_params` 直接透传给 TBE 构造。这决定了 fused optimizer 的行为（§6.6）。

【源码确认】`GroupedPooledEmbeddingsLookup` 的 kernel 选择（`embedding_lookup.py:703-724` 及后续分支）：`EmbeddingComputeKernel.DENSE` → `BatchedDenseEmbeddingBag`；`FUSED` 且 2D fully-sharded → `ShardedBatchedFusedEmbeddingBag`；其余 `FUSED` → `BatchedFusedEmbeddingBag`。

### 4.5 mean pooling divisor 的构造

【源码确认】触发条件在构造期就确定了（`embeddingbag.py:782-796`、`887-889`）：**RW / TWRW / GRID_SHARD** 分片的表会被登记进 `_pooling_type_to_rs_features`；其中 pooling 为 `MEAN` 的表名进 `_rs_mean_table_names`。注释说明原因（`embeddingbag.py:786`）："These lookups pool MEAN as SUM. The EBC divides by bag length later."

【源码确认】`_create_mean_pooling_divisor`（`embeddingbag.py:2905-3003`），包在 `record_function("## ebc create mean pooling callback ##")` 里：

1. `batch_size = inverse_indices[1].size(dim=1) if VBE else stride`（`embeddingbag.py:2935-2939`）；
2. 若有 weights，`lengths = torch.ops.fbgemm.segment_sum_csr(1, offsets.int(), weights)`（`embeddingbag.py:2941-2943`）——此时 divisor 是"权重和"而不是"bag 长度"；
3. VBE 下按 `kjt_inverse_order` 重排 inverse_indices 再 `index_select` lengths（`embeddingbag.py:2945-2965`）；
4. 若有 `_rs_mean_embedding_mask`（每输出 embedding 一项），用它 `torch.where` 把非 MEAN-RS 的位置置 1（`embeddingbag.py:2967-2975`）；否则退化为"按 feature 逐段置 1"（`embeddingbag.py:2976-2982`）；
5. 转置成 `[batch_size, num_features]` 后 `torch.repeat_interleave(repeats=dim_per_key)` 展开到 `output_size = sum(embedding_dims)`（`embeddingbag.py:2991-3000`）；
6. `divisor = divisor + 1e-6` 防除零，最后 `.detach()`（`embeddingbag.py:3001-3003`）。

【源码确认】`_apply_mean_pooling`（`embeddingbag.py:3006-3022`）作为 **awaitable callback** 执行：`keyed_tensor.values() / divisor`，返回新的 `KeyedTensor`。

---

## 5. `output_dist` 阶段

### 5.1 TW：pooled all-to-all

【源码确认】`TwPooledEmbeddingDist.forward`（`torchrec/distributed/sharding/tw_sharding.py:369-403`）：

- `self._dist is None` 时懒创建（`tw_sharding.py:385-386`）；
- `sharding_ctx is None` → `PooledEmbeddingsAllToAll(local_embs)`（默认均分 batch）；
- `sharding_ctx.variable_batch_per_feature` → 断言 `self._variable_dist is not None`（`tw_sharding.py:391-393`，报错 `"variable batch dist is not initialized!"`），走 `VariableBatchPooledEmbeddingsAllToAll(local_embs, batch_size_per_rank_per_feature=..., batch_size_per_feature_pre_a2a=...)`；
- 否则 → `PooledEmbeddingsAllToAll(local_embs, batch_size_per_rank=sharding_ctx.batch_size_per_rank)`。

【源码确认】`PooledEmbeddingsAllToAll.forward`（`dist_data.py:1726-1781`）：

- 未给 `batch_size_per_rank` 时断言 `B_global % pg.size() == 0`（`dist_data.py:1743-1749`，报错 `f"num of ranks {..} doesn't divide global batch size {..}"`）；
- `alltoall_pooled(...)` 返回 `Awaitable[Tensor]`，包成 `PooledEmbeddingsAwaitable(tensor_awaitable=...)`，并把 `self._callbacks` 追加到 awaitable 的 callbacks 上（`dist_data.py:1776-1781`）。

【源码确认】`alltoall_pooled`（`comm_ops.py:757-894`）：`group.size() <= 1` 直接 `NoWait(permuted(input))`（`comm_ops.py:833-834`）；TPU uneven 路径命中时 `NoWait(permuted(uneven))`（`comm_ops.py:868-877`）；`get_use_sync_collectives()` 时 `NoWait(permuted(all2all_pooled_sync(...)))`（`comm_ops.py:879-882`）；默认走 `Request` + `All2All_Pooled_Req.apply(...)` 并返回 `myreq`（`comm_ops.py:884-894`）。

注意：默认路径下 `alltoall_pooled` **返回的就是 `Request` 对象本身**，`Request` 是 `Awaitable`（`comm_ops.py:375`），所以 `PooledEmbeddingsAwaitable._wait_impl`（`dist_data.py:1595-1604`）里的 `self._tensor_awaitable.wait()` 触发的是 `Request._wait_impl`（`comm_ops.py:416-428`）。

### 5.2 RW：reduce-scatter

【源码确认】`RwPooledEmbeddingDist.forward`（`rw_sharding.py:582-613`）：

- 非 VBE：`PooledEmbeddingsReduceScatter(local_embs, input_splits=sharding_ctx.batch_size_per_rank)`；
- VBE：`VariableBatchPooledEmbeddingsReduceScatter(local_embs, batch_size_per_rank_per_feature=..., embedding_dims=self._embedding_dims)`。

【源码确认】`PooledEmbeddingsReduceScatter.forward`（`dist_data.py:2153-2187`）的 dispatch：`input_splits and len(set(input_splits)) > 1` → `reduce_scatter_v_pooled`；否则 `reduce_scatter_base_pooled`。Dynamo 编译时走另一套分支（`dist_data.py:2169-2177`），因为 `len(set(input_splits)) > 1` 是 data-dependent。

【源码确认】`ReduceScatterV_Req.forward`（`comm_ops.py:3254-3294`）内部还会再判一次 `rsi.equal_splits`：`True` 用 `dist.reduce_scatter_tensor`，`False` 用 `dist.reduce_scatter(output, list(torch.split(input, rsi.input_splits)))`（`comm_ops.py:3270-3285`）。

### 5.3 Req / Wait 二元组与 dummy tensor

【源码确认】这是理解 TorchRec 通信算子反向的核心机制（`comm_ops.py:375-428`）：

```python
class Request(Awaitable[W], Multistreamable):
    def __init__(self, pg, device):
        ...
        # This dummy tensor is used to build the autograd graph between
        # CommOp-Req and CommOp-Await.
        self.dummy_tensor = torch.zeros_like(torch.empty(1, requires_grad=True, device=device))

    def _wait_impl(self) -> W:
        ret = self.wait_function.apply(self.pg, self, self.dummy_tensor)
        if isinstance(ret, torch.Tensor) and ret.device.type == "cuda":
            ret.record_stream(torch.get_device_module(ret.device).current_stream())
        self.req = None
        self.tensor = None
        return ret
```

要点：

- `Req.apply(...)` 在 forward 里发起异步 collective，返回 `myreq.dummy_tensor`（例如 `comm_ops.py:1874`）。**真实数据放在 `myreq.tensor`，不进 autograd 图**。
- `wait_function.apply(pg, self, self.dummy_tensor)` 用 dummy tensor 把 `Wait` 节点接到 `Req` 节点之后（`comm_ops.py:422`），于是 autograd 图上是 `... -> Req -> dummy -> Wait -> 真实输出`。
- `Request.record_stream`（`comm_ops.py:411-414`）只对 `self.tensor` 做 `record_stream`，且只在 cuda/mtia 上。

【源码确认】`All2All_Pooled_Wait.forward`（`comm_ops.py:1913-2010`）在 wait 到数据后做 "rank-major → batch-major" 重排：

- 有 codec 时先 decode（`comm_ops.py:1936-1956`，`decode_pooled` 可融合 column permute）；
- `USE_TRITON_POOLED_RECAT` 开启且满足 CUDA/1D/contiguous/非编译条件时走 `rank_major_to_batch_major` 单 kernel（`comm_ops.py:1964-1983`）；
- 否则 `split` → `view(B_local, dim)` → `torch.cat(dim=1)`（`comm_ops.py:1984-2006`）；
- `a2ai.column_permute` 存在时再 `_apply_column_permute`（`comm_ops.py:2008-2009`）。

### 5.4 VBE 变体

【源码确认】`Variable_Batch_All2All_Pooled_Req.forward`（`comm_ops.py:2118-2227`）的 splits 推导完全在 Python 里算：

```python
# input splits：发往 rank i 的量 = sum_r (batch_size_per_rank_per_feature[i][r] * emb_dim_per_rank_per_feature[my_rank][r])
# output splits：来自 rank i 的量 = sum_f (batch_size_per_feature_pre_a2a[ind++] * emb_dim_per_rank_per_feature[i][f])
```

`Variable_Batch_All2All_Pooled_Wait.forward`（`comm_ops.py:2263-2309`）不做 rank-major→batch-major 重排，直接返回 1D 张量（注释 `comm_ops.py:2306-2307`："the return result is a 1-d tensor, like: f_0_s_0, f_0_s1, ..., f_n_s_0, f_n_s_k"）。重排推迟到 `VariableBatchEmbeddingBagCollectionAwaitable` 的 `batch_index_select_dim0`（§3.6）。

### 5.5 KeyedTensor 组装与 awaitable 的等待时机

【源码确认】`EmbeddingBagCollectionAwaitable._wait_impl`（`embeddingbag.py:557-576`）：

```python
for i, w in enumerate(self._awaitables):
    with maybe_annotate_embedding_event(EmbeddingEvent.OUTPUT_DIST_WAIT, self._module_fqn, self._sharding_types[i] if ... else None):
        embeddings.append(w.wait())
if self._resize_awaitables is not None:
    for awaitable in self._resize_awaitables:
        awaitable.wait()
return construct_output_kt(embeddings=embeddings, embedding_names=..., embedding_dims=...)
```

`construct_output_kt`（`embeddingbag.py:427-442`）：单 sharding 时直接用 `embeddings[0]`，多 sharding 时 `torch.cat(embeddings, dim=1)`，再包 `KeyedTensor(keys, length_per_key, values, key_dim=1)`。

【源码确认】等待时机由下游决定：
- 下游是 PyTorch 算子 → `__torch_function__` 自动 wait（`types.py:459-481`）；
- 下游取属性 → `__getattr__` 自动 wait（`types.py:483-498`）；
- 下游是 `kt["f"]` → 返回 `GetItemLazyAwaitable`，**继续延迟**（`types.py:549-551`、`554-568`）；
- 下游显式调 `.wait()` → `Awaitable.wait()`（`types.py:375-380`）。

【源码确认】`record_stream` 两条分支（`embeddingbag.py:547-555`）：若已 wait 过（`_result is not None`），对 `values()` 做 `record_stream`；否则把 stream 递归传给各子 awaitable（仅当它们是 `Multistreamable`）。VBE 版本额外对 `inverse_indices[1]` 与 `_inverse_indices_permute_indices` 做 `record_stream`（`embeddingbag.py:484-489`）。

### 5.6 mean pooling 回调的挂载点

【源码确认】两个出口都挂（`embeddingbag.py:2172-2177` 在 `output_dist`；`embeddingbag.py:2303-2308` 在 `compute_and_output_dist`）：

```python
if self._has_mean_pooling_callback:
    awaitable.callbacks.append(partial(_apply_mean_pooling, divisor=ctx.divisor))
```

【源码确认】回调由 `Awaitable.wait()` 统一执行（`types.py:378-379`），因此**只在真正 wait 时才做除法**——这意味着 mean pooling 的除法发生在"下游第一次用到 embedding"的那一刻，而不是 output dist 发起时。

【源码确认】`ctx.divisor` 是 `detach()` 过的（`embeddingbag.py:3003`），所以除法这一步在 autograd 图上是一个普通的 `div`（对 `divisor` 无梯度）。

---

## 6. 反向：autograd 如何穿过 comm_ops

### 6.1 图结构

【源码确认】反向图是 `Wait.backward → (dummy) → Req.backward`：

```
loss
 └─ (下游 dense 算子)
     └─ All2All_Pooled_Wait.backward   ← 发起反向 a2a（async），返回 myreq.dummy_tensor
         └─ All2All_Pooled_Req.backward ← req.wait()，reshape，div_(world_size)，返回 grad_input
             └─ TBE backward（fused optimizer 在此更新权重）
```

### 6.2 `All2All_Pooled_Wait.backward` / `All2All_Pooled_Req.backward`

【源码确认】`All2All_Pooled_Wait.backward`（`comm_ops.py:2014-2112`）：

1. 断言 `sum(dim_sum_per_rank) == D_global_sum`（`comm_ops.py:2024`）；
2. 反向 splits 与前向互换：`input_split_sizes = [B_local * D_rank_sum ...]`、`output_split_sizes = [D_local_sum * B_rank ...]`（`comm_ops.py:2026-2027`）；
3. `_recat_pooled_embedding_grad_out` 把 `[B_local, D_global_sum]`（列按 rank 排）重组成 rank-major 扁平发送缓冲（`comm_ops.py:2060-2065`；实现在 `comm_ops.py:1680-1730`，`USE_FBGEMM_RECAT` 开启时走 `recat_embedding_grad_output_mixed_D_batch`，要求 int64 + **exclusive** cumsum，注释警告传 inclusive cumsum 会静默错位）；
4. `torch.empty` 分配接收缓冲，在 `record_function("## All2All_Pooled_bwd ##")` 里发 `dist.all_to_all_single(async_op=True)`（`comm_ops.py:2094-2107`）；
5. 把 req/tensor 存回 `myreq`，返回 `(None, None, myreq.dummy_tensor)`（`comm_ops.py:2108-2112`）。

【源码确认】`All2All_Pooled_Req.backward`（`comm_ops.py:1877-1907`）：

```python
myreq.req.wait()                                  # 等反向 a2a 完成
grad_output = myreq.tensor
...
grad_input = grad_output.view(B_global, D_local_sum)   # 或 decode 后 view
if GRADIENT_DIVISION and not divided:
    grad_input.div_(dist.get_world_size(ctx.pg))       # comm_ops.py:1903-1904
myreq.tensor = None
myreq.dummy_tensor = None
return (None, None, None, grad_input, None)
```

【源码确认】`GRADIENT_DIVISION` 默认 `True`（`comm_ops.py:83`），可用 `set_gradient_division` 改（`comm_ops.py:94-101`）。

### 6.3 ReduceScatter 的反向是 all_gather

【源码确认】`ReduceScatterV_Wait.backward`（`comm_ops.py:3343-3368`）：`equal_splits` → `dist.all_gather_into_tensor`（标注 `## ReduceScatterV_bwd (all_gather) ##`）；否则 `dist.all_gather(list(torch.split(grad_input, rsi.input_splits)), ...)`（标注 `## ReduceScatterV_bwd (all_gather_v) ##`）。`ReduceScatterV_Req.backward`（`comm_ops.py:3297-3311`）等完后 decode，再 `div_(world_size)`。

【源码确认】`ReduceScatter_Wait.backward`（`comm_ops.py:3032-3056`）同理，用 `rsi.input_sizes` 逐个分配并 `dist.all_gather`。

【源码确认】`ReduceScatter_Req.backward`（`comm_ops.py:2985-3002`）的注释 "Make it equivalent to running on a single rank." 说明了 `div_` 的目的。

### 6.4 Sequence（EC）a2a 的反向

【源码确认】`All2All_Seq_Req_Wait.backward`（`comm_ops.py:2723-2772`）发反向 a2a；`All2All_Seq_Req.backward`（`comm_ops.py:2626-2679`）里多两步：

- `_seq_a2a_bwd_record_stream()` 为真时对 `sharded_grad_input` / `myreq.send_tensor` 做 `record_stream(current_stream)`，注释解释：不加的话"freeing them lets the allocator reuse or unmap (expandable segments) memory the collective and the decode below may still be using"（`comm_ops.py:2638-2648`）；
- 用 `backward_recat_tensor` + `permuted_lengths_after_sparse_data_all2all` 做 `permute_2D_sparse_data` / `permute_1D_sparse_data` 反重排（`comm_ops.py:2659-2676`），最后 `div_(world_size)` 并 `view(-1, D)`。

【源码确认】`a2ai.decode_row_permute` 存在时 `All2All_Seq_Req_Wait.backward` **直接抛 `RuntimeError`**（"a row permute folded into the sequence all-to-all decode has no backward"，`comm_ops.py:2729-2733`）——这是显式的功能缺口。

### 6.5 梯度如何回到 lookup

【源码确认】`All2All_Pooled_Req.backward` 返回的 `grad_input` 形状是 `(B_global, D_local_sum)`（`comm_ops.py:1900/1902`），正好是 lookup 输出 `embs` 的形状，因此 autograd 直接把它交给 TBE 的 backward。

【源码确认】稠密/DP 路径上还有 `CommOpGradientScaling`（`embedding_lookup.py:598-619`）把 per-sample weight 的梯度乘回 world_size（§4.3）。

【源码确认】`MemoryStashingManager` 注册的 `await_restore` 作为 `embs.register_hook` 在反向到达 `embs` 时执行（`embeddingbag.py:2206-2212`；EC 版本 `embedding.py:1831-1837`）。

### 6.6 fused optimizer 何时更新权重

【源码确认】TorchRec 侧的证据链：

1. `BatchedFusedEmbeddingBag.named_buffers()` **返回空**（`batched_embedding_kernel.py:4865-4873`），注释："fused parameters are designated as buffers because they no longer have gradients available to external optimizers."
2. `named_parameters()` 给每个表权重包 `nn.Parameter`，并挂 `param._in_backward_optimizers = [EmptyFusedOptimizer()]`（`batched_embedding_kernel.py:4875-4886`）——标记"这个参数的优化器在 backward 里"。
3. `EmbeddingFusedOptimizer.zero_grad()` / `step()` **只调 `self._emb_module.set_learning_rate(self.param_groups[0]["lr"])`**，不做任何权重更新（`batched_embedding_kernel.py:2316-2322`）：
   ```python
   def zero_grad(self, set_to_none: bool = False) -> None:
       self._emb_module.set_learning_rate(self.param_groups[0]["lr"])

   def step(self, closure: Any = None) -> None:
       self._emb_module.set_learning_rate(self.param_groups[0]["lr"])
   ```
4. 另有 `set_optimizer_step` / `update_hyper_parameters` 透传给 TBE（`batched_embedding_kernel.py:2324-2328`）。

【设计推断】因此权重更新发生在 **TBE 的 backward kernel 内部**（`SplitTableBatchedEmbeddingBagsCodegen` 的 backward 直接读梯度、写权重和 optimizer state），外部 `optimizer.step()` 只是把最新 lr 推给 TBE。

【待验证】TBE backward 的具体更新时机（是否与梯度计算同一个 kernel、是否在 grad 累加之后）无法在本环境验证：`fbgemm_gpu` 未安装。

### 6.7 与外部 `optimizer.step()` 的分工

【源码确认】`torchrec/optim/keyed.py`：

- `KeyedOptimizer`（`keyed.py:34-78`）要求"实现必须在第一次优化迭代就完整初始化 state"，并默认不在 state_dict 里保存 `param_groups`（`keyed.py:42-47`）。
- `CombinedOptimizer.zero_grad/step` 逐个转发给子 optimizer（`keyed.py:368-375`）。DMP 返回的 `fused_optimizer` 就是这种组合：稠密部分一个普通 optimizer，稀疏部分若干 `EmbeddingFusedOptimizer`。

【源码确认】`torchrec/optim/apply_optimizer_in_backward.py:16-59` 在本版本已是**废弃 API**：函数体只发 `DeprecationWarning` 并转发到 `torch.distributed.optim._apply_optimizer_in_backward`（`apply_optimizer_in_backward.py:49-59`）。

【设计推断】因此一个典型 step 的分工是：

| 部分 | 梯度产生 | 权重更新 | 触发者 |
| --- | --- | --- | --- |
| 稀疏（fused kernel） | TBE backward | TBE backward 内 | `loss.backward()` |
| 稀疏（dense kernel / DP） | TBE/Dense backward | `optimizer.step()` | 用户代码 |
| 稠密（DDP） | autograd + DDP 分桶 allreduce | `optimizer.step()` | 用户代码 |

### 6.8 稠密部分 DDP 梯度同步的时机与 stream

【源码确认】`DataParallelWrapper`（`torchrec/distributed/model_parallel.py`）：

- `wrap()`（`model_parallel.py:329-349`）把 `_sharded_parameter_names`（sharded embedding 的参数名）并入 `params_to_ignore`；
- `_ddp_wrap`（`model_parallel.py:297-327`）调 `DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(...)`（`model_parallel.py:310-313`），然后建 DDP：`gradient_as_bucket_view=True`、`broadcast_buffers=False`、`static_graph=self._static_graph`、`find_unused_parameters=self._find_unused_parameters`、`bucket_cap_mb=self._bucket_cap_mb`（`model_parallel.py:315-325`）；
- 之后按 `_allreduce_comm_precision` 注册 comm hook（`model_parallel.py:274-295`、`226-272`）：`fp16`/`bf16` → `ddp_default_hooks.fp16_compress_hook` / `bf16_compress_hook`；`fp16_stream`/`bf16_stream` → `fp16_stream_compress_hook` / `bf16_stream_compress_hook`（需要 CUDA device，否则只 warning 并退回 FP32，`model_parallel.py:262-270`）；其他值 → 不注册。

【设计推断】DDP 的梯度 allreduce 由 autograd hook 在 `loss.backward()` 过程中按 bucket 触发（梯度就绪即发），因此与稀疏侧的 a2a 反向在时间上重叠；`gradient_as_bucket_view=True` 意味着 `.grad` 直接指向 bucket 视图，没有额外拷贝。

【待验证】DDP 内部使用的具体 stream（PyTorch DDP 会在自己的 comm stream 上做 allreduce）不在本仓库内，无法从 TorchRec 源码确认；`fp16_stream_compress_hook` 的解压 stream 也只是从 hook 名字推断。

---

## 7. 状态变化

### 7.1 ctx 的生命周期与字段

【源码确认】`EmbeddingBagCollectionContext`（`embeddingbag.py:579-597`），**每个 forward 新建一个**（`create_context`，`embeddingbag.py:2515-2516`）：

| 字段 | 写入点 | 用途 |
| --- | --- | --- |
| `sharding_contexts: List[Optional[EmbeddingShardingContext]]` | `input_dist` 逐 sharding 追加（`embeddingbag.py:2112-2117`）；`_set_sharding_context_intra_a2a` / `_post_a2a` 回填（`embedding_sharding.py:799-818`、`782-796`） | output_dist 的 batch / splits 信息 |
| `inverse_indices` | `embeddingbag.py:2041` | VBE 重索引、mean divisor |
| `variable_batch_per_feature` | `embeddingbag.py:2040` | 选择 VBE 分支 |
| `divisor` | `embeddingbag.py:2069-2089` | mean pooling 回调 |
| `early_releasable_inputs` | `embeddingbag.py:2063-2067` | 延迟释放原始 KJT |
| `defer_dp_lookup` | 由流水线/外部设置 | 延迟 DP lookup |

【源码确认】`EmbeddingShardingContext`（`embedding_sharding.py:1196-1204`）只有 4 个字段（`batch_size_per_rank`、`batch_size_per_rank_per_feature`、`batch_size_per_feature_pre_a2a`、`variable_batch_per_feature`），且 `record_stream` 是 **no-op**（`embedding_sharding.py:1203-1204`）。

【源码确认】`EmbeddingBagCollectionContext.record_stream`（`embeddingbag.py:590-597`）会遍历 `sharding_contexts` 调它们自己的 `record_stream`（实际是 no-op），并对 `inverse_indices[1]` 与 `divisor` 真正做 `record_stream`。

### 7.2 stream 记录

【源码确认】非流水线路径下 `ShardedModule.forward` **不做任何 stream 切换**；`record_stream` 只在以下位置生效：

- `Request.record_stream` / `Request._wait_impl`（`comm_ops.py:411-414`、`423-424`）；
- `PooledEmbeddingsAwaitable.record_stream`（`dist_data.py:1591-1593`）转发给内部 awaitable；
- `EmbeddingBagCollectionAwaitable.record_stream` / VBE 版（`embeddingbag.py:547-555`、`475-489`）；
- `All2All_Seq_Req.backward` 的 `_seq_a2a_bwd_record_stream()`（`comm_ops.py:2638-2648`）；
- `All2All_Seq_Req.forward` 的 precomputed send 路径：`current_stream.wait_event(send.ready)` + `record_stream`（`comm_ops.py:2560-2571`）。

【源码确认】流水线路径才显式管 stream：`torchrec/distributed/train_pipeline/pec_train_pipeline.py:126-139`（前向/反向 ctx 的 `record_stream`）、`pec_train_pipeline.py:275-299`（`main_stream.wait_event(self._input_dist_event)` + `kjt.record_stream(main_stream)` + `module_ctx.record_stream(main_stream)`）、`postproc.py:139-143` / `279-296`（`recursive_record_stream`）。

### 7.3 显存峰值位置与提前释放

【源码确认】一个 step 内 KJT 相关显存的"同时在飞"位置：

1. **`KJTAllToAllTensorsAwaitable` 构造后 ~ `_wait_impl` 前**：输入张量（`self._input_tensors`）与输出缓冲（`self._output_tensors`）**同时存在**（`dist_data.py:964-1048`）。这是稀疏侧最典型的峰值点之一。
2. **output_dist 发起后 ~ awaitable wait 前**：a2a 的发送缓冲与接收缓冲同时存在（`comm_ops.py:1845-1855`）。
3. **多 sharding 时**：各 sharding 的 lookup 输出 `embs` 与各自的 a2a 缓冲同时存活，因为 `compute_and_output_dist` 是"逐 sharding lookup + 立刻 output dist"，但最终 `torch.cat(embeddings, dim=1)` 要等全部 wait 完（`embeddingbag.py:572-576`）。

【源码确认】三处提前释放机制：

| 机制 | 触发点 | 释放对象 |
| --- | --- | --- |
| `KJTAllToAllTensorsAwaitable.clear_inputs()` | 流水线 `_clear_input_dist_tensors`（`train_pipeline/utils.py:294-309`） | a2a 输入张量 storage（`dist_data.py:1050-1070`） |
| `ctx.early_releasable_inputs` + `kjt.clear_storage()` | 流水线 `_clear_releasable_inputs`（`train_pipeline/utils.py:269-291`） | 原始 batch KJT 的 `_values/_lengths/_offsets/_weights` storage（`jagged_tensor.py:3504-3524`） |
| `_wait_impl` 里 `self._output_tensors = []; self._awaitables = []` | 每次 tensors wait（`dist_data.py:1114-1119`） | 接收缓冲（注释说明 `dist.Work` 也持有输出张量，两个 list 都要丢） |

【源码确认】`resize_awaitables` 的延迟 resize 本身也是显存手段：`ReduceScatterResizeAwaitable` 的 docstring 明确"resize happens only when wait() is called, allowing maximum overlap with computation"，并强调"avoid race conditions with tensor memory with the collective and resize op"（`batched_embedding_kernel.py:188-195`）。

【源码确认】`_free_features_storage_early` 默认 `False`（`embeddingbag.py:901`），由流水线在 `_pipeline_init` 里逐模块打开（`train_pipeline/train_pipelines.py:1235-1244`）。

---

## 8. 异常与边界

【源码确认】以下均来自实际读取的断言 / 抛错位置：

| # | 场景 | 行为 | 位置 |
| --- | --- | --- | --- |
| 1 | VBE 但 KJT 没有 `inverse_indices` | `AssertionError: inverse indices must be provided from KJT if using variable batch size per feature.` | `embeddingbag.py:2151-2154`、`2276-2279` |
| 2 | VBE 懒初始化时 `inverse_indices is None` | 同上 assert（更早触发） | `embeddingbag.py:1993-1995` |
| 3 | TW VBE 但 variable dist 未创建 | `AssertionError: variable batch dist is not initialized!` | `tw_sharding.py:391-393` |
| 4 | 未给 `batch_size_per_rank` 且全局 batch 不能被 world_size 整除 | `AssertionError: num of ranks {..} doesn't divide global batch size {..}` | `dist_data.py:1743-1749` |
| 5 | KJT 的 key 数与 `sum(splits)` 不符 | `assert len(input.keys()) == sum(self._splits)` | `dist_data.py:1491` |
| 6 | 首次 forward 的输入 KJT 非法 | `validate_keyed_jagged_tensor` 抛 `ValueError`（lengths/offsets 缺失或不一致、keys、weights） | `embeddingbag.py:2044-2045`；`jagged_tensor_validator.py:37-44`、`63-72` |
| 7 | 流水线融合 splits 时 input dist 未初始化 | `AssertionError: {child_fqn} has uninitialized input dist` | `train_pipeline/utils.py:783-786`；调用点先做一次 `start_sparse_data_dist` 预热（`train_pipelines.py:1245-1249`） |
| 8 | VBE 下混合 Dense 与 Split/SSD TBE | `ValueError: VBE merging does not support mixed Dense and Split/SSD TBE modules...` | `embedding_lookup.py:1174-1179` |
| 9 | 非浮点 per-sample weights | 静默丢弃（`weights = None`） | `batched_embedding_kernel.py:4053-4055` |
| 10 | MC + VBE + `return_remapped_features=True` | `NotImplementedError` | `mc_embeddingbag.py:116-119` |
| 11 | seq a2a 反向遇到 folded row permute | `RuntimeError: a row permute folded into the sequence all-to-all decode has no backward` | `comm_ops.py:2729-2733` |
| 12 | `LazyAwaitable` 未调 `super().__init__()` | `RuntimeError: LazyAwaitable type ... has not been initialized properly, did you forget to call 'super()'?` | `types.py:488-492` |
| 13 | `world_size == 1` | 多处直接短路：`KJTAllToAllSplitsAwaitable._wait_impl` 不发 collective（`dist_data.py:1247`）、`KJTAllToAllTensorsAwaitable` 构造即 return（`dist_data.py:961-962`）且 `_wait_impl` 走 `input.sync()`（`dist_data.py:1094-1096`）、`alltoall_pooled` 返回 `NoWait`（`comm_ops.py:833-834`） | — |
| 14 | 本 rank 不持有该 sharding 任何表 | `len(self._emb_modules) == 0` → 返回 dummy embedding | `embedding_lookup.py:1148-1150` |
| 15 | 本 rank 不持有任何特征（`local_split == 0`） | `_get_recat` 返回 `None` | `dist_data.py:517-518` |

### 8.1 懒初始化带来的隐患（重点）

【源码确认】`_has_uninitialized_input_dist` 是一个**只有一次机会**的开关：`input_dist` 在其为真时把 `_create_input_dist` / `_create_inverse_indices_permute_indices` / `_init_mean_pooling_callback` 一起做完（`embeddingbag.py:2043-2052`），然后置 `False`（`embeddingbag.py:2048`）。

【源码确认】外部代码会**绕过**这个分支：
- `mc_embedding_modules.py:113-115` 显式把内层模块的 `_has_uninitialized_input_dist` 置 `False`（注释："This is a hack since `_embedding_module` doesn't need input dist"）；
- 因此 `mc_embeddingbag.py:108-131` 必须在**自己的**懒初始化分支里**手工补调** `_create_inverse_indices_permute_indices`（`mc_embeddingbag.py:121-124`）和 `_init_mean_pooling_callback`（`mc_embeddingbag.py:126-131`）。

【设计推断】这说明存在一个隐含契约：**任何把 `_has_uninitialized_input_dist` 提前置 `False` 的代码，都必须自己负责 `_init_mean_pooling_callback` 与 `_create_inverse_indices_permute_indices`**。否则：
- `_rs_mean_embedding_mask` / `_kt_key_ordering` / `_kjt_inverse_order` 保持 `None`（构造期只置 `None`，`embeddingbag.py:890-894`）；
- `_create_mean_pooling_divisor` 会走 `else` 分支（`embeddingbag.py:2976-2982`），用空的 `_kjt_key_indices` 做循环 —— 没有任何 feature 被置 1，**所有**输出（包括 SUM pooling 的）都会被除以 bag 长度，结果静默错误；
- VBE 下 `_inverse_indices_permute_indices` 为 `None` 时，`_wait_impl` 会跳过 `index_select`（`embeddingbag.py:501-505`），若实际顺序不是恒等序同样静默错误。

【待验证】上述"静默错误"路径需要构造一个绕过懒初始化的 wrapper 才能复现，本次未做运行验证。

【源码确认】`update_shards`（动态重分片）会把开关**重置回 `True`**，同时清空 `_input_dists` / `_features_order` / `_feature_splits`（`embeddingbag.py:2391-2395`），因此重分片后的第一个 batch 会重新走完整懒初始化。

---

## 9. 性能关键路径与可观测埋点

### 9.1 关键路径（按"能否被重叠"分类）

【源码确认】**必串行（CPU 侧阻塞）**：

| 操作 | 阻塞原因 | 位置 |
| --- | --- | --- |
| splits a2a 的结果消费 | `SplitsAllToAllAwaitable.wait()` → 读出 `output_splits` 与 `stride_per_rank`（Python int 列表），后续要用来分配缓冲 | `dist_data.py:1248-1253` |
| `_get_recat` 生成 | 构造 `KJTAllToAllTensorsAwaitable` 时在 CPU 上算 recat 索引（`record_function("## all2all_data:recat_permute_gen ##")`） | `dist_data.py:953-960`、`515` |
| `KJTAllToAll.forward` 的 key 切片 | 纯 Python | `dist_data.py:1492-1495` |
| VBE 的 `_vbe_splits` / offsets 上传 | Python 列表 + `non_blocking` H2D | `embedding_lookup.py:1087-1102` |

【源码确认】**可重叠（延后 wait）**：

| 通信 | 发起 | 最早等待 |
| --- | --- | --- |
| splits a2a | `input_dist()` 调用时（`dist_data.py:703-717`） | `ShardedModule.forward` 的第 1 次 wait |
| tensors a2a | 第 1 次 wait 内（`dist_data.py:990-1048`） | 第 2 次 wait |
| pooled a2a / reduce-scatter | 每个 sharding 的 lookup 完成后立刻（`embeddingbag.py:2224`） | 下游首次消费 KeyedTensor（`types.py:459-481`） |

【源码确认】**可能成为瓶颈的 GPU 算子**：
- `block_bucketize_sparse_features`（RW bucketize，`embedding_sharding.py:324-348`）；
- `_permute_tensor_by_segments`（`dist_init` 的 recat，`jagged_tensor.py:3588-3601`）；
- `batch_index_select_dim0`（VBE 重索引，`embeddingbag.py:506-513`）；
- `_recat_pooled_embedding_grad_out`（反向重排，`comm_ops.py:1680-1730`）；
- `permute_2D_sparse_data`（seq a2a 反向，`comm_ops.py:2662-2668`；注释称其"~75% of the model's total permute_2D_sparse_data GPU time"，`comm_ops.py:40-44`）。

【源码确认】**优化开关**（都在 `comm_ops.py`）：`TORCHREC_USE_FBGEMM_RECAT`（`comm_ops.py:91`）、`set_use_triton_pooled_recat`（`comm_ops.py:135-144`）、`set_use_triton_permute_2d`（`comm_ops.py:114-119`）、`set_use_sync_collectives`（`comm_ops.py:104-111`）。

### 9.2 `EmbeddingEvent` 埋点矩阵

【源码确认】枚举定义 `types.py:165-176`：

| Event | value | 标注位置（EBC 路径） |
| --- | --- | --- |
| `KJT_SPLITS_DIST` | `splits_dist` | `embeddingbag.py:2105-2109`（包住 `input_dist(features_by_shard)`） |
| `KJT_TENSORS_DIST` | `tensors_dist` | **默认路径无**；仅 `FusedKJTListSplitsAwaitable`（`embedding_sharding.py:1111-1113`） |
| `LOOKUP` | `lookup` | `embeddingbag.py:2192-2196` |
| `OUTPUT_DIST` | `output_dist` | `embeddingbag.py:2219-2223` |
| `OUTPUT_DIST_WAIT` | `output_dist_wait` | `embeddingbag.py:494-498`（VBE）、`560-564`；**也被** `KJTListSplitsAwaitable` 复用（`embedding_sharding.py:936-941`） |

【源码确认】标注只在 `module_fqn` 和 `sharding_type` **都非空**时才生效，否则退化为 `nullcontext()`（`torchrec/distributed/utils.py:894-904`）。标注串格式为 `f"[{event.value}]_[{module_fqn}]_[{sharding_type}]"`，在 profiler trace 里就是区间名。

【源码确认】`EmbeddingEvent.OUTPUT_DIST_WAIT` 的枚举注释说明了它的用途（`types.py:174-176`）："Useful for linking backward comms event in trace to forward event"。

【源码确认】EC 路径的 `OUTPUT_DIST_WAIT` 在 `embedding.py:429`。

### 9.3 `record_function` 名称清单（可直接在 trace 里搜）

【源码确认】

| 名称 | 位置 |
| --- | --- |
| `## {AwaitableClass} wait() ##` | `types.py:376` |
| `## all2all_data:kjt splits ##` | `dist_data.py:676`、`703` |
| `## all2all_data:kjt {label} ##` | `dist_data.py:999`、`1036` |
| `## all2all_data:recat_permute_gen ##` | `dist_data.py:515` |
| `## dist_init:recat_values vb ##` | `jagged_tensor.py:3581` |
| `## All2All_Pooled_fwd ##` / `## All2All_Pooled_bwd ##` | `comm_ops.py:1857`、`2099` |
| `## Variable_Batch_All2All_Pooled_fwd ##` / `_bwd ##` | `comm_ops.py:2210`、`2370` |
| `## All2All_Seq_fwd ##` / `## All2All_Seq_bwd ##` / `## All2All_Seq_bwd_permute ##` | `comm_ops.py:2602`、`2757`、`2660` |
| `## ReduceScatter_fwd ##` / `## ReduceScatter_bwd (all_gather) ##` | `comm_ops.py:2968`、`3047` |
| `## ReduceScatterV_fwd (tensor) ##` / `## ReduceScatterV_fwd ##` / `## ReduceScatterV_bwd (all_gather) ##` / `## ReduceScatterV_bwd (all_gather_v) ##` | `comm_ops.py:3271`、`3279`、`3351`、`3359` |
| `## ebc create mean pooling callback ##` / `## ebc apply mean pooling ##` | `embeddingbag.py:2934`、`3013` |

【源码确认】另有 `EventLoggingHandler.event_logger` 装饰器在 `INPUT_DIST` / `LOOKUP` / `OUTPUT_DIST` 三处加 `add_wait_counter=True`（`tw_sharding.py:305-307`、`embedding_lookup.py:1131-1133`、`tw_sharding.py:366-368`），`n=1000` 表示每 1000 次采样一次。

---

## 10. EC（sequence）三段式对比

【源码确认】`ShardedEmbeddingCollection` 的对应实现（`torchrec/distributed/embedding.py`）：

| 维度 | EBC（pooled） | EC（sequence） |
| --- | --- | --- |
| `input_dist` | `embeddingbag.py:2023-2120` | `embedding.py:1678-1761` |
| VBE 处理 | 用 `inverse_indices` 在 output 侧重索引 | 先 `pad_vbe_kjt_lengths` 补齐（`embedding.py:1698-1700`），再 `_compute_sequence_vbe_context`（`embedding.py:1744-1745`） |
| ctx | `EmbeddingBagCollectionContext` | `EmbeddingCollectionContext`（含 `features_before_input_dist`） |
| `compute` | 直接 lookup | 额外把 `features.lengths().view(-1, features.stride())` 写进 `sharding_ctx.lengths_after_input_dist`（`embedding.py:1773-1775`） |
| output_dist | `PooledEmbeddingsAllToAll` / `ReduceScatter` | `SequenceEmbeddingsAllToAll`（`dist_data.py:2540-2617`），需要 `lengths` / `input_splits` / `output_splits` / `unbucketize_permute_tensor` |
| 输出 | `KeyedTensor` | `Dict[str, JaggedTensor]`（`EmbeddingCollectionAwaitable`，`embedding.py:367`） |
| RW bucketize | `output_permute=False` | `output_permute=True`（`rw_sharding.py:530`），需 `unbucketize_permute_tensor` 反向重排 |
| 反向 | a2a + recat | a2a + `permute_2D/1D_sparse_data` 反重排（`comm_ops.py:2659-2676`） |

【源码确认】EC 的 `compute_and_output_dist`（`embedding.py:1856-1911+`）同样是"逐 sharding lookup + 立刻 output dist"，并且也支持 `defer_dp_lookup`（`embedding.py:1865`、`1876-1889`）。注意 EC 版本**没有** `wait_for_forward()` 调用（`embedding.py:1826-1844`），与 EBC 的 `embeddingbag.py:2203-2205` 不同。

【源码确认】EC 的 `output_dist` 在构造 awaitable 时会带上 `sharding_ctx.features_before_input_dist`（`embedding.py:1897-1900`）——sequence 输出需要原始 KJT 来重建 `JaggedTensor` 的 lengths/indices，这是 pooled 输出不需要的。

---

## 11. 关键源码索引表

| 主题 | 路径:行 |
| --- | --- |
| `EmbeddingEvent` 枚举 | `torchrec/distributed/types.py:165-176` |
| `Awaitable` / `wait()` / callbacks | `torchrec/distributed/types.py:367-384` |
| `LazyAwaitable`（`__torch_function__` / `__getattr__` / 魔术方法） | `torchrec/distributed/types.py:414-498`、`571-609` |
| `LazyGetItemMixin` / `GetItemLazyAwaitable` | `torchrec/distributed/types.py:533-568` |
| `ShardedModule` 四抽象方法 + `forward` | `torchrec/distributed/types.py:1295-1386` |
| `NullShardingContext` | `torchrec/distributed/types.py:1284-1286` |
| `Multistreamable`（`record_stream` 抽象） | `torchrec/streamable.py:15-27` |
| `construct_output_kt` | `torchrec/distributed/embeddingbag.py:427-442` |
| `VariableBatchEmbeddingBagCollectionAwaitable` | `torchrec/distributed/embeddingbag.py:445-524` |
| `EmbeddingBagCollectionAwaitable` | `torchrec/distributed/embeddingbag.py:527-576` |
| `EmbeddingBagCollectionContext` | `torchrec/distributed/embeddingbag.py:579-597` |
| mean-pooling 表登记 / `_has_mean_pooling_callback` | `torchrec/distributed/embeddingbag.py:782-796`、`887-889` |
| `_create_input_dist` / `_init_mean_pooling_callback` | `torchrec/distributed/embeddingbag.py:1819-1840`、`1842-1890` |
| `_create_lookups` / `_create_output_dist` | `torchrec/distributed/embeddingbag.py:1897-1901`、`1903-1940` |
| `_create_inverse_indices_permute_indices` | `torchrec/distributed/embeddingbag.py:1990-2007` |
| `EBC.input_dist` | `torchrec/distributed/embeddingbag.py:2023-2120` |
| `EBC.compute` / `output_dist` | `torchrec/distributed/embeddingbag.py:2122-2131`、`2133-2179` |
| `EBC._compute_and_output_dist_per_sharding` | `torchrec/distributed/embeddingbag.py:2181-2228` |
| `EBC.compute_and_output_dist` | `torchrec/distributed/embeddingbag.py:2230-2310` |
| `update_shards` 重置懒初始化 | `torchrec/distributed/embeddingbag.py:2391-2395` |
| `EBC.create_context` | `torchrec/distributed/embeddingbag.py:2515-2516` |
| `_create_mean_pooling_divisor` / `_apply_mean_pooling` | `torchrec/distributed/embeddingbag.py:2905-3003`、`3006-3022` |
| `EC.input_dist` / `compute` / `output_dist` | `torchrec/distributed/embedding.py:1678-1761`、`1763-1778`、`1780-1810` |
| `EC._compute_and_output_dist_per_sharding` / `compute_and_output_dist` | `torchrec/distributed/embedding.py:1812-1854`、`1856-1911` |
| `bucketize_kjt_before_all2all` | `torchrec/distributed/embedding_sharding.py:280-365` |
| `group_tables` | `torchrec/distributed/embedding_sharding.py:590-669` |
| `KJTListAwaitable` / `_set_sharding_context_post_a2a` | `torchrec/distributed/embedding_sharding.py:744-779`、`782-796` |
| `_set_sharding_context_intra_a2a` | `torchrec/distributed/embedding_sharding.py:799-818` |
| `KJTListSplitsAwaitable` | `torchrec/distributed/embedding_sharding.py:898-944` |
| `FusedKJTListSplitsAwaitable`（`tensors_dist` 标注） | `torchrec/distributed/embedding_sharding.py:961-1134`、`1111-1113` |
| `EmbeddingShardingContext` | `torchrec/distributed/embedding_sharding.py:1196-1204` |
| `BaseSparseFeaturesDist` / `BaseEmbeddingDist` / `EmbeddingSharding` | `torchrec/distributed/embedding_sharding.py:1207-1217`、`1238-1249`、`1252-1320` |
| `_get_recat` | `torchrec/distributed/dist_data.py:478-544` |
| `SplitsAllToAllAwaitable`（构造即发 a2a） | `torchrec/distributed/dist_data.py:617-880`、`703-717` |
| `KJTAllToAllTensorsAwaitable`（发起 / `clear_inputs` / `_wait_impl`） | `torchrec/distributed/dist_data.py:883-1120` |
| `KJTAllToAllSplitsAwaitable` | `torchrec/distributed/dist_data.py:1123-1293` |
| `KJTAllToAll` | `torchrec/distributed/dist_data.py:1404-1507` |
| `PooledEmbeddingsAwaitable` | `torchrec/distributed/dist_data.py:1575-1608` |
| `PooledEmbeddingsAllToAll` | `torchrec/distributed/dist_data.py:1611-1785` |
| `VariableBatchPooledEmbeddingsAllToAll` | `torchrec/distributed/dist_data.py:1788-1963` |
| `PooledEmbeddingsReduceScatter` / VBE 版 | `torchrec/distributed/dist_data.py:2114-2187`、`2190-2259` |
| `SequenceEmbeddingsAwaitable` / `SequenceEmbeddingsAllToAll` | `torchrec/distributed/dist_data.py:2315-2358`、`2374-2617` |
| `GRADIENT_DIVISION` 默认值 / setter | `torchrec/distributed/comm_ops.py:83`、`94-101` |
| `_permute_2D_sparse_data`（Triton 分派） | `torchrec/distributed/comm_ops.py:45-70` |
| `Request`（dummy tensor / record_stream / `_wait_impl`） | `torchrec/distributed/comm_ops.py:375-428` |
| `alltoall_pooled` | `torchrec/distributed/comm_ops.py:757-894` |
| `_recat_pooled_embedding_grad_out` | `torchrec/distributed/comm_ops.py:1680-1730` |
| `All2All_Pooled_Req` / `All2All_Pooled_Wait` | `torchrec/distributed/comm_ops.py:1780-1907`、`1910-2112` |
| `Variable_Batch_All2All_Pooled_Req` / `_Wait` | `torchrec/distributed/comm_ops.py:2115-2258`、`2260-2383` |
| `All2All_Seq_Req` / `All2All_Seq_Req_Wait` | `torchrec/distributed/comm_ops.py:2532-2679`、`2682-2772` |
| `ReduceScatter_Req` / `ReduceScatter_Wait` | `torchrec/distributed/comm_ops.py:2947-3002`、`3005-3056` |
| `ReduceScatterV_Req` / `ReduceScatterV_Wait` | `torchrec/distributed/comm_ops.py:3251-3311`、`3314-3368` |
| `CommOpGradientScaling` | `torchrec/distributed/embedding_lookup.py:598-619` |
| `GroupedPooledEmbeddingsLookup._forward` / `_apply_feature_processor_and_gradient_scaling` | `torchrec/distributed/embedding_lookup.py:1043-1066`、`1011-1041` |
| `GroupedPooledEmbeddingsLookup.forward` / `wait_for_forward` / `get_resize_awaitables` | `torchrec/distributed/embedding_lookup.py:1134-1189`、`1191-1206`、`1208-1216` |
| `_merge_variable_batch_embeddings` / `_vbe_splits` | `torchrec/distributed/embedding_lookup.py:870-889`、`891-` |
| `ReduceScatterResizeAwaitable` | `torchrec/distributed/batched_embedding_kernel.py:188-234` |
| `EmbeddingFusedOptimizer.zero_grad` / `step` | `torchrec/distributed/batched_embedding_kernel.py:2316-2322` |
| `BaseBatchedEmbeddingBag.forward`（TBE 调用） | `torchrec/distributed/batched_embedding_kernel.py:4039-4087` |
| `BatchedFusedEmbeddingBag`（TBE / fused optimizer / named_buffers / named_parameters） | `torchrec/distributed/batched_embedding_kernel.py:4750-4892` |
| `DPLookupAwaitable` | `torchrec/distributed/embedding_types.py:455-466` |
| `ShardedEmbeddingModule` | `torchrec/distributed/embedding_types.py:469-` |
| `TwSparseFeaturesDist` / `TwPooledEmbeddingDist` | `torchrec/distributed/sharding/tw_sharding.py:284-322`、`325-403` |
| `RwSparseFeaturesDist` / `RwPooledEmbeddingDist` | `torchrec/distributed/sharding/rw_sharding.py:370-540`、`543-613` |
| KJT `dist_labels` / `dist_splits` / `dist_tensors` / `dist_init` / `clear_storage` | `torchrec/sparse/jagged_tensor.py:3486-3492`、`3494-3502`、`3526-3533`、`3535-3615`、`3504-3524` |
| `validate_keyed_jagged_tensor` | `torchrec/sparse/jagged_tensor_validator.py:20-44` |
| `maybe_annotate_embedding_event` | `torchrec/distributed/utils.py:894-904` |
| DDP 包装与 comm hook | `torchrec/distributed/model_parallel.py:226-272`、`274-295`、`297-327`、`329-349` |
| `DMP.forward` / `init_data_parallel` | `torchrec/distributed/model_parallel.py:590-601`、`603-` |
| `KeyedOptimizer` / `CombinedOptimizer` | `torchrec/optim/keyed.py:34-78`、`321-375` |
| `apply_optimizer_in_backward`（已废弃） | `torchrec/optim/apply_optimizer_in_backward.py:16-59` |
| 流水线：提前释放 / 融合 splits 断言 / 预热 | `torchrec/distributed/train_pipeline/utils.py:269-291`、`294-309`、`773-803`；`train_pipelines.py:1235-1249` |
| MC 包装绕过懒初始化 | `torchrec/distributed/mc_embedding_modules.py:113-115`；`mc_embeddingbag.py:108-131` |

---

## 12. 待验证问题

1. 【待验证】**TBE backward 的更新时机**：`SplitTableBatchedEmbeddingBagsCodegen` 是否在同一个 backward kernel 里完成"梯度累加 + optimizer 更新 + optimizer state 更新"？本环境无 `fbgemm_gpu`，无法验证。TorchRec 侧只有间接证据（`named_buffers` 为空 + `_in_backward_optimizers`，`batched_embedding_kernel.py:4865-4886`）。
2. 【待验证】**`EmbeddingFusedOptimizer.zero_grad()` 只调 `set_learning_rate`** 是否意味着 fused 路径没有"梯度清零"概念（因为 TBE 内部直接消费梯度、不留 `.grad`）？需要一次端到端运行来确认 `.grad` 是否始终为 `None`。
3. 【待验证】**DDP 稠密梯度 allreduce 的具体 stream 与 bucket 划分**：`gradient_as_bucket_view=True` + `bucket_cap_mb` 的实际行为属于 PyTorch DDP 内部，本仓库只能确认参数被传入（`model_parallel.py:315-325`）。
4. 【待验证】**`KJTListSplitsAwaitable` 复用 `OUTPUT_DIST_WAIT` 标注**（`embedding_sharding.py:936-941`）是刻意的（为了在 trace 里把 input dist 的等待与 output dist 的等待归到同一类）还是笔误？需要对比 `FusedKJTListSplitsAwaitable` 的标注设计（`embedding_sharding.py:1111-1113` 用了 `KJT_TENSORS_DIST`）。
5. 【待验证】**绕过懒初始化导致 mean divisor 静默错误**（§8.1）能否实际复现？需要写一个把 `_has_uninitialized_input_dist` 置 `False` 但不调 `_init_mean_pooling_callback` 的 wrapper。
6. 【待验证】**`ctx.defer_dp_lookup` 的实际收益**：`DPLookupAwaitable` 推迟 DP lookup（`embeddingbag.py:2249-2260`），但 DP 分片本身无通信；收益是否来自"让有通信的 sharding 先发 collective"？需要 profile 对比。
7. 【待验证】**显存峰值是否真的在 `KJTAllToAllTensorsAwaitable` 存活期**（§7.3）：需要 `torch.cuda.max_memory_allocated` 分段采样才能确认；本文只给出"输入与输出缓冲同时存在"的源码事实。
8. 【待验证】**`USE_TRITON_POOLED_RECAT` / `TORCHREC_USE_FBGEMM_RECAT` 的端到端收益**：`comm_ops.py:135-144` 的 docstring 声称"a few host operations instead of about three per rank"，未做实测。
9. 【待验证】**调试设施的默认开关与开销**：`_check_int_overflow`（`dist_data.py:935-945`、`1171-1205`、`1255-1267`）与 `validate_collectives_enabled()` 的 collective tag 机制（`dist_data.py:1207-1237`、`embedding_sharding.py:1020-1031`）在生产是否默认开启、tag 不匹配时的具体行为、以及它们在热路径上的开销，都需要确认。
