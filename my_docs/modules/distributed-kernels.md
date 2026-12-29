# torchrec.distributed Embedding 计算内核与 Lookup

> 分析基准：仓库 `/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 所有行号均来自本次实际读取源码；标签约定：【源码确认】【运行验证】【设计推断】【待验证】。

---

## 1. 模块定位与设计目标

在 TorchRec 的分片执行链路中，`ShardedEmbeddingBagCollection` / `ShardedEmbeddingCollection` 把「稀疏特征分发（input_dist）→ 本地 lookup（compute）→ 输出分发（output_dist）」串成一条流水线。本文档覆盖的正是中间的 **compute 层**：把已经分发到本 rank 的 `KeyedJaggedTensor`（KJT）变成 embedding 张量的那一层。

它由两个子层组成：

| 子层 | 文件 | 职责 |
| --- | --- | --- |
| **Lookup 层** | `torchrec/distributed/embedding_lookup.py` | 持有若干 kernel，按 group 切分 KJT、逐组调用、处理 VBE 合并 / feature processor / 梯度缩放 |
| **Kernel 层** | `torchrec/distributed/embedding_kernel.py`、`batched_embedding_kernel.py`、`quant_embedding_kernel.py` | 把一个 `GroupedEmbeddingConfig`（一组表）实例化成 **一个** FBGEMM / Triton / TPU 批量算子，并负责 state_dict 与 fused optimizer 视图 |

设计目标（均可从源码结构反推）：

1. **表批处理（Table Batching）**：一个 group 内的多张表被打包进单个 TBE kernel，一次 kernel launch 完成全部表的 lookup，避免 per-table 的 launch 开销与 per-table 的权重/优化器状态碎片。
2. **optimizer 融合**：FUSED 类 kernel 把优化器（rowwise Adagrad / Adam 等）编译进反向 kernel，反向完成时权重已更新完毕，PyTorch autograd 侧不再持有梯度。
3. **存储分层**：同一套 kernel 抽象下支持 HBM / UVM / UVM+cache / SSD（RocksDB）/ 虚拟表（KV ZCH）多种放置策略。
4. **训练/推理双栈**：训练用 `SplitTableBatchedEmbeddingBagsCodegen`，推理用 `IntNBitTableBatchedEmbeddingBagsCodegen`，二者共享 `BaseBatchedEmbedding(Bag)` 的 state_dict / 命名参数约定。
5. **可移植性**：`triton_tbe/` 提供不依赖 FBGEMM CUDA 算子的 Triton 实现（并在 Blackwell 上进一步提供 CuTe DSL 路径）。

---

## 2. 目录与文件组织

| 文件 | 行数 | 内容摘要 |
| --- | --- | --- |
| `torchrec/distributed/embedding_kernel.py` | 627 | `BaseEmbedding` 抽象基类；hash-ZCH raw id 追踪；`get_state_dict`（ShardedTensor / DTensor 组装）；`weight_init_on_cpu` 相关辅助；虚拟表 ShardedTensor 构造 |
| `torchrec/distributed/batched_embedding_kernel.py` | 6788 | 训练态全部 kernel：`BaseBatchedEmbedding(Bag)`、`BatchedDense*`、`BatchedFused*`、`KeyValue*`、`ZeroCollision*`、`Triton*`、`BatchedTPU*`、2D 全分片变体；`EmbeddingFusedOptimizer` 等 4 个 fused optimizer；RES / SSD / KVZCH 参数装配 |
| `torchrec/distributed/embedding_lookup.py` | 1881 | `GroupedEmbeddingsLookup`（sequence）、`GroupedPooledEmbeddingsLookup`（pooled）、`MetaInfer*` 与 `InferGrouped*`（推理多 rank 聚合） |
| `torchrec/distributed/quant_embedding_kernel.py` | 902 | `QuantBatchedEmbeddingBag` / `QuantBatchedEmbedding`：`IntNBitTableBatchedEmbeddingBagsCodegen` 封装、FX 友好的 KJT 解包、`from_float` 量化 |
| `torchrec/distributed/quant_embedding.py` | 1559 | 推理态 `ShardedQuantEmbeddingCollection`（lookup 的组装与 compute/output_dist） |
| `torchrec/distributed/quant_embeddingbag.py` | 1000 | 推理态 `ShardedQuantEmbeddingBagCollection` |
| `torchrec/distributed/fused_params.py` | 227 | `fused_params` 中「只给 torchrec 用、不能透传给 TBE」的键注册表与过滤函数 `tbe_fused_params` |
| `torchrec/distributed/dp_fp32_grad.py` | 232 | DATA_PARALLEL + DENSE 表的 FP32 梯度 custom autograd Function 与替代 DDP 的 allreduce |
| `torchrec/distributed/triton_tbe/` | 15354（合计） | `triton_table_batched_embeddings.py`(6463)、`cute_tbe.py`(5343)、`triton_uvm_caching_table_batched_embeddings.py`(1723)、`triton_uvm_table_batched_embeddings.py`(81)、`triton_tbe_backward_*.py`、`cute_tbe_launchers.py`(558) |
| `torchrec/distributed/embedding_sharding.py` | 1337 | `group_tables`（分组融合的决策点）、`_get_compute_kernel_type`、`_prefetch_and_cached` |
| `torchrec/distributed/embedding_dim_bucketer.py` | 153 | `EmbDimBucketer`：dim 分桶策略 |
| `torchrec/distributed/embedding_types.py` | 811 | `EmbeddingComputeKernel` 枚举、`compute_kernel_to_embedding_location`、`ShardedEmbeddingTable`、`GroupedEmbeddingConfig` |
| `torchrec/distributed/fbgemm_qcomm_codec.py` | 253 | 通信量化编解码（**不属内核层**，仅在文档中说明边界） |

---

## 3. 内核抽象层次

### 3.1 类继承图

```mermaid
classDiagram
    nn_Module <|-- BaseEmbedding
    BaseEmbedding <|-- BaseBatchedEmbedding
    BaseEmbedding <|-- BaseBatchedEmbeddingBag

    BaseBatchedEmbedding <|-- BatchedDenseEmbedding
    BaseBatchedEmbedding <|-- BatchedFusedEmbedding
    BaseBatchedEmbedding <|-- KeyValueEmbedding
    BaseBatchedEmbedding <|-- ZeroCollisionKeyValueEmbedding
    BaseBatchedEmbedding <|-- QuantBatchedEmbedding
    BaseBatchedEmbedding <|-- BatchedTPUEmbedding

    BatchedFusedEmbedding <|-- ShardedBatchedFusedEmbedding
    ZeroCollisionKeyValueEmbedding <|-- ZeroCollisionEmbeddingCache
    ZeroCollisionKeyValueEmbedding <|-- ZeroCollisionEmbeddingEnrichmentCache

    BaseBatchedEmbeddingBag <|-- BatchedDenseEmbeddingBag
    BaseBatchedEmbeddingBag <|-- BatchedFusedEmbeddingBag
    BaseBatchedEmbeddingBag <|-- KeyValueEmbeddingBag
    BaseBatchedEmbeddingBag <|-- ZeroCollisionKeyValueEmbeddingBag
    BaseBatchedEmbeddingBag <|-- TritonBatchedFusedEmbeddingBag
    BaseBatchedEmbeddingBag <|-- QuantBatchedEmbeddingBag
    BaseBatchedEmbeddingBag <|-- BatchedTPUEmbeddingBag

    BatchedFusedEmbeddingBag <|-- ShardedBatchedFusedEmbeddingBag
    TritonBatchedFusedEmbeddingBag <|-- ChunkedShardedTritonBatchedFusedEmbeddingBag
```

【源码确认】上述各类的定义位置：`BaseEmbedding` `embedding_kernel.py:68`；`BaseBatchedEmbedding` `batched_embedding_kernel.py:2453`；`BaseBatchedEmbeddingBag` `batched_embedding_kernel.py:3944`；`BatchedDenseEmbedding` `:3887`；`BatchedFusedEmbedding` `:3525`；`ShardedBatchedFusedEmbedding` `:3677`；`KeyValueEmbedding` `:2642`；`ZeroCollisionKeyValueEmbedding` `:2841`；`ZeroCollisionEmbeddingCache` `:3202`；`ZeroCollisionEmbeddingEnrichmentCache` `:3430`；`BatchedDenseEmbeddingBag` `:6415`；`BatchedFusedEmbeddingBag` `:4750`；`ShardedBatchedFusedEmbeddingBag` `:6129`；`KeyValueEmbeddingBag` `:4157`；`ZeroCollisionKeyValueEmbeddingBag` `:4345`；`TritonBatchedFusedEmbeddingBag` `:4895`；`ChunkedShardedTritonBatchedFusedEmbeddingBag` `:5627`；`BatchedTPUEmbedding` `:6509`；`BatchedTPUEmbeddingBag` `:6588`；`QuantBatchedEmbeddingBag` `quant_embedding_kernel.py:332`；`QuantBatchedEmbedding` `quant_embedding_kernel.py:629`。

### 3.2 `BaseEmbedding`：最小契约

【源码确认】`embedding_kernel.py:68-183` 只定义了三件事：

- `forward(features: KeyedJaggedTensor) -> torch.Tensor`（抽象，`:77-88`）；
- `config -> GroupedEmbeddingConfig`（抽象，`:90-93`）；
- hash-ZCH（zero-collision）所需的 raw id 追踪：`init_raw_id_tracker`（`:95-116`）只在 `emb_module` 是 `SplitTableBatchedEmbeddingBagsCodegen` 时保存回调；`_get_hash_zch_identities_and_metadata`（`:118-183`）在 forward 前把各表追踪到的 raw id 拼成与 `features.values()` **逐元素对齐**的 `hash_zch_identities`，并断言行数一致（`:170-173`）。

### 3.3 `BaseBatchedEmbedding` / `BaseBatchedEmbeddingBag`

两者结构对称，差异只在 pooling：

| 能力 | `BaseBatchedEmbedding`（sequence） | `BaseBatchedEmbeddingBag`（pooled） |
| --- | --- | --- |
| 记录每表元信息 | `:2465-2505`（`_local_rows`/`_local_cols`/`_row_offset`/`_col_offset`/`_feature_table_map`/`table_name_to_count`） | `:3963-4005`（同左，额外 `_emb_names`/`_lengths_per_emb`） |
| pooling | 无（子类固定 `PoolingMode.NONE`） | `self._pooling = pooling_type_to_pooling_mode(config.pooling, sharding_type)`（`:3957-3961`） |
| forward | `:2539-2561`：`indices/offsets` + 可选 hash-ZCH 参数 | `:4039-4087`：额外传 `per_sample_weights`，并按 VBE 追加 `batch_size_per_feature_per_rank` / `vbe_output` / `vbe_output_offsets` |
| state_dict | `:2564-2579`：先 `flush()` 再 `get_state_dict` | `:4090-4105`：同上 |
| 权重视图 | `split_embedding_weights()` 直接委托 `emb_module`（`:2581-2583`） | `:4107-4109` |

【源码确认】两个 forward 都把索引/偏移按 `fused_params` 指定的 dtype 转换：
`features.values().to(self._embedding_table_index_type)`，类型来自 `get_embedding_table_index_type` / `get_embedding_table_offset_type`（`fused_params.py:200-227`，默认 `torch.int64`）。这为 int32 索引/偏移留了口子。

【源码确认】`BaseBatchedEmbeddingBag.forward` 对 `per_sample_weights` 做了保护：非浮点权重直接丢弃（`:4053-4055`），避免把整型 KJT 权重误当 sample weight。

【源码确认】`init_parameters`（`:2507-2537` / `:4007-4037`）对 `float8_e4m3fn`/`float8_e5m2` 走「先在原 dtype 缓冲上 uniform 再 copy」的路径，因为 fp8 不支持 `uniform_`。

---

## 4. 分组融合与 FBGEMM TBE 封装

### 4.1 为什么要分组融合

【设计推断】结合 `EmbDimBucketer` 的注释（`embedding_dim_bucketer.py:36-48`）与 kernel 构造代码可归纳出三条动机：

1. **launch 次数**：一个 group → 一个 TBE → 一次 forward kernel、一次 backward kernel、一次 optimizer 更新；
2. **缓存效率**：UVM caching 的 cache slot 按 group 内 `max(embedding_dim)` 分配，维度差异大的表混在一组会浪费 HBM、抬高 miss rate；
3. **寄存器/占用率**：全 HBM 场景下 kernel 的寄存器分配由最大 dim 决定，窄表会被宽表拖累。

### 4.2 分组依据（grouping key）

【源码确认】`embedding_sharding.py:590-737` 的 `group_tables` 对每个 rank 的表列表做分组，key 为 12 元组（`:643-661`）：

```python
grouping_key = (
    table.data_type if not is_inference else None,
    table.pooling,
    table.has_feature_processor,
    tuple(sorted(group_fused_params.items())),
    _get_compute_kernel_type(table.compute_kernel),
    bucketer.get_bucket(table.local_cols, table.data_type),
    _prefetch_and_cached(table),
    table.use_virtual_table if is_inference else None,
    table.enable_embedding_update,
    table.stash_weights,
    table.grouped_int4_group_size if is_inference else None,
    table.kv_zch_gpu_bucket_wise if is_inference else None,
)
```

要点：

- **`data_type` 必须一致**：TBE 的 `weights_precision` 是 kernel 级参数（`batched_embedding_kernel.py:3551`、`4785`）。
- **`pooling` 必须一致**：`PoolingMode` 是 kernel 级参数（`self._pooling` → `:4814`）。
- **compute kernel 归一化**：`_get_compute_kernel_type`（`embedding_sharding.py:514-531`）把 `FUSED_UVM` / `FUSED_UVM_CACHING` 折叠为 `FUSED`，`QUANT_UVM` / `QUANT_UVM_CACHING` 折叠为 `QUANT`。所以**放置策略不同但计算类型相同的表仍会被分到同一组**，靠 kernel 内部的 `embedding_specs` 里 per-table 的 `EmbeddingLocation` 区分（`:3534-3549`）。
- **fused_params 参与分组**：`_get_grouping_fused_params`（`:484-511`）做浅拷贝并剔除 `cache_load_factor`、`ssd_table_list`、`bag_size_hints`（避免因为缓存容量不同而拆组），`USE_ONE_TBE_PER_TABLE` 会被替换成表名以强制单表成组。
- **推理态**（`_all_tables_are_quant_kernel`，`:561-567`）下 `data_type` 不参与分组，改用 `grouped_int4_group_size` / `kv_zch_gpu_bucket_wise`（同一个 TBE 只能用一种行格式）。
- 分组后重新计算 `cache_load_factor` 为组内加权平均（`:693-695`），并为 Triton kernel 汇总 `bag_size_hints`（`:697-703`，`_get_grouped_bag_size_hints` `:570-586`）。

### 4.3 dim bucketing 策略

【源码确认】`group_tables` 构造两个 bucketer（`embedding_sharding.py:615-622`）：

| 表类型 | 策略 | 效果 |
| --- | --- | --- |
| `_prefetch_and_cached(table) == True`（KEY_VALUE / 虚拟表 / 开了 `prefetch_pipeline` 的 UVM_CACHING） | `ALL_BUCKETS` | 不同 dim 一定拆组 |
| 其余 | `SINGLE_BUCKET` | 无论 dim，全部同组 |

`_prefetch_and_cached` 定义在 `embedding_sharding.py:534-558`。桶的键是 **dim 的字节数**：`dim_in_bytes = dim * DATA_TYPE_NUM_BITS[dtype] // 8`（`embedding_dim_bucketer.py:152-153`），因此不同 dtype 的相同 dim 也会分到不同桶。

【源码确认】`EmbDimBucketerPolicy` 还提供 `CACHELINE_BUCKETS`（`embedding_dim_bucketer.py:28`、`127-147`，按 128B cacheline 对齐分桶），注释称其「一般优于 ALL_BUCKETS」，但 `group_tables` 当前并未使用该策略（只用了 `ALL_BUCKETS`/`SINGLE_BUCKET`）。

### 4.4 kernel 构造：`embedding_specs` 与 `feature_table_map`

【源码确认】`BatchedFusedEmbeddingBag.__init__`（`batched_embedding_kernel.py:4753-4838`）：

```python
SplitTableBatchedEmbeddingBagsCodegen(
    embedding_specs=list(zip(self._local_rows, self._local_cols, managed, compute_devices)),
    feature_table_map=self._feature_table_map,
    pooling_mode=self._pooling,
    weights_precision=weights_precision,
    device=device,
    table_names=[t.name for t in config.embedding_tables],
    embedding_shard_info=list(zip(self._num_embeddings, self._embedding_dims,
                                  self._row_offset, self._col_offset)),
    res_params=res_params,
    **fused_params,
)
```

关键点：

- `embedding_specs` 的每一项是 `(local_rows, local_cols, EmbeddingLocation, ComputeDevice)`。`local_cols` 是**本 rank 的列数**（column-wise 分片后小于 `embedding_dim`），因此 CW 分片的多个 shard 在 TBE 内是**独立的物理表**；
- `feature_table_map` 由基类构造：`self._feature_table_map.extend([idx] * table_config.num_features())`（`:4002`），即「特征 → 物理表」映射，多特征共享一张表时会出现重复下标；
- `table_names` / `embedding_shard_info` 把「表名 + 全局形状 + 行/列偏移」传给 FBGEMM，用于 checkpoint 元数据与 rowwise 优化器状态的全局偏移推导；
- `managed` 的取值来自 `compute_kernel_to_embedding_location`（`embedding_types.py:174-201`）：`DENSE/FUSED/QUANT/KEY_VALUE/*_VIRTUAL_TABLE/FUSED_TRITON/UNFUSED_TPU → DEVICE`；`FUSED_UVM/QUANT_UVM/TRITON_UVM → MANAGED`；`*_UVM_CACHING → MANAGED_CACHING`。CUDA 设备上走该映射；MTIA 强制 `EmbeddingLocation.HOST`（让 FBGEMM 走 CPU 路径但张量建在 MTIA 上，`:4776-4780`）；其他一律 CPU + HOST（`:4781-4783`）。
- `**fused_params` 直接透传给 FBGEMM 构造函数（`:4827`），因此 `fused_params` 中任何非 TBE 参数都会导致构造失败——这就是 `fused_params.py:tbe_fused_params`（`:161-191`）与 `embedding_sharding.py:684-692` 逐键过滤存在的原因。

【源码确认】`_assert_local_cols_divisible_by_4`（`:2631-2639`）在 `BatchedFusedEmbeddingBag`、`KeyValueEmbeddingBag`、`TritonBatchedFusedEmbeddingBag`、`ChunkedSharded...` 构造时被调用，断言 `local_cols % 4 == 0`（FBGEMM CUDA 算子要求）。

### 4.5 训练态与推理态 kernel 的差异

| 维度 | 训练态 `BatchedFused*` | 推理态 `QuantBatched*` |
| --- | --- | --- |
| 底层算子 | `SplitTableBatchedEmbeddingBagsCodegen`（`:4808`）/ `DenseTableBatchedEmbeddingBagsCodegen`（`:6436`） | `IntNBitTableBatchedEmbeddingBagsCodegen` / `KVEmbeddingInference`（`quant_embedding_kernel.py:467`、`:749`） |
| 权重 | FP32/FP16/BF16/NFP8 浮点权重 | INT8/INT4/INT2 打包权重 + per-row scale/bias |
| optimizer | 融合进反向（`FusedOptimizerModule`） | 无（`torch.no_grad()` 语义，forward-only） |
| autograd | 有图；`named_buffers` 被清空（`:4865-4873`），`named_parameters` 返回带 `EmptyFusedOptimizer` 的 `nn.Parameter` | 无图；权重通过 `named_buffers` 暴露（`quant_embedding_kernel.py:562-585`） |
| 索引 | `int64`（可配 int32） | `int32`（`_unwrap_kjt` 强制 `.int()`，`quant_embedding_kernel.py:248-249`） |
| row alignment | 无显式参数 | `row_alignment = 16 if cuda else 1`（`quant_embedding_kernel.py:379`、`:673`） |
| FX 追踪 | 无特殊处理 | 一整套 `@torch.fx.wrap` 的 KJT 解包函数（`:235-310`），并区分 `call_module` / `call_function` 两种调用方式（`:509-517`） |

---

## 5. Optimizer 融合与反向更新

### 5.1 用户侧入口

【源码确认】用户通过 `torchrec.optim.apply_optimizer_in_backward`（`torchrec/optim/apply_optimizer_in_backward.py:16-59`，内部转调 `torch.distributed.optim._apply_optimizer_in_backward`）在**分片前**给 `nn.Parameter` 挂上 `_optimizer_classes` / `_optimizer_kwargs`。

【源码确认】分片时 `embeddingbag.py:344-365`（EBC）与 `embedding.py:251-261`（EC）读取这两个属性：

```python
optimizer_class = optimizer_classes[0]
if optimizer_class and "optimizer" not in optimizer_params:
    optimizer_params["optimizer"] = optimizer_type_to_emb_opt_type(optimizer_class)
per_table_fused_params = merge_fused_params(fused_params, optimizer_params)
per_table_fused_params = add_params_from_parameter_sharding(per_table_fused_params, parameter_sharding)
per_table_fused_params = convert_to_fbgemm_types(per_table_fused_params)
```

`optimizer_type_to_emb_opt_type`（`utils.py:657-677`）把 `torch.optim.SGD/Adam` 与 torchrec 的 `RowWiseAdagrad` 等映射到 `EmbOptimType`，映射表见 `utils.py:640-654`；未收录的 optimizer class 直接 `ValueError`。

### 5.2 数据流：optimizer 如何进入反向

```mermaid
flowchart TD
    A["apply_optimizer_in_backward<br/>param._optimizer_classes / _optimizer_kwargs"] --> B["embeddingbag.py:344-365<br/>optimizer_type_to_emb_opt_type"]
    B --> C["per-table fused_params['optimizer'] = EmbOptimType"]
    C --> D["embedding_sharding.group_tables:643-661<br/>fused_params 参与 grouping key"]
    D --> E["BatchedFusedEmbeddingBag.__init__:4808-4828<br/>**fused_params 透传给 SplitTBE"]
    E --> F["EmbeddingFusedOptimizer(config, emb_module, pg)<br/>:4833-4837"]
    F --> G["反向 kernel 内直接更新权重<br/>（无 .grad，权重为 buffer）"]
    G --> H["EmbeddingFusedOptimizer.step()<br/>:2320-2322 仅同步 learning rate"]
```

【源码确认】`EmbeddingFusedOptimizer`（`batched_embedding_kernel.py:1888-2328`）继承 `FusedOptimizer`，构造时把 `params`（每表一个 `ShardedTensor`，键为 `"{table}.weight"`）与 `state`（每表 `{"{table}.momentum1": ShardedTensor|DTensor, ...}`）交给基类（`:2314`）。它的 `step()` / `zero_grad()` 只做一件事：`self._emb_module.set_learning_rate(self.param_groups[0]["lr"])`（`:2316-2322`）——真正的更新已在反向 kernel 中完成。

【源码确认】额外接口：`set_optimizer_step`（`:2324-2325`）与 `update_hyper_parameters`（`:2327-2328`）直接转发给 TBE，用于外部 LR scheduler / 超参变更。

### 5.3 fused optimizer 状态的 ShardedTensor 元数据

优化器状态的全局形状与表不同（rowwise 状态只有 1 列、单值状态只有 1 个元素），因此需要单独推导元数据。【源码确认】`EmbeddingFusedOptimizer.__init__` 内定义三个推导函数：

| 状态类型 | 判定条件（`:2204-2238`） | 元数据推导 | 全局 size |
| --- | --- | --- | --- |
| 单值（single value） | `optim_state.nelement() == 1 and state_key != "momentum1"` | `get_optimizer_single_value_shard_metadata_and_global_metadata`（`:1917-1951`）：每个表 shard 对应 1 个元素，offset 依次 +1 | `[len(shards_metadata)]` |
| rowwise | `optim_state.dim() == 1` | `get_optimizer_rowwise_shard_metadata_and_global_metadata`（`:1953-2027`） | `[table_rows * len_rw_shards * grid_shard_cw_count]` |
| pointwise | 其他 | `get_optimizer_pointwise_shard_metadata_and_global_metadata`（`:2029-2063`）：直接复用表的 shard 元数据 | 表的 global size |

【源码确认】rowwise 分支有两处特殊处理：

- **column-wise 分片**（`sharding_dim == 1`）时按 `shard_offsets[1]` 排序后重建**行方向** offset（`:1963-1970`、`:1981-1984`），因为 rowwise 动量是按行聚合的、与列切分无关；
- **grid sharding**（`is_grid_sharded`，判定见 `:2185-2190`：`local_cols != embedding_dim and local_rows != num_embeddings`）时用 rolling offset 处理行数不均（`:1977-1980`），全局行数要乘以 CW 分片数（`:2004-2009`，`_get_grid_shard_cw_count` `:1291-1299`）。

【源码确认】状态键命名兼容旧 checkpoint：第 0 个状态强制叫 `"momentum1"`，其余用 FBGEMM 返回的真实键名（`:2298-2312`）。

【源码确认】当 `table_config.dtensor_metadata` 存在时，优化器状态走 `DTensor.from_local` + `LocalShardsWrapper`（`:2256-2285`），且 rowwise 状态无论表如何分片都使用 `Shard(0)`（`:2258-2266`）。

### 5.4 DENSE 表与 FP32 梯度

【源码确认】`BatchedDenseEmbeddingBag`（`:6415-6506`）没有融合优化器，权重是真正的 `nn.Parameter`（`DenseTableBatchedEmbeddingBagsCodegen.weights`），由外部 optimizer 训练。它额外支持 **FP32 梯度**：当 `should_use_dp_fp32_grad(fused_params)`（`fused_params.py:194-197`，键 `__dp_tables_use_rowwise_adagrad`）为真且权重精度非 FP32 时，置 `self._emb_module.weights.grad_dtype = torch.float32`（`:6456-6461`），forward 改走 `DpFp32GradDenseLookup.apply`（`:6474-6485`）。

【源码确认】`dp_fp32_grad.py` 的机制：

- `DpFp32GradDenseLookup.forward`（`:47-73`）在 `torch.no_grad()` 下做 FP16 前向，只保存 `indices/offsets/psw`；
- `backward`（`:75-87`）新建一个 **FP32 scratch 权重**，`enable_grad()` 重跑 `_dense_lookup` 并 `torch.autograd.grad` 求导，从而得到 FP32 梯度（pooled lookup 的权重梯度是 output grad 的 scatter-add，与权重值无关，因此重算是安全的）；
- 因 DDP 要求 `grad.dtype == param.dtype`，这类 lookup 不包 DDP，改由 `register_dp_fp32_grad_allreduce`（`:203-232`）在 backward 末尾统一 `div_(world_size)` + `all_reduce(SUM)`；顺序固定以避免各 rank 钩子触发顺序不一致（`_BackwardReducer`，`:129-197`）；
- 不支持需要梯度的 per-sample weights（position-weighted 表），显式抛错（`:58-62`）。

---

## 6. Cache / UVM / SSD offload 与 compute kernel 选择

### 6.1 kernel 选择流程

```mermaid
flowchart TD
    P["Planner 产出 ParameterSharding<br/>compute_kernel + cache_params / key_value_params"] --> Q["utils.add_params_from_parameter_sharding:730-839<br/>展开成 fused_params"]
    Q --> R["group_tables:590-737<br/>按 data_type/pooling/fused_params/kernel/dim 桶 分组"]
    R --> S{"lookup._create_embedding_kernel"}
    S -->|DENSE| T1["BatchedDenseEmbedding(Bag)"]
    S -->|FUSED| T2["BatchedFusedEmbedding(Bag)<br/>2D+FULLY_SHARDED → ShardedBatchedFused*"]
    S -->|FUSED_UVM / FUSED_UVM_CACHING| T3["同 FUSED（grouping 时已折叠）<br/>EmbeddingLocation=MANAGED / MANAGED_CACHING"]
    S -->|KEY_VALUE| T4["KeyValueEmbedding(Bag)<br/>SSDTableBatchedEmbeddingBags"]
    S -->|SSD/DRAM/DRAM_SSD_VIRTUAL_TABLE| T5["ZeroCollisionKeyValue*<br/>+ ZeroCollisionEmbeddingCache"]
    S -->|FUSED_TRITON / TRITON_UVM| T6["TritonBatchedFusedEmbeddingBag"]
    S -->|UNFUSED_TPU| T7["BatchedTPUEmbedding(Bag)"]
    S -->|其他| T8["raise ValueError('Compute kernel not supported')"]
```

【源码确认】两个 lookup 的分派点：sequence 侧 `embedding_lookup.py:259-378`，pooled 侧 `embedding_lookup.py:703-809`。不支持的 kernel 一律 `ValueError`（`:378`、`:809`）。

### 6.2 `CacheParams` → FBGEMM 参数

【源码确认】`CacheParams` 定义于 `types.py:655-716`（字段 `algorithm` / `load_factor` / `reserved_memory` / `precision` / `prefetch_pipeline` / `stats` / `multipass_prefetch_config`），在 `utils.py:772-787` 被翻译为 fused_params 键：

| CacheParams 字段 | fused_params 键 |
| --- | --- |
| `algorithm` | `cache_algorithm` |
| `load_factor` | `cache_load_factor` |
| `reserved_memory` | `cache_reserved_memory` |
| `precision` | `cache_precision` |
| `prefetch_pipeline` | `prefetch_pipeline` |
| `multipass_prefetch_config` | `multipass_prefetch_config` |

【源码确认】`BatchedFused*` 在透传前补默认值：若未指定 `cache_precision`，则取 `weights_precision`（`:3561-3562`、`:4794-4795`）；**NFP8 权重例外**，cache 精度强制降为 FP16（`:4796-4797`）。

【源码确认】其他与存储放置相关、直接来自 `ParameterSharding` 的键：`enforce_hbm`、`stochastic_rounding`、`bounds_check_mode`、`output_dtype`（`utils.py:789-799`）。并且会**按 kernel 类型清理不适用键**：非 `FUSED`/`FUSED_TRITON` 移除 `__register_enable_fs_2d_async_allgather`，非 Triton 移除 `fused_bounds_check`/`enable_triton_tbe_optimizations`/`cute_kernels`/`tbe_chunk_size_limit`，非 DATA_PARALLEL 移除 `__dp_tables_use_rowwise_adagrad`（`utils.py:752-768`）。

### 6.3 SSD / KV 参数装配

【源码确认】`_populate_ssd_tbe_params`（`batched_embedding_kernel.py:818-910`）：

1. 用 `inspect.signature(SSDTableBatchedEmbeddingBags.__init__)` 过滤 fused_params，不在签名内的键仅告警后丢弃（`:836-851`）；
2. L1 cache 大小：`_ssd_tbe_cache_sets`（`:743-768`）——若未显式给 `cache_sets`，用 `cache_load_factor * sum(local_rows) / assoc`（默认 load factor 0.2，assoc 来自 `get_cache_assoc`，`:62-69` 有 fbgemm 版本兼容 fallback），并按 `max_l1_cache_size`（MB）封顶；
3. `key_value_l1_device_bytes`（`:771-815`）给出 L1 实际设备字节数估算（`cache_sets * assoc * (element_size * row_dim + slot_state_bytes)`），明确「`max_l1_cache_size` 只约束权重部分，因此实际占用可能超过它」；
4. 初始化范围：`_generate_init_range_for_virtual_tables`（`:913-954`），虚拟表默认 `±sqrt(1/4e9)`（FP32）或 `±0.001`；非虚拟表用组内 min/max 的算术平均（`:871-886`，注释承认不支持 per-table 初始化范围）；
5. `ssd_storage_directory` 支持 `@local_rank` 占位替换（`:888-895`），未指定时 `tempfile.mkdtemp()`；
6. 注入 `table_names`、`res_params` 与 `enable_raw_embedding_streaming`（`:904-908`）。

【源码确认】`KeyValueEmbeddingBag.__init__`（`:4157-4204`）随后构造 `SSDTableBatchedEmbeddingBags`，其中 `ssd_cache_location` 由 `compute_kernel_to_embedding_location(compute_kernel)` 转成 `fbgemm_gpu.tbe.config.EmbeddingLocation`，`pooling_mode` 转成 `SSDPoolingMode`。其 `init_parameters` 是空实现（`:4206-4211`）——SSD 表不需要初始化权重。

【源码确认】`KeyValueParams`（`types.py:719-...`，含 `ssd_storage_directory` / `ssd_rocksdb_write_buffer_size` / `l2_cache_size` / `max_l1_cache_size` / `enable_async_update` / `bulk_init_chunk_size` / `lazy_bulk_init_enabled` / `enable_raw_embedding_streaming` / `kvzch_tbe_config` 等）在 `utils.py:811-830` 通过 `asdict()` 整体并入 fused_params（过滤掉 None）。

### 6.4 虚拟表（KV ZCH）参数装配

【源码确认】`_populate_zero_collision_tbe_params`（`:1019-1247`）按 `virtual_table_eviction_policy` 的类型把逐表参数打包成数组：

| 策略 | 生效参数 | eviction_strategy |
| --- | --- | --- |
| `CountBasedEvictionPolicy` | `counter_thresholds` / `counter_decay_rates` / `training_id_eviction_trigger_count` | 1 |
| `TimestampBasedEvictionPolicy` | `ttls_in_mins` / `training_id_keep_count` | 0 |
| `FeatureScoreBasedEvictionPolicy` | `feature_score_counter_decay_rates` / `training_id_eviction_trigger_count` / `training_id_keep_count` / `ttls_in_mins` / `enable_eviction_for_feature_score_eviction_policy` | 5 |
| `FeatureL2NormBasedEvictionPolicy` | `l2_weight_thresholds` | 3 |
| `NoEvictionPolicy` | 仅占位，不启用 eviction（`:1043-1044`） | — |

【源码确认】同一 TBE 内混用不同 eviction strategy 会抛 `ValueError`（`:1096-1099`、`:1112-1115`、`:1125-1128`）；缺 `kvzch_tbe_config` 直接断言失败（`:1062-1064`）。

【源码确认】`_resolve_eviction_check_interval_batch`（`:957-983`）与 `_eviction_coordination_kwargs`（`:986-1017`）用于兼容旧版 fbgemm：弃用字段 `eviction_free_mem_check_interval_batch` 只在 `kvzch_eviction_trigger_mode == 5`（free_mem）时生效，其他模式告警后忽略。

### 6.5 Triton kernel 的存储选择

【源码确认】`TritonBatchedFusedEmbeddingBag.__init__`（`:4906-5045`）不走 `**fused_params` 透传，而是**逐键显式取用**并选择 TBE 子类：

| 条件 | TBE 类 |
| --- | --- |
| `TRITON_UVM` 且 `cache_sets` 已配置 | `TritonUVMCachingTableBatchedEmbeddingBags`（`:4980-4994`） |
| `TRITON_UVM` 且 `forward_block_limit` / `vbe_forward_block_limit` 非 0 | `TritonUVMCappedTableBatchedEmbeddingBags`（`:4995-5000`） |
| `TRITON_UVM`（其余） | `TritonUVMTableBatchedEmbeddingBags`（`:5002-5006`） |
| `FUSED_TRITON` | `TritonTableBatchedEmbeddingBags`（`:5002-5006`） |

【源码确认】二者不能同时开启（`:4975-4978`）；`cute_kernels=True` 要求非 UVM（`:5008-5012`），且在 `triton_table_batched_embeddings.py:5006-5007` 校验需要 Blackwell（sm_100+）。

【源码确认】`triton_uvm_table_batched_embeddings.py:18-61` 覆盖 `_allocate_weight`：`uvm_host_mapped=True` 用 `torch.ops.fbgemm.new_unified_tensor(is_host_mapped=True)`，否则 `new_managed_tensor`；且整个 forward 包在 `torch.no_grad()` 中（`:47-60`），即 UVM Triton 路径是 forward-only 的（该文件没有 backward）。

---

## 7. Lookup 层

### 7.1 `GroupedEmbeddingsLookup`（sequence）

【源码确认】`embedding_lookup.py:216-568`。

- 构造（`:223-257`）：`self._emb_modules: nn.ModuleList`，每个 `GroupedEmbeddingConfig` 一个 kernel；`self._feature_splits` 为每组特征数；注册 `_dummy_embs_tensor`（`requires_grad=True` 的空张量）用于「空 rank」返回。
- `forward`（`:425-442`）：

```python
features_by_group = sparse_features.split(self._feature_splits)
for emb_op, features in zip(self._emb_modules, features_by_group):
    lookup = emb_op(features).view(-1)
    embeddings.append(lookup)
    if self.optim_state_tracker_fn is not None:
        self.optim_state_tracker_fn(features, lookup, emb_op)
return embeddings_cat_empty_rank_handle(embeddings, self._dummy_embs_tensor)
```

即 sequence 输出被 `view(-1)` 拉平后按 dim=0 拼接（`:182-194`：0 个 → dummy，1 个 → 直接返回，≥2 → `torch.cat`）。

- `prefetch`（`:380-420`）：仅当某组含 `FUSED_UVM_CACHING`/`KEY_VALUE`/虚拟表 kernel 时才需要（构造时置 `_need_prefetch`，`:266-274`）；对 `SplitTableBatchedEmbeddingBagsCodegen`/`SSDTableBatchedEmbeddingBags` 若未开 `prefetch_pipeline` 会 `logging.error` 提示「反向时 cache 位置可能错误导致结果错误」（`:393-412`）。

### 7.2 `GroupedPooledEmbeddingsLookup`（pooled）

【源码确认】`embedding_lookup.py:622-1332`。

#### forward 数据流

```mermaid
flowchart TD
    K["sparse_features: KeyedJaggedTensor"] --> F{"variable_stride_per_key?"}
    F -->|否| S1["split(self._feature_splits)"]
    S1 --> P1["每组: _apply_feature_processor_and_gradient_scaling:1011-1041"]
    P1 --> E1["emb_op(features) → BaseBatchedEmbeddingBag.forward:4039-4087"]
    E1 --> C1["embeddings_cat_empty_rank_handle(dim=1):1185-1189"]

    F -->|是 且 多 kernel| M{"含 Triton / batched TPU?"}
    M -->|是| M1["_merge_variable_batch_embeddings(_forward(...), _vbe_splits(...)):1158-1167"]
    M -->|否| D{"含 Dense kernel?"}
    D -->|全是 Dense| D1["_forward(...) → torch.cat(dim=0):1171-1173"]
    D -->|混合| D2["raise ValueError:1174-1179"]
    D -->|无 Dense| V["_forward_with_vbe_merging:1068-1129"]

    V --> V1["_vbe_splits:891-932<br/>按 rank-major 算每组每特征的输出长度"]
    V1 --> V2{"device == mtia?"}
    V2 -->|是| V3["_merge_variable_batch_embeddings（split+cat）:1082-1085"]
    V2 -->|否| V4["_create_vbe_output_and_offsets:947-1009<br/>预分配 1D 输出 + 每组 offsets"]
    V4 --> V5["offsets 经 pinned CPU 张量 non_blocking 上传:1094-1102"]
    V5 --> V6["逐组 emb_op(features, vbe_output, vbe_output_offsets):1118-1122"]
    V6 --> V7["返回单一预分配 vbe_output"]
```

#### 关键实现点

【源码确认】**weighted / 梯度缩放**：`_apply_feature_processor_and_gradient_scaling`（`:1011-1041`）先跑 feature processor（若 `config.has_feature_processor`），再对 `config.is_weighted` 的组用 `CommOpGradientScaling.apply(features._weights, self._scale_gradient_factor)` 包一层 autograd（`:598-620`：forward 恒等、backward 乘 `1/factor`）。`factor` 在构造时确定：`world_size if scale_weight_gradients and get_gradient_division() else 1`（`:693-697`）。

【源码确认】**feature score 自动收集**：当虚拟表使用 `FeatureScoreBasedEvictionPolicy` 且开启 `enable_auto_feature_score_collection` 时（构造期 `:651-666`），feature weights 与 score weights 被拼成 `float64` 视图塞回 `features._weights`（`:1025-1036`），在 `ZeroCollisionKeyValueEmbeddingBag.forward` 中再拆开分别作为 `per_sample_weights` 与 `weights` 传给 SSD TBE（`batched_embedding_kernel.py:4700-4713`）。

【源码确认】**VBE 预分配输出**：`_create_vbe_output_and_offsets`（`:947-1009`）在目标设备上直接 `torch.empty` 一维输出（注释「Citrine C3：直接在目标设备分配以避免一次拷贝」），并按 **rank-major** 顺序计算每个 TBE 每个 rank 的写入 offset，使多个 TBE 的输出天然拼成最终布局，避免后续 `cat`。`_vbe_splits`（`:891-932`）负责计算每个 TBE 各特征在各 rank 的输出长度 = `stride * dim`，并校验 `n_ranks == world_size`（`:919-924`）。

【源码确认】**VBE 与 kernel 能力耦合**：预分配路径要求 TBE 支持 `vbe_output`/`vbe_output_offsets`（Split/SSD）。Triton、TPU batched lookup、Dense TBE 自建输出，因此分别回退（`:1154-1179`）；Dense 与 Split/SSD **混合**直接报错（`:1174-1179`）。

【源码确认】`wait_for_forward`（`:1191-1206`）在 output_dist 的集合通信前同步 Triton kernel（kernel 内部用 CUDA event，`triton_table_batched_embeddings.py:5678-5712`），非 Triton kernel 为 no-op。

### 7.3 推理侧 lookup

【源码确认】推理侧有三层：

| 类 | 位置 | 作用 |
| --- | --- | --- |
| `MetaInferGroupedEmbeddingsLookup` / `MetaInferGroupedPooledEmbeddingsLookup` | `:1335-1497` / `:1500-1665` | **单 rank** 的 lookup，kernel 固定为 `QuantBatchedEmbedding(Bag)`；`state_dict`/`named_buffers` 逐 kernel 聚合 |
| `InferGroupedPooledEmbeddingsLookup` / `InferGroupedEmbeddingsLookup` | `:1732-1813` / `:1817-1881` | **跨 rank** 聚合：持有 `_embedding_lookups_per_rank`，forward 接收 `InputDistOutputs` 并逐 rank 调用（`:1797-1813`） |
| `InferGroupedLookupMixin` | `:1668-1729` | 提供跨 rank 的 forward / state_dict / load_state_dict / named_parameters / named_buffers 模板 |

【源码确认】空 rank 处理：`_is_empty_rank` 记录每个 rank 是否无 config（`:1758-1779`），forward 时只对非空 rank 取 features（`:1802-1806`）；单 rank 内部 `grouped_configs` 为空时返回 `dummy_tensor(...)`（`:1578-1583`）。

【源码确认】`shard_index` 只在「跨设备类型异构分片」或「含虚拟表」时等于 rank（`:1766-1778`、`:1847-1859`），因为只有这两种情况才假定 row_wise 分片并需要用它计算虚拟表的 shard row offsets（`quant_embedding_kernel.py:126-146`）。

---

## 8. state_dict 与 ShardedTensor 对接

### 8.1 权重：kernel → ShardedTensor

【源码确认】链路为 `kernel.state_dict()` → `get_state_dict(...)`（`embedding_kernel.py:417-627`）。

`get_state_dict` 的三分支：

1. **DTensor 分支**（`:495-521`）：`embedding_table.dtensor_metadata` 存在时，收集 `(local_tensor, offsets)`；`LocalShardsWrapper` 需要把 wrapper 内的 fragment offset 与 shard offset 相加（`:503-519`）。
2. **ShardedTensor 分支**（`:522-583`）：以 `table.global_metadata` 为全局元数据、`table.local_metadata` 为本地 shard 元数据构造 `Shard(param, local_metadata)`；若 `use_virtual_size`，会 deepcopy 元数据并把其他 rank 的 shard 尺寸填 0、offset 特殊处理（`:532-563`）；`realign_shard_devices=True` 时用 `align_shard_metadata_to_device` 让元数据跟随张量实际设备（`:570-575`）。
3. **无 pg 回退**（`:585-590`）：直接写 `destination[weights_key] = param`，量化 kernel 额外写 `weight_qscale` / `weight_qbias`。

【源码确认】量化 kernel 的参数是三元组，`get_state_dict` 在 `:468-482` 拆出 `qscale`/`qbias`，并断言 `local_cols == param.size(1)`（`:491-493`）。

【源码确认】非虚拟表会断言 `embedding_table.local_rows == param.size(0)`（`:484-490`）——这是权重视图与分片元数据一致性的第一道校验。

### 8.2 权重视图：`split_embedding_weights` 与 `_gen_named_parameters_by_table_*`

【源码确认】三种按表切分视图的实现：

| 函数 | 位置 | 底层 | 特点 |
| --- | --- | --- | --- |
| `_gen_named_parameters_by_table_fused` | `:2353-2415` | `SplitTableBatchedEmbeddingBagsCodegen` | 直接读 FBGEMM 内部 `embedding_specs` / `weights_physical_offsets` / `weights_dev`/`weights_host`/`weights_uvm`；INT8 时 `dim += int8_emb_row_dim_offset`（`:2379-2380`）；用 `TableBatchedEmbeddingSlice` 包成 `[start_offset, end_offset)` 视图；并挂上**只属于该表**的 `EmbeddingFusedOptimizer(create_for_table=...)`（`:2402-2414`） |
| `_gen_named_parameters_by_table_dense` | `:2418-2447` | `DenseTableBatchedEmbeddingBagsCodegen` | 同样用 `TableBatchedEmbeddingSlice`，无 optimizer |
| `_gen_named_parameters_by_table_ssd_pmt` | `:2331-2350` | `SSDTableBatchedEmbeddingBags` | 产出 `PartiallyMaterializedTensor` 包成的 `nn.Parameter`，optimizer 位置放 `EmptyFusedOptimizer` |

【源码确认】同一张表在本 rank 有多个 shard（典型是 column-wise）时，`table_name_to_count` 记录 shard 个数（`:2503-2505` / `:4003-4005`），切分时把它们合并成一个连续视图；是否按「最后一个 row shard 可能更短」累加真实行数由 justknob `torchrec/checkpoint:enable_local_shard_row_slicing` 控制（`:2370-2378`、`:2430-2438`）。

【源码确认】SSD 路径的 state_dict 有两个额外参数：`no_snapshot`（`:4227-4257`）控制返回的 PMT 是否持有 RocksDB snapshot handle；`state_dict` 内部把 `local_metadata.placement._device` 强制改为 CPU（`:4246-4249`），因为 SSD 表的权重在主机/SSD 上。

### 8.3 虚拟表的「虚拟 ShardedTensor」

【源码确认】虚拟表（KV ZCH）行数会动态变化，不能在 `state_dict` 里隐式 all_gather，因此 `create_virtual_sharded_tensors`（`embedding_kernel.py:279-352`）构造一个**临时** ShardedTensor：只填本 rank 的真实 shard，其他 rank 的 shard sizes 全部伪造为 0（注释 `:287-295`），由调用方在外部做元数据重算。`create_virtual_table_global_metadata`（`:209-276`）按 `weight_count_per_rank` 逐 rank 重算 offset 与全局 size；`use_param_size_as_rows=True` 时用本 rank 参数大小按比例推算其他 rank 行数（`:228-236`）。

### 8.4 加载：`load_state_dict`

【源码确认】lookup 层统一走 `_load_state_dict`（`embedding_lookup.py:118-179`）：遍历每个 kernel 的 `state_dict()` 键，与传入 state_dict 对齐后：

- `ShardedTensor` → 逐 local shard 断言 `shard_offsets` / `shard_sizes` 一致，再 `detach().copy_()`（`:128-145`）；
- `DTensor` → 转 local 后逐 chunk/shard 校验并 copy（`:146-170`）；
- 普通 `Tensor` → 直接 `copy_`（`:171-175`）。

返回 `(missing_keys, unexpected_keys)`，由 lookup 包装成 `_IncompatibleKeys`（`:474-480`、`:1238-1244`）。`strict` 参数被忽略（签名保留兼容）。

### 8.5 optimizer state 的 checkpoint

【源码确认】`EmbeddingFusedOptimizer` 把优化器状态以 `ShardedTensor`/`DTensor` 形式放进 `state[weight]["{table}.{state_key}"]`（`:2310-2312`），与权重同构，因此 `KeyedOptimizer.state_dict()` 可以统一处理。`KeyValueEmbeddingFusedOptimizer`（`:1310-1743`）采用同样结构，但把 shard placement 改为 CPU（`:1335-1340`）并额外维护 `global_metadata` / `optimizer_states_keys`（`ShardParams` 定义在 `:1301-1308`）。

---

## 9. 推理侧量化内核

### 9.1 `QuantBatchedEmbeddingBag`

【源码确认】`quant_embedding_kernel.py:332-626`。

- **TBE 类选择**（`:409-418`）：`lengths_to_tbe` → `IntNBitTableBatchedEmbeddingBagsCodegenWithLength`（自定义子类，`:312-330`）；KV ZCH GPU bucket-wise → `_kv_zch_gpu_bucket_wise_tbe_class()`；虚拟表 → `KVEmbeddingInference`；否则 `IntNBitTableBatchedEmbeddingBagsCodegen`。
- **embedding_specs 是五元组**（`:387-399`）：`(name, local_rows, cols, SparseType, EmbeddingLocation)`，其中 cols 在 `quant_state_dict_split_scale_bias` 时取 `local_cols`，否则取 `table.embedding_dim`。
- **约束**：`grouped_int4_group_size` 只支持虚拟表的 EmbeddingCollection，对 pooled 表直接报错（`:403-407`）；KV_ZCH_GPU_BUCKET_WISE 不允许 lengths 模式（`:409-410`）；虚拟表必须提供有效 `shard_index`（`:420-428`）。
- **`embedding_cache_mode`**：虚拟表若使用 `NoEvictionPolicy` 则置 True（零初始化），否则 False（随机初始化）（`:430-442`）。
- **固定参数**：`uvm_host_mapped=True`（注释：用 `cudaHostAlloc` 修 NUMA 不均衡问题，`:451`）、`bounds_check_mode` 默认 `WARNING`（`:452-454`）、`feature_names_per_table`（`:455-457`）。
- **forward 的 KJT 解包**（`:520-560`）：按 `_is_kv_zch_gpu_bucket_wise` / `_runtime_device.type == "cpu"` / `lengths_to_tbe` / `_is_device_ro` / `_use_cpu_kjt_for_fx_tracing` 组合选择 6 种 `@torch.fx.wrap` 解包函数之一（`:235-310`），保证 FX 图上能按 target 名字做下游 pass 的 tag。
- **`_emb_module_forward`**（`:493-517`）：`_emb_module_registered` 为真时走 `self._emb_module(**kwargs)`（FX `call_module`），否则走 `self._emb_module.forward(**kwargs)`（FX `call_function`）——注释说明这是为了让需要「原样拷贝 TBE 模块」的后处理 pass 能拿到模块。
- **权重暴露**（`:562-597`）：`split_embedding_weights_with_scale_bias(split_scale_bias_mode=2 if split else 0)`，split 模式下额外产出 `weight_qscale` / `weight_qbias` buffer。

### 9.2 `QuantBatchedEmbedding`（sequence）

【源码确认】`quant_embedding_kernel.py:629-868`。与 Bag 版差异：

- `pooling_mode=PoolingMode.NONE`（`:720`）；
- 新增 `_nobag_max_bag_len`（`:674-678`，仅 CUDA 且非虚拟表生效）：nobag TBE kernel 每 warp 处理一个 bag，长 bag 串行 lookup，因此用 `_split_long_nobag_bags`（`:201-229`）把每个特征的 index 区间重新切成更多 bag；注释指出该变换保持输出位置不变，但会把 bag 数最多放大 `num_features` 倍，**只在长序列场景开启**；
- `forward_with_cache_hits`（`:810-817`）：要求 TBE 是 `KVEmbeddingInference`，否则 `ValueError`。

### 9.3 `from_float`：训练 kernel → 推理 kernel

【源码确认】两个 `from_float`（`:599-626` / `:841-868`）流程一致：

1. 从 `module.qconfig.weight().dtype` 得到目标 `DataType` / `SparseType`；
2. 取权重字典（`BatchedDense*` 用 `named_split_embedding_weights()`，其余用 `named_parameters()`）；
3. `_copy_config`（`:60-100`）把 `local_cols` 与各 shard 的 `shard_sizes` 改成 `rounded_row_size_in_bytes(...)`（量化后每行字节数不同），并重算 `global_metadata.size`；注释明确「这显然不支持 column-wise 分片」；
4. `_quantize_weight`（`:103-123`）调用 `torch.ops.fbgemm.FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf`，把每行末尾 4 字节（2×fp16 scale/shift）切出来作为 `scale_shift`；
5. `ret.emb_module.assign_embedding_weights(quant_weight_list)`。

### 9.4 推理态模块组装

【源码确认】`quant_embedding.py:598-1099` 的 `ShardedQuantEmbeddingCollection`：`_create_lookups`（`:852-860`）对每个 sharding 调 `sharding.create_lookup(fused_params=..., device=...)`；`input_dist`（`:869-911`）在 `torch.no_grad()` 下构造 `InferSequenceShardingContext`（含 `unbucketize_permute_tensor` / `bucket_mapping_tensor` / `bucketized_length`）；`compute`（`:920-...`）与 `output_dist`（`:931-...`）分离，以便 `compute_and_output_dist`（`:1045-...`）合并成单次调用供推理 pipeline 使用。`forward_with_cache_hits`（`:1056-...`）用于需要 cache 命中统计的场景。

---

## 10. 异常处理与边界条件

| 场景 | 行为 | 定位 |
| --- | --- | --- |
| 不支持的 compute kernel | `ValueError(f"Compute kernel not supported {…}")` | `embedding_lookup.py:378`、`:809` |
| `DRAM_SSD_VIRTUAL_TABLE` 用在 pooled EBC | `ValueError`（只支持 EmbeddingCollection 的 embedding cache） | `embedding_lookup.py:800-807` |
| `DRAM_SSD_VIRTUAL_TABLE` 未开 `enable_embedding_update` | `ValueError` | `embedding_lookup.py:366-370` |
| `local_cols % 4 != 0` | `assert` 失败，提示调整 planner 的 `min_partition` / 列分片维度 | `batched_embedding_kernel.py:2631-2639` |
| VBE 下 Dense 与 Split/SSD kernel 混合 | `ValueError` | `embedding_lookup.py:1174-1179` |
| VBE 下 `stride_per_key_per_rank` 的 rank 数 ≠ world_size | `ValueError` | `embedding_lookup.py:919-924` |
| VBE 跨 kernel 的 `output_dtype` 不一致 | `assert` 失败 | `embedding_lookup.py:934-945` |
| Triton caching UVM 与 forward block limit 同时开启 | `ValueError` | `batched_embedding_kernel.py:4975-4978` |
| `cute_kernels=True` 但用 UVM / 非 Blackwell | `ValueError` | `batched_embedding_kernel.py:5008-5012`；`triton_table_batched_embeddings.py:5006-5007` |
| Triton TBE 非 CUDA 设备 | `assert` | `batched_embedding_kernel.py:4929-4932`、`:5643-5645` |
| SSD TBE 分组内 0 张表 | `assert` | `batched_embedding_kernel.py:4167-4169` |
| fused_params 含 SSD TBE 不认识的键 | `logger.warning` 后丢弃 | `batched_embedding_kernel.py:848-851` |
| 同一 TBE 内多种 eviction strategy | `ValueError` | `batched_embedding_kernel.py:1096-1099` 等 |
| 虚拟表缺 `kvzch_tbe_config` | `assert` | `batched_embedding_kernel.py:1062-1064` |
| hash-ZCH raw id 与 `features.values()` 行数不一致 | `assert` | `embedding_kernel.py:170-173` |
| 量化 kernel 收到 `grouped_int4_group_size` 但非虚拟表 | `ValueError` | `quant_embedding_kernel.py:403-407`、`:740-744` |
| `forward_with_cache_hits` 作用于非 KV TBE | `ValueError` | `quant_embedding_kernel.py:814-815` |
| FP32 DP 梯度 + 需要梯度的 per-sample weights | `ValueError` | `dp_fp32_grad.py:58-62` |
| FP32 DP 梯度的 process group 不覆盖全部 rank | `ValueError` | `dp_fp32_grad.py:220-225` |
| 加载 checkpoint 时 shard offsets/sizes 不匹配 | `assert` | `embedding_lookup.py:136-143` |
| 未开 `prefetch_pipeline` 却走 cache/SSD kernel | `logging.error`（不抛异常，继续执行） | `embedding_lookup.py:409-412`、`:848-851` |

【源码确认】两个需要留意的**原地修改共享 dict** 的行为（可能影响复用同一 config 的其他 kernel）：

- `_populate_res_params` 直接 `del fused_params[...]` / `pop(...)`（`batched_embedding_kernel.py:344-399`）；
- `BatchedFused*.__init__` 直接 `fused_params.pop(ENABLE_RES_HBM_GRID_ASSEMBLY_STR, False)` 并写入 `fused_params[ENABLE_RAW_EMBEDDING_STREAMING_STR]`（`:3555-3564`、`:4788-4799`）。当 `config.fused_params` 非 None 且被多个 kernel 共享时，第二个 kernel 看到的是已被修改的 dict。【设计推断】这是潜在的可复用性风险，但实际每个 `GroupedEmbeddingConfig` 通常只实例化一个 kernel，因此未暴露。

【源码确认】`_all_tables_are_quant_kernel`（`embedding_sharding.py:561-567`）只判 `== QUANT`，不含 `QUANT_UVM` / `QUANT_UVM_CACHING`；因此推理态若混用 UVM 量化 kernel，`is_inference` 为 False，`data_type` 会重新参与分组。【设计推断】这看起来是刻意还是疏漏无法从本文件判断，标记为待验证（见 §14）。

---

## 11. 性能优化与设计取舍

### 11.1 已确认的优化手段

| 优化 | 实现 | 取舍 |
| --- | --- | --- |
| **表批处理** | 一个 group → 一个 TBE | 需要分组策略正确（dim / dtype / pooling / fused_params 全一致），分组过细退化为 per-table launch |
| **optimizer 融合** | 反向 kernel 内更新权重；`named_buffers` 清空（`:3630-3638`、`:4865-4873`） | 权重不再是 autograd 参数，无法做梯度裁剪/梯度检查点等基于 `.grad` 的操作 |
| **UVM cache 的 dim 分桶** | `ALL_BUCKETS` 仅用于 prefetch+cached 表 | 组数增加 → kernel 数增加；注释称可换取更大有效 cache 与更低 miss |
| **VBE 预分配输出** | `_create_vbe_output_and_offsets`（`:947-1009`）避免 `cat` | 要求所有 TBE 支持 `vbe_output(_offsets)`；Triton/TPU/Dense 需回退到 split+cat |
| **pinned offsets non_blocking 上传** | `embedding_lookup.py:1094-1102` | 需要 CUDA pinned memory；注释说明 TBE 与消费者同流，CPU 可继续提交工作 |
| **int32 索引/偏移** | `get_embedding_table_index_type/offset_type`（`fused_params.py:200-227`） | 需 FBGEMM 侧支持，且限制了表行数与 batch 规模上限 |
| **Triton backward 按 dim 分桶 launch** | `triton_table_batched_embeddings.py:5070-5092`：`BLOCK_SIZE` 是 constexpr，混合 dim 会让窄表浪费 lane；按 `next_pow2(D)` 分桶、下限 32（一个 warp） | 桶数增加 → launch 数增加 |
| **Triton 长/短 run 分层反向** | `triton_tbe_backward_short_run_*`（`:2538`、`:2741`）与 `long_run_grad_accum_*`（`:2947`、`:3070`）/`long_run_apply_*`（`:3189`） | 实现复杂；`_SavedHistogramPlan`（`:346-355`）缓存直方图计划 |
| **HEAD 提交对应的 capped forward 优化** | `forward_block_limit` / `vbe_forward_block_limit`（`triton_uvm_table_batched_embeddings.py:63-81`） | 当前 HEAD 提交正是「停止按 batch size 反复重编译 capped Triton TBE forward」 |
| **CuTe DSL kernel（Blackwell）** | `cute_tbe.py`(5343 行) + `cute_tbe_launchers.py`，`_cute_or` 选择（`triton_table_batched_embeddings.py:81-90`） | 仅 Blackwell；未覆盖的 launch 回退 Triton；依赖可选二进制 target |
| **RES（raw embedding streaming）** | `_populate_res_params`（`:338-423`）+ `_maybe_install_res_grid_assembly`（`:526-582`）、`_res_grid_ship_hbm_rows`（`:605-734`） | 需要 HBM drain 线程与 copy token 机制；GRID_SHARD 表的修复是「stop-gap」，注释明确「enable with care」 |
| **Pinned host cache 裁剪** | `_PinnedHostCacheTrimmer`（`:3300-3386`）、`maybe_trim_pinned_host_cache`（`:3388-3408`） | 监控 host 内存后按需收缩 pinned cache |
| **DENSE 表 FP32 梯度** | `DpFp32GradDenseLookup`（`dp_fp32_grad.py:39-87`） | 反向要重跑一次 FP32 前向（约 2× 反向开销），换取小梯度不被 FP16 抹零 |

### 11.2 关键取舍

1. **FUSED vs DENSE**【设计推断】：FUSED 把 optimizer 编译进 kernel，省掉「梯度落盘 + 单独 optimizer step」的带宽与显存（不需要 `.grad` 缓冲），但代价是失去对梯度的 Python 侧控制（裁剪、accumulation 检查点）；DENSE 保留全部 autograd 语义，代价是带宽。
2. **全表 HBM vs UVM vs SSD**【设计推断】：HBM 最快但受显存限制；UVM 容量大但受 PCIe 带宽限制，需要 cache + prefetch pipeline 才能有可用性能（注释直接警告未开 prefetch 会导致反向 cache 位置错误、结果错误）；SSD/KV 容量最大但引入 RocksDB 依赖与 `PartiallyMaterializedTensor` 的快照语义。
3. **一个 TBE vs 每表一个 TBE**：`USE_ONE_TBE_PER_TABLE` 通过把表名塞进 grouping key 强制单表成组（`embedding_sharding.py:505-509`），用于隔离问题或调优，但牺牲批处理收益。
4. **2D 全分片（FSDP for embeddings）**：`ShardedBatchedFused*` / `ChunkedShardedTriton*` 在 forward 前对权重做 async reduce-scatter、反向前 all-gather（`:3684-3687`、`:6135-6139`），以额外通信换显存；`FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER` 进一步把 all-gather 提前到 forward 之前（`:6184-6187`）。

---

## 12. 可扩展点 / 二次开发入口

### 12.1 新增一个 compute kernel（训练态）

以「新增 `EmbeddingComputeKernel.FUSED_X`」为例，最小改动链路【源码确认】：

1. **枚举**：`embedding_types.py:91-114` 增加成员。
2. **放置映射**：`embedding_types.py:174-201` `compute_kernel_to_embedding_location` 中加入；否则 kernel 构造时 `ValueError`。
3. **分组归一化**（可选）：`embedding_sharding.py:514-531` 决定它是否与既有 kernel 合并成组。
4. **kernel 类**：继承 `BaseBatchedEmbedding`（sequence）或 `BaseBatchedEmbeddingBag`（pooled），实现：
   - `__init__`：调用 `super().__init__(config, pg, device[, sharding_type])` 拿到 `_local_rows`/`_local_cols`/`_feature_table_map`/`table_name_to_count`，再构造底层 TBE；
   - `emb_module` property（抽象，`batched_embedding_kernel.py:2585-2593` / `:4111-4119`）；
   - 若融合优化器，实现 `fused_optimizer` property 并混入 `FusedOptimizerModule`；同时重写 `named_buffers`（返回空）与 `named_parameters`（返回带 `EmptyFusedOptimizer` 的 param）以避免与外部 optimizer 冲突（参考 `:4865-4886`）；
   - 若权重布局特殊，重写 `split_embedding_weights()` / `named_split_embedding_weights()` / `state_dict()`（参考 `KeyValueEmbeddingBag:4227-4342`）。
5. **lookup 注册**：`embedding_lookup.py:259-378`（sequence）与 `:703-809`（pooled）的 `_create_embedding_kernel` 各加一个分支。
6. **fused_params 过滤**：若新增的 kernel 构造器不接受某些键，在 `fused_params.py:tbe_fused_params`（`:161-191`）或 `embedding_sharding.py:684-692` 加入剔除列表。
7. **sharder 暴露**：`compute_kernels()`（`embedding_types.py:651`、`:785`）声明可用 kernel，planner 才能选中。
8. **planner 估算**：`planner/shard_estimators.py` 需要能估算该 kernel 的显存/带宽（`optimizer_class` 相关逻辑在 `:524-587`、`:1275-1298`）。

### 12.2 新增 fused optimizer 的状态布局

【源码确认】若优化器状态不是「单值 / rowwise / pointwise」三类之一，需要在 `EmbeddingFusedOptimizer.__init__`（`:2192-2238`）的分支链与对应元数据推导函数处扩展。注意 backward 兼容约定：第 0 个状态键固定为 `"momentum1"`（`:2298-2312`）。

### 12.3 新增 Triton kernel 变体

【源码确认】两条路：

- 在 `triton_tbe/` 新增 `TritonTableBatchedEmbeddingBags` 子类（覆盖 `_allocate_weight` 等钩子，参考 `triton_uvm_table_batched_embeddings.py:18-81`），并在 `TritonBatchedFusedEmbeddingBag.__init__`（`:4970-5012`）的选择逻辑中接入；
- 或只换 kernel 实现：用 `_cute_or`（`triton_table_batched_embeddings.py:81-90`）这类「launcher 替换」模式，在不新增 TBE 类的情况下替换 forward/backward kernel。

### 12.4 新增 eviction policy（虚拟表）

【源码确认】在 `torchrec/modules/embedding_configs.py` 定义 policy 类（实现 `get_meta_header_len()`），并在 `batched_embedding_kernel.py:1019-1247` 的策略分支中登记参数与 `eviction_strategy` 编号；`quant_embedding_kernel.py:430-442` 的 `embedding_cache_mode` 判定也需同步（`NoEvictionPolicy` → 零初始化）。

---

## 13. 关键源码索引

| 主题 | 位置 |
| --- | --- |
| `BaseEmbedding` 抽象 / hash-ZCH raw id | `embedding_kernel.py:68-183` |
| `get_state_dict`（ShardedTensor/DTensor 组装） | `embedding_kernel.py:417-627` |
| 虚拟表 ShardedTensor 构造 | `embedding_kernel.py:186-352` |
| `weight_init_on_cpu` 相关 | `embedding_kernel.py:47`、`:355-414` |
| `EmbeddingComputeKernel` 枚举 | `embedding_types.py:91-114` |
| `compute_kernel_to_embedding_location` | `embedding_types.py:174-201` |
| `GroupedEmbeddingConfig` | `embedding_types.py:327-389` |
| `group_tables`（分组融合决策） | `embedding_sharding.py:590-737` |
| grouping key 12 元组 | `embedding_sharding.py:643-661` |
| `_get_compute_kernel_type` / `_prefetch_and_cached` | `embedding_sharding.py:514-558` |
| `_get_grouping_fused_params` | `embedding_sharding.py:484-511` |
| `EmbDimBucketer` | `embedding_dim_bucketer.py:31-153` |
| `pooling_type_to_pooling_mode`（MEAN→SUM workaround） | `modules/embedding_configs.py:107-124` |
| `data_type_to_sparse_type` | `modules/embedding_configs.py:136-152` |
| `CacheParams` / `KeyValueParams` | `types.py:655-716` / `:719-...` |
| fused_params 展开 | `utils.py:730-839` |
| optimizer class → EmbOptimType | `utils.py:640-677` |
| EBC 侧 optimizer 参数提取 | `embeddingbag.py:344-365` |
| `apply_optimizer_in_backward` | `optim/apply_optimizer_in_backward.py:16-59` |
| fused_params 键注册表与过滤 | `fused_params.py:18-59`、`:161-227` |
| `BaseBatchedEmbedding` | `batched_embedding_kernel.py:2453-2629` |
| `BaseBatchedEmbeddingBag` | `batched_embedding_kernel.py:3944-4154` |
| `BatchedFusedEmbedding` / `BatchedFusedEmbeddingBag` | `:3525-3674` / `:4750-4892` |
| `BatchedDenseEmbedding` / `BatchedDenseEmbeddingBag` | `:3887-3941` / `:6415-6506` |
| `KeyValueEmbedding` / `KeyValueEmbeddingBag` | `:2642-2830` / `:4157-4342` |
| `ZeroCollisionKeyValueEmbedding(Bag)` | `:2841-3200` / `:4345-4747` |
| `TritonBatchedFusedEmbeddingBag` | `:4895-5158` |
| `ChunkedShardedTritonBatchedFusedEmbeddingBag` | `:5627-6127` |
| `ShardedBatchedFusedEmbedding(Bag)`（2D FSDP） | `:3677-3885` / `:6129-6413` |
| `BatchedTPUEmbedding(Bag)` | `:6509-6586` / `:6588-6788` |
| `EmbeddingFusedOptimizer` | `:1888-2328` |
| `KeyValueEmbeddingFusedOptimizer` | `:1310-1743` |
| `ZeroCollisionKeyValueEmbeddingFusedOptimizer` | `:1745-1886` |
| `TritonEmbeddingFusedOptimizer` | `:5161-5577` |
| `_gen_named_parameters_by_table_*` | `:2331-2447` |
| `_populate_res_params` / RES grid assembly | `:338-423` / `:426-734` |
| `_populate_ssd_tbe_params` / `_ssd_tbe_cache_sets` / `key_value_l1_device_bytes` | `:818-910` / `:743-768` / `:771-815` |
| `_populate_zero_collision_tbe_params` | `:1019-1247` |
| `_assert_local_cols_divisible_by_4` | `:2631-2639` |
| `GroupedEmbeddingsLookup` | `embedding_lookup.py:216-568` |
| `GroupedPooledEmbeddingsLookup` | `embedding_lookup.py:622-1332` |
| VBE 合并（splits / offsets / merging） | `embedding_lookup.py:870-1129` |
| `CommOpGradientScaling` | `embedding_lookup.py:598-620` |
| `_load_state_dict` | `embedding_lookup.py:118-179` |
| 推理 lookup（Meta / Infer） | `embedding_lookup.py:1335-1881` |
| `QuantBatchedEmbeddingBag` / `QuantBatchedEmbedding` | `quant_embedding_kernel.py:332-626` / `:629-868` |
| FX KJT 解包函数族 | `quant_embedding_kernel.py:235-310` |
| `_copy_config` / `_quantize_weight` / `from_float` | `quant_embedding_kernel.py:60-123`、`:599-626`、`:841-868` |
| `ShardedQuantEmbeddingCollection` | `quant_embedding.py:598-1099` |
| `DpFp32GradDenseLookup` / `register_dp_fp32_grad_allreduce` | `dp_fp32_grad.py:39-87` / `:203-232` |
| `TritonTableBatchedEmbeddingBags` | `triton_tbe/triton_table_batched_embeddings.py:4943-5712` |
| Triton UVM / UVM caching / capped 变体 | `triton_tbe/triton_uvm_table_batched_embeddings.py:18-81`；`triton_uvm_caching_table_batched_embeddings.py` |
| `ChunkedTritonTableBatchedEmbeddingBags` / `TritonNBitTBE` | `triton_tbe/triton_table_batched_embeddings.py:5714-5890` / `:6295-6463` |

---

## 14. 待验证与未解决问题

1. 【待验证】`_all_tables_are_quant_kernel`（`embedding_sharding.py:561-567`）只判 `== QUANT`，不含 `QUANT_UVM`/`QUANT_UVM_CACHING`。混用 UVM 量化 kernel 的推理场景下 `is_inference=False` 会让 `data_type` 重新参与分组——这是有意行为还是遗漏，仅凭本文件无法判定，需结合 planner 侧是否允许 UVM 量化 kernel 混用来确认。
2. 【待验证】`CACHELINE_BUCKETS`（`embedding_dim_bucketer.py:28`、`127-147`）在注释中被认为优于 `ALL_BUCKETS`，但 `group_tables` 未使用。是否有实验结论支撑「更优」未在仓库内找到。
3. 【待验证】梯度裁剪（`torchrec/optim/clipping.py`）与本层的关系：FUSED kernel 的 `named_parameters` 返回带 `EmptyFusedOptimizer` 的参数（`batched_embedding_kernel.py:4875-4886`），且 `named_buffers` 为空，因此【设计推断】融合优化器的参数不进入裁剪路径；但 `GradientClippingOptimizer`（`optim/clipping.py:32-...`）如何处理 `state_dict` 中出现的 fused 参数，需要读 `torchrec/optim/keyed.py` 与实际训练脚本才能确认。本文档未覆盖该链路。
4. 【待验证】`batched_embedding_kernel.py` 中多处对 `config.fused_params` 做原地 `pop`/`del`/赋值（`:344-399`、`:3555-3564`、`:4788-4799`）。在「同一 `GroupedEmbeddingConfig` 被实例化两次」的场景（例如 checkpoint 重建、模块复制）下是否会导致第二个 kernel 缺参数，未见测试覆盖。
5. 【待验证】`torch._utils_internal.justknobs_check("torchrec/checkpoint:enable_local_shard_row_slicing")`（`:2370-2372`、`:2430-2432`）在 OSS 环境下的返回值。OSS PyTorch 中该函数通常返回 True（默认策略），但这属于内部 API，行为可能随版本变化；它决定同表多 shard 时按「真实行数」还是「shard 数 × 规格行数」切分，直接影响 checkpoint 兼容性。
6. 【待验证】`TritonBatchedFusedEmbeddingBag` 的 `_param_per_table`（`:5047-5085`）用 `table_count * rows * dim` 计算 end_offset，未像 `_gen_named_parameters_by_table_fused` 那样受 justknob 控制做真实行数累加。若 Triton 路径也存在「最后一个 row shard 更短」的情况，这里可能与 fused 路径产生 checkpoint 形状差异。
7. 【待验证】`ZeroCollisionKeyValueEmbeddingBag.forward`（`:4683-4747`）在 VBE 分支中把 `offsets` 转为 `self._embedding_table_index_type`（`:4736`、`:4742`），而 `BaseBatchedEmbeddingBag.forward` 用的是 `self._embedding_table_offset_type`（`:4078`）。两者不一致是否为有意（SSD TBE 要求 offsets 与 indices 同 dtype）需确认。
8. 【运行验证】本文档所有结论均基于静态源码阅读，未在 GPU 上执行 kernel 构建或 checkpoint 往返测试。标注为【设计推断】的段落（尤其 §4.1 动机、§11.2 取舍）来自源码注释与结构归纳，不是实测结论。
9. 【待验证】`torchrec/distributed/fbgemm_qcomm_codec.py`（253 行，`QCommsConfig` / `CommType` / `QuantizedCommCodecs`）属于**通信量化**而非计算内核，未纳入本文档分析范围；它与 kernel 层的唯一交叉点是 `output_dtype` 等 fused_params 的语义边界，需另行确认。
