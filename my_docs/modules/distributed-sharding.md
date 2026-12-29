# torchrec.distributed 分片策略与通信编排

> 代码基线：`/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 本文所有结论均来自实际读取源码；行号格式为 `路径:起-止`。
> 标签约定：【源码确认】= 直接读到的代码事实；【运行验证】= 实际跑过；【设计推断】= 基于代码的合理推断；【待验证】= 需要运行或上游信息才能确认。

---

## 1. 模块定位与设计目标

TorchRec 的模型并行（Model Parallel）把"稀疏 embedding 表"切分到多卡上，而稠密部分仍然保持数据并行（Data Parallel）。因此每个 sharded 模块的 forward 必须解决两个方向的转换：

1. **输入方向**：全局 batch 的稀疏特征（`KeyedJaggedTensor`，下文简称 KJT）在各 rank 上是数据并行的（每个 rank 只有自己那份样本），但 embedding 表被切到了别的 rank 上，所以必须把 ID 路由到"持有对应行的 rank"。
2. **输出方向**：lookup 得到的是"模型并行视角"的局部 embedding，必须按原始样本归属重新发回去，变成数据并行的输出。

`torchrec/distributed/types.py:1295-1386` 的 `ShardedModule` 把这一过程固定为三段式：

```python
# torchrec/distributed/types.py:1373-1386
def forward(self, *input, **kwargs) -> LazyAwaitable[Out]:
    ctx = self.create_context()
    dist_input = self.input_dist(ctx, *input, **kwargs).wait().wait()
    return self.compute_and_output_dist(ctx, dist_input)
```

注意 `input_dist` 返回的是 **`Awaitable[Awaitable[CompIn]]`**（双层 awaitable）：第一层等 "splits 的 all2all"，第二层等 "张量本体的 all2all"。这是 TorchRec 通信与计算 overlap 的核心机制（见 §6、§7）。

本模块的设计目标可以概括为【设计推断】：

- **分片策略可插拔**：每种 sharding type 只需实现 `create_input_dist / create_lookup / create_output_dist` 三个工厂方法（`torchrec/distributed/embedding_sharding.py:1269-1290`），上层 EBC/EC 完全不感知。
- **通信原语可替换**：all2all / reduce-scatter / all-gather 都封装成 autograd `Function` 的 Req/Wait 对，既能异步发起，又能被 backward 正确求导。
- **元数据与执行分离**：分片计划（`ParameterSharding` + `ShardMetadata`）→ `ShardedEmbeddingTable` → `GroupedEmbeddingConfig`（TBE 分组）→ lookup kernel。
- **训练/推理两条路径**：训练走集合通信（`KJTAllToAll` / `PooledEmbeddingsAllToAll`），推理走单机多卡的 P2P 拷贝（`KJTOneToAll` / `EmbeddingsAllToOne`）。

---

## 2. 目录与文件组织

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `torchrec/distributed/embedding_sharding.py` | 1337 | 分片抽象基类、KJT 分桶（bucketize）、表分组（`group_tables`）、KJT awaitable 组合 |
| `torchrec/distributed/sharding/tw_sharding.py` | 591 | TABLE_WISE 训练 + 推理分片 |
| `torchrec/distributed/sharding/rw_sharding.py` | 1070 | ROW_WISE 训练 + 推理分片、行分桶、非均匀分片（KVZCH/MPZCH） |
| `torchrec/distributed/sharding/cw_sharding.py` | 459 | COLUMN_WISE（继承 TW 基类），输出 permute |
| `torchrec/distributed/sharding/twcw_sharding.py` | 39 | TABLE_COLUMN_WISE（`TwCwPooledEmbeddingSharding` 直接继承 `CwPooledEmbeddingSharding`） |
| `torchrec/distributed/sharding/twrw_sharding.py` | 1271 | TABLE_ROW_WISE：节点内行切 + 节点间表切，支持 `num_twrw_groups` |
| `torchrec/distributed/sharding/dp_sharding.py` | 242 | DATA_PARALLEL（表复制，输入/输出 dist 均为 no-op） |
| `torchrec/distributed/sharding/grid_sharding.py` | 736 | GRID_SHARD：列切 + 节点内行切 |
| `torchrec/distributed/sharding/dynamic_sharding.py` | 880 | 在线重分片（resharding）的 P2P 迁移工具集 |
| `torchrec/distributed/sharding/sequence_sharding.py` | 86 | `SequenceShardingContext` / `InferSequenceShardingContext` |
| `torchrec/distributed/sharding/{tw,rw,cw,dp}_sequence_sharding.py` | 289/343/152/93 | EC（序列/非池化）对应的分片实现 |
| `torchrec/distributed/sharding/rw_pool_sharding.py` | 350 | ObjectPool（KJT/Tensor pool）的行分片 ID dist |
| `torchrec/distributed/sharding/rw_kjt_pool_sharding.py` | 543 | KJT pool 的 lookup/update 值 dist |
| `torchrec/distributed/sharding/rw_tensor_pool_sharding.py` | 283 | Tensor pool 的值 dist |
| `torchrec/distributed/dist_data.py` | 2989 | 集合通信"模块"层：KJT/embedding 的 all2all、reduce-scatter、all-to-one |
| `torchrec/distributed/comm_ops.py` | 3577 | 集合通信"算子"层：autograd Function 的 Req/Wait 对、量化编解码、recat |
| `torchrec/distributed/comm.py` | 521 | 拓扑工具：`get_local_size`、`intra_and_cross_node_pg` 等 |
| `torchrec/distributed/collective_utils.py` | 275 | 集合通信一致性校验开关、leader 广播、shm 共享 |
| `torchrec/distributed/_collective_tag.py` | 120 | 用 blake2b 生成 31-bit 确定性 collective tag |
| `torchrec/distributed/fbgemm_qcomm_codec.py` | 253 | FP16/BF16/FP8/INT8/MX4 通信量化 codec 配置 |
| `torchrec/distributed/pooled_recat.py` | 154 | Triton 实现的 rank-major → batch-major 重排 |
| `torchrec/distributed/tensor_sharding.py` | 162 | Object/Tensor pool 分片的抽象基类与 context |
| `torchrec/distributed/embedding.py` / `embeddingbag.py` | 2043 / 3022 | `ShardedEmbeddingCollection` / `ShardedEmbeddingBagCollection` 三段式编排 |

---

## 3. 分片类型总览

### 3.1 语义与通信对比

| ShardingType | 表如何切 | 输入分发（input_dist） | 输出聚合（output_dist） | 适用场景 | 主要代价 |
| --- | --- | --- | --- | --- | --- |
| `DATA_PARALLEL` | 不切，全 rank 复制 | 无通信，`NoWait`（`dp_sharding.py:148-172`） | 无通信，`NoWait`（`dp_sharding.py:188-203`） | 小表（可放进单卡 HBM） | 每卡存全量权重；梯度需 all-reduce（DDP 承担） |
| `TABLE_WISE` | 整表放一个 rank | KJT all2all，按 feature 分给 rank（`tw_sharding.py:294-322`） | pooled all2all（`tw_sharding.py:416-422`） | 中大表、单表热点可控 | 单表放不下时不可用；负载不均 |
| `ROW_WISE` | 按行（hash 维）等分到所有 rank | 先 bucketize 成 `world_size` 桶再 all2all（`rw_sharding.py:516-540`） | reduce-scatter（`rw_sharding.py:615-627`） | 超大表、热点分散 | 每卡都参与同一张表的通信；需要分桶 kernel |
| `COLUMN_WISE` | 按列（embedding dim）切到多个 rank | 与 TW 相同（`cw_sharding.py:292-300`，直接复用 `TwSparseFeaturesDist`） | 与 TW 相同 + 输出列 permute（`cw_sharding.py:316-352`） | 单表太大但 dim 可切；便于调优 TBE 宽度 | 输出需要一次 permute；同一样本的 ID 被复制到多个 rank |
| `TABLE_COLUMN_WISE` | 列切，且列分片限制在同一 host 组内 | 同 CW | 同 CW | 多机场景下把列切约束在节点内 | 同 CW |
| `TABLE_ROW_WISE` | 节点内按行切、节点间按表切 | bucketize（每 feature `local_size` 桶）+ `stagger` all2all（`twrw_sharding.py:792-834`） | 节点内 reduce-scatter + 节点间 all2all（`twrw_sharding.py:1119-1129`） | 多机多卡、跨机带宽敏感 | 两级通信；group 宽度必须与 plan 一致（`twrw_sharding.py:567-590` 有强校验） |
| `GRID_SHARD` | 列切到节点 + 节点内行切 | 复用 `TwRwSparseFeaturesDist`（`grid_sharding.py:682-698`） | 节点内 reduce-scatter + 节点间 all2all + permute（`grid_sharding.py:715-736`） | 超大表且希望兼顾 dim 切分与节点内带宽 | 复杂度最高；需要 killswitch 打开 row routing（`grid_sharding.py:189-194`） |
| `ROW_WISE_POOL`（Object/Tensor pool） | pool 按 ID 范围行切 | `TensorAllToAll` + `block_bucketize_sparse_features`（`rw_pool_sharding.py:99-140`） | `JaggedTensorAllToAll` / `TensorValuesAllToAll`（`rw_kjt_pool_sharding.py:94-102`、`rw_tensor_pool_sharding.py:98-102`） | 稀疏特征/对象池（KV cache 类） | 与 embedding 分片体系独立，走 `ObjectPoolSharding` 抽象（`tensor_sharding.py:73-96`） |

> 注意：`ShardingType` 枚举中并没有 `ROW_WISE_POOL`（`types.py:142-162` 只有 7 个成员）；pool 分片是另一套 `ObjectPoolSharding` 体系，只是语义上是行切。

### 3.2 分片类型对比图

```mermaid
flowchart TB
    subgraph DP["DATA_PARALLEL（复制）"]
        DP1["input_dist: NoWait<br/>dp_sharding.py:148-172"]
        DP2["lookup: 全量表"]
        DP3["output_dist: NoWait<br/>dp_sharding.py:188-203"]
        DP1 --> DP2 --> DP3
    end

    subgraph TW["TABLE_WISE / COLUMN_WISE / TABLE_COLUMN_WISE"]
        TW1["input_dist: KJTAllToAll<br/>按 feature 切分<br/>tw_sharding.py:294-322"]
        TW2["lookup: 本 rank 持有的整表/列块"]
        TW3["output_dist: PooledEmbeddingsAllToAll<br/>(CW 额外 permute)<br/>cw_sharding.py:316-352"]
        TW1 --> TW2 --> TW3
    end

    subgraph RW["ROW_WISE"]
        RW1["input_dist: bucketize(world_size 桶)<br/>+ KJTAllToAll<br/>rw_sharding.py:516-540"]
        RW2["lookup: 本 rank 的行块"]
        RW3["output_dist: PooledEmbeddingsReduceScatter<br/>rw_sharding.py:615-627"]
        RW1 --> RW2 --> RW3
    end

    subgraph TWRW["TABLE_ROW_WISE / GRID_SHARD"]
        T1["input_dist: bucketize(local_size 桶)<br/>+ stagger all2all<br/>twrw_sharding.py:792-834"]
        T2["lookup: 节点内行块"]
        T3["output_dist: intra reduce-scatter<br/>+ cross all2all<br/>twrw_sharding.py:1119-1129"]
        T1 --> T2 --> T3
    end
```

### 3.3 支持矩阵（训练 vs 序列 vs 推理）

- **EBC（池化）**：`create_embedding_bag_sharding` 支持 TW / RW / DP / TWRW / CW / TWCW / GRID（`embeddingbag.py:1143-1190`），其余抛 `ValueError`。
- **EC（序列）**：`create_embedding_sharding` 只支持 TW / RW / DP / CW（`embedding.py:826-854`）——**没有 TWRW / GRID / TWCW**。【源码确认】
- 每种分片基本都有一对 `XxxPooledEmbeddingSharding`（训练）与 `InferXxxPooledEmbeddingSharding`（推理）。

---

## 4. embedding_sharding.py：元数据与分组机制

### 4.1 分片元数据的三层结构

【源码确认】本版本**不存在** `create_embedding_sharding_info` 与 `GroupedEmbeddingShardingInfo` 这两个符号（全仓 grep 无匹配）。实际对应物是：

1. **`EmbeddingShardingInfo`**（`embedding_sharding.py:1332-1337`）：每张表一条，字段为 `embedding_config: EmbeddingTableConfig`、`param_sharding: ParameterSharding`、`param: torch.Tensor`、`fused_params`。
   构造点：`embeddingbag.py:269-424` 的 `create_sharding_infos_by_sharding_device_group` 与 `embedding.py:196-305` 的同名函数。二者都按 `(sharding_type, device_group)` 二元组分组，保证"同一 EBC 内相同 sharding type 的表融合成一个 sharding 对象"（`embeddingbag.py:290-292`）。
2. **`ShardedEmbeddingTable`**：各分片基类 `_shard()` 的产物，携带 `local_rows/local_cols/local_metadata/global_metadata/dtensor_metadata`。例如 TW 取 `shards[0]`（`tw_sharding.py:181`），RW 取 `shards[rank].shard_sizes[0]` 作为 `local_rows`（`rw_sharding.py:258`），CW 取 `shards[i].shard_sizes[1]` 作为 `local_cols`（`cw_sharding.py:242`）。
3. **`GroupedEmbeddingConfig`**：由 `group_tables` 产出，把同构的表分进同一个 TBE。

### 4.2 `group_tables`：TBE 分组键

`group_tables`（`embedding_sharding.py:590-737`）按 rank 遍历表，用一个 **12 元组 grouping key** 决定分组（`embedding_sharding.py:643-661`）：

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

要点【源码确认】：

- **dim bucketing 策略分两档**（`embedding_sharding.py:609-622`）：开了 prefetch + HBM cache 的表用 `EmbDimBucketerPolicy.ALL_BUCKETS`（按 dim 分桶，避免不同 dim 混在一个 TBE 里浪费显存）；其余用 `SINGLE_BUCKET`（全部合并）。
- **`cache_load_factor` / SSD 表清单不参与分组**（`_get_grouping_fused_params`，`embedding_sharding.py:484-511`），分组后再按 hash size 加权平均回填（`_get_weighted_avg_cache_load_factor`，`embedding_sharding.py:452-481`）。
- **`use_one_tbe_per_table`** 会被替换成表名，强制该表独占一个 group（`embedding_sharding.py:505-509`）。
- **分组顺序保持向后兼容**：用 `grouping_keys` 列表记录首次出现顺序，而非 dict 顺序（`embedding_sharding.py:662-665`）。
- 前置断言：所有表 weightedness 必须一致（`embedding_sharding.py:719-722`）。

### 4.3 KJT 分桶（bucketize）

RW / TWRW / GRID 在 all2all 之前必须把 ID 按"行归属"分桶。核心函数是 `bucketize_kjt_before_all2all`（`embedding_sharding.py:280-365`）：

```python
# embedding_sharding.py:324-348
) = torch.ops.fbgemm.block_bucketize_sparse_features(
    kjt.lengths().view(-1),
    kjt.values(),
    bucketize_pos=bucketize_pos,
    sequence=output_permute,        # 序列特征需要 unbucketize_permute
    block_sizes=...,                # 每个 feature 的桶宽
    total_num_blocks=...,           # MPZCH：每 feature 总桶数（> world_size）
    my_size=num_buckets,
    weights=kjt.weights_or_none(),
    batch_size_per_feature=...,     # VBE 场景
    max_B=...,
    block_bucketize_pos=...,        # 非均匀分片的桶边界
    keep_orig_idx=keep_original_indices,
)
```

返回的新 KJT 有三个关键点【源码确认】：

- `keys` 被复制 `num_buckets` 份（`embedding_sharding.py:353` 的 `_fx_wrap_gen_list_n_times`），注释明确说明 "duplicate keys will be resolved by AllToAll"——因为每个桶会发往不同 rank，接收方只保留自己那一段 key。
- `stride_per_key_per_rank` 同步乘以 `num_buckets`（`embedding_sharding.py:158-166`、`:359`），保证 VBE 元数据维度自洽。
- `output_permute=True`（序列特征）时返回 `unbucketize_permute`，用于输出阶段把 embedding 行还原回原始 ID 顺序；`bucketize_pos=True` 时把"桶内位置"塞进 `weights` 字段，供 position-weighted feature processor 使用（`embedding_sharding.py:355`）。

**分桶宽度**由 `RwSparseFeaturesDist` 计算（`rw_sharding.py:419-462`）：

- 默认 `block_divisor = world_size`，`block_size = ceil(hash_size / block_divisor)`（`rw_sharding.py:423-440`）。
- MPZCH 场景 `feature_total_num_buckets` 存在时，`block_divisor = total_num_buckets[i]`，且断言 `block_divisor >= world_size`（`rw_sharding.py:435-437`）。
- KVZCH 非均匀分片（桶数不能被 world_size 整除）时，额外构造 `zch_bucketize_row_pos`（`_get_bucketize_row_pos`，`rw_sharding.py:111-140`），用"每 rank 的桶数 + 块宽"描述每个 rank 的行区间。

推理版本走 `bucketize_kjt_inference`（`embedding_sharding.py:368-449`），序列特征返回额外的 `bucket_mapping`（`embedding_sharding.py:409-425`）。

### 4.4 feature 重排（permute）

feature 重排发生在三层：

1. **模块级**：`_create_input_dist` 把各 sharding 需要的 feature 名拼成 `feature_names`，若与输入 KJT 的 key 顺序不同，则记录 `_features_order`（`embeddingbag.py:1829-1840`）；`input_dist` 中执行 `features.permute(self._features_order, self._features_order_tensor)`（`embeddingbag.py:2055-2062`）。
2. **TWRW/GRID 的 rank 序重排**：bucketize 输出是"按 shard-major"排的，需要用 `rank_order_indices` 重排成"按目标 rank"再 all2all（`twrw_sharding.py:828-834`）。布局由 `TwRwFeatureDistLayout`（`twrw_sharding.py:153-206`）与 `_rank_order_indices`（`twrw_sharding.py:249-266`）计算。
3. **all2all 之后的 recat**：见 §6.1，`_get_recat` 把 "rank-major" 的接收缓冲重排成 "feature-major"。

### 4.5 awaitable 的组合与 context 回填

`embedding_sharding.py` 定义了把多个 sharding 的 awaitable 拼起来的类：

| 类 | 位置 | 作用 |
| --- | --- | --- |
| `KJTListSplitsAwaitable` | `:898-944` | 单模块：第一次 `wait()` 拿到各 sharding 的 tensors awaitable，并把 splits 元数据写入 ctx（`_set_sharding_context_intra_a2a`，`:799-818`） |
| `KJTListAwaitable` | `:744-779` | 第二次 `wait()` 同步 KJT，并把 VBE 的 `batch_size_per_rank_per_feature` 写入 ctx（`_set_sharding_context_post_a2a`，`:782-796`） |
| `FusedKJTListSplitsAwaitable` | `:961-1134` | **跨模块融合**：把所有模块的 splits 张量拼成一次 `SplitsAllToAllAwaitable`（`:1064-1073`），显著减少小集合通信次数 |
| `ListOfKJTListAwaitable` / `...SplitsAwaitable` | `:1137-1188` | 推理用（表级 sharding 的 list 结构） |

`EmbeddingShardingContext`（`embedding_sharding.py:1196-1204`）是 input_dist 传给 output_dist 的"暗号"：`batch_size_per_rank`（RW 的 reduce-scatter splits）、`batch_size_per_rank_per_feature`（VBE）、`batch_size_per_feature_pre_a2a`（VBE 输出 splits）、`variable_batch_per_feature`。

---

## 5. 各类 sharding 实现逐一剖析

### 5.1 TABLE_WISE（`tw_sharding.py`）

- `_shard`（`:109-195`）：每张表只放一个 rank，`rank = param_sharding.ranks[0]`（`:150-160`；2D 并行下经 `env.remap_rank` 映射）。`local_rows = num_embeddings_post_pruning or num_embeddings`（`:172-176`），`local_cols = embedding_dim`（`:177`）。
- `features_per_rank()`（`:274-281`）给出每个 rank 拥有的 feature 数，作为 `KJTAllToAll` 的 `splits`。
- `TwSparseFeaturesDist`（`:284-322`）就是一层 `KJTAllToAll`。
- `TwPooledEmbeddingDist`（`:325-422`）按 `sharding_ctx` 三分支：`None` → 定长；`variable_batch_per_feature` → `VariableBatchPooledEmbeddingsAllToAll`；否则 → `PooledEmbeddingsAllToAll(batch_size_per_rank=...)`（`:385-403`）。内部模块是**懒创建**的（`_create_output_dist_module`，`:405-422`），因为要用到首批次的 ctx。
- 推理：`InferTwSparseFeaturesDist`（`:473-509`，`KJTOneToAll`）+ `InferTwPooledEmbeddingDist`（`:512-547`，`EmbeddingsAllToOne`）。

### 5.2 ROW_WISE（`rw_sharding.py`）

- `_shard`（`:193-279`）为**每个 rank** 都建一份 `ShardedEmbeddingTable`（`:246-278`），`local_rows = shards[rank].shard_sizes[0]`。
- `RwSparseFeaturesDist.forward`（`:500-540`）：`bucketize_kjt_before_all2all(num_buckets=world_size, output_permute=self._is_sequence, bucketize_pos=...)` → `self._dist(bucketized_features)`。`bucketize_pos` 的取值逻辑是"若 KJT 没有 weights 则用 `has_feature_processor`，否则用 `need_pos`"（`:531-535`）。
- `RwPooledEmbeddingDist`（`:543-627`）：pooled 输出走 **reduce-scatter**（把各 rank 的行块部分和归约到对应样本所属 rank）。VBE 时用 `VariableBatchPooledEmbeddingsReduceScatter` 并传 `embedding_dims`（`:603-608`）。
- 写回路径 `RwSparseFeaturesWriteDist`（`:730-874`）用 `KJEAllToAll` + `bucketize_embeddings_before_all2all_write`（`embedding_sharding.py:827-895`，走 `block_bucketize_sparse_features_2d_weights`），服务于 embedding update。
- 推理 `InferRwSparseFeaturesDist`（`:897-1021`）在 bucketize 后走 `KJTOneToAll`，并把 `unbucketize_permute_tensor` / `bucket_mapping_tensor` / `bucketized_length` 通过 `InputDistOutputs` 往下传（`:1006-1021`）。非均匀分片时通过 `get_embedding_shard_metadata`（`:74-108`）拿到每 feature 的行偏移，只有 `is_even_sharding=False` 才传给 dist（`:1036-1046`）。

### 5.3 COLUMN_WISE / TABLE_COLUMN_WISE（`cw_sharding.py` / `twcw_sharding.py`）

- `BaseCwEmbeddingSharding` **继承 `BaseTwEmbeddingSharding`**（`cw_sharding.py:81`），只重写 `_shard` 与 embedding 名/维度的"合并"逻辑。
- `_shard`（`:164-259`）遍历 `info.param_sharding.ranks`（`:212`），每个 rank 拿一个列块，`local_cols = shards[i].shard_sizes[1]`（`:242`）。
- `_init_combined_embeddings`（`:104-162`）：同一 embedding 名可能对应多个列块，按 `shard_offsets[1]`（列偏移）排序（`:130-138`），得到 `combined_embedding_dims`（各块 dim 之和，`:151-155`）与 `embedding_order`（把分散的列块拼回连续 embedding 需要的下标序列）。`permute_embeddings=False` 时 `embedding_dims()` 回落到 `uncombined_embedding_dims()`（`:261-279`）。
- 输出侧把 `PermutePooledEmbeddingsSplit` 作为 **callback** 挂到 `TwPooledEmbeddingDist`（`cw_sharding.py:316-352`）；TPU 上改用纯 device 侧的 `build_tpu_permute`（`:62-78`）。当 `embedding_order` 恰好是恒等排列时跳过 permute（`:323-325`）。
- `TwCwPooledEmbeddingSharding`（`twcw_sharding.py:18-39`）只是 CW 的子类，语义差别由 planner 的 ranks 决定（列块限制在同一 host 组）。

### 5.4 TABLE_ROW_WISE（`twrw_sharding.py`）

这是本目录最复杂的实现，本版本新增了**可变 TWRW 组数**支持【源码确认】。

- **进程组**：构造时取 `intra_pg`（节点内）与 `cross_pg`（跨节点），2D 并行走 `intra_and_cross_node_pg_2D`（`:394-405`）。`local_size` 有多级回退：优先 `intra_pg.size()`，meta device 下用 `pod_size * node_group_size`（`:423-442`）。
- **placement 解析**：`_resolve_placement_ranks`（`:466-503`）分两路：
  - 单组（`num_twrw_groups == 1`）→ `_resolve_single_group_ranks`（`:78-103`），要求 `num_shards == local_size`，rank 连续。
  - 多组 → `_resolve_multi_group_ranks`（`:106-150`），要求 `len(plan_ranks) == num_twrw_groups * local_size`、无重复、且恰好落在 `num_twrw_groups` 个组内；并受 killswitch `is_twrw_multi_group_enabled()` 控制（`:114-118`），2D 并行下直接报错（`:119-124`）。
  - 另有 **group span 强校验**（`:567-590`）：`len(shards) != num_twrw_groups * local_size` 时抛错，并提示"检查 plan 是按 `Topology.intra_group_size` 还是 `local_world_size` 切出来的"。
- **两种 layout**：
  - `TwRwFeatureDistLayout`（`:153-206`）：`hash_sizes` / `shard_counts` / `rank_order_indices` / `features_per_rank`。`from_feature_shards` 会校验"每个 (feature, shard) 恰好出现一次"（`:185-200`）。
  - `TwRwEmbeddingDistLayout`（`:209-223`）：逻辑 `embedding_dims` + 每个 TWRW 组产出的物理 partial 对应的逻辑 feature 下标（多组表会出现同一逻辑 feature 的多个 partial，需要求和）。
  - 两者由 `_build_twrw_dist_layouts`（`:288-365`）按目标 rank 一次遍历同时构建。
- **input_dist** `TwRwSparseFeaturesDist`（`:678-872`）：
  - `_shard_count_groups`（`:235-246`）按 shard 数分组，**不同 shard 数必须分开 bucketize**（docstring `:717-718` 明确说明 "Different shard counts use separate bucketize calls because `num_buckets` affects out-of-range ids"）。
  - `KJTAllToAll(splits=layout.features_per_rank, stagger=num_cross_nodes)`（`:792-796`）。
  - forward：`_bucketize`（`:836-872`）→ `bucketized_features.permute(rank_order_indices, ...)`（`:828-834`）→ all2all。
- **output_dist** `TwRwPooledEmbeddingDist`（`:884-1219`）：**节点内 reduce-scatter（`.wait()` 同步）+ 节点间 all2all**（`:1119-1129` / VBE 分支 `:1075-1105`）。多组表的 partial 通过 `_combine_callback`（`:981-1002`）把物理 partial 累加回逻辑 feature；固定 batch 下 callback 在 `_create_output_dist_modules` 里一次性构建并复用（`:1210-1219`），VBE 下每步重建（`:1091-1104`）。

### 5.5 DATA_PARALLEL（`dp_sharding.py`）

- `_shard`（`:67-101`）为每个 rank 建**完整表**：`local_rows = param.size(0)`、`local_cols = param.size(1)`（`:88-89`），`local_metadata` / `global_metadata` 均为 `None`（`:93-94`）。
- `DpSparseFeaturesDist.forward`（`:148-172`）返回 `NoWait(NoWait(sparse_features))`，但会**提前计算 `length_per_key`**（`:168-171`，受 JK `pytorch/torchrec:enable_dp_input_dist_length_per_key` 控制）。注释解释得很清楚：在 data-dist stream 上做 D2H 同步，避免在 compute stream 上阻塞到上一步 backward 结束。
- `create_lookup` 传 `scale_weight_gradients=False`（`:234`），因为 `comm_ops` 的梯度缩放只作用于 model-parallel 表。

### 5.6 GRID_SHARD（`grid_sharding.py`）

- 语义：**列切到节点（CW over nodes）+ 节点内对每个列块再行切（TWRW within node）**（类 docstring `:678-680`）。
- `_shard`（`:259-343`）：`local_rows = shards[i].shard_sizes[0]`、`local_cols = shards[i].shard_sizes[1]`（`:328-329`），即同时沿两个维度切。
- `_init_combined_embeddings`（`:196-257`）与 CW 类似，但**以 node 为单位**（遍历 `_grouped_embedding_configs_per_node`，`:202-210`）。
- row routing：`enable_embedding_update`… 不，是 `distributed_utils.is_grid_shard_plan_row_routing_enabled()` 开关控制是否构建 `_feature_dist_layout`（`:189-194`）；开启时用 `_build_feature_dist_layout`（`:410-465`）把每个列块的行分片映射到正确的 bucket，并强制校验"每个 rank 列出的 (table, column block, feature) 顺序必须与所属节点的首 rank 一致"（`:432-439`）。`_column_block_buckets`（`:74-103`）校验行分片偏移必须等于 `min(b * ceil(rows/local_size), rows)`。
- input_dist 直接复用 `TwRwSparseFeaturesDist`（`:682-698`），output_dist 是 `GridPooledEmbeddingDist`（`:468-670`，intra RS + cross A2A + permute callbacks）。

### 5.7 dynamic_sharding（在线重分片）

`dynamic_sharding.py` **不是**一个 sharding type，而是"训练中改变分片计划"的迁移工具集【源码确认】。

- `CommStrategy`（`:29-33`）把 P2P 操作分成 4 桶：模型状态/优化器状态 × 节点内/节点间。
- `_generate_shard_allocation_metadata`（`:67-146`）：以**贪心**方式沿列维把源 shard 切给目标 shard（`:109-146`），产出 `ShardToRankMapping`（`:36-54`）。
- `_prepare_shard_distribution_comm_ops`（`:182-397`）：为每条映射生成 `dist.P2POp(dist.isend/irecv, ...)`；tag 由 `_generate_tag`（`:153-179`）对 `(src_rank, shard_id, local_shard_id, dst_rank, shard_name, is_optimizer_state)` 做 hash 并掩到 31 位。接收端按**列偏移排序**后再按递增 `tensor_col_offset` 摆放（`:330-337`），注释说明否则在源 plan 的 rank 不按列序时会拼错列。
- `prepare_comm_ops`（`:675-757`）**只支持 COLUMN_WISE 与 TABLE_WISE**（`:730-733` 断言），且不支持 DTensor（`:717-718`）。
- `transfer_data`（`:760-785`）用 `dist.batch_isend_irecv` 批量发起；`update_state_dictionaries`（`:570-635`）逐个 `wait()` 后写回 new state dict。
- `output_sharding_plan_delta_single`（`:826-856`）按 `ranks` 变化算出需要迁移的表，并可估算数据量（按 float32 4 字节，`:851-854`）。

### 5.8 Sequence 分片（`*_sequence_sharding.py`）

- `SequenceShardingContext`（`sequence_sharding.py:20-53`）在 `EmbeddingShardingContext` 之上补充 `features_before_input_dist`、`input_splits`、`output_splits`、`sparse_features_recat`、`unbucketize_permute_tensor`、`lengths_after_input_dist`。docstring 明确 "SequenceEmbeddingsAllToAll has the same comm pattern as KJTAllToAll"（`:22-24`）。
- `RwSequenceEmbeddingDist`（`rw_sequence_sharding.py:57-118`）把 ctx 里的 6 个字段原样传给 `SequenceEmbeddingsAllToAll`（`:110-118`）；`TwSequenceEmbeddingDist`（`tw_sequence_sharding.py:50-113`）则传 `unbucketize_permute_tensor=None`（`:112`）。
- RW 序列分片额外实现 `create_write_dist` / `create_update`（`rw_sequence_sharding.py:179-201`），用于 embedding update 场景。
- 推理侧 `InferRwSequenceEmbeddingDist`（`rw_sequence_sharding.py:204-281`）支持**异构存储**（cpu/ssd/gpu 混合）：按 `device_type_from_sharding_infos` 过滤 cpu 分片，只对非 cpu 分片做 `SeqEmbeddingsAllToOne`（`:241-281`）。

### 5.9 Pool 分片（`rw_pool_sharding.py` 等）

- `RwObjectPoolIDsDist`（`rw_pool_sharding.py:21-140`）：把一维 ID 张量伪装成"单 batch、32 个线程分段"的 lengths（`:91-97`），调用 `block_bucketize_sparse_features` 分桶，再 `TensorAllToAll`（`:128-131`）。`is_update` 决定 `num_ids_each_rank_to_send/receive` 的语义方向（`:133-138`，docstring `:30-39` 解释 update 与 lookup 的收发数量相反）。
- 复制式 RW（`KeyedJaggedTensorPoolRwReplicatedSharding`，`rw_kjt_pool_sharding.py:429-543`）在节点内分片、跨节点复制：`bucketize_world_size = intra_pg.size()`、`num_replicas = world_size // local_world_size`（`:482-492`），ID 张量按 replica 数 `repeat`（`rw_pool_sharding.py:124-126`）。
- KJT pool 的 update 路径（`rw_kjt_pool_sharding.py:165-246`）需要把 KJT 按"行"重排成 feature-major 再发，代码里用 `arange → view(num_features, -1).t() → [permute_idx] → flatten` 构造 jagged index（`:199-215`），注释给了具体例子（`:188-198`）。

---

## 6. dist_data.py：KJT 与 embedding 的集合通信原语

### 6.1 `_get_recat`：all2all 之后的重排

all2all 收到的缓冲是"按来源 rank 分块"的，而下游需要"按 feature 分块"。`_get_recat`（`dist_data.py:478-544`）生成这个置换：

```python
# dist_data.py:245-258
feature_order = [x + num_splits // stagger * y
                 for x in range(num_splits // stagger)
                 for y in range(stagger)]
recat = tuple(i + j * local_split for i in range(local_split) for j in feature_order)
```

- `stagger=1`（TW/RW）时 `recat = [0,2,4,6,1,3,5,7]`（docstring `:505-512` 的例子）。
- `stagger = world_size/local_world_size`（TWRW）时额外做二级重排。
- `local_split == 0` 直接返回 `None`（`:517-518`），即本 rank 没有 feature 时无需重排。
- **变长 batch**：`batch_size_per_rank` 各不相同时，用 `torch.ops.fbgemm.expand_into_jagged_permute` 把"按 feature 的偏移"展开成"按元素的偏移"（`:391-396`、纯 tensor 版 `:470-475`）。该路径带 int32 溢出检查（`:415-423`）与 `TORCHREC_OVERFLOW_DEBUG` 详细校验（`:347-367`）。
- 缓存：`_get_recat_data_cached`（`:293-300`，`lru_cache(128)`）受 JK `pytorch/torchrec:enable_uniform_recat_cache` 控制（`:947-950`），且注释指出 Dynamo 不会保留 lru_cache 状态（`:498-500`）。

### 6.2 `KJTAllToAll`：两阶段 all2all

```mermaid
sequenceDiagram
    participant M as ShardedEBC.input_dist
    participant S as KJTAllToAllSplitsAwaitable
    participant SA as SplitsAllToAllAwaitable
    participant T as KJTAllToAllTensorsAwaitable
    participant PG as ProcessGroup

    M->>S: KJTAllToAll.forward(kjt)
    Note over S: 构造 input_splits 张量<br/>非 VBE 时追加 stride 行<br/>dist_data.py:1187-1193
    S->>SA: 发起 splits all2all（异步）
    SA->>PG: dist.all_to_all_single(async_op=True)<br/>dist_data.py:712-717
    M->>S: .wait() ①
    S->>SA: _splits_awaitable.wait()
    SA-->>S: output_splits + stride_per_rank
    S->>T: 用 output_splits 分配缓冲并发起张量 all2all<br/>dist_data.py:1281-1293
    T->>PG: 每个 label 一次 all_to_all_single(async_op=True)<br/>dist_data.py:1036-1048
    M->>T: .wait() ②
    T->>PG: awaitable.wait()
    T-->>M: KeyedJaggedTensor.dist_init(recat=...)<br/>dist_data.py:1104-1112
```

关键语义【源码确认】：

- **`splits` 是 feature 数**：`KJTAllToAll.forward` 断言 `len(input.keys()) == sum(self._splits)`（`dist_data.py:1491`），并用 `_splits_cumsum[rank:rank+2]` 切出本 rank 应保留的 `local_keys`（`:1493-1495`）。注释强调 "It is assumed the `KeyedJaggedTensor` is ordered by destination rank. Same for all ranks."（`:1419-1420`）。
- **要传哪些张量**由 KJT 自己决定：`dist_labels()` 返回 `["lengths", "values"]`（VBE 加 `"strides"`，有权重加 `"weights"`，`jagged_tensor.py:3486-3492`）；`dist_splits(splits)` 给出对应 splits（`[batch_size_per_split, length_per_split, (key_splits), (length_per_split)]`，`jagged_tensor.py:3494-3502`）；`dist_tensors()` 给出张量本体（`jagged_tensor.py:3526-3533`）。
- **非 VBE 时额外传一行 stride**：`KJTAllToAllSplitsAwaitable` 追加 `[input.stride()] * workers`（`dist_data.py:1190-1193`），接收端把最后一行解成 `stride_per_rank`（`:1252-1253`），再交给 `_get_recat` 做变长展开。
- **`_workers == 1` 短路**：直接 `input.sync()` 返回（`:1094-1096`）。
- **输入缓冲可提前释放**：`clear_inputs()`（`:1050-1070`）先 wait 所有 work，再 `tensor.storage().resize_(0)`，返回释放字节数。
- **collective tag 校验**：`SplitsAllToAllAwaitable` 会把一个由 `(label, input.keys(), splits)` hash 出的 31-bit tag 追加为额外一行一起 all2all（`:648-666`、`:1207-1237`），接收端比对，不一致就抛 `RuntimeError` 并提示 "Do NOT disable TORCHREC_VALIDATE_COLLECTIVES"（`:820-835`）。tag 由 `_collective_tag_from`（`_collective_tag.py:72-114`，blake2b，digest 4 字节，掩 `0x7FFFFFFF`）生成；每个 part 默认最多 32768 字节（`_collective_tag.py:24`），`splits` 传 `None` 表示不限长（`dist_data.py:1226-1230`）。
- **NCCL 健康检查**：`_wait_impl` 在 `.tolist()` 之后立刻 `_check_pg_for_nccl_error`（`:781-788`），避免把 NCCL 超时误报成 "int32 overflow on garbage data"。

### 6.3 `PooledEmbeddingsAllToAll` / `VariableBatch...`

- `PooledEmbeddingsAllToAll`（`dist_data.py:1611-1785`）：注册 `_dim_sum_per_rank_tensor` / `_cumsum_dim_sum_per_rank_tensor`（持久化）与 `_recat_dim_sum_per_rank_tensor` / `_recat_cumsum_dim_sum_per_rank_tensor`（`persistent=False`，int64，**exclusive** cumsum——注释说明 fbgemm recat kernel 需要每 rank 的起始列，`:1667-1682`）。forward 在没有 `batch_size_per_rank` 时按 `B_global // world_size` 均分并断言整除（`:1743-1749`），随后调用 `alltoall_pooled`（`:1758-1774`），并把 callbacks 挂到 `PooledEmbeddingsAwaitable`（`:1776-1781`）。
- `VariableBatchPooledEmbeddingsAllToAll`（`:1788-1963`）：输入是 **1-D flatten** 张量，splits 由 `batch_size_per_rank_per_feature × emb_dim_per_rank_per_feature` 算出（见 docstring `:1804-1867` 的完整数值例子）。`batch_size_per_feature_pre_a2a` 给出输出 splits。
- `PooledEmbeddingsReduceScatter`（`:2114-2187`）：`input_splits` 各不相同走 `reduce_scatter_v_pooled`，否则走 `reduce_scatter_base_pooled`（`:2179-2186`）；Dynamo 编译期无法判断 splits 是否相等，直接按 `input_splits is not None` 分支（`:2169-2177`）。
- `VariableBatchPooledEmbeddingsReduceScatter`（`:2190-2259`）走 `reduce_scatter_v_per_feature_pooled`。
- `PooledEmbeddingsAllGather`（`:2262-2312`）：RW 在"输出需要完整全局 batch"时的替代方案。
- 推理侧：`EmbeddingsAllToOneReduce`（`:1966-2007`，`fbgemm.sum_reduce_to_one`）、`EmbeddingsAllToOne`（`:2010-2065`，`fbgemm.merge_pooled_embeddings`，`cat_dim` 区分 pooled/sequence）、`SeqEmbeddingsAllToOne`（`:2068-2111`，`fbgemm.all_to_one_device`）。

### 6.4 `SequenceEmbeddingsAllToAll`

`dist_data.py:2374-2617`。构造时预计算两个置换 buffer（`:2415-2430`）：`forward_recat` 是 `j + i * num_splits`（rank-major → feature-major），`backward_recat` 是其逆。forward 支持传入 `sparse_features_recat`（来自 input_dist 的 `_recat`），此时用 `torch.ops.fbgemm.invert_permute` 求 forward 置换、原始 recat 作为 backward 置换（`:2572-2579`），以正确处理变长 batch。

另有 **side-stream 预编码**优化：`precompute_send`（`:2434-2490`）在另一条 stream 上提前做 forward permute + 量化 encode，由环境变量 `TORCHREC_KVZCH_SIDE_STREAM_OUTPUT_ENCODE=1` 开启；`_precompute_send_skip_reason`（`:2492-2507`）会在 world_size=1、requires_grad、变长 batch、stochastic rounding 四种情况下跳过（stochastic rounding 会消耗随机状态，跨 stream 结果不同）。

`SequenceEmbeddingsAwaitable`（`:2315-2358`）在构造时把 `unbucketize_permute_tensor` 注册成 callback（`torch.index_select`），或通过 `fold_row_permute_into_seq_decode` 折叠进 decode（`:2336-2347`）。

### 6.5 `TensorAllToAll` / `JaggedTensorAllToAll`

- `TensorAllToAll`（`:2910-2989`）与 KJT 版本同构：先 `TensorAllToAllSplitsAwaitable`（`:2781-2826`）传 splits，再 `TensorAllToAllValuesAwaitable`（`:2734-2778`）传值；`workers == 1` 时直接透传。
- `TensorValuesAllToAll`（`:2829-2907`）用于收发 splits 已知的场景（`RwTensorPoolValuesDist`，`rw_tensor_pool_sharding.py:98-102`）。
- `JaggedTensorAllToAll`（`:2620-2731`）本身就是一个 `Awaitable[JaggedTensor]`：先同步 all2all lengths，再用 `fbgemm.segment_sum_csr` 算出 values 的 splits，最后异步 all2all values/weights（`:2654-2720`）。

---

## 7. comm_ops.py：autograd 通信算子与异步等待

### 7.1 Req/Wait 两段式与 dummy tensor

每个集合通信都被拆成两个 `torch.autograd.Function`：

- **Req**：在 forward 里**发起异步集合通信**（`async_op=True`），把 `dist.Work`、输出缓冲、元信息存进 `Request`，然后返回一个 `dummy_tensor`（`comm_ops.py:399-409`）——它存在的唯一目的是"在 autograd 图里把 Req 和 Wait 连起来"。
- **Wait**：由 `Request._wait_impl`（`:416-428`）调用 `self.wait_function.apply(pg, self, self.dummy_tensor)`，在 forward 里 `req.wait()` 并做后处理（decode、split/cat、permute）。

`Request` 同时实现 `Multistreamable.record_stream`（`:411-414`），让 pipeline 能把输出缓冲安全地交给另一条 stream。

### 7.2 前向/反向对应关系表

| 前向算子 | 反向需要什么 | 源码位置 |
| --- | --- | --- |
| `All2All_Pooled_Req`（发起 fwd a2a） | 等 fwd 完成，把接收缓冲 reshape 成 `[B_global, D_local_sum]` 作为 `grad_input`；按 `GRADIENT_DIVISION` 除以 world_size | `comm_ops.py:1876-1907` |
| `All2All_Pooled_Wait`（fwd 等待 + split/cat） | **反向 all2all**：把 `[B_local, D_global_sum]` 梯度按 `dim_sum_per_rank` 重组（`_recat_pooled_embedding_grad_out`）后发回 | `comm_ops.py:2012-2112` |
| `All2All_Seq_Req` | 等 fwd 完成、decode、用 `backward_recat_tensor` 做 2D/1D permute | `comm_ops.py:2625-2679` |
| `All2All_Seq_Req_Wait` | **反向 all2all**（splits 互换） | `comm_ops.py:2721-2772` |
| `ReduceScatter_Req` / `_Wait` | **反向 all_gather**（`dist.all_gather`） | `comm_ops.py:2984-3002` / `3030-3056` |
| `ReduceScatterBase_Req` / `_Wait` | **反向 all_gather_into_tensor** | `comm_ops.py:3091-3105` / `3133-3151` |
| `AllGatherBase_Req` / `_Wait` | **反向 reduce_scatter_tensor** | `comm_ops.py:3185-3201` / `3229-3248` |
| `ReduceScatterV_Req` / `_Wait` | 等分时 `all_gather_into_tensor`，不等分时 `all_gather` + split | `comm_ops.py:3296-3311` / `3341-3368` |
| `AllToAllSingle`（同步/compile 路径） | 反向再 all2all，input/output splits 互换（`:3383-3384`），可选除以 group_size | `comm_ops.py:3396-3408` |

**结论**：只有 "a2a 类" 算子的反向是 a2a；reduce-scatter 的反向是 all-gather，all-gather 的反向是 reduce-scatter——这是标准的对偶关系，代码里直接体现在 `record_function` 标签上（`## ReduceScatter_bwd (all_gather) ##` 等，`:3047`、`:3142`、`:3238`、`:3351`）。

`GRADIENT_DIVISION`（`:94-102`）控制"是否把梯度除以 world_size 以等价单卡语义"，在 `ReduceScatter*.backward`、`All2All_Pooled_Req.backward`（`:1903-1904`）等处生效。

### 7.3 同步 vs 异步两条路径

每个 `xxx_pooled` 函数都有 `_sync` 变体（`all2all_pooled_sync` `:914-1031`、`variable_batch_all2all_pooled_sync` `:1071`、`reduce_scatter_v_sync` `:1569-1609` 等），由 `get_use_sync_collectives()`（`:109`）切换。同步路径用 `AllToAllSingle` / `torch.ops.torchrec.reduce_scatter_tensor` 等 **functional collective**，对 `torch.compile` 友好；异步路径用 `dist.all_to_all_single(async_op=True)` + `Request`。

`reduce_scatter_v_sync`（`:1569-1609`）值得注意：**不等分时用 a2a + split + sum 模拟 reduce-scatter-v**（`:1590-1604`），注释说明这是因为 `_functional_collectives.reduce_scatter_v` 尚不存在。

### 7.4 通信调用链

```mermaid
flowchart LR
    A["TwPooledEmbeddingDist.forward<br/>tw_sharding.py:369-403"] --> B["PooledEmbeddingsAllToAll.forward<br/>dist_data.py:1726-1781"]
    B --> C["alltoall_pooled<br/>comm_ops.py:757-894"]
    C -->|sync| D["all2all_pooled_sync<br/>→ AllToAllSingle.apply<br/>comm_ops.py:914-1031"]
    C -->|async| E["All2All_Pooled_Req.apply<br/>comm_ops.py:1780-1874"]
    E --> F["all_to_all_single(async_op=True)<br/>comm_ops.py:1857-1865"]
    E --> G["Request（持有 Work + 缓冲）<br/>comm_ops.py:375-428"]
    G -->|wait()| H["All2All_Pooled_Wait.forward<br/>decode + split/cat<br/>comm_ops.py:1913-2010"]
    H --> I["PooledEmbeddingsAwaitable.wait()<br/>+ callbacks"]
    I --> J["反向: All2All_Pooled_Wait.backward<br/>→ 反向 a2a<br/>comm_ops.py:2014-2112"]
```

### 7.5 量化通信 codec

`fbgemm_qcomm_codec.py` 定义 `CommType`（`:29-39`：FP32/FP16/BF16/FP8/INT8/MX4）与 `QCommsConfig`（`:53-127`）。`get_qcomm_codecs`（`:130-181`）构造前向/反向两个 `FbgemmQuantizedCommCodec`（`is_fwd` 区分）。`get_qcomm_codecs_registry`（`:184-253`）做**后端兼容性回退**：

- `POOLED_EMBEDDINGS_REDUCE_SCATTER` 不支持 FP8/MX4 → 前向降到 FP16、反向降到 BF16（`:226-236`）。
- CPU/gloo 不支持 BF16 → 降到 FP16（`:238-249`）。
- 全 FP32 时返回 `None`（`:207-211`），即不启用任何 codec。

**codec 在通信算子中的落点**：`Req.forward` 里 `codecs.forward.encode`（如 `comm_ops.py:1813-1816`），`Wait.forward` 里 `codecs.forward.decode`（`:1953-1956`）；反向对称地用 `codecs.backward.encode/decode`。codec 还必须提供 `calc_quantized_size`（重算 splits，`:1823-1836`）与可选的 `padded_size` / `padded_dim_sum_per_rank`（量化分组对齐，如 FP8 rowwise、MX4，`:1803-1822`），以及可选的 `decode_pooled` / `encode_pooled_grad` 融合钩子（`:1938-1951`、`:2041-2051`，可把 `PermutePooledEmbeddingsSplit` 融进 decode）。

---

## 8. ShardedModule 三段式编排

### 8.1 EBC 的 `input_dist`（`embeddingbag.py:2023-2120`）

```mermaid
sequenceDiagram
    participant P as TrainPipeline / forward
    participant E as ShardedEmbeddingBagCollection
    participant D as 各 sharding 的 input_dist
    participant PG as ProcessGroup

    P->>E: input_dist(ctx, features)
    E->>E: 首次调用：validate + _create_input_dist(keys)<br/>+ VBE inverse_indices permute + mean-pooling callback<br/>embeddingbag.py:2043-2052
    E->>E: features.permute(_features_order)<br/>embeddingbag.py:2055-2062
    E->>E: features.split(_feature_splits)<br/>embeddingbag.py:2091-2093
    loop 每个 sharding
        E->>D: input_dist(features_by_shard)
        D->>PG: splits a2a（异步）
        E->>E: ctx.sharding_contexts.append(EmbeddingShardingContext)<br/>embeddingbag.py:2112-2117
    end
    E-->>P: KJTListSplitsAwaitable
    P->>E: .wait() → splits 结果 + 发起张量 a2a
    P->>E: .wait() → KJTList
```

细节【源码确认】：

- 首次调用才创建 input_dist（`_has_uninitialized_input_dist`，`:2043-2048`），因为需要真实输入的 key 列表来算 permute。
- `ctx.variable_batch_per_feature = features.variable_stride_per_key()`（`:2040`），`ctx.inverse_indices = features.inverse_indices_or_none()`（`:2041`）。
- mean pooling 的 divisor 在 input_dist 阶段就按 lengths 算好（`_create_mean_pooling_divisor`，`:2068-2089`），因为它依赖未分发的原始 lengths。
- `_free_features_storage_early` 打开时，原始 KJT 放进 `ctx.early_releasable_inputs`，等所有模块的 input_dist 完成后再释放（`:2063-2067`）。

### 8.2 `compute` / `output_dist` / `compute_and_output_dist`

- `compute`（`:2122-2131`）只是 `[lookup(features) for ...]`，注释说明"一般不直接用，仅供基类使用"。
- `output_dist`（`:2133-2179`）把每个 sharding 的局部 embedding 交给对应 `output_dist`，并按是否 VBE 选择 `VariableBatchEmbeddingBagCollectionAwaitable` 或 `EmbeddingBagCollectionAwaitable`。
- **`compute_and_output_dist`**（`:2230+`）是实际热路径：它按 sharding 逐个"lookup 完立刻发起 output_dist"（`_compute_and_output_dist_per_sharding`，`:2181-2228`），从而让不同 sharding 的通信互相 overlap；还支持 `defer_dp_lookup` 把 DP 表的 lookup 推迟到结果被消费时（`:2239`、`:2249-2260`）。
- lookup 之后会显式 `lookup.wait_for_forward()`（`:2203-2205`），注释说明 Triton kernel 异步执行而 NCCL 可能用独立 stream，需要用 CUDA event 同步。

### 8.3 输出侧的名字/维度重排

`_create_output_dist`（`embeddingbag.py:1903-1940`）收集 `embedding_names/dims` 与 `uncombined_embedding_names/dims`，并根据 `shard_offsets[1]` 构造 `_permute_op`（`PermutePooledEmbeddings`，`:1916-1940`）——这是 CW/GRID 场景下把"分散的列块"拼回"连续 embedding"的地方。

VBE 场景的 `inverse_indices` 处理：`_create_inverse_indices_permute_indices`（`:1990-2007`）把 `inverse_indices[0]`（名字列表）对齐到 `_uncombined_embedding_names`；`VariableBatchEmbeddingBagCollectionAwaitable._wait_impl`（`:491-524`）用 `fbgemm.batch_index_select_dim0` 把变长输出 reindex 回统一 batch（`:506-513`）。

### 8.4 EC 的差异

- `ShardedEmbeddingCollection.input_dist`（`embedding.py:1678-1761`）多两步：VBE 时先 `pad_vbe_kjt_lengths`（`:1698-1700`、`embedding.py:308-329`），可选的 `_dedup_indices`（`:1722-1723`）；ctx 用 `SequenceShardingContext`，并把 RW 的 `unbucketize_permute_tensor` 存进去（`:1734-1743`）。
- `compute`（`:1763-1778`）额外设置 `sharding_ctx.lengths_after_input_dist`，并按 sharding type 决定 `embedding_dim`（CW 用 `_local_embedding_dim`，`:1921-1926`）。

---

## 9. 异常处理与边界条件

【源码确认】的校验清单：

| 位置 | 条件 | 行为 |
| --- | --- | --- |
| `rw_sharding.py:435-437` | `block_divisor < world_size` | `assert`，提示 "Number of buckets ... cannot be less than the world_size" |
| `twrw_sharding.py:86-102` | 单组表 shards 数 / plan ranks 与 `local_size` 不匹配 | `ValueError`，区分"plan 放到了更多 rank"与"shard 数不对" |
| `twrw_sharding.py:114-118` | 多组 TWRW 被 killswitch 关闭 | `NotImplementedError` |
| `twrw_sharding.py:119-124` | 2D 并行下使用多组 TWRW | `ValueError` |
| `twrw_sharding.py:567-590` | `len(shards) != num_twrw_groups * local_size` | `ValueError`，并给出"会丢 shard / 会留空 rank"的后果描述 |
| `twrw_sharding.py:733` | `pg.size() % local_size != 0` | `assert "currently group granularity must be node"` |
| `grid_sharding.py:89-90` / `:98-102` | 行分片缺少 placement / 偏移不等于 TWRW 桶 | `ValueError` |
| `grid_sharding.py:432-439` | 同节点各 rank 的 (table, col block, feature) 顺序不一致 | `ValueError` |
| `dist_data.py:303-308` | `stagger` 不是 `num_splits` 的正因子 | `ValueError` |
| `dist_data.py:1491` | `len(keys) != sum(splits)` | `assert` |
| `dist_data.py:1745-1748` | 全局 batch 不能被 world_size 整除 | `assert`（仅在未传 `batch_size_per_rank` 时） |
| `dist_data.py:820-835` | collective tag 不一致 | `RuntimeError` + 事件日志，明确"不要关掉 TORCHREC_VALIDATE_COLLECTIVES" |
| `dist_data.py:125-156` | PG 被标记 NCCL 错误 | `RuntimeError`，防止静默数据损坏 |
| `dynamic_sharding.py:730-733` | resharding 只支持 CW / TW | `assert` |
| `dynamic_sharding.py:717-718` | DTensor 下 resharding | `RuntimeError` |
| `comm_ops.py:2729-2733` | 把 row permute 折叠进 seq decode 后还想走反向 | `RuntimeError`（该优化无 backward） |

其他边界【源码确认】：

- **world_size == 1 短路**：`KJTAllToAllTensorsAwaitable`（`:961-962`、`:1094-1096`）、`TensorAllToAll*`（`:2749-2751`、`:2797-2799`）、`alltoall_pooled`（`:833-834`）、`reduce_scatter_v_pooled`（`:1539-1540`）都会直接透传。
- **空本地分片**：`_get_recat` 在 `local_split == 0` 返回 `None`（`:517-518`）。
- **溢出防护**：`TORCHREC_OVERFLOW_DEBUG=1` 时在 splits a2a 前后、recat 生成处做 int32/int64 溢出检查（`:198-242`、`:935-945`、`:1174-1205`、`:1257-1267`）。
- **0 行 pool**：`rw_pool_sharding.py:158-164` 的 `_split_by_lengths` 对空张量返回等长空列表，避免 `torch.split` 报错。

---

## 10. 性能优化与设计取舍

### 10.1 通信量与拓扑匹配

- **TW/CW**：输入通信量 = 全 batch 的 ID 数（按 feature 路由）；输出通信量 = `B_global × dim_sum`。单表只落一个 rank，通信集中在少数链路。
- **RW**：输入同样传全部 ID（每卡只留自己的桶），输出用 reduce-scatter，通信量 `B_global × D × (1 - 1/W)` 但**每张表的每个 rank 都参与**，对 all2all 带宽压力更均。
- **TWRW/GRID**：把"跨节点"的通信降级为"节点内 reduce-scatter + 跨节点 all2all"，利用 NVLink 带宽（`twrw_sharding.py:1119-1129`）。代价是两次集合通信与更复杂的 batch-size 重排（`_preprocess_batch_size_per_rank`，`:1131-1151`）。

### 10.2 overlap 机制

1. **双层 awaitable**：splits a2a 完成后立刻发起张量 a2a，训练循环可以在等张量的同时做别的模块的 input_dist（§6.2）。
2. **`FusedKJTListSplitsAwaitable`**（`embedding_sharding.py:961-1134`）：跨模块合并 splits a2a，减少小集合通信的启动次数。
3. **`compute_and_output_dist`**：逐 sharding "lookup → 立刻 output_dist"，不同 sharding 的通信自动错开。
4. **`LazyAwaitable`**（`types.py:414+`）：结果在第一次被 torch 函数消费时才 `wait()`，模型作者无需手动 wait。
5. **DP lookup 延迟**：`ctx.defer_dp_lookup`（`embeddingbag.py:2239`、`embedding.py:1865`）把 DP 表 lookup 推迟到消费点。

### 10.3 显存与缓冲管理

- `KJTAllToAllTensorsAwaitable.clear_inputs()`（`dist_data.py:1050-1070`）在 a2a 完成后立刻 resize 输入 storage 到 0。
- `early_releasable_inputs`（`embeddingbag.py:2063-2067`、`embedding.py:1714-1715`）让 pipeline 在合适的时机释放原始 KJT。
- `PooledEmbeddingsAllToAll` 的 `_dim_sum_per_rank_tensor` 等 buffer 标记 `persistent=False`（`:1671-1682`），避免污染 checkpoint，也允许换 plan 时不恢复。

### 10.4 kernel 级优化

- **Triton pooled recat**（`pooled_recat.py:104-154`）：把 `split → view → cat`（约"每 rank 三次 host op + 一次 copy kernel"）替换成单次 Triton kernel，per-layout 缓存 tile 表（`:72-101`），结果 bitwise 相同（docstring `:9-18`）。触发条件见 `comm_ops.py:1964-1983`。
- **`_get_recat` 缓存**（`dist_data.py:293-300`）与纯 tensor 版变长展开（`:399-475`）避免每次构建 Python list。
- **`_safe_tolist_2d`**（`dist_data.py:170-195`）：用 stream-scoped D2H 拷贝替代 `.tolist()` 的 device-wide 同步。

### 10.5 量化 codec 的收益与约束

收益【设计推断】：FP16/BF16 直接把 a2a/reduce-scatter 的字节数减半；FP8/MX4 更激进。约束【源码确认】：reduce-scatter 不支持 FP8/MX4（`fbgemm_qcomm_codec.py:226-236`）；需要按量化 group 对齐 padding（`comm_ops.py:1803-1822`、`:930-965`），padding 会改变 splits（`:2026-2092`）；stochastic rounding 会阻止 side-stream 预编码（`dist_data.py:2503-2506`）。

### 10.6 取舍

| 取舍 | 选择 | 代价 |
| --- | --- | --- |
| 元数据同步 | splits 单独一次 all2all | 多一次小集合通信，但避免发送时分配过大的缓冲 |
| 一致性校验 | collective tag（默认关闭，需 `init_collective_validation`） | 每次多传一行 int；换来抓错能力 |
| recat | 每次 all2all 后一次 permute | 一次额外 kernel；换来 feature-major 布局 |
| VBE | 走 1-D flatten + per-feature splits | 通信量更小，但输出侧要 `batch_index_select_dim0` reindex |

---

## 11. 可扩展点 / 二次开发入口

### 11.1 新增一种 sharding type

以"新增 `XxxSharding`"为例，最小改动路径【源码确认 + 设计推断】：

1. **定义语义**：若需要新的枚举值，加到 `types.py:142-162` 的 `ShardingType`。
2. **写基类**：继承 `EmbeddingSharding[C, F, T, W]`（`embedding_sharding.py:1252-1329`），实现 `_shard()`（产出 `List[List[ShardedEmbeddingTable]]`）与 `embedding_dims/names/shard_metadata/feature_names/embedding_names_per_rank`。
3. **写三个 dist/lookup**：
   - `create_input_dist()` → 继承 `BaseSparseFeaturesDist`（`:1207-1217`）；若需分桶，复用 `bucketize_kjt_before_all2all`（`:280-365`）。
   - `create_lookup()` → 通常直接用 `GroupedPooledEmbeddingsLookup` / `GroupedEmbeddingsLookup`。
   - `create_output_dist()` → 继承 `BaseEmbeddingDist`（`:1238-1249`）；组合 `PooledEmbeddingsAllToAll` / `PooledEmbeddingsReduceScatter` / `SequenceEmbeddingsAllToAll`。
4. **注册**：在 `ShardedEmbeddingBagCollection.create_embedding_bag_sharding`（`embeddingbag.py:1125-1190`）与 `ShardedEmbeddingCollection.create_embedding_sharding`（`embedding.py:812-854`）加分支。
5. **planner 支持**（否则拿不到 plan）：需要让 `ParameterSharding.sharding_spec.shards` 与 `ranks` 按你的语义生成，并保证 `_shard()` 能正确推导 `local_rows/local_cols`。

注意：`EmbeddingShardingInfo` 的 `param_sharding.ranks` 是**逻辑 rank**；2D 并行下要经 `env.remap_rank(rank, ShardingType.X)`（如 `cw_sharding.py:214-222`、`tw_sharding.py:150-156`）。

### 11.2 替换通信后端

- `All2AllSingle` / `Comm` 抽象（`comm_ops.py:336-372`、`:662-703`）允许注入自定义实现：`alltoall_pooled(..., all_to_all_single_comm=MyComm)`（`:765`、`:885-893`）。`DefaultAll2AllSingle`（`:728-754`）是默认实现，`DefaultAllocMixin`（`:706-725`）负责内存分配策略。
- `EmbeddingSharding.qcomm_codecs_registry`（`embedding_sharding.py:1258-1267`）按 `CommOp` 名字取 codec，可只对某一类通信启用量化。

### 11.3 其它入口

- **新 TBE 分组维度**：`group_tables` 的 grouping key 元组（`embedding_sharding.py:643-661`）。
- **新 recat 策略**：`dist_data.py:245-300` 的三个 `_get_recat*` 函数。
- **在线重分片**：`dynamic_sharding.py` 的 `prepare_comm_ops` / `transfer_data` / `update_state_dictionaries` 三件套。

---

## 12. 关键源码索引

| 主题 | 位置 |
| --- | --- |
| `ShardedModule.forward` 三段式 | `torchrec/distributed/types.py:1373-1386` |
| `ShardingType` 枚举 | `torchrec/distributed/types.py:142-162` |
| `CommOp` 枚举 | `torchrec/distributed/types.py:355-360` |
| `Awaitable` / `NoWait` | `torchrec/distributed/types.py:367-393` |
| `EmbeddingSharding` 抽象基类 | `torchrec/distributed/embedding_sharding.py:1252-1329` |
| `EmbeddingShardingInfo` | `torchrec/distributed/embedding_sharding.py:1332-1337` |
| `EmbeddingShardingContext` | `torchrec/distributed/embedding_sharding.py:1196-1204` |
| `bucketize_kjt_before_all2all` | `torchrec/distributed/embedding_sharding.py:280-365` |
| `group_tables` | `torchrec/distributed/embedding_sharding.py:590-737` |
| `FusedKJTListSplitsAwaitable` | `torchrec/distributed/embedding_sharding.py:961-1134` |
| EBC 分片类型分派 | `torchrec/distributed/embeddingbag.py:1125-1190` |
| EC 分片类型分派 | `torchrec/distributed/embedding.py:812-854` |
| EBC `input_dist` | `torchrec/distributed/embeddingbag.py:2023-2120` |
| EBC `compute_and_output_dist` | `torchrec/distributed/embeddingbag.py:2181-2262` |
| EBC 输出 permute 构造 | `torchrec/distributed/embeddingbag.py:1903-1940` |
| EC `input_dist` / `compute` / `output_dist` | `torchrec/distributed/embedding.py:1678-1810` |
| TW `_shard` / dist | `torchrec/distributed/sharding/tw_sharding.py:109-195`, `:284-322`, `:325-422` |
| RW `_shard` / bucketize dist | `torchrec/distributed/sharding/rw_sharding.py:193-279`, `:370-540` |
| RW reduce-scatter 输出 | `torchrec/distributed/sharding/rw_sharding.py:543-627` |
| CW `_shard` + 列序合并 | `torchrec/distributed/sharding/cw_sharding.py:104-259` |
| TWRW placement 校验 | `torchrec/distributed/sharding/twrw_sharding.py:78-150`, `:505-646` |
| TWRW layout | `torchrec/distributed/sharding/twrw_sharding.py:153-365` |
| TWRW 两级 output dist | `torchrec/distributed/sharding/twrw_sharding.py:884-1219` |
| GRID 列块桶映射 | `torchrec/distributed/sharding/grid_sharding.py:74-103`, `:410-465` |
| DP no-op dist | `torchrec/distributed/sharding/dp_sharding.py:137-242` |
| dynamic resharding | `torchrec/distributed/sharding/dynamic_sharding.py:67-146`, `:182-397`, `:675-785` |
| `_get_recat` | `torchrec/distributed/dist_data.py:245-544` |
| `SplitsAllToAllAwaitable` | `torchrec/distributed/dist_data.py:617-880` |
| `KJTAllToAllTensorsAwaitable` | `torchrec/distributed/dist_data.py:883-1120` |
| `KJTAllToAllSplitsAwaitable` | `torchrec/distributed/dist_data.py:1123-1293` |
| `KJTAllToAll` | `torchrec/distributed/dist_data.py:1404-1507` |
| `PooledEmbeddingsAllToAll` | `torchrec/distributed/dist_data.py:1611-1785` |
| `VariableBatchPooledEmbeddingsAllToAll` | `torchrec/distributed/dist_data.py:1788-1963` |
| `PooledEmbeddingsReduceScatter` | `torchrec/distributed/dist_data.py:2114-2187` |
| `SequenceEmbeddingsAllToAll` | `torchrec/distributed/dist_data.py:2374-2617` |
| `TensorAllToAll` / `JaggedTensorAllToAll` | `torchrec/distributed/dist_data.py:2910-2989`, `:2620-2731` |
| `Request`（Req/Wait 桥） | `torchrec/distributed/comm_ops.py:375-428` |
| `All2All_Pooled_Req/Wait` | `torchrec/distributed/comm_ops.py:1780-2112` |
| `All2All_Seq_Req/Wait` | `torchrec/distributed/comm_ops.py:2532-2772` |
| ReduceScatter / AllGather 反向 | `torchrec/distributed/comm_ops.py:2947-3368` |
| `AllToAllSingle`（同步路径） | `torchrec/distributed/comm_ops.py:3371-3408` |
| collective tag | `torchrec/distributed/_collective_tag.py:72-114` |
| 校验开关 | `torchrec/distributed/collective_utils.py:221-275` |
| 量化 codec registry | `torchrec/distributed/fbgemm_qcomm_codec.py:184-253` |
| Triton pooled recat | `torchrec/distributed/pooled_recat.py:104-154` |

---

## 13. 待验证与未解决问题

1. **【待验证】`FusedKJTListSplitsAwaitable` 的实际收益**：代码路径明确（`embedding_sharding.py:961-1134`），但没有在本环境跑过多模块 pipeline 的通信次数对比。
2. **【待验证】`TORCHREC_KVZCH_SIDE_STREAM_OUTPUT_ENCODE=1` 的正确性边界**：`dist_data.py:2434-2538` 提供了 precompute + mismatch 检测，但 stochastic rounding 场景被显式跳过（`:2503-2506`），实际数值一致性未验证。
3. **【待验证】GRID_SHARD row routing 的 killswitch 默认值**：`distributed_utils.is_grid_shard_plan_row_routing_enabled()` 的默认值未在本文覆盖范围内确认（`grid_sharding.py:189-194`）。若默认关闭，GRID 的 input_dist 会退回 uniform layout。
4. **【待验证】TWRW 多组（`num_twrw_groups > 1`）的生产可用性**：受 killswitch 控制（`twrw_sharding.py:114-118`），且不支持 2D 并行（`:119-124`）。
5. **【待验证】`dynamic_sharding` 是否支持 sharding type 变更**：`update_module_sharding_plan`（`dynamic_sharding.py:788-822`）里有 TODO "Support detecting old sharding type when sharding type is changing"，说明目前只覆盖 ranks 变化。
6. **【设计推断】TW/CW 的"输入复制"语义**：严格说 CW 不是广播，而是"同一 feature 的 ID 被复制到多个持有列块的 rank"。依据是 `_create_input_dist` 用 `sharding.feature_names()` 拼出 `feature_names`（`embeddingbag.py:1823-1827`），CW 下同一 feature 会在每个列块 rank 上各出现一次；随后 `_features_order.append(input_feature_names.index(f))`（`embeddingbag.py:1832-1833`）对重复名取同一输入下标，`features.permute`（`embeddingbag.py:2055-2062`）因此把该 feature 复制多份，使 `sum(splits) == len(keys)` 成立（`dist_data.py:1491`）。这条链路未在运行时验证 splits 的具体数值。
7. **【待验证】2D 并行（`ShardingEnv2D`）下各分片的 rank 重映射一致性**：`remap_rank` 在 TW（`tw_sharding.py:150-156`）、CW（`cw_sharding.py:214-222`）、GRID（`grid_sharding.py:311-316`）、TWRW（`twrw_sharding.py:520-547`）各有一套实现，其中 TWRW 走的是 `get_process_group_ranks(pg).index(planner_rank)`，与其他三者的 `env.remap_rank` 路径不同，是否等价未验证。
8. **【待验证】`POOLED_EMBEDDINGS_REDUCE_SCATTER` 在 FP8/MX4 下回退到 FP16/BF16 的精度影响**（`fbgemm_qcomm_codec.py:226-236`）。
