# torchrec.modules —— 推荐系统建模原语

> 分析基准：`/data/ruiqinchen/torchrec`（版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`）。
> 标签约定：【源码确认】= 直接读源码得到；【运行验证】= 实际执行得到；【设计推断】= 基于代码意图的合理推断；【待验证】= 需要环境/实验才能定论。
> 本文档所有行号均来自对当前工作区文件的实际读取。

---

## 1. 模块定位与设计目标

`torchrec/modules/` 是 TorchRec 的**建模层（modeling layer）**：它提供的是「一个推荐模型长什么样」的 `nn.Module` 定义，而**不负责**任何分布式切分、通信或 kernel 选择。核心设计目标可以归纳为四点：

1. **把「表配置」与「表实现」分离**。`EmbeddingBagConfig` / `EmbeddingConfig` 是纯数据 dataclass，描述一张表的行数、维度、pooling、dtype、初始化方式、feature 归属；`EmbeddingBagCollection` / `EmbeddingCollection` 则把一组 config 变成一个可 forward 的 `nn.Module`。这一分离是 sharder（`torchrec/distributed/`）能够只读 config 就完成 planner 规划的前提。【源码确认】`torchrec/modules/embedding_configs.py:377-488`、`torchrec/modules/embedding_modules.py:129-333`
2. **unsharded 模块是「语义参考实现 + 单元测试基线」，不是性能路径**。源码 docstring 明确写道 "EmbeddingBagCollection is an unsharded module and is not performance optimized. For performance-sensitive scenarios, consider using the sharded version"。【源码确认】`torchrec/modules/embedding_modules.py:133-135`、`torchrec/modules/embedding_modules.py:371-373`
3. **接口（Interface）与实现分离**，让 sharder 只依赖最小契约。`EmbeddingBagCollectionInterface` 只要求 `forward` / `embedding_bag_configs()` / `is_weighted()` 三个方法。【源码确认】`torchrec/modules/embedding_modules.py:84-104`
4. **同一套 config 可以驱动多种后端**：纯 PyTorch（`EmbeddingBagCollection`）、FBGEMM 融合 kernel + optimizer-in-backward（`FusedEmbeddingBagCollection`）、以及分布式 sharded 版本（`ShardedEmbeddingBagCollection`）。【源码确认】`torchrec/modules/fused_embedding_modules.py:279-526`

除 embedding 原语外，本目录还承载：稠密交互模块（`crossnet.py`、`deepfm.py`、`mlp.py`、`activation.py`）、特征预处理（`feature_processor*.py`）、embedding 输出的重组（`regroup.py`）、延迟初始化（`lazy_extension.py`）、负采样用的对象池（`object_pool*.py`、`tensor_pool.py`、`keyed_jagged_tensor_pool.py`），以及一批实验性/平台特性模块（`mc_*`、`hash_mc_*`、`itep_*`、`pec_*`、`debug_*`）。

---

## 2. 目录与文件组织

| 文件 | 行数 | 类别 | 主要入口类 | 说明 |
| --- | --- | --- | --- | --- |
| `__init__.py` | 36 | 导出 | — | 只 re-export 9 个「稳定」子模块，实验模块需显式 import。【源码确认】`torchrec/modules/__init__.py:26-36` |
| `embedding_configs.py` | 494 | 配置 | `BaseEmbeddingConfig` / `EmbeddingBagConfig` / `EmbeddingConfig` | 表配置体系 + DataType/PoolingType 映射 + 虚拟表淘汰策略 |
| `embedding_modules.py` | 679 | 核心 | `EmbeddingBagCollection` / `EmbeddingCollection` | 未分片 EBC/EC、两个 Interface、embedding name 规则 |
| `fused_embedding_modules.py` | 874 | 核心 | `FusedEmbeddingBagCollection` / `FusedEmbeddingCollection` | FBGEMM TBE + optimizer-in-backward |
| `fp_embedding_modules.py` | 186 | 组合 | `FeatureProcessedEmbeddingBagCollection` | FP + EBC 组合包装 |
| `feature_processor.py` | 355 | 特征处理 | `PositionWeightedProcessor`（旧栈） | 基于 `Dict[str, JaggedTensor]` / KJT 的位置加权 |
| `feature_processor_.py` | 292 | 特征处理 | `PositionWeightedModule(Collection)`（新栈） | 单 feature / KJT 粒度的位置加权，支持 TorchScript |
| `regroup.py` | 301 | 输出重组 | `KTRegroupAsDict` / `PermuteMultiEmbedding` | KeyedTensor 按 group 重排，带缓存 |
| `lazy_extension.py` | 258 | 工具 | `LazyModuleExtensionMixin` / `lazy_apply` | 支持 forward kwargs 的 LazyModule |
| `mlp.py` | 193 | 稠密 | `Perceptron` / `MLP` | 通用 MLP |
| `crossnet.py` | 440 | 稠密 | `CrossNet` / `LowRankCrossNet` / `VectorCrossNet` / `LowRankMixtureCrossNet` | DCN v1/v2 家族 |
| `deepfm.py` | 215 | 稠密 | `DeepFM` / `FactorizationMachine` | DeepFM 的 deep 与 FM 两部分 |
| `activation.py` | 59 | 稠密 | `SwishLayerNorm` | `X * Sigmoid(LayerNorm(X))` |
| `embedding_tower.py` | 150 | 组合 | `EmbeddingTower` / `EmbeddingTowerCollection` | embedding + interaction 的「塔」 |
| `utils.py` | 649 | 工具 | `construct_jagged_tensors` 等 | EC 输出构造、INT4 打包、VBE reindex、dedup |
| `object_pool.py` | 36 | 负采样 | `ObjectPool[T]` | 池接口 |
| `tensor_pool.py` | 165 | 负采样 | `TensorPool` | 定长 dense 行池 |
| `keyed_jagged_tensor_pool.py` | 317 | 负采样 | `KeyedJaggedTensorPool` | 变长稀疏（KJT）池 |
| `object_pool_lookups.py` | 755 | 负采样 | `KeyedJaggedTensorPoolLookup` / `TensorPoolLookup` 及 UVM 实现 | 池的存储后端 |
| `sorted_index_select.py` | 624 | 性能 | `sorted_index_select` | Triton 实现的 `index_select` 替代，反向用排序分段归约 |
| `mc_modules.py` | 1514 | 实验特性 | `ManagedCollisionModule` / `ManagedCollisionCollection` / `MCHManagedCollisionModule` | ID 碰撞管理（ZCH/MCH）+ LFU/LRU/DistanceLFU 淘汰 |
| `mc_embedding_modules.py` | 209 | 实验特性 | `ManagedCollisionEmbeddingCollection` / `ManagedCollisionEmbeddingBagCollection` | MC + EBC/EC 组合 |
| `mc_adapter.py` | 266 | 实验特性 | `McEmbeddingCollectionAdapter` / `McEmbeddingBagCollectionAdapter` | 从裸 tables 一键构造 MC-EC/MC-EBC |
| `hash_mc_modules.py` | 1288 | 实验特性 | `HashZchManagedCollisionModule` / `TrainInputMapper` | 多探针 ZCH（MPZCH） |
| `hash_mc_evictions.py` | 255 | 实验特性 | `HashZchEvictionModule` / `HashZchEvictionPolicyName` | MPZCH 的 TTL 淘汰策略 |
| `hash_mc_metrics.py` | 369 | 实验特性 | `ScalarLogger` | MPZCH 指标上报 |
| `itep_modules.py` | 953 | 实验特性 | `GenericITEPModule` / `RowwiseShardedITEPModule` | In-Training Embedding Pruning |
| `itep_embedding_modules.py` | 148 | 实验特性 | `ITEPEmbeddingBagCollection` / `ITEPEmbeddingCollection` | ITEP + EBC/EC 组合 |
| `pec_embedding_modules.py` | 101 | 实验特性 | `PECEmbeddingCollection` | Prioritized Embedding Communication 包装 |
| `debug_embedding_modules.py` | 221 | 调试 | `DebugEmbeddingCollection` / `DebugEmbeddingBagCollection` | 反向 NaN/Inf 检测 |
| `pruning_logger.py` | 49 | 工具 | `PruningLogger` / `PruningLoggerDefault` | ITEP 淘汰日志钩子（默认 noop） |

---

## 3. 核心类与数据结构

### 3.1 配置体系（`embedding_configs.py`）

#### 3.1.1 `PoolingType` 与 `ShardingType`

`PoolingType` 只有三值：`SUM` / `MEAN` / `NONE`。【源码确认】`torchrec/modules/embedding_configs.py:32-45`

`ShardingType` 定义在此文件但**属于 sharding 层**，注释直言 "TODO - duplicated, move elsewhere to remove circular dependencies"——它放在这里是因为 `pooling_type_to_pooling_mode` 需要它。【源码确认】`torchrec/modules/embedding_configs.py:48-67`

#### 3.1.2 DataType 与底层 kernel 的映射

`DataType` 枚举本身定义在 `torchrec/types.py:54-72`（`FP32/FP16/BF16/INT64/INT32/INT8/UINT8/INT4/INT2/NFP8`），`embedding_configs.py` 提供四组映射函数：

| 函数 | 方向 | 用途 | 位置 |
| --- | --- | --- | --- |
| `DATA_TYPE_NUM_BITS` | DataType → bit 数 | 容量估算 | `embedding_configs.py:70-79` |
| `dtype_to_data_type` | `torch.dtype` → DataType | 从已有 tensor 反推配置 | `embedding_configs.py:82-104` |
| `data_type_to_dtype` | DataType → `torch.dtype` | 分配存储；INT4→`torch.quint4x2`，INT2→`torch.quint2x4`，NFP8→`torch.float8_e4m3fn` | `embedding_configs.py:155-177` |
| `data_type_to_sparse_type` | DataType → FBGEMM `SparseType` | 交给 TBE/量化 kernel；`INT8` 与 `UINT8` 都映射到 `SparseType.INT8` | `embedding_configs.py:136-152` |

注意 `data_type_to_sparse_type` **不覆盖 `INT64` / `INT32`**（落到 `raise ValueError`），因为它们不是 embedding 权重 dtype；`dtype_to_data_type` 却能产出 `INT32`/`INT64`（用于索引侧）。【源码确认】`embedding_configs.py:136-152` vs `82-104`

#### 3.1.3 `pooling_type_to_pooling_mode`：RW/TWRW 下的 MEAN 降级

这是配置层最重要的一条「隐藏语义」：

```python
def pooling_type_to_pooling_mode(pooling_type, sharding_type=None) -> PoolingMode:
    if pooling_type.value == PoolingType.SUM.value:
        return PoolingMode.SUM
    elif pooling_type.value == PoolingType.MEAN.value:
        if sharding_type is not None and sharding_type.value in [
            ShardingType.TABLE_ROW_WISE.value,
            ShardingType.ROW_WISE.value,
        ]:
            # Mean pooling is not supported in TBE for TWRW/RW sharding.
            # Pass 'SUM' as a workaround, and apply mean pooling as a callback in EBC.
            return PoolingMode.SUM
        return PoolingMode.MEAN
```

【源码确认】`torchrec/modules/embedding_configs.py:107-124`

即：**行切分（RW/TWRW）时 TBE kernel 不支持 mean pooling，于是 kernel 侧降级成 SUM，再由 EBC 在 Python 层补一次除法**。这直接解释了 sharded EBC 里为什么存在 `_rs_mean_table_names` 这类「需要 mean 回调的表」集合（`torchrec/distributed/embeddingbag.py:778-779`）。【源码确认】+【设计推断】

#### 3.1.4 `BaseEmbeddingConfig` 字段语义与默认值

| 字段 | 类型 | 默认值 | 语义 |
| --- | --- | --- | --- |
| `num_embeddings` | int | 必填 | 表行数（hash size） |
| `embedding_dim` | int | 必填 | 维度 |
| `name` | str | `""` | 表名；同时是 state_dict key 的一段 |
| `data_type` | `DataType` | `FP32` | 权重 dtype |
| `feature_names` | `List[str]` | `[]` | 归属该表的 feature；**空时会被就地改写为 `[name]`** |
| `weight_init_max` / `weight_init_min` | `Optional[float]` | `None` | `None` 时分别为 `±sqrt(1/num_embeddings)` |
| `num_embeddings_post_pruning` | `Optional[int]` | `None` | 推理裁剪后的行数 |
| `init_fn` | `Optional[Callable]` | `None` | `__post_init__` 中兜底为 `uniform_(a=min, b=max)` |
| `need_pos` | bool | `False` | 位置加权表；开启后支持 RW sharding |
| `input_dim` | `Optional[int]` | `None` | 特殊场景的输入维度 |
| `total_num_buckets` | `Optional[int]` | `None` | 全局 bucket 数（模型生命周期内不变），MPZCH 用 |
| `use_virtual_table` | bool | `False` | 虚拟表（ID 空间可达 2^50，行按需物化），需搭配 SSD/DRAM 虚拟表 kernel |
| `virtual_table_eviction_policy` | `Optional[VirtualTableEvictionPolicy]` | `None` | 虚拟表淘汰策略 |
| `enable_embedding_update` | bool | `False` | 是否允许更新 embedding |
| `stash_weights` | bool | `False` | 是否 stash 权重 |
| `grouped_int4_group_size` | int（keyword-only） | `0` | INT4 虚拟表的 group-wise scale 共享维度数；`0` 表示 rowwise INT4 |
| `kv_zch_gpu_bucket_wise` | bool（keyword-only，`repr=False`） | `False` | KV-ZCH 的 GPU bucket 化开关 |

【源码确认】`torchrec/modules/embedding_configs.py:377-454`（字段声明 `408-431`，初始化范围 `433-443`，`__post_init__` `448-454`）

`num_features()` 返回 `len(feature_names)`，被融合模块用来构造 `feature_table_map`。【源码确认】`embedding_configs.py:445-446`；使用点 `fused_embedding_modules.py:142`

**三个具体子类**：
- `EmbeddingTableConfig`（**已标记将废弃**）：在 base 之上加 `pooling` / `is_weighted` / `has_feature_processor` / `embedding_names`，注释说明它存在的唯一原因是 sharding 内部还在用 `has_feature_processor`。【源码确认】`embedding_configs.py:457-465`
- `EmbeddingBagConfig`：只加 `pooling: PoolingType = SUM`。【源码确认】`embedding_configs.py:468-478`
- `EmbeddingConfig`：不加任何字段（EC 是 sequence 输出，无 pooling）。【源码确认】`embedding_configs.py:481-488`

#### 3.1.5 虚拟表淘汰策略家族

`VirtualTableEvictionPolicy` 基类持有 `meta_header_len` / `embedding_dim` / `initialized`；`init_metaheader_config` 用 `16 // data_type_to_dtype(data_type).itemsize` 计算元数据头长度（注释：8 字节 key + 4 字节时间戳 + 4 字节 shared by used and count）。【源码确认】`embedding_configs.py:180-205`

派生策略：`CountBasedEvictionPolicy`（`208-227`）、`FeatureScoreBasedEvictionPolicy`（`230-269`）、`TimestampBasedEvictionPolicy`（`282-316`）、`CountTimestampMixedEvictionPolicy`（`319-346`）、`FeatureL2NormBasedEvictionPolicy`（`349-365`）、`NoEvictionPolicy`（`368-374`）。另有 `FeatureScoreMapping`（`272-279`）。

`TimestampBasedEvictionPolicy.__post_init__` 是唯一带硬校验的：`min_inference_id_num_per_rank > max_inference_id_num_per_rank` 时抛 `ValueError`。【源码确认】`embedding_configs.py:305-316`

#### 3.1.6 `QuantConfig`

`NamedTuple(activation, weight, per_table_weight_dtype=None)`，用于量化推理配置。【源码确认】`embedding_configs.py:491-494`

### 3.2 `EmbeddingBagCollectionInterface` / `EmbeddingCollectionInterface`

```python
class EmbeddingBagCollectionInterface(abc.ABC, nn.Module):
    @abc.abstractmethod
    def forward(self, features: KeyedJaggedTensor) -> KeyedTensor: ...
    @abc.abstractmethod
    def embedding_bag_configs(self) -> List[EmbeddingBagConfig]: ...
    @abc.abstractmethod
    def is_weighted(self) -> bool: ...
```

【源码确认】`torchrec/modules/embedding_modules.py:84-104`

```python
class EmbeddingCollectionInterface(abc.ABC, nn.Module):
    @abc.abstractmethod
    def forward(self, features: KeyedJaggedTensor) -> Dict[str, JaggedTensor]: ...
    @abc.abstractmethod
    def embedding_configs(self) -> List[EmbeddingConfig]: ...
    @abc.abstractmethod
    def need_indices(self) -> bool: ...
    @abc.abstractmethod
    def embedding_dim(self) -> int: ...
    @abc.abstractmethod
    def embedding_names_by_table(self) -> List[List[str]]: ...
```

【源码确认】`torchrec/modules/embedding_modules.py:336-364`

**抽象边界的关键点**：
- 两个接口**都继承 `nn.Module`**，因此 sharder 可以对任意实现做 `named_parameters()` / `state_dict()` 遍历。
- 接口**不含 `shardings()`**。`shardings` 是 sharded 侧的 `ModuleShardingMixIn` 属性（`torchrec/distributed/embedding_types.py:438-445`），以及量化路径上的方法（`torchrec/distributed/quant_embeddingbag.py:385`）。文档/常见描述里把 `shardings()` 归给 unsharded 接口是**不准确的**。【源码确认】
- EC 接口比 EBC 多出 `embedding_dim()` / `embedding_names_by_table()` / `need_indices()`，因为 EC 输出是 per-feature 的 `JaggedTensor`，sharder 需要知道维度是否一致、输出 key 如何拼装。

**sharder 为什么依赖这些接口**：
1. `create_sharding_infos_by_sharding_device_group(module: EmbeddingBagCollectionInterface, ...)` 直接调 `module.embedding_bag_configs()` 遍历表，并从 `module.named_parameters()` / `module.state_dict()` 里按 `prefix + table_name + ".weight"` 取参数张量。【源码确认】`torchrec/distributed/embeddingbag.py:269-334`（尤其 `281`、`295-297`、`318-323`）
2. `ShardedEmbeddingBagCollection.__init__(module: EmbeddingBagCollectionInterface, ...)` 在构造时读 `module.embedding_bag_configs()` 与 `should_skip_data_parallel_grad_sync(module)`。【源码确认】`torchrec/distributed/embeddingbag.py:740-784`（`764-766`、`773-775`）
3. planner 通过 `isinstance(child_module, EmbeddingBagCollectionInterface)` 读 `is_weighted()` 来标记 `ShardingOption.is_weighted`。【源码确认】`torchrec/distributed/planner/types.py:1445-1448`
4. planner 用 `isinstance(module, EmbeddingCollectionInterface)` 判断输出是否 pooled（`module_pooled`）。【源码确认】`torchrec/distributed/planner/types.py:1510-1526`
5. 量化侧 `QuantEmbeddingBagCollection` 也以 `EmbeddingBagCollectionInterface` 为入参。【源码确认】`torchrec/distributed/quant_embeddingbag.py:186`、`443`

**结论**：接口存在的意义是「只要你能给出表配置 + 一个 nn.Module 参数树，sharder 就能把你切了」，从而允许 `FusedEmbeddingBagCollection`、自定义 EBC 实现等替换默认实现。

### 3.3 `EmbeddingBagCollection` 内部实现

#### 3.3.1 构造：表 → `nn.ModuleDict` + 命名规则

```python
self._is_weighted = is_weighted
self.embedding_bags: nn.ModuleDict = nn.ModuleDict()
self._embedding_bag_configs = tables
self._lengths_per_embedding: List[int] = []

table_names = set()
for embedding_config in tables:
    if embedding_config.name in table_names:
        raise ValueError(f"Duplicate table name {embedding_config.name}")
    table_names.add(embedding_config.name)
    dtype = (
        torch.float32
        if embedding_config.data_type == DataType.FP32
        else torch.float16
    )
    self.embedding_bags[embedding_config.name] = nn.EmbeddingBag(
        num_embeddings=embedding_config.num_embeddings,
        embedding_dim=embedding_config.embedding_dim,
        mode=pooling_type_to_str(embedding_config.pooling),
        device=device,
        include_last_offset=True,
        dtype=dtype,
    )
```

【源码确认】`torchrec/modules/embedding_modules.py:205-254`

要点：
- **表名唯一性**由构造期 `ValueError` 保证。【源码确认】`embedding_modules.py:218-222`
- **dtype 降级**：未分片 EBC 只区分 `FP32` 与「其他」——`BF16`/`INT8`/`INT4` 等一律落成 `torch.float16`。这意味着 unsharded EBC 是**量化/低精度无关**的参考实现，真实低精度只在 sharded kernel 中生效。【源码确认】`embedding_modules.py:223-227`
- **`include_last_offset=True`**：PyTorch `EmbeddingBag` 的 offsets 是「每个 bag 的起始位置 + 末尾哨兵」，因此 forward 里可以直接喂 `f.offsets()`。【源码确认】`embedding_modules.py:233`；使用点 `embedding_modules.py:284`
- **每张表一个 `nn.EmbeddingBag`**，多 feature 共享同一张表时会对同一 module 多次调用。
- **device 推断**：第一张表建好后，若 `device is None` 则取该表 weight 的 device（便于 meta device 构造）。【源码确认】`embedding_modules.py:236-238`
- **空 `feature_names` 就地补成 `[name]`**（注意这会 mutate 传入的 config 对象）。【源码确认】`embedding_modules.py:240-241`
- `_lengths_per_embedding` 按「表序 × feature 序」展开，每个 feature 记 `embedding_dim`，这就是输出 `KeyedTensor.length_per_key`。【源码确认】`embedding_modules.py:242-244`

#### 3.3.2 embedding name 规则：共享 feature 加 `@table` 后缀

```python
def get_embedding_names_by_table(tables) -> List[List[str]]:
    shared_feature: Dict[str, bool] = {}
    for embedding_config in tables:
        for feature_name in embedding_config.feature_names:
            if feature_name not in shared_feature:
                shared_feature[feature_name] = False
            else:
                shared_feature[feature_name] = True
    ...
            if shared_feature[feature_name]:
                embedding_names.append(feature_name + "@" + embedding_config.name)
            else:
                embedding_names.append(feature_name)
```

【源码确认】`torchrec/modules/embedding_modules.py:107-126`

这是 **EBC/EC/Fused/sharded 全链路共用**的命名约定：一个 feature 被多张表消费时，输出 key 变成 `feature@table_name` 以避免 `KeyedTensor` 出现重复 key。sharded 侧在 `create_sharding_infos_by_sharding_device_group` 里独立复刻了同一逻辑（`torchrec/distributed/embeddingbag.py:280-288`、`311-317`）。【源码确认】

#### 3.3.3 forward：按 feature 分发 + pooling + KeyedTensor 构造

```python
def forward(self, features: KeyedJaggedTensor) -> KeyedTensor:
    flat_feature_names: List[str] = []
    features = maybe_td_to_kjt(features, None)
    for names in self._feature_names:
        flat_feature_names.extend(names)
    inverse_indices = reorder_inverse_indices(
        inverse_indices=features.inverse_indices_or_none(),
        feature_names=flat_feature_names,
    )
    pooled_embeddings: List[torch.Tensor] = []
    feature_dict = features.to_dict()
    for i, embedding_bag in enumerate(self.embedding_bags.values()):
        for feature_name in self._feature_names[i]:
            f = feature_dict[feature_name]
            res = embedding_bag(
                input=f.values(),
                offsets=f.offsets(),
                per_sample_weights=f.weights() if self._is_weighted else None,
            ).float()
            pooled_embeddings.append(res)
    return KeyedTensor(
        keys=self._embedding_names,
        values=process_pooled_embeddings(
            pooled_embeddings=pooled_embeddings,
            inverse_indices=inverse_indices,
        ),
        length_per_key=self._lengths_per_embedding,
    )
```

【源码确认】`torchrec/modules/embedding_modules.py:256-295`

关键实现细节：
- **`maybe_td_to_kjt(features, None)`**：forward 直接接受 `TensorDict`；TorchScript 下断言已是 KJT。【源码确认】`torchrec/sparse/tensor_dict.py:17-35`
- **双层循环顺序 = 输出顺序**：外层按表序（`self.embedding_bags.values()` 与 `self._feature_names` 同序），内层按该表的 `feature_names`。`KeyedTensor` 的 `keys` / `length_per_key` 与 `pooled_embeddings` 列表严格同序。【源码确认】`embedding_modules.py:279-287` + `248-253`
- **`is_weighted`**：仅决定是否把 `f.weights()` 作为 `per_sample_weights` 传入 `nn.EmbeddingBag`。加权 pooling（`per_sample_weights`）与 `mode` 正交。【源码确认】`embedding_modules.py:285`
- **`.float()`**：无论表 dtype 是 fp32 还是 fp16，输出统一升到 fp32。这保证了下游 dense 模块的 dtype 稳定。【源码确认】`embedding_modules.py:286`
- **`reorder_inverse_indices`**：KJT 若带 `inverse_indices`（VBE / 训练-推理 batch 对齐场景），要按 `flat_feature_names` 重排索引，并且用 `name.split("@")[0]` 兼容带后缀的输出名。【源码确认】`embedding_modules.py:57-69`
- **`process_pooled_embeddings`**：若 `inverse_indices` 非空，用 `torch.ops.fbgemm.group_index_select_dim0` 做 per-key 的 batch 展开；最后 `torch.cat(..., dim=1)` 拼成 `[B, sum(D)]`。【源码确认】`embedding_modules.py:72-81`
- 这两个函数都带 `@torch.fx.wrap`，保证 FX trace 时被视为不透明算子（避免 Python list 逻辑进入图）。【源码确认】`embedding_modules.py:57`、`72`

#### 3.3.4 state_dict 命名约定

`EmbeddingBagCollection` 的参数树是 `self.embedding_bags = nn.ModuleDict{name: nn.EmbeddingBag}`，因此 state_dict key 为：

```
embedding_bags.<table_name>.weight
```

`EmbeddingCollection` 对应：

```
embeddings.<table_name>.weight
```

【源码确认】结构来自 `embedding_modules.py:214`、`228-235`（EBC）与 `embedding_modules.py:452`、`486-491`（EC）；命名约定被 sharded 侧以 `param_name = prefix + table_name + ".weight"` 复现（`torchrec/distributed/embeddingbag.py:318-323`）。【源码确认】

#### 3.3.5 `reset_parameters` 与 meta device

```python
def reset_parameters(self) -> None:
    if (isinstance(self.device, torch.device) and self.device.type == "meta") or (
        isinstance(self.device, str) and self.device == "meta"
    ):
        return
    for table_config in self._embedding_bag_configs:
        assert table_config.init_fn is not None
        param = self.embedding_bags[f"{table_config.name}"].weight
        table_config.init_fn(param)
```

【源码确认】`torchrec/modules/embedding_modules.py:319-333`

- **meta device 上跳过初始化**：这是 DMP/planner 能在 meta 上「空跑」模型的关键。
- EBC 在 `__init__` 末尾调用 `reset_parameters()`（`embedding_modules.py:254`）；**EC 不在 `__init__` 里调**，而是在建表循环内直接 `config.init_fn(...)`（`embedding_modules.py:492-495`）。两者在 `meta` 下的行为因此不同：EC 的循环内 init 也会在 meta tensor 上执行（`nn.init.uniform_` 对 meta tensor 是 no-op，不报错），而 `reset_parameters()` 被显式短路。【源码确认】+【设计推断】

#### 3.3.6 DATA_PARALLEL 梯度同步豁免标记

```python
MODULE_ATTR_DATA_PARALLEL_SKIP_GRAD_SYNC: str = "_torchrec_data_parallel_skip_grad_sync"

def mark_data_parallel_skip_grad_sync(module: nn.Module) -> None:
    if hasattr(module, "_lookups"):
        logger.warning(...)
    setattr(module, MODULE_ATTR_DATA_PARALLEL_SKIP_GRAD_SYNC, True)
```

【源码确认】`torchrec/modules/embedding_modules.py:29-54`

这是一个「带外标记」，用于让只做 forward 的未分片 EBC/EC 在被 DATA_PARALLEL 包装后跳过 DDP 梯度归约。判断依据是 `hasattr(module, "_lookups")`——sharded 模块会设置 `_lookups`，所以**必须在 sharding 之前打标**，之后打标无效（有 warning）。读取方在 `ShardedEmbeddingBagCollection.__init__`：`should_skip_data_parallel_grad_sync(module)`。【源码确认】`torchrec/distributed/embeddingbag.py:763-766`

### 3.4 `EmbeddingCollection` 内部实现

#### 3.4.1 构造约束：所有表必须同维度

```python
self._embedding_dim = (
    config.embedding_dim if self._embedding_dim < 0 else self._embedding_dim
)
if self._embedding_dim != config.embedding_dim:
    raise ValueError(
        "All tables in a EmbeddingCollection are required to have same embedding dimension."
        + f" Violating case: {config.name}'s embedding_dim {config.embedding_dim} !="
        + f" {self._embedding_dim}"
    )
```

【源码确认】`torchrec/modules/embedding_modules.py:474-482`

这是 EC 与 EBC 的**核心差异**：EC 输出是 per-feature 的 `JaggedTensor`（不做 pooling），若各表维度不同，下游 sequence 建模（序列拼接、attention）无法统一处理；EBC 输出是按 key 切片的大 `KeyedTensor`，维度可以各不相同。【源码确认】+【设计推断】

`FusedEmbeddingCollection` 复刻了同样的校验。【源码确认】`fused_embedding_modules.py:651-658`

#### 3.4.2 forward：逐 feature lookup，不 pooling

```python
features = maybe_td_to_kjt(features, None)
feature_embeddings: Dict[str, JaggedTensor] = {}
jt_dict: Dict[str, JaggedTensor] = features.to_dict()
for i, emb_module in enumerate(self.embeddings.values()):
    feature_names = self._feature_names[i]
    embedding_names = self._embedding_names_by_table[i]
    for j, embedding_name in enumerate(embedding_names):
        feature_name = feature_names[j]
        f = jt_dict[feature_name]
        lookup = emb_module(input=f.values()).float()
        feature_embeddings[embedding_name] = JaggedTensor(
            values=lookup,
            lengths=f.lengths(),
            weights=f.values() if self._need_indices else None,
        )
return feature_embeddings
```

【源码确认】`torchrec/modules/embedding_modules.py:505-537`

- 输出 key 用 `embedding_names`（可能带 `@table`），取值用 `feature_names`——**两者下标对齐**是正确性的前提。【源码确认】`embedding_modules.py:500-503`、`524-528`
- `need_indices=True` 时把原始 **id 值**塞进 `JaggedTensor.weights`（一个「借位」约定，用于把 KJT 的 positional indices 透传给下游）。【源码确认】`embedding_modules.py:535`；`FusedEmbeddingCollection` 里同一 hack 有注释说明。【源码确认】`fused_embedding_modules.py:764-765`
- 同样 `.float()` 统一输出 dtype。【源码确认】`embedding_modules.py:531`

#### 3.4.3 EC 的一批「反向 reorder 优化开关」

EC 构造期接受 `use_gather_select`、`use_gather_select_per_sharding`、`use_index_dedup`，并暴露一组运行时 setter：

| 方法 | 作用 | 位置 |
| --- | --- | --- |
| `use_gather_select()` | 反向用 `torch.gather` 而非 `index_select` | `embedding_modules.py:592-597` |
| `use_gather_select_per_sharding()` | 按 sharding type 覆盖上面的开关 | `embedding_modules.py:599-606` |
| `use_index_dedup(default=False)` | 解析 per-module 去重设置；`None` 表示继承 sharder/全局默认 | `embedding_modules.py:608-610` |
| `use_sorted_select()` / `set_use_sorted_select(...)` | 走排序分段归约反向（AMD 上比 `index_add` 更快更准），默认关 | `embedding_modules.py:612-655` |
| `sorted_select_direct_rows()` / `sorted_select_batch_segment_rows()` | sorted select 的两个子开关（gfx950 等） | `embedding_modules.py:621-627` |
| `use_lean_gather_backward()` / `set_use_lean_gather_backward(...)` | gather 反向只保存 index+shape，释放 pre-reorder embeddings | `embedding_modules.py:657-679` |

【源码确认】以上全部。这些开关**在 unsharded EC 的 forward 里完全不被读取**——它们只被 sharded 路径（`torchrec/modules/utils.py:307-407` 的 `construct_jagged_tensors`）消费，属于「写在未分片模块上、给分片后读取」的配置载体。【源码确认】

### 3.5 `FusedEmbeddingBagCollection` / `FusedEmbeddingCollection`

#### 3.5.1 与普通 EBC 的四点本质差异

| 维度 | `EmbeddingBagCollection` | `FusedEmbeddingBagCollection` |
| --- | --- | --- |
| 底层 kernel | 每表一个 `nn.EmbeddingBag` | 按 `(PoolingType, DataType)` 分组，每组一个 FBGEMM `SplitTableBatchedEmbeddingBagsCodegen`（TBE）【源码确认】`fused_embedding_modules.py:398-423` |
| 优化器 | 外部 `torch.optim`（dense 式） | **optimizer-in-backward**：优化器注册进模块，backward 时由 TBE 内部更新；模块实现 `FusedOptimizerModule.fused_optimizer()`【源码确认】`fused_embedding_modules.py:44-100`、`279-281`、`524-526` |
| 参数量 | 每表一个 `nn.Parameter` | TBE 内部是**一整块** `weights`；对外通过 `embedding_bags` ModuleDict 映射成 per-table `weight` 以保持 state_dict 一致【源码确认】`fused_embedding_modules.py:436-452` |
| 支持 device | cpu / cuda / meta | EBC 支持 cpu/cuda/meta；**EC 仅 cuda/meta**（有 assert 与 TODO）【源码确认】`fused_embedding_modules.py:622-625` |

#### 3.5.2 `EmbeddingFusedOptimizer`：把 TBE 内部状态伪装成 `torch.optim`

```python
split_embedding_weights = emb_module.split_embedding_weights()
split_optimizer_states = emb_module.split_optimizer_states()
for embedding_weight, optimizer_states, table in zip(...):
    weight = embedding_weight
    state[weight] = {}
    param_group["params"].append(weight)
    param_key = table.name + ".weight"
    params[param_key] = weight
    if len(optimizer_states) >= 1:
        state[weight][f"{param_key}.momentum_1"] = optimizer_states[0]
    if len(optimizer_states) >= 2:
        state[weight][f"{param_key}.momentum_2"] = optimizer_states[1]
super().__init__(params, state, [param_group])
```

【源码确认】`torchrec/modules/fused_embedding_modules.py:70-92`

`zero_grad` / `step` 都只是把 `param_groups[0]["lr"]` 回写到 TBE（`set_learning_rate`）——真正更新发生在 backward 的 TBE kernel 里。【源码确认】`fused_embedding_modules.py:94-100`

#### 3.5.3 `_BatchedFusedEmbeddingLookups`：TBE 的薄封装

- 收集每表的 `num_embeddings` / `embedding_dim` / init 范围，并构造 `feature_table_map`（每个 feature 一个表索引）。【源码确认】`fused_embedding_modules.py:136-142`
- `ComputeDevice` 由 `device.type == "cuda"` 决定，否则 CPU。【源码确认】`fused_embedding_modules.py:144-146`
- 用 `pooling_type_to_pooling_mode(pooling)`（**未传 sharding_type**，因此 MEAN 走真 MEAN）。【源码确认】`fused_embedding_modules.py:159`
- `forward` 直接转调 `self._emb_module(indices, offsets, per_sample_weights)`。【源码确认】`fused_embedding_modules.py:172-191`
- `_init_parameters` 断言 `param.shape == (rows, emb_dim)` 后做 `uniform_(min, max)`。【源码确认】`fused_embedding_modules.py:193-208`
- 覆写 `parameters()` 只 yield TBE 的整块 `weights`；`named_parameters()` / `named_buffers()` 按表名产出 `table.name` / `table.name.weight`（并断言 `remove_duplicate=True`）。【源码确认】`fused_embedding_modules.py:217-249`
- `flush()` 转发 TBE 的 flush（SSD/UVM 场景）。【源码确认】`fused_embedding_modules.py:251-252`

#### 3.5.4 优化器类型映射

`convert_optimizer_type_and_kwargs` 把 `torch.optim` 类型映射到 FBGEMM `EmbOptimType`，并把 `lr` 改名为 `learning_rate`；不支持的类型返回 `None`（上层抛 `ValueError`）。【源码确认】`fused_embedding_modules.py:255-276`；异常点 `361-367`、`600-606`

| torch.optim | EmbOptimType |
| --- | --- |
| `SGD` | `EXACT_SGD` |
| `Adagrad` | `EXACT_ADAGRAD` |
| `torchrec.optim.RowWiseAdagrad` | `EXACT_ROWWISE_ADAGRAD` |
| `Adam` | `ADAM` |

#### 3.5.5 FusedEBC forward：跨表 concat indices 后一次 kernel

```python
for emb_op, (_key, tables) in zip(self._emb_modules, self._key_to_tables.items()):
    indicies, lengths, offsets, weights = [], [], [], []
    for table in tables:
        for feature in table.feature_names:
            f = feature_dict[feature]
            indicies.append(f.values())
            lengths.append(f.lengths())
            if self._is_weighted:
                weights.append(f.weights())
    indicies = torch.cat(indicies)
    lengths = torch.cat(lengths)
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    if self._is_weighted:
        weights = torch.cat(weights)
    embeddings.append(emb_op(indicies.int(), offsets.int(),
                             weights if self._is_weighted else None))
embeddings = torch.cat(embeddings, dim=1)
```

【源码确认】`torchrec/modules/fused_embedding_modules.py:454-503`

与普通 EBC 的关键差别：**先把同组所有表的所有 feature 的 indices/lengths 拼成一条长序列，再用 `asynchronous_complete_cumsum` 现算 offsets，一次 kernel 调用完成整组 pooling**。这正是 TBE 的性能来源（一次 kernel launch vs N 次 `nn.EmbeddingBag`）。注意这里显式 `.int()`（TBE 要求 int32）。【源码确认】

FusedEC 的 forward 同样先 concat 再 lookup，然后用 `torch.split(lookups, splits)` 切回 per-feature，并按 `self._shared_features` 决定是否加 `@table` 后缀。【源码确认】`fused_embedding_modules.py:711-768`

#### 3.5.6 `fuse_embedding_optimizer`：模型子树整体替换

递归把 `EmbeddingBagCollection` / `EmbeddingCollection` 替换为对应的 Fused 版本（顶层模块也检查）。**注意它不迁移权重**——新模块按 config 重新初始化。【源码确认】`torchrec/modules/fused_embedding_modules.py:796-874`

---

## 4. 核心函数与关键实现

### 4.1 `construct_jagged_tensors`（`utils.py`）——sharded EC 的输出构造

这是 EC 侧最重要的公共函数（sharded 路径调用），负责把「一整块 lookup 结果」变回 `Dict[str, JaggedTensor]`：

```python
if reverse_indices is not None:
    if use_sorted_select and (
        not use_gather_select
        or reverse_indices.numel() > 2 * embeddings.size(0)
    ):
        from torchrec.modules.sorted_index_select import sorted_index_select
        direct_rows = (
            sorted_select_direct_rows
            and torch.version.hip is not None
            and reverse_indices.numel() > 2 * embeddings.size(0)
        )
        embeddings = sorted_index_select(
            embeddings, reverse_indices,
            direct_rows=direct_rows, atomic_free=direct_rows,
            batch_segment_rows=sorted_select_batch_segment_rows,
        )
    elif use_gather_select:
        expanded_indices = reverse_indices.unsqueeze(1).expand(-1, embeddings.size(-1))
        if use_lean_gather_backward:
            embeddings = _GatherRowsSaveShape.apply(embeddings, expanded_indices)
        else:
            embeddings = torch.gather(embeddings, 0, expanded_indices)
    else:
        embeddings = torch.index_select(embeddings, 0, reverse_indices)
```

【源码确认】`torchrec/modules/utils.py:331-365`

后续步骤：
- VBE 场景走 `_vbe_reindex`（`utils.py:367-370`），否则 `lengths.view(-1, stride)` + `length_per_key()`（`utils.py:371-374`）。
- `torch.unbind(lengths, dim=0)` 得到 per-feature lengths，`torch.split(embeddings, length_per_key, dim=0)` 得到 per-feature values（`utils.py:376-382`）。
- **重名 key（column-wise sharding 的多个 shard）会被 `key_indices` 聚合**，`torch.cat(..., dim=1)` 沿列拼回一个完整维度，并用 `_permute_indices` 修正列顺序（`utils.py:383-406`）。【源码确认】

`construct_packed_jagged_tensors` 是「不物化去重展开」的变体：显式拒绝重名（CW sharding）与缺失 `reverse_indices`。【源码确认】`torchrec/modules/utils.py:410-459`（校验 `426-431`）

`construct_jagged_tensors_inference` 是推理路径（`remove_padding` 支持）。【源码确认】`torchrec/modules/utils.py:482-529`

### 4.2 `_GatherRowsSaveShape`（`utils.py`）

自定义 autograd Function：`forward` 只 `save_for_backward(index)` + 记 `src.shape`，backward 用 `grad.new_zeros(ctx.src_shape).scatter_add_(0, index, grad)`。作用是让 aten gather 反向不必保存整个源张量，从而允许 forward 后释放 pre-reorder embeddings。【源码确认】`torchrec/modules/utils.py:285-304`

### 4.3 `_maybe_quint4x2_to_int8`（`utils.py`）

INT4 打包权重在 `torch.split/cat`、H2D copy、dequant kernel 里都不能直接用，因此重解释为 `uint8`：

```python
if embedding.dtype == torch.quint4x2:
    assert embedding.dim() == 2, (...)
    return embedding.int_repr().reshape(
        [embedding.shape[0], int((embedding.shape[1] + 1) // 2)]
    )
return embedding
```

docstring 明确：OSS 版用 `int_repr()`（拷贝 packed bytes），Meta 内部版是 zero-copy；**函数名是 load-bearing 的**，下游 fx graph pass 按名字识别该 op 以启用 on-device INT4 dequant。【源码确认】`torchrec/modules/utils.py:26-61`

### 4.4 `KTRegroupAsDict` / `PermuteMultiEmbedding`（`regroup.py`）

`KTRegroupAsDict` 是 `KeyedTensor.regroup_as_dict()` 的模块化版本，**核心价值是缓存 regroup 计划**（第一 batch 之后不再重算）。【源码确认】`torchrec/modules/regroup.py:139-277`

初始化分两条路径，由 `module_init` 决定（`regroup.py:285-301`）：
- `key_dim == 1`（最常见，pooled embedding）：走 `_init_fbgemm_regroup`，用 `_desugar_keyed_tensors` + `_kt_regroup_arguments` 一次性算出 `permutes / in_shapes / out_shapes / out_lengths` 四元组，交给 `PermuteMultiEmbedding` 常驻为 buffer，之后每步只调一个 `torch.ops.fbgemm.permute_multi_embedding`。【源码确认】`regroup.py:199-214`、`92-119`
- `key_dim != 1`（sequence embedding）：走 `_init_regroup`，构造 `_idx_key_pairs` 与 `_splits`，forward 时 `to_dict()` → `torch.cat` → `torch.split`。【源码确认】`regroup.py:216-241`、`267-274`

`module_init` 的三条断言是重要的边界条件：非空列表、所有 KT 同 device、所有 KT 同 `key_dim`。【源码确认】`regroup.py:288-294`

`_init_regroup` 里还有一条**重复 key 检测**：`Duplicate key {key} found in KeyedTensors, undefined behavior` → `RuntimeError`。【源码确认】`regroup.py:222-227`

`_kt_regroup_arguments`（`torchrec/sparse/jagged_tensor.py:404-485`）是 regroup 算法的核心：
- 先建 `key_map: key -> (tensor_idx, key_idx)`（`413-418`）。
- 每个输出 group 内，按 key 顺序累加 `output_start`，并记录 `[input_tensor_idx, output_tensor_idx, input_start, output_start, length, jump]` 六元组（`430-471`）。
- **jump 机制**：当同一个 key 在多个 group 中重复出现时，用 `last_seen` 记录上一次出现的位置，写入「跳转到下一次」的指令（正数=跳转起点，负数=已在跳转链中），从而让 FBGEMM kernel 能一次扫描完成重排，而不是为每次出现都发一次 copy（`444-459`）。这就是「避免重复计算」的具体体现——**同一 key 的数据在 kernel 里只搬一次，其余靠 jump 指针引用**。【源码确认】+【设计推断】

`KTRegroupAsDict` 实现 `CacheMixin`，`clear_cache()` 复位 `_is_inited`；sharding 后由 `reset_module_states_post_sharding` 统一清理（注释点名 "necessary for KTRegroupAsDict correctness"）。【源码确认】`regroup.py:276-277`、`torchrec/modules/utils.py:578-592`

`PermuteMultiEmbedding` 的 `multi_device=True` 时，每次 forward 把三个 buffer `to(values[0].device, non_blocking=True)`，应对模型加载时 buffer 与输入 device 不一致。【源码确认】`regroup.py:100-108`

### 4.5 Feature Processor：如何处理 KJT

TorchRec 里存在**两代** feature processor 实现，命名高度相似但语义不同，需要严格区分：

#### 4.5.1 新栈（`feature_processor_.py`）——推荐使用

- `FeatureProcessor`（抽象基类）：`forward(JaggedTensor) -> JaggedTensor`，单 feature 粒度。【源码确认】`feature_processor_.py:30-58`
- `PositionWeightedModule(FeatureProcessor)`：持有单个 `position_weight` 参数（长度 = `max_feature_length`），初始全 1.0。【源码确认】`feature_processor_.py:61-85`
  - forward 用 `torch.ops.fbgemm.offsets_range(offsets.long(), numel(values))` 生成 bag 内位置序号 `seq`，再 `torch.gather(position_weight, 0, seq)` 得到 per-id 权重，写回 `JaggedTensor.weights`。【源码确认】`feature_processor_.py:87-115`
  - `pre_process_input(features)`：把 `seq` 预先写进 `features.weights()` 并置 `_pre_processed=True`；之后 forward 直接读 weights 当位置用——这是给「上游已算好位置」的场景省一次 kernel。【源码确认】`feature_processor_.py:98-100`、`117-129`
- `FeatureProcessorsCollection`（抽象）：`forward(KJT) -> KJT`。【源码确认】`feature_processor_.py:132-160`
- `PositionWeightedModuleCollection`：持有 `nn.ParameterDict` + 一个**普通 python dict** `position_weights_dict`（注释：ParameterDict 不能 TorchScript 化）。【源码确认】`feature_processor_.py:198-227`
  - forward 通过 `get_weights_list`（`@torch.fx.wrap`）对每个 key：命中则 `gather`，否则填 `torch.ones`；最后构造新 KJT，**保留 `lengths/offsets/stride/length_per_key/stride_per_key_per_rank`**。【源码确认】`feature_processor_.py:163-188`、`229-258`
  - `position_weights_dict` 不跟随 `.to(device)`，因此 `get_weights_list` 里显式 `.to(seq.device)`（长注释说明 GPU preproc + PT2 export 下的 `FakeTensorDeviceMismatchError`）。【源码确认】`feature_processor_.py:173-183`
  - 为保持两者同步，覆写了 `copy()` / `_apply()` / `load_state_dict()` 三个钩子重新对齐 dict。【源码确认】`feature_processor_.py:260-285`

#### 4.5.2 旧栈（`feature_processor.py`）——标注 "Will be deprecated soon"

- `BaseFeatureProcessor`：`forward(Dict[str, JaggedTensor]) -> Dict[str, JaggedTensor]`。【源码确认】`feature_processor.py:30-40`
- `PositionWeightedModule(BaseFeatureProcessor)`：多 feature 的 ParameterDict 版本，`forward` 末尾用 `position_weighted_module_update_features` 把加权结果 update 回入参 dict（**原地修改入参**）。【源码确认】`feature_processor.py:61-119`
- `BaseGroupedFeatureProcessor` / `PositionWeightedProcessor`：KJT 粒度，forward 有三条分支（`feature_processor.py:188-333`）：
  1. **FX tracing**：直接 `to_dict()` 后按 key gather，`from_lengths_sync` 重建 KJT（`203-229`）。
  2. **只有 fp feature（sharded pipelining）**：保留原 KJT 的全部元信息（`keys/values/lengths/offsets/stride/length_per_key/offset_per_key/index_per_key/stride_per_key_per_rank`），只替换 `weights`（`264-291`）。
  3. **fp 与普通 feature 混合（unsharded / 非 pipelining）**：**过滤掉非 fp feature**，重建一个只含 fp feature 的 KJT（`292-329`）。
  4. 完全没有 fp feature：原样返回（`331-333`）。
  - 关键技巧：**RW sharding 时 `weights` 已携带位置信息**，所以 `cat_seq = weights.long()` 而不是重新算 offsets_range（`244-250`）。【源码确认】
  - 覆写 `named_buffers()` 为空、`state_dict()` 手工产出 `position_weights.<key>`。【源码确认】`feature_processor.py:335-355`
- 构造期有个可疑实现：`for length in ...: if length <= 0: raise` —— **裸 `raise` 在无活跃异常时会抛 `RuntimeError: No active exception to reraise`**，报错信息毫无意义。【源码确认】`feature_processor.py:179-181`（`feature_processor_.py:204-206` 有同样问题）。这是明确的代码缺陷，列入第 12 节。

#### 4.5.3 FP + EBC 组合（`fp_embedding_modules.py`）

`FeatureProcessedEmbeddingBagCollection` 强制断言 `embedding_bag_collection.is_weighted()`（FP 产出 weights，EBC 必须吃加权 KJT）。【源码确认】`fp_embedding_modules.py:129-131`

`split()` 把它拆成 `(FeatureProcessorsCollection, EmbeddingBagCollection)`，供 sharded 路径分别处理（sharded 侧正是按 `_feature_processor` / `_embedding_bag_collection` 两个子模块处理的，见 `torchrec/distributed/planner/types.py:1435-1444`）。【源码确认】`fp_embedding_modules.py:138-148`

### 4.6 `LazyModuleExtensionMixin` / `lazy_apply`（`lazy_extension.py`）

#### 4.6.1 解决什么问题

PyTorch 原生 `LazyModuleMixin` 的 `_infer_parameters` / `_call_impl` **不支持给 forward 传关键字参数**。TorchRec 的模块普遍用 kwargs（例如 `features=`、`weighted_features=`），所以需要一个临时扩展。docstring 明确：长期计划是上游到 pytorch（issue #59923）。【源码确认】`lazy_extension.py:100-115`

#### 4.6.2 `_infer_parameters`：透传 kwargs 做延迟初始化

```python
def _infer_parameters(self: _LazyExtensionProtocol, module, args, kwargs) -> None:
    kwargs = kwargs if kwargs else {}
    module.initialize_parameters(*args, **kwargs)
    if module.has_uninitialized_params():
        raise RuntimeError(f'module {self._get_name()} has not been fully initialized')
    module._initialize_hook.remove()
    module._load_hook.remove()
    delattr(module, '_initialize_hook')
    delattr(module, '_load_hook')
    if module.cls_to_become is not None:
        module.__class__ = module.cls_to_become
```

【源码确认】`lazy_extension.py:162-185`

`initialize_parameters` 的入参就是第一次 forward 的实参，因此**「延迟初始化」= 用第一个真实 batch 的形状（含 kwargs）来物化参数**。测试文件里有专门的 source-parity 断言（`torchrec/modules/tests/test_lazy_extension.py:52-70`），确保这段代码与上游 `LazyModuleMixin._infer_parameters` 除 kwargs 支持外保持一致。【源码确认】

#### 4.6.3 `_call_impl`：支持 kwargs 的 forward hook 协议

重写了 `nn.Module._call_impl`，两点差异：
- 无 hook 时直接 `forward_call(*input, **kwargs)`（`lazy_extension.py:188-196`）。
- forward pre-hook 支持 3 参签名 `hook(self, input, kwargs)`，从而能把 kwargs 也交给 hook（`lazy_extension.py:204-216`）。【源码确认】

#### 4.6.4 `lazy_apply`：把初始化函数推迟到首次 forward 之后

```python
def lazy_apply(module, fn):
    if not hasattr(module, "_functions_to_lazy_apply"):
        module._functions_to_lazy_apply = []
    if not hasattr(module, "_lazy_apply_hook"):
        module._lazy_apply_hook = module.register_forward_hook(
            _apply_functions_after_first_forward
        )
    module._functions_to_lazy_apply.append(fn)
    return module
```

【源码确认】`lazy_extension.py:41-93`

`_apply_functions_after_first_forward` 在首次 forward 结束后对 module 递归 `apply(fn)`，然后移除 hook（只执行一次）。【源码确认】`lazy_extension.py:24-38`

`LazyModuleExtensionMixin.apply()` 在未初始化时抛 `RuntimeError`，并提示改用 `lazy_apply`。【源码确认】`lazy_extension.py:117-160`

**使用现状**：仓库内**没有任何生产模块**继承 `LazyModuleExtensionMixin`——只出现在 `torchrec/modules/tests/test_lazy_extension.py` 和 `torchrec/linter/module_linter.py:111-113`（linter 把它当作 TorchRec 模块的识别标记之一）。【源码确认】

### 4.7 稠密模块

| 模块 | 公式 | 实现要点 | 位置 |
| --- | --- | --- | --- |
| `CrossNet` | `x_{l+1} = x_0 * (W_l·x_l + b_l) + x_l` | 每层 `W: (N,N)` xavier_normal、`b: (N,1)` zeros；用 `unsqueeze(2)` 把 `[B,N]` 变 `[B,N,1]` 做 matmul | `crossnet.py:21-91` |
| `LowRankCrossNet` | `x_0 * (W_l·(V_l·x_l) + b_l) + x_l` | `V: (r,N)`、`W: (N,r)`，用 `F.linear`；断言 `low_rank >= 1` | `crossnet.py:94-183`（断言 `135`） |
| `VectorCrossNet` | `x_0 * (W_l . x_l + b_l) + x_l` | rank=1 特例，只有一个 `(N,1)` 向量，用 `tensordot` | `crossnet.py:186-262` |
| `LowRankMixtureCrossNet` | MoE + gate | `U:(K,N,r)`、`C:(K,r,r)`、`V:(K,r,N)`；`num_experts>1` 才建 `gates` 与 softmax 混合；`num_experts==1` 直接跳过 gate 省算力 | `crossnet.py:265-440`（gates `362-371`，forward `385-440`） |
| `DeepFM` | deep 部分 | `_get_flatten_input` 把 `List[(B,N,D)]` flatten 成 `[B, sum(N*D)]` 再喂 `dense_module` | `deepfm.py:28-33`、`36-131` |
| `FactorizationMachine` | `0.5 * ((Σx)^2 - Σx^2)` | 用 `sum_of_input^2 - sum_of_square` 展开式，避免 `O(n^2)` 交叉 | `deepfm.py:134-215`（核心 `208-215`） |
| `Perceptron` | `act(Linear(x))` | `activation` 可以是 Module 或 callable | `mlp.py:18-80` |
| `MLP` | 堆叠 Perceptron | `activation` 支持 str(`relu`/`sigmoid`/`swish_layernorm`)/callable factory/Module；`activation_on_last=False` 时最后一层用 `Identity` | `mlp.py:83-193`（分支 `135-182`） |
| `SwishLayerNorm` | `X * Sigmoid(LayerNorm(X))` | `nn.Sequential(LayerNorm, Sigmoid)` 与输入逐元素乘 | `activation.py:20-59` |

`MLP` 里有一处**实现瑕疵**：不支持的 str 激活走 `assert ValueError, "..."`——`ValueError` 类恒为真，断言永远通过，`self._mlp` 会因未定义而抛 `AttributeError` 而非预期错误信息。【源码确认】`mlp.py:179-182`

`Perceptron`/`MLP` 用 `extract_module_or_tensor_callable` 区分「无参工厂函数」（每次调用产新 Module，参数不共享）与「直接 callable」——靠捕获 `TypeError` 里的 `"required positional argument"` 判断。【源码确认】`mlp.py:150`、`torchrec/modules/utils.py:100-121`

### 4.8 `EmbeddingTower` / `EmbeddingTowerCollection`

`EmbeddingTower` 就是 `interaction(embedding(*args, **kwargs))` 的两层封装，输出 `[N, B]`。【源码确认】`embedding_tower.py:39-83`

`tower_input_params(module)` 决定每个 tower 需要哪份 KJT：
- `EmbeddingCollection` → `(True, False)`
- `EmbeddingBagCollection` → `(not is_weighted(), is_weighted())`
- 其他 → `(True, True)`（保守默认）

【源码确认】`embedding_tower.py:22-36`

`EmbeddingTowerCollection.forward(features, weighted_features)` 按 `_input_params` 逐 tower 分发，最后 `torch.cat(tower_outputs, dim=1)`。【源码确认】`embedding_tower.py:106-150`（断言 `139-148`）

### 4.9 对象池（负采样 / 难负例）

#### 4.9.1 `ObjectPool[T]` 接口

`lookup(ids) -> T` / `update(ids, values)` / `pool_size`。【源码确认】`object_pool.py:18-36`

#### 4.9.2 `TensorPool`

- 内部就是一个 `[pool_size, dim]` 的 `_pool` buffer，`lookup` 就是 `self._pool[ids]`。【源码确认】`tensor_pool.py:92-99`、`124-127`
- `update` 用 `deterministic_dedup(ids)` 做去重：**重复 id 只保留最后一次出现**（`scatter_reduce(..., reduce="amax")` 取最大位置索引）。【源码确认】`tensor_pool.py:137-142`；`deterministic_dedup` 在 `utils.py:557-575`
- `update_unique` 跳过 dedup，docstring 明确警告重复 id 在 CUDA 上是**逐元素竞争**（`index_put_(accumulate=False)`），可能得到两行数据的逐元素混合，对 packed scale/bias 行会解码出「两边都不是」的值。【源码确认】`tensor_pool.py:144-162`
- 校验：`_assert_valid_update` 检查 `dim==2`、`size(1)==dim`、`dtype`、`device`、`ids < pool_size`。【源码确认】`tensor_pool.py:23-25`、`129-135`
- `share_storage_with_shards`：推理分片时直接复用池本身而非拷贝。【源码确认】`tensor_pool.py:42-45`、`89`

#### 4.9.3 `KeyedJaggedTensorPool`

面向「给 batch 维建索引」的稀疏池，典型场景是难负例采样。存储是「按行（pool index）优先」的 padded 2D 张量，feature-major ↔ row-major 的转换是核心难点。【源码确认】`keyed_jagged_tensor_pool.py:77-133`

- 构造期按 `(enable_uvm, values_dtype)` 选择 lookup 后端：`enable_uvm and int64` → `UVMCachingInt64Lookup`，否则 `TensorJaggedIndexSelectLookup`；选不到抛 `ValueError`。【源码确认】`keyed_jagged_tensor_pool.py:166-183`
- lookup 侧（`_fx_wrap_lookup`）：构造 `row_major_to_feature_major_permute`（`arange.view(-1, F).t().flatten()`），把 row-major lengths/values 重排成 feature-major，再 `from_lengths_sync`。【源码确认】`keyed_jagged_tensor_pool.py:29-74`
- update 侧：先 `_update_preproc` 做 key permute + max length 断言，然后同样做 feature-major → row-major 的 `jagged_index_select_with_empty`。【源码确认】`keyed_jagged_tensor_pool.py:245-317`
- 覆写 `_load_from_state_dict` 强制 `strict=True`，并把 `values` / `key_lengths` 回填到 lookup 内部张量（因为 lookup 的状态是普通属性而非注册 buffer）。【源码确认】`keyed_jagged_tensor_pool.py:191-212`

#### 4.9.4 lookup 后端（`object_pool_lookups.py`）

- `KeyedJaggedTensorPoolLookup`（抽象）：持有 `_key_lengths`，用 `_infer_jagged_lengths_inclusive_offsets` 推导 padded 布局下的 jagged lengths/offsets（把「实际长度」和「padding 长度」交错 stack）。【源码确认】`object_pool_lookups.py:28-152`（推导 `89-98`）
- 实现：`TensorJaggedIndexSelectLookup`（`155`）、`UVMCachingInt64Lookup`、`UVMCachingInt32Lookup`。
- `TensorPoolLookup`（抽象）+ `TensorLookup` + `UVMCachingFloatLookup`。
- 抽象方法 `states_to_register()` 让 pool 决定哪些张量注册为 buffer（`object_pool_lookups.py:150-152`；调用点 `keyed_jagged_tensor_pool.py:185-189`）。

### 4.10 `sorted_index_select`（`sorted_index_select.py`）

`embeddings.index_select(0, reverse_indices)` 的 drop-in 替代：**forward 完全一致（gather），只有 backward 不同**——用「排序 + 分段归约」替代原生 `index_add`（bf16 atomic scatter）。这是训练-only 优化。【源码确认】模块 docstring `sorted_index_select.py:10-31`

设计要点（来自模块 docstring，`sorted_index_select.py:16-30`）：
- GPU 上对 `reverse_indices` 做 radix sort；输出 shape 与输入相同，**无 D2H 同步**。
- 每行偏移用 `searchsorted`（atomic-free），**刻意不用** `counts.scatter_add_`（热点行会把 ~N/2 次 atomicAdd 串行压到一个计数器上），也**不用** `bincount/unique_consecutive`（会读回 data-dependent size 造成 stall）。
- 每个 work item = `(row, chunk)`：短行（1 chunk）直接单次 store 无 atomic；热点行按 `ceil(count/CHUNK)` 拆成多个 program，各自 fp32 寄存器归约后一次 `atomic_add` → **热点行 atomic 有界且并行**，避免 zipf 分布下的串行长尾。
- **sync-free launch**：grid 是 host 已知的静态上界，真实总数在 device 上读（`nchoff[num_rows]`），多余 program 提前退出；每个 program 二分查找 `nchoff` 定位自己的 row，**全程无 `.item()`**。

调优常量：`_CHUNK_MIN=512` / `_CHUNK_MAX=8192` / `_BUF_NARROW=64` / `_BUF_WIDE=32` / `_NUM_WARPS=1` / `_NUM_STAGES=2` / `_SHORT_ROWS_PER_PROGRAM=8` / `_SHORT_ROW_MAX=4` / `_GATHER_CHUNK_ELEMS=1<<27`（512MB fp32）。【源码确认】`sorted_index_select.py:40-51`

公开入口：
- `sorted_index_select(embeddings, reverse_indices, force_sorted=False, output_dtype=None, atomic_free=False, direct_rows=False, batch_segment_rows=False)`（`sorted_index_select.py:484-520`）
- `sorted_index_select_fp32(...)`：给 compiled caller 的 opaque FP32 累加版本（`601-608`）
- `maybe_sorted_index_select(embeddings, indices, use_sorted)`：**TorchScript 下直接回退到原生 `index_select`**（自定义 autograd.Function + triton kernel 不可脚本化，且这是训练-only 优化）（`611-624`）

调用点只有一处：`utils.py:339-352`（`construct_jagged_tensors`），且只在 `use_sorted_select` 开启时导入。【源码确认】

---

## 5. 内部调用关系

### 5.1 类继承 / 组合关系

```mermaid
classDiagram
    class EmbeddingBagCollectionInterface {
        <<abstract>>
        +forward(KJT) KeyedTensor
        +embedding_bag_configs() List~EmbeddingBagConfig~
        +is_weighted() bool
    }
    class EmbeddingCollectionInterface {
        <<abstract>>
        +forward(KJT) Dict~str,JaggedTensor~
        +embedding_configs() List~EmbeddingConfig~
        +need_indices() bool
        +embedding_dim() int
        +embedding_names_by_table() List~List~str~~
    }
    class nnModule["torch.nn.Module"]
    class FusedOptimizerModule {
        <<interface>>
        +fused_optimizer() KeyedOptimizer
    }

    EmbeddingBagCollectionInterface --|> nnModule
    EmbeddingCollectionInterface --|> nnModule

    class EmbeddingBagCollection {
        +embedding_bags: ModuleDict
        -_embedding_bag_configs
        -_lengths_per_embedding
        -_embedding_names
        +forward()
        +reset_parameters()
    }
    class EmbeddingCollection {
        +embeddings: ModuleDict
        -_embedding_configs
        -_embedding_dim
        -_need_indices
        -_use_gather_select
        -_use_sorted_select
        +forward()
        +set_use_sorted_select()
    }
    class FusedEmbeddingBagCollection {
        -_emb_modules: List~_BatchedFusedEmbeddingLookups~
        -_key_to_tables: Dict
        +embedding_bags: ModuleDict
        +fused_optimizer()
    }
    class FusedEmbeddingCollection {
        -_emb_modules
        -_key_to_tables: Dict~DataType,List~
        +embeddings: ModuleDict
        +fused_optimizer()
    }
    class _BatchedFusedEmbeddingLookups {
        -_emb_module: SplitTableBatchedEmbeddingBagsCodegen
        -_optim: EmbeddingFusedOptimizer
        +split_embedding_weights()
        +flush()
    }
    class EmbeddingFusedOptimizer

    EmbeddingBagCollection --|> EmbeddingBagCollectionInterface
    EmbeddingCollection --|> EmbeddingCollectionInterface
    FusedEmbeddingBagCollection --|> EmbeddingBagCollectionInterface
    FusedEmbeddingBagCollection --|> FusedOptimizerModule
    FusedEmbeddingCollection --|> EmbeddingCollectionInterface
    FusedEmbeddingCollection --|> FusedOptimizerModule
    FusedEmbeddingBagCollection o-- _BatchedFusedEmbeddingLookups
    FusedEmbeddingCollection o-- _BatchedFusedEmbeddingLookups
    _BatchedFusedEmbeddingLookups o-- EmbeddingFusedOptimizer

    class BaseEmbeddingConfig {
        +num_embeddings: int
        +embedding_dim: int
        +name: str
        +data_type: DataType
        +feature_names: List~str~
        +init_fn: Callable
        +need_pos: bool
        +use_virtual_table: bool
        +get_weight_init_min/max()
        +num_features()
    }
    class EmbeddingBagConfig {
        +pooling: PoolingType = SUM
    }
    class EmbeddingConfig
    class EmbeddingTableConfig {
        +pooling
        +is_weighted
        +has_feature_processor
        +embedding_names
    }
    BaseEmbeddingConfig <|-- EmbeddingBagConfig
    BaseEmbeddingConfig <|-- EmbeddingConfig
    BaseEmbeddingConfig <|-- EmbeddingTableConfig
    EmbeddingBagCollection ..> EmbeddingBagConfig
    EmbeddingCollection ..> EmbeddingConfig
    FusedEmbeddingBagCollection ..> EmbeddingBagConfig
```

### 5.2 组合包装关系（FP / MC / ITEP / PEC / Debug / Tower）

```mermaid
classDiagram
    class FeatureProcessedEmbeddingBagCollection {
        -_embedding_bag_collection: EBC
        -_feature_processors
        +split() (FeatureProcessorsCollection, EBC)
    }
    class FeatureProcessorsCollection {
        <<abstract>>
        +forward(KJT) KJT
    }
    class PositionWeightedModuleCollection
    class PositionWeightedProcessor {
        +position_weights: ParameterDict
        +state_dict()
    }
    FeatureProcessedEmbeddingBagCollection o-- EmbeddingBagCollection
    FeatureProcessedEmbeddingBagCollection o-- FeatureProcessorsCollection
    FeatureProcessorsCollection <|-- PositionWeightedModuleCollection
    FeatureProcessorsCollection <|-- FeatureProcessorDictWrapper

    class ManagedCollisionCollection {
        -_managed_collision_modules: ModuleDict
        +forward(KJT) KJT
        +evict()
        +embedding_configs()
    }
    class ManagedCollisionModule {
        <<abstract>>
        +preprocess()
        +remap()
        +profile()
        +evict()
        +output_size()
        +buckets()
        +rebuild_with_output_id_range()
    }
    class MCHManagedCollisionModule
    class HashZchManagedCollisionModule
    ManagedCollisionCollection o-- ManagedCollisionModule
    ManagedCollisionModule <|-- MCHManagedCollisionModule
    ManagedCollisionModule <|-- HashZchManagedCollisionModule

    class BaseManagedCollisionEmbeddingCollection {
        -_managed_collision_collection
        -_embedding_module
        +forward(KJT) (emb, remapped_kjt)
    }
    class ManagedCollisionEmbeddingCollection
    class ManagedCollisionEmbeddingBagCollection
    BaseManagedCollisionEmbeddingCollection o-- ManagedCollisionCollection
    BaseManagedCollisionEmbeddingCollection o-- EmbeddingBagCollection
    BaseManagedCollisionEmbeddingCollection <|-- ManagedCollisionEmbeddingCollection
    BaseManagedCollisionEmbeddingCollection <|-- ManagedCollisionEmbeddingBagCollection

    class ITEPEmbeddingBagCollection {
        -_iter: buffer(cpu)
        +forward(KJT) KeyedTensor
    }
    class GenericITEPModule {
        +forward(KJT, cur_iter) KJT
    }
    class RowwiseShardedITEPModule
    ITEPEmbeddingBagCollection o-- EmbeddingBagCollection
    ITEPEmbeddingBagCollection o-- GenericITEPModule
    GenericITEPModule <|-- RowwiseShardedITEPModule

    class PECEmbeddingCollection {
        -_checker_type
    }
    PECEmbeddingCollection o-- EmbeddingCollection

    class DebugEmbeddingBagCollection {
        +debug_mode
    }
    DebugEmbeddingBagCollection o-- EmbeddingBagCollection

    class EmbeddingTowerCollection {
        -_input_params: List~Tuple~bool,bool~~
    }
    class EmbeddingTower
    EmbeddingTowerCollection o-- EmbeddingTower
    EmbeddingTower o-- EmbeddingBagCollection
```

---

## 6. 与其他模块的交互

### 6.1 与 `torchrec.sparse`

- **输入**：`KeyedJaggedTensor`；EBC/EC forward 首行都调 `maybe_td_to_kjt` 兼容 `TensorDict`。【源码确认】`embedding_modules.py:270`、`520`；`torchrec/sparse/tensor_dict.py:17-35`
- **输出**：`KeyedTensor`（EBC）/ `Dict[str, JaggedTensor]`（EC）。
- **regroup**：`KTRegroupAsDict` 复用 `torchrec.sparse.jagged_tensor` 的 `_desugar_keyed_tensors`（`349-359`）与 `_kt_regroup_arguments`（`404-485`）。【源码确认】`regroup.py:14-19`、`199-207`

### 6.2 与 `torchrec.distributed`（sharder / planner）

| 交互点 | 依赖的 modules 侧契约 | 位置 |
| --- | --- | --- |
| `create_sharding_infos_by_sharding_device_group` | `module.embedding_bag_configs()` + `named_parameters()`/`state_dict()` 里 `prefix + table_name + ".weight"` | `torchrec/distributed/embeddingbag.py:269-334` |
| `ShardedEmbeddingBagCollection.__init__` | `EmbeddingBagCollectionInterface` 类型 + `embedding_bag_configs()` + `should_skip_data_parallel_grad_sync()` | `torchrec/distributed/embeddingbag.py:740-784` |
| `ShardedEmbeddingCollection.__init__` | `EmbeddingCollectionInterface` 类型 | `torchrec/distributed/embedding.py:197`、`719` |
| planner `ShardingOption.is_weighted` | `isinstance(child, EmbeddingBagCollectionInterface)` → `child.is_weighted()` | `torchrec/distributed/planner/types.py:1445-1448` |
| planner `module_pooled` | `isinstance(module, EmbeddingCollectionInterface)` | `torchrec/distributed/planner/types.py:1510-1526` |
| planner `_has_feature_processor` | 读 `child_module._feature_processor.feature_processor_modules`（FP-EBC 的 `split()` 产物） | `torchrec/distributed/planner/types.py:1435-1444`；`fp_embedding_modules.py:138-148` |
| sharded 输出构造 | `torchrec/modules/utils.py:construct_jagged_tensors` / `construct_packed_jagged_tensors` / `construct_jagged_tensors_inference` | `utils.py:307-529` |
| 分片后清缓存 | `reset_module_states_post_sharding` 遍历 `CacheMixin` 调 `clear_cache()`（点名 `KTRegroupAsDict`） | `utils.py:578-592`；`regroup.py:276-277` |
| `ModuleShardingMixIn.shardings` | **反向**：sharded 模块暴露给外部，非 unsharded 接口的一部分 | `torchrec/distributed/embedding_types.py:438-445` |
| ITEP | `GenericITEPModule` 直接 import `ShardedEmbeddingTable` / `ShardingType` / `Shard` / `ShardedTensorMetadata`（modules → distributed 的**反向依赖**） | `itep_modules.py:21-22` |
| debug 模块 | `debug_embedding_modules.py:14` import `EmbeddingBagCollectionAwaitable`（同样是反向依赖） | `debug_embedding_modules.py:14`、`207-208` |

### 6.3 与 `torchrec.optim`

- `fused_embedding_modules.py` 依赖 `torchrec.optim.fused.FusedOptimizer` / `FusedOptimizerModule` 与 `torchrec.optim.keyed.CombinedOptimizer` / `KeyedOptimizer`。【源码确认】`fused_embedding_modules.py:17`、`39-40`
- `EmbeddingFusedOptimizer.zero_grad/step` 只同步 lr，不做实际更新。【源码确认】`fused_embedding_modules.py:94-100`
- `convert_optimizer_type_and_kwargs` 识别 `trec_optim.RowWiseAdagrad` → `EXACT_ROWWISE_ADAGRAD`。【源码确认】`fused_embedding_modules.py:271-272`

### 6.4 与 FBGEMM

- `embedding_configs.py` 从 `fbgemm_gpu.tbe.config.embedding_config` 导入 `PoolingMode`，并带 `except ImportError` 回退到 `split_table_batched_embeddings_ops_common`（注释提到该 leaf module 建于 2026-05-06，并用 `torch._C._log_api_usage_once` 追踪）。【源码确认】`embedding_configs.py:19-28`
- 直接调用的 FBGEMM custom op：`group_index_select_dim0`（`embedding_modules.py:78`）、`offsets_range`（`feature_processor.py:57`、`210`；`feature_processor_.py:102`、`234`）、`asynchronous_complete_cumsum`（`fused_embedding_modules.py:485`、`752`；`keyed_jagged_tensor_pool.py:286`）、`asynchronous_inclusive_cumsum`（`keyed_jagged_tensor_pool.py:50`；`object_pool_lookups.py:97`）、`permute_multi_embedding`（`regroup.py:113`）、`keyed_jagged_index_select_dim1` / `permute_1D_sparse_data`（`utils.py:229`、`245`）、`jagged_index_select_2d_forward_v2`（`utils.py:548`）、`prune_embedding_tables`（`itep_modules.py:556`）。

---

## 7. forward 端到端数据流

### 7.1 `EmbeddingBagCollection.forward`

```mermaid
flowchart TD
    A["input: KeyedJaggedTensor / TensorDict<br/>keys=[f1,f2,...] values=[...] offsets/lengths"] --> B["maybe_td_to_kjt(features, None)<br/>sparse/tensor_dict.py:17"]
    B --> C["flat_feature_names = flatten(self._feature_names)<br/>embedding_modules.py:271-272"]
    C --> D["reorder_inverse_indices<br/>features.inverse_indices_or_none()<br/>embedding_modules.py:57-69"]
    B --> E["feature_dict = features.to_dict()<br/>embedding_modules.py:278"]
    E --> F{"for i, emb_bag in<br/>embedding_bags.values()"}
    F --> G{"for feature_name in<br/>self._feature_names[i]"}
    G --> H["f = feature_dict[feature_name]<br/>emb_bag(input=f.values(),<br/>offsets=f.offsets(),<br/>per_sample_weights=f.weights() if _is_weighted)<br/>embedding_modules.py:282-286"]
    H --> I[".float() -> pooled_embeddings.append<br/>embedding_modules.py:286-287"]
    I --> G
    G --> F
    F --> J["process_pooled_embeddings<br/>fbgemm.group_index_select_dim0 if inverse_indices<br/>then torch.cat(dim=1)<br/>embedding_modules.py:72-81"]
    D --> J
    J --> K["KeyedTensor(keys=self._embedding_names,<br/>values=..., length_per_key=self._lengths_per_embedding)<br/>embedding_modules.py:288-295"]
    K --> L["output: KeyedTensor [B, sum(D)]"]
```

### 7.2 `EmbeddingCollection.forward`

```mermaid
flowchart TD
    A["input: KeyedJaggedTensor / TensorDict"] --> B["maybe_td_to_kjt<br/>embedding_modules.py:520"]
    B --> C["jt_dict = features.to_dict()<br/>embedding_modules.py:522"]
    C --> D{"for i, emb_module in<br/>self.embeddings.values()"}
    D --> E["feature_names = _feature_names[i]<br/>embedding_names = _embedding_names_by_table[i]<br/>embedding_modules.py:524-525"]
    E --> F{"for j, embedding_name"}
    F --> G["f = jt_dict[feature_names[j]]<br/>lookup = emb_module(f.values()).float()<br/>embedding_modules.py:528-531"]
    G --> H["feature_embeddings[embedding_name] =<br/>JaggedTensor(values=lookup, lengths=f.lengths(),<br/>weights=f.values() if _need_indices)<br/>embedding_modules.py:532-536"]
    H --> F
    F --> D
    D --> I["output: Dict[str, JaggedTensor]<br/>每个 JT shape = (sum(L[f]), D)"]
```

### 7.3 Fused / sharded 路径与 unsharded 的对照

```mermaid
flowchart LR
    subgraph Unsharded["未分片 EBC (embedding_modules.py:256-295)"]
        U1["to_dict()"] --> U2["逐表逐feature nn.EmbeddingBag"] --> U3["cat dim=1"] --> U4["KeyedTensor"]
    end
    subgraph Fused["Fused EBC (fused_embedding_modules.py:454-503)"]
        F1["to_dict()"] --> F2["按 (pooling,data_type) 分组<br/>concat indices/lengths"] --> F3["asynchronous_complete_cumsum"] --> F4["单次 TBE kernel<br/>optimizer in backward"] --> F5["cat dim=1"] --> F6["KeyedTensor"]
    end
    subgraph Sharded["Sharded EBC (torchrec/distributed/embeddingbag.py)"]
        S1["input_dist: KJT 按 rank 切分"] --> S2["各 rank lookup<br/>TBE / SSD / UVM"] --> S3["output_dist: all2all / reduce_scatter"] --> S4["KeyedTensor"]
    end
    Unsharded -. "同一套 EmbeddingBagConfig" .-> Fused
    Fused -. "同一套 EmbeddingBagConfig" .-> Sharded
```

### 7.4 带 Feature Processor 的组合链路

```mermaid
flowchart TD
    A["KJT (无 weights 或 weights=位置)"] --> B{"FP 类型"}
    B -->|"FeatureProcessorsCollection<br/>(feature_processor_.py:229)"| C["offsets_range -> seq<br/>gather(position_weights, seq)<br/>未命中的 key 填 1.0<br/>feature_processor_.py:163-188"]
    B -->|"PositionWeightedProcessor<br/>(feature_processor.py:188)"| D["三分支: fx_tracing / 纯fp / 混合<br/>混合时过滤掉非 fp feature<br/>feature_processor.py:203-333"]
    C --> E["新 KJT (带 weights)"]
    D --> E
    E --> F["EmbeddingBagCollection(is_weighted=True)<br/>per_sample_weights=f.weights()<br/>embedding_modules.py:285"]
    F --> G["KeyedTensor"]
    A -.->|"pre_process_input 预写位置到 weights<br/>feature_processor_.py:117-129 / 287-292"| C
```

---

## 8. 异常处理与边界条件

| 位置 | 条件 | 行为 |
| --- | --- | --- |
| `embedding_modules.py:218-222` | EBC 表名重复 | `ValueError(f"Duplicate table name {name}")` |
| `embedding_modules.py:471-473` | EC 表名重复 | `ValueError` |
| `embedding_modules.py:477-482` | EC 各表 `embedding_dim` 不一致 | `ValueError`（含违规表名与两个维度） |
| `embedding_modules.py:240-241` / `497-498` | `feature_names` 为空 | **就地改写**为 `[name]`（mutate 入参 config） |
| `embedding_modules.py:324-327` / `581-584` | `device` 为 `meta` | `reset_parameters` 直接 return，不初始化 |
| `embedding_modules.py:57-69` | `inverse_indices` 为 `None` | 返回 `torch.empty(0)`（下游靠 `numel()>0` 判断） |
| `regroup.py:288-294` | 空 KT 列表 / device 不一致 / `key_dim` 不一致 | `assert` 失败 |
| `regroup.py:222-227` | 多个 KT 出现重复 key | `RuntimeError("Duplicate key ... undefined behavior")` |
| `regroup.py:184` | `len(groups) != len(keys)` | `assert` |
| `regroup.py:110-112` | `PermuteMultiEmbedding` 未初始化（`_out_lengths is None`） | **静默返回原 values**（不报错） |
| `fused_embedding_modules.py:361-367` / `600-606` | 优化器类型不支持融合 | `ValueError("Cannot fuse optimizer_type=...")` |
| `fused_embedding_modules.py:370-378` / `609-617` | `location` 为 DEVICE/MANAGED/MANAGED_CACHING 但 device 不是 cuda/meta | `assert` |
| `fused_embedding_modules.py:622-625` | `FusedEmbeddingCollection` device 非 cuda/meta | `assert`（注释：CPU 支持在计划中） |
| `fused_embedding_modules.py:383-389` | `location` 无法从 device 推出 | `ValueError("EmbeddingLocation could not be set")` |
| `fused_embedding_modules.py:226-228` / `240-241` | `remove_duplicate=False` | `assert`（不支持） |
| `embedding_configs.py:305-316` | `min_inference_id_num_per_rank > max_...` | `ValueError`（唯一带硬校验的淘汰策略） |
| `embedding_configs.py:103-104` / `151-152` / `176-177` | 非法 dtype / DataType | `Exception` / `ValueError` |
| `embedding_configs.py:127-133` | `PoolingType.NONE` 传进 `pooling_type_to_str` | `ValueError`（NONE 没有对应 str） |
| `feature_processor.py:179-181`、`feature_processor_.py:204-206` | `max_feature_length <= 0` | **裸 `raise`**，实际抛 `RuntimeError: No active exception to reraise`（缺陷） |
| `feature_processor_.py:275-285` | `load_state_dict` 后 | 重新同步 `position_weights_dict`（否则 forward 用到旧 device 的 param） |
| `fp_embedding_modules.py:117-127` | FP 的 key 集合 ≠ EBC 的 feature 集合 | `assert` |
| `fp_embedding_modules.py:129-131` | EBC `is_weighted()` 为 False | `assert` |
| `utils.py:426-431` | packed 输出遇到重名（CW sharding）或无 `reverse_indices` | `ValueError` |
| `utils.py:53-57` | `_maybe_quint4x2_to_int8` 输入非 2-D | `assert` 带 shape 信息 |
| `tensor_pool.py:23-25`、`129-135` | ids 越界 / device / dtype / shape 不符 | `assert`（`_fx_assert_pool_size` 用 `torch.all(ids < pool_size).item()`） |
| `keyed_jagged_tensor_pool.py:23-26` | ids device/dtype 不符 | `assert` |
| `keyed_jagged_tensor_pool.py:264-266` | 输入某 feature 长度超 `feature_max_lengths` | `assert`（`max_elements <= _feature_max_lengths_t`） |
| `keyed_jagged_tensor_pool.py:180-183` | lookup 后端无法创建 | `ValueError` |
| `mc_modules.py:224-226` | `output_segments` 超过 1025 | `assert("ManagedCollisionModule limited to 1024 shards")` |
| `mc_modules.py:387-397` | 表未在 `managed_collision_modules` 中 / `output_size() != num_embeddings` | `ValueError` / `assert` |
| `mc_modules.py:1119`、`1124` | `zch_size <= 0` / `eviction_interval <= 0` | `assert`（注释写 "must be > 1" 但断言是 `> 0`，文案不一致） |
| `hash_mc_modules.py:291-298` | `zch_size % total_num_buckets != 0` 且未传 `output_segments` | `assert` |
| `hash_mc_modules.py:345-357` | `percent_reserved_slots` 越界 / `opt_in_prob>0` 但 reserved=0 / `track_id_freq` 与 `write_runtime_meta_dim` 同时开 | `assert` |
| `itep_modules.py:536-548` | 未启用 pruning / 无 lookups / buffer 数为 0 | **原样返回**（不报错） |
| `itep_modules.py:549` | 同一次 iter 重复触发 pruning | `last_pruned_iter` 去重跳过 |
| `crossnet.py:135`、`323-324` | `low_rank < 1` / `num_experts < 1` | `assert` |
| `mlp.py:179-182` | 不支持的 str 激活 | `assert ValueError`（恒真，实际抛 `AttributeError`） |
| `embedding_modules.py:43-48` | 对已 sharded 模块打 skip-grad-sync 标记 | `logger.warning`，标记无效 |

---

## 9. 性能优化与设计取舍

### 9.1 明确的性能取舍

1. **unsharded EBC/EC 是参考实现**。docstring 直接声明未做性能优化，性能敏感场景应用 sharded 版本。【源码确认】`embedding_modules.py:133-135`、`371-373`
2. **Fused 路径把 N 次 kernel 压成 1 次**。同一 `(PoolingType, DataType)` 组的所有表共享一个 TBE，indices/lengths 先 concat 再一次性 lookup（`fused_embedding_modules.py:466-495`）。代价是：仅 cuda/meta 支持 EC（`622-625`）、不支持的优化器直接报错（`361-367`）。
3. **optimizer-in-backward**。`EmbeddingFusedOptimizer.zero_grad/step` 只同步 lr（`fused_embedding_modules.py:94-100`），真正的更新在 backward 的 TBE kernel 内。省掉 dense optimizer 的遍历开销与优化器状态显存碎片；代价是 state_dict 必须通过 `split_optimizer_states()` 伪装成 `momentum_1/momentum_2`（`fused_embedding_modules.py:74-90`）。
4. **regroup 计划缓存**。`KTRegroupAsDict` 第一 batch 算 permute 计划，之后每步只有一个 FBGEMM op（`regroup.py:199-214`、`262-266`）。代价是需要 `CacheMixin` + sharding 后清缓存（`utils.py:578-592`）。
5. **jump 指针避免重复搬运**。同一 key 在多个 group 出现时，kernel 侧靠 jump 指令引用而非重复 copy（`jagged_tensor.py:444-459`）。
6. **`_GatherRowsSaveShape`**：gather 反向只保存 index+shape，释放 pre-reorder embeddings（`utils.py:285-304`）。默认关闭（`use_lean_gather_backward`），需显式 opt-in（`embedding_modules.py:657-679`）。
7. **`sorted_index_select`**：用排序分段归约替代 `index_add`，fp32 累加 + atomic 有界 + sync-free launch；仅训练时有效（forward 与原生一致），TorchScript 下自动回退（`sorted_index_select.py:10-31`、`611-624`）。默认关闭，需 `set_use_sorted_select` opt-in（`embedding_modules.py:629-655`）。
8. **`mark_data_parallel_skip_grad_sync`**：让 forward-only 的未分片模块被 DATA_PARALLEL 包装后跳过 DDP 梯度归约，避免死 grad bucket（`embedding_modules.py:29-54`）。
9. **INT4 走 uint8 重解释**而非真量化 kernel：OSS 版 `int_repr()` 会拷贝 packed bytes（Meta 内部版是 zero-copy），换取 `split/cat/H2D/dequant` 全链路可用（`utils.py:26-61`）。
10. **`include_last_offset=True`**：直接复用 KJT 的 `offsets()`，省掉一次 `lengths → offsets` 的 cumsum（`embedding_modules.py:233`、`284`）。

### 9.2 「为分片后准备」的开关（写在未分片模块上）

`EmbeddingCollection` 上的 `use_gather_select` / `use_gather_select_per_sharding` / `use_index_dedup` / `use_sorted_select` / `use_lean_gather_backward` **在 unsharded forward 里完全不被读取**，只被 `torchrec/modules/utils.py:construct_jagged_tensors` 消费。设计意图是「配置跟随模型定义走，sharder 从模块上读」，避免额外的全局配置通道。【源码确认】+【设计推断】

### 9.3 已知的实现瑕疵 / 不一致

| 问题 | 位置 | 影响 |
| --- | --- | --- |
| 裸 `raise`（无活跃异常） | `feature_processor.py:179-181`、`feature_processor_.py:204-206` | 抛 `RuntimeError: No active exception to reraise`，错误信息不可读 |
| `assert ValueError, "..."` 恒真 | `mlp.py:179-182` | 不支持的 str 激活会抛 `AttributeError: _mlp` 而非预期错误 |
| 断言文案与条件不符 | `mc_modules.py:1124` | 注释写 "must be > 1"，实际断言 `> 0` |
| 未分片 EBC 把非 FP32 一律降为 fp16 | `embedding_modules.py:223-227`、`483-485` | BF16 config 在 unsharded 下变成 fp16，语义与 sharded 不一致 |
| EC 的 `reset_parameters()` 从不在 `__init__` 调用 | `embedding_modules.py:492-495` vs `575-590` | 与 EBC 行为不一致；meta device 下 EC 走的是循环内 init（对 meta 是 no-op） |
| 构造期 mutate 传入的 config | `embedding_modules.py:240-241`、`497-498` | 同一份 config 对象被多个模块共享时会被反复改写 `feature_names` |
| `PermuteMultiEmbedding` 未初始化时静默返回 | `regroup.py:110-112` | 调试困难（输出与输入相同而非报错） |
| `FusedEmbeddingCollection` 只支持 cuda/meta | `fused_embedding_modules.py:622-625` | CPU 上无法本地调试 fused EC |

---

## 10. 可扩展点 / 二次开发入口

### 10.1 自定义 unsharded embedding 模块（最常用）

实现 `EmbeddingBagCollectionInterface` 的三个方法即可被 sharder 接受：

```python
class MyEBC(EmbeddingBagCollectionInterface):
    def forward(self, features: KeyedJaggedTensor) -> KeyedTensor: ...
    def embedding_bag_configs(self) -> List[EmbeddingBagConfig]: ...
    def is_weighted(self) -> bool: ...
```

必须保证：
- 参数树里能按 `prefix + table_name + ".weight"` 找到每张表的权重（`torchrec/distributed/embeddingbag.py:318-323`）。
- 输出 `KeyedTensor` 的 key 遵循 `feature` / `feature@table` 命名规则（`embedding_modules.py:107-126`）。
- planner 会用 `is_weighted()` 决定 sharding option（`planner/types.py:1445-1448`）。

### 10.2 自定义 EC

实现 `EmbeddingCollectionInterface` 的 5 个方法；额外注意 `embedding_dim()` 必须对所有表一致（`embedding_modules.py:474-482`），`embedding_names_by_table()` 决定下游 key。

### 10.3 自定义 Feature Processor

- 单 feature 粒度：继承 `FeatureProcessor`，实现 `forward(JaggedTensor) -> JaggedTensor`（`feature_processor_.py:30-58`）。新代码应走这条路（旧栈 `feature_processor.py` 已标注 deprecated）。
- KJT 粒度：继承 `FeatureProcessorsCollection`（`feature_processor_.py:132-160`）。若持有需要跨 device 同步的普通 python dict 引用，务必覆写 `copy()` / `_apply()` / `load_state_dict()`（参考 `PositionWeightedModuleCollection`，`feature_processor_.py:260-285`）。
- 与 EBC 组合用 `FeatureProcessedEmbeddingBagCollection`，并用 `split()` 暴露两个子模块供 sharded 路径处理（`fp_embedding_modules.py:138-148`）。

### 10.4 自定义输出重组

继承/复用 `KTRegroupAsDict`，通过 `groups` + `keys` 声明重排计划（`regroup.py:168-197`）；如需自定义 kernel，实现 `PermuteMultiEmbedding` 的替代品并保持 `set_device` 的 `@torch.jit.export` 协议（`regroup.py:86-90`）。

### 10.5 自定义交互/塔

- 直接用 `MLP` / `CrossNet` / `DeepFM` / `FactorizationMachine` / `SwishLayerNorm`。
- 用 `EmbeddingTower(embedding_module, interaction_module)` 组合，交给 `EmbeddingTowerCollection` 统一分发 KJT（`embedding_tower.py:39-150`）。

### 10.6 自定义碰撞管理

继承 `ManagedCollisionModule`，实现 9 个抽象方法：`preprocess` / `remap` / `profile` / `forward` / `evict` / `output_size` / `input_size` / `buckets` / `validate_state` / `open_slots` / `rebuild_with_output_id_range`（`mc_modules.py:257-343`）。注意基类构造期会注册 `_output_segments_tensor`（pad 到 1025）并挂 `load_state_dict` post-hook 做 `validate_state()`（`mc_modules.py:228-251`）。

淘汰策略继承 `MCHEvictionPolicy`，实现 `metadata_info` / `record_history_metadata` / `coalesce_history_metadata` / `update_metadata_and_generate_eviction_scores`（`mc_modules.py:537-645`），参考 `LFU_EvictionPolicy`（`647-737`）/ `LRU_EvictionPolicy`（`739-873`）/ `DistanceLFU_EvictionPolicy`（`875-1035`）。

### 10.7 Lazy 模块

继承 `(LazyModuleExtensionMixin, torch.nn.Module)`，实现 `initialize_parameters(*args, **kwargs)`（kwargs 由第一次 forward 决定），并用 `lazy_apply(module, fn)` 注册首次 forward 后要跑的初始化（`lazy_extension.py:41-93`、`162-185`）。注意 `torchrec/linter/module_linter.py:111-113` 会据此识别 TorchRec 模块。

### 10.8 负采样 / 对象池

实现 `ObjectPool[T]` 的 `lookup` / `update` / `pool_size`（`object_pool.py:18-36`）；KJT 池的自定义存储后端继承 `KeyedJaggedTensorPoolLookup`，实现 `lookup` / `update` / `states_to_register`（`object_pool_lookups.py:127-152`），然后在池里按需选择（参考 `keyed_jagged_tensor_pool.py:166-183`）。

---

## 11. 关键源码索引

| 主题 | 位置 |
| --- | --- |
| `PoolingType` 枚举 | `torchrec/modules/embedding_configs.py:32-45` |
| `ShardingType`（因循环依赖暂放此处） | `embedding_configs.py:48-67` |
| `DATA_TYPE_NUM_BITS` | `embedding_configs.py:70-79` |
| `dtype_to_data_type` | `embedding_configs.py:82-104` |
| `pooling_type_to_pooling_mode`（RW/TWRW MEAN→SUM 降级） | `embedding_configs.py:107-124` |
| `pooling_type_to_str` | `embedding_configs.py:127-133` |
| `data_type_to_sparse_type` | `embedding_configs.py:136-152` |
| `data_type_to_dtype`（INT4→quint4x2、INT2→quint2x4、NFP8→float8_e4m3fn） | `embedding_configs.py:155-177` |
| `VirtualTableEvictionPolicy` + 6 个派生策略 | `embedding_configs.py:180-374` |
| `BaseEmbeddingConfig` 字段与默认值 | `embedding_configs.py:377-454`（字段 `408-431`） |
| `EmbeddingTableConfig`（deprecated）/ `EmbeddingBagConfig` / `EmbeddingConfig` | `embedding_configs.py:460-488` |
| `QuantConfig` | `embedding_configs.py:491-494` |
| DATA_PARALLEL skip-grad-sync 标记 | `embedding_modules.py:29-54` |
| `reorder_inverse_indices`（fx.wrap） | `embedding_modules.py:57-69` |
| `process_pooled_embeddings`（fx.wrap） | `embedding_modules.py:72-81` |
| `EmbeddingBagCollectionInterface` | `embedding_modules.py:84-104` |
| `get_embedding_names_by_table`（`feature@table` 规则） | `embedding_modules.py:107-126` |
| `EmbeddingBagCollection.__init__` | `embedding_modules.py:205-254` |
| `EmbeddingBagCollection.forward` | `embedding_modules.py:256-295` |
| `EmbeddingBagCollection.reset_parameters`（meta 短路） | `embedding_modules.py:319-333` |
| `EmbeddingCollectionInterface` | `embedding_modules.py:336-364` |
| `EmbeddingCollection.__init__`（同维度校验 `474-482`） | `embedding_modules.py:440-503` |
| `EmbeddingCollection.forward` | `embedding_modules.py:505-537` |
| EC 的 reorder 优化开关 | `embedding_modules.py:592-679` |
| `EmbeddingFusedOptimizer` | `fused_embedding_modules.py:44-100` |
| `_BatchedFusedEmbeddingLookups` | `fused_embedding_modules.py:104-252` |
| `convert_optimizer_type_and_kwargs` | `fused_embedding_modules.py:255-276` |
| `FusedEmbeddingBagCollection.__init__`（分组 `398-423`，ModuleDict 映射 `436-452`） | `fused_embedding_modules.py:344-452` |
| `FusedEmbeddingBagCollection.forward` | `fused_embedding_modules.py:454-503` |
| `FusedEmbeddingCollection.__init__` / `forward` | `fused_embedding_modules.py:586-709` / `711-768` |
| `fuse_embedding_optimizer`（子树替换） | `fused_embedding_modules.py:796-874` |
| `apply_feature_processors_to_kjt` | `fp_embedding_modules.py:22-55` |
| `FeatureProcessedEmbeddingBagCollection`（`split()` `138-148`） | `fp_embedding_modules.py:68-186` |
| 旧栈 `PositionWeightedModule` | `feature_processor.py:61-119` |
| 旧栈 `PositionWeightedProcessor`（三分支 forward） | `feature_processor.py:135-355` |
| 新栈 `PositionWeightedModule`（单 feature） | `feature_processor_.py:61-129` |
| `get_weights_list`（device 同步注释 `173-183`） | `feature_processor_.py:163-188` |
| 新栈 `PositionWeightedModuleCollection` | `feature_processor_.py:198-292` |
| `PermuteMultiEmbedding` | `regroup.py:37-119` |
| `KTRegroupAsDict`（`_init_fbgemm_regroup` `199-214`） | `regroup.py:139-277` |
| `module_init`（三条断言） | `regroup.py:285-301` |
| `_kt_regroup_arguments`（jump 机制 `444-459`） | `torchrec/sparse/jagged_tensor.py:404-485` |
| `_apply_functions_after_first_forward` | `lazy_extension.py:24-38` |
| `lazy_apply` | `lazy_extension.py:41-93` |
| `LazyModuleExtensionMixin`（`_infer_parameters` `162-185`，`_call_impl` `188-256`） | `lazy_extension.py:100-258` |
| `Perceptron` / `MLP` | `mlp.py:18-80` / `83-193` |
| `CrossNet` / `LowRankCrossNet` / `VectorCrossNet` / `LowRankMixtureCrossNet` | `crossnet.py:21-91` / `94-183` / `186-262` / `265-440` |
| `DeepFM` / `FactorizationMachine` | `deepfm.py:36-131` / `134-215` |
| `SwishLayerNorm` | `activation.py:20-59` |
| `tower_input_params` / `EmbeddingTower` / `EmbeddingTowerCollection` | `embedding_tower.py:22-36` / `39-83` / `86-150` |
| `_maybe_quint4x2_to_int8` | `utils.py:26-61` |
| `SequenceVBEContext` / `_vbe_reindex` | `utils.py:64-77` / `255-282` |
| `_GatherRowsSaveShape` | `utils.py:285-304` |
| `construct_jagged_tensors` | `utils.py:307-407` |
| `construct_packed_jagged_tensors` | `utils.py:410-459` |
| `construct_jagged_tensors_inference` | `utils.py:482-529` |
| `jagged_index_select_with_empty` | `utils.py:539-554` |
| `deterministic_dedup` | `utils.py:557-575` |
| `reset_module_states_post_sharding` | `utils.py:578-592` |
| `make_hash_zch_buckets_non_persistent` | `utils.py:622-649` |
| `ObjectPool[T]` | `object_pool.py:18-36` |
| `TensorPool`（`update_unique` 竞争警告 `144-162`） | `tensor_pool.py:28-165` |
| `KeyedJaggedTensorPool` | `keyed_jagged_tensor_pool.py:77-317` |
| `KeyedJaggedTensorPoolLookup` 及 3 个实现 / `TensorPoolLookup` 及 2 个实现 | `object_pool_lookups.py:28-755` |
| `sorted_index_select` 设计说明 | `sorted_index_select.py:10-31` |
| `sorted_index_select` / `sorted_index_select_fp32` / `maybe_sorted_index_select` | `sorted_index_select.py:484-520` / `601-608` / `611-624` |
| `ManagedCollisionModule`（抽象方法 `257-343`） | `mc_modules.py:185-343` |
| `ManagedCollisionCollection`（forward `413-454`） | `mc_modules.py:346-528` |
| `MCHEvictionPolicy` / LFU / LRU / DistanceLFU | `mc_modules.py:537-645` / `647-737` / `739-873` / `875-1035` |
| `MCHManagedCollisionModule` | `mc_modules.py:1070-1514` |
| `BaseManagedCollisionEmbeddingCollection` | `mc_embedding_modules.py:31-122` |
| `McEmbeddingCollectionAdapter` / `McEmbeddingBagCollectionAdapter` | `mc_adapter.py:36-148` / `150-266` |
| `TrainInputMapper` / `HashZchManagedCollisionModule`（remap `762-950`） | `hash_mc_modules.py:108-216` / `222-1281` |
| `HashZchEvictionPolicyName` / `HashZchEvictionModule` | `hash_mc_evictions.py:22-43` / `219-255` |
| `ScalarLogger` | `hash_mc_metrics.py:80-369` |
| `GenericITEPModule`（forward `518-563`） | `itep_modules.py:78-953` |
| `ITEPEmbeddingBagCollection` / `ITEPEmbeddingCollection` | `itep_embedding_modules.py:24-85` / `88-148` |
| `PECEmbeddingCollection` | `pec_embedding_modules.py:26-101` |
| `_GradCheck` / `DebugEmbeddingCollection` / `DebugEmbeddingBagCollection` | `debug_embedding_modules.py:23-43` / `46-130` / `133-221` |
| `PruningLogger` / `PruningLoggerDefault` | `pruning_logger.py:23-33` / `36-49` |
| sharder 消费 `embedding_bag_configs()` | `torchrec/distributed/embeddingbag.py:269-334` |
| sharded EBC 构造（skip-grad-sync + configs） | `torchrec/distributed/embeddingbag.py:740-784` |
| planner 读 `is_weighted()` / `module_pooled()` | `torchrec/distributed/planner/types.py:1445-1448` / `1510-1526` |
| `ModuleShardingMixIn.shardings`（sharded 侧） | `torchrec/distributed/embedding_types.py:438-445` |

---

## 12. 待验证与未解决问题

### 12.1 环境限制导致的未验证项

- **【待验证】本次分析无法做运行验证**。执行 `import torchrec` 即失败：`ModuleNotFoundError: No module named 'fbgemm_gpu'`（触发于 `torchrec/distributed/types.py:32`）。因此本文档**全部结论均为【源码确认】或【设计推断】**，没有任何【运行验证】项。下列内容需要 fbgemm_gpu 环境才能确认：
  - EBC/EC 的 `state_dict` 实际 key 字符串（本文基于 `nn.ModuleDict` 结构与 sharded 侧的 `prefix + table_name + ".weight"` 断言推断）。
  - `process_pooled_embeddings` 在 `inverse_indices` 非空时的实际输出 shape。
  - `sorted_index_select` 各 Triton kernel 在 gfx950 / CUDA 上的实际加速比。
  - `FusedEmbeddingBagCollection` 与 `EmbeddingBagCollection` 的数值一致性（`torchrec/modules/tests/test_fused_embedding_modules.py` 应覆盖）。
- **【待验证】`data_type_to_dtype(INT4) → torch.quint4x2` 的 `.itemsize`**。`VirtualTableEvictionPolicy.init_metaheader_config` 用 `16 // data_type_to_dtype(data_type).itemsize`（`embedding_configs.py:197`）。若 `torch.quint4x2.itemsize` 为 1（按 packed byte 计），meta header 长度为 16；若为 0.5 语义则不同。需要运行时确认。

### 12.2 需要与 sharded 侧对照确认的问题

- **【待验证】EC `reset_parameters()` 从不在 `__init__` 调用**（`embedding_modules.py:492-495` vs `575-590`）是否有意为之。EBC 在 `__init__` 末尾调（`embedding_modules.py:254`）。若 EC 也应调用，则 meta device 下的短路语义会与 EBC 不同，需确认 sharded EC 的初始化路径是否依赖 `reset_parameters()`。
- **【待验证】未分片 EBC 把 `BF16` 降为 `fp16`**（`embedding_modules.py:223-227`）是否会导致 unsharded↔sharded 的精度对比测试误判。`torchrec/modules/tests/test_embedding_modules.py` 中是否有 BF16 用例需要确认。
- **【待验证】`mark_data_parallel_skip_grad_sync` 的实际生效路径**。写入侧在 `embedding_modules.py:35-49`，读取侧在 `torchrec/distributed/embeddingbag.py:763-766`。但 EC 侧（`torchrec/distributed/embedding.py`）是否也读取该标记，需要确认（本文只确认了 EBC 侧）。

### 12.3 明确的代码缺陷（建议修复）

1. **裸 `raise`**：`feature_processor.py:179-181`、`feature_processor_.py:204-206`。应为 `raise ValueError(f"max_feature_length must be > 0, got {length}")`。
2. **`assert ValueError, "..."`**：`mlp.py:179-182`。应为 `raise ValueError(...)`。
3. **断言文案与条件不符**：`mc_modules.py:1124`（注释 "must be > 1"，断言 `> 0`）。
4. **`PermuteMultiEmbedding` 未初始化时静默返回**：`regroup.py:110-112`。建议至少 `logger.warning` 一次。

### 12.4 需要进一步阅读才能定论的问题

- **【待验证】`HashZchManagedCollisionModule.remap` 的完整语义**（`hash_mc_modules.py:762-950`，近 200 行）。本文只确认了入口签名、只读后缀处理（`798-803`）、eviction 模块调用（`809-814`）、dedup 路径（`818-822`）与 `input_mapper` 调用（`824-827`）。opt-in / reserved slots / fresh region 等分支未逐一阅读。
- **【待验证】`GenericITEPModule` 的 pruning 触发节奏**（`itep_modules.py:543-548`）：前 10 iter 每 3 次、前 100 iter 每 30 次、前 1000 iter 每 300 次、之后每 `pruning_interval`（默认 1001）一次。这个「加速 warmup」策略的动机未在代码注释中说明。
- **【待验证】`LowRankMixtureCrossNet` 在 `num_experts == 1` 时 `gating` 未定义**（`crossnet.py:399-404` 仅在 `>1` 分支赋值，`429-438` 才使用）。当 `num_experts == 1` 时走 `else` 分支不使用 `gating`，逻辑正确，但依赖 PyTorch 的延迟绑定——若将来加分支需注意。【源码确认】+【设计推断】
- **【待验证】`itep_modules.py:69-73` 的 `torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:intraining_embedding_pruning_gpu")`** 是 Meta 内部路径，OSS 下必然 `OSError` 并被 `pass` 吞掉——因此 OSS 环境调用 `torch.ops.fbgemm.prune_embedding_tables`（`itep_modules.py:556`）会失败。ITEP 在 OSS 上是否可用需要确认。

### 12.5 关于接口边界的一处纠正

常见描述把 `shardings()` 列为 `EmbeddingBagCollectionInterface` 的方法，**这是不准确的**。`embedding_modules.py:84-104` 的接口只有 `forward` / `embedding_bag_configs` / `is_weighted` 三个抽象方法。`shardings` 是 sharded 侧的 `ModuleShardingMixIn` 属性（`torchrec/distributed/embedding_types.py:438-445`）以及量化模块的方法（`torchrec/distributed/quant_embeddingbag.py:385`、`torchrec/distributed/quant_embedding.py:1094`）。【源码确认】
