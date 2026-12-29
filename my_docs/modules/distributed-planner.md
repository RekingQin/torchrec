# torchrec.distributed.planner —— 自动分片规划器

> 分析对象：`/data/ruiqinchen/torchrec`（版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`）下的 `torchrec/distributed/planner/` 全量源码。
> 结论标注约定：**【源码确认】**=已用 Read/Grep 逐行核对；**【设计推断】**=基于源码结构与注释的合理推断，非代码显式表达；**【待验证】**=需要运行环境或上游（fb 侧）代码才能确认。
> 本文档**没有【运行验证】条目**：当前环境 `import torchrec` 会因缺少 `fbgemm_gpu` 失败（`ModuleNotFoundError: No module named 'fbgemm_gpu'`），planner 的单测无法执行，所有结论均来自源码静态阅读。

---

## 1. 模块定位与设计目标

`torchrec.distributed.planner` 负责**在真正分片（sharding）之前，为稀疏（embedding）模块算出一份 `ShardingPlan`**：为每张 embedding 表选择「分片类型（sharding type）+ 计算内核（compute kernel）+ 每个 shard 落在哪个 rank」。它**不执行切分、不搬运权重**，只产出计划；后续 `DistributedModelParallel` 与各 `ModuleSharder` 消费该计划。【源码确认】`torchrec/distributed/planner/__init__.py:9-21` 的模块 docstring 明确写了这一点（"provides the specifications necessary for a module to be sharded"）。

核心设计目标（均可在源码中找到对应实现）：

| 目标 | 实现载体 |
| --- | --- |
| 穷举候选方案 | `EmbeddingEnumerator`（`enumerators.py:90`） |
| 为每个候选估算 perf / storage | `estimator/`（perf）、`shard_estimators.py`（storage） |
| 估算峰值内存、剔除会 OOM 的方案 | `StorageReservation` + `Partitioner` 的 `fits_in` 判定（`types.py:178-179`、`partitioners.py:438`） |
| 在组合空间中搜索最优 | `Proposer` 家族（`proposers.py`）+ `_search` 主循环（`planners.py:1368`） |
| 高度可定制 | `ParameterConstraints`（`types.py:1645`）+ 四个抽象接口（`types.py:1921-2115`） |
| 多 rank 一致 | `collective_plan`（`planners.py:675`、`planners.py:895`） |
| 可观测 | `EmbeddingStats`（`stats.py:150`）、`EventLoggingHandler`、executor 的 `ShardingPlanResult` |

**两层 API**（容易被忽略但很重要）【源码确认】：

1. **规划器本体**：`EmbeddingPlannerBase` / `EmbeddingShardingPlanner`（`planners.py:596`、`planners.py:773`），直接 `plan(module, sharders)` 或 `collective_plan(module, sharders, pg)`。
2. **编排层**：`ShardingPlannerAPI`（`api.py:48`）+ `DefaultPlannerExecutor`（`executor.py:177`）+ `PlannerProvider`（`provider.py:94`）+ `PlanReporter`（`reporter.py:27`）。它把「拓扑构建 → 存储预留 → planner 构造 → 运行 → 结果聚合 → 广播」标准化，支持**多 SKU 扫描（dry run）**：`ProductionPlannerOrchestrator`（`api.py:287`）只规划一个 SKU，`DryRunOrchestrator`（`dry_run/api.py:20`）遍历 `request.sku_list`。

---

## 2. 目录与文件组织

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `planners.py` | 1605 | 规划器本体：`to_sharding_plan`、三项 plan 校验、`extract_plan`、`EmbeddingPlannerBase`、`EmbeddingShardingPlanner.plan/_search` |
| `enumerators.py` | 753 | 搜索空间枚举：sharding type × compute kernel × shard 几何 |
| `proposers.py` | 983 | 5 个 proposer：Greedy / Uniform / GridSearch / DynamicProgramming / EmbeddingOffloadScaleup |
| `partitioners.py` | 857 | `GreedyPerfPartitioner`（4 种放置策略）、`MemoryBalancedPartitioner` |
| `shard_estimators.py` | 1430 | 存储估算（`EmbeddingStorageEstimator`）+ perf 估算入口（`EmbeddingPerfEstimator`，委托给 `estimator/`）+ IO 尺寸公式 + `EmbeddingOffloadStats` |
| `estimator/` | 4611 | 新版硬件可配置 perf 估算器（`estimator.py` 2124 行 / `types.py` 933 行 / `annotations.py` 1410 行 / `config.py` 114 行） |
| `storage_reservations.py` | 650 | 5 种存储预留策略 |
| `stats.py` | 1321 | `EmbeddingStats` 报表、critical path、不均衡度量 |
| `types.py` | 3496 | 全部数据结构、抽象接口、请求/结果/会话类型、planner context 指纹 |
| `provider.py` | 382 | `PlannerProvider` 协议与 OSS 默认实现（拓扑/预留/planner 组装） |
| `executor.py` | 422 | 单 SKU 执行器：物化模型、建拓扑、跑 planner、组装 `ShardingPlanResult` |
| `api.py` | 309 | 编排模板方法、多目标循环、广播进程组选择 |
| `protocols.py` | 68 | `PlannerExecutor` 协议（叶子模块，避免循环依赖） |
| `reporter.py` | 51 | `PlanReporter` 协议 + 控制台默认实现 |
| `model_arch.py` | 226 | 模型稀疏结构快照（`ModelArch`）与 hash |
| `perf_models.py` | 55 | `NoopPerfModel` / `NoopStorageModel`（plan 打分） |
| `utils.py` | 418 | `SharderData` 构建、placement、`reset_shard_rank`、`LuusJaakolaSearch` 等 |
| `constants.py` | 132 | 默认容量/带宽/经验系数 + `kernel_bw_lookup` |
| `dry_run/` | 599 | dry-run 编排器、请求/结果类型、CLI |
| `tests/` | — | 19 个测试文件（`test_planners.py`、`test_partitioners.py` 等） |

---

## 3. 核心数据结构

### 3.1 成本与资源

- **`Perf`**（`types.py:70-145`）：`fwd_compute / fwd_comms / bwd_compute / bwd_comms / input_dist_comms / prefetch_compute`。
  - `total`（`types.py:84-107`）**只累加 fwd_compute + bwd_compute + fwd_comms + bwd_comms + prefetch_compute**，**不含 `input_dist_comms`**。源码注释明确承认这是简化：prefetch 一律视为阻塞，且 per-shard 估算无法反映 overlap。
  - 手写 `__deepcopy__`（`types.py:131-145`）避免通用 deepcopy 开销，注释指出 partitioner 每次 proposal 都会复制设备，是规划热路径。
- **`Storage`**（`types.py:151-185`）：`hbm / ddr / ssd` 三层，支持 `+`、`-`、`fits_in`（`types.py:178-179`，三层都满足才算放得下）。
- **`DeviceHardware`**（`types.py:188-220`）：`rank + storage + perf`，即「拓扑中的一个 rank 当前还剩多少资源、已承担多少 perf」。

### 3.2 Topology 与硬件配置

`Topology`（`types.py:986-1264`）建模：

- `world_size`、`local_world_size`（单节点 GPU 数）、`intra_group_size = pod_size * local_world_size`（`types.py:1079-1083`，NVLink 域大小；未给 `pod_size` 时退化为 `local_world_size`）。
- 每 rank 一个 `DeviceHardware`（`types.py:1058-1070`）；`compute_device in {cpu, cuda, mtia, tpu}` 校验（`types.py:1021-1026`）；`pod_size > world_size` 直接报错（`types.py:1027-1030`）。
- 内存带宽：`hbm_mem_bw / ddr_mem_bw / ssd_mem_bw / hbm_to_ddr_mem_bw`；通信带宽走 `GeneralizedCommsBandwidth` 抽象（`types.py:261-285`），默认实现 `BasicCommsBandwidths`（`types.py:288-334`）：`ALL_REDUCE` 用 `inter_host_bw * local_world_size`（1 NIC/GPU），`world_size <= local_world_size` 用 intra，否则 inter。
- `CustomTopologyData`（`types.py:223-251`）支持异构 per-rank 容量（`hbm_cap / ddr_cap / ssd_cap`）。
- **拓扑工厂**：`TopologyFactory.create_topology`（`types.py:755-805`）按 **TrainerConfig > HardwareConfig > KernelConfig > 默认常量** 的优先级解析参数；`_add_trainer_params`（`types.py:807-876`）里 trainer 覆盖 hardware，`_warn_if_cap_override`（`types.py:878-910`）在偏差 > `_CAP_OVERRIDE_THRESHOLD = 0.05`（`types.py:66`）时告警。**直接构造 `Topology` 而非走工厂会打 warning**（`types.py:1106-1111`），注释甚至写明"otherwise, the job will fail"。
- 指纹相关：`_hash`（`types.py:1185-1221`）、`to_reproduction_dict`（`types.py:1223-1253`）、`reproduction_hash`（`types.py:1255-1264`，16 位 hex，用于 replay 漂移检测）。

### 3.3 Shard / ShardingOption

- **`Shard`**（`types.py:1270-1306`）：`size / offset` 决定张量切片；`storage`、`perf` 由 estimator 填；`rank` 由 partitioner 填（枚举阶段为 `None`）；另有 `cache_weight_bytes`（仅 `FUSED_UVM_CACHING`）与 `key_value_l1_bytes`（key-value / virtual table 的 L1 占用）。
- **`ShardingOption`**（`types.py:1315-1587`）：**一张表的一种分片方案**。关键字段：`name`、`_tensor`、`_module=(module_fqn, module)`、`input_lengths`（pooling factors）、`batch_size`、`sharding_type`、`partition_by`、`compute_kernel`、`shards`，以及 `cache_params / enforce_hbm / stochastic_rounding / bounds_check_mode / dependency / is_pooled / feature_names / output_dtype / key_value_params / num_poolings / stash_weights / num_twrw_groups / quantized_weight_dtype`。
  - 派生属性：`fqn`（`module fqn + "." + name`，`types.py:1458-1460`）、`table_identity`（`(module_fqn, table_name)`，`types.py:1462-1471`，**多 tower 模型里叶子表名会重名，必须用这个做全局 key**）、`total_storage`（`types.py:1491-1496`）、`total_perf`（`types.py:1498-1504`）、`num_shards`、`cache_load_factor`。
  - `__hash__`（`types.py:1539-1548`）= `fqn + sharding_type + compute_kernel + tuple(shards) + cache_params`，**包含 `rank`**（`Shard.__hash__` 里含 `rank`，`types.py:1292-1303`）。
  - `storage_hash()`（`types.py:1550-1564`）：`BLAKE2b(fqn|sharding_type|compute_kernel|cache_load_factor|num_shards)` 截断为 63bit，**用于从已存 plan 反查枚举出的 option**（不含 rank，跨进程稳定）。
  - `__deepcopy__`（`types.py:1566-1576`）**共享 `_tensor` 与 `_module`**（不深拷贝张量与模块），其余深拷。
- **`PartitionByType`**（`types.py:1590-1602`）：`DEVICE / HOST / UNIFORM / MULTI_HOST`，由 `get_partition_by_type`（`enumerators.py:694-741`）从 sharding type 映射；`TABLE_ROW_WISE` 且 `num_twrw_groups > 1` 时升级为 `MULTI_HOST`。

> **重要更正**：任务描述中提到的 `EnumeratedShardingOption` **在本仓库中不存在**（全仓 Grep `EnumeratedShardingOption` 零命中）。枚举阶段的产物就是**普通的 `ShardingOption` 列表**（`shards` 只有 `size/offset`，`rank=None`），并由 enumerator 立即调用 estimator 填上 `storage/perf`。【源码确认】

### 3.4 约束与错误

- **`ParameterConstraints`**（`types.py:1644-1853`）：`sharding_types / compute_kernels / min_partition / pooling_factors / num_poolings / batch_sizes / is_weighted / cache_params / enforce_hbm / stochastic_rounding / bounds_check_mode / feature_names / output_dtype / device_group / key_value_params / use_virtual_table / quantized_weight_dtype / num_twrw_groups`。
  - `_persistent_hash`（`types.py:1832-1843`）用于校验已存 plan；`quantized_weight_dtype` **仅在非 None 时参与 hash**（`types.py:1823-1829`），避免新增字段使历史 plan 全部失效。
  - `num_twrw_groups` 的 docstring（`types.py:1705-1778`）是一段极有价值的设计说明：TWRW 多组 vs GRID_SHARD 的通信量/每 rank 工作量/训练语义差异，并**明确承认 planner 对 GRID 的 id 流量不计入 `Perf.total`、且未设 `pooling_factors` 时假设 P=1，可能把 GRID 估得比实际便宜**。
- **`PlannerError` / `PlannerErrorType`**（`types.py:1856-1915`）：10 类错误（`INSUFFICIENT_STORAGE / STRICT_CONSTRAINTS / PARTITION / OTHER / PLANNER_INPUT_CONTEXT_MISMATCH / PLAN_LOADING_FAILED / INVALID_RANK_ASSIGNMENT / INPUT_VALIDATION / MISSING_MODULE_IN_PLAN / INVALID_COMPUTE_KERNEL`）。
- **`KeyValueL1Booking`**（`types.py:1873-1905`）：`PER_SHARD`（默认，每 shard 按整表 L1 计费，可能重复计费）vs `POST_PARTITION`（按 runtime 实际 TBE 分组的 L1 精确校验）。文档明确说明 POST_PARTITION **不是** PER_SHARD 的超集。

### 3.5 组件抽象接口

`types.py:1921-2149` 定义了全部可插拔契约：`StorageReservation`（`reserve(topology, batch_size, module, sharders, constraints) -> Topology`）、`PerfModel.rate(plan) -> float`、`ShardEstimator.estimate(sharding_options, sharder_data_map)`（**原地**写 `shard.storage/perf`）、`Enumerator.enumerate/populate_estimates`、`Proposer.load/feedback/propose`、`Partitioner.partition(proposal, storage_constraint)`、`Stats.log(...)`、`PlanLoader.load/plan_context_hash`。
另有 `SharderData`（`types.py:1605-1618`）：把 sharder 的 `fused_params`、量化通信 dtype 尺寸、`StorageUsageType` 快照成**可 pickle** 的结构，使 estimator 不必持有活的 sharder 对象。

### 3.6 编排层类型

`ShardingPlanRequest`（`types.py:2488`）、`PlannerConfig`（`types.py:2332-2443`，40+ 个影响 plan 的可序列化旋钮，带 `request_hash`）、`ShardingOptionDetail`（`types.py:2745-2814`，把选中 option 投影为可序列化行，保留 per-shard storage/perf）、`ShardingPlanResult`（`types.py:2818`）、`PlannerSessionContext`（`types.py:3048`）、`PlannerVariant` / `StorageReservationPolicy` / `TrainingFramework` 枚举（`types.py:2161-2247`）。

---

## 4. 规划流水线总览

```mermaid
flowchart TD
    A["plan(module, sharders)"] --> B["StorageReservation.reserve()<br/>返回 storage_constraint Topology"]
    B --> C["Enumerator.enumerate()<br/>候选 ShardingOption 列表"]
    C --> D{"search_space 为空?"}
    D -- 是 --> E["返回 ShardingPlan({})"]
    D -- 否 --> F{"plan_loader?"}
    F -- 有 --> G["hash 校验 + load()<br/>extract_plan() 复用 shards"]
    G --> H{"loaded_best_plan?"}
    H -- 是 --> M
    H -- 否 --> I["_search(): 逐 proposer 循环"]
    F -- 无 --> I
    I --> J["Proposer.propose() -> proposal"]
    J --> K["proposal_cache 命中?"]
    K -- 命中 --> L["直接 feedback, 下一个"]
    K -- 未命中 --> N["Partitioner.partition()<br/>填充 shard.rank, 扣减 device.storage/perf"]
    N --> O{"KeyValueL1Booking<br/>POST_PARTITION?"}
    O -- 是 --> P["_check_key_value_l1()<br/>精确 L1 校验"]
    O -- 否 --> Q["PerfModel.rate(plan)"]
    P --> Q
    Q --> R{"perf < best?"}
    R -- 是 --> S["deepcopy(plan) 存为 best_plan"]
    R -- 否 --> T["proposer.feedback(...)"]
    S --> T
    L --> T
    T --> U["reset_shard_rank(proposal)"]
    U --> J
    J -- 无 proposal --> V["统计 proposals_per_proposer"]
    V --> M["callbacks(best_plan)"]
    M --> W["to_sharding_plan()"]
    W --> X["stats.log()"]
    X --> Y["validate_modules_inclusion / rank_assignment / compute_kernels"]
    Y --> Z["返回 ShardingPlan"]
```

### ShardingOption 的字段生命周期【源码确认】

| 阶段 | `shards[i].size/offset` | `shards[i].storage / perf` | `shards[i].rank` |
| --- | --- | --- | --- |
| `enumerate()` 构造 | 由 `calculate_shard_sizes_and_offsets` 填（`enumerators.py:262-274`、`306-309`） | `None` | `None` |
| `populate_estimates()` | 不变 | perf estimator 写 `shard.perf`（`estimator/estimator.py:1792-1809`）；storage estimator 写 `shard.storage / cache_weight_bytes / key_value_l1_bytes`（`shard_estimators.py:311-319`） | `None` |
| `propose()` | 不变 | 不变 | `None`（搜索空间里的对象被直接引用） |
| `partition()` | 不变 | 不变（只读） | **填 rank**；同时扣减 `device.storage`、累加 `device.perf`（`partitioners.py:438-441`） |
| 评分后 | 不变 | 不变 | `best_plan` 是 `deepcopy`（`planners.py:1447`），保留 rank |
| 下一个 proposal 前 | 不变 | 不变 | `reset_shard_rank(proposal)` 置回 `None`（`planners.py:1483`、`utils.py:218-221`） |
| `to_sharding_plan()` | 转 `ShardMetadata` | 丢弃 | 转 `ranks=[...]` / `placement`（`planners.py:188-228`） |

> 注意：`partitioner` **不会修改传入的 `storage_constraint` Topology**，它在 `partition()` 开头重建了一份 `devices`（`partitioners.py:260-271`），因此同一 `storage_constraint` 可被多个 proposal 复用。

### 类关系

```mermaid
classDiagram
    class ShardingPlanner {
        <<torchrec.distributed.types>>
    }
    class EmbeddingPlannerBase {
        +_topology
        +_enumerator
        +_storage_reservation
        +_stats
        +_constraints
        +collective_plan()
        +hash_planner_context_inputs_str()
        +get_selected_options()
        +get_search_space()
    }
    class EmbeddingShardingPlanner {
        +_proposers: List~Proposer~
        +_partitioner: Partitioner
        +_perf_model: PerfModel
        +plan_loader: PlanLoader
        +plan()
        +_search()
        +_check_key_value_l1()
    }
    ShardingPlanner <|-- EmbeddingPlannerBase
    EmbeddingPlannerBase <|-- EmbeddingShardingPlanner

    class Enumerator { <<abstract>> +enumerate() +populate_estimates() }
    class Proposer { <<abstract>> +load() +propose() +feedback() }
    class Partitioner { <<abstract>> +partition() }
    class ShardEstimator { <<abstract>> +estimate() }
    class PerfModel { <<abstract>> +rate() }
    class StorageReservation { <<abstract>> +reserve() }
    class Stats { <<abstract>> +log() }

    EmbeddingShardingPlanner o-- Enumerator
    EmbeddingShardingPlanner o-- Proposer
    EmbeddingShardingPlanner o-- Partitioner
    EmbeddingShardingPlanner o-- PerfModel
    EmbeddingShardingPlanner o-- StorageReservation
    EmbeddingShardingPlanner o-- Stats

    Enumerator <|.. EmbeddingEnumerator
    Proposer <|.. GreedyProposer
    Proposer <|.. UniformProposer
    Proposer <|.. GridSearchProposer
    Proposer <|.. DynamicProgrammingProposer
    Proposer <|.. EmbeddingOffloadScaleupProposer
    Partitioner <|.. GreedyPerfPartitioner
    Partitioner <|.. MemoryBalancedPartitioner
    ShardEstimator <|.. EmbeddingPerfEstimator
    ShardEstimator <|.. EmbeddingStorageEstimator
    PerfModel <|.. NoopPerfModel
    PerfModel <|.. NoopStorageModel
    StorageReservation <|.. FixedPercentageStorageReservation
    StorageReservation <|.. FixedAbsoluteStorageReservation
    StorageReservation <|.. HeuristicalStorageReservation
    StorageReservation <|.. SKUAwareStorageReservation
    StorageReservation <|.. InferenceStorageReservation
    Stats <|.. EmbeddingStats
    Stats <|.. NoopEmbeddingStats
    MemoryBalancedPartitioner ..> GreedyPerfPartitioner : 内部反复调用
    EmbeddingEnumerator o-- ShardEstimator
```

---

## 5. 枚举器 / 提议器 / 分区器 / 估算器逐一剖析

### 5.1 枚举器 `EmbeddingEnumerator`（`enumerators.py:90-639`）

**构造**（`enumerators.py:104-160`）：
- `self._local_world_size = topology.intra_group_size`（`enumerators.py:114`）——**注意这里命名为 local_world_size，实际是 intra_group_size**，因为 TWRW/GRID 的分组要按 NVLink 域切。
- 默认 estimator 列表 = 工厂创建的 perf estimator + `EmbeddingStorageEstimator`（`enumerators.py:148-155`）；`DEFAULT_PERF_ESTIMATOR = "default_estimator"`（`constants.py:50`）。
- `self._has_ssd`（`enumerators.py:141`）：拓扑里没有任何 rank 有 SSD 时，**提前剔除 `KEY_VALUE` 内核**，避免用必然被 `fits_in` 拒绝的选项撑爆搜索空间（注释直接点名 `GridSearchProposer` 的 `max_proposals`）。

**`enumerate()`**（`enumerators.py:162-343`）：
1. **缓存**：`(module, sharders)` 不变时直接 `deepcopy` 上次搜索空间（`enumerators.py:178-183`）。
2. BFS/DFS 遍历模块树（默认 `pop()` 栈序；`use_exact_enumerate_order=True` 时 `pop(0)`，`enumerators.py:193-196`），按 `sharder_name(type(module))` 匹配 sharder。
3. 预计算 `is_pooled`（`enumerators.py:214`），把原先 O(N²) 的 pooling 判定降为 O(1)（注释 `enumerators.py:207-213`）。
4. 对每个 shardable parameter：
   - `_extract_constraints_for_param`（`enumerators.py:642-691`）取 `pooling_factors → input_lengths`、`min_partition → col_wise_shard_dim`、`cache_params`、`key_value_params`（后两者深拷贝）。
   - `device_group` 不匹配当前 compute device 的表直接跳过（`enumerators.py:230-232`）。
   - **双层过滤**：`_filter_sharding_types`（`enumerators.py:491-543`）× `_filter_compute_kernels`（`enumerators.py:574-639`）。
   - `calculate_shard_sizes_and_offsets`（来自 `torchrec/distributed/sharding_plan`，`enumerators.py:43`）算出每个 shard 的 `size/offset`；`ZeroDivisionError` 被包装成带完整上下文的 `ValueError`（`enumerators.py:275-287`）。
   - `dependency`：`EmbeddingTower` 用 `child_path`，`EmbeddingTowerCollection` 用 `child_path + ".tower_" + idx`（`enumerators.py:288-293`）。
5. 每张表若**没有任何候选**则 `RuntimeError`（`enumerators.py:326-332`），提示用户检查约束。
6. `populate_estimates()`（`enumerators.py:336`、`484-489`）依次跑所有 estimator。
7. 深拷贝一份作为缓存（`enumerators.py:338-342`）。

**过滤规则要点**【源码确认】：
- `GRID_SHARD` 只有用户显式在约束里写了才枚举（`enumerators.py:494-499`）；`FeatureProcessedEmbeddingBagCollection` 的行式分片（RW/TWRW/GRID）也必须显式指定（`GUARDED_SHARDING_TYPES_FOR_FP_MODULES`，`enumerators.py:83-87`）。
- `GUARDED_COMPUTE_KERNELS`（`enumerators.py:68-75`）包含 `FUSED_TRITON / TRITON_UVM / KEY_VALUE / *_VIRTUAL_TABLE`，**只有用户点名才启用**。
- `FUSED_TRITON` 存在时剔除 `FUSED`，`TRITON_UVM` 存在时剔除 `FUSED_UVM`（`enumerators.py:601-612`）；`DENSE` 与 `FUSED` 共存时剔除 `DENSE`（`enumerators.py:623-627`）。
- **顺序稳定性**：过滤时按 `allowed_sharding_types` 顺序而非集合迭代（`enumerators.py:525-532`），注释明确说明集合迭代顺序依赖 `PYTHONHASHSEED`，会让搜索空间与 context hash 在不同进程间不一致——这是多 rank 一致性的关键细节。
- 训练 sharder 的 `QUANT_UVM` 需要约束里同时给出 `INT8/INT4` 的 `quantized_weight_dtype`，否则不枚举或报错（`_training_quant_uvm_weight_dtype`，`enumerators.py:545-572`）。

其它辅助：`_extract_num_twrw_groups`（`enumerators.py:345-385`，校验 `>=1` 且 `<= world_size // intra_group_size`）、`_get_num_buckets`（`enumerators.py:387-431`，MPZCH 非均匀 bucket 需要 JK 开关）、`_get_stash_weights`（`enumerators.py:433-471`，EMS 权重暂存）。

### 5.2 提议器（`proposers.py`）

默认集合在 `planners.py:850-855`：**`[GridSearchProposer(), GreedyProposer(), GreedyProposer(use_depth=False), UniformProposer()]`**。DP 与 OffloadScaleup **不在默认集合里**。

排序键统一是 `_sharding_option_score`（`proposers.py:945-952`）：`use_depth=True` 取 `max(shard.perf.total)`（瓶颈视角），否则取 `sum`（总量视角）。

| Proposer | 行为 | 终止条件 |
| --- | --- | --- |
| `GreedyProposer`（`proposers.py:33-133`） | `load()` 按 fqn 分组并按 score 排序，初始全取 index 0；`feedback()` 找出「当前 shard 存储四元组 (max hbm, sum hbm, max ddr, sum ddr) 最大」的 fqn，将其 index+1（`proposers.py:110-133`） | 某 fqn 无下一个 option → `_current_proposal = {}`；可选 `threshold` 连续劣化提前停止（`proposers.py:99-108`） |
| `UniformProposer`（`proposers.py:136-203`） | 按 sharding type 分组，**只有覆盖全部 fqn 的 type** 才成为候选 proposal（`proposers.py:176-183`），每组取各 fqn 的最优 option | 遍历完所有 type |
| `GridSearchProposer`（`proposers.py:206-279`） | 各 fqn 的 option 做笛卡尔积（`itertools.product`，`proposers.py:252`）；总数 > `MAX_PROPOSALS = int(1e4)`（`proposers.py:30`）则**整体跳过**并打日志（`proposers.py:234-245`） | 遍历完 |
| `DynamicProgrammingProposer`（`proposers.py:286-459`） | 把「总 HBM ≤ K 下最小化总 perf」离散化为 `hbm_bins_per_device * world_size` 个 bin 做 DP（`proposers.py:393-443`），回溯出**每个 HBM 水位一个 proposal**，从高到低尝试（`proposers.py:444-455`） | 遍历完 `_proposal_list` |
| `EmbeddingOffloadScaleupProposer`（`proposers.py:471-942`） | 面向 `FUSED_UVM_CACHING`：先把 IO 开销大于省下内存的表**提升回 HBM**（`proposers.py:567-625`），再用 `LuusJaakolaSearch`（`utils.py:328`）在「可用预算」内搜索 cache 放大比例；存储用仿射模型 `bytes = clf*A + B`（`proposers.py:827-858`），预算按 `cacheability * expected_lookups` 比例分配（`proposers.py:871-942`） | `search.next()` 返回 None 或不可分区 |

另有 `proposers_to_proposals_list`（`proposers.py:955-983`）：仅适用于「静态 feedback」proposer，把所有 proposal 一次性展开并去重（供外部求解器使用，`_search` 不用它）。

### 5.3 分区器

#### `GreedyPerfPartitioner`（`partitioners.py:175-723`）

> 名字里的 "Perf" 有点误导：**默认 `sort_by=SortBy.STORAGE`**（`partitioners.py:186-190`），即大表优先；`MemoryBalancedPartitioner` 内部才用 `SortBy.PERF`（`partitioners.py:766-768`）。

`partition()`（`partitioners.py:192-337`）流程：

1. 复制一份 devices（`partitioners.py:260-271`），`hbm_per_device` 参数可整体覆盖每 rank HBM 上限（供 MemoryBalanced 二分使用）。
2. **先放 UNIFORM（RW/DP）**：`_uniform_partition`（`partitioners.py:702-723`）要求 `num_shards == len(devices)`，逐 rank 检查 `fits_in`，失败抛 `PlannerError(PARTITION)`。
3. 其余 option 按 **group** 处理：`_group_and_sort_non_uniform_sharding_options`（`partitioners.py:95-153`）以 `dependency or fqn` 为 key 分组（同一 tower 的表一起放），组内累加 `storage_sum / perf_sum`，按 `storage_sum`（或 `perf_sum`）**降序**排序；`balance_modules=True` 时先按 `-param_count` 排（小模块优先，`partitioners.py:121-122`）。
4. 按 `partition_by` 分派：
   - `MULTI_HOST` → `_multi_hosts_partition`（`partitioners.py:464-627`）：GRID_SHARD / 多组 TWRW。`num_shards % local_world_size != 0` 直接失败；host 按 perf 升序（`_sort_devices_by_perf`，`partitioners.py:40-50`）；需要 host 数 ≥ 全部 host 时循环复用 host，否则滑动窗口尝试（`partitioners.py:553-570`）；TWRW 额外保证 rank 唯一（`partitioners.py:579-589`）；成功才写回 devices（`partitioners.py:606-618`）。
   - `HOST` → `_cohost_partition`（`partitioners.py:629-687`）：找一个 host 能整体容纳该 group 的 `storage_sum`，组内 TWRW 走 uniform、TCW 走 device partition。
   - `DEVICE` → `_device_partition`（`partitioners.py:424-462`）：最小堆按 `(perf.total, rank % local_world_size, rank)` 排序（`OrderedDeviceHardware.__lt__`，`partitioners.py:156-172`，用 local rank 做 tie-break 避免压垮单 host DDR）；逐 shard 从堆顶取能放下的 device；放不下时把堆顶暂存到 `tmp_heap`，最后按 `bulk_heapify_threshold = 0.25` 决定逐个 push 还是整体 heapify（`partitioners.py:455-462`）；全堆都不行则 `PlannerError(PARTITION)`。
   - `COLUMN_WISE + key_value` 走专用 `_column_wise_device_partition`（`partitioners.py:349-422`）：**强制每个 shard 落在不同 rank**。
5. `MULTI_HOST`/`HOST` 分支会让 device 堆失效，置 `minheap_devices = None` 强制重建（`partitioners.py:294-303`、`655-657`）。

#### `MemoryBalancedPartitioner`（`partitioners.py:726-857`）

在「perf 最多劣化 `tolerance`（默认 0.02）」的前提下**最小化每 rank 峰值 HBM**：
1. 先跑一次 `GreedyPerfPartitioner(sort_by=PERF)` 得到 baseline，记录 `original_plan_perf` 与各 rank HBM（`partitioners.py:765-793`）。
2. 搜索区间：`min = max(平均 HBM, 最大单 shard HBM)`，`max = baseline 的最大 rank HBM`（`partitioners.py:795-802`）。
3. 二分（最多 `max_search_count=10` 次，区间宽度 < 10MB 停）：每次用 `mid_hbm_per_device` 覆盖每 rank HBM 上限重跑贪心；perf 超出 tolerance 则抬高下界，PlannerError 也抬高下界，否则接受并压低上界（`partitioners.py:804-854`）。
4. 最终把最佳 rank 分配写回 `default_plan`（`_apply_shards_assignment`，`partitioners.py:856`）。

### 5.4 估算器

**perf**：`shard_estimators.EmbeddingPerfEstimator`（`shard_estimators.py:74-129`）是薄壳，委托 `EmbeddingPerfEstimatorFactory.create(DEFAULT_PERF_ESTIMATOR, ...)`（`shard_estimators.py:97-103`），并在返回后用 `_validate_perf` 断言无 NaN/负值（`shard_estimators.py:122-129`、`734-757`）。真正的实现在 `estimator/estimator.py`（见第 6 节）。

**storage**：`EmbeddingStorageEstimator`（`shard_estimators.py:132-319`）逐 option 汇总 `cache_load_factor`（option 优先，回退 sharder `fused_params`）、`num_poolings`、`batch_sizes`、`key_value_params`、`weight_init_on_cpu`、`quantized_weight_dtype` 等，然后调用 `_calculate_shard_storages_and_cache_sizes`，把 `storage / cache_weight_bytes / key_value_l1_bytes` 写回每个 shard（`shard_estimators.py:311-319`）。

### 5.5 规划主循环 `_search`（`planners.py:1368-1505`）

```
for proposer in proposers: proposer.load(search_space, enumerator)
start = time.time()
for proposer in proposers:
    proposal = proposer.propose()
    while proposal:
        if timeout and elapsed > timeout: break            # planners.py:1405-1411
        key = tuple(sorted(map(hash, proposal)))           # planners.py:1412
        if key in proposal_cache: feedback(cache) ; continue  # planners.py:1413-1423
        try:
            plan = partitioner.partition(proposal, storage_constraint)
            (可选) _check_key_value_l1(...)
            perf_rating = perf_model.rate(plan)
            if perf_rating < best: best_plan = deepcopy(plan)
            proposal_cache[key] = (True, plan, perf_rating)
            feedback(partitionable=True, plan, perf_rating)
        except PlannerError as e:
            last_planner_error = e; last_proposal = copy.copy(proposal)
            lowest_storage = min(lowest_storage, 当前 proposal 总 storage)
            proposal_cache[key] = (False, proposal, None)
            feedback(partitionable=False, plan=proposal)
        reset_shard_rank(proposal)
        proposal = proposer.propose()
```

要点【源码确认】：
- **超时从 proposer 加载完成之后开始计时**（`planners.py:1393`），且是**每个 proposer 独立 break**，不是全局终止（`planners.py:1405-1411`）。POST_PARTITION 双搜索时「每次搜索都拿到完整 timeout」（`planners.py:1072-1077`）。
- **proposal 去重缓存**（`planners.py:1386-1389`、`1412-1423`）：key 用 `hash(ShardingOption)`（此时 rank 均为 None），命中则直接回放上次结果，不重复 partition。
- best plan 选取标准：**`perf_rating` 最小**（`planners.py:1445-1449`），默认 `NoopPerfModel` = 所有 rank 上 perf 之和的最大值（`perf_models.py:29-36`），即「瓶颈 rank」。
- 失败时记录**最小总存储** `lowest_storage`（`planners.py:1461-1474`），用于最终判定是「存储不足」还是「约束过严」。
- 每个 proposer 的 proposals/plans/cache_hits/timed_out 汇总进 `proposals_per_proposer`（`planners.py:1496-1503`）。

---

## 6. 成本模型与存储预留

### 6.1 perf 成本模型（`estimator/estimator.py`）

**架构**：`EmbeddingShardingPerfEvaluator` 抽象基类（`estimator/estimator.py:66`）+ 每种 sharding type 一个 evaluator（`TableWiseEvaluator:1134`、`RowWiseEvaluator:1178`、`TableRowWiseEvaluator:1340`、`DataParallelEvaluator:1543`；`ColumnWiseEvaluator` / `TableColumnWiseEvaluator` 继承 TW，`GridShardEvaluator` 继承 TWRW，`estimator/estimator.py:1635-1650`），训练/推理各一张注册表（`estimator/estimator.py:2090-2108`），由 `get_embedding_perf_sharding_evaluator`（`estimator/estimator.py:2111-2124`）分发。推理 evaluator 把 bwd compute/comms 置 0（`estimator/estimator.py:1987-2005`）。

**数据入口**：`ShardPerfContext`（`estimator/types.py:541`）是纯数据容器，由 `build_shard_perf_contexts`（`estimator/types.py:629-695`）/ `_build_contexts`（`estimator/types.py:697-870`）从 `ShardingOption + Topology + constraints + SharderData` 构造，每个 shard 一个。派生量：
- `batch_inputs = Σ input_lengths[i] * num_poolings[i] * batch_sizes[i]`（`estimator/types.py:886-892`）
- `batch_outputs`（pooled 时 `Σ min(1, il) * num_poolings * batch_sizes`，否则等于 `batch_inputs`，`estimator/types.py:911-928`）
- `num_hosts` / `num_twrw_groups`（`estimator/types.py:876-884`）
- `device_bw` 来自 `HardwarePerfConfig.get_device_bw`（`estimator/types.py:429-505`）→ 兜底 `kernel_bw_lookup`（`constants.py:53-132`）。

**核心公式**：

```
fwd_compute = ( c_in*input_read_size + c_lookup*lookup_size
              + c_out*output_write_size + c_hash*hash_size ) * block_penalty / device_bw
```
（`_default_fwd_comp`，`estimator/estimator.py:376-434`；`_compute_time`，`estimator/estimator.py:2043-2070`。若配置了 `lookup_bw`（Triton UVM 拆分），lookup 部分单独按 `lookup_bw` 计费。）

- `input_read_size` 默认 `batch_inputs * world_size * input_data_type_size`（weighted 乘 2，`estimator/estimator.py:606-636`）；RW / TWRW 先除以 divisor 再乘回 world_size（`estimator/estimator.py:1193-1209`、`1364-1378`）；DP 不乘 world_size（`estimator/estimator.py:1559-1566`）。
- `lookup_size` 默认 `batch_inputs * world_size * emb_dim * table_data_type_size`（TW 用 `max(emb_dim, 32)` 对齐 kernel，`estimator/estimator.py:554-569`、`1147-1148`）。
- `block_usage_penalty`（`estimator/estimator.py:2073-2087`）：`emb_dim >= 128 → 1.0`，`>= 64 → HALF_BLOCK_PENALTY(1.15)`，否则 `QUARTER_BLOCK_PENALTY(1.75)`（`constants.py:38-40`）；**只有 TW/CW 启用**（`use_block_usage_penalty`，`estimator/estimator.py:445-452`、`1150-1151`）。
- 默认系数全为 1.0（`estimator/config.py:44-64`），`bwd` 系数为 `None` 时走 legacy 路径。

```
bwd_compute = fwd_compute * bwd_compute_multiplier           # 默认 2.0
           (+ 若配置了 bwd 系数则走系数公式)
           * weighted_feature_bwd_compute_multiplier          # weighted 时
           + (weighted ? fwd_compute * WEIGHTED_KERNEL_MULTIPLIER : 0)
```
（`_default_bwd_comp`，`estimator/estimator.py:485-552`；`_compute_bwd_grad_indice_weights_kernel`，`estimator/estimator.py:683-707`）

**通信**（`_compute_collective_comms`，`estimator/estimator.py:76-110`：`output_size / comms_bandwidths.get_bw(...)`）：

| Sharding type | fwd comms | bwd comms |
| --- | --- | --- |
| TABLE_WISE / COLUMN_WISE / TABLE_COLUMN_WISE | 单层 ALL_TO_ALL（`estimator/estimator.py:1153-1163`） | 单层 ALL_TO_ALL（`estimator/estimator.py:1165-1175`） |
| ROW_WISE | 单层 REDUCE_SCATTER（`estimator/estimator.py:1302-1312`） | ALL_GATHER + batched copy（`estimator/estimator.py:1314-1334`） |
| TABLE_ROW_WISE / GRID_SHARD | 组内 REDUCE_SCATTER（world=intra_group_size）+ 组间 ALL_TO_ALL（仅 `num_twrw_groups > 1`）（`estimator/estimator.py:1447-1490`） | 组间 ALL_TO_ALL + 组内 ALL_GATHER + batched copy（`estimator/estimator.py:1492-1536`） |
| DATA_PARALLEL | 0（`estimator/estimator.py:1578-1581`） | 梯度 ALL_REDUCE（NCCL ring 公式 `size*(2n-1)/n/bw`，跨多节点时 ×2）+ optimizer kernel（`estimator/estimator.py:1583-1618`） |

- **batched copy**：`output_size * BATCHED_COPY_PERF_FACTOR(2.455) / device_bw`（`estimator/estimator.py:112-131`）。
- **`input_dist_comms`**（`_default_input_dist_comms`，`estimator/estimator.py:1029-1093`）：`(batch_inputs/divisor + batch_lengths) * world_size * input_data_type_size / ALL_TO_ALL bw`；受 `is_planner_per_shard_input_dist_estimate_enabled()` 开关控制，关闭时按老行为（全部 id、不含 lengths）。**DP 返回 0**（`estimator/estimator.py:1629-1632`）。**注意：`Perf.total` 不含该项**，因此它只影响直接读 `input_dist_comms` 的消费者。
- **`prefetch_compute`**（`_default_prefetch_comp`，`estimator/estimator.py:744-915`）：仅 `FUSED_UVM_CACHING` 且有 cache stats 时，`expected_cache_fetches * emb_dim * table_data_type_size / hbm_to_ddr_mem_bw`；divisor：TW=1、RW=world_size、TWRW=intra_group_size*num_twrw_groups（`estimator/estimator.py:1336-1337`、`1538-1540`）。可选线性回归公式（需 `@prefetch_coefficient` 系数，否则报错）。

**汇总**：`compute_perf`（`estimator/estimator.py:1099-1130`）产出六元组 `Perf`；`EmbeddingPerfEstimator.estimate`（`estimator/estimator.py:1737-1811`）逐 shard 调用，并支持 `config.post_process_perfs`（`estimator/types.py:403-427`，默认恒等，供不均匀分片惩罚等扩展）。训练 sharder 的 `QUANT_UVM` 表按**推理** evaluator 计价（无 backward，`estimator/estimator.py:1780-1791`）。

**带宽查表 `kernel_bw_lookup`**（`constants.py:53-132`）：按 `(device, kernel)` 返回带宽，例如 `("cuda","fused") = hbm_mem_bw`、`("cuda","fused_uvm") = hbm_to_ddr_mem_bw / 10`、`("cuda","fused_uvm_caching") = (clf*hbm + (1-clf)*hbm_to_ddr)/10`、`("cuda","key_value") = ssd_mem_bw`；prefetch pipeline 开启时 `FUSED_UVM_CACHING` 按 `FUSED` 计（`constants.py:125-130`）。默认值：`HBM_CAP=32GB / DDR_CAP=128GB / SSD_CAP=2TB`，`HBM_MEM_BW≈897GB/s`、`DDR_MEM_BW≈51GB/s`、`HBM_TO_DDR_MEM_BW≈32GB/s`、`INTRA_NODE_BANDWIDTH≈600GB/s`、`CROSS_NODE_BANDWIDTH≈12.5GB/s`（`constants.py:16-32`）。

### 6.2 storage 成本模型（`shard_estimators.py`）

主函数 `_calculate_shard_storages_and_cache_sizes`（`shard_estimators.py:459-667`）：

```
shard.storage = Storage(
  hbm = hbm_specific_size + calculate_pipeline_io_cost(...)   # 仅 cuda/mtia/tpu
  ddr = ddr_specific_size (+ input+output 当 compute_device == "cpu" 且非推理)
  ssd = ssd_specific_size  仅 KEY_VALUE 内核
)
```

组成项：
1. **IO 尺寸**（`_calculate_shard_io_sizes`，`shard_estimators.py:760-842`）：按 sharding type 分派到 DP/TW/CW/RW/TWRW 五个公式（`845/876/907/943/989`），并用 `_validate_io_sizes` 断言无 NaN/负（`705-731`）。要点：TW/CW 的 input 乘 `world_size`（全 batch 的 id 都要发到该表所在 rank）；RW 除以 `world_size`；TWRW 除以 `len(shard_sizes)`，GRID 除以 `local_world_size`（`shard_estimators.py:1003-1007`）；pooled 输出 `Σ min(1, il) * num_poolings * batch_sizes`，非 pooled 等于 batch_inputs。
2. **权重**：`compute_storage_usage(tensor, device, kernel, storage_usage_type)`（`shard_estimators.py:503-505`）→ `_calculate_tensor_sizes` 按 `storage * prod(size)/prod(shape)` 分摊（DP 不分摊，`shard_estimators.py:1239-1249`）。
3. **优化器状态**：`_get_optimizer_multipler`（`shard_estimators.py:1288-1301`）：SGD→0、Adam→2、RowWiseAdagrad→`1/emb_dim`、其它→1。
4. **cache 辅助状态**：`_calculate_cache_aux_state_sizes`（`shard_estimators.py:1252-1270`）= `rows * (4 + clf*16)` 字节（cache_index_table_map + lxu_cache_state + lru_state）。
5. **UVM caching**：`hbm_storage = round(ddr_storage * caching_ratio)`（`shard_estimators.py:509-511`），`cache_weight_bytes` 单独记录（`513-522`）。
6. **pipeline IO 成本**（`calculate_pipeline_io_cost`，`shard_estimators.py:322-362`）：`TRAIN_SPARSE_DIST` = `2*input + output(可选)`；`TRAIN_PREFETCH_SPARSE_DIST` = `3*input + (1+6/passes)*prefetch + output(可选)`；兜底 `input + output`；推理返回 0。注释直言这些是"magic number"，来自 memory snapshot 的启发式分析。
7. **key-value / virtual table L1**：`_calculate_key_value_l1_cache_sizes`（`shard_estimators.py:426-456`）= `min(max_l1_cache_size*1MB, ceil(rows*kv_cache_load_factor*element_size*dim))`，**按整表算、每个 shard 都记一份**（这正是 `KeyValueL1Booking.PER_SHARD` 可能重复计费的根源）；此时 ddr 归零（`shard_estimators.py:593-612`）。
8. **`weight_init_on_cpu`**（`_maybe_charge_weights_to_ddr`，`shard_estimators.py:1156-1236`）：全精度权重记 DDR，HBM 记量化后字节；结果为负则报错。
9. **训练 sharder 的 `QUANT_UVM`**：HBM 归零，DDR 用 `_calculate_intnbit_weight_sizes`（`shard_estimators.py:1120-1153`，按 FBGEMM 行对齐 16B、表对齐 128B 精确计算）。

### 6.3 存储预留（`storage_reservations.py`）

预留 = 在拓扑上「先扣掉非 embedding 部分」，返回一个新的 `Topology`（`storage_constraint`）供 partitioner 使用。

| 策略 | 预留内容 | 定位 |
| --- | --- | --- |
| `FixedPercentageStorageReservation` | `percentage * HBM` | `storage_reservations.py:197-231` |
| `FixedAbsoluteStorageReservation` | 每 rank 固定字节（`max(0, hbm - bytes)`） | `storage_reservations.py:234-267`、`140-142` |
| `HeuristicalStorageReservation`（planner 默认） | `percentage * HBM` + dense（`6.0 * 参数`）+ KJT（`Σbatch_inputs * 8B * 20`）；扣到负则 `PlannerError(INSUFFICIENT_STORAGE)` 并给出 4 条建议 | `storage_reservations.py:477-581` |
| `SKUAwareStorageReservation` | `model_base_bytes`（或 `margin_bytes`，锚定 home SKU）+ live KJT + `runtime_overhead_bytes`；目标是跨 SKU 稳定 | `storage_reservations.py:269-475` |
| `InferenceStorageReservation` | dense（multiplier=1）+ KJT（multiplier=1）+ percentage | `storage_reservations.py:584-650` |

- 预留会 `deepcopy(topology)`（`storage_reservations.py:212`、`526` 等），**不污染原拓扑**；`last_reserved_topology` 供 context 指纹使用。
- `HeuristicalStorageReservation` 构造时已发 `FutureWarning`（`storage_reservations.py:499-507`），官方建议改用 `FixedPercentageStorageReservation` 或显式传 `dense_tensor_estimate`（dry run 下张量未物化，dense 会被高估）。
- dense 计算：`_get_dense_tensor_size = _get_module_size(module, 6.0) - Σ shardable modules`（`storage_reservations.py:58-69`），6.0 = 参数 + 优化器(~2x) + DDP(~3x)（注释 `storage_reservations.py:494-496`）。
- OSS `DefaultPlannerProvider.build_storage_reservation`（`provider.py:193-236`）支持 `HEURISTICAL / FIXED_PERCENTAGE / INFERENCE`；`SKU_AWARE` 在 OSS provider 里**尚未实现**（`provider.py:233-236` 抛 `NotImplementedError`，`types.py:2246-2247` 注释亦称"planned"），但 `SKUAwareStorageReservation` 类本身已存在。

---

## 7. collective_plan 多 rank 一致性机制

### 7.1 基本机制：rank 0 规划 + 对象广播

`EmbeddingShardingPlanner.collective_plan`（`planners.py:894-929`）与基类版本（`planners.py:674-709`）逻辑相同：

```python
return invoke_on_rank_and_broadcast_result(pg, 0, self.plan, module, sharders)
```

`invoke_on_rank_and_broadcast_result`（`torchrec/distributed/collective_utils.py:47-74`）：
- 只有 `pg.rank() == rank` 的进程真正执行 `func`（即 `plan()`）；其余进程填 `None`。
- `pg.size() > 1` 时用 `dist.broadcast_object_list(object_list, group_src=rank, group=pg)` 广播（`collective_utils.py:71-73`）——注释特别说明用 `group_src` 而非 `src`，因为 `rank` 是**组内 rank**，两者仅在默认组时才一致。
- 因此**各 rank 拿到的 `ShardingPlan` 是同一份 pickle 对象**，天然一致；不需要每个 rank 各自搜索。

```mermaid
sequenceDiagram
    participant R0 as rank 0
    participant PG as ProcessGroup
    participant Rn as rank 1..N-1

    R0->>R0: storage_reservation.reserve()
    R0->>R0: enumerator.enumerate()
    R0->>R0: proposers.load() + _search()
    R0->>R0: partition + perf_model.rate()
    R0->>R0: to_sharding_plan() + validate*
    R0->>PG: broadcast_object_list([ShardingPlan], group_src=0)
    PG-->>Rn: ShardingPlan（同一对象）
    Note over R0,Rn: 只有 rank 0 产生 stats / sharding_options 明细<br/>executor: is_planning_rank = (pg is None or pg.rank()==0)
```

### 7.2 为什么「只在 rank 0 搜」还不够：确定性细节

即使只在一个 rank 搜索，搜索空间与 hash 仍需跨进程可复现（否则 plan 缓存、dry-run 复现会失效）。源码里的保障：

- 枚举顺序与过滤顺序确定（`enumerators.py:525-532` 显式避免 set 迭代顺序受 `PYTHONHASHSEED` 影响）。
- `ShardingOption.storage_hash()`（`types.py:1550-1564`）用 BLAKE2b 而非 Python `hash()`，跨进程稳定。
- planner context 指纹用 SHA256（`hash_sha256_to_int/str`，`types.py:3243-3260`），且容量按 100GB 取整（`_topology_hash_components`，`types.py:3281-3333`），避免驱动/OS 细微差异导致 cache miss。
- `intra_group_size` 携带 `pod_size`，MAST 会在 NVL72 上按放置解析，hash 它会导致 key 每次运行都变；因此提供 `canonicalize_intra_group_size` 开关，把与 plan 无关的 `intra_group_size` 归一为 `local_world_size`（`types.py:3263-3278`、`3397-3404`）。

### 7.3 plan_loader：加载既有 plan

`planners.py:1036-1064`：
1. `hash_planner_context_inputs_str()`（`planners.py:728-743`）算当前 context 指纹；`PlannerContextFingerprintError`（`types.py:3446`）时只 warning 并**重新规划**（`planners.py:1039-1044`）。
2. `_loader_plan_validation`（`planners.py:1581-1605`）：指纹不一致直接 `PlannerError(PLANNER_INPUT_CONTEXT_MISMATCH)`。
3. `plan_loader.load()` 返回 `Dict[storage_hash, ShardingOption]`（接口 `types.py:2118-2149`）。
4. `extract_plan`（`planners.py:463-516`）：用 `storage_hash` 把已加载的 `shards`（含 rank）嫁接到当前枚举出的 option 上；发现重复 hash 或覆盖不全都抛 `PlannerError(PLAN_LOADING_FAILED)`。
5. 成功则 `best_plan = deepcopy(loaded_best_plan)`，**跳过整个搜索**（`planners.py:1059-1064`），`plan_source="loaded"`（`planners.py:1173`）。

### 7.4 编排层的广播组选择

`ShardingPlannerAPI._get_broadcast_pg`（`api.py:255-284`）：优先用调用方注入的 `broadcast_pg`（APF 传 Gloo 控制组，因为 **NCCL 的 object broadcast 在某些 SKU（如 GB300）上会损坏**，`api.py:271-278`），否则 `dist.is_initialized()` 时用 `dist.group.WORLD`，离线/单 rank 返回 `None`（executor 走本地 `plan()`，`executor.py:303-306`）。**API 层从不初始化进程组**（`api.py:262-269`）。

**只有 `ShardingPlan` 被广播**；`ShardingPlanResult` 的明细（`sharding_options`、峰值估算、solve time）只在 rank 0 产生，非 0 rank 的这些字段为空/0（`api.py:103-108`、`executor.py:360-366`）。

---

## 8. 失败处理、超时与回退

### 8.1 单 proposal 失败

`partition()` 抛 `PlannerError(PARTITION / INSUFFICIENT_STORAGE)`（如 `partitioners.py:448-454`、`364-368`、`530-534`），被 `_search` 捕获（`planners.py:1457-1480`）：记录 `last_planner_error`、`last_proposal`（浅拷贝）、更新 `lowest_storage`、写 `proposal_cache` 负样本、给 proposer 负反馈，**继续下一个 proposal**。

### 8.2 超时

`timeout_seconds`（`planners.py:668-670` 校验必须为正）在 `_search` 里按**每个 proposer** 判定（`planners.py:1405-1411`），超时只 break 当前 proposer，已得的 best plan 保留；`proposals_per_proposer[...]["timed_out"]=True`（`planners.py:1502`）。因此**超时不会导致无 plan**，除非一个 proposal 都没成功。

### 8.3 无 plan 时的诊断（`planners.py:1218-1366`）

1. 打印 `stats.log(..., best_plan=last_proposal)`，并把 `last_proposal` 的所有 shard rank 置 `-1`（`planners.py:1281-1301`）——这样 `get_selected_options()` 返回的是「失败的最后一个 proposal」，语义上与「未运行」区分（`planners.py:871-874`）。
2. 按预留类型生成可读的 `no_plan_solution`（4 条建议：加卡、减模型、减 batch、放松约束），并附 `lowest_storage` / `global_storage_constraints`（`planners.py:1264-1276`）。
3. 判定：`is_storage_failure = not lowest_storage.fits_in(global_storage_constraints)` → `INSUFFICIENT_STORAGE`，否则 `STRICT_CONSTRAINTS`（`planners.py:1303-1306`）。
4. 存储不足时额外输出分层 `storage_gap`（capacity / available / required / gap）与 `exceeded_storage_tiers`（`planners.py:1323-1346`）。
5. 最终 `raise PlannerError(...)`（`planners.py:1353-1366`）。

### 8.4 成功路径的校验（`planners.py:1168-1170`）

- `validate_modules_inclusion_in_sharding_plan`（`planners.py:251-347`）：BFS 找出「有 sharder 且 `shardable_parameters()` 非空」的模块必须出现在 plan 里，否则 `MISSING_MODULE_IN_PLAN`。支持 `device_group` 过滤（`HeteroEmbeddingShardingPlanner` 用）。
- `validate_rank_assignment`（`planners.py:350-386`）：每个 shard 的 placement rank 必须非 None、非负且 `< world_size`，否则 `INVALID_RANK_ASSIGNMENT`。
- `validate_compute_kernels`（`planners.py:397-460`）：kernel 必须在 `EmbeddingComputeKernel` 中；`DENSE` 只允许配 `DATA_PARALLEL`；caching kernel 的 `cache_load_factor` 必须严格在 (0,1)；storage 不能为负，否则 `INVALID_COMPUTE_KERNEL`。

### 8.5 POST_PARTITION 的二次搜索回退

`planners.py:1078-1128`：
- 若存在会按 TBE 分组计 L1 的 key-value shard（`_is_key_value_l1_eligible`，`planners.py:536-547`），先跑一次「把这些 shard 的 L1 从 storage 里摘掉」的搜索（`_key_value_l1_left_out`，`planners.py:550-577`）；
- 只有当**没有任何 proposal 通过精确校验**时，才回退到 PER_SHARD 计费再搜一次（仍然带精确校验，`_check_key_value_l1`，`planners.py:1507-1579`）；
- 命中后把 L1 加回 best_plan 的 storage，使 stats 读到的数字与历史一致（`_add_back_key_value_l1`，`planners.py:580-593`），并把每 rank 的实际 L1/HBM 记到 `get_key_value_l1_per_rank()`（`planners.py:881-892`）；
- 校验本身任何异常都只会让**该 proposal** 失败，不中断搜索（`planners.py:1564-1568`）；溢出时抛 `PlannerError(INSUFFICIENT_STORAGE)` 并指明 rank（`planners.py:1570-1578`）。

### 8.6 编排层失败隔离

- `DefaultPlannerExecutor.run` 把 `PlannerError` 转成 `success=False` 的 `ShardingPlanResult`（携带 `planner_error_type`、`planner_failure_reason`、`solve_time_ms`），不抛异常（`executor.py:307-349`）。
- `ShardingPlannerAPI._isolate_target_errors()` 默认 `False`（生产 fail-fast），`DryRunOrchestrator` 覆盖为 `True`（多 SKU 扫描时收集失败继续，`dry_run/api.py:45-51`）。
- 可观测性全链路 fail-isolated：`reporter.build_stats` 失败则不带 sink 继续（`api.py:134-143`）、plan dump location 读取失败仅 warning（`api.py:150-158`）、search-space 捕获失败仅 warning（`executor.py:151-174`）。

---

## 9. stats 与可观测性

### 9.1 `EmbeddingStats` 报表（`stats.py:150-1003`）

`log()` 输出一张以 `#` 围边的文本表，包含：

1. **表头**：`--- Evaluated {num_proposals} proposal(s), found {num_plans} possible plan(s), ran for {run_time}s ---`（`stats.py:312-317`）。
2. **per-rank 表**（`_log_rank_mem_usage_and_perf`，`stats.py:782-853`）：列 `Rank / HBM (GB) / DDR (GB) / Perf (ms) / Input (MB) / Output (MB) / Shards`，HBM/DDR 后带占用百分比，Shards 列为 `TW: 3 RW: 5` 形式的分片类型计数。
3. **per-table 表**（`_log_sharding_plan`，`stats.py:856-1003`）：列 `FQN / Sharding / Compute Kernel / Perf (ms) / Storage (HBM, DDR, SSD) / Cache Load Factor / Sum Pooling Factor / Sum Num Poolings / Num Indices / Output / Weighted / Sharder / Features / Emb Dim (CW Dim) / Hash Size / Ranks`（有 `batch_sizes` 约束时追加一列）。
4. **compute kernel 汇总**：数量、权重字节、优化器状态字节、总估算内存（`stats.py:352-375`）。
5. **debug 段**：plan 不均衡统计（`_log_plan_imbalance_stats`，`stats.py:473`）、最大 perf/HBM 归因（`_log_max_perf_and_max_hbm`，`stats.py:518`）、存储预留明细（`_log_storage_reservation_stats`，`stats.py:658`）、不均衡表定位（`_log_imbalance_tables`，`stats.py:715`）。
6. **图例**（`stats.py:326-334`）：`Perf` 括号内依次是 `fwd_compute, fwd_comms, bwd_compute, bwd_comms, prefetch_compute`（`_format_perf_breakdown`，`stats.py:1051-1063`）。

不均衡度量（`stats.py:78-148`）：`_total_variation / _total_distance / _chi_sq_divergence / _kl_divergence` 及各自归一化版本。

**critical path**（`_calculate_critical_path`，`stats.py:1260-1297`）：假设「fwd/bwd × comms/comp 四个事件后全 rank 同步」+「同 module×sharding_type 的通信串行且组间同步」+「同 module 的计算串行」，通信取每组各 rank 的 max 再求和，计算取每 rank 的 max 再求和。

### 9.2 结构化事件

- `_observability_log_storage_and_perf`（`stats.py:1163-1202`）通过 `EventLoggingHandler.log_event` 上报 reserved percent、dense/KJT storage，以及**每 rank** 的 sparse_hbm / used_hbm / used_ddr / 六个 perf 分量 / total。
- `planners.py:980-1012` 记录存储预留与 planner 配置；`planners.py:1191-1215` 记录规划结果（`num_proposals`、`num_plans`、`total_failed_proposals`、`proposals_per_proposer`、`sharding_type_distribution`、`plan_source`、`best_perf_rating`）以及 offloading / table assignment / SSD / MPZCH / KVZCH 摘要。
- `NoopEmbeddingStats`（`stats.py:1300-1321`）用于关闭报表。

### 9.3 编排层结果

`DefaultPlannerExecutor.run`（`executor.py:204-422`）返回 `ShardingPlanResult`：`sharding_plan`、`sharding_options`（`ShardingOptionDetail` 元组）、`estimated_max_hbm_bytes / estimated_max_ddr_bytes`（`_peak_per_rank_storage`，`executor.py:41-61`）、`solve_time_ms`、`critical_path_ms / comms / comp`、`max_rank_perf / mean_rank_perf / perf_imbalance_ratio`（`_plan_quality`，`executor.py:64-127`）、`is_planning_rank`。各阶段耗时写入 `ctx.timing["topology_build|storage_reservation|planner_construction|plan_call:{sku}"]`（`executor.py:242-289`、`350-351`）。

### 9.4 dry_run 目录的作用

- `dry_run/api.py:20` `DryRunOrchestrator`：复用 `ShardingPlannerAPI.plan` 模板，遍历 `request.sku_list`，失败隔离（`_isolate_target_errors → True`），结果富化为 `DryRunResult`（带 `(request, sku)` 指纹）。
- `dry_run/types.py`：`SkuOverride`（`17`，per-SKU 覆盖 hbm/ddr/bw）、`CacheConfig`（`42`）、`DryRunRequest`（`64`，含 `fingerprint(sku)`）、`DryRunResult`（`150`）。
- `dry_run/protocols.py`：`CacheMetadata` + `PlanCache` 协议（按 `request_fingerprint` 缓存 plan，可落 Manifold）。
- `dry_run/cli.py`：离线 CLI（`build_arg_parser:42`、`main:217`），可指定 world-size / batch-size / hbm-gb / ddr-gb / 预留比例等，合成模型并跑一次规划。

### 9.5 `estimator/` 目录的作用

把 perf 估算重构成**硬件可配置**的架构：`HardwarePerfConfig`（`estimator/types.py:188`）持有系数与带宽覆盖；`annotations.py` 提供装饰器（`@forward_compute`、`@backward_compute`、`@prefetch_compute`、`@input_dist_comms`、`@fwd_comms`、`@bwd_comms`、`@output_write_size`、`@device_bw`、`@hbm_mem_bw`、`@ssd_mem_bw`、`@intra_host_bw`、`@inter_host_bw` 等，`annotations.py:240-565`）；`EmbeddingPerfEstimatorFactory.register/create`（`estimator/estimator.py:1845-1929`）按名字注册/创建，默认注册项是 `EmbeddingPerfEstimatorConfig`（`estimator/config.py:67-114`）。

---

## 10. 性能优化与设计取舍

**已实现的优化**【源码确认】：
- `Perf` / `Storage` / `DeviceHardware` 手写 `__deepcopy__`（`types.py:131-145`、`181-185`、`211-220`），注释明说 partitioner 热路径每次 proposal 都复制设备。
- `ShardingOption.__deepcopy__` 跳过 `_tensor` / `_module`（`types.py:1566-1576`），避免复制大张量与模块。
- enumerator 的搜索空间缓存（`enumerators.py:178-183`、`338-342`）与 `is_pooled` 预计算（O(N²)→O(N)，`enumerators.py:207-214`）。
- proposal 去重缓存（`planners.py:1386-1389`、`1412-1423`），跨 proposer 共享。
- `_device_partition` 的 `bulk_heapify_threshold = 0.25`（`partitioners.py:429`、`455-462`）：少量回填逐个 push，多量整体 heapify。
- `GridSearchProposer` 超过 1e4 组合直接放弃（`proposers.py:234-245`），无 SSD 时提前剔除 `KEY_VALUE`（`enumerators.py:135-141`、`614-620`）。
- `executor` 里延迟 import `stats._calculate_critical_path`（`executor.py:100-103`）以避免规划热路径付出 stats 的 import 成本。

**明确的取舍 / 已知偏差**（很多由源码注释自陈）：
- `Perf.total` **不含** `input_dist_comms`（`types.py:84-107`），因此 optimizer 的目标函数看不到 input distribution 成本；`ParameterConstraints.num_twrw_groups` docstring 更进一步承认 GRID 可能被估得比实际便宜（`types.py:1755-1778`）。
- prefetch 一律按阻塞计（`types.py:84-100`），因为无法估算 dense fwd/bwd 的 overlap。
- pipeline IO 成本是启发式 magic number（`shard_estimators.py:331-335`）。
- `HeuristicalStorageReservation` 已被官方标记为 over-tuned 且在 dry run 下高估 dense（`storage_reservations.py:499-507`）。
- `KeyValueL1Booking.PER_SHARD` 会重复计 L1，POST_PARTITION 则改变 stats 读到的 HBM 语义（`types.py:1873-1905`）。
- `MemoryBalancedPartitioner` 用 perf 换内存，但**只在单 proposal 内二分**，与 proposer 搜索正交（`partitioners.py:751-857`）。
- 搜索是「贪心 + 局部搜索」而非全局最优：`GreedyProposer` 每次只推进「当前最占内存的那张表」，可能错过组合最优（`proposers.py:110-133`）。

---

## 11. 可扩展点 / 二次开发入口

| 扩展需求 | 入口 | 说明 |
| --- | --- | --- |
| 新增 proposer | 实现 `Proposer`（`types.py:2002-2050`），传入 `EmbeddingShardingPlanner(proposer=[...])`（`planners.py:845-855`）或经 `PlannerConfig.proposer_config.kind`（`provider.py:313-351`） | `load/propose/feedback` 三件套；静态 proposer 可配合 `proposers_to_proposals_list`（`proposers.py:955`） |
| 新增 partitioner | 实现 `Partitioner.partition(proposal, storage_constraint)`（`types.py:2053-2067`） | 必须只改 proposal 与自建 devices，不能污染 `storage_constraint`；失败抛 `PlannerError(PARTITION)` |
| 新增 estimator | 实现 `ShardEstimator.estimate(sharding_options, sharder_data_map)`（`types.py:1946-1965`），放进 `EmbeddingEnumerator(estimator=[...])`（`enumerators.py:143-155`） | 原地写 `shard.storage` / `shard.perf` |
| 新增硬件 perf 配置 | `@EmbeddingPerfEstimatorFactory.register("my_hw")` + 继承 `HardwarePerfConfig`，用 `annotations.py` 装饰器覆盖带宽或计算公式（`estimator/estimator.py:1845-1870`、`annotations.py:240+`） | 也可直接 `create_with_config`（`estimator/estimator.py:1931-1969`） |
| 新增 storage reservation | 实现 `StorageReservation`（`types.py:1921-1938`），注意 `last_reserved_topology` 会被计入 context 指纹（`types.py:3379-3384`） | 在 `provider.build_storage_reservation` 里加分支（`provider.py:193-236`） |
| 换打分模型 | 实现 `PerfModel.rate(plan)`（`types.py:1941-1943`），如 `NoopStorageModel`（`perf_models.py:39-55`） | 越小越好 |
| 换 stats 落地 | 实现 `Stats.log(...)`（`types.py:2090-2115`）或 `PlanReporter.build_stats`（`reporter.py:27-38`） | OSS 默认 `EmbeddingStats`；Meta 侧注入 Manifold/Scuba sink |
| 加载既有 plan | 实现 `PlanLoader.load/plan_context_hash`（`types.py:2118-2149`），传给 `EmbeddingShardingPlanner(plan_loader=...)`（`planners.py:821`、`862`） | key 必须是 `ShardingOption.storage_hash()` |
| 换 planner 变体（LP/Manifold） | 注入自定义 `PlannerProvider`（`provider.py:94-135`），覆盖 `build_topology/build_storage_reservation/build_planner` | OSS provider 对非 OSS variant 直接 `NotImplementedError`（`provider.py:361-368`） |
| 规划后改 plan | `EmbeddingPlannerBase(callbacks=[...])`（`planners.py:625-627`、`1131-1132`） | **callbacks 之后不再重跑校验/重算 storage**（POST_PARTITION 文档亦说明，`planners.py:881-892`） |
| 扩大/收缩搜索空间 | `ParameterConstraints`（`types.py:1645`） | 约束也进 context 指纹，改动会使已存 plan 失效 |

---

## 12. 关键源码索引

| 主题 | 定位 |
| --- | --- |
| plan 入口 | `torchrec/distributed/planner/planners.py:933-1217` |
| 无 plan 诊断与抛错 | `torchrec/distributed/planner/planners.py:1218-1366` |
| 搜索主循环 `_search` | `torchrec/distributed/planner/planners.py:1368-1505` |
| 超时判定 | `torchrec/distributed/planner/planners.py:1405-1411` |
| proposal 去重缓存 | `torchrec/distributed/planner/planners.py:1412-1423` |
| best plan 选取 | `torchrec/distributed/planner/planners.py:1445-1449` |
| key-value L1 精确校验 | `torchrec/distributed/planner/planners.py:1507-1579` |
| plan_loader 校验 | `torchrec/distributed/planner/planners.py:1581-1605` |
| `to_sharding_plan` | `torchrec/distributed/planner/planners.py:174-231` |
| 三项 plan 校验 | `torchrec/distributed/planner/planners.py:251-460` |
| `extract_plan`（加载 plan 合并） | `torchrec/distributed/planner/planners.py:463-516` |
| 默认 proposer / partitioner / perf model | `torchrec/distributed/planner/planners.py:842-860` |
| `collective_plan` | `torchrec/distributed/planner/planners.py:894-929` |
| rank0 规划 + 广播 | `torchrec/distributed/collective_utils.py:47-74` |
| 枚举主流程 | `torchrec/distributed/planner/enumerators.py:162-343` |
| sharding type / kernel 过滤 | `torchrec/distributed/planner/enumerators.py:491-639` |
| `partition_by` 映射 | `torchrec/distributed/planner/enumerators.py:694-741` |
| Greedy / Uniform / Grid proposer | `torchrec/distributed/planner/proposers.py:33-279` |
| DP proposer | `torchrec/distributed/planner/proposers.py:286-459` |
| Offload scaleup proposer | `torchrec/distributed/planner/proposers.py:471-942` |
| 贪心分区主流程 | `torchrec/distributed/planner/partitioners.py:192-337` |
| device / cohost / multi-host 放置 | `torchrec/distributed/planner/partitioners.py:424-687` |
| 内存均衡分区 | `torchrec/distributed/planner/partitioners.py:726-857` |
| perf 公式（fwd/bwd/comms/prefetch） | `torchrec/distributed/planner/estimator/estimator.py:376-1130` |
| `_compute_time` / block penalty | `torchrec/distributed/planner/estimator/estimator.py:2043-2087` |
| 硬件 perf 配置与工厂 | `torchrec/distributed/planner/estimator/types.py:188-532`、`estimator/estimator.py:1823-1979` |
| 默认 perf 系数 | `torchrec/distributed/planner/estimator/config.py:44-114` |
| storage 估算主函数 | `torchrec/distributed/planner/shard_estimators.py:459-667` |
| IO 尺寸公式 | `torchrec/distributed/planner/shard_estimators.py:760-1041` |
| pipeline IO 成本 | `torchrec/distributed/planner/shard_estimators.py:322-362` |
| 存储预留 5 策略 | `torchrec/distributed/planner/storage_reservations.py:197-650` |
| stats 报表 | `torchrec/distributed/planner/stats.py:159-403`、`782-1003` |
| critical path | `torchrec/distributed/planner/stats.py:1260-1297` |
| Topology / 工厂 | `torchrec/distributed/planner/types.py:734-1264` |
| Shard / ShardingOption | `torchrec/distributed/planner/types.py:1270-1587` |
| ParameterConstraints | `torchrec/distributed/planner/types.py:1644-1853` |
| 抽象接口 | `torchrec/distributed/planner/types.py:1921-2149` |
| context 指纹 | `torchrec/distributed/planner/types.py:3243-3496` |
| 编排 API | `torchrec/distributed/planner/api.py:48-309` |
| 执行器 | `torchrec/distributed/planner/executor.py:177-422` |
| provider | `torchrec/distributed/planner/provider.py:94-382` |
| dry run | `torchrec/distributed/planner/dry_run/api.py:20-72` |
| 带宽查表 | `torchrec/distributed/planner/constants.py:53-132` |

---

## 13. 待验证与未解决问题

1. **无法运行验证**：当前环境缺 `fbgemm_gpu`，`import torchrec` 失败，planner 单测（`torchrec/distributed/planner/tests/`）全部无法执行。本文所有结论均为静态阅读，未经运行核对。【待验证】
2. **`EnumeratedShardingOption` 不存在**：任务描述中提到的该类型在本仓库无任何定义或引用，枚举产物即普通 `ShardingOption`。【源码确认，纠正输入假设】
3. **`debug_stats` 在 OSS stats 中未被使用**：`planners.py:1161-1165` 构造了 `PlanDebugStats`，`stats.py:173` 接收该参数，但 `EmbeddingStats.log` 全文未读取它（`NoopEmbeddingStats` 同样忽略）。Meta 侧的 sink 是否使用需在 fb 代码中确认。【源码确认 + 待验证】
4. **`plan_loader` 的具体实现不在本仓库**：`PlanLoader` 只是抽象接口（`types.py:2118-2149`），OSS 无实现类；`get_plan_id()` 在 `planners.py:1062`、`1596` 被 duck-type 调用，OSS 侧需自行提供。【待验证】
5. **`SKU_AWARE` 策略在 OSS provider 未接线**：`SKUAwareStorageReservation` 类已实现（`storage_reservations.py:269-475`），但 `DefaultPlannerProvider.build_storage_reservation` 对该 policy 抛 `NotImplementedError`（`provider.py:233-236`）；其 `margin_bytes`/`runtime_overhead_bytes` 由框架侧工厂解析，OSS 无法读到内部硬件注册表。【源码确认】
6. **两条默认预留比例已核对一致**：`EmbeddingPlannerBase.__init__` 默认 `heuristical_storage_reservation_percentage=0.15`（`planners.py:629`），`DefaultPlannerProvider` 用 `_DEFAULT_RESERVATION_PERCENTAGE = 0.15`（`provider.py:79`），`_DEFAULT_PARAMETER_MULTIPLIER = 6.0`（`provider.py:82`）与 `HeuristicalStorageReservation` 自身默认一致（`storage_reservations.py:496`）。注意 `provider.py` 的 `_OSS_PROPOSERS` 只暴露 `greedy / grid_search / uniform` 三种 `proposer_type`（`provider.py:86-90`），`DynamicProgrammingProposer` 与 `EmbeddingOffloadScaleupProposer` 只能通过 `proposer_config.kind`（`provider.py:342-348`）或直接注入实例使用。【源码确认】
7. **perf 模型的定量准确性**：所有系数（`BATCHED_COPY_PERF_FACTOR=2.455`、block penalty 1.15/1.75、`BWD_COMPUTE_MULTIPLIER=2` 等，`constants.py:37-44`）都标注为 empirical studies，且 `Perf.total` 忽略 input_dist 与 dense overlap；真实训练 step time 与估算的偏差需要实测标定。【设计推断】
8. **GRID_SHARD 定价缺口**：docstring 自陈 planner 可能把 GRID 估得比实际便宜（`types.py:1755-1778`），实际影响面未量化。【待验证】
9. **`uneven_sharding_perf_multiplier` 的实际作用点**：`Topology` 持有该字段并进入指纹（`types.py:1103`、`1218`），`ShardPerfContext` 未携带它，而是由 `HardwarePerfConfig.post_process_perfs`（`estimator/types.py:403-427`，默认恒等）在 estimator 侧接收。OSS 默认配置下它是否真正生效，需要一个非默认 config 才能确认。【待验证】
10. **`_search` 的超时语义**：`timeout_seconds` 是「每个 proposer 各自计时」而非全局预算，POST_PARTITION 双搜索时总耗时可能达 2× timeout；是否符合调用方预期需确认。【源码确认 + 设计推断】
