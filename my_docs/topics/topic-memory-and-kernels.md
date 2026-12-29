# 显存 / 存储层级与计算内核优化

> 版本：TorchRec 1.11.0a0（分支 `feat/learning`，commit `23ccabed`）
> 范围：embedding 权重所在的物理存储层级（HBM / UVM / DDR / SSD-KV / 虚拟表）、单 rank 显存构成与 planner 的估算口径、表分组融合（`group_tables`）与 dim bucketing、cache / prefetch 机制、训练期显存优化手段、`memory_plan`（experimental）、Triton 内核优化，以及瓶颈识别方法。
> 标签约定：**【源码确认】**= 直接读到的代码事实（给出 `文件:行号`）；**【运行验证】**= 本机实际跑过；**【设计推断】**= 基于代码的合理解读，非代码明文；**【待验证】**= 需要真实 GPU / fbgemm 环境或内部信息才能确认。
> 说明：本仓库环境未安装 `fbgemm_gpu`（`import torchrec.distributed` 直接 `ModuleNotFoundError: No module named 'fbgemm_gpu'`），因此本文**没有任何【运行验证】结论**，全部结论来自静态阅读。
> 模块级细节见：[../modules/distributed-kernels.md](../modules/distributed-kernels.md)、[../modules/distributed-planner.md](../modules/distributed-planner.md)、[../modules/distributed-sharding.md](../modules/distributed-sharding.md)、[../modules/distributed-train-pipeline.md](../modules/distributed-train-pipeline.md)、[../topics/topic-pipelining.md](topic-pipelining.md)。

---

## 0. 结论速览

| 问题 | 一句话结论 | 证据 |
| --- | --- | --- |
| 一张表放在哪一层由谁决定？ | 由 planner 选 `compute_kernel`，kernel 经 `compute_kernel_to_embedding_location` 映射到 FBGEMM 的 `EmbeddingLocation` | `torchrec/distributed/embedding_types.py:90-114`、`:174-201` |
| 单 rank 显存怎么算？ | `EmbeddingStorageEstimator` 逐 shard 累加：权重 + 优化器状态 + cache 辅助状态 + pipeline I/O（输入/输出/prefetch） | `torchrec/distributed/planner/shard_estimators.py:132-319`、`:459-667` |
| 表为什么要分组？ | 一个 TBE 内的表必须同 pooling / dtype / kernel / cache 参数 / dim bucket，分组键在 `group_tables` 里显式列出 | `torchrec/distributed/embedding_sharding.py:590-737` |
| dim bucketing 解决什么？ | UVM cache 按组内**最大** dim 分配行宽，混维会浪费 HBM 并抬高 miss rate；HBM-only 时混维会按最大 dim 分配寄存器 | `torchrec/distributed/embedding_dim_bucketer.py:31-63` |
| prefetch 何时必须开？ | 只要走 UVM-caching / KEY_VALUE / 虚拟表，lookup 的 `prefetch()` 就会检查 `prefetch_pipeline`，未开会打 error 日志（结果可能错） | `torchrec/distributed/embedding_lookup.py:811-864`、`:380-420` |
| 训练期还能怎么省显存？ | EMS/OMS memory stashing（权重/优化器状态 D2H 暂存）、`dp_fp32_grad`、`weight_init_on_cpu`、FSDP2 风格的全分片 all-gather | `torchrec/distributed/memory_stashing.py:1009-1133`、`torchrec/distributed/dp_fp32_grad.py:8-25` |
| 碎片怎么治？ | `memory_plan`（experimental）从 memory snapshot 学习每步重复出现的大分配，给出固定 arena 偏移 | `torchrec/experimental/memory_plan/planner.py:10-24` |
| Triton TBE 是什么定位？ | FBGEMM CUDA TBE 的**可移植替代**：同一份 Triton 源码跑多硬件，只有后向调参表按硬件不同 | `torchrec/distributed/triton_tbe/triton_tbe_backward_config.py:10-19` |

---

## 1. 存储层级全景

### 1.1 层级图

```mermaid
graph TB
    subgraph DEV["计算设备 (GPU)"]
        HBM["HBM<br/>EmbeddingLocation.DEVICE<br/>带宽 ~897 GB/s"]
        CACHE["HBM 软件缓存 (lxu_cache)<br/>EmbeddingLocation.MANAGED_CACHING<br/>cache_load_factor 决定大小"]
    end
    subgraph HOST["主机内存"]
        UVM["UVM / Managed<br/>EmbeddingLocation.MANAGED<br/>cudaMallocManaged, 按页迁移"]
        DDR["DDR (pinned)<br/>memory stashing / KV L2 / 虚拟表 DRAM 后端"]
    end
    subgraph DISK["本地存储"]
        SSD["SSD (RocksDB)<br/>SSDTableBatchedEmbeddingBags 后端<br/>带宽 ~100 MB/s"]
    end

    HBM -->|cache miss 时经 UVM 取| UVM
    CACHE -->|miss| UVM
    UVM -->|page fault / 迁移| HBM
    DDR -->|H2D 恢复| HBM
    HBM -->|D2H 暂存| DDR
    SSD -->|L2 cache 命中| DDR
    DDR -->|L2 miss| SSD

    K1["FUSED / DENSE / QUANT / FUSED_TRITON"] --> HBM
    K2["FUSED_UVM / QUANT_UVM / TRITON_UVM"] --> UVM
    K3["FUSED_UVM_CACHING / QUANT_UVM_CACHING"] --> CACHE
    K4["KEY_VALUE (SSD TBE)"] --> SSD
    K5["SSD_VIRTUAL_TABLE / DRAM_VIRTUAL_TABLE / DRAM_SSD_VIRTUAL_TABLE"] --> DDR
```

### 1.2 compute kernel → 物理位置映射

`EmbeddingComputeKernel` 一共 14 个取值（`torchrec/distributed/embedding_types.py:90-114`）。它们到 FBGEMM `EmbeddingLocation` 的映射是**唯一**的（`torchrec/distributed/embedding_types.py:174-201`）：

| compute kernel | `EmbeddingLocation` | 权重落在 | HBM 上有什么 | 典型场景 |
| --- | --- | --- | --- | --- |
| `DENSE` | `DEVICE` | HBM | 全量权重 + autograd 梯度 | DATA_PARALLEL 表（`embedding_types.py:676-681`） |
| `FUSED` | `DEVICE` | HBM | 全量权重 + 融合优化器状态 | 默认的模型并行表 |
| `FUSED_UVM` | `MANAGED` | UVM | 几乎无（按需迁移） | 权重放不下 HBM、访问局部性差 |
| `FUSED_UVM_CACHING` | `MANAGED_CACHING` | UVM | `lxu_cache` 权重 + 辅助状态 | 权重放不下但访问局部性好 |
| `QUANT` / `QUANT_UVM` / `QUANT_UVM_CACHING` | `DEVICE` / `MANAGED` / `MANAGED_CACHING` | HBM / UVM / UVM | IntNBit 行（推理 TBE） | 推理；训练侧 `QUANT_UVM` 是特例（见 §2.8） |
| `KEY_VALUE` | `DEVICE`（注释：HBM 仅用于 cache） | SSD (RocksDB) | L1 cache（`cache_sets * assoc` 行） | 超大表、完全物化的 SSD KV |
| `SSD_VIRTUAL_TABLE` / `DRAM_VIRTUAL_TABLE` / `DRAM_SSD_VIRTUAL_TABLE` | `DEVICE`（同上） | SSD / DRAM / DRAM+SSD | L1 cache（行内还带优化器状态） | 虚拟表（行数动态变化 + 淘汰策略） |
| `FUSED_TRITON` | `DEVICE` | HBM | 全量权重 + 融合优化器状态 | Triton TBE，HBM 权重 |
| `TRITON_UVM` | `MANAGED` | UVM | 可选 Triton UVM cache | Triton TBE，UVM 权重 |
| `UNFUSED_TPU` | `DEVICE` | HBM | — | TPU |

**【源码确认】** `KEY_VALUE` 与三种虚拟表在 `compute_kernel_to_embedding_location` 里都返回 `EmbeddingLocation.DEVICE`，并在代码里用注释 `# use hbm for cache` 说明：HBM 上只有 cache，真实权重在 SSD/DRAM（`torchrec/distributed/embedding_types.py:181-184`）。

**【源码确认】** 每个 sharder 声明自己支持的 kernel 集合。`BaseEmbeddingSharder.compute_kernels` 在非 DATA_PARALLEL 时只给 `fused`，CUDA 上追加 `fused_uvm` / `fused_uvm_caching` / `key_value` / 三种虚拟表，只有 `supports_fused_triton=True` 的 sharder 才追加 `fused_triton` / `triton_uvm`；TPU 追加 `unfused_tpu`（`torchrec/distributed/embedding_types.py:651-681`）。`BaseQuantEmbeddingSharder` 只给 `quant` / `quant_uvm` / `quant_uvm_caching`（`:785-796`）。

**【源码确认】** DTensor 与 ShardedTensor 的选择由 `output_dtensor_for_table` 单点决定：非 KEY_VALUE 表在 `output_dtensor=True` 时一律 DTensor；KEY_VALUE 表**没有 DTensor 支持**，只有「2D 并行 + ROW_WISE」可以退回 ShardedTensor，其余组合直接 `ValueError`（`torchrec/distributed/embedding_types.py:117-171`）。这是存储层级（SSD KV）与权重暴露方式之间的一个硬耦合点。

### 1.3 各层代价：planner 使用的带宽模型

`torchrec/distributed/planner/constants.py:24-34` 给出默认容量与带宽常量，`kernel_bw_lookup`（`:53-132`）给出每种 kernel 的**有效带宽公式**：

| 层级 | 容量常量 | 带宽常量 | kernel 的有效带宽 |
| --- | --- | --- | --- |
| HBM | `HBM_CAP = 32 GiB` | `HBM_MEM_BW ≈ 897 GB/s` | `fused` / `quant` / `fused_triton` = `1 × hbm_mem_bw`；`dense` = `0.5 × hbm_mem_bw` |
| DDR | `DDR_CAP = 128 GiB` | `DDR_MEM_BW ≈ 51 GB/s` | CPU 上的 `fused` / `quant` = `1 × ddr_mem_bw` |
| HBM↔DDR | — | `HBM_TO_DDR_MEM_BW ≈ 32 GB/s`（注释：PCI 通道可能与网卡共享） | `fused_uvm` / `quant_uvm` / `triton_uvm` = `hbm_to_ddr_mem_bw / 10` |
| UVM + cache | — | 混合 | `fused_uvm_caching` / `quant_uvm_caching` = `(clf × hbm + (1-clf) × hbm_to_ddr) / 10` |
| SSD | `SSD_CAP = 2 TiB` | `SSD_MEM_BW ≈ 100 MB/s` | `key_value` = `ssd_mem_bw`（代码里有 `# TODO: revisit whether this estimation makes sense`） |
| 虚拟表 | — | — | 三种虚拟表都按 `hbm_to_ddr_mem_bw` 估（代码注释 `# TODO: Update these values with the correct bandwidths`） |

**【设计推断】** 三个 UVM 相关 kernel 都额外除以 10，是对「页迁移 / TLB miss / 随机访存」的经验折价，不是物理带宽；代码里没有解释这个 10 的来源。

**【源码确认】** 一个重要的例外：只要 `prefetch_pipeline=True` 且 kernel 是 `fused_uvm_caching`，`kernel_bw_lookup` 直接返回 `("cuda", fused)` 的带宽，即**视同全 HBM**（`torchrec/distributed/planner/constants.py:125-130`）。这说明 planner 的性能模型假设 prefetch pipeline 能把 UVM 的访存延迟完全藏起来——这是 §4 讨论的核心假设。

**【源码确认】** planner 的两个默认 cache 比例：`UVM_CACHING_RATIO = 0.2`、`KV_CACHING_RATIO = 0.2`（`torchrec/distributed/planner/constants.py:33-34`）。

### 1.4 层级选择的代价与适用场景（对比表）

| 方案 | 权重容量 | 访存代价 | 优化器状态位置 | 关键约束 | 适用场景 |
| --- | --- | --- | --- | --- | --- |
| HBM `FUSED` | 受 HBM 限制 | 最低 | HBM | — | 表能放进 HBM |
| UVM `FUSED_UVM` | DDR 容量 | 每次 lookup 都可能跨 PCIe（估 `/10` 带宽） | UVM | 无 cache，miss 无法隐藏 | 容量优先、局部性差 |
| UVM + cache | DDR 容量 + `clf` 比例的 HBM | 命中=HBM，未命中=PCIe | UVM（HBM 只放 cache） | cache 行宽按组内最大 dim 分配 | 局部性好，可调 `cache_load_factor` |
| SSD KV `KEY_VALUE` | SSD 容量 | 未命中走 RocksDB（估 100 MB/s） | 随行存在后端 | `prefetch_pipeline` 必须开；不支持 DTensor | 单表远超 HBM+DDR |
| 虚拟表 | DRAM / SSD / 混合 | 同上 + 淘汰策略开销 | **cache 行内也带优化器状态** | `key_value_l1_device_bytes` 明确不支持虚拟表 | 行数动态、需要淘汰 |

**【源码确认】** 虚拟表的 L1 cache 行同时保存权重和优化器状态，因此不能用 `key_value_l1_device_bytes` 估算，直接抛 `ValueError`（`torchrec/distributed/batched_embedding_kernel.py:795-798`）。

---

## 2. 显存构成与 planner 的估算口径

### 2.1 单 rank HBM 的构成

`EmbeddingStorageEstimator.estimate` 对每个 `ShardingOption` 调用 `_calculate_shard_storages_and_cache_sizes`，返回每个 shard 的 `Storage(hbm, ddr, ssd)`（`torchrec/distributed/planner/shard_estimators.py:132-319`、`:459-667`、`:659-667`）。HBM 一项的组成是：

```
hbm_size = hbm_specific_size                      # 权重 + 优化器状态 + cache 辅助状态（或 KV L1）
         + calculate_pipeline_io_cost(...)        # 输入/输出/prefetch 缓冲
```

其中 `hbm_specific_size = cache_state_size + tensor_size + optimizer_size`（非推理），推理时只有 `tensor_size`（`torchrec/distributed/planner/shard_estimators.py:1069-1078`）。

### 2.2 权重：`compute_storage_usage`

**【源码确认】** `compute_storage_usage` 决定一个 tensor 的字节记到 `hbm` 还是 `ddr`（`torchrec/distributed/types.py:1469-1501`）：

- `StorageUsageType.BASE`（训练 sharder）：`fused_uvm` / `fused_uvm_caching` / `triton_uvm` → 全部记 `ddr`；其余按设备映射（cuda/mtia→HBM，cpu→DDR）。
- `StorageUsageType.BASE_QUANT`（量化 sharder）：先加 `shape[0] * 4`（每行 4 字节 scale/bias），`quant_uvm` / `quant_uvm_caching` → `ddr`。
- `get_tensor_size_bytes` 对 `UInt4Tensor` / `UInt2Tensor` 做 `/2`、`/4` 折算（`torchrec/distributed/types.py:1453-1466`）。

**【源码确认】** `BaseEmbeddingSharder.storage_usage` 用 `StorageUsageType.BASE`，`BaseQuantEmbeddingSharder.storage_usage` 用 `BASE_QUANT`（`torchrec/distributed/embedding_types.py:687-696`、`:802-811`）。

### 2.3 UVM-caching 的 HBM 部分

**【源码确认】** 对 cache 类 kernel，`hbm_storage` 被**重写**为 `round(ddr_storage * caching_ratio)`——即 HBM 只记 cache 那部分权重，不是全量（`torchrec/distributed/planner/shard_estimators.py:509-522`）。同时把这部分单独记到 `shard.cache_weight_bytes`（`:311-319`）。

`caching_ratio` 的来源顺序：option 上的 `cache_load_factor` → sharder 的 `fused_params["cache_load_factor"]` → 默认 `UVM_CACHING_RATIO = 0.2`（`:189-192`、`:283-285`）。

### 2.4 cache 辅助状态

**【源码确认】** `_calculate_cache_aux_state_sizes` 给出精确公式（`torchrec/distributed/planner/shard_estimators.py:1252-1270`）：

```
每 shard 辅助状态 = ceil(rows * (4 + clf * 16)) 字节
  4 字节/行   : cache_index_table_map (int32)
  clf*8 字节  : lxu_cache_state (int64/slot)
  clf*8 字节  : lru_state (int64/slot)
```

这与 §4.4 里 `key_value_l1_device_bytes` 的 `slot_state_bytes = 8 + 8 + (4 if prefetch_pipeline)` 是同一套 FBGEMM 结构（`torchrec/distributed/batched_embedding_kernel.py:814-815`）。

### 2.5 优化器状态

**【源码确认】** `_get_optimizer_multipler` 按 `tensor._optimizer_classes[0]` 给乘数（`torchrec/distributed/planner/shard_estimators.py:1288-1301`）：

| optimizer | 乘数 |
| --- | --- |
| 无 / `torch.optim.SGD` / `trec_optim.SGD` | 0 |
| `torch.optim.Adam` / `trec_optim.Adam` | 2 |
| `trec_optim.RowWiseAdagrad` | `1 / shape[-1]`（每行一个标量） |
| 其他 | 1 |

**【设计推断】** 乘数作用在**权重字节**上（`_calculate_optimizer_sizes`：`ceil(tensor_size * multiplier)`，`:1273-1285`），因此它假设优化器状态与权重同 dtype、同分片形状。RowWiseAdagrad 的 `1/dim` 正是「每行一个 FP32 累加器」。

**【源码确认】** 运行期优化器状态不是 planner 估出来的，而是从 TBE 直接取：`EmbeddingFusedOptimizer` 调 `emb_module.get_optimizer_state()`，再按表切成 `optimizer_states` / `optimizer_states_keys`（`torchrec/distributed/batched_embedding_kernel.py:2081-2115`）；单值状态、row-wise 状态各有专门的 ShardedTensor 元数据构造函数（`:1917-1951`、`:1953-2018`）。KEY_VALUE 侧对应 `KeyValueEmbeddingFusedOptimizer`（`:1310-1477`），其中「只有一个优化器状态时默认当作 `momentum1`」（`:1459-1460`）。

### 2.6 输入 / 输出 / prefetch 缓冲

**【源码确认】** `_calculate_shard_io_sizes` 按 sharding type 分别估 input/output 字节（`torchrec/distributed/planner/shard_estimators.py:760-842`）。以 TABLE_WISE 为例（`:876-904`）：

```
input_size  = ceil(Σ(pooling_factor * num_poolings * batch_size) * world_size * input_dtype_size)
output_size = ceil(Σ(min(1, pooling_factor) * num_poolings * batch_size) * world_size * emb_dim * output_dtype_size)
```

`input_data_type_size` 硬编码为 8（`BIGINT_DTYPE`，注释：TBE 内部会把 int32 索引转成 int64，`shard_estimators.py:224-226`）。

**【源码确认】** pipeline 系数在 `calculate_pipeline_io_cost`（`torchrec/distributed/planner/shard_estimators.py:322-362`），注释直言这些是「memory snapshot 的启发式分析」：

| pipeline_type | HBM 记账 |
| --- | --- |
| `NONE`（兜底） | `input + output` |
| `TRAIN_SPARSE_DIST` | `2 × input`（+ output，仅当 `count_ephemeral_storage_cost`） |
| `TRAIN_PREFETCH_SPARSE_DIST` | `3 × input + (1 + 6/num_passes) × prefetch_size`（+ output，同上） |

`prefetch_size` 只在 `table_cached` 时等于 `input_size`，否则为 0（`:620`）。`run_embedding_at_peak_memory` 默认 `False`，理由写在 docstring 里：推荐系统的显存峰值通常出现在 dense forward 末尾 / dense backward 开头，而不是 embedding 阶段（`:141-151`）。

### 2.7 KEY_VALUE / 虚拟表的 L1 记账

这是本版本里最复杂的一块，存在**两套口径**。

**（a）估算口径（PER_SHARD，默认）**：`_calculate_key_value_l1_cache_sizes` 给每个 shard 记

```
min(max_l1_cache_size * 2**20, ceil(整表行数 * kv_cache_load_factor * element_size * dim))
```

注意用的是**整表**的 rows/dim，不是 shard 的；`key_value_params` 或 `max_l1_cache_size` 未设时记 0（`torchrec/distributed/planner/shard_estimators.py:426-456`）。同时 `ddr_specific_sizes` 被清零，HBM 只剩 L1（`:593-612`）。SSD 一侧只有 `KEY_VALUE` 记 `ssd_specific_size`，虚拟表记 0（`:647-657`）。

**（b）运行期口径**：`key_value_l1_device_bytes` 精确算出 TBE 会分配的 L1 字节（`torchrec/distributed/batched_embedding_kernel.py:771-815`）：

```
bytes = cache_sets * assoc * (element_size * max_local_cols + slot_state_bytes)
slot_state_bytes = 8 + 8 + (4 if prefetch_pipeline else 0)
```

`cache_sets` 由 `_ssd_tbe_cache_sets` 决定（`:743-768`）：显式 `cache_sets` 优先；否则 `max(int(cache_load_factor * Σlocal_rows / assoc), 1)`（`cache_load_factor` 默认 0.2）；再被 `max_l1_cache_size`（只封顶权重部分）和 `max_physical_l1_cache_size_mb` 截断。docstring 明确指出「`max_l1_cache_size` 只封顶权重，所以总字节可以超过它」，且**不计**两个 eviction buffer（它们是 managed 内存，驻留多少取决于驱动迁移）。

**（c）两者的调和**：`KeyValueL1Booking`（`torchrec/distributed/planner/types.py:1873-1902`）：

- `PER_SHARD`（默认）：按（a）记账。docstring 直言这会「book many times the L1 the runtime allocates」，因为一个 TBE 会合并多张表和同一 rank 上某表的所有 CW 分片。
- `POST_PARTITION`：对 sharder 声明支持预分组的 KEY_VALUE 分片，搜索阶段先不记 L1（`_key_value_l1_left_out`，`planners.py:550-577`），然后对每个候选方案用运行期口径 `key_value_l1_device_bytes` 做**精确校验**，超预算就拒绝该方案（`planners.py:1510-1579`）。合格性由 `_is_key_value_l1_eligible` 判定：kernel 必须是 `key_value`，且 sharding type 在 sharder 的 `key_value_l1_grouping_sharding_types` 里（`planners.py:536-547`；接口定义见 `embedding_types.py:698-722`）。

**【源码确认】** `POST_PARTITION` 有一个容易踩的坑，docstring 写得很清楚：最终 plan 里 shard 的 storage 仍带 `PER_SHARD` 的记账，所以从 stats / `estimated_max_hbm_bytes` 读到的 HBM **不是**校验过的值；真实值要看 `EmbeddingShardingPlanner.get_key_value_l1_per_rank()`（`torchrec/distributed/planner/types.py:1891-1897`）。

### 2.8 两个特例：`weight_init_on_cpu` 与训练侧 `QUANT_UVM`

**【源码确认】** `weight_init_on_cpu`（`fused_params`）：权重先在 host 分配，量化后才上设备。`_maybe_charge_weights_to_ddr` 把全精度权重记到 DDR、HBM 记 `quantized_weight_dtype` 的字节；未指定 `quantized_weight_dtype` 时 HBM 仍按全精度记（宁多勿少），并打 warning。只对 `fused` kernel + cuda/mtia + 非虚拟表生效（`torchrec/distributed/planner/shard_estimators.py:1156-1203`；warning 在 `:256-268`）。运行期对应 `_weight_init_on_cpu_from_config` 与 `_weights_may_be_off_plan_device`（`torchrec/distributed/embedding_kernel.py:355-399`），后者决定 `state_dict` 是否允许把 shard 元数据对齐到实际设备（`:567-575`）。

**【源码确认】** 训练 sharder 的 `QUANT_UVM` 表其实是一个推理 TBE：IntNBit 行在 host 内存，没有优化器与 cache 状态。`_calculate_intnbit_weight_sizes` 按 FBGEMM 的行布局精确计算（`torchrec/distributed/planner/shard_estimators.py:1116-1153`）：

```
row_bytes   = align(cols * bits / 8 + 4, row_alignment)   # row_alignment: cuda=16, 其他=1
table_bytes = align(rows * row_bytes, 128)                 # 128B cache line
```

### 2.9 预留策略（`storage_reservations.py`）

planner 在搜索前先从 topology 里扣掉「非 embedding」的开销。四种策略（`torchrec/distributed/planner/storage_reservations.py:38-42`）：

| 策略 | 做法 | 关键点 |
| --- | --- | --- |
| `FIXED_PERCENTAGE` | 每卡 HBM × `(1 - percentage)` | 只记 KJT 估算值，**不做预留**（`:197-232`） |
| `FIXED_ABSOLUTE` | 每卡 HBM 减固定字节，下限 0 | 适合非分片开销已知（`:234-267`、`:140-142`） |
| `SKU_AWARE` | 按机型给预留 | `:269-475` |
| `HEURISTIC` | 百分比 + dense（`6 × 参数`）+ KJT（`× 20`） | 已 `FutureWarning` 弃用（`:477-576`） |

**【源码确认】** `HEURISTIC` 的两个魔法数都在代码注释里：`parameter_multiplier = 6.0`（`parameter + optimizer (~2x) + ddp (~3x)`，`:494-496`），KJT `multiplier = 20`（`2 pipelined batches each with 10 internal copies`，`:547-548`）。dense 估算 = 整个 module 的 `6 × 参数 + buffer` 减去可分片 module 的同样口径（`:45-69`）。它会在 dry run（tensor 未物化）下严重高估 dense，官方建议改用 `FixedPercentageStorageReservation` 或显式传 `dense_tensor_estimate`（`:499-507`、`:551-573`）。

### 2.10 planner stats 输出

`EmbeddingStats.log` 会打印四张 kernel 维度的表（`torchrec/distributed/planner/stats.py:352-375`）：`Compute Kernels Count`、`Compute Kernels Embedding Weights`、`Compute Kernels Optimizer State`、`Compute Kernels Total Estimated Memory (weights + optimizer + IO + pipeline)`（后者按 `HBM / DDR / SSD` 分列）。另外有 `Max/Min/Mean/Low Median/High Median HBM` 帮定位不均衡（`:582-603`），以及 perf 的五段拆分 `Forward compute / Forward comms / Backward compute / Backward comms / Prefetch compute`（`:326`）。

### 2.11 估算与实际差异

**【设计推断】** planner 的 `Storage` 只覆盖「请求字节」，不含：CUDA caching allocator 的 512B 对齐与 segment 预留、碎片、KJT/a2a 的临时 buffer、cuBLAS/NCCL workspace、torch.compile 的额外 buffer。这正是 §6 `memory_plan` 与 §8 `memory_snapshot_replay` 存在的原因。

---

## 3. 表分组融合：`group_tables`

一个 TBE（table-batched embedding）把多张表拼成一次 kernel launch。分组在 sharding 阶段按 rank 做（`torchrec/distributed/embedding_sharding.py:590-737`）。

### 3.1 分组键

**【源码确认】** `grouping_key` 是一个 13 元组（`torchrec/distributed/embedding_sharding.py:643-661`）：

| # | 键 | 说明 |
| --- | --- | --- |
| 1 | `table.data_type`（推理时为 `None`） | 权重精度 |
| 2 | `table.pooling` | SUM / MEAN / NONE |
| 3 | `table.has_feature_processor` | FP-EBC 的表要单独成组 |
| 4 | `tuple(sorted(group_fused_params.items()))` | 见 §3.2 |
| 5 | `_get_compute_kernel_type(table.compute_kernel)` | 见 §3.3 |
| 6 | `bucketer.get_bucket(local_cols, data_type)` | dim bucket，见 §3.4 |
| 7 | `_prefetch_and_cached(table)` | 见 §3.5 |
| 8 | `table.use_virtual_table`（仅推理） | |
| 9 | `table.enable_embedding_update` | 可写表不能与只读表同组（`embedding_types.py:336-337`） |
| 10 | `table.stash_weights` | EMS 暂存标记 |
| 11 | `table.grouped_int4_group_size`（仅推理） | 「一个 TBE 用一种行格式解码」 |
| 12 | `table.kv_zch_gpu_bucket_wise`（仅推理） | |

组内表的 `is_weighted` 必须在整个 `tables_per_rank` 里一致，函数入口有断言（`:719-722`）。组的遍历顺序用 `grouping_keys` 列表显式保留，保证向后兼容（`:662-665`）。

### 3.2 fused params 参与分组，但剔除三项

**【源码确认】** `_get_grouping_fused_params` 只做浅拷贝，并**故意不拷贝** `cache_load_factor`、`__register_ssd_table_list`、`bag_size_hints`（`torchrec/distributed/embedding_sharding.py:484-511`，docstring：「we do not copy cache_load_factor or ssd embedding table list」）。原因：这三项是**每表**参数，进了分组键就会把本可融合的表拆散。`use_one_tbe_per_table` 则被替换成表名，强制该表独占一组（`:505-509`）。

分组完成后，组级的 `cache_load_factor` 由 `_get_weighted_avg_cache_load_factor` 重新计算：**按表的 `num_embeddings` 加权平均**（`:452-481`）。而 `bag_size_hints` 会在 `FUSED_TRITON` / `TRITON_UVM` 时按组的特征顺序拼接（`_get_grouped_bag_size_hints`，`:570-586`；拼装在 `:697-703`）。

**【源码确认】** `TRITON_UVM_ONLY_FUSED_PARAMS`（`forward_block_limit`、`uvm_cache_*_block_limit`、`vbe_forward_block_limit`）在非 `TRITON_UVM` 的组里会被剔除，避免把 Triton 专属参数漏进 FBGEMM TBE（`:109-117`、`:684-692`）。

### 3.3 kernel 归一

**【源码确认】** `_get_compute_kernel_type` 把 `FUSED_UVM` / `FUSED_UVM_CACHING` 归为 `FUSED`，`QUANT_UVM` / `QUANT_UVM_CACHING` 归为 `QUANT`（`torchrec/distributed/embedding_sharding.py:514-531`）。也就是说**存储层级不参与 kernel 类的分组**——UVM 表与 HBM 表可以同组，因为它们最终都由同一个 `SplitTableBatchedEmbeddingBagsCodegen` 承载，各表的 `EmbeddingLocation` 是逐表传的（`batched_embedding_kernel.py:4770-4775`、`:4808-4812`）。

### 3.4 dim bucketing

**【源码确认】** `EmbDimBucketer` 三种策略（`torchrec/distributed/embedding_dim_bucketer.py:16-28`），分桶键是**字节**而不是 dim：`dim_in_bytes = dim * DATA_TYPE_NUM_BITS[dtype] // 8`（`:149-153`）。

| 策略 | 行为 |
| --- | --- |
| `SINGLE_BUCKET` | 所有表一个桶，`num_buckets = 1`（`:95-108`） |
| `ALL_BUCKETS` | 每个不同的 `dim_in_bytes` 一个桶（`:110-125`） |
| `CACHELINE_BUCKETS` | 按 `dim_in_bytes // 128` 分桶，同一 cache line 段内共享（`:127-147`） |

`group_tables` 的选择逻辑写在注释里（`torchrec/distributed/embedding_sharding.py:609-622`）：

- prefetch+cached 的表 → `ALL_BUCKETS`
- 其余表 → `SINGLE_BUCKET`

**为什么**：docstring 给了两条理由（`embedding_dim_bucketer.py:36-48`）：

1. **UVM_CACHING**：FBGEMM 的软件 cache 以组内**最大** embedding dim 作为分配单位。混维会浪费 HBM，并抬高 miss rate（等效 cache 变小）。分桶后「更高的有效 cache 大小 + 更好的性能」。
2. **全 HBM**：混维时 GPU 寄存器分配由最大 dim 的表决定，导致线程数与 occupancy 下降。注释还指出 CW 分片「某种程度上也解决了这个问题，但有自身限制」，并预期 `CACHELINE_BUCKETS` 优于 `ALL_BUCKETS`（限制桶数）。

**【源码确认】** 代码里 `group_tables` 实际只用了 `ALL_BUCKETS` 与 `SINGLE_BUCKET`，`CACHELINE_BUCKETS` 已实现但未被 `group_tables` 使用（`embedding_sharding.py:615-622`）。

### 3.5 `_prefetch_and_cached`

**【源码确认】** 这个判定同时决定「是否用 HBM 作 cache」和「是否走 dim bucketing」（`torchrec/distributed/embedding_sharding.py:534-558`）：

- `KEY_VALUE` / 三种虚拟表 → 一律 `True`；
- `FUSED_UVM_CACHING` / `QUANT_UVM_CACHING` **且** `fused_params["prefetch_pipeline"]` 为真 → `True`；
- 其余 `False`。

**【设计推断】** 也就是说：一个开了 `prefetch_pipeline` 的 UVM-caching 表会**同时**被拆到独立组并按 dim 分桶；没开 prefetch 的 UVM-caching 表则与其他表混在一个 SINGLE_BUCKET 组里。注释解释了后者：「If prefetch is off, all table (regardless of cache status or dimension) will be grouped together」（`:610`）。

### 3.6 分组 → kernel 类的映射

`GroupedPooledEmbeddingsLookup._create_embedding_kernel`（`torchrec/distributed/embedding_lookup.py:703-809`）：

| `config.compute_kernel` | kernel 类 |
| --- | --- |
| `DENSE` | `BatchedDenseEmbeddingBag` |
| `FUSED` | `ShardedBatchedFusedEmbeddingBag`（2D + FULLY_SHARDED）否则 `BatchedFusedEmbeddingBag` |
| `FUSED_TRITON` / `TRITON_UVM` | `ChunkedShardedTritonBatchedFusedEmbeddingBag`（2D FS）否则 `TritonBatchedFusedEmbeddingBag` |
| `UNFUSED_TPU` | `BatchedTPUEmbeddingBag` |
| `KEY_VALUE` | `KeyValueEmbeddingBag` |
| `SSD_VIRTUAL_TABLE` / `DRAM_VIRTUAL_TABLE` | `ZeroCollisionKeyValueEmbeddingBag`（`backend_type=SSD/DRAM`） |
| `DRAM_SSD_VIRTUAL_TABLE` | **抛 `ValueError`**：只支持 EmbeddingCollection，不支持 pooled EBC |

非 pooled 侧对应 `GroupedEmbeddingsLookup._create_embedding_kernel`（`:259-378`）。

### 3.7 TBE 构造参数（`BatchedFusedEmbeddingBag`）

**【源码确认】** `torchrec/distributed/batched_embedding_kernel.py:4750-4838`：

- `embedding_specs = zip(local_rows, local_cols, managed, compute_devices)`：`managed` 来自 `compute_kernel_to_embedding_location`，逐表；CUDA 用 `ComputeDevice.CUDA`，MTIA 用 `EmbeddingLocation.HOST`（让 FBGEMM 走 CPU 路径但 tensor 仍在 MTIA 上，`:4776-4780`），CPU 用 `HOST`。
- `pooling_mode`、`weights_precision = data_type_to_sparse_type(config.data_type)`、`feature_table_map`、`table_names`、`embedding_shard_info`（含 row/col offset，用于 state_dict 还原）。
- `cache_precision` 未指定时默认等于 `weights_precision`，但 `NFP8` 权重会降级为 `FP16` cache（`:4794-4797`）。
- 其余 `**fused_params` 直接透传给 FBGEMM，因此 `cache_load_factor`、`uvm_host_mapped`、`prefetch_pipeline`、`optimizer`、`output_dtype` 等都从这里进入 TBE。
- `_assert_local_cols_divisible_by_4(config)`：所有 kernel 都要求 `local_cols % 4 == 0`（`:2631-2640`）。

**【源码确认】** `KeyValueEmbeddingBag` 侧用 `_populate_ssd_tbe_params` 把 `fused_params` 过滤成 SSD TBE 签名内的键，不认识的键打 warning 丢弃（`:836-851`）；`ssd_storage_directory` 未指定时用 `tempfile.mkdtemp()`，支持 `@local_rank` 占位符（`:888-895`）；`init_parameters` 直接 `pass`——SSD TBE 不需要初始化权重（`:4206-4211`）。

### 3.8 分组对 kernel 效率的影响（小结）

| 维度 | 分组不当的后果 | 缓解手段 |
| --- | --- | --- |
| cache 行宽 | UVM cache 按组内最大 dim 分配 → HBM 浪费 + miss 率上升 | dim bucketing（仅 prefetch+cached 表） |
| 寄存器 / occupancy | 混维时最大 dim 决定寄存器分配 | dim bucketing、CW 分片 |
| launch 次数 | 桶太多 → kernel launch 变多 | `CACHELINE_BUCKETS`（已实现未启用） |
| 融合度 | 过度分组 → TBE 数增加、a2a 次数增加 | 只剔除 3 个每表参数，其余进分组键 |
| 正确性 | 可写表与只读表同组会出错 | `enable_embedding_update` 进分组键 |

---

## 4. cache / prefetch 机制

### 4.1 参数面

**【源码确认】** `CacheParams`（`torchrec/distributed/types.py:655-716`）字段：`algorithm`（LRU/LFU）、`load_factor`、`reserved_memory`、`precision`、`prefetch_pipeline`、`stats`（`CacheStatistics`，用于「创建更好的 plan 并调 load factor」）、`multipass_prefetch_config`。它带 `stable_fingerprint()` 与 `__hash__`，说明会被当作 plan 的稳定标识。

`KeyValueParams`（`:719-805`）字段：SSD 目录与 RocksDB 参数、`l2_cache_size`（GB）、`max_l1_cache_size`（MB）、`enable_async_update`、`bulk_init_chunk_size`、`lazy_bulk_init_enabled`、`enable_raw_embedding_streaming`、`res_store_shards`、`kvzch_tbe_config`、以及一组 PS（parameter server）参数。

### 4.2 prefetch 的调用链

```mermaid
sequenceDiagram
    participant P as TrainPipeline (sparse dist)
    participant SM as ShardedEmbeddingModule
    participant L as GroupedPooledEmbeddingsLookup
    participant T as FBGEMM TBE / SSD TBE

    P->>SM: prefetch(dist_input, forward_stream, ctx)
    Note over P: train_pipeline/utils.py:1030 / :1085<br/>先 wait data_dist_stream，再 record_stream
    SM->>L: lookup.prefetch(sparse_features, forward_stream)
    Note over SM: embedding_types.py:504-518
    L->>L: 按 _feature_splits 切 KJT
    L->>L: _need_prefetch(config) 过滤
    L->>T: emb_module.prefetch(indices, offsets, forward_stream, batch_size_per_feature_per_rank)
    Note over L: embedding_lookup.py:811-864
```

**【源码确认】** `ShardedEmbeddingModule.prefetch` 会剥掉 `DistributedDataParallel` 包装再逐 lookup 调用（`torchrec/distributed/embedding_types.py:504-518`）。

**【源码确认】** `GroupedPooledEmbeddingsLookup.prefetch` 的 `_need_prefetch` 在**每次调用时**按组的表判断：`FUSED_UVM_CACHING` / `KEY_VALUE` / `SSD_VIRTUAL_TABLE` / `DRAM_VIRTUAL_TABLE` 任一命中即需要（`torchrec/distributed/embedding_lookup.py:816-825`）。非 pooled 的 `GroupedEmbeddingsLookup` 则在**建 kernel 时**就把 `self._need_prefetch` 置位（`:259-275`），prefetch 时直接短路（`:380-385`）。注意两者列表不完全一致：pooled 侧没有列 `DRAM_SSD_VIRTUAL_TABLE`（因为它对 pooled 直接报错，见 §3.6）。

**【源码确认】** 若 TBE 是 `SplitTableBatchedEmbeddingBagsCodegen` 或 `SSDTableBatchedEmbeddingBags` 但 `prefetch_pipeline` 为假，会打 `logging.error`：「cache locations might be wrong in backward and can cause wrong results」（`torchrec/distributed/embedding_lookup.py:837-851`）。这是**正确性**问题，不只是性能问题。

**【源码确认】** pipeline 侧在 `data_dist_stream` 上 `wait()` 完输入后，先让当前流 `wait_stream(data_dist_stream)`，再 `record_stream`，最后才调 `prefetch`（`torchrec/distributed/train_pipeline/utils.py:1010-1035`）；`PrefetchTrainPipelineContext` 版本同理（`:1041-1089`）。

### 4.3 命中与未命中的代价

**【源码确认】** planner 的性能模型（`torchrec/distributed/planner/constants.py:100-103`）：

```
fused_uvm_caching 有效带宽 = (clf × HBM_BW + (1 - clf) × HBM_TO_DDR_BW) / 10
```

即「命中按 HBM 算、未命中按 PCIe 算」再整体打折。而一旦 `prefetch_pipeline=True`，模型直接退化为全 HBM 带宽（`:125-130`）。

**【设计推断】** 真实代价还要加：cache 行填充（`lxu_cache` 写入）、LRU/LFU 状态更新、UVM 页迁移；这些在 planner 模型里没有单独项，只被那个 `/10` 吸收。

**【源码确认】** `EmbeddingOffloadStats` 提供基于 miss-ratio 曲线（`mrc_hist_counts`）的 miss 率估计：`expected_miss_rate(clf)` 用 `clf * height` 作为 cache 大小在直方图上取 miss 率（`torchrec/distributed/planner/shard_estimators.py:1304-1350`）。`cacheability` 的语义在 `types.py:650-652`：0 表示非常可缓存（访问局部性高），1 表示极难缓存。这是调 `cache_load_factor` 的量化依据。

### 4.4 SSD TBE 的 L1 大小

见 §2.7（b）。补充三点：

**【源码确认】** `_ssd_tbe_cache_sets` 在 `max_l1_cache_size` 生效时会打 warning，提示按上限截断（`torchrec/distributed/batched_embedding_kernel.py:860-864`）。

**【源码确认】** `key_value_l1_device_bytes` 的 `slot_state_bytes` 里那 4 字节只在 `prefetch_pipeline` 为真时计入（对应 `lxu_cache_locking_counter`），说明 prefetch 会额外占 HBM（`:776-780`、`:814`）。

**【源码确认】** 虚拟表（KVZCH）的 TBE 参数由 `_populate_zero_collision_tbe_params` 构造，把每张表的淘汰策略（`CountBased` / `FeatureScoreBased` / `TimestampBased` / `FeatureL2NormBased` / `NoEviction`）翻译成 FBGEMM 的 counter 阈值、TTL、衰减率等数组；同一 TBE 内不允许混用多种淘汰策略（`torchrec/distributed/batched_embedding_kernel.py:1019-1138`）。

### 4.5 调参入口小结

| 目标 | 旋钮 | 位置 |
| --- | --- | --- |
| UVM cache 命中率 | `cache_load_factor`（表级 → 组级加权平均） | `embedding_sharding.py:452-481` |
| cache 算法 | `cache_algorithm`（LRU/LFU） | `CacheParams.algorithm` |
| cache 精度 | `cache_precision`（默认随权重，NFP8→FP16） | `batched_embedding_kernel.py:4794-4797` |
| 隐藏 miss 延迟 | `prefetch_pipeline` | `embedding_lookup.py:811-864` |
| prefetch 突发缓冲 | `multipass_prefetch_config.num_passes` | `shard_estimators.py:351-359` |
| SSD L1 大小 | `cache_sets` / `max_l1_cache_size` / `max_physical_l1_cache_size_mb` | `batched_embedding_kernel.py:743-768`、`:804-813` |
| SSD L2 大小 | `l2_cache_size`（GB） | `KeyValueParams.l2_cache_size` |

---

## 5. 训练期显存优化

### 5.1 FP32 梯度（`dp_fp32_grad.py`）

**【源码确认】** 问题背景写在模块 docstring 里（`torchrec/distributed/dp_fp32_grad.py:8-25`）：DENSE 表的权重通常是 FP16，autograd 产生的梯度也是 FP16；DATA_PARALLEL 下每个 rank 的本地梯度约为全局的 `1/world_size`，小值在跨 rank reduce 之前就被 FP16 舍入成 0，导致低频行不再训练。FUSED 表在 FBGEMM 内部用 FP32 算梯度，不受影响。

**【源码确认】** 解法：`DpFp32GradDenseLookup`（`:39-87`）——前向走原权重（`torch.no_grad()`），反向时在一个**临时 FP32 buffer** 上重跑一次 dense lookup 再求导。之所以可行：pooled lookup 的权重梯度是输出梯度的 scatter-add，与权重值无关（`:18-20`）。

**【源码确认】** 因为 DDP reducer 要求 `grad.dtype == param.dtype`，这类 lookup **不包 DDP**，改由 `register_dp_fp32_grad_allreduce` 归约：先 `div_(world_size)` 再 `all_reduce(SUM)`，与 DDP 默认 hook 的顺序一致（`:22-24`、`:175-196`）。归约时机由 `_BackwardReducer` 统一到 backward 末尾（`queue_callback`），避免 per-parameter hook 顺序在 rank 间不一致（`:129-174`）。要求 DP process group 覆盖全部 rank，否则 `ValueError`（`:217-225`）。

**【源码确认】** 开关与接线：`BatchedDenseEmbeddingBag` 里 `self._dp_fp32_grad = should_use_dp_fp32_grad(fused_params) and weights_precision != SparseType.FP32`，并把 `weights.grad_dtype = torch.float32`（`torchrec/distributed/batched_embedding_kernel.py:6453-6461`）；`ShardedEmbeddingBagCollection` 用 `lookup_uses_dp_fp32_grad` 决定是否走 DDP（`torchrec/distributed/embeddingbag.py:972-974`）。fused param 名为 `__dp_tables_use_rowwise_adagrad`（`torchrec/distributed/fused_params.py:59`）。

**【设计推断】** 显存影响是**负向**的：反向要额外分配一个与权重同形状的 FP32 scratch（`torch.zeros_like(weights, dtype=torch.float32)`，`dp_fp32_grad.py:82`），并且梯度本身是 FP32 而非 FP16（每参数梯度字节翻倍）。这是一个「用显存换数值正确性」的开关。

### 5.2 Memory Stashing（EMS / OMS）

**【源码确认】** `MemoryStashingManager` 是**类级**单例，状态全在类变量里（`torchrec/distributed/memory_stashing.py:192-245`）。两种 use case（`:60-72`）：

| use case | 技法 | 事件前缀 |
| --- | --- | --- |
| `embedding` | `OptimizationTechnique.EMS` | `ems_` |
| `optimizer_state` | `OptimizationTechnique.OMS` | `oms_` |
| `activation` | `NONE` | `activation` |

**stash 机制**（`_stash_tensors`，`torchrec/distributed/memory_stashing.py:669-908`）：

1. `d2h_stream` 先 `wait_stream(current_stream)` 或 `wait_event(sync_event)`，确保不读到正在写的数据（`:775-783`）。
2. 每个 tensor 分配 **pinned CPU buffer**，用 `chunked_copy_` 分块 D2H（默认 trunk 32 MiB，`:44-50`、`:793-810`）。分块的理由写在 `chunked_copy_` docstring 里：单次大 `copy_` 会独占 copy engine，把其他流的同向小拷贝全部串行化（`:108-120`）。
3. `tensor.record_stream(d2h_stream)`，防止 allocator 在拷贝完成前复用 HBM（注释明确说：否则会「corrupting the in-flight copy and producing NaN after a few batches」，`:811-817`）。
4. 两遍释放：所有拷贝入队后，按 storage 去重 `untyped_storage().resize_(0)` 真正释放 HBM，再把 `tensor.data` 指向 CPU buffer（`:852-866`）。
5. 记 `stash_done_event`，让 `restore` 在重新分配 HBM 前先等 D2H 完成。注释解释了为什么必须 **CPU 侧** `synchronize()` 而不是 stream wait：allocator 的复用决策是在 `resize_()` 时的 CPU 侧做的，不等就会拿到第二块内存，把状态**双缓冲**（约 2×，`:897-908`）。

**【源码确认】** `restore` 走 `h2d_stream`，`await_restore` 负责让当前流等 restore event（`:723-728`、`:879-908`）。

**【源码确认】** `stash_embedding_weights` 只 stash 标记了 `stash_weights=True` 的 TBE 组，且是**整组**一起 stash（`torchrec/distributed/memory_stashing.py:1066-1091`；统计也按整组算，`:1756-1761`）。表标记的解析顺序：planner 选出的表名集合优先，否则读每表 config 的 `stash_weights`（`:427-435`）。config 字段定义在 `torchrec/modules/embedding_configs.py:401`、`:428`。

**【源码确认】** 接线点：`ShardedEmbeddingBagCollection` 在 lookup 之后立刻 stash，并把 `await_restore` 注册成 `embs` 的 backward hook（`torchrec/distributed/embeddingbag.py:2206-2212`）；`DistributedModelParallel` 提供全局 `restore_embedding_weights()` / `restore_optimizer_state()`（`torchrec/distributed/model_parallel.py:1723-1725`）；pipeline 里 OMS 的时序是 `forward -> backward [restore_optimizer_state at output dist site] -> optimizer.step() -> stash_optimizer_state`（`torchrec/distributed/train_pipeline/experimental_pipelines.py:1035-1036`、`:1116-1190`）。还有后台线程版本 `stash_optimizer_state_threaded` / `restore_*_threaded`（`memory_stashing.py:1446-1531`）。

**【源码确认】** 可观测性：`_tally_stash` 按 use case / caller 累计释放字节，`_log_cycle_summary` 在 restore 时输出（值变化才重打，且每进程有上限 `_CYCLE_SUMMARY_LOG_LIMIT = 8`，定义在 `memory_stashing.py:52-55`），内容含 trunk size、`delay_stash`、`stash_selection`（`per_table_flags` / `planner`）等（`memory_stashing.py:266-311`）。

**【源码确认】** 还支持 stash EMO 的 `lxu_cache`（`stash_emo_cache` / `restore_emo_cache`，`:1136-1307`）与 activation（`use_case="activation"`）。

**【待验证】** planner 侧的记账缺口：`ShardingOption.stash_weights` 由 enumerator 从每表 config 读入（`torchrec/distributed/planner/enumerators.py:319-321`、`:433-471`），`types.py:1357-1359` 的 docstring 声称「planner reflects the HBM that stashing frees in its storage estimates」；但在 `shard_estimators.py` 与 `storage_reservations.py` 中**没有搜到任何 `stash` 相关引用**。也就是说在这个 commit 上，EMS 释放的 HBM 很可能**没有**被 planner 计入预算。需要在真实环境确认（可能由外部框架通过 `StorageReservation` 预留，或该逻辑尚未落地）。

### 5.3 Gradient accumulation 的显存效应

**【源码确认】** `GradientAccumulationConfig`（`torchrec/distributed/train_pipeline/gradient_accumulation.py:258-290`）：`num_steps`（micro-batch 数）、`num_warmup_steps`（默认 1，DDP `static_graph` 初始化要求）、`accumulate_into_buckets`（默认 False）。

显存相关的三条：

1. **梯度必须跨整个窗口存活**。`zero_grad` 只在窗口开头清一次（`_needs_zero_grad`，`:450-470`），所以 dense 梯度 buffer 在 K 个 micro-batch 内一直占着。
2. **`accumulate_into_buckets`**：开启后，窗口开头用 `BucketViewZeroing` **原地清零** DDP bucket 视图梯度，而不是 `set_to_none`。docstring 的理由是「Preserve DDP bucket aliases across windows」，代价是「An unused parameter retains a zero gradient instead of None, which can affect optimizers that distinguish those states」（`:275-278`、`:724-738`）。**【设计推断】** 原地清零避免了每窗口重新分配 bucket 视图，代价是保留了一块已清零的 buffer（对显存是「不释放」而不是「释放」）。
3. **`no_sync()`**：非 step 的 micro-batch 进入 DDP/FSDP 的 `no_sync()`（`:636-713`），避免每个 micro-batch 都做 all-reduce。**【设计推断】** 这主要省通信与 DDP 桶的中间 buffer，不改变 `.grad` 的常驻大小。FSDP2 的延迟 all-reduce/resharding 只在 step 的 micro-batch 跑（`:266-269`），这意味着 FSDP2 下非 step micro-batch 的参数保持分片态，显存更省。

**【源码确认】** 不完整窗口的处理：`PartialWindowPolicy` 有 `STEP` / `DISCARD` / `RAISE`；`DISCARD` 会 `zero_grad(set_to_none=True)` 并清 FSDP 的 pending reduction（`:716-759`）。模块 docstring 提醒：输入耗尽导致 `STEP` 时 `progress()` 会抛 `StopIteration`，需要「every optimizer step must be observable」的应用应改用 `DISCARD` 或 `RAISE`（`:8-13`）。

**【待验证】** FUSED embedding 表在 gradient accumulation 下的行为：`EmbeddingFusedOptimizer.step()` 只做 `set_learning_rate`（`batched_embedding_kernel.py:2316-2321`），说明梯度是在 TBE backward 内部就已应用到权重上的，因此 micro-batch 的权重更新会**立即**发生，等价于 K 次小步更新而不是一次大步更新。本文未在源码中找到 fused kernel 感知 GA 窗口的逻辑，需在真实训练中确认这是否被有意接受。

### 5.4 关于 `tensor_pool` / `keyed_jagged_tensor_pool` / `object_pool`（性质澄清）

**【源码确认】** 这三个模块**不是**训练期的显存复用池，而是**分片的对象池 / K-V 存储模块**：

- `ShardedObjectPool`（`torchrec/distributed/object_pool.py:25-150`）同时继承 `ObjectPool` 与 `ShardedModule`，实现的是「分布式 K-V store，支持对 `torch.Tensor` 和 `KeyedJaggedTensor` 的 update 与 lookup」（`:30-35`）。它的 `input_dist` / `compute` / `output_dist` **全是 `pass`**，改走 `_lookup_ids_dist` → `_lookup_local` → `_lookup_values_dist` 三段式（`:78-146`）。
- `ShardedTensorPool`（`torchrec/distributed/tensor_pool.py:82-187`）与 `ShardedKeyedJaggedTensorPool`（`torchrec/distributed/keyed_jagged_tensor_pool.py`）各有独立的 row-wise 分片实现：`torchrec/distributed/sharding/rw_tensor_pool_sharding.py`、`rw_kjt_pool_sharding.py`、`rw_pool_sharding.py`。

**【源码确认】** 它们与存储层级**确实**有关联，但关联点是「池子本身可以放在 UVM」，而不是「复用显存」：

- `TensorPool(enable_uvm=True)` 时，底层用 `torch.ops.fbgemm.new_unified_tensor` 分配（`torchrec/modules/object_pool_lookups.py:652-672`）。
- `UVMCachingFloatLookup` 直接用一个 `SplitTableBatchedEmbeddingBagsCodegen`（`EmbeddingLocation.MANAGED_CACHING`、`PoolingMode.NONE`）承载池子（`:694-733`），即**池子复用 UVM-caching TBE 的 cache 机制**。
- KJT 池在 `enable_uvm` 且 `values_dtype == torch.int64` 时用 `UVMCachingInt64Lookup`，否则用 `TensorJaggedIndexSelectLookup`（`torchrec/modules/keyed_jagged_tensor_pool.py:167-183`）。

**【待验证】** 若需要讨论「缓冲区复用」：本文**没有**在 TorchRec 中找到训练流水线层面的显式 buffer 复用池（KJT / a2a 输出的复用）。CUDA caching allocator 自身的 block 复用属于 PyTorch 行为，不在 TorchRec 代码里；`memory_plan`（§6）解决的是碎片而非复用。如需确认某处存在显式复用，应给出具体源码位置。

### 5.5 其他显存相关机制

**【源码确认】** FSDP2 风格的全分片 embedding：`ShardedBatchedFusedEmbeddingBag`（`torchrec/distributed/batched_embedding_kernel.py:6129-6414`）在 forward 做权重 reduce-scatter、backward 做 all-gather 恢复全量权重（`:6135-6139`），可用 `FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER` 开异步 all-gather（`:6180-6187`）。**【设计推断】** 这把「常驻全量权重」换成「常驻 1/N + 临时全量」，在 2D 并行下省 HBM 但增加通信与峰值。Triton 版对应 `ChunkedShardedTritonBatchedFusedEmbeddingBag`（`:5627-6128`），按 chunk all-gather。

**【源码确认】** `_PinnedHostCacheTrimmer` / `maybe_trim_pinned_host_cache` / `maybe_start_host_mem_logger`（`torchrec/distributed/batched_embedding_kernel.py:3300-3428`）：在 host 内存吃紧时修剪 pinned host cache，并可周期性打 host 内存日志。这是 host 侧的容量兜底。

**【源码确认】** 量化侧：`BaseQuantEmbeddingSharder` 的 `QUANT_UVM` 把 IntNBit 行放 host（`embedding_types.py:785-796`），训练侧由 `_calculate_intnbit_weight_sizes` 精确记账（见 §2.8）。

---

## 6. `memory_plan`（experimental）：从 snapshot 学习固定 arena

### 6.1 要解决的问题

**【源码确认】** 模块 docstring（`torchrec/experimental/memory_plan/planner.py:10-24`）：训练每步都会发出几乎相同的一串「大而短命」的分配；CUDA caching allocator 先到先得，交错的生命周期把空闲内存切成后来请求用不上的洞。memory plan 给每个重复出现的分配一个**固定 arena 偏移**，按生命周期装箱，使内存无法碎片化。

**【源码确认】** 定位：这是 `torchrec/experimental/`，且「Serving a plan at runtime needs allocator support that is not part of this module」——即本模块只负责**学习 plan**，运行时服务需要外部 allocator 支持（`:23`）。

### 6.2 输入：memory snapshot

`read_snapshot.py` 只读 snapshot、不录制（`torchrec/experimental/memory_plan/read_snapshot.py:10-21`）：

| 函数 | 作用 | 行号 |
| --- | --- | --- |
| `iteration_bounds` | 取 marker（默认 `"## memory_plan_step ##"`）的 END 时刻作为步边界 | `:43-68` |
| `candidates` | 默认流上、`round_size(size) >= min_bytes` 的 alloc | `:71-88` |
| `frees` | 每个 alloc 的 `free_requested` / `free_completed` 位置 | `:91-103` |
| `lifetimes` | 每个候选的生命周期（按「请求数」计），分「到 free 请求」和「到可复用」两个口径——两者差异来自 `record_stream` | `:106-122` |
| `by_period` | 候选按 period 归组 | `:125-133` |
| `regular_window` | 找「分配个数最常见」的一段连续 period，避开每 N 步一次的额外工作 | `:136-174` |
| `allocated_by_event` | 每个 trace 事件后的请求字节数（从 snapshot 时刻倒推） | `:177-199` |
| `reserved_bytes` / `window_reserved_peak` | 窗口内 reserved 峰值（从 segment 事件倒推） | `:202-237` |

`round_size` 是 512 字节对齐（`:51-52`）。

### 6.3 学习流程

**【源码确认】** `MemoryPlanner` 的形状刻意仿照 `EmbeddingShardingPlanner`：planner 决定「哪些 position 被规划、slot 多大、生命周期多长」，**装箱算法是可注入的 `Packer`**（默认 `CyclicFirstFit`）（`torchrec/experimental/memory_plan/planner.py:339-370`、`:77-108`）。

`_align` 阶段（`:413-466`）：

1. 用 `iteration_bounds(...)[::steps_per_period]` 得到 period 边界；period 0 与最后一个被 trace 起止截断，不用于学习（`:426-432`）。
2. `_pick_template`：取「分配个数最常见」的 period 中，与其他同个数 period 逐位置吻合最多的那个作为模板（`:236-248`）。
3. `_aligned_positions`：把每个 period 对齐到模板。个数相同就逐位比；否则用 `difflib.SequenceMatcher` 对齐「公共两端之间」的部分（SequenceMatcher 在重复 size 多时是二次的，所以只处理中间段）（`:163-208`）。
4. `_merge_positions`：每个 position 取**最大 size**和**最长生命周期**；生命周期只在 period 与模板一一对应时才学（`:261-296`）。
5. `_unmatched`：统计没被模板匹配的字节占比与 trace 索引（`:299-313`）。

`_size_and_pack` 阶段（`:468-499`）：

- `lives = requested + delay`：`delay` 是 `record_stream` 造成的释放延迟，默认取中位数，或按 size class 池化后取分位数（`_pooled_delays`，`:211-223`）。
- `slot` = 最大 size，`varies` 的位置加 `slot_headroom`（默认等于 `tolerance`）（`_slot_sizes`，`:316-327`）。
- **活满整个 period 的 position 不规划**（`life < n`）；`max_life_jitter` 可把生命周期抖动大的位置排除（`:480-488`）。
- `CyclicFirstFit.pack` 在「按 size 降序」和「按 life 降序」两种顺序里取 arena 更小的那个（`:102-108`）；`_pack_cyclic` 在环形时间线上做贪心 first-fit，生命周期跨 period 末尾时拆成两段（`:111-160`）。
- arena 向上取整到 2 MiB（`:494`）。

默认超参：`tolerance=0.3`、`min_bytes=8 MiB`（`:372-386`）。

### 6.4 节省量估算

**【源码确认】** `plan_owned` 给出「plan 会从 arena 服务哪些分配」（是**下界**：arena 也可能拒绝超出规划生命周期的分配，`planner.py:502-527`）；`unplanned_peak` 给出 arena 之外一切东西的请求字节峰值，`lend_arena` 版本允许其余分配借用 arena 空隙（乐观界，`:530-570`）。

**【源码确认】** `tools/savings_estimate.py` 的口径（`:10-27`、`:61-116`）：

```
overhead          = max(1, reserved_peak / requested_peak)          # 无 plan 时 reserved/requested 比
planned_footprint = arena + ceil(unplanned_peak * overhead)
saving            = reserved_peak - planned_footprint               # 可为负
optimistic_saving = reserved_peak - arena - shared_peak
```

docstring 明确提醒：fallback 部分仍要付原生 allocator 的取整与碎片，所以用 job 自己的 reserved/requested 比来缩放；「Calibrate it against reserved memory in an A/B before ranking jobs by it」（`:17-21`）。默认参数对齐 `MemoryPlanManager`：`min_bytes=8 MiB`、`tolerance=0.3`、`slot_headroom=0.15`、`release_delay_quantile=0.9`（`:52-58`）。

CLI：

```bash
python -m torchrec.experimental.memory_plan.tools.savings_estimate \
    snapshot.pickle --marker "## memory_plan_step ##" --train 10 -o plan.json
```

**【源码确认】** plan 可落盘复用（`plan_file.py:10-24`、`:46-99`）：JSON 存 `sizes / slots / offsets / lives / arena / min_size / tolerance` + 写入方附加的 metadata；写临时文件再 `os.replace` 保证原子性；「A job never reads this file to serve a plan: the planner hands plans to the allocator in memory」。

**【待验证】** 运行环境里没有 `MemoryPlanManager`（docstring 提到它在 learning 子进程里学 plan，`planner.py:19-22`），本文无法确认它在本仓库中的实现位置；`torchrec/experimental/memory_plan/` 下只有 `plan_file.py` / `planner.py` / `read_snapshot.py` / `tools/` / `tests/`。

---

## 7. Triton 内核优化

### 7.1 Triton TBE 的定位

**【源码确认】** `TritonBatchedFusedEmbeddingBag` 的 docstring：「Triton-based implementation of BatchedFusedEmbeddingBag」，用 `TritonTableBatchedEmbeddingBags` 替代 `SplitTableBatchedEmbeddingBagsCodegen`，「provides a portable alternative to the CUDA-based implementation while maintaining compatible interfaces」（`torchrec/distributed/batched_embedding_kernel.py:4895-4904`）。只支持 CUDA（`:4929-4932`）。

**【源码确认】** 定位更精确的说法在后向配置里：TBE 不做 tensor-core 计算，所以 kernel body 是硬件可移植的，**所有 target 跑同一份 Triton 源码**，只有配置值按硬件不同，硬件专属执行特性（CLC 需要 Blackwell 上的 TLX）是**叠加开关**而不是另一套 kernel（`torchrec/distributed/triton_tbe/triton_tbe_backward_config.py:10-19`）。

**【源码确认】** 类层次（`torchrec/distributed/triton_tbe/`）：

```
TritonTableBatchedEmbeddingBags            (triton_table_batched_embeddings.py:4943)
├── TritonUVMTableBatchedEmbeddingBags     (triton_uvm_table_batched_embeddings.py:18)   权重在 managed / host-mapped
│   ├── TritonUVMCappedTableBatchedEmbeddingBags  (:63)                                    forward block 上限
│   └── TritonUVMCachingTableBatchedEmbeddingBags (triton_uvm_caching_...:1187)            Triton 侧 UVM cache
└── ChunkedTritonTableBatchedEmbeddingBags (triton_table_batched_embeddings.py:5714)        调用方持有 chunk
```

**【源码确认】** 选择逻辑在 `TritonBatchedFusedEmbeddingBag.__init__`（`batched_embedding_kernel.py:4970-5012`）：`TRITON_UVM` + 配了 `cache_sets` → caching 版；`TRITON_UVM` + 配了 `forward_block_limit` / `vbe_forward_block_limit` → capped 版；两者同时配则 `ValueError`；`cute_kernels=True` 要求 `FUSED_TRITON`（HBM 权重）且 GPU 是 sm_100+（`:5008-5012`；Triton 侧校验在 `triton_table_batched_embeddings.py:5006-5007`）。

**【源码确认】** Triton TBE 的优化器状态接口与 FBGEMM 对齐：`get_optimizer_state()` 对 `EXACT_SGD` 返回空 dict 列表，对 `EXACT_ROWWISE_ADAGRAD` 返回 `[{"sum": tensor}]`，其他优化器 `NotImplementedError`（`triton_table_batched_embeddings.py:5658-5676`）。

**【源码确认】** 因为 Triton kernel 异步执行而 NCCL 可能在另一条流上，TBE 提供 `record_forward_event` / `wait_for_forward` 做显式同步，注释说否则可能 NCCL 超时（`:5678-5712`）。lookup 侧在 output_dist 前调用（`torchrec/distributed/embeddingbag.py:2199-2205`）。

### 7.2 后向分层与硬件调参

**【源码确认】** `TbeBackwardConfig`（`triton_tbe_backward_config.py:32-94`）的旋钮与理由（注释里有实测数字）：

| 旋钮 | 含义 | 关键注释 |
| --- | --- | --- |
| `short_run_programs` / `long_run_fused_programs` / `long_run_accum_programs` | 三个后向 tier 的 program 数；kernel 用 while-loop 自分发，是吞吐旋钮而非正确性约束 | 「segment lengths within one batch span several orders of magnitude」 |
| `long_run_threshold` | run 长度超过它就从 short-run tier 转到 long-run（拆分 + 原子累加）tier | 默认 256 |
| `short_run_buffer_size_*` | short-run 每次迭代取多少行；每行要保持 `BLOCK_SIZE` 个 64 位地址，是 MLP 与寄存器占用（进而 occupancy）的权衡 | 注释给了 weighted=4 在 `BLOCK_SIZE=256` 时 125 寄存器/线程、24.8% occupancy，对比 CUDA TBE 的 40 / 68.3% |
| `long_run_accum_buffer_size_*` / `long_run_fused_buffer_size_*` | 同类权衡 | 「byte-identical memory traffic and an identical global-load request count, so the entire delta is latency hiding」 |
| `enable_dim_bucketing` | short-run 按 `next_pow2(D)` 分桶 launch，每个 launch 用自己的 `BLOCK_SIZE` | 呼应 §3.4 的 dim bucketing，但这是 **kernel 内部**的分桶 |
| `allow_clc` | Blackwell-only 的 Cluster Launch Control 工作窃取 | 纯叠加 |
| `allow_tma_reduce` | Blackwell + TLX 的 TMA bulk atomic reduce，替代 `tl.atomic_add` | 只在 fused long-run 路径可达 |

已配置 target：`blackwell`（实测，short-run grid 取 32× base grid，可移植路径 0.97× CUDA TBE，叠 CLC 1.01×）、`hopper`（**UNTUNED**，注释指出 base grid 明显偏小，调 `short_run_programs` 最可能见效）、`mi300x`（**UNTUNED**）（`:97-159`）。基础 grid 常量：CUDA `24576 = 192 SM × 32 warps × 4 waves`，AMD `65536 = 256 CU × 64 warps × 4 waves`（`:28-29`）。

**【源码确认】** AMD 走独立的 kernel 变体（无 CLC、FP32 累加、portable `tl.range`），从 `ads_mkl.ops.triton.amd` 导入（`triton_table_batched_embeddings.py:59-79`）。可选的 CuTe DSL launcher（`cute_kernels=True`）由 `_cute_or` 注入（`:81-91`）。

**【源码确认】** forward 侧 kernel 变体（按需选）：weighted / weighted_capped / unweighted / unweighted_capped / unweighted_parallel_bags / unweighted_vbe / single_boundary / chunked / small_table（`triton_table_batched_embeddings.py:815`、`:1007`、`:1216`、`:1475`、`:1581`、`:1674`、`:1832`、`:2016`、`:2374`）。最近一次提交 `23ccabed` 的标题就是「Stop recompiling the capped Triton TBE forwards per batch size」。

### 7.3 Triton UVM / caching

**【源码确认】** `TritonUVMTableBatchedEmbeddingBags` 用 `new_managed_tensor` 或（`uvm_host_mapped=True` 时）`new_unified_tensor(..., is_host_mapped=True)` 分配权重，且 **forward-only**（`torch.no_grad()`）（`triton_uvm_table_batched_embeddings.py:18-61`）。

**【源码确认】** caching 版的 forward kernel 先查 `cache_locations_ptr`：命中读 HBM cache 行，未命中读 UVM 行，用 `tl.where` 合并（`triton_uvm_caching_table_batched_embeddings.py:27-50`）。配套 kernel：`_triton_uvm_cache_reserve_lru_kernel` / `_reserve_kernel` / `_copy_kernel` / `_commit_kernel` / `_copy_lru_kernel` / `_lookup_kernel`（`:616`、`:707`、`:867`、`:959`、`:998`、`:1102`）。

### 7.4 `torchrec/sparse/triton_*.py` 算子清单

| 文件 | 入口 | 优化/替代对象 | 动机（源码依据） |
| --- | --- | --- | --- |
| `triton_permute_2d.py` | `triton_permute_2d_sparse_data`（`:200`）、`should_use_triton`（`:176`） | `fbgemm.permute_2D_sparse_data` | fbgemm 按 32 连续 segment 分块、按 16B 对齐逐段选 uint4/scalar。**段很多**（5.2M 段、均长 0.6 元素时 610us 搬 3.1M 值）与**段长跨 key 偏斜**（sigma 4→6→8 时 1470→1889→2173us，而 Triton 保持 1172→1257→1300us）两个场景 Triton 赢。阈值 `MIN_SEGMENTS = 700_000`（<700k 全部交给 fbgemm，fbgemm 32-103us vs Triton 94-320us），另有 gfx950 长段路由开关（`:10-29`、`:40-46`、`:176-198`） |
| `triton_batch_index_select.py` | `triton_batch_index_select_dim0`（`:692`） | batch index select（dim0） | 有 bucket / counted-scatter / sorted-reduction 多条路径，阈值常量 `_BUCKETING_MIN_OUTPUT_ELEMENTS = 4M`、`_COUNTED_SCATTER_MIN_ROW_FRACTION = 0.5`、`_SORTED_REDUCTION_MIN_OUTPUT_ELEMENTS = 512M`（`:22-24`）；反向有 sorted / counted 两条实现（`:102`、`:150`、`:232`、`:429`） |
| `triton_keyed_jagged_index_select.py` | `triton_keyed_jagged_index_select_dim1`（`:310`） | KJT 按 dim1 选择 | 把「选中段的 lengths/offsets 计算」融进一个 kernel（`_selected_metadata_kernel`，`:25`），`_MAX_FUSED_METADATA_SEGMENTS = 4096`（`:21`） |
| `triton_jagged_to_padded_dense.py` | `triton_jagged_to_padded_dense`（`:178`） | jagged ↔ padded dense | 行独立、每 program 流式处理一行 tile（`:22-40`），含反向 `_padded_dense_to_jagged_kernel`（`:58`） |
| `triton_pack_segments.py` | `triton_pack_segments`（`:169`） | segment pack / unpack | 带宽受限的纯拷贝，一个固定 streaming tile 覆盖（`:21-40`、`:55`） |
| `triton_permute_multi_embedding.py` | `triton_permute_multi_embedding`（`:329`） | 多 embedding 同时 permute | autotune 把 batch tiling 与 warp 数解耦，让 16-bit 类型每线程有足够拷贝工作量摊薄索引与访存指令（`:22-34`） |
| `triton_quantized_comm.py` | `triton_float_to_fused8bitrowwise_quantized`（`:174`）等 8 个入口 | 通信量化 codec | fused 8-bit rowwise、bfloat16、MX4（group size 32）三种 codec 的量化/反量化；MX4 复用 fbgemm 的 `triton_quantize_mx4` / `triton_dequantize_mx4`（`:17-26`、`:174`、`:224`、`:267`、`:294`、`:321`、`:359`） |

**【源码确认】** 这些算子都注册了 `register_fake`（FakeTensor 支持）与自定义 autograd Function（`_setup_context` / `_backward`），说明面向 `torch.compile` / FX 场景。

**【源码确认】** `triton_permute_2d` 的正确性判据是 `torch.equal`（纯 gather-copy 无算术），docstring 说明理由：容差会掩盖「segment 边界差一」这种失败模式（`:25-28`）。

### 7.5 Triton 内核优化动机归纳

| 动机 | 例子 |
| --- | --- |
| 硬件可移植（同一份源码跑 CUDA / AMD） | Triton TBE 后向（`triton_tbe_backward_config.py:10-19`） |
| 避开 FBGEMM 的固定 launch 形状 | `triton_permute_2d`（段多 / 段长偏斜） |
| 融合多个小 kernel，减少 launch 与中间张量 | `_selected_metadata_kernel` |
| 减少寄存器压力 / 提升 occupancy | 后向 buffer size 调优（实测 158→62 寄存器、17.6%→44.7% occupancy） |
| 硬件新特性叠加（CLC、TMA reduce） | Blackwell 配置 |
| 通信字节数压缩 | `triton_quantized_comm` 的 8bit / bf16 / MX4 |

---

## 8. 瓶颈识别方法与调优入口

### 8.1 三条证据链

```mermaid
flowchart LR
    A["planner stats<br/>(静态估算)"] --> D["判断: 哪张表 / 哪个 kernel / 哪一层的预算超了"]
    B["memory snapshot<br/>(torch.cuda.memory._snapshot)"] --> E["判断: 碎片 / 生命周期交错 / reserved vs requested"]
    C["profiler trace<br/>(record_function 标注)"] --> F["判断: 哪个 kernel / 哪段 a2a / prefetch 是否隐藏成功"]
    D --> G["调参: compute_kernel / cache_load_factor / 分片方式 / 预留策略"]
    E --> H["调参: memory_plan / allocator 配置 / stashing"]
    F --> I["调参: dim bucketing / kernel 变体 / 通信编解码"]
```

### 8.2 planner stats（静态）

**【源码确认】** 入口：`EmbeddingStats.log`（`torchrec/distributed/planner/stats.py:159`）。要看的四行（`:352-375`）：

- `Compute Kernels Embedding Weights` / `Optimizer State` / `Total Estimated Memory`：定位是权重、优化器还是 I/O 占大头。
- 每 shard 的 `HBM: x GB, DDR: y GB, SSD: z GB`（`:371`）。
- `Sparse only Max/Min HBM` 与 `Max/Min/Mean HBM`（`:582-603`）：定位 rank 间不均衡。
- perf 五段拆分（`:326`）：定位是 compute 还是 comms。

**【源码确认】** 已知口径陷阱：KEY_VALUE + `POST_PARTITION` 时 stats 的 HBM 是 `PER_SHARD` 记账，不是校验值（`planner/types.py:1891-1897`）。

### 8.3 memory snapshot（动态）

**【源码确认】** `torchrec/utils/memory_snapshot_replay.py`（`:10-33`）：把 snapshot 里的每次 alloc/free（同样大小、顺序、流）**重放**进 caching allocator，不需要模型，几秒内就能测出「某种 allocator 配置能否应付这个 job 的碎片」。参数：`--scale`（放大/缩小以便本地 GPU 放得下，结果再除回去）、`--marker`（按 `record_function` 的 END 切步）、`empty_cache_after`（某些步后释放 cache）。

`ReplayResult`（`:119-142`）给出：`peak_reserved` / `peak_allocated` / `recorded_peak_reserved`（原 job 的峰值，用于对比）/ `peak_reserved_by_step` / `alloc_retries` / `ooms`。

**【源码确认】** 重放细节：录制开始前就存在的块（参数、优化器状态）没有 alloc 事件，按地址顺序先分配；free 按 `free_completed` 重放，让 allocator 看到与原 job 相同的空闲块；每条录制流映射到一条独立 CUDA 流（`:18-22`、`:163-212`）。

**【源码确认】** 用法（`:29-32`）：

```bash
python -m torchrec.utils.memory_snapshot_replay \
    snapshot.pickle --scale 0.5 --marker "## zero_grad ##"
```

配合 §6 的 `savings_estimate` 可以先离线估计 plan 能省多少，再决定是否接入。

### 8.4 trace 标注

**【源码确认】** 仓库里已有大量 `record_function` 标注可直接用于 trace 归因：

- memory stashing：`stash {label} to host ({size})`、`restore ...`（`memory_stashing.py:793`、`:887`）；chunked copy 有自己的标注。
- pipeline：`_prefetch_embeddings {name}: {index}`（`train_pipeline/utils.py:1057-1059`）、`restore_optimizer_state` / `stash_optimizer_state` / `restore_embedding_weights`（`experimental_pipelines.py:1116`、`:1188`、`:1338`）。
- TensorPool：`## TensorPool Lookup ##`、`## TensorPool update ##`（`modules/object_pool_lookups.py:679`、`:684`）。
- planner：`@_torchrec_method_logger()` / `EventLoggingHandler.event_logger(TorchrecComponent.PLANNER)`（`shard_estimators.py:155`、`:170`）。
- embedding 事件：`maybe_annotate_embedding_event(EmbeddingEvent.LOOKUP / OUTPUT_DIST, ...)`（`embeddingbag.py:2192-2195`、`:2219-2222`）。

### 8.5 调优入口清单

| 症状 | 先看 | 调什么 |
| --- | --- | --- |
| planner 报 `INSUFFICIENT_STORAGE` | stats 的 `Compute Kernels Total Estimated Memory` | 换 kernel（UVM / KEY_VALUE）、加 `max_l1_cache_size` 上限、调 `FixedPercentageStorageReservation` |
| HBM 峰值远高于 planner 估算 | snapshot replay 的 `peak_reserved` vs `recorded_peak_reserved`、`alloc_retries` | `PYTORCH_CUDA_ALLOC_CONF`、memory_plan、减少临时 buffer |
| UVM cache miss 高 | `EmbeddingOffloadStats.expected_miss_rate(clf)`、`gather_ssd_cache_stats` | `cache_load_factor`、dim bucketing、换 `cache_algorithm` |
| prefetch 没隐藏住延迟 | trace 里 prefetch 与 forward 是否重叠 | 确认 `prefetch_pipeline=True`（否则还有正确性风险）、`multipass_prefetch_config` |
| 碎片严重 | snapshot 的 `reserved` vs `requested` | memory_plan、`savings_estimate` 先估收益 |
| 分组太碎 / kernel launch 太多 | `log_tbe_composition` 日志（`embedding_sharding.py:731`） | 减少每表 fused params、`use_one_tbe_per_table`、dim bucketing 策略 |
| host 内存吃紧 | `maybe_start_host_mem_logger` | `maybe_trim_pinned_host_cache`、`l2_cache_size` |

---

## 9. 关键源码索引表

| 主题 | 位置 | 说明 |
| --- | --- | --- |
| `EmbeddingComputeKernel` 枚举 | `torchrec/distributed/embedding_types.py:90-114` | 14 个 kernel |
| kernel → `EmbeddingLocation` | `torchrec/distributed/embedding_types.py:174-201` | 唯一映射 |
| DTensor vs ShardedTensor | `torchrec/distributed/embedding_types.py:117-171` | KEY_VALUE 的限制 |
| sharder 支持的 kernel | `torchrec/distributed/embedding_types.py:651-681`、`:785-796` | 训练 / 量化 |
| `storage_usage` | `torchrec/distributed/embedding_types.py:687-696`、`:802-811` | BASE / BASE_QUANT |
| KV L1 预分组接口 | `torchrec/distributed/embedding_types.py:698-722` | `key_value_l1_grouping_sharding_types` |
| `GroupedEmbeddingConfig` | `torchrec/distributed/embedding_types.py:327-337` | 分组产物 |
| `ParameterStorage` / `StorageUsageType` | `torchrec/distributed/types.py:192-206` | hbm / ddr / ssd |
| `CacheParams` | `torchrec/distributed/types.py:655-716` | UVM cache 参数 |
| `KeyValueParams` | `torchrec/distributed/types.py:719-805` | SSD TBE / PS 参数 |
| `get_tensor_size_bytes` | `torchrec/distributed/types.py:1453-1466` | UInt4/UInt2 折算 |
| `compute_storage_usage` | `torchrec/distributed/types.py:1469-1501` | 权重记到哪一层 |
| `BaseBatchedEmbeddingBag` | `torchrec/distributed/batched_embedding_kernel.py:3944-4155` | forward / state_dict / split weights |
| `BatchedFusedEmbeddingBag` | `torchrec/distributed/batched_embedding_kernel.py:4750-4893` | FBGEMM SplitTBE 构造 |
| `BatchedDenseEmbeddingBag` | `torchrec/distributed/batched_embedding_kernel.py:6415-6510` | DP + fp32 grad |
| `KeyValueEmbeddingBag` | `torchrec/distributed/batched_embedding_kernel.py:4157-4344` | SSD TBE |
| `ZeroCollisionKeyValueEmbeddingBag` | `torchrec/distributed/batched_embedding_kernel.py:4345-4749` | 虚拟表 |
| `TritonBatchedFusedEmbeddingBag` | `torchrec/distributed/batched_embedding_kernel.py:4895-5160` | Triton TBE 选型 |
| `ShardedBatchedFusedEmbeddingBag` | `torchrec/distributed/batched_embedding_kernel.py:6129-6414` | 2D 全分片 all-gather |
| `_populate_ssd_tbe_params` | `torchrec/distributed/batched_embedding_kernel.py:818-910` | fused params → SSD TBE |
| `_ssd_tbe_cache_sets` | `torchrec/distributed/batched_embedding_kernel.py:743-768` | L1 cache_sets |
| `key_value_l1_device_bytes` | `torchrec/distributed/batched_embedding_kernel.py:771-815` | 运行期 L1 字节 |
| `_populate_zero_collision_tbe_params` | `torchrec/distributed/batched_embedding_kernel.py:1019-1138` | 淘汰策略 → TBE 参数 |
| `EmbeddingFusedOptimizer` | `torchrec/distributed/batched_embedding_kernel.py:1888-2331` | 优化器状态打包 |
| `KeyValueEmbeddingFusedOptimizer` | `torchrec/distributed/batched_embedding_kernel.py:1310-1477` | KV 优化器状态 |
| `get_state_dict` | `torchrec/distributed/embedding_kernel.py:417-627` | ShardedTensor / DTensor 权重暴露 |
| `_weight_init_on_cpu_from_config` | `torchrec/distributed/embedding_kernel.py:355-382` | host 初始化权重 |
| lookup → kernel 类（pooled） | `torchrec/distributed/embedding_lookup.py:703-809` | |
| lookup → kernel 类（sequence） | `torchrec/distributed/embedding_lookup.py:259-378` | |
| `prefetch`（pooled） | `torchrec/distributed/embedding_lookup.py:811-864` | 含 `prefetch_pipeline` 校验 |
| `prefetch`（sequence） | `torchrec/distributed/embedding_lookup.py:380-420` | |
| `group_tables` | `torchrec/distributed/embedding_sharding.py:590-737` | 分组键 |
| `_get_grouping_fused_params` | `torchrec/distributed/embedding_sharding.py:484-511` | 剔除 3 个每表参数 |
| `_get_compute_kernel_type` | `torchrec/distributed/embedding_sharding.py:514-531` | UVM → FUSED 归一 |
| `_prefetch_and_cached` | `torchrec/distributed/embedding_sharding.py:534-558` | HBM cache 判定 |
| `_get_weighted_avg_cache_load_factor` | `torchrec/distributed/embedding_sharding.py:452-481` | 组级 clf |
| `EmbDimBucketer` | `torchrec/distributed/embedding_dim_bucketer.py:16-153` | 3 种分桶策略 |
| planner 常量与带宽模型 | `torchrec/distributed/planner/constants.py:19-132` | `kernel_bw_lookup` |
| `EmbeddingStorageEstimator` | `torchrec/distributed/planner/shard_estimators.py:132-319` | 存储估算入口 |
| `calculate_pipeline_io_cost` | `torchrec/distributed/planner/shard_estimators.py:322-362` | pipeline 系数 |
| `_calculate_shard_storages_and_cache_sizes` | `torchrec/distributed/planner/shard_estimators.py:459-667` | 主体 |
| `_calculate_key_value_l1_cache_sizes` | `torchrec/distributed/planner/shard_estimators.py:426-456` | PER_SHARD L1 记账 |
| `_calculate_cache_aux_state_sizes` | `torchrec/distributed/planner/shard_estimators.py:1252-1270` | `rows*(4+clf*16)` |
| `_get_optimizer_multipler` | `torchrec/distributed/planner/shard_estimators.py:1288-1301` | 优化器乘数 |
| `_calculate_intnbit_weight_sizes` | `torchrec/distributed/planner/shard_estimators.py:1116-1153` | IntNBit 行布局 |
| `_maybe_charge_weights_to_ddr` | `torchrec/distributed/planner/shard_estimators.py:1156-1203` | `weight_init_on_cpu` |
| `EmbeddingOffloadStats` | `torchrec/distributed/planner/shard_estimators.py:1304-1370` | miss 率曲线 |
| 预留策略 | `torchrec/distributed/planner/storage_reservations.py:38-649` | 4 种 |
| planner stats | `torchrec/distributed/planner/stats.py:326-390`、`:582-603` | kernel 维度四张表 |
| `KeyValueL1Booking` | `torchrec/distributed/planner/types.py:1873-1902` | PER_SHARD / POST_PARTITION |
| POST_PARTITION 校验 | `torchrec/distributed/planner/planners.py:1510-1579` | 精确 L1 校验 |
| memory stashing | `torchrec/distributed/memory_stashing.py:192-1531` | EMS / OMS |
| stashing 配置日志 | `torchrec/distributed/memory_stashing.py:1642-1766` | `StashingConfig` |
| FP32 DP 梯度 | `torchrec/distributed/dp_fp32_grad.py:8-232` | |
| gradient accumulation | `torchrec/distributed/train_pipeline/gradient_accumulation.py:258-759` | |
| 分片对象池（性质澄清） | `torchrec/distributed/object_pool.py:25-150`、`tensor_pool.py:82-187` | K-V 存储，非复用池 |
| 池的 UVM 承载 | `torchrec/modules/object_pool_lookups.py:636-733` | `new_unified_tensor` / UVM-caching TBE |
| memory_plan 学习 | `torchrec/experimental/memory_plan/planner.py:10-570` | |
| memory_plan 读 snapshot | `torchrec/experimental/memory_plan/read_snapshot.py:10-237` | |
| memory_plan 落盘 | `torchrec/experimental/memory_plan/plan_file.py:10-99` | |
| 节省量估算 | `torchrec/experimental/memory_plan/tools/savings_estimate.py:10-267` | |
| snapshot 重放 | `torchrec/utils/memory_snapshot_replay.py:10-279` | |
| Triton TBE 主类 | `torchrec/distributed/triton_tbe/triton_table_batched_embeddings.py:4943-5712` | |
| Triton TBE 后向配置 | `torchrec/distributed/triton_tbe/triton_tbe_backward_config.py:10-226` | |
| Triton UVM / caching | `torchrec/distributed/triton_tbe/triton_uvm_table_batched_embeddings.py:18-81`、`triton_uvm_caching_table_batched_embeddings.py:27-1187` | |
| sparse Triton 算子 | `torchrec/sparse/triton_*.py` | 见 §7.4 |

---

## 10. 待验证问题

1. **EMS 是否进入 planner 预算**：`ShardingOption.stash_weights` 存在且 docstring 声称 planner 会据此调整存储估算，但在 `shard_estimators.py` / `storage_reservations.py` 中搜不到任何 `stash` 引用。需确认是「由外部框架通过 `StorageReservation` 预留」还是「本 commit 尚未实现」。见 §5.2。
2. **`kernel_bw_lookup` 里 UVM 的 `/10`**：来源与是否需要按机型重新标定，代码无解释。见 §1.3。
3. **`KEY_VALUE` 的 `ssd_mem_bw` 估算**：代码自带 `# TODO: revisit whether this estimation makes sense`，100 MB/s 是否还适用于 NVMe。见 §1.3。
4. **`CACHELINE_BUCKETS` 未被 `group_tables` 使用**：实现存在但只在 docstring 里被推荐。是否有实验数据支撑启用后的收益。见 §3.4。
5. **`MemoryPlanManager` 的实现位置**：`memory_plan` docstring 多次提到它，但该目录只有 `planner.py` / `read_snapshot.py` / `plan_file.py` / `tools/`。见 §6.4。
6. **FUSED 表 + gradient accumulation 的语义**：fused 优化器在 backward 内立即更新权重，GA 窗口内是否被有意接受为 K 次小步。见 §5.3。
7. **训练侧 `QUANT_UVM` 的实际使用面**：`shard_estimators.py:556-568` 专门处理「训练 sharder 的 QUANT_UVM 是推理 TBE」，但 `BaseEmbeddingSharder.compute_kernels` 并不返回 `quant_uvm`。这条路径由哪个 sharder / enumerator 打开，需确认。
8. **`_PinnedHostCacheTrimmer` 的触发条件**：由哪些环境变量驱动、默认是否开启，本文未展开（`batched_embedding_kernel.py:3300-3428`）。
9. **`memory_plan` 的运行时服务**：`PlannedPool.load_plan` 被提到（`planner.py:60`）但不在本仓库，运行时接入的前置条件未知。
10. **环境限制**：本仓库未安装 `fbgemm_gpu`，无法 `import torchrec.distributed`，因此本文所有结论均为静态阅读，**没有任何运行验证**；行号对应 commit `23ccabed`。
