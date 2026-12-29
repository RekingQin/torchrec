# TorchRec 整体架构分析（Phase 1）

> 分析基准：`/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 标签：【源码确认】【运行验证】【设计推断】【待验证】。模块细节见 `modules/`，流程见 `workflows/`，专题见 `topics/`。

---

## 1. 设计目标

TorchRec 的目标不是"做一个推荐模型"，而是**为大规模推荐系统提供稀疏性与并行性的基础设施原语**（`README.MD:5-7`）。具体可拆为四个可验证的工程目标：

| 目标 | 落地机制 | 关键源码 |
| --- | --- | --- |
| 任意大的 embedding 表可训练 | 表按行/列/表维度切分到多 rank，稠密部分保持数据并行 | `torchrec/distributed/types.py:142-162`（`ShardingType`） |
| 切分方案自动生成 | Planner 枚举 × 提议 × 分区 × 成本估算，输出 `ShardingPlan` | `torchrec/distributed/planner/planners.py:933` |
| 切分后仍高效 | all-to-all 交换稀疏特征与 pooled 输出，并与 H2D/计算重叠 | `torchrec/distributed/embeddingbag.py:2023-2120`、`torchrec/distributed/train_pipeline/train_pipelines.py:733` |
| 稀疏算子高效 | FBGEMM TBE 融合 kernel + optimizer 与反向融合 | `torchrec/distributed/batched_embedding_kernel.py`、`torchrec/optim/apply_optimizer_in_backward.py` |

---

## 2. 核心设计思想

### 2.1 稀疏与稠密分离：只有 embedding 模块走模型并行

【源码确认】`DistributedModelParallel._shard_modules_impl` 只替换**在 plan 中有条目**的模块，其余子模块原样保留（`torchrec/distributed/model_parallel.py:706-758`）：

```
_shard_modules_impl(module, path)
  ├─ 已是 ShardedModule → 直接返回（支持预分片模块）
  ├─ self._plan.get_plan_for_module(path) 非空 → sharder.shard(...) 生成 ShardedModule
  └─ 否则递归 named_children()，逐个替换
```

随后 `init_data_parallel()` 用 `DefaultDataParallelWrapper.wrap` 把**未被分片的模块**包进 DDP/FSDP（`model_parallel.py:603-618`、`model_parallel.py:183-350`）。这构成"混合并行"：embedding 表模型并行、MLP 等稠密层数据并行。

【设计推断】该设计的直接收益是：模型代码作者只需写 `EmbeddingBagCollection` 这样的普通 `nn.Module`，并行策略完全由 plan 决定，训练代码与单卡代码几乎一致（`model_parallel.py:433-446` 的 docstring 示例即是"meta device 建模 → DMP 包装 → 初始化权重"）。

### 2.2 三段式 ShardedModule + 惰性 Awaitable

【源码确认】所有模型并行模块实现同一契约（`torchrec/distributed/types.py:1295-1386`）：

```1373:1386:torchrec/distributed/types.py
    def forward(self, *input, **kwargs) -> LazyAwaitable[Out]:
        ctx = self.create_context()
        dist_input = self.input_dist(ctx, *input, **kwargs).wait().wait()
        return self.compute_and_output_dist(ctx, dist_input)
```

- `input_dist` 返回 `Awaitable[Awaitable[CompIn]]`（`types.py:1338-1344`）——**双层 awaitable**：外层对应"特征 splits 的通信"，内层对应"特征张量的通信"，这正是 KJT all-to-all 分两步（先交换长度/切分信息，再交换数据）的体现。
- `output_dist` 返回 `LazyAwaitable[Out]`（`types.py:1350-1352`），**延迟到真正使用输出时才触发通信/等待**，从而让多个 sharded 模块的通信自然重叠。
- `compute_and_output_dist` 默认实现为 `compute` 后立即 `output_dist`（`types.py:1362-1371`），但允许子类在"某个 sharding 的 lookup 一完成就立刻发起它的输出通信"，实现更细粒度的重叠。

【源码确认】`ShardedEmbeddingBagCollection` 的实现严格对应这三段：
- `input_dist`（`torchrec/distributed/embeddingbag.py:2023-2120`）：KJT 校验/按 `_features_order` permute → 计算 mean-pooling divisor → `features.split(self._feature_splits)` 按 sharding 分组 → 对每个 sharding 调用其 `input_dist`，并把 `EmbeddingShardingContext` 记录进 ctx → 返回 `KJTListSplitsAwaitable`。
- `compute`（`embeddingbag.py:2122-2131`）：`[lookup(features) for lookup, features in zip(self._lookups, dist_input)]`。
- `output_dist`（`embeddingbag.py:2133-2179`）：逐 sharding 调 `dist(embeddings, sharding_context)`，再组装为 `EmbeddingBagCollectionAwaitable`（定长 batch）或 `VariableBatchEmbeddingBagCollectionAwaitable`（变长 batch，需 `inverse_indices`），并挂接 mean-pooling 回调。

【源码确认】`EmbeddingEvent` 枚举（`types.py:165-176`）为这三段提供了 trace 埋点：`KJT_SPLITS_DIST`、`KJT_TENSORS_DIST`、`LOOKUP`、`OUTPUT_DIST`、`OUTPUT_DIST_WAIT`，与上面的三段式一一对应，是理解性能剖析口径的关键。

### 2.3 计划驱动：规划（plan）与执行（shard）彻底分离

【源码确认】DMP 构造时若未显式传入 plan，会用 `EmbeddingShardingPlanner` + `Topology` 生成；有进程组时走 `collective_plan`（`model_parallel.py:514-528`）：

```514:528:torchrec/distributed/model_parallel.py
        if plan is None:
            planner = EmbeddingShardingPlanner(
                topology=Topology(
                    local_world_size=get_local_size(self._env.world_size),
                    world_size=self._env.world_size,
                    compute_device=self.device.type,
                    pod_size=get_topology_domain_multiple(),
                )
            )
            pg = self._env.process_group
            if pg is not None:
                plan = planner.collective_plan(module, self.sharders, pg)
            else:
                plan = planner.plan(module, self.sharders)
        self._plan: ShardingPlan = plan
```

规划阶段的流水线（`planners.py:933-1132`，详见 `modules/distributed-planner.md`）：存储预留（`storage_reservation.reserve`）→ 枚举搜索空间（`_enumerator.enumerate`）→ `_search`（提议 + 分区 + 估算）→ 选出 best plan → callbacks。

【设计推断】计划与执行分离带来两个重要性质：(1) plan 可以被序列化、审计、复现（planner 侧有 `plan_loader` 与 context hash 校验，`planners.py:1036-1064`）；(2) 同一份 plan 可在多 rank 上独立执行，使训练期不再需要协商。

### 2.4 正交的"分片类型 × 计算内核 × 表"三维选择

【源码确认】`ShardingType`（`types.py:142-162`）定义 7 种切分语义：

| 类型 | 语义（源码注释） |
| --- | --- |
| `DATA_PARALLEL` | 每 rank 复制全表 |
| `TABLE_WISE` | 整表放单 rank |
| `COLUMN_WISE` | 按列切成多张子表，分布多 rank |
| `ROW_WISE` | 按行（第一维）在所有 rank 上范围切分 |
| `TABLE_ROW_WISE` | 节点内 row-wise、节点间 table-wise |
| `TABLE_COLUMN_WISE` | 节点内 column-wise、节点间 table-wise |
| `GRID_SHARD` | CW + TWRW 组合的网格切分 |

【源码确认】`EmbeddingComputeKernel`（`torchrec/distributed/embedding_types.py:91-114`）与之正交：`dense`、`fused`、`fused_uvm`、`fused_uvm_caching`、`quant`、`quant_uvm`、`quant_uvm_caching`、`key_value`（SSD 作为 KV 后端）、`customized_kernel`、`ssd_virtual_table`、`dram_virtual_table`、`dram_ssd_virtual_table`、`fused_triton`、`triton_uvm`、`unfused_tpu`。

【设计推断】"每张表独立选择 (sharding_type, compute_kernel, placement)"是 TorchRec 灵活性的根源：热点小表可 DP/复制，超大表可 RW + UVM/SSD offload，同一模型内混合多种策略。代价是搜索空间巨大——这正是 planner 存在的理由。

### 2.5 融合 kernel 与"反向即更新"

【源码确认】`get_default_sharders()`（`torchrec/distributed/sharding_plan.py:49-67`）注册的 sharder 覆盖 EBC、feature-processed EBC、EC、PEC EC、Fused EBC、Quant EBC/EC、Managed-Collision 系列（含量化 + 推理组合），说明"融合 kernel / 量化 / 碰撞管理"都是一等公民而非补丁。

【源码确认】优化器通过 `FusedOptimizerModule` 协议被 DMP 递归收集为 `CombinedOptimizer`（`model_parallel.py:666-703`），并对同一模块被多路径引用的情况用 `module_id_cache` 去重（`model_parallel.py:680-694`）。

### 2.6 流水线：把通信与拷贝藏进计算

【源码确认】`torchrec/distributed/train_pipeline/train_pipelines.py` 提供一条清晰的演进链：`TrainPipeline`（抽象，`train_pipelines.py:211`）→ `TrainPipelineBase`（`:325`）→ `TrainPipelineSparseDist`（`:733`）→ `TrainPipelineFusedSparseDist`（`:1807`）、`TrainPipelineSemiSync`（`:2198`）、`PrefetchTrainPipelineSparseDist`（`:2541`）、`EvalPipelineSparseDist`（`:2849`）、`StagedTrainPipeline`（`:3197`）、`TrainPipelineSparseDistCompAutograd`（`:3617`）。`PipelineType` 枚举（`types.py:179-189`）登记了其中被广泛识别的四种。

【源码确认】`ShardedModule` 上的 `is_pipelined` 标志在流水线改写 forward 时被置位（`types.py:1326-1327`），说明**流水线是通过替换模块 forward 实现，而非要求模型改写**。

---

## 3. 系统整体架构

```mermaid
graph TB
    subgraph L0["用户层（模型作者）"]
        U1[nn.Module 模型<br/>EBC / EC / MLP]
        U2[KJT 输入]
    end

    subgraph L1["入口与编排层"]
        DMP[DistributedModelParallel<br/>model_parallel.py]
        TP[TrainPipelineSparseDist 等<br/>train_pipeline/]
        COL[CombinedOptimizer<br/>optim/keyed.py]
    end

    subgraph L2["规划层"]
        PL[EmbeddingShardingPlanner<br/>planner/]
        PLAN[ShardingPlan<br/>ParameterSharding]
    end

    subgraph L3["分片模块层（ShardedModule 实现）"]
        SEBC[ShardedEmbeddingBagCollection<br/>embeddingbag.py]
        SEC[ShardedEmbeddingCollection<br/>embedding.py]
        SQ[Quant* / MC* / PEC* / ITEP*]
    end

    subgraph L4["分片策略与通信层"]
        ES[EmbeddingSharding 抽象<br/>embedding_sharding.py]
        STW[tw / rw / cw / twrw / dp / grid / dynamic / pool]
        DD[dist_data.py<br/>KJTAllToAll / PooledEmbeddingsAllToAll]
        CO[comm_ops.py<br/>all2all / reduce_scatter autograd]
    end

    subgraph L5["计算内核层"]
        EL[GroupedEmbeddingsLookup<br/>embedding_lookup.py]
        K1[BatchedFused*Kernel<br/>batched_embedding_kernel.py]
        K2[Quant*Kernel<br/>quant_embedding_kernel.py]
        FB[FBGEMM TBE / Triton TBE]
    end

    subgraph L6["数据原语层"]
        KJT[KeyedJaggedTensor / JaggedTensor<br/>sparse/jagged_tensor.py]
        KT[KeyedTensor]
    end

    U1 --> DMP
    U2 --> KJT
    DMP --> PL
    PL --> PLAN
    PLAN --> DMP
    DMP --> SEBC
    DMP --> SEC
    DMP --> SQ
    SEBC --> ES
    ES --> STW
    STW --> DD
    DD --> CO
    SEBC --> EL
    EL --> K1
    EL --> K2
    K1 --> FB
    K2 --> FB
    KJT --> DD
    SEBC --> KT
    TP -.调度/重叠.-> DMP
    TP -.调度/重叠.-> SEBC
    COL --> K1
```

### 3.1 分层职责

| 层 | 职责 | 主要文件 |
| --- | --- | --- |
| 用户层 | 用普通 `nn.Module` 描述模型；输入为 KJT | `torchrec/modules/`、`torchrec/models/` |
| 入口与编排层 | 递归分片、收集 fused optimizer、包裹 DDP、驱动训练 step | `model_parallel.py`、`train_pipeline/`、`optim/keyed.py` |
| 规划层 | 搜索分片方案 | `planner/` |
| 分片模块层 | 把 EBC/EC 等替换为分布式实现，编排三段式 | `embeddingbag.py`、`embedding.py`、`quant_*.py`、`mc_*.py` |
| 分片策略与通信层 | 定义"表如何切、特征如何发、输出如何收" | `embedding_sharding.py`、`sharding/`、`dist_data.py`、`comm_ops.py` |
| 计算内核层 | 实际 lookup、融合 optimizer、offload | `embedding_lookup.py`、`batched_embedding_kernel.py`、`quant_embedding_kernel.py` |
| 数据原语层 | 变长稀疏特征表达与操作 | `sparse/jagged_tensor.py` |

---

## 4. 模块划分与职责

| 模块 | 职责一句话 | 输入 → 输出 | 详见 |
| --- | --- | --- | --- |
| `torchrec.sparse` | 变长稀疏张量表达与 Triton 加速操作 | 原始 id/lengths → KJT/JT/KeyedTensor | [sparse.md](modules/sparse.md) |
| `torchrec.modules` | 建模原语与配置 | 配置 → EBC/EC 等模块 | [modeling-modules.md](modules/modeling-modules.md) |
| `torchrec.distributed`（骨架） | DMP、核心类型、扩展契约 | 模型 + plan → sharded 模型 | [distributed-dmp.md](modules/distributed-dmp.md) |
| `torchrec.distributed.sharding` + `dist_data` + `comm_ops` | 分片策略与通信编排 | KJT → 分布式 lookup 输入；本地 embedding → 分布式输出 | [distributed-sharding.md](modules/distributed-sharding.md) |
| `torchrec.distributed`（kernel/lookup） | 表批量融合 kernel、offload、量化 kernel | 分布式 KJT → embedding | [distributed-kernels.md](modules/distributed-kernels.md) |
| `torchrec.distributed.planner` | 自动生成 ShardingPlan | 模型 + sharders + 拓扑 → plan | [distributed-planner.md](modules/distributed-planner.md) |
| `torchrec.distributed.train_pipeline` | step 级重叠调度、显存复用 | dataloader batch → loss | [distributed-train-pipeline.md](modules/distributed-train-pipeline.md) |
| `torchrec.optim` | 稀疏参数优化与梯度裁剪 | 梯度 → 更新 | [optim-quant-inference.md](modules/optim-quant-inference.md) |
| `torchrec.quant` / `inference` / `ir` | 量化、打包、推理服务、IR 序列化 | 训练模型 → 推理产物 | [optim-quant-inference.md](modules/optim-quant-inference.md) |
| `torchrec.metrics` | 推荐指标与分布式聚合 | 预测/标签 → 指标 | [models-datasets-metrics.md](modules/models-datasets-metrics.md) |
| `torchrec.models` / `datasets` | 参考模型与数据集 | 数据 → 模型 | [models-datasets-metrics.md](modules/models-datasets-metrics.md) |
| `torchrec.experimental` / `utils` / `csrc` | 显存规划、TPU、C++ 动态 embedding 等 | — | [experimental-and-utils.md](modules/experimental-and-utils.md) |

---

## 5. 模块依赖关系

```mermaid
graph LR
    sparse --> modules
    modules --> models
    sparse --> distributed
    modules --> distributed
    optim --> distributed
    distributed_types[distributed/types.py] --> planner
    distributed_types --> sharding
    planner --> dmp[model_parallel]
    sharding --> dmp
    sharding --> kernels
    kernels --> fbgemm[(FBGEMM TBE)]
    dist_data[dist_data/comm_ops] --> nccl[(torch.distributed / NCCL)]
    sharding --> dist_data
    train_pipeline --> dmp
    train_pipeline --> sharding
    quant --> modules
    inference --> quant
    ir --> modules
    metrics --> models
```

【源码确认】依赖方向的证据：
- `torchrec/__init__.py:9-31`：顶层只依赖 `distributed`、`quant`、`fx`、`modules`、`sparse`，说明**基础层是 sparse + modules**，其余皆在其上。
- `torchrec/distributed/__init__.py:33-59`：`distributed` 的公共 API 由 `comm`、`model_parallel`、`train_pipeline`、`types`、`utils` 导出；`model_parallel` 又从 `sharding_plan` 引入 `get_default_sharders`（`model_parallel.py:61`）。
- `torchrec/distributed/types.py` 被 planner 与 sharding 同时依赖（planner 的 `provider.py`/`types.py` 需 `ModuleSharder` 契约）。

【设计推断】`types.py` 作为"契约层"被广泛依赖，是 TorchRec 得以让 planner 与 sharding 互不感知的关键：planner 只认 `ModuleSharder` 的自描述接口（支持哪些 sharding type / compute kernel / 存储开销），不关心具体 sharding 实现。

---

## 6. 核心数据结构与关键抽象

| 抽象 | 位置 | 作用 |
| --- | --- | --- |
| `ShardingType` | `torchrec/distributed/types.py:142` | 切分语义枚举 |
| `EmbeddingComputeKernel` | `torchrec/distributed/embedding_types.py:91` | 计算/存储内核枚举 |
| `ShardingEnv` / `ShardingEnv2D` | `types.py:974` / `types.py:1202` | 进程组、world size、rank 的封装 |
| `ShardingPlan` / `ModuleShardingPlan` / `ParameterSharding` | `types.py:922` / `types.py:855` / `types.py:809` | 分片计划描述 |
| `ShardedModule` | `types.py:1295` | 三段式模型并行模块契约 |
| `ModuleSharder` / `BaseEmbeddingSharder` | `types.py:1504` / `embedding_types.py:609` | 分片器契约（自描述 + `shard()`） |
| `Awaitable` / `LazyAwaitable` | `types.py:367` / `types.py:414` | 异步通信的延迟等待 |
| `EmbeddingSharding` / `EmbeddingShardingInfo` | `embedding_sharding.py:1252` / `embedding_sharding.py:1333` | 分片策略抽象与建表元数据 |
| `KeyedJaggedTensor` / `KeyedTensor` | `torchrec/sparse/jagged_tensor.py` | 输入特征 / 输出 embedding |
| `Multistreamable` / `Pipelineable` | `torchrec/streamable.py:15` / `torchrec/streamable.py:30` | 跨 stream 与跨设备的统一接口 |
| `ShardedTensor` | 来自 `torch.distributed._shard` | 参数分片的 state_dict 表示 |

### 6.1 ShardedModule 契约细节

【源码确认】除三段式外，`ShardedModule` 还规定：
- `create_context() -> ShrdCtx`（`types.py:1329-1331`）：每个 forward 创建独立 context，context 实现 `Multistreamable`（如 `EmbeddingBagCollectionContext`，`embeddingbag.py:580`），用于在多 stream 间安全传递中间状态。
- `prefetch(dist_input, forward_stream, ctx)`（`types.py:1354-1360`）：默认空实现，供 prefetch 流水线提前触发 cache 预取。
- `update` / `write_dist` / `write`（`types.py:1388-1420`）：默认抛 `NotImplementedError`，供"写入型"内核（如 KV/SSD 后端）使用。
- `unsharded_module_type`（`types.py:1439-1450`）：动态重分片（reshard）时用来反查 sharder。
- `qcomm_codecs_registry`（`types.py:1333-1335`）：通信量化编解码器注册表，支撑 fp16/int8 通信。

### 6.2 Awaitable 的意义

【源码确认】`Awaitable`（`types.py:367`）是抽象基类，`NoWait`（`:387`）表示已完成；`LazyAwaitable`（`:414`）通过 `_LazyAwaitableMeta` 元类（`:396`）把"访问结果"变成"触发等待"，从而实现**不显式 wait 也能拿到结果**。这使得 `ShardedModule.forward` 可以直接返回 `LazyAwaitable[Out]`，由后续算子第一次使用输出时再触发通信。

【设计推断】这是 TorchRec 能把通信"藏起来"的核心技巧：模块之间的数据依赖被保留，但通信的发起时机被推迟到必要时刻，配合 CUDA stream 形成流水。

---

## 7. 核心技术栈

| 类别 | 技术 | 说明 |
| --- | --- | --- |
| 并行 | `torch.distributed` ProcessGroup、DDP、FSDP、DeviceMesh | 集合通信与稠密并行（`model_parallel.py:183-350`） |
| 张量分片 | `ShardedTensor` / `DTensor` | 参数与优化器状态的分布式表示（`embedding_types.py:117-131` 中有 DTensor/ShardedTensor 选择逻辑） |
| 稀疏 kernel | FBGEMM TBE（`SplitTableBatchedEmbeddingBagsCodegen` 等） | 表批量融合、UVM/SSD cache、量化 |
| 自研 kernel | Triton（`torchrec/sparse/triton_*.py`、`torchrec/distributed/triton_tbe/`） | permute、index select、jagged→dense、量化通信 |
| 编译/追踪 | `torch.fx` 自定义 Tracer（`torchrec/fx/tracer.py`）、TorchScript、PT2 检查（`torchrec/pt2/`） | 推理导出与图改写 |
| 调度 | `torchx`、Ray（`examples/ray`） | 作业启动 |
| C++ | C++20、`torchrec/csrc/dynamic_embedding`、`torchrec/inference/server.cpp` | 动态 embedding 与推理服务 |
| 观测 | `EmbeddingEvent` trace 标注、planner stats、logger/logging_handlers | 性能剖析 |

---

## 8. 关键调用链

### 8.1 模型并行构造

```
用户: DistributedModelParallel(module, env, device, plan, sharders)
  → model_parallel.py:448 __init__
      → ShardingEnv.from_process_group / init_collective_validation  (:483-496)
      → get_default_sharders()                                      (sharding_plan.py:49)
      → EmbeddingShardingPlanner.collective_plan / plan             (:514-528)
      → _init_dmp → _shard_modules_impl                             (:640-642, :706-758)
          → ModuleSharder.shard(module, params, env, device, path)  (types.py:1504 契约)
              → EmbeddingBagCollectionSharder.shard                 (embeddingbag.py:2536-2554)
                  → ShardedEmbeddingBagCollection.__init__          (embeddingbag.py:740)
                      → create_grouped_sharding_infos               (:991)
                      → create_embedding_bag_sharding               (:1125)
                      → _create_input_dist / _create_lookups / _create_output_dist (:1819/:1897/:1903)
                      → _initialize_torch_state                     (:1350)
      → _init_optim → _fused_optim_impl → CombinedOptimizer         (:666-703)
      → _init_parameters                                            (:760)
      → init_data_parallel → DefaultDataParallelWrapper.wrap        (:603-618)
```

### 8.2 分片模块前向

```
ShardedModule.forward                       (types.py:1373)
  → create_context()                        (EmbeddingBagCollectionContext, embeddingbag.py:580)
  → input_dist(ctx, features)               (embeddingbag.py:2023)
      → KJT.permute(_features_order)        (sparse/jagged_tensor.py)
      → features.split(self._feature_splits)
      → 每个 sharding 的 input_dist          (sharding/*.py → dist_data.KJTAllToAll → comm_ops.all2all)
      → 返回 KJTListSplitsAwaitable          (embedding_sharding.py:898)
  → .wait().wait()                          (splits 通信 → tensors 通信)
  → compute_and_output_dist                 (embeddingbag.py:2230)
      → lookup(features)                    (embedding_lookup.py → batched_embedding_kernel.py → FBGEMM TBE)
      → output_dist                         (embeddingbag.py:2133 → dist_data.PooledEmbeddingsAllToAll)
      → EmbeddingBagCollectionAwaitable._wait_impl → KeyedTensor   (embeddingbag.py:557)
```

### 8.3 规划

```
EmbeddingShardingPlanner.plan(module, sharders)          (planners.py:933)
  → storage_reservation.reserve(...)                      (:960-966)
  → _enumerator.enumerate(module, sharders)               (:1014-1017)
  → _search(search_space, storage_constraint, ...)        (:1090, 定义在 :1368)
      → proposers.propose(...)  → partitioners.partition(...) → shard_estimators 评估
  → best_plan → callbacks → to_sharding_plan / 校验       (:1130-1132, :174)
```

### 8.4 训练 step（流水线）

```
TrainPipelineSparseDist.run(...)            (train_pipelines.py:733)
  → dataloader 线程 / H2D copy（独立 stream）
  → 预执行 input_dist（sparse 模块）           （详见 workflows/）
  → forward → loss.backward()
  → 融合优化器在反向中更新 embedding（fused optimizer）
  → optimizer.step()（稠密部分）
```

---

## 9. 架构设计分析（关键取舍）

| 取舍 | 选择 | 依据 | 代价/风险 |
| --- | --- | --- | --- |
| 并行粒度 | 只对 embedding 模块模型并行，其余 DDP | `model_parallel.py:706-758` | 稠密层无法享受模型并行，超大 dense 需自行叠加 FSDP |
| 计划生成 | 规划与执行分离，plan 可序列化 | `planners.py:933-1132` | 规划成本高（需枚举搜索空间），依赖成本模型准确性 |
| 通信模型 | 同步 all-to-all + 惰性 awaitable | `types.py:1373-1386`、`embeddingbag.py:2023` | 跨机带宽成为主要瓶颈；需要 pipeline 重叠来掩盖 |
| 模块契约 | 统一三段式 + context | `types.py:1295-1386` | 每种 sharding 都要实现 input/output dist，组合爆炸（由 `sharding/` 目录体量可见） |
| 优化器 | 反向融合（fused）为主 | `embedding_types.py:91-114`、`optim/apply_optimizer_in_backward.py` | 梯度裁剪/自定义优化器受限，需走 `fused_params` 或 `customized_kernel` |
| 存储 | HBM + UVM + SSD(KV) 多级 | `EmbeddingComputeKernel` | 状态管理复杂，KV/虚拟表路径与常规路径差异大 |
| 扩展性 | sharder 注册表 | `sharding_plan.py:49-71` | 默认 sharder 列表硬编码，自定义 sharder 需显式传入 DMP |
| 抽象泄漏 | `LazyAwaitable` 隐式等待 | `types.py:396-414` | 调试困难（等待时机不可见），需依赖 trace 埋点 |

【设计推断】整个架构的核心矛盾是：**稀疏特征的通信与计算高度不规则**，因此 TorchRec 选择"用静态计划消除运行时协商，用惰性 awaitable 消除显式同步，用融合 kernel 消除中间张量"。这三者共同支撑了"模型代码近似单卡写法"的用户体验。

---

## 10. 外部系统依赖

| 外部依赖 | 交互点 |
| --- | --- |
| FBGEMM（`fbgemm_gpu`） | TBE kernel、量化 kernel、UVM/SSD cache（`batched_embedding_kernel.py`、`quant_embedding_kernel.py`） |
| `torch.distributed` / NCCL | 进程组、all_to_all、reduce_scatter、broadcast（`comm_ops.py`、`dist_data.py`、`comm.py`） |
| `torch.distributed._shard`（ShardedTensor） | 参数分片表达与 checkpoint |
| CUDA Streams/Events | 流水线重叠（`train_pipeline/`、`streamable.py`） |
| `torch.fx` / TorchScript / PT2 | 追踪、推理导出、编译兼容性 |
| torchx / Ray | 作业编排（`examples/ray`、README 安装验证） |
| iopath | 数据集读取（可选） |
| Redis（contrib dynamic embedding） | 动态 embedding 的外部 KV（`contrib/dynamic_embedding`、`test/cpp/dynamic_embedding/redis`） |

---

## 11. 关键源码索引

| 主题 | 位置 |
| --- | --- |
| 模型并行入口 | `torchrec/distributed/model_parallel.py:403-568` |
| 模块递归分片 | `torchrec/distributed/model_parallel.py:706-758` |
| fused optimizer 收集 | `torchrec/distributed/model_parallel.py:666-703` |
| DDP 包装 | `torchrec/distributed/model_parallel.py:183-350`、`603-618` |
| 分片类型枚举 | `torchrec/distributed/types.py:142-162` |
| trace 事件枚举 | `torchrec/distributed/types.py:165-176` |
| ShardedModule 契约 | `torchrec/distributed/types.py:1295-1450` |
| Awaitable 体系 | `torchrec/distributed/types.py:367-532` |
| 默认 sharder 注册 | `torchrec/distributed/sharding_plan.py:49-71` |
| 分片尺寸/偏移计算 | `torchrec/distributed/sharding_plan.py:94-159` |
| EBC sharder.shard | `torchrec/distributed/embeddingbag.py:2536-2554` |
| ShardedEBC 三段式 | `torchrec/distributed/embeddingbag.py:2023-2310` |
| 计算内核枚举 | `torchrec/distributed/embedding_types.py:91-114` |
| 分片策略抽象 | `torchrec/distributed/embedding_sharding.py:1252-1333` |
| 规划主流程 | `torchrec/distributed/planner/planners.py:933-1132` |
| 流水线类体系 | `torchrec/distributed/train_pipeline/train_pipelines.py:211-3617` |

---

## 12. 待验证与未解决问题

- 【待验证】`ComputeKernel`（`types.py:223-224`）当前只含 `DEFAULT`，实际内核选择由 `EmbeddingComputeKernel`（`embedding_types.py:91`）承担；两者的关系与历史演进未在代码注释中说明。
- 【待验证】`ShardedEmbeddingBagCollection` 支持"同一模块多 FQN 共享同一 sharded module"（`model_parallel.py:716-731`），其对 state_dict/optimizer 的影响仅有 `logger.error` 级告警，实际语义需运行验证。
- 【待验证】`ShardingEnv2D` / `DMPCollection` 的 2D 并行（`model_parallel.py:1226` 起）与常规 DMP 的差异仅做了接口级确认，深入语义见 `modules/distributed-dmp.md`。
- 【待验证】性能相关的定量结论（通信量、显存占用）本阶段未做实测，需结合 `benchmarks/` 运行验证。
