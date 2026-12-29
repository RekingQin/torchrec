# 工作流：从模型定义到训练 step 结束（plan → shard → train）

> 分析基准：`/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 标签：【源码确认】【运行验证】【设计推断】【待验证】。
> 模块内部细节不在本文展开，见 `../modules/distributed-dmp.md`、`../modules/distributed-planner.md`、`../modules/distributed-sharding.md`、`../modules/distributed-kernels.md`、`../modules/distributed-train-pipeline.md`、`../modules/optim-quant-inference.md`。

---

## 0. 本文范围与两个真实入口

本文追踪"用户写下模型定义 → 进程组就绪 → DMP 构造（规划/分片/优化器收集/参数初始化/DDP 包装）→ 训练循环跑到一个 step 结束"的完整链路，只依据仓库真实源码。

两个可对照的真实入口：

| 入口 | 特点 | 关键行 |
| --- | --- | --- |
| `test_installation.py` | 最小可用训练循环，无 pipeline，手写 forward/backward/step | `test_installation.py:75-141` |
| `examples/golden_training/train_dlrm.py` | 完整示例：`apply_optimizer_in_backward` + 显式 sharder + `TrainPipelineSparseDist` | `examples/golden_training/train_dlrm.py:57-157` |

【源码确认】两者共同的骨架完全一致，差别只在"是否用 pipeline 隐藏通信"：

```
init_process_group → 在 meta device 上建 EBC → DMP 包装 → 构造非融合优化器 → 循环
```

`test_installation.py:93-106` 与 `train_dlrm.py:82-90` 都先读 `LOCAL_RANK`、选 `cuda:{rank}`/`nccl` 或 `cpu`/`gloo`，再 `dist.init_process_group(backend=backend)`。`test_installation.py:108-116` 与 `train_dlrm.py:102-110` 都把 `EmbeddingBagCollection` 建在 `torch.device("meta")` 上，只有 dense 部分落在真实 device 上——这是 TorchRec 的标准建模姿势（`model_parallel.py:433-446` 的 docstring 也是这个示例）。

---

## 1. 流程总览

### 1.1 总览流程图

```mermaid
flowchart TD
    A["用户脚本<br/>test_installation.py:75 / train_dlrm.py:57"] --> B["阶段 1 进程组初始化<br/>dist.init_process_group<br/>test_installation.py:106"]
    B --> C["阶段 2 模型构建<br/>EBC on meta device<br/>test_installation.py:108-116"]
    C --> D["阶段 3 DistributedModelParallel.__init__<br/>model_parallel.py:448"]

    D --> D1["env / device / sharders<br/>model_parallel.py:483-512"]
    D1 --> D2["planner → ShardingPlan<br/>model_parallel.py:514-528"]
    D2 --> D3["_init_dmp → _shard_modules_impl<br/>model_parallel.py:530 / 640-758"]
    D3 --> D4["sharder.shard → ShardedEBC.__init__<br/>embeddingbag.py:2536 / 740-944"]
    D4 --> D5["_init_optim 收集 fused optimizer<br/>model_parallel.py:538 / 666-703"]
    D5 --> D6["_init_parameters 兑现 meta 参数<br/>model_parallel.py:540 / 760-781"]
    D6 --> D7["init_data_parallel → DDP 包装<br/>model_parallel.py:543 / 603-618"]

    D7 --> E["阶段 4 构造非融合优化器<br/>KeyedOptimizerWrapper + in_backward_optimizer_filter<br/>test_installation.py:121-124"]
    E --> F{"是否用 train pipeline?"}

    F -- "否（test_installation）" --> G["手写循环<br/>model(dense, sparse) → loss.backward()<br/>optimizer.zero_grad() / step()<br/>test_installation.py:128-137"]
    F -- "是（train_dlrm）" --> H["TrainPipelineSparseDist(...)<br/>train_dlrm.py:144-148"]

    H --> I["阶段 5 pipeline.progress(iterator)<br/>train_pipelines.py:1119-1196"]
    I --> I1["fill_pipeline<br/>train_pipelines.py:1042-1082"]
    I1 --> I2["_rewrite_model 替换 ShardedModule.forward<br/>utils.py:605-770"]
    I2 --> I3["start_sparse_data_dist / wait_sparse_data_dist<br/>train_pipelines.py:1465-1504"]
    I3 --> I4["forward → backward → optimizer.step → dequeue<br/>train_pipelines.py:1166-1195"]

    G --> J["阶段 6 checkpoint<br/>state_dict / dcp_save<br/>model_parallel.py:830-845"]
    I4 --> J
```

### 1.2 阶段划分与"谁负责什么"

| 阶段 | 入口 | 产物 | 关键源码 |
| --- | --- | --- | --- |
| 1 进程组初始化 | `dist.init_process_group` | 全局 `ProcessGroup` | `test_installation.py:93-106` |
| 2 模型构建 | `DLRM(...)` / `EmbeddingBagCollection(tables, device=meta)` | 未分片 `nn.Module`（embedding 在 meta） | `test_installation.py:108-116`、`modules/embedding_modules.py:205-254` |
| 3 DMP 构造 | `DistributedModelParallel.__init__` | 已分片模型 + `CombinedOptimizer` + DDP 包装 | `model_parallel.py:448-568` |
| 3a 规划 | `EmbeddingShardingPlanner.collective_plan` / `plan` | `ShardingPlan` | `planners.py:895-929` / `933-1366` |
| 3b 分片 | `_shard_modules_impl` → `sharder.shard` | `ShardedEmbeddingBagCollection` | `model_parallel.py:705-758`、`embeddingbag.py:2536-2553` |
| 3c 优化器收集 | `_init_optim` → `_fused_optim_impl` | `CombinedOptimizer`（融合部分） | `model_parallel.py:666-703` |
| 3d 参数初始化 | `_init_parameters` | meta 参数兑现到真实 device | `model_parallel.py:760-781` |
| 3e 数据并行 | `init_data_parallel` → `DefaultDataParallelWrapper.wrap` | DDP 包裹的稠密部分 | `model_parallel.py:603-618`、`183-349` |
| 4 非融合优化器 | `KeyedOptimizerWrapper` | 稠密参数优化器 | `test_installation.py:121-124`、`optim/keyed.py:431-463` |
| 5 训练循环 | `TrainPipelineSparseDist.progress` | 一个 step 的 loss/output | `train_pipelines.py:1119-1196` |
| 6 checkpoint | `model.state_dict()` + `dcp_save` | 分片 state_dict 落盘 | `model_parallel.py:830-845`、`benchmark/benchmark_model_lifecycle.py:236-249` |

【设计推断】阶段 3 的 3a→3e 顺序是硬约束：规划必须先于分片（否则 sharder 不知道每张表放哪），分片必须先于优化器收集（fused optimizer 挂在 lookup 的 kernel 上），参数初始化必须在 DDP 包装之前（DDP 构造时需要真实张量）。

---

## 2. 阶段 1：进程组与环境初始化

【源码确认】`test_installation.py:93-106`：

```93:106:test_installation.py
    rank = int(os.environ["LOCAL_RANK"])
    if not args.cpu_only and torch.cuda.is_available():
        device = torch.device(f"cuda:{rank}")
        backend = "nccl"
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
        backend = "gloo"
        print(
            "\033[92m"
            + f"WARNING: Running in CPU mode. Cuda is available: {torch.cuda.is_available()}. CPU only: {args.cpu_only}"
        )

    dist.init_process_group(backend=backend)
```

【源码确认】`train_dlrm.py:82-90` 完全同构，唯一区别是它不打印 CPU 警告。

关键状态变化：
- 全局 PG 建立，`dist.get_world_size()` / `dist.get_rank()` 可用。
- 本 rank 绑定到 `cuda:{LOCAL_RANK}`。

【源码确认】TorchRec 侧对这个 PG 的包装是 `ShardingEnv`（`distributed/types.py:974-1018`）：`from_process_group(pg)` 取 `world_size`/`rank`/`pg`（`types.py:1000-1008`），并在 `__init__` 里为 pg 建 `DeviceMesh`（`types.py:990-997`）——这是 DTensor 输出路径（`env.output_dtensor`）的前提。

【源码确认】DMP 构造时会做一次"全体 rank 必须一致"的集合校验协商（`model_parallel.py:489-496`）：只有当 PG 是 `WORLD` 或 `pg.size() == dist.get_world_size()` 时才调 `init_collective_validation(pg)`，注释明确说子组（如 DMPCollection 的 `sharding_pg`/`replica_pg`）不能做构造期集合通信，否则不同 rank 的构造顺序不同会死锁。`init_collective_validation` 的实现是"rank 0 决定 + `invoke_on_rank_and_broadcast_result` 广播"（`collective_utils.py:243-271`）。

【源码确认】`get_local_size` 是拓扑推断的关键：它从 `LOCAL_WORLD_SIZE` 等环境变量读，读不到就 fallback 到 `world_size` 并打 warning（`distributed/comm.py:131-157`）。

---

## 3. 阶段 2：模型构建（常在 meta device）

【源码确认】`test_installation.py:108-116`：

```108:116:test_installation.py
    model = DLRM(
        embedding_bag_collection=EmbeddingBagCollection(
            tables=configs, device=torch.device("meta")
        ),
        dense_in_features=num_dense,
        dense_arch_layer_sizes=[500, 64],
        over_arch_layer_sizes=[32, 16, 1],
        dense_device=device,
    )
```

【源码确认】`EmbeddingBagCollection.__init__` 会为每张表建一个 `nn.EmbeddingBag(..., device=device)`，并把 `feature_names` 缺省填成 `[name]`（`modules/embedding_modules.py:228-244`）。当 `device=meta` 时，`nn.EmbeddingBag.weight` 是 meta 张量——**不占显存**，这正是让"十亿行表"能在每个 rank 上同时构造的关键。

【源码确认】稀疏侧 forward 是 `SparseArch.forward`：`self.embedding_bag_collection(features)` 后 `to_dict()` 再按 `sparse_feature_names` 拼接成 `B x F x D`（`models/dlrm.py:90-109`）。注意这里对 `KeyedTensor` 的 `to_dict()` 会**触发 LazyAwaitable 的实际等待**——这是理解 pipeline 收益与"输出必须被消费"的关键点。

【源码确认】`train_dlrm.py` 额外包了一层 `DLRMTrain`，其 forward 返回 `(loss, (loss, logits, labels))`（`models/dlrm.py:940-953`）——这是 train pipeline 要求的 `(losses, output)` 二元组形式（`train_pipelines.py:1168`）。

---

## 4. 阶段 3：DistributedModelParallel 构造

### 4.1 `__init__` 完整顺序

【源码确认】`model_parallel.py:448-568`，逐步拆解：

| 步骤 | 行 | 动作 |
| --- | --- | --- |
| 1 | `464-479` | 校验 `skip_data_parallel_grad_sync` 与 wrapper / `init_data_parallel` 的相容性 |
| 2 | `483-487` | `env is None` → `ShardingEnv.from_process_group(dist.GroupMember.WORLD)` |
| 3 | `489-496` | `init_collective_validation(pg)`（仅 WORLD / 全员组） |
| 4 | `498-500` | `device is None` → `torch.device("cpu")` |
| 5 | `502-508` | `sharders` 缺省 → `get_default_sharders()`；建 `_sharder_map: {module_type: sharder}` |
| 6 | `510-512` | `data_parallel_wrapper` 缺省 → `DefaultDataParallelWrapper()` |
| 7 | `514-528` | `plan is None` → 建 `EmbeddingShardingPlanner` + `Topology`，有 pg 走 `collective_plan`，否则 `plan` |
| 8 | `529-537` | `_writable_sharded_modules`；`_init_dmp(module)`；forward-only 模式下若已存在 DDP 则报错 |
| 9 | `538` | `_init_optim(self._dmp_wrapped_module)` → `CombinedOptimizer` |
| 10 | `540-541` | `init_parameters=True` → `_init_parameters(self.module)` |
| 11 | `543-555` | `init_data_parallel=True` → `init_data_parallel()`；forward-only 模式改走 `wrap_forward_only` |
| 12 | `557-568` | 可选 `model_trackers`（raw id tracker） |

【源码确认】默认 sharders 列表（`sharding_plan.py:49-67`）：`EmbeddingBagCollectionSharder`、`FeatureProcessedEmbeddingBagCollectionSharder`、`EmbeddingCollectionSharder`、`PECEmbeddingCollectionSharder`、`FusedEmbeddingBagCollectionSharder`、两个 Quant sharder、两个 ManagedCollision sharder、一个 Quant+MC 组合 sharder。`train_dlrm.py:130-137` 显式只传 `EmbeddingBagCollectionSharder`，从而把搜索空间限制在 EBC。

### 4.2 调用链图（阶段 3）

```mermaid
flowchart LR
    INIT["DistributedModelParallel.__init__<br/>model_parallel.py:448"] --> PLAN["planner.collective_plan<br/>planners.py:895"]
    PLAN --> TOPLAN["to_sharding_plan<br/>planners.py:174-231"]
    INIT --> DMP["_init_dmp<br/>model_parallel.py:640-642"]
    DMP --> SHARD["_shard_modules_impl<br/>model_parallel.py:706-758"]
    SHARD -->|"plan.get_plan_for_module(path)<br/>types.py:934-942"| SHARDER["EmbeddingBagCollectionSharder.shard<br/>embeddingbag.py:2536-2553"]
    SHARDER --> SEBC["ShardedEmbeddingBagCollection.__init__<br/>embeddingbag.py:740-944"]
    SEBC --> GSI["create_grouped_sharding_infos<br/>embeddingbag.py:990-1122"]
    GSI --> EBS["create_embedding_bag_sharding<br/>embeddingbag.py:1124-1190"]
    EBS --> LOOKUP["_create_lookups<br/>embeddingbag.py:1897-1901"]
    LOOKUP --> KERNEL["GroupedPooledEmbeddingsLookup<br/>embedding_lookup.py:622-701"]
    KERNEL --> TBE["BatchedFusedEmbeddingBag → TBE<br/>batched_embedding_kernel.py:4750-4838"]
    SEBC --> OD["_create_output_dist<br/>embeddingbag.py:1903-1940"]
    SEBC --> OPT["self._optim = CombinedOptimizer<br/>embeddingbag.py:919-932"]
    SEBC --> TS["_initialize_torch_state<br/>embeddingbag.py:1350-1783"]
    INIT --> INITOPT["_init_optim<br/>model_parallel.py:666-671"]
    INITOPT --> FUSED["_fused_optim_impl 递归收集<br/>model_parallel.py:673-703"]
    INIT --> INITPARAM["_init_parameters<br/>model_parallel.py:760-781"]
    INIT --> IDP["init_data_parallel<br/>model_parallel.py:603-618"]
    IDP --> WRAP["DefaultDataParallelWrapper.wrap<br/>model_parallel.py:329-349"]
    WRAP --> DDP["_ddp_wrap → DistributedDataParallel<br/>model_parallel.py:297-327"]
```

### 4.3 阶段 3a：规划（planner → ShardingPlan）

【源码确认】DMP 在 `plan is None` 时自建 planner（`model_parallel.py:514-528`）：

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

【源码确认】`collective_plan` 的语义是"只在 rank 0 上跑 `plan()`，然后广播结果"（`planners.py:895-929`），底层是 `invoke_on_rank_and_broadcast_result(pg, 0, self.plan, module, sharders)`（`collective_utils.py:46-74`），用 `dist.broadcast_object_list(..., group_src=rank, group=pg)`。**这意味着规划开销只在 rank 0 产生，其他 rank 只是接收一个 pickle 过的 `ShardingPlan`**。

【源码确认】`plan()` 的主干（`planners.py:933-1366`）：

1. `self._storage_reservation.reserve(topology, batch_size, module, sharders, constraints)` 得到 `storage_constraint`（`planners.py:960-966`）。默认 `HeuristicalStorageReservation`（`planners.py:651-657`），其 `reserve` 会 deepcopy topology、预留百分比、dense storage、kjt storage，若剩余 HBM 为负直接抛 `PlannerError(INSUFFICIENT_STORAGE)`（`storage_reservations.py:517-576`）。
2. `search_space = self._enumerator.enumerate(module, sharders)`（`planners.py:1014-1017`）；**若为空则直接 `return ShardingPlan({})`**（`planners.py:1022-1024`）——即"没有可分片参数"不是错误。
3. 若配置了 `plan_loader`，先校验 planner 上下文指纹，再 `extract_plan` 把已存 plan 合并进搜索空间，命中则跳过搜索（`planners.py:1036-1064`）。
4. 否则进入 `_search`（`planners.py:1086-1128` / `1368-1505`）。
5. 有 `best_plan` → 跑 callbacks → `to_sharding_plan(best_plan, self._topology)` → stats/校验 → 返回（`planners.py:1130-1217`）。
6. 无 `best_plan` → 打印诊断、把所有 shard 的 `rank` 强制置 `-1`、按 `lowest_storage` 是否能放进全局约束决定抛 `INSUFFICIENT_STORAGE` 还是 `STRICT_CONSTRAINTS`（`planners.py:1218-1366`）。

【源码确认】枚举阶段 `EmbeddingEnumerator.enumerate`（`enumerators.py:162-343`）：BFS/DFS 遍历模块树，命中 sharder 的模块按 `sharder.shardable_parameters(child_module)` 逐表枚举 `sharding_type × compute_kernel` 组合，用 `calculate_shard_sizes_and_offsets` 算出每个 shard 的 size/offset，构造 `ShardingOption`；最后 `populate_estimates` 填 storage/perf 估算（`enumerators.py:336`）。若某张表在约束过滤后没有任何组合，抛 `RuntimeError`（`enumerators.py:326-332`）。

【源码确认】`calculate_shard_sizes_and_offsets`（`sharding_plan.py:94-160`）是 planner 与手工 plan 共用的切分几何：
- `DATA_PARALLEL` → 每 rank 完整 `[rows, cols]`、offset `[0,0]`；
- `TABLE_WISE` → 单 shard；
- `ROW_WISE` → `_calculate_rw_shard_sizes_and_offsets`（ceil 前缀分配）或按 `device_memory_sizes` 的非均匀版本；`num_buckets < world_size` 直接 `ValueError`（`sharding_plan.py:128-143`）；
- `TABLE_ROW_WISE` → 按 `(num_twrw_groups or 1) * local_world_size` 切；
- `COLUMN_WISE`/`TABLE_COLUMN_WISE`/`GRID_SHARD` 各有专门实现；
- 未知类型 → `ValueError`（`sharding_plan.py:158-160`）。

【源码确认】搜索阶段 `_search`（`planners.py:1368-1505`）的核心循环：

```
for proposer in self._proposers:            # 默认 Grid/Greedy/Greedy(no depth)/Uniform，planners.py:850-855
    proposer.load(search_space, enumerator)
    proposal = proposer.propose()
    while proposal:
        超时检查（self._timeout_seconds）
        proposal_key 去重缓存
        try:
            plan = self._partitioner.partition(proposal, storage_constraint)   # 填 shard.rank
            perf_rating = self._perf_model.rate(plan)
            记录 best_plan = deepcopy(plan)
            proposer.feedback(partitionable=True, ...)
        except PlannerError:
            记录 last_planner_error / last_proposal / lowest_storage
            proposer.feedback(partitionable=False, ...)
        reset_shard_rank(proposal)          # planner/utils.py:218-221
        proposal = proposer.propose()
```

【源码确认】`GreedyPerfPartitioner.partition`（`partitioners.py:192-337`）先把 uniform（RW/DP）选项用 `_uniform_partition` 均分（`partitioners.py:702-723`，shard 数必须等于设备数、且 storage 必须放得下，否则 `PlannerError(PARTITION)`），再把其余选项按 `PartitionByType` 分成 multi-host / host / device 三类分别放置。

【源码确认】`to_sharding_plan`（`planners.py:174-231`）把选中的 `ShardingOption` 列表转成 `ShardingPlan{path: EmbeddingModuleShardingPlan{name: ParameterSharding}}`。`DATA_PARALLEL` 的 `sharding_spec` 为 `None`（`planners.py:190-191`），其余是 `EnumerableShardingSpec([ShardMetadata(shard_sizes, shard_offsets, placement)])`，`placement` 形如 `"rank:{rank}/{device}:{rank % local_size}"`（`sharding_plan.py:74-82`）。Triton kernel 额外带 `bag_size_hints`（`planners.py:214-225`）。

【源码确认】plan 生成后还有三道校验（`planners.py:1168-1170`）：
- `validate_modules_inclusion_in_sharding_plan` → `PlannerError(MISSING_MODULE_IN_PLAN)`（`planners.py:251-347`）；
- `validate_rank_assignment` → `PlannerError(INVALID_RANK_ASSIGNMENT)`（`planners.py:350-386`）；
- `validate_compute_kernels` → `PlannerError(INVALID_COMPUTE_KERNEL)`（`planners.py:397-460`）。

### 4.4 阶段 3b：分片（sharder → ShardedEmbeddingBagCollection）

【源码确认】`_shard_modules_impl`（`model_parallel.py:706-758`）是"计划驱动替换"的执行者：

```706:758:torchrec/distributed/model_parallel.py
    @_populate_updatable_modules
    def _shard_modules_impl(
        self,
        module: nn.Module,
        path: str = "",
        module_id_cache: Optional[Dict[int, ShardedModule]] = None,
    ) -> nn.Module:
        # pre-sharded module
        if isinstance(module, ShardedModule):
            return module
        ...
        # shardable module
        module_sharding_plan = self._plan.get_plan_for_module(path)
        if module_sharding_plan:
            if self._skip_data_parallel_grad_sync:
                mark_data_parallel_skip_grad_sync(module)
            sharder_key = type(module)
            sharded_module = self._sharder_map[sharder_key].shard(
                module,
                module_sharding_plan,  # pyre-ignore[6]
                self._env,
                self.device,
                path,
            )
            if module_id_cache is not None:
                module_id_cache[module_id] = sharded_module
            return sharded_module

        for name, child in module.named_children():
            child = self._shard_modules_impl(
                child,
                path + "." + name if path else name,
                module_id_cache,
            )
            setattr(module, name, child)

        return module
```

三个要点：
- **只在 plan 里有条目的 path 才被替换**，其余子模块原样保留（混合并行的根源）。
- `module_id_cache` 处理"同一个稀疏模块被挂在多个 FQN"的情况，重复访问返回同一个 sharded module 并打 error 日志（`model_parallel.py:717-731`）。
- 装饰器 `_populate_updatable_modules`（`model_parallel.py:106-137`）把带 `enable_embedding_update` 的 `ShardedEmbeddingCollection` 收集进 `self._writable_sharded_modules`，供 `DMP.write()` 使用。

【源码确认】`EmbeddingBagCollectionSharder.shard` 只是转发（`embeddingbag.py:2536-2553`），把 `self.fused_params`、`self.qcomm_codecs_registry`、`self._sharded_module_order_overwrite` 传给 `ShardedEmbeddingBagCollection`。

【源码确认】`ShardedEmbeddingBagCollection.__init__`（`embeddingbag.py:740-944`）的构造顺序是理解分片产物的主线：

| 步骤 | 行 | 产物 |
| --- | --- | --- |
| 1 | `773-806` | 读 `embedding_bag_configs`，识别 RW/TWRW/GRID 下需要 mean-pooling 补偿的表 |
| 2 | `808-815` | `module_sharding_plan`（过滤掉不在本 EBC 的表） |
| 3 | `819-826` | `create_grouped_sharding_infos(...)` → `sharding_type → List[EmbeddingShardingInfo]` |
| 4 | `828-852` | 按 `_sharded_module_order_overwrite` 排序 sharding 类型（影响 `_sharding_types` 顺序） |
| 5 | `853` | `_dp_index = _find_dp_index()`（`embeddingbag.py:946-956`） |
| 6 | `855-871` | 每个 sharding 类型建一个 `EmbeddingSharding` 实例（`create_embedding_bag_sharding`） |
| 7 | `877` | `_create_lookups()` |
| 8 | `896` | `_create_output_dist()` |
| 9 | `899` | `_has_uninitialized_input_dist = True`（**input_dist 延迟到第一次 forward**） |
| 10 | `919-932` | 遍历 lookup 收集 `FusedOptimizerModule.fused_optimizer`，参数 key 加 `embedding_bags.` 前缀，合成 `CombinedOptimizer` |
| 11 | `935` | `init_data_parallel()` |
| 12 | `937-944` | `env.process_group` 存在 → `_initialize_torch_state()`；原模块在真实 device 上则 `load_state_dict` 拷权重 |

【源码确认】`create_grouped_sharding_infos`（`embeddingbag.py:990-1122`）把 `ParameterSharding` 转成 `EmbeddingShardingInfo`，关键动作：
- 共享特征（多个表用同一 feature）→ embedding name 加 `"@table"` 后缀（`embeddingbag.py:1039-1043`）；
- 从 param 的 `_optimizer_classes` / `_optimizer_kwargs`（`apply_optimizer_in_backward` 写入）推导 fused optimizer 类型（`embeddingbag.py:1052-1067`）；
- `merge_fused_params` + `add_params_from_parameter_sharding` + `convert_to_fbgemm_types` 合成 per-table fused params（`embeddingbag.py:1069-1073`）；
- 不支持的 `compute_kernel` 直接 `ValueError`（`embeddingbag.py:1032-1037`）。

【源码确认】`create_embedding_bag_sharding`（`embeddingbag.py:1124-1190`）是 sharding_type → 策略类的分派表：`TABLE_WISE→TwPooledEmbeddingSharding`、`ROW_WISE→RwPooledEmbeddingSharding`、`DATA_PARALLEL→DpPooledEmbeddingSharding`、`TABLE_ROW_WISE→TwRwPooledEmbeddingSharding`、`COLUMN_WISE→CwPooledEmbeddingSharding`、`TABLE_COLUMN_WISE→TwCwPooledEmbeddingSharding`、`GRID_SHARD→GridPooledEmbeddingSharding`，其他 `ValueError`。`device.type == "meta"` 时会 `replace_placement_with_meta_device`（`embeddingbag.py:1141-1142`）。

【源码确认】以 TW 为例，`BaseTwEmbeddingSharding._shard`（`sharding/tw_sharding.py:109-195`）从 `param_sharding.sharding_spec.shards` 读出 `ShardMetadata`，按 `param_sharding.ranks[0]` 把 `ShardedEmbeddingTable` 放进对应 rank 的桶里，再 `group_tables` 成 `GroupedEmbeddingConfig`（`tw_sharding.py:101-104`）。三个工厂方法：`create_input_dist → TwSparseFeaturesDist`（内部 `KJTAllToAll`，`tw_sharding.py:284-322`）、`create_lookup → GroupedPooledEmbeddingsLookup`（`tw_sharding.py:445-457`）、`create_output_dist → TwPooledEmbeddingDist`（`tw_sharding.py:459-470`）。

【源码确认】`_create_input_dist` 是**惰性**的：只有第一次 `input_dist()` 被调用时才真正创建（`embeddingbag.py:2043-2048`），因为它需要真实输入的 feature 顺序来算 `_features_order` 与 `_feature_splits`（`embeddingbag.py:1819-1840`）。这也是 train pipeline 里 `_override_input_dist_forwards` 断言 "input dist 必须已初始化" 的原因（`train_pipeline/utils.py:783-786`）。

【源码确认】`_create_output_dist`（`embeddingbag.py:1903-1940`）除了建 dist，还算出 `_embedding_names`/`_embedding_dims`/`_uncombined_*`，并按 `(embedding_name_order, shard_offset)` 排序生成 `PermutePooledEmbeddings`——**这是把各 sharding 的输出重排回模型期望顺序的地方**。

【源码确认】`_initialize_torch_state`（`embeddingbag.py:1350-1783`）让 sharded 模块的 `state_dict`/`named_parameters` 与未分片 EBC 保持一致：
- 建 `self.embedding_bags: nn.ModuleDict`，为每张表注册 `weight`（来自 lookup 的 `named_parameters_by_table()`，`embeddingbag.py:1438-1445`）；
- 本 rank 无 shard 的表注册 `torch.empty(0)` 并挂 `EmptyFusedOptimizer`（`embeddingbag.py:1451-1464`）；
- 按 `env.output_dtensor` 选择建 `DTensor.from_local`（`embeddingbag.py:1466-1510`）或 `ShardedTensor._init_from_local_shards_and_global_metadata`（`embeddingbag.py:1511-1634`，失败会包一层 `RuntimeError`）；
- 注册 `state_dict` pre/post hook 与 `load_state_dict` hook（`embeddingbag.py:1775-1781`），最后调 `reset_parameters()`（`embeddingbag.py:1783`）。

【源码确认】`reset_parameters`（`embeddingbag.py:1785-1817`）：`device.type == "meta"` 直接返回；否则按 `table_config.init_fn` 初始化，**`DATA_PARALLEL` 的表会从 rank 0 广播**（`embeddingbag.py:1811-1817`）——保证各副本初始一致。

### 4.5 阶段 3c：优化器收集

【源码确认】`_init_optim` → `_fused_optim_impl`（`model_parallel.py:666-703`）递归 `named_children()`，遇到 `FusedOptimizerModule` 就取 `module.fused_optimizer` 追加到列表，用 `module_id_cache` 防止同一模块在多个 FQN 下重复收集（会导致 save/load 不对称，`model_parallel.py:684-691`）。

【源码确认】这些 fused optimizer 来自 kernel：`BatchedFusedEmbeddingBag.__init__` 在建完 `SplitTableBatchedEmbeddingBagsCodegen` 后立刻建 `EmbeddingFusedOptimizer`（`batched_embedding_kernel.py:4808-4837`），并通过 `fused_optimizer` property 暴露（`batched_embedding_kernel.py:4861-4863`）。

【源码确认】fused optimizer 的 `step()` **不做权重更新**，只把 lr 同步进 TBE（`batched_embedding_kernel.py:2316-2322`）；真正的更新发生在反向（`optim/fused.py:17-21` 的 docstring 明确"weight update is done during backward pass, thus step() is a no-op"）。

【源码确认】`DMP.fused_optimizer` property 暴露这个 `CombinedOptimizer`（`model_parallel.py:996-998`）。

### 4.6 阶段 3d：参数初始化

【源码确认】`_init_parameters`（`model_parallel.py:760-781`）用 `module.apply()` 递归：
- `param.device.type == "meta"` → `nn.Parameter(torch.empty_like(param, device=self.device))`，保留 `requires_grad`；
- buffer 为 meta → `torch.zeros_like(buffer, device=self.device)`；
- 只要有 meta 参数且模块有 `reset_parameters` → 调用它。

【源码确认】注意 `_init_parameters` 在 `__init__` 中作用于 `self.module`（即 `get_unwrapped_module` 剥掉 DMP/DDP 后的模块，`model_parallel.py:541`），而在 `init_data_parallel()` 中再次作用于 `self._dmp_wrapped_module`（`model_parallel.py:616`）——两次调用是幂等的（第二次已无 meta 参数）。

【设计推断】`init_data_parallel=False` 的用法是"延迟初始化"：先跑一次 forward，再调 `init_data_parallel()`（`model_parallel.py:415-418` docstring）。这对 FSDP/大模型场景有意义，但【待验证】在 meta 模型 + DDP 的组合下是否仍需要二次调用。

### 4.7 阶段 3e：数据并行包装

【源码确认】`init_data_parallel`（`model_parallel.py:603-618`）：forward-only 模式下直接 `RuntimeError`；未包装过则先补一次 `_init_parameters`，再 `self._data_parallel_wrapper.wrap(self, self._env, self.device)`，置 `_ddp_wrapped = True`。

【源码确认】`DefaultDataParallelWrapper.wrap`（`model_parallel.py:329-349`）计算 `params_to_ignore = _sharded_parameter_names(...) ∪ _additional_params_to_ignore`，然后 `_ddp_wrap`。`_ddp_wrap`（`model_parallel.py:297-327`）：
- `pg is None` → `RuntimeError("Can only init DDP for ProcessGroup-based ShardingEnv")`；
- 若**所有**参数都在 ignore 列表里 → 直接 return（不建 DDP）；
- 否则 `DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(...)` 后建 DDP，`gradient_as_bucket_view=True`、`broadcast_buffers=False`、`static_graph`/`find_unused_parameters`/`bucket_cap_mb` 来自 wrapper 配置；
- 最后按 `allreduce_comm_precision` 注册 comm hook（`model_parallel.py:226-295`；`fp16_stream`/`bf16_stream` 需要 CUDA device，否则只 warning 并退回 FP32）。

【源码确认】`_sharded_parameter_names`（`model_parallel.py:960-969`）递归 `named_children()`，遇 `ShardedModule` 就 yield `module.sharded_parameter_names(prefix)`，而后者就是 `named_parameters(prefix)` 的 key（`types.py:1422-1424`）。**这就是"分片参数不进 DDP 桶"的判定依据**。

【源码确认】稀疏侧还有一层自己的 DDP：`ShardedEmbeddingBagCollection.init_data_parallel`（`embeddingbag.py:958-988`）对 `DpPooledEmbeddingSharding` 的 lookup 单独包 `DistributedDataParallel`（`static_graph=True`、`broadcast_buffers=True`）；若该 lookup 用 fp32 grad（FUSED kernel + fp16 weight），则改走 `init_data_parallel_state` + `register_dp_fp32_grad_allreduce`，不包 DDP（`embeddingbag.py:970-975`）。

---

## 5. 阶段 4：构造非融合优化器

【源码确认】`test_installation.py:121-124`：

```121:124:test_installation.py
    optimizer = KeyedOptimizerWrapper(
        dict(in_backward_optimizer_filter(model.named_parameters())),
        lambda params: torch.optim.SGD(params, lr=0.01),
    )
```

【源码确认】`in_backward_optimizer_filter`（`optim/optimizers.py:19-34`）默认 `include=False`，即**只保留没有 `_in_backward_optimizers` 属性的参数**。这些正是稠密部分；稀疏部分的参数由 kernel 在 `named_parameters()` 里挂上 `_in_backward_optimizers = [EmptyFusedOptimizer()]`（`batched_embedding_kernel.py:4875-4886`），因此被过滤掉。

【源码确认】`train_dlrm.py:113-117` 在建 DMP **之前**调用 `apply_optimizer_in_backward(RowWiseAdagrad, train_model.model.sparse_arch.parameters(), {"lr": learning_rate})`。这一步把 optimizer class/kwargs 写到 param 的 `_optimizer_classes`/`_optimizer_kwargs` 上，随后被 planner enumerator 与 `create_grouped_sharding_infos` 读走（`embeddingbag.py:1052-1067`），最终决定 TBE 用哪种融合优化器。

【源码确认】`KeyedOptimizerWrapper`（`optim/keyed.py:431-463`）把 `params` dict 和 `optim_factory` 包成 `KeyedOptimizer`：`step()` 转发给内部 optimizer（`keyed.py:454-455`），`zero_grad()` 同样转发（`keyed.py:450-451`）。

【设计推断】【待验证】`train_dlrm.py` 里 `apply_optimizer_in_backward` 之后 `DMP._init_optim` 收集到的 fused optimizer 与用户显式建的 `non_fused_optimizer` 是**两套**；pipeline 只拿到后者。前者的 `step()` 是 no-op（只同步 lr），但仍需在 `CombinedOptimizer` 中存在以便 checkpoint 状态导出——这一点【待验证】是否需要用户显式 step。

---

## 6. 阶段 5：训练循环

### 6.1 路径 A：无 pipeline 的手写循环

【源码确认】`test_installation.py:128-137`：

```128:137:test_installation.py
    for _ in range(10):
        (dense_features, sparse_features, labels) = next(random_iterator)
        dense_features = dense_features.to(device)
        sparse_features = sparse_features.to(device)
        output = model(dense_features, sparse_features)
        labels = labels.to(device)
        loss = loss_fn(output.squeeze(), labels.float())
        torch.sum(loss, dim=0).backward()
        optimizer.zero_grad()
        optimizer.step()
```

【源码确认】`DMP.forward` 只做两件事：推进 `model_trackers` 的 step 计数，然后转发给 `_dmp_wrapped_module`（`model_parallel.py:590-601`）。

【源码确认】未被 pipeline 改写时，稀疏模块走 `ShardedModule.forward` 默认实现（`types.py:1373-1386`）：

```1373:1386:torchrec/distributed/types.py
    def forward(self, *input, **kwargs) -> LazyAwaitable[Out]:
        ctx = self.create_context()
        dist_input = self.input_dist(ctx, *input, **kwargs).wait().wait()
        return self.compute_and_output_dist(ctx, dist_input)
```

`input_dist` 返回 `KJTListSplitsAwaitable`（`embeddingbag.py:2118-2120`），第一次 `.wait()` 完成 splits all-to-all 并返回 `KJTListAwaitable`（`embedding_sharding.py:922-944`），第二次 `.wait()` 完成张量 all-to-all。**这是"同步阻塞"版本：通信与计算完全串行。**

### 6.2 路径 B：TrainPipelineSparseDist

#### 6.2.1 三段式 stage 与 stream

【源码确认】`TrainPipelineSparseDist` 的 docstring 明确三个 stage（`train_pipelines.py:733-771`）：
- stage 1：device transfer，用 `_memcpy_stream`；
- stage 2：`ShardedModule.input_dist()`，用 `_data_dist_stream`；
- stage 3：forward/backward，用 default stream。

【源码确认】`__init__`（`train_pipelines.py:781-898`）创建两个 `priority=-1` 的 stream（`train_pipelines.py:842-851`），并维护 `self.batches: Deque` 与 `self.contexts: Deque` 两个队列，容量上限 3（`train_pipelines.py:1121-1124` 的 docstring）：

```
batches[0]: 当前 batch —— emb_lookup / output_dist / fwd-bwd-opt
batches[1]: 下一个 batch —— input_dist
batches[2]: i+2 batch —— copy_batch_to_gpu
```

【源码确认】可选的 `async_inplace_copy` / `async_next_batch` 会起后台线程（`train_pipeline/utils.py:1188-1228`），并把 `self.batches` 换成 `FutureDeque` 以便消费时惰性 resolve；`__del__` 里 best-effort 关闭线程池（`train_pipelines.py:921-923`、`utils.py:1296-1306`）。

#### 6.2.2 首次 fill：模型改写

【源码确认】`fill_pipeline`（`train_pipelines.py:1042-1082`）：
- 队列已满（≥2）直接返回；
- `enqueue_batch` 失败（dataloader 耗尽）返回；
- 否则 `_init_pipelined_modules(batches[0], contexts[0], PipelinedForward)`；
- 再 `wait_sparse_data_dist(contexts[0])`；
- 再 `enqueue_batch` 第二个 batch。

【源码确认】`_init_pipelined_modules`（`train_pipelines.py:1263-1279`）：若 `_pipelined_modules` 已存在，只更新 context 并重启 input_dist；否则走 `_pipeline_model`。

【源码确认】`_pipeline_model`（`train_pipelines.py:1213-1249`）调用 `_rewrite_model`（`train_pipeline/utils.py:605-770`）：
1. 若 model 是 DMP，先取 `model.module`（剥掉 DMP/DDP）（`utils.py:639-640`）；
2. 收集所有 `ShardedModule`（`utils.py:643-646`）；
3. 用自定义 `Tracer` 做 FX trace（`utils.py:667-680`，leaf_modules 由 `_get_leaf_module_names` 决定）；
4. 遍历 `call_module` 节点，用 `NodeArgsHelper.get_node_args` 判断该 sharded module 的输入是否只依赖 `builtins.getattr`；**全部参数可还原 → 替换 `child.forward` 为 `PipelinedForward`，置 `child.is_pipelined = True`**（`utils.py:698-730`）；否则只 warning，不 pipeline（`utils.py:731-741`）；
5. 之后 `start_sparse_data_dist` + `_override_input_dist_forwards`（`train_pipelines.py:1246-1249`）。

【源码确认】`_override_input_dist_forwards`（`train_pipeline/utils.py:773-803`）把每个 `KJTAllToAll.forward` 换成 `KJTAllToAllForward`，以便多个模块的 splits 通信能被 fuse。

【源码确认】`PipelinedForward.__call__`（`runtime_forwards.py:112-156`）：从 context 里 `pop` 出 `input_dist_tensors_requests[name]`（**每个模块每 forward 只能被调用一次**，`runtime_forwards.py:113-127`），在 dist stream 上 `request.wait()`，然后让当前 stream `wait_stream(dist_stream)` 并 `record_stream`，最后 `module.compute_and_output_dist(ctx, data)`。

#### 6.2.3 一个 step 的时序

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户循环<br/>train_dlrm.py:156
    participant P as TrainPipelineSparseDist<br/>train_pipelines.py:1119
    participant MS as memcpy_stream
    participant DS as data_dist_stream
    participant DEF as default stream
    participant M as DMP/模型

    U->>P: progress(dataloader_iter)
    P->>P: fill_pipeline()<br/>1042-1082
    Note over P: 首次：_rewrite_model + 首次 input_dist
    P->>P: _set_module_context(contexts[0])<br/>1144
    P->>DEF: optimizer.zero_grad()<br/>1146-1148
    P->>DEF: _wait_for_batch()<br/>1152 / 1087-1105
    DEF->>DS: current_stream.wait_stream(data_dist_stream)

    P->>DS: start_sparse_data_dist(batches[1], contexts[1])<br/>1159 / 1465-1489
    DS->>MS: _wait_for_batch(batch, memcpy_stream)
    DS->>DS: _start_data_dist → module.input_dist()<br/>utils.py:313-359
    Note over DS: 发起 splits all-to-all

    P->>MS: enqueue_batch(dataloader_iter)  batch i+2<br/>1163 / 1010-1028
    MS->>MS: copy_batch_to_gpu → batch.to(device, non_blocking)<br/>1334-1368

    P->>DEF: _model_fwd(batches[0])<br/>1168
    DEF->>M: model(batch) → PipelinedForward.__call__
    M->>M: request.wait() + compute_and_output_dist<br/>runtime_forwards.py:138-156
    M-->>P: (losses, output)

    P->>DS: wait_sparse_data_dist(contexts[1])<br/>1178 / 1494-1504
    Note over DS: _wait_data_dist → fused splits awaitable.wait()<br/>utils.py:363-366

    P->>DEF: _backward(losses)<br/>1183 / 1111-1114
    Note over DEF: fused optimizer 在反向上更新 embedding

    P->>DEF: sync_embeddings(model, interval, contexts[0])<br/>1185-1189
    P->>DEF: optimizer.step()<br/>1193 / 1204-1206
    P->>P: dequeue_batch()<br/>1195 / 1030-1040
    P-->>U: output
```

【源码确认】`progress` 主体（`train_pipelines.py:1119-1196`）逐步对应上图。几个易错点：
- `_state` 在 forward 前置 `CALL_FWD`、backward 前置 `CALL_BWD`（`train_pipelines.py:1167`、`1182`），供训练恢复场景判断中断位置（`train_pipelines.py:219-220`）。
- `enqueue_batch` 默认在 forward **之前**做（`train_pipelines.py:1161-1163`）；`enqueue_batch_after_forward=True` 时挪到 forward 之后，避免 H2D 拷贝与 UVM lookup 抢 PCIe 带宽（`train_pipelines.py:1170-1174`）。
- `batches` 为空时抛 `StopIteration`（`train_pipelines.py:1137-1141`）。
- `dequeue_batch` 会 `popleft` 并把 `_set_module_context(contexts[0])` 指向下一个（`train_pipelines.py:1030-1040`）。

【源码确认】`start_sparse_data_dist`（`train_pipelines.py:1465-1489`）在 data_dist stream 上先 `_wait_for_batch(batch, memcpy_stream)`，再 `_start_data_dist(self._pipelined_modules, batch, context)`。`_start_data_dist`（`utils.py:313-359`）对每个 pipelined module：`forward.args.build_args_kwargs(batch)` 重建参数 → `module.preprocess_input` → `module.create_context()` → 存 `context.module_contexts[name]` → `module.input_dist(module_ctx, *args, **kwargs)` 存 `context.input_dist_splits_requests[name]`；最后 `_clear_releasable_inputs(context)` + `_fuse_input_dist_splits(context)`。

【源码确认】`_fuse_input_dist_splits`（`utils.py:497-528`）按 PG 分组，把同 PG 的多个 `KJTListSplitsAwaitable` 合并成一个 `FusedKJTListSplitsAwaitable`——**这是"多个 EBC 的 splits all-to-all 合并成一次通信"的实现**。

【源码确认】`wait_sparse_data_dist`（`train_pipelines.py:1494-1504`）在 data_dist stream 上 `_wait_data_dist(context)`（`utils.py:363-366`），把 fused awaitable 的结果写回 `context.input_dist_tensors_requests`，然后清空 `input_dist_splits_requests` 与 `fused_splits_awaitables`。

【源码确认】`TrainPipelineBase.progress`（`train_pipelines.py:502-575`）是"只有两段"的简化版（memcpy stream + default stream），顺序为：`_connect` → `_next_batch` → `zero_grad` → `_wait_for_batch` → forward → `_backward` → `_copy_batch_to_gpu(next)` → `_optimizer_step`。注意它把 next batch 的拷贝放在 backward **之后**、optimizer step **之前**（`train_pipelines.py:554-565`）。

#### 6.2.4 稀疏侧三段在 pipeline 中的实际位置

【源码确认】pipeline 接管后，`input_dist` 被提前到上一个 step；forward 里只剩 `compute_and_output_dist`：

```mermaid
flowchart TD
    subgraph PREV["上一个 step（batches[1]）"]
        A1["start_sparse_data_dist<br/>train_pipelines.py:1465"] --> A2["ShardedEBC.input_dist<br/>embeddingbag.py:2023-2120"]
        A2 --> A3["KJT permute / split / 每 sharding 调 input_dist<br/>embeddingbag.py:2054-2117"]
        A3 --> A4["KJTListSplitsAwaitable<br/>embeddingbag.py:2118"]
        A4 --> A5["_fuse_input_dist_splits<br/>utils.py:497-528"]
        A5 --> A6["wait_sparse_data_dist<br/>train_pipelines.py:1494"]
        A6 --> A7["context.input_dist_tensors_requests<br/>KJTListAwaitable"]
    end

    subgraph CUR["当前 step（batches[0]）"]
        B1["PipelinedForward.__call__<br/>runtime_forwards.py:112-156"] --> B2["request.wait() → KJTList"]
        B2 --> B3["compute_and_output_dist<br/>embeddingbag.py:2230-2310"]
        B3 --> B4["每 sharding: lookup(features) → dist(embs, ctx)<br/>embeddingbag.py:2181-2228"]
        B4 --> B5["EmbeddingBagCollectionAwaitable /<br/>VariableBatch...Awaitable<br/>embeddingbag.py:2294 / 2280"]
        B5 --> B6["LazyAwaitable → 消费时 _wait_impl<br/>embeddingbag.py:557-576"]
        B6 --> B7["construct_output_kt → KeyedTensor"]
    end

    A7 --> B1
```

【源码确认】`input_dist`（`embeddingbag.py:2023-2120`）首次调用时会做 KJT 校验并建 input dist（`embeddingbag.py:2043-2052`），随后在 `torch.no_grad()` 下 permute、算 mean-pooling divisor、按 `_feature_splits` 切分，逐 sharding 调 `input_dist(features_by_shard)` 并把 `EmbeddingShardingContext` 追加进 ctx。

【源码确认】`compute_and_output_dist`（`embeddingbag.py:2230-2310`）支持 `ctx.defer_dp_lookup`：DATA_PARALLEL 的 lookup 被包成 `DPLookupAwaitable` 延迟到真正消费时才跑，其他 sharding 立即启动（`embeddingbag.py:2239`、`2249-2269`）。`_compute_and_output_dist_per_sharding`（`embeddingbag.py:2181-2228`）里还会 `lookup.wait_for_forward()`（Triton kernel 与 NCCL 的同步）、`MemoryStashingManager`、收集 `get_resize_awaitables()`。

【源码确认】输出 awaitable 是 `LazyAwaitable`：`EmbeddingBagCollectionAwaitable._wait_impl`（`embeddingbag.py:557-576`）在真正被消费时才 `w.wait()` 各 sharding 的输出 all-to-all，并 `construct_output_kt`。这就是为什么 `SparseArch.forward` 里的 `sparse_features.to_dict()`（`models/dlrm.py:104`）是"通信完成点"。

### 6.3 状态机：pipeline 中一个 batch 的生命周期

```mermaid
stateDiagram-v2
    [*] --> HostBatch: next(dataloader_iter)<br/>train_pipelines.py:1425-1450
    HostBatch --> OnDevice: copy_batch_to_gpu / inplace_copy<br/>train_pipelines.py:1334-1423
    OnDevice --> Queued: batches.append + contexts.append<br/>train_pipelines.py:1023-1026

    Queued --> SplitsInFlight: start_sparse_data_dist<br/>train_pipelines.py:1465-1489
    SplitsInFlight --> TensorsReady: wait_sparse_data_dist<br/>train_pipelines.py:1494-1504

    TensorsReady --> Forward: PipelinedForward.__call__<br/>runtime_forwards.py:112
    Forward --> Backward: _backward(losses)<br/>train_pipelines.py:1111-1114
    Backward --> Optimized: _optimizer_step<br/>train_pipelines.py:1204-1206
    Optimized --> Dequeued: dequeue_batch<br/>train_pipelines.py:1030-1040
    Dequeued --> [*]

    HostBatch --> Exhausted: next() 返回 None<br/>train_pipelines.py:1444-1448
    Exhausted --> [*]: _dataloader_exhausted = True
```

【源码确认】`_next_batch` 用 `next(dataloader_iter, None)` 并置 `_dataloader_exhausted`，避免对已耗尽迭代器重复 `next()` 造成 hang（`train_pipelines.py:1435-1445`）。

【源码确认】`copy_batch_to_gpu` 在 batch 为 None 且 `execute_all_batches=False` 时抛 `StopIteration`，否则返回 None batch 并继续（`train_pipelines.py:1359-1367`）——这保证了"某些 rank 先耗尽数据时，其他 rank 仍能推进 pipeline 里的通信"。

---

## 7. 阶段 6：checkpoint

【源码确认】TorchRec 本身不提供独立的 checkpoint 模块；分片模型的 checkpoint 通过 `state_dict()` 暴露 `ShardedTensor` / `DTensor`，交给 PyTorch DCP。仓库内的真实用例在 `benchmark/benchmark_model_lifecycle.py:236-249`：

```236:249:torchrec/distributed/benchmark/benchmark_model_lifecycle.py
            with record_function("## checkpoint_save ##"):
                state_dict = sharded_model.state_dict()
                if run_option.save_checkpoint:
                    dcp_save(state_dict, checkpoint_id=run_option.checkpoint_id)

            with record_function("## checkpoint_load ##"):
                if run_option.load_checkpoint:
                    state_dict = sharded_model.state_dict()
                    dcp_load(state_dict, checkpoint_id=run_option.checkpoint_id)
                    # pyrefly: ignore[bad-argument-type]
                    sharded_model.load_state_dict(dict(state_dict))
                else:
                    # pyrefly: ignore[bad-argument-type]
                    sharded_model.load_state_dict(dict(state_dict))
```

【源码确认】`DMP.state_dict`（`model_parallel.py:830-845`）取 `get_module(self).state_dict()`，再 `consume_prefix_in_state_dict_if_present(prefix + "module.")` 剥掉 DDP 前缀，最后 `add_prefix_to_state_dict`。

【源码确认】`DMP.load_state_dict` → `_load_state_dict`（`model_parallel.py:869-901`）：对 DDP 包装的模块反向加 `module.` 前缀；`_FORCE_STATE_DICT_LOAD` 的模块（`ShardedModule` 置 `True`，`types.py:1313`）直接 `module.load_state_dict`；其余递归 `named_children()` + `filter_state_dict`。

【源码确认】稀疏侧 state_dict 的一致性由 `_initialize_torch_state` 注册的 hook 保证：pre-hook 先 `lookup.flush()`（`embeddingbag.py:1192-1202`），post-hook 把 `ShardedTensor`/`DTensor` 写进 `destination`（`embeddingbag.py:1653-1671`），kvstore 支撑的张量还会临时填一份有效快照（`embeddingbag.py:1673-1763`）。

【源码确认】优化器侧：`KeyedOptimizer.state_dict()` 返回以**参数 key**（而非 index）为键的 state（`optim/keyed.py:168-201`），这正是支持"优化器状态重分片"的前提。

【待验证】`test_installation.py` 与 `train_dlrm.py` 都没有做 checkpoint，因此本阶段的行为只能从 `benchmark_model_lifecycle.py` 与 `state_dict` 实现推断；实际生产中的 checkpoint 频率/异步策略未在仓库中体现。

---

## 8. 跨模块协作点

| 协作对 | 交互契约 | 证据 |
| --- | --- | --- |
| planner ↔ DMP | DMP 传入 `module` + `sharders` + `pg`，planner 返回 `ShardingPlan`；结果通过 `broadcast_object_list` 从 rank 0 广播 | `model_parallel.py:514-528`、`planners.py:895-929`、`collective_utils.py:46-74` |
| planner ↔ sharder | planner 调 `sharder.shardable_parameters()`、`sharding_types(device)`、`compute_kernels(type, device)`、`storage_usage()`；sharder 决定可选空间 | `enumerators.py:216`、`236-244`、`embedding_types.py:624-681` |
| planner ↔ sharding_plan | 共用 `calculate_shard_sizes_and_offsets` 与 `placement`；planner 侧用于估算，sharding_plan 侧用于手工 plan | `sharding_plan.py:94-160`、`74-82`；`enumerators.py:261-275` |
| DMP ↔ sharder | `_sharder_map[type(module)].shard(module, plan, env, device, path)` | `model_parallel.py:738-748`、`embeddingbag.py:2536-2553` |
| sharder ↔ kernel | `create_grouped_sharding_infos` 产出的 `fused_params` 一路传到 `GroupedEmbeddingConfig`，再决定 `_create_embedding_kernel` 建哪个 kernel | `embeddingbag.py:1069-1073`、`embedding_lookup.py:703-809` |
| kernel ↔ optim | kernel 建 `EmbeddingFusedOptimizer` 并实现 `FusedOptimizerModule`；DMP 通过 `_fused_optim_impl` 递归收集 | `batched_embedding_kernel.py:4833-4837`、`4861-4863`、`model_parallel.py:673-703` |
| optim ↔ 用户 | `in_backward_optimizer_filter` 把"已被融合优化器接管的参数"从用户优化器里剔除 | `optim/optimizers.py:19-34`、`test_installation.py:121-124` |
| DMP ↔ pipeline | pipeline 用 `model.module` 剥壳找 `ShardedModule`；`_shard_modules_impl` 产出的 `ShardedModule` 正是 pipeline 的改写对象 | `train_pipeline/utils.py:639-646`、`model_parallel.py:705-758` |
| pipeline ↔ sharded module | 替换 `forward` 为 `PipelinedForward`；`input_dist` 提前调用，结果存 `TrainPipelineContext` | `train_pipeline/utils.py:698-730`、`train_pipelines.py:1465-1504` |
| pipeline ↔ kernel | `compute_and_output_dist` 内部调 `lookup.wait_for_forward()`（Triton 与 NCCL 同步） | `embeddingbag.py:2203-2205` |
| DMP ↔ DDP | `_sharded_parameter_names` 决定哪些参数不进 DDP 桶；稀疏侧另有自己的 DDP 包装 | `model_parallel.py:960-969`、`embeddingbag.py:958-988` |

【设计推断】整条链路的"契约边界"非常清晰：planner 只产出**数据**（`ShardingPlan`），sharder 只消费 plan 并产出 `ShardedModule`，pipeline 只改写 `ShardedModule.forward` 而不改其内部实现。三者互不感知对方的内部状态，这是 TorchRec 能持续叠加新 sharding type / 新 pipeline 的结构原因。

---

## 9. 资源申请与释放

| 资源 | 申请点 | 释放/复用点 |
| --- | --- | --- |
| 全局 ProcessGroup | `dist.init_process_group`（`test_installation.py:106`） | 进程退出；`ShardingEnv.from_process_group` 持有引用（`types.py:1000-1008`） |
| DeviceMesh | `ShardingEnv.__init__` 中 `init_device_mesh`（`types.py:990-997`） | 随 env 生命周期 |
| meta 参数占位 | `EmbeddingBagCollection(..., device=meta)`（`modules/embedding_modules.py:228-235`） | `_init_parameters` 兑现为真实张量（`model_parallel.py:760-781`） |
| embedding 分片显存 | `BatchedFusedEmbeddingBag` 建 TBE（`batched_embedding_kernel.py:4808-4829`） | 无显式释放；`lookup.flush()` / `purge()`（`batched_embedding_kernel.py:4888-4892`） |
| input_dist / output_dist | `_create_input_dist`（首次 forward，`embeddingbag.py:1819-1840`）、`_create_output_dist`（构造期，`embeddingbag.py:1903-1940`） | 随模块生命周期；reshard 时 `_update_output_dist` 重建（`embeddingbag.py:1942-1988`） |
| CUDA streams | `TrainPipelineSparseDist.__init__` 建 `_memcpy_stream` / `_data_dist_stream`（`train_pipelines.py:842-851`） | 随 pipeline 对象；`__del__` 关后台线程池（`train_pipelines.py:921-923`） |
| 后台线程池 | `_setup_async_inplace_copy`（`train_pipeline/utils.py:1188-1228`） | `_shutdown_async_inplace_copy`（`utils.py:1296-1306`） |
| TrainPipelineContext | `_create_context`（`train_pipelines.py:1208-1211`） | `dequeue_batch` 的 `contexts.popleft()`（`train_pipelines.py:1035`） |
| Awaitable（splits） | `context.input_dist_splits_requests` | `wait_sparse_data_dist` 末尾 `clear()`（`train_pipelines.py:1503-1504`） |
| Awaitable（tensors） | `context.input_dist_tensors_requests` | `PipelinedForward.__call__` 的 `pop`（`runtime_forwards.py:127`） |
| 早期释放的 KJT storage | `ctx.early_releasable_inputs`（`embeddingbag.py:2063-2067`） | `_clear_releasable_inputs` 调 `kjt.clear_storage()`（`utils.py:269-291`） |
| in-flight all-to-all 输入 | `context.input_dist_tensors_requests` | 可选 `clear_sparse_data_dist_inputs` → `awaitable.clear_inputs()`（`train_pipelines.py:1506-1517`、`utils.py:294-309`） |
| record_stream 注册 | `_wait_for_batch`（`utils.py:211-247`） | 由 caching allocator 管理；in-place copy 或 `skip_batch_record_stream` 时跳过（`train_pipelines.py:1101-1103`） |

【源码确认】`_wait_for_batch` 的注释解释了为什么需要 `record_stream`：caching allocator 只按创建 stream 追踪张量使用，跨 stream 使用必须显式登记（`utils.py:219-228`）。

【源码确认】`_wait_for_consumer_streams`（`train_pipelines.py:990-1008`）是 `skip_batch_record_stream=True` 的替代方案：让 memcpy stream 等待 default / data_dist stream，从而用"一次 wait"替代"每个 leaf tensor 一次 record_stream"。

---

## 10. 异常与失败路径

### 10.1 规划失败

| 失败 | 触发条件 | 抛出 |
| --- | --- | --- |
| 存储预留后 HBM 为负 | dense + kjt + 百分比预留超过设备 HBM | `PlannerError(INSUFFICIENT_STORAGE)`（`storage_reservations.py:570-573`） |
| 搜索无解（存储不足） | `lowest_storage` 放不进全局约束 | `PlannerError(INSUFFICIENT_STORAGE)`（`planners.py:1353-1359`） |
| 搜索无解（约束过严） | 否则 | `PlannerError(STRICT_CONSTRAINTS)`（`planners.py:1360-1366`） |
| 枚举阶段某表无组合 | 约束过滤后 `sharding_type × compute_kernel` 为空 | `RuntimeError`（`enumerators.py:326-332`） |
| 分区失败 | uniform shard 数 ≠ 设备数、shard 放不下、CW shard 数 > 设备数、TWRW 组不够等 | `PlannerError(PARTITION)`（`partitioners.py:707-719`、`364-368`、`542-549`、`624`） |
| plan 缺模块 | 有 shardable 参数的模块不在 plan 里 | `PlannerError(MISSING_MODULE_IN_PLAN)`（`planners.py:344-347`） |
| rank 未分配/越界 | shard placement rank 为 None/负/≥world_size | `PlannerError(INVALID_RANK_ASSIGNMENT)`（`planners.py:373-383`） |
| kernel 不合法 | 未知 kernel、DENSE 非 DP、caching kernel 的 load factor 越界、负 storage | `PlannerError(INVALID_COMPUTE_KERNEL)`（`planners.py:417-460`） |
| plan 加载上下文不匹配 | `plan_loader` 存的 hash 与当前 planner 上下文不同 | `PlannerError(PLANNER_INPUT_CONTEXT_MISMATCH)`（`planners.py:1594-1605`） |
| plan 加载覆盖不全 | `extract_plan` 合并后长度不一致 | `PlannerError(PLAN_LOADING_FAILED)`（`planners.py:510-515`） |
| 搜索超时 | 超过 `timeout_seconds` | **不抛异常**，只 log 并 break 当前 proposer（`planners.py:1405-1411`） |

【源码确认】`PlannerErrorType` 枚举共 10 类（`planner/types.py:1856-1870`），`PlannerError` 携带 `error_type`（`planner/types.py:1908-1915`）。

【设计推断】无 plan 时的诊断信息（`planners.py:1264-1277`）刻意给出四条可操作建议：加设备、减模型、减 batch size、放宽约束——这是面向运维的失败信息设计。

### 10.2 分片失败

| 失败 | 位置 |
| --- | --- |
| plan 里有条目但没有对应 sharder | `self._sharder_map[sharder_key]` → `KeyError`（`model_parallel.py:738-739`） |
| `compute_kernel` 不在 `EmbeddingComputeKernel` 枚举里 | `ValueError`（`embeddingbag.py:1032-1037`） |
| 表名不在 `table_name_to_parameter_sharding` | `assert`（`embeddingbag.py:1028-1030`） |
| 不支持的 sharding type | `ValueError`（`embeddingbag.py:1189-1190`） |
| `EmbeddingSharding` 工厂未覆盖的类型 | `ValueError`（`embedding_lookup.py:808-809`） |
| `DRAM_SSD_VIRTUAL_TABLE` 用于 pooled EBC | `ValueError`（`embedding_lookup.py:800-807`） |
| `ShardedTensor` 初始化失败 | 包成 `RuntimeError` 带表名（`embeddingbag.py:1631-1634`） |
| 单表多 optimizer | `assert len(optimizer_classes) == 1`（`embeddingbag.py:1055-1058`） |

### 10.3 参数未初始化 / 设备相关

【源码确认】若 `init_parameters=False` 且模型仍在 meta 上，`_init_parameters` 不会被调，forward 会在 meta 张量上失败。`ShardedEmbeddingBagCollection.reset_parameters` 在 `device.type == "meta"` 时直接 return（`embeddingbag.py:1785-1787`）。

【源码确认】`_init_parameters` 只处理 `module._parameters` / `module._buffers` 中 device 为 meta 的项（`model_parallel.py:764-774`），**不会**为已经分片的 kernel 重新初始化——kernel 的初始化走自己的 `init_parameters()`（`batched_embedding_kernel.py:4838`）。

【源码确认】`ShardedEmbeddingBagCollection.__init__` 末尾：若原模块 device 既非 meta 也非 cpu，会 `load_state_dict(module.state_dict(), strict=False)` 把真实权重搬进分片（`embeddingbag.py:940-944`）。**这意味着"先在真实 device 上建 EBC 再 DMP"是可行的，但会在每个 rank 上先分配完整表**——这正是推荐用 meta 的原因。

### 10.4 `skip_data_parallel_grad_sync` 的限制

【源码确认】这是 evaluation-only 模式，构造期就有四道校验：

| 校验 | 位置 |
| --- | --- |
| 必须搭配支持 `wrap_forward_only` 的 wrapper | `model_parallel.py:466-474` |
| 必须 `init_data_parallel=True`（为了 device 放置） | `model_parallel.py:475-479` |
| 分片后若已存在任何 DDP 模块 → `RuntimeError` | `model_parallel.py:531-537` |
| `wrap_forward_only()` 之后若出现 DDP → `RuntimeError` | `model_parallel.py:551-555` |
| 显式调 `init_data_parallel()` → `RuntimeError` | `model_parallel.py:608-612` |

【源码确认】语义限制写在 docstring（`model_parallel.py:425-431`）：backward 产生**本地未同步**梯度，融合 embedding optimizer 在各 rank 独立更新；启动时会从 rank 0 广播 dense 参数与受支持的 DATA_PARALLEL lookup 参数/buffer；**之后加载的权重必须各 rank 一致**。

【源码确认】配套机制：`mark_data_parallel_skip_grad_sync(module)` 必须在**分片前**打在未分片模块上（`modules/embedding_modules.py:35-49`，若已分片只 warning 且无效），分片时由 `_shard_modules_impl` 转发（`model_parallel.py:736-737`），`ShardedEmbeddingBagCollection.__init__` 读一次（`embeddingbag.py:763-766`），`init_data_parallel` 据此跳过 DDP 包装（`embeddingbag.py:966-968`）。

### 10.5 pipeline 相关失败

| 失败 | 位置 |
| --- | --- |
| 同一 embedding 模块在一次 forward 里被调用两次 | `AssertionError`（`runtime_forwards.py:113-127`，错误信息列出可用 name） |
| `_override_input_dist_forwards` 时 input dist 未初始化 | `assert`（`train_pipeline/utils.py:783-786`） |
| ShardedModule 参数无法从输入还原 → 不被 pipeline | 只 warning + 记入 `non_pipelined_reasons`（`train_pipeline/utils.py:731-741`） |
| 零输入的 ShardedModule | warning + skip（`train_pipeline/utils.py:705-707`） |
| dataloader 耗尽 | `batches` 空 → `StopIteration`（`train_pipelines.py:1137-1141`） |
| `execute_all_batches=False` 且 batch 为 None | `StopIteration`（`train_pipelines.py:1359-1363`） |
| Dynamo 编译下用 cuda stream pipeline | `assert not is_torchdynamo_compiling()`（`train_pipelines.py:832-834`） |
| 2D sharding 同步缺 context | warning 并关闭 sync（`train_pipelines.py:276-281`） |

【源码确认】`PipelinedForward` 的"每 forward 只能调用一次"是硬假设，注释引用了 PR #3294（`runtime_forwards.py:125-126`）。

---

## 11. 关键源码索引表

| 阶段 | 入口 | 关键实现 | 定位 |
| --- | --- | --- | --- |
| 进程组 | `dist.init_process_group` | 选 backend / device | `test_installation.py:93-106` |
| | | 同构示例 | `examples/golden_training/train_dlrm.py:82-90` |
| | `ShardingEnv` | 包装 PG + DeviceMesh | `torchrec/distributed/types.py:974-1018` |
| | `get_local_size` | 读 `LOCAL_WORLD_SIZE` | `torchrec/distributed/comm.py:131-157` |
| | `init_collective_validation` | rank0 决定 + 广播 | `torchrec/distributed/collective_utils.py:243-271` |
| 模型构建 | `EmbeddingBagCollection.__init__` | meta device 建表 | `torchrec/modules/embedding_modules.py:205-254` |
| | `SparseArch.forward` | `to_dict()` 触发 awaitable | `torchrec/models/dlrm.py:90-109` |
| | `DLRMTrain.forward` | 返回 `(loss, (loss,logits,labels))` | `torchrec/models/dlrm.py:940-953` |
| DMP | `DistributedModelParallel.__init__` | 12 步构造 | `torchrec/distributed/model_parallel.py:448-568` |
| | `forward` | tracker step + 转发 | `torchrec/distributed/model_parallel.py:590-601` |
| | `init_data_parallel` | 幂等包装 | `torchrec/distributed/model_parallel.py:603-618` |
| | `_init_dmp` | 入口 | `torchrec/distributed/model_parallel.py:640-642` |
| | `_shard_modules_impl` | plan 驱动替换 | `torchrec/distributed/model_parallel.py:706-758` |
| | `_init_optim` / `_fused_optim_impl` | 收集 fused optimizer | `torchrec/distributed/model_parallel.py:666-703` |
| | `_init_parameters` | meta → 真实 | `torchrec/distributed/model_parallel.py:760-781` |
| | `_sharded_parameter_names` | DDP 忽略列表来源 | `torchrec/distributed/model_parallel.py:960-969` |
| | `state_dict` / `_load_state_dict` | 剥/加 DDP 前缀 | `torchrec/distributed/model_parallel.py:830-845`、`869-901` |
| | `DefaultDataParallelWrapper` | wrap / `_ddp_wrap` / comm hook | `torchrec/distributed/model_parallel.py:183-349` |
| | `_populate_updatable_modules` | 收集可写 sharded module | `torchrec/distributed/model_parallel.py:106-137` |
| planner | `collective_plan` | rank0 plan + 广播 | `torchrec/distributed/planner/planners.py:895-929` |
| | `plan` | 预留→枚举→搜索→校验 | `torchrec/distributed/planner/planners.py:933-1366` |
| | `_search` | proposer×partitioner×perf | `torchrec/distributed/planner/planners.py:1368-1505` |
| | `_check_key_value_l1` | POST_PARTITION 精确校验 | `torchrec/distributed/planner/planners.py:1507-1579` |
| | `to_sharding_plan` | ShardingOption → ShardingPlan | `torchrec/distributed/planner/planners.py:174-231` |
| | 三道校验 | module/rank/kernel | `torchrec/distributed/planner/planners.py:251-460` |
| | `_SearchResult` | 搜索结果容器 | `torchrec/distributed/planner/planners.py:519-533` |
| | `enumerate` | 搜索空间生成 | `torchrec/distributed/planner/enumerators.py:162-343` |
| | `GreedyPerfPartitioner.partition` | 放置 shard | `torchrec/distributed/planner/partitioners.py:192-337` |
| | `_uniform_partition` | RW/DP 均分 | `torchrec/distributed/planner/partitioners.py:702-723` |
| | `GreedyProposer` | 贪心提议 | `torchrec/distributed/planner/proposers.py:33-132` |
| | `HeuristicalStorageReservation.reserve` | 预留 HBM | `torchrec/distributed/planner/storage_reservations.py:517-576` |
| | `PlannerError` / 类型 | 10 类错误 | `torchrec/distributed/planner/types.py:1856-1915` |
| | `Topology` | 设备/带宽模型 | `torchrec/distributed/planner/types.py:986-1085` |
| sharding_plan | `get_default_sharders` | 10 个默认 sharder | `torchrec/distributed/sharding_plan.py:49-67` |
| | `calculate_shard_sizes_and_offsets` | 切分几何 | `torchrec/distributed/sharding_plan.py:94-160` |
| | `placement` | `"rank:r/dev:i"` | `torchrec/distributed/sharding_plan.py:74-82` |
| | `_get_compute_kernel` | 手工 plan 的 kernel 推导 | `torchrec/distributed/sharding_plan.py:357-393` |
| | `construct_module_sharding_plan` | 手工 plan 入口 | `torchrec/distributed/sharding_plan.py:927-988` |
| sharder | `EmbeddingBagCollectionSharder.shard` | 转发 | `torchrec/distributed/embeddingbag.py:2536-2553` |
| | `shardable_parameters` | `{table_name: param}` | `torchrec/distributed/embeddingbag.py:2555-2561` |
| | `BaseEmbeddingSharder` | sharding_types / compute_kernels | `torchrec/distributed/embedding_types.py:609-681` |
| ShardedEBC | `__init__` | 12 步构造 | `torchrec/distributed/embeddingbag.py:740-944` |
| | `create_grouped_sharding_infos` | ParameterSharding → ShardingInfo | `torchrec/distributed/embeddingbag.py:990-1122` |
| | `create_embedding_bag_sharding` | sharding_type 分派 | `torchrec/distributed/embeddingbag.py:1124-1190` |
| | `_create_input_dist` / `_create_lookups` / `_create_output_dist` | 三段工厂 | `torchrec/distributed/embeddingbag.py:1819-1840`、`1897-1901`、`1903-1940` |
| | `_initialize_torch_state` | state_dict 一致性 | `torchrec/distributed/embeddingbag.py:1350-1783` |
| | `reset_parameters` | 初始化 + DP 广播 | `torchrec/distributed/embeddingbag.py:1785-1817` |
| | `init_data_parallel` | 稀疏侧 DDP | `torchrec/distributed/embeddingbag.py:958-988` |
| | `input_dist` | 惰性建 dist + permute/split | `torchrec/distributed/embeddingbag.py:2023-2120` |
| | `compute_and_output_dist` | 每 sharding lookup+dist | `torchrec/distributed/embeddingbag.py:2230-2310` |
| | awaitable | `_wait_impl` | `torchrec/distributed/embeddingbag.py:491-576` |
| | `EmbeddingBagCollectionContext` | 三段共享 ctx | `torchrec/distributed/embeddingbag.py:579-597` |
| sharding | `BaseTwEmbeddingSharding._shard` | 填 ShardedEmbeddingTable | `torchrec/distributed/sharding/tw_sharding.py:109-195` |
| | `TwSparseFeaturesDist` / `TwPooledEmbeddingDist` | a2a 输入/输出 | `torchrec/distributed/sharding/tw_sharding.py:284-322`、`325-423` |
| | `KJTAllToAll` | 两段 all-to-all | `torchrec/distributed/dist_data.py:1404-1507` |
| | `KJTAllToAllSplitsAwaitable._wait_impl` | splits → tensors awaitable | `torchrec/distributed/dist_data.py:1239-1293` |
| | `KJTListSplitsAwaitable` | 第一次 wait | `torchrec/distributed/embedding_sharding.py:898-944` |
| | `FusedKJTListSplitsAwaitable` | 多模块 splits fuse | `torchrec/distributed/embedding_sharding.py:961-1134` |
| kernel | `GroupedPooledEmbeddingsLookup` | 分组建 kernel | `torchrec/distributed/embedding_lookup.py:622-701` |
| | `_create_embedding_kernel` | kernel 分派 | `torchrec/distributed/embedding_lookup.py:703-809` |
| | `BatchedFusedEmbeddingBag` | TBE + fused optimizer | `torchrec/distributed/batched_embedding_kernel.py:4750-4838` |
| | `EmbeddingFusedOptimizer.step` | 只同步 lr | `torchrec/distributed/batched_embedding_kernel.py:2316-2328` |
| optim | `in_backward_optimizer_filter` | 剔除融合参数 | `torchrec/optim/optimizers.py:19-34` |
| | `KeyedOptimizerWrapper` | 用户侧优化器 | `torchrec/optim/keyed.py:431-463` |
| | `CombinedOptimizer` | 多优化器聚合 | `torchrec/optim/keyed.py:321-429` |
| | `KeyedOptimizer.state_dict` | 参数 key 化 state | `torchrec/optim/keyed.py:168-201` |
| | `FusedOptimizer` / `EmptyFusedOptimizer` | step 是 no-op | `torchrec/optim/fused.py:17-46` |
| pipeline | `TrainPipelineSparseDist.__init__` | stream / 队列 / 线程池 | `torchrec/distributed/train_pipeline/train_pipelines.py:781-898` |
| | `fill_pipeline` | 首次填充 | `torchrec/distributed/train_pipeline/train_pipelines.py:1042-1082` |
| | `progress` | 一个 step | `torchrec/distributed/train_pipeline/train_pipelines.py:1119-1196` |
| | `enqueue_batch` / `dequeue_batch` | 队列操作 | `torchrec/distributed/train_pipeline/train_pipelines.py:1010-1040` |
| | `start/wait_sparse_data_dist` | input_dist 两半 | `torchrec/distributed/train_pipeline/train_pipelines.py:1465-1504` |
| | `copy_batch_to_gpu` | H2D | `torchrec/distributed/train_pipeline/train_pipelines.py:1334-1368` |
| | `_pipeline_model` / `_init_pipelined_modules` | 改写入口 | `torchrec/distributed/train_pipeline/train_pipelines.py:1213-1279` |
| | `TrainPipelineBase.progress` | 两段简化版 | `torchrec/distributed/train_pipeline/train_pipelines.py:502-575` |
| | `sync_embeddings` | 2D 同步 | `torchrec/distributed/train_pipeline/train_pipelines.py:258-289` |
| | `_rewrite_model` | FX trace + forward 替换 | `torchrec/distributed/train_pipeline/utils.py:605-770` |
| | `_start_data_dist` / `_wait_data_dist` | input_dist 调用 | `torchrec/distributed/train_pipeline/utils.py:313-366` |
| | `_fuse_input_dist_splits` | splits fuse | `torchrec/distributed/train_pipeline/utils.py:497-528` |
| | `_wait_for_batch` | stream 同步 + record_stream | `torchrec/distributed/train_pipeline/utils.py:211-247` |
| | `_override_input_dist_forwards` | 替换 KJTAllToAll.forward | `torchrec/distributed/train_pipeline/utils.py:773-803` |
| | `PipelinedForward.__call__` | 消费 awaitable | `torchrec/distributed/train_pipeline/runtime_forwards.py:112-156` |
| | `TrainPipelineContext` | 上下文字段 | `torchrec/distributed/train_pipeline/pipeline_context.py:40-89` |
| checkpoint | `state_dict` + `dcp_save` | 真实用例 | `torchrec/distributed/benchmark/benchmark_model_lifecycle.py:236-249` |

---

## 12. 待验证问题

1. 【待验证】`test_installation.py` 中 `optimizer.zero_grad()` 写在 `backward()` **之后**（`test_installation.py:135-137`），与常规"step 前清零、step 后清零"的顺序不同；需确认这是有意为之（避免稠密梯度累积）还是示例疏漏。
2. 【待验证】`train_dlrm.py` 里用户只把 `non_fused_optimizer` 传给 pipeline（`train_dlrm.py:144-148`），`DMP._optim`（fused 部分）的 `step()` 是 no-op（只同步 lr），需确认 TBE 的 lr 是否会在首个 step 前保持 fbgemm 默认值。
3. 【待验证】`init_data_parallel=False`（延迟初始化）路径下，`_init_parameters` 会被调用两次（`model_parallel.py:541` 与 `616`），需确认在 FSDP/自定义 wrapper 下是否真的幂等。
4. 【待验证】`collective_plan` 只在 rank 0 上跑 `plan()` 并广播 pickle 后的 `ShardingPlan`（`planners.py:922-929`）；超大规模 plan 的序列化开销未在本文量化。
5. 【待验证】`KeyValueL1Booking.POST_PARTITION` 的两次搜索（`planners.py:1078-1128`）在真实 KV 模型上的耗时与失败率影响未验证。
6. 【待验证】`_rewrite_model` 依赖 FX trace，模型含动态控制流时可能 trace 失败或把 sharded module 判为 non-pipelined（`train_pipeline/utils.py:731-741`）；仓库内未见针对"pipeline 覆盖率"的运行时断言。
7. 【待验证】`clear_data_dist_inputs` / `free_features_storage_early` 的显存收益只有日志计数（`utils.py:290-291`、`308-309`），没有量化数据。
8. 【待验证】checkpoint 阶段在两个示例脚本中都没有出现；生产中的保存频率、是否含 optimizer state、是否异步，均需在具体训练框架中确认。
9. 【待验证】`skip_data_parallel_grad_sync` 模式下"之后加载的权重必须各 rank 一致"（`model_parallel.py:425-431`）没有运行时校验，若违反会静默产生不一致模型。
10. 【待验证】`PipelinedForward` 要求"每个 embedding 模块每 forward 只调用一次"（`runtime_forwards.py:125-127`）；共享同一 EBC 实例的多处调用场景在 pipeline 下会直接 `AssertionError`，需确认是否有推荐替代方案（如 `detach()`/`attach()`，`train_pipelines.py:925-973`）。
