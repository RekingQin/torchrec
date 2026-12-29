# torchrec.distributed 骨架：DistributedModelParallel 与核心类型

> 分析基准：仓库根目录 `/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 本文所有结论均来自对当前工作区源码的实际读取（Read/Grep），行号以当前文件为准。
> 标签约定：【源码确认】= 直接读到的代码事实；【设计推断】= 基于代码结构的合理推理；【待验证】= 需运行时/上游确认。
> **本次分析环境无法导入 torchrec**（`import torchrec` 在 `torchrec/distributed/types.py:32` 处因 `ModuleNotFoundError: No module named 'fbgemm_gpu'` 失败），因此全文不含【运行验证】条目，所有结论均为静态代码分析。

---

## 1. 模块定位与设计目标

`torchrec.distributed` 是 TorchRec 的"入口与骨架"层：它不实现具体的分片算法，而是定义**模型如何被切成"可分片模块 + 其余模块"两部分，以及两者如何协同训练**。

【源码确认】`torchrec/distributed/__init__.py:9-34` 的模块 docstring 把这一层的职责概括为：模型并行入口 `DistributedModelParallel`、集合通信封装、各类模块的 sharded 实现与 sharder、以及流水线训练。

核心设计目标可以拆成四条：

1. **最小侵入的模块替换**。用户给出一个普通的 `nn.Module`（可以是 `meta` 设备上的骨架），DMP 递归遍历其 `named_children()`，只把"plan 中出现路径"的模块替换为对应的 `ShardedModule`，其余模块原样保留。【源码确认】`torchrec/distributed/model_parallel.py:705-758`
2. **模型并行与数据并行共存**。被替换的稀疏模块走模型并行（自带通信与 fused optimizer），未被替换的稠密模块走 DDP/FSDP。二者通过 `_sharded_parameter_names()` 划分边界：模型并行参数被 DDP 显式忽略。【源码确认】`torchrec/distributed/model_parallel.py:343-349`、`960-969`
3. **计划（plan）与执行（shard）解耦**。`ShardingPlan` 是纯数据结构（模块路径 → 参数名 → `ParameterSharding`），既可由 planner 自动生成，也可由 `sharding_plan.py` 的生成器手工构造；执行侧只认 plan，不关心来源。【源码确认】`torchrec/distributed/types.py:921-960`、`torchrec/distributed/sharding_plan.py:927-988`
4. **通信与计算重叠**。`ShardedModule.forward` 把 `input_dist`/`compute`/`output_dist` 三段串起来，并返回 `LazyAwaitable`，使"结果第一次被真正使用"时才 `wait()`，从而自动获得通信/计算重叠。【源码确认】`torchrec/distributed/types.py:1373-1386`、`414-498`

一句话总结这一层的边界：**DMP 负责"替换 + 包装 + 状态/优化器聚合"，`ShardedModule` 负责"三段式前向"，`ModuleSharder` 负责"把一种模块变成它的 sharded 版本并向 planner 声明能力"**。具体分片算法（TW/RW/CW/TWRW/Grid）在 `torchrec/distributed/sharding/` 与 `embedding*.py` 中，由其他文档覆盖。

---

## 2. 目录与文件组织

| 文件 / 目录 | 行数 | 职责 | 本文覆盖深度 |
| --- | --- | --- | --- |
| `torchrec/distributed/model_parallel.py` | 2215 | `DistributedModelParallel`、`DefaultDataParallelWrapper`、`HybridEvalDMP`、`DMPCollection` | 全文重点 |
| `torchrec/distributed/types.py` | 1688 | 全部核心抽象：枚举、`Awaitable`/`LazyAwaitable`、plan 数据结构、`ShardingEnv(2D)`、`ShardedModule`、`ModuleSharder` | 全文重点 |
| `torchrec/distributed/shard.py` | 320 | composable 风格的 `shard()` / `shard_modules()` 单点/批量替换 API | 重点 |
| `torchrec/distributed/sharding_plan.py` | 988 | `get_default_sharders()`、各分片类型的 `ParameterShardingGenerator`、`construct_module_sharding_plan()` | 重点 |
| `torchrec/distributed/utils.py` | 1321 | `init_data_parallel_state`、`append_prefix`/`filter_state_dict`/`add_prefix_to_state_dict`、`sharded_model_copy`/`copy_to_device` 等 | 关键工具 |
| `torchrec/distributed/shards_wrapper.py` | 635 | `LocalShardsWrapper`：DTensor 的本地分片包装器（checkpoint 协议） | 概要 |
| `torchrec/distributed/embedding_types.py` | 811 | `EmbeddingComputeKernel`、`GroupedEmbeddingConfig`、`ShardedEmbeddingModule`、`BaseEmbeddingSharder`/`BaseQuantEmbeddingSharder` | sharder 基类部分 |
| `torchrec/distributed/embedding.py` / `embeddingbag.py` | 2043 / 3022 | `ShardedEmbedding(Collection|BagCollection)` 及其 sharder | 仅 sharder 基类与契约 |
| `torchrec/distributed/composable/table_batched_embedding_slice.py` | 106 | `TableBatchedEmbeddingSlice`：TBE 权重切片上的 `nn.Parameter` 视图 | 概要 |
| `torchrec/distributed/model_tracker/` | 4 文件 | `ModelDeltaTracker` / `RawIdTracker` 及配置类型 | 概要 |
| `torchrec/distributed/collective_utils.py` | 275 | 集体控制流：`invoke_on_rank_and_broadcast_result`、`create_on_rank_and_share_result`、`init_collective_validation` | 概要 |
| `torchrec/distributed/comm.py` | 521 | `get_local_size` / `get_local_rank` / `get_topology_domain_multiple` 等拓扑探测 | 概要 |

---

## 3. 核心类型体系（types.py）

### 3.1 枚举与资源模型

| 类型 | 位置 | 取值与语义 |
| --- | --- | --- |
| `ShardingType` | `types.py:142-162` | `DATA_PARALLEL`（全复制）、`TABLE_WISE`（整表放单 rank）、`COLUMN_WISE`（按列切）、`ROW_WISE`（按行切）、`TABLE_ROW_WISE`（节点内行切、跨节点表切）、`TABLE_COLUMN_WISE`、`GRID_SHARD` |
| `EmbeddingEvent` | `types.py:165-176` | 前向 trace 标注：`KJT_SPLITS_DIST` / `KJT_TENSORS_DIST` / `LOOKUP` / `OUTPUT_DIST` / `OUTPUT_DIST_WAIT` |
| `PipelineType` | `types.py:179-189` | `NONE` / `TRAIN_BASE` / `TRAIN_SPARSE_DIST` / `TRAIN_PREFETCH_SPARSE_DIST` |
| `ParameterStorage` | `types.py:192-200` | `HBM`（加速器显存）/ `DDR`（主机内存），planner 的约束维度 |
| `StorageUsageType` | `types.py:203-206` | `BASE_QUANT` / `BASE` / `DEFAULT`，决定 `compute_storage_usage()` 的记账口径 |
| `ComputeDevice` | `types.py:209-219` | `CUDA` / `CPU` / `MTIA` |
| `ComputeKernel` | `types.py:222-224` | 仅 `DEFAULT`，作为 `ModuleSharder.compute_kernels()` 的基类默认返回 |
| `CommOp` | `types.py:355-360` | `POOLED_EMBEDDINGS_ALL_TO_ALL` / `POOLED_EMBEDDINGS_REDUCE_SCATTER` / `SEQUENCE_EMBEDDINGS_ALL_TO_ALL` |
| `ShardingStrategy` | `types.py:1021-1028` | `DEFAULT` / `PER_MODULE` / `FULLY_SHARDED`（DMPCollection 专用） |

【源码确认】真正的 embedding 计算 kernel 枚举不在 `types.py`，而在 `torchrec/distributed/embedding_types.py:90-114` 的 `EmbeddingComputeKernel`：`DENSE`、`FUSED`、`FUSED_UVM`、`FUSED_UVM_CACHING`、`QUANT`、`QUANT_UVM`、`QUANT_UVM_CACHING`、`KEY_VALUE`、`CUSTOMIZED_KERNEL`、`SSD_VIRTUAL_TABLE`、`DRAM_VIRTUAL_TABLE`、`DRAM_SSD_VIRTUAL_TABLE`、`FUSED_TRITON`、`TRITON_UVM`、`UNFUSED_TPU`。注意 `ParameterSharding.compute_kernel` 是 `str`（`types.py:841`），与枚举的 `.value` 比较。

### 3.2 通信量化：`QuantizedCommCodec`

`QuantizedCommCodec`（`types.py:233-295`）是一个"结构性协议"（方法体为 `...`），约定：输入为 FP32 张量，`encode()` 产出 `quantized_dtype` 类型的张量，集合通信后 `decode()` 还原；另需 `calc_quantized_size()`（INT8 等带附加参数的场景）、`create_context()`（跨 encode/decode 传递会话参数）、`padded_size()`（返回 `(padded_dim_sum, padding_size)`）。

`NoOpQuantizedCommCodec`（`types.py:298-340`）是默认实现，`encode/decode` 均为恒等。`QuantizedCommCodecs`（`types.py:343-352`）把前向/反向两个 codec 打包，默认都是 NoOp。注册方式是 `Dict[str, QuantizedCommCodecs]`，key 为 `CommOp` 的字符串值，由 `ShardedModule`/`ModuleSharder` 的 `qcomm_codecs_registry` 持有（`types.py:1333-1335`、`1553-1555`）。

### 3.3 `Awaitable` / `LazyAwaitable`：异步等待机制

这是本层最"魔法"也最关键的机制。

**`Awaitable`**（`types.py:367-384`）：抽象基类，子类实现 `_wait_impl()`；`wait()` 在 `record_function(f"## {cls} wait() ##")` 作用域内调用 `_wait_impl()`，随后依次执行 `self.callbacks`（`List[Callable[[W], W]]`，可由外部追加后处理）。`NoWait`（`types.py:387-393`）是恒等包装。

**`LazyAwaitable`**（`types.py:414-498`）在 `Awaitable` 之上实现"延迟 wait"：

- `_result` 缓存：`LazyAwaitable._wait_async(obj)`（`types.py:446-457`）在 `obj._result is None` 时才真正 `wait()`，并把结果缓存到 `obj._result`；非 `LazyAwaitable` 对象原样返回。
- `__torch_function__`（`types.py:459-481`）：任何 PyTorch 函数收到 `LazyAwaitable` 参数时，先用 `torch.fx.node.map_aggregate` 对 args/kwargs 递归调用 `_wait_async`，再把替换后的值传给原函数。**这意味着模型代码无需显式 `wait()`**，只要结果流入某个 torch 算子就会自动等待。
- `__getattr__`（`types.py:483-498`）：属性访问同样先 wait 再 `getattr`。特殊分支：访问 `_result` 而对象未初始化时抛 `RuntimeError`（提示忘记调用 `super().__init__()`）；`__setstate__` 走 `super().__getattr__` 以支持 pickle。
- 运算符魔法方法在**模块导入时批量安装**（`types.py:571-609`）：遍历 `torch.fx.graph.magic_methods` 安装 `__add__` 等，遍历 `reflectable_magic_methods` 安装 `__radd__` 等；每个实现都先对操作数 `_wait_async` 再调用 `operator` 对应函数。

**`_LazyAwaitableMeta`**（`types.py:396-411`）是 `LazyAwaitable` 的元类，同时继承 `GenericMeta`、`abc.ABCMeta`、`torch.fx._symbolic_trace.ProxyableClassMeta`。其 docstring 明确了两个目的：(1) `ABCMeta` 与 `ProxyableClassMeta` 都是"非平凡元类"，必须显式声明继承顺序；(2) `GenericMeta` 在 Python 3.7+ 已不存在，此处用 `types.py:62-78` 的 `try/except ImportError` 兜底出一个占位 `class GenericMeta(type)`，以兼容旧版本。**没有 `ProxyableClassMeta`，`LazyAwaitable` 无法被 `torch.fx` 符号化追踪**——这是它存在的真正原因。【源码确认】元类声明；【设计推断】fx 可追踪性的动机。

配套类型：

- `LazyNoWait`（`types.py:501-507`）：延迟版恒等。
- `DeviceToHostTensorAwaitable`（`types.py:510-525`）：构造时发起 `to("cpu", non_blocking=True)` 并记录 CUDA event，`_wait_impl` 中 `event.synchronize()`。
- `LazyGetItemMixin` + `GetItemLazyAwaitable`（`types.py:533-568`）：对"类字典"输出（`KeyedTensor` 等）实现惰性 `__getitem__`——取一个 key 不触发 wait，而是返回新的 awaitable，等真正取值时再 wait 父对象。docstring 明确要求 **mixin 必须写在 `LazyAwaitable` 之前**，以让 MRO 选中它的 `__getitem__`。
- `DPLookupAwaitable`（`embedding_types.py:455-466`）：把 data-parallel lookup 推迟到 `_wait_impl` 中才真正发起。

【设计推断】这套机制是 TorchRec "自动通信/计算重叠"的核心：前向返回的 `LazyAwaitable` 把 `output_dist` 的集合通信挂起，直到下游算子第一次消费它。docstring 自己也承认局限（`types.py:434-437`）：当一个函数同时有两个以上 `LazyAwaitable` 参数时，无法保证完美的重叠（第一个可能很快 wait 完，第二个仍需长时间等待）。

### 3.4 分片计划数据结构

```
ShardingPlan.plan : Dict[module_path, ModuleShardingPlan]
                                   └─ EmbeddingModuleShardingPlan = Dict[param_name, ParameterSharding]
```

- `ModuleShardingPlan`（`types.py:612-614`）：仅声明 `_serialize()`。
- `ParameterSharding`（`types.py:808-852`）：`@dataclass`，字段 `sharding_type: str`、`compute_kernel: str`（必填），可选 `ranks`、`sharding_spec`、`cache_params`、`enforce_hbm`、`stochastic_rounding`、`bounds_check_mode`、`output_dtype`、`key_value_params`、`bag_size_hints`、`num_twrw_groups`、`quantized_weight_dtype`。docstring 明确了 `ranks` 的语义差异（`types.py:830-837`）：TW 是放置 rank；CW 是各列分片所在 rank；TWRW 是首个 rank（`num_twrw_groups > 1` 时每个 row block 一个 rank，与 `sharding_spec.shards` 位置对应）；RW/DP 的 `ranks` 未使用。
- `EmbeddingModuleShardingPlan`（`types.py:855-918`）：继承 `ModuleShardingPlan` 与 `Dict[str, ParameterSharding]`；`__str__` 用 `_tabulate`（`types.py:105-139`）打印参数表与分片表；`_serialize()` 输出可 JSON 化的 dict（含 `num_twrw_groups` 与逐 shard 的 `shard_offsets/shard_sizes/placement`）。
- `ShardingPlan`（`types.py:921-960`）：`get_plan_for_module(module_path)` 只是 `self.plan.get(module_path, None)`——**DMP 的递归替换完全由"路径是否命中 plan"驱动**。

缓存与 KV 参数：

- `CacheParams`（`types.py:655-716`）：`algorithm`、`load_factor`、`reserved_memory`、`precision`、`prefetch_pipeline`、`stats`（`CacheStatistics`）、`multipass_prefetch_config`；自定义 `__hash__`，并提供 `stable_fingerprint()`（`types.py:684-704`）用于持久化 planner 缓存 key——docstring 要求指纹必须包含影响 `expected_miss_rate` 的全部输入，且不得包含进程内对象标识。
- `KeyValueParams`（`types.py:719-805`）：SSD/PS 后端参数（rocksdb 目录与分片、L2/L1 cache 大小、异步更新、bulk init、`kvzch_tbe_config`、`ps_hosts` 等），同样自定义 `__hash__`。
- `CacheStatistics`（`types.py:617-652`）：抽象 `expected_lookups` / `expected_miss_rate(clf)` / `cacheability`，基类 `stable_fingerprint()` 直接抛 `RuntimeError`，强制子类覆写。

### 3.5 `ShardingEnv` 与 `ShardingEnv2D`

**`ShardingEnv`**（`types.py:974-1018`）是对 `torch.distributed.ProcessGroup` 的抽象，目的是让 DMP 在推理场景（无 PG）也能用：

| 成员 | 说明 |
| --- | --- |
| `world_size` / `rank` | 逻辑规模与本进程序号 |
| `process_group: Optional[dist.ProcessGroup]` | `None` 表示本地/单机推理 |
| `device_mesh: Optional[DeviceMesh]` | `__init__` 中若 `pg` 非空则 `init_device_mesh(device_type=_get_object_coll_device(pg), mesh_shape=(dist.get_world_size(pg),))`（`types.py:990-997`）——**这是一个构造期集体操作** |
| `output_dtensor: bool` | 是否在 state_dict 中输出 DTensor，默认 `False` |
| `from_process_group(pg)` | 训练常用：`cls(dist.get_world_size(pg), dist.get_rank(pg), pg)` |
| `from_local(world_size, rank)` | 单机推理常用：`pg=None` |

**`ShardingEnv2D`**（`types.py:1202-1281`）用于 2D 并行（DMPCollection），是 TorchRec 判断"是否处于 2D 环境"的唯一真相源：

- 构造参数 `sharding_pg` / `replica_pg` / `global_pg` / `device_mesh`（断言 `device_mesh.ndim == 2`，`types.py:1233`）/ `node_group_size` / `use_inter_host_allreduce` / `sharding_strategy`。
- **`world_size` 与 `rank` 相对 `sharding_pg`**，而 `global_world_size` / `global_rank` 相对 `global_pg`；`process_group` 属性**故意指向 `global_pg`** 以保持与 `ShardingEnv` 的 API 一致（docstring 指出 DDPWrapper 需要全局 PG）。【源码确认】`types.py:1208-1241`
- `output_dtensor` 恒为 `True`（`types.py:1247`）。
- `num_sharding_groups()` = `global_world_size // world_size`，即模型并行被复制的份数（`types.py:1251-1255`）。
- `remap_rank(rank, sharding_type)`（`types.py:1257-1281`）：仅对 `COLUMN_WISE`/`TABLE_WISE`/`GRID_SHARD` 做重映射——`use_inter_host_allreduce` 时 `rank % world_size`，否则 `rank // num_sharding_groups()`；其他分片类型抛 `ValueError`。

辅助类型：`NullShardedModuleContext`（`types.py:966-971`，`__setattr__` 直接抛 `NotImplementedError`，强制不可变）、`NullShardingContext`（`types.py:1284-1286`）。

### 3.6 `ShardedModule` 抽象

`ShardedModule(abc.ABC, nn.Module, Generic[CompIn, DistOut, Out, ShrdCtx], ModuleNoCopyMixin)`（`types.py:1295-1450`）是所有模型并行模块的统一接口。四个泛型参数分别是：**计算输入**（`input_dist` 之后）、**计算输出**（`output_dist` 之前）、**最终输出**、**分片上下文**（bound 到 `Multistreamable`）。

| 成员 | 位置 | 语义 |
| --- | --- | --- |
| `_FORCE_STATE_DICT_LOAD = True` | `types.py:1313` | 类属性，DMP 的 `_load_state_dict` 据此把加载委托给模块自身的 `load_state_dict` |
| `__init__(qcomm_codecs_registry)` | `types.py:1315-1327` | 抽象方法；保存 registry，并初始化 `self.is_pipelined = False`（train_pipeline 的 `rewrite_model` 会翻转它） |
| `create_context() -> ShrdCtx` | `types.py:1329-1331` | 每次前向创建一份上下文 |
| `input_dist(ctx, *input, **kwargs) -> Awaitable[Awaitable[CompIn]]` | `types.py:1337-1344` | 数据并行 → 模型并行；**双层 awaitable**（外层 splits 通信、内层 tensors 通信） |
| `compute(ctx, dist_input) -> DistOut` | `types.py:1346-1348` | 纯本地计算（lookup） |
| `output_dist(ctx, output) -> LazyAwaitable[Out]` | `types.py:1350-1352` | 模型并行 → 数据并行 |
| `prefetch(dist_input, forward_stream, ctx)` | `types.py:1354-1360` | 默认 `None`（无操作） |
| `compute_and_output_dist(ctx, input)` | `types.py:1362-1371` | 默认 `compute` 后 `output_dist`；docstring 说明多路 output dist 时应覆写以尽早发起通信 |
| `forward(*input, **kwargs)` | `types.py:1373-1386` | `ctx = create_context(); dist_input = input_dist(...).wait().wait(); return compute_and_output_dist(ctx, dist_input)` |
| `update(ctx, dist_input)` / `write_dist` / `write` | `types.py:1388-1420` | 写路径（`enable_embedding_update`）；未实现的模块抛 `NotImplementedError` |
| `sharded_parameter_names(prefix)` | `types.py:1422-1424` | 默认 `for key, _ in self.named_parameters(prefix): yield key` |
| `preprocess_input(args, kwargs)` | `types.py:1426-1437` | 前向入参预处理钩子（如 FP-EBC 变换输入） |
| `unsharded_module_type -> Type[nn.Module]` | `types.py:1439-1450` | 抽象属性，**为动态重分片（reshard）而设**：DMP 按"未分片模块类型"索引 sharder |
| `copy(device)` | 继承 `ModuleNoCopyMixin`（`torchrec/types.py:41-48`） | **返回 `self`**，即 DMP.copy 时 sharded 模块不被复制 |

【源码确认】`ShardedModule` 混入 `ModuleNoCopyMixin`，这是 `DMP.copy()` 能"只复制稠密部分、保留 sharded 模块引用"的关键（见 4.8）。

### 3.7 `ModuleSharder` 抽象

`ModuleSharder(abc.ABC, Generic[M])`（`types.py:1504-1592`）是"一种模块 → 其 sharded 版本"的工厂，同时是 planner 的能力声明接口：

| 成员 | 位置 | 默认实现 / 语义 |
| --- | --- | --- |
| `shard(module, params, env, device, module_fqn)` | `types.py:1521-1547` | **抽象**（`@abc.abstractclassmethod`）。docstring 注明"默认实现是数据并行复制"，但实际由子类实现；按 `ParameterSharding` 在指定位置分配参数 |
| `module_type -> Type[M]` | `types.py:1549-1551` | **抽象属性**，DMP 用它建 `_sharder_map: Dict[Type[nn.Module], ModuleSharder]` |
| `qcomm_codecs_registry` | `types.py:1553-1555` | 构造时传入 |
| `shardable_parameters(module) -> Dict[str, nn.Parameter]` | `types.py:1557-1561` | 默认 `dict(module.named_parameters())` |
| `sharding_types(compute_device_type) -> List[str]` | `types.py:1563-1567` | 默认仅 `[DATA_PARALLEL]` |
| `compute_kernels(sharding_type, compute_device_type) -> List[str]` | `types.py:1569-1576` | 默认 `[ComputeKernel.DEFAULT.value]` |
| `storage_usage(tensor, compute_device_type, compute_kernel) -> Dict[str, int]` | `types.py:1578-1592` | 断言 device ∈ {cuda,cpu,mtia}，映射到 `ParameterStorage` |

注意：`sharded_module_type` **不在基类中**，但 `DMPCollection._shard_modules_impl` 与 `__init__` 会访问它（`model_parallel.py:1424`、`1556-1567` 依赖 `ctx.sharded_module`）。它在具体 sharder 上定义，例如 `embedding.py:2041-2043`、`embeddingbag.py:2640-2642`。【源码确认】这是"事实上的可选扩展点"，基类未声明。

### 3.8 存储估算

`get_tensor_size_bytes(t)`（`types.py:1453-1466`）对 `UInt4Tensor`/`UInt2Tensor`（`torchrec/tensor_types.py`）按 2/4 bit 折算。`compute_storage_usage(tensor, compute_device_type, compute_kernel, storage_usage_type)`（`types.py:1469-1501`）是 `BaseEmbeddingSharder` / `BaseQuantEmbeddingSharder` 的公共实现：

- `BASE_QUANT`：额外加 `tensor.shape[0] * 4`（量化 scale/offset），`quant_uvm*` 记 DDR，mtia 记 DDR。
- `BASE`：`fused_uvm` / `fused_uvm_caching` / `triton_uvm` 记 DDR，mtia 记 HBM。
- 其他（`DEFAULT`）：cuda→HBM、cpu→DDR、mtia→HBM。

【设计推断】planner 用它把"某个 sharding option 的显存代价"统一折算成 HBM/DDR 两个维度，从而与 `Topology` 的容量约束比较。

### 3.9 `DMPCollectionConfig` / `DMPCollectionContext`

`DMPCollectionConfig`（`types.py:1031-1129`）为 DMPCollection 的**子模块**提供独立配置：`module`（模块类型）、`plan`、`sharding_group_size`、`node_group_size`、`use_inter_host_allreduce`、`sharding_strategy`、`device_mesh_backend_override`、`reuse_process_groups`（默认 `False`）、`excluded_from_sync`（默认 `False`）。构造期两条校验：

- `module` 若已是 `ShardedModule` 实例 → `ValueError`（`types.py:1091-1094`）。
- `excluded_from_sync=True` 且 `sharding_strategy == FULLY_SHARDED` → `ValueError`（`types.py:1095-1102`），因为 FULLY_SHARDED 每 batch 都会跨副本平均权重。

`DMPCollectionContext`（`types.py:1133-1199`）继承它并追加**运行期状态**：`device_mesh`、`sharding_pg`、`replica_pg`、`modules_to_sync`、`sharded_module`、`weights_by_dtype`、`optimizer_tensors_by_dtype`、`hash_zch_modules`。即"配置 + 运行时缓存"合一。

---

## 4. `DistributedModelParallel` 深入剖析

`class DistributedModelParallel(nn.Module, FusedOptimizerModule)`（`model_parallel.py:403`）。

### 4.1 构造流程

`__init__`（`model_parallel.py:448-568`）签名：

```python
def __init__(self, module, env=None, device=None, plan=None, sharders=None,
             init_data_parallel=True, init_parameters=True,
             data_parallel_wrapper=None, model_tracker_configs=None,
             skip_data_parallel_grad_sync=False) -> None
```

【源码确认】docstring 第 424 行仍写 `model_tracker_config (Optional[DeltaTrackerConfig])`，而实际参数是 `model_tracker_configs: Optional[ModelTrackerConfigs]`（`model_parallel.py:458`）——**docstring 已过时**。

逐步流程：

1. **参数校验**（`464-479`）：`skip_data_parallel_grad_sync=True` 时，要求 `data_parallel_wrapper.supports_forward_only`（否则 `ValueError`），且要求 `init_data_parallel=True`（用于设备放置）。
2. **env 缺省**（`483-487`）：`env is None` → 取 `dist.GroupMember.WORLD`（断言非 None）→ `ShardingEnv.from_process_group(pg)`。
3. **集体校验协商**（`489-496`）：仅当 `pg is WORLD` 或 `pg.size() == dist.get_world_size()` 时调用 `init_collective_validation(pg)`。注释说明：子组（如 DMPCollection 的 sharding_pg/replica_pg）**不能**在构造期发集体操作，否则不同 PG/不同顺序创建 DMP 会死锁。`init_collective_validation`（`collective_utils.py:243-271`）用 `invoke_on_rank_and_broadcast_result` 让 rank 0 读 JK（`pytorch/torchrec:enable_collective_validation`）并广播；`TORCHREC_VALIDATE_COLLECTIVES=0/1` 时各 rank 自行取值、不发集体操作；模块级 `_INITIALIZED` 保证只跑一次。
4. **device 缺省**（`498-500`）：默认 `torch.device("cpu")`。
5. **sharders 缺省**（`502-508`）：`get_default_sharders()`（`sharding_plan.py:49-67`，共 10 个：EBC / FP-EBC / EC / PEC-EC / Fused-EBC / Quant-EBC / Quant-EC / MC-EBC / MC-EC / Quant-MC-EC），并建 `_sharder_map: Dict[Type[nn.Module], ModuleSharder]`。
6. **data_parallel_wrapper 缺省**（`510-512`）：`DefaultDataParallelWrapper()`。
7. **plan 缺省**（`514-528`）：构造 `EmbeddingShardingPlanner(topology=Topology(local_world_size=get_local_size(env.world_size), world_size=env.world_size, compute_device=device.type, pod_size=get_topology_domain_multiple()))`；有 PG 走 `planner.collective_plan(module, sharders, pg)`（rank 0 规划后广播，`planner/planners.py:895-929`），无 PG 走 `planner.plan(module, sharders)`。
8. **分片**（`529-530`）：初始化 `_writable_sharded_modules`，然后 `self._dmp_wrapped_module = self._init_dmp(module)`。
9. **forward-only 与 DDP 冲突检查**（`531-537`）：`skip_data_parallel_grad_sync=True` 且分片后树中存在 DDP 实例 → `RuntimeError`。
10. **fused optimizer 聚合**（`538`）：`self._optim = self._init_optim(self._dmp_wrapped_module)`。
11. **参数初始化**（`540-541`）：`init_parameters` 时 `self._init_parameters(self.module)`。
12. **数据并行**（`543-555`）：普通模式调 `self.init_data_parallel()`；forward-only 模式（且 device 非 meta）调 `self._data_parallel_wrapper.wrap_forward_only(self, env, device)`，并再次确认没有产生 DDP 模块。
13. **model tracker**（`557-568`）：`self.model_trackers = {}`；仅当 `model_tracker_configs.raw_id_tracker_config` 非空时注册 `Trackers.RAW_ID_TRACKER`。**delta tracker 不在构造期创建**，必须显式调用 `init_torchrec_delta_tracker()`（`783-794`）。

```mermaid
flowchart TD
    A["DMP.__init__(module, env, device, plan, sharders, ...)"] --> B{"skip_data_parallel_grad_sync?"}
    B -- 是 --> B1["校验 wrapper.supports_forward_only<br/>且 init_data_parallel=True"]
    B -- 否 --> C
    B1 --> C{"env is None?"}
    C -- 是 --> C1["ShardingEnv.from_process_group(WORLD)"]
    C -- 否 --> D
    C1 --> D{"pg 是 WORLD 或 pg.size()==world_size?"}
    D -- 是 --> D1["init_collective_validation(pg)<br/>rank0 读 JK 并广播"]
    D -- 否 --> E
    D1 --> E["device 缺省 cpu<br/>sharders 缺省 get_default_sharders()<br/>建 _sharder_map"]
    E --> F{"plan is None?"}
    F -- 是 --> F1["EmbeddingShardingPlanner(Topology)<br/>collective_plan / plan"]
    F -- 否 --> G
    F1 --> G["_init_dmp(module)"]
    G --> G1["_shard_modules_impl 递归替换<br/>+ _populate_updatable_modules 装饰器"]
    G1 --> H["_init_optim -> CombinedOptimizer"]
    H --> I{"init_parameters?"}
    I -- 是 --> I1["_init_parameters: meta 参数/buffer 物化 + reset_parameters"]
    I -- 否 --> J
    I1 --> J{"init_data_parallel?"}
    J -- 是, 普通模式 --> J1["init_data_parallel() -> wrapper.wrap() -> DDP"]
    J -- 是, forward-only --> J2["wrapper.wrap_forward_only()<br/>仅放置 + 广播，无 reducer"]
    J -- 否 --> K
    J1 --> K["model_trackers = {}<br/>可选注册 RawIdTracker"]
    J2 --> K
```

### 4.2 `_init_dmp` → `_shard_modules_impl`：递归替换

`_init_dmp`（`model_parallel.py:640-642`）只是创建 `module_id_cache: Dict[int, ShardedModule]` 并调用 `_shard_modules_impl`。

`_shard_modules_impl`（`model_parallel.py:705-758`），被 `@_populate_updatable_modules` 装饰，逻辑分四支：

1. **已是 ShardedModule** → 直接返回（`713-714`），支持"预分片模块"传入。
2. **命中 `module_id_cache`**（`717-731`）→ 返回缓存的 sharded 模块，并 `logger.error` 记录。注释解释：同一个稀疏模块被模型多处引用时会有多个 FQN，去重发生在 sharded 模块层面。
3. **该路径在 plan 中有分片计划**（`734-748`）→ 若 `skip_data_parallel_grad_sync` 则先 `mark_data_parallel_skip_grad_sync(module)`；然后 `self._sharder_map[type(module)].shard(module, module_sharding_plan, self._env, self.device, path)`，把结果写入 cache 并**直接返回（不再递归其子模块）**。
4. **否则递归**（`750-757`）：`for name, child in module.named_children(): child = self._shard_modules_impl(child, path + "." + name if path else name, module_id_cache); setattr(module, name, child)`。

关键点：

- **替换是"父模块 `setattr`"式的原地替换**，模型结构保持不变（`756`）。
- **只有 plan 中出现的路径才会被替换**——这正是"为什么 DMP 只替换可分片模块"的机制答案：plan 的 key 集合就是可分片模块的全集，而 plan 由 planner 依据 `sharders` 的 `shardable_parameters()` 生成。
- `_sharder_map` 以 `type(module)` 精确匹配（`738`），因此**子类不会被父类 sharder 接管**；plan 命中但类型无 sharder 会直接 `KeyError`。
- 装饰器 `_populate_updatable_modules`（`model_parallel.py:106-137`）：在返回前，若结果是 `ShardedEmbeddingCollection` 且 `enable_embedding_update=True`，追加到 `self._writable_sharded_modules`。`DMP.write()`（`857-867`）遍历该列表，若为空则 `RuntimeError`。【源码确认】该装饰器的去重判断是 `module_id = id(result); if module_id_cache and module_id in module_id_cache: return result`（`125-128`），而 `_shard_modules_impl` 写入 cache 时用的 key 是**未分片模块**的 `id(module)`（`717`、`746-747`）——两者 key 空间不同，因此这层去重实际很难命中，更像是防御性代码（见第 13 节）。

### 4.3 `_init_optim` / `_fused_optim_impl`：fused optimizer 收集

`_init_optim`（`model_parallel.py:666-671`）返回 `CombinedOptimizer(self._fused_optim_impl(module, [], module_id_cache={}))`。

`_fused_optim_impl`（`model_parallel.py:673-703`）：

- 若 `isinstance(module, FusedOptimizerModule)` → 用 `module_id_cache`（`Dict[int, KeyedOptimizer]`）按 `id(module)` 去重，命中则 `logger.error` 并跳过（注释指出重复收集会造成 `CombinedOptimizer` 中优化器状态重复、save/load 不对称）；否则记录并 `fused_optims.append((path, module.fused_optimizer))`，**然后立即 return，不再深入其子树**。
- 否则递归 `named_children()`，路径用 `path + "." + name if path else name` 拼接。

`FusedOptimizerModule`（`torchrec/optim/fused.py:49-56`）只有一个抽象属性 `fused_optimizer -> KeyedOptimizer`；`FusedOptimizer`（`fused.py:17-31`）的 `step()` 是 no-op（权重更新发生在 backward 中），`EmptyFusedOptimizer`（`fused.py:34-46`）用于"本 rank 无分片"的占位。

`CombinedOptimizer`（`torchrec/optim/keyed.py:321-429`）把 `List[Union[KeyedOptimizer, Tuple[str, KeyedOptimizer]]]` 合并：`params`/`state`/`param_groups` 都是聚合视图，`step()`/`zero_grad()` 逐个转发；构造期若出现重复 param key 抛 `ValueError`（`keyed.py:351-355`）；`defaults["_save_param_groups"]` 要求所有子优化器一致（`keyed.py:340-349`）。

**为什么用 `FusedOptimizerModule` 收集而不是遍历参数？**【设计推断】fused optimizer 的状态并不在 `nn.Parameter` 上，而是绑定在 TBE kernel 内部（权重在 backward 中原地更新）。因此只能通过"模块自报 `fused_optimizer`"的协议收集；同时递归在第一个 `FusedOptimizerModule` 处停止，避免把内部 kernel 的优化器重复计入（EBC 自己已经用 `CombinedOptimizer` 聚合过其下所有 TBE 的优化器，见 `embeddingbag.py:919-932`）。

### 4.4 数据并行包装

**`DataParallelWrapper`**（`model_parallel.py:140-180`）：抽象 `wrap(dmp, env, device)`；另提供 `wrap_forward_only()`（默认抛 `NotImplementedError`）与 `supports_forward_only` 属性。后者的实现很特别（`145-160`）：沿 `type(self).__mro__` 向上扫描直到 `DataParallelWrapper`，若先遇到类字典里定义了 `wrap_forward_only` 则返回 `True`，若先遇到定义了 `wrap` 则返回 `False`——即"覆写了 `wrap()` 的子类必须同时提供兼容的 `wrap_forward_only()`"。

**`DefaultDataParallelWrapper`**（`model_parallel.py:183-349`）：

- 构造参数（`210-224`）：`bucket_cap_mb=25`、`static_graph=True`、`find_unused_parameters=False`、`allreduce_comm_precision=None`、`params_to_ignore=None`、`ddp_kwargs=None`。
- `wrap()`（`329-349`）：若 `_skip_data_parallel_grad_sync` 抛 `RuntimeError`；若已是 DDP/FSDP 直接返回；否则计算 `sharded_parameter_names` ∪ `_additional_params_to_ignore`，调用 `_ddp_wrap`。
- `_ddp_wrap()`（`297-327`）：`pg is None` → `RuntimeError("Can only init DDP for ProcessGroup-based ShardingEnv")`；**若所有参数都被忽略则直接返回（不创建 DDP）**；否则 `DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(...)` 后构造 DDP（`gradient_as_bucket_view=True`、`broadcast_buffers=False`、`static_graph`、`find_unused_parameters`、`bucket_cap_mb`、透传 `ddp_kwargs`），赋给 `dmp._dmp_wrapped_module`，最后注册 allreduce hook。
- `_select_allreduce_comm_hook()`（`226-272`）：`fp16`/`bf16` 用 torch 自带 `ddp_default_hooks`；`fp16_stream`/`bf16_stream` 用 `torchrec.distributed.ddp_comm_hooks` 的流式压缩 hook，且**要求 CUDA 设备**，否则 warning 并回退 FP32；其他值（含 `None`）返回 `None`（不注册）。
- `wrap_forward_only()`（`188-208`）：`dmp._dmp_wrapped_module.to(device)`；`pg is None` 或已包装 DDP/FSDP 则返回；否则用 `init_data_parallel_state(module, pg, params_to_ignore=..., broadcast_buffers=False)` 做**无 reducer 的启动期同步**。

`init_data_parallel_state`（`utils.py:70-94`）"镜像 DDP `__init__` 的启动同步但不建 reducer"：先 `_verify_param_shape_across_processes`，再 `_sync_module_states(..., src=0, broadcast_bucket_size=250MB, broadcast_buffers=...)`。

**`init_data_parallel()`**（`model_parallel.py:603-618`）：`skip_data_parallel_grad_sync` 时抛 `RuntimeError`；`self._ddp_wrapped` 为真时幂等返回；否则（若 `init_parameters`）先 `_init_parameters(self._dmp_wrapped_module)` 物化 meta 张量，再 `self._data_parallel_wrapper.wrap(self, self._env, self.device)`，置 `_ddp_wrapped = True`。

辅助函数：`get_unwrapped_module`（`352-367`，循环剥离 DMP/FSDP/DDP）、`get_module`（`370-379`，只剥 DMP，保留 DDP/FSDP 的覆写）、`find_ddp_modules`（`382-400`，带 `visited_module_ids` 去重并额外遍历 `_lookups` 隐藏引用）。

### 4.5 `init_parameters`

`_init_parameters`（`model_parallel.py:760-781`）对 `module.apply(init_parameters)`：把 `meta` 设备上的 `_parameters` 用 `torch.empty_like(param, device=self.device)` 物化（保留 `requires_grad`），`_buffers` 用 `torch.zeros_like`；只要该模块至少有一个 meta 参数且有 `reset_parameters`，就调用它。

【设计推断】这使得"先在 meta 上搭骨架 → DMP 分片 → 再统一初始化"成为可能（docstring 示例 `model_parallel.py:433-445`）；也可设 `init_parameters=False` 后自行 `m.apply(init_weights)`。

### 4.6 `forward`

`forward`（`model_parallel.py:590-601`）极简：先对 `self.model_trackers.values()` 逐个 `tracker.step()`（推进 batch 计数器，使后续 ID 追踪/增量提取能按 batch 边界组织），再 `return self._dmp_wrapped_module(*args, **kwargs)`。**DMP 自身不做任何通信编排**——通信全在 `ShardedModule` 内部与 train_pipeline 中。

### 4.7 状态字典与参数视图

**`state_dict`**（`model_parallel.py:830-845`）：

```python
state_dict = get_module(self).state_dict(destination=..., prefix=prefix, keep_vars=keep_vars)
consume_prefix_in_state_dict_if_present(state_dict, prefix + _DDP_STATE_DICT_PREFIX)  # "module."
add_prefix_to_state_dict(state_dict, prefix)
```

`get_module` 只剥 DMP 不剥 DDP，因此 DDP 产生的 `module.` 前缀需要被 `consume_prefix_in_state_dict_if_present` 去掉（`_DDP_STATE_DICT_PREFIX = "module."`，`model_parallel.py:93`），随后 `add_prefix_to_state_dict` 把调用方 prefix 加回（`utils.py:418-438`，同时处理 `_metadata`）。

**与 `ShardedTensor`/`DTensor` 的关系**：`ShardedModule` 的 state_dict 值不是普通张量。`ShardedEmbeddingBagCollection._initialize_torch_state`（`embeddingbag.py:1350-1783`，其中 `post_state_dict_hook` 定义在 `1653-1763`、hook 注册在 `1775-1781`）在构造期：

- 为每张表注册 `self.embedding_bags[table_name].weight = <TBE slice>`（`TableBatchedEmbeddingSlice`，`embeddingbag.py:1438-1445`）；本 rank 无分片时注册 `nn.Parameter(torch.empty(0))` 并挂 `EmptyFusedOptimizer`（`1447-1464`）。
- `self._output_dtensor`（= `env.output_dtensor`）为真时，用 `DTensor.from_local(local_tensor=LocalShardsWrapper(...), device_mesh=env.device_mesh, placements=..., shape/stride=..., run_check=False)` 构造 DTensor（`1466-1510`）；否则用 `ShardedTensor._init_from_local_shards_and_global_metadata(...)`（`1619-1634`），PG 在 2D 下取 `env.sharding_pg`、否则 `env.process_group`。
- 注册 `post_state_dict_hook`（`embeddingbag.py:1653-1671`）把 `embedding_bags.{table}.weight` 键替换为上述 ShardedTensor/DTensor；对 KV 后端表再额外填充有效快照。

因此 **DMP 的 `state_dict()` 会自动把稀疏权重暴露为 `ShardedTensor`（或 2D 下的 `DTensor`）**，checkpoint 工具据此做分布式读写。

**`load_state_dict` / `_load_state_dict`**（`model_parallel.py:849-901`）：

- `load_state_dict(state_dict, prefix="", strict=True)` → `self._load_state_dict(self, state_dict, prefix, strict)`。
- `_load_state_dict` 先 `get_module(module)`；若结果是 DDP，则 `consume_prefix_in_state_dict_if_present(state_dict, prefix)` 后 `add_prefix_to_state_dict(state_dict, prefix + "module.")`（即**加载时反向补回 DDP 前缀**）。
- 若 `getattr(module, "_FORCE_STATE_DICT_LOAD", False)`（`ShardedModule` 为 `True`）→ 直接 `module.load_state_dict(state_dict, strict=strict)`；否则 `module._load_from_state_dict(state_dict, prefix, {}, strict, missing_keys, unexpected_keys, [])`，并对每个 child 递归 `self._load_state_dict(child, filter_state_dict(state_dict, prefix + name), "", strict)`。
- 最终返回 `_IncompatibleKeys(missing_keys, unexpected_keys)`。

`filter_state_dict`（`utils.py:395-415`）按 `name + "."` 前缀过滤并剥掉该前缀。

**`named_parameters` / `_named_parameters`**（`model_parallel.py:903-941`）：`_named_parameters` 默认 `strip_ddp=True` → 先 `get_unwrapped_module`；若为 `ShardedModule` → `yield from module.named_parameters(prefix, recurse)`（交给 sharded 模块自定义）；否则 `module.named_parameters(prefix, recurse=False)` + 递归子模块。`named_parameters` 再用 `memo` 集合按 `param` 对象去重（`remove_duplicate` 控制是否记录）。`bare_named_parameters`（`943-958`）是"总是去重"的变体。

**`_sharded_parameter_names`**（`model_parallel.py:960-969`，静态方法）：`ShardedModule` → `module.sharded_parameter_names(prefix)`；否则递归 `named_children()`。这是 DDP 忽略列表的来源。注意 `ShardedEmbeddingBag` 在 `sharding_type == DATA_PARALLEL` 时**不产出任何名字**（`embeddingbag.py:2829-2834`），即 DP 分片的表仍由 DDP 同步。

**`named_buffers` / `_named_buffers`**（`971-994`）与 parameters 同构。

**`sparse_grad_parameter_names`**（`804-827`）：遍历未包装模块，对 `nn.Embedding` / `nn.EmbeddingBag` 且 `module.sparse=True` 收集 `prefix + "weight"`；`ShardedModule` 子树直接跳过。

其他：`fused_optimizer` 属性（`996-998`）返回 `self._optim`；`plan` 属性（`1000-1002`）；`_reset_parameters`（`1004-1009`）对所有模块调 `reset_parameters()`。

### 4.8 `copy()`

`copy(device)`（`model_parallel.py:620-638`）：

```python
with sharded_model_copy(device=None):
    copy_dmp = copy.deepcopy(self)
copy_dmp_wrapped_module = copy_to_device(self._dmp_wrapped_module, self.device, device)
copy_dmp._dmp_wrapped_module = copy_dmp_wrapped_module
return copy_dmp
```

`sharded_model_copy`（`utils.py:488-547`）是上下文管理器，在 `__enter__` 中**猴补** `torch.Tensor.__deepcopy__` / `nn.Parameter.__deepcopy__`；`device=None` 时二者都是 `_no_copy`（原样返回），并把 `ProcessGroupNCCL`/`ProcessGroupGloo`/`Work`/`Stream` 的 `__deepcopy__` 也设为 `_no_copy`；`__exit__` 全部还原（PG/Work/Stream 置 `None`）。即"深拷贝 DMP 外壳但不复制张量与通信句柄"。

`copy_to_device`（`utils.py:550-594`）：先 `sharded_model_copy(device=None)` 下 deepcopy，再对 `CopyMixIn` 子模块调用其自定义 `copy(to_device)`；对普通模块只搬 `current_device` 上匹配的张量（`_copy_if_device_match`），并对不含 `CopyMixIn` 的子树用 `child._apply(...)` 批量搬。

【设计推断】因为 `ShardedModule` 混入 `ModuleNoCopyMixin`（`copy()` 返回 `self`），sharded 模块在 copy 中保持引用不变，只复制稠密部分——这与 docstring "some modules needs to use the original references (like `ShardedModule` for inference)" 一致。

### 4.9 `reshard()`

`reshard(changed_shard_to_params, sharded_module_fqn=None) -> float`（`model_parallel.py:1011-1123`）：

- **未指定 fqn**（`1070-1087`）：BFS 遍历 `self.module` 的 `named_children()`，找到第一个 `ShardedModule`，用其 `unsharded_module_type` 从 `_sharder_map` 取 sharder，若 `hasattr(sharder, "reshard")` 则选中并 break。
- **指定 fqn**（`1088-1103`）：按 `.` 逐段 `getattr`；断言是 `ShardedModule`、sharder 存在且实现了 `reshard`。
- 之后（`1105-1123`）：`data_volume, delta_plan = changed_shard_to_params[sharded_module_fqn]`；`sharded_module = sharder.reshard(sharded_module, delta_plan, self._env, self.device)`；重建优化器 `self._optim = self._init_optim(self._dmp_wrapped_module.module)`（注释：必须用 `.module` 保持 FQN 一致）；更新 `self._plan.plan[sharded_module_fqn] = sharded_module.module_sharding_plan`；返回 `data_volume`。

`changed_shard_to_params` 的类型是 `Dict[str, Tuple[float, EmbeddingModuleShardingPlan]]`，由 `torchrec/distributed/sharding/dynamic_sharding.py` 的 `output_sharding_plans_delta`（`859-880`）/ `output_sharding_plan_delta_single`（`826-856`）产生：只保留 `v.ranks != old_plan[k].ranks` 的表，并按 `shard_sizes[0]*shard_sizes[1]*4/(1024*1024)` 估算搬迁数据量（假设 float32）。

具体 sharder 侧：`EmbeddingBagCollectionSharder.reshard`（`embeddingbag.py:2610-2635`）在 delta 非空时调用 `sharded_module.update_shards(...)`；`ShardedEmbeddingBagCollection.update_shards`（`embeddingbag.py:2312-2421+`）会：DTensor 模式下直接 `RuntimeError("We do not yet support DTensor for resharding yet")`；保存当前 `state_dict()` 与旧 optimizer state；`update_module_sharding_plan`（`dynamic_sharding.py:788-822`）就地更新 plan 与 `sharding_type_to_sharding_infos`；重建 `_embedding_shardings` / `_lookups` / `_output_dists`，重置 `_has_uninitialized_input_dist = True`；`_initialize_torch_state(skip_registering=True)`；重建 `CombinedOptimizer`。

【源码确认】边界：`reshard()` 里 `self._dmp_wrapped_module.module` **假定已被 DDP 包装**（未包装时没有 `.module` 属性，会 `AttributeError`）；自动发现分支中 `sharder` 变量跨循环迭代保留，若首个 `ShardedModule` 的 sharder 没有 `reshard`，后续非 sharded 模块将不再展开子节点（`if not sharder:` 为假），最终大概率触发 `assert sharded_module is not None`（`model_parallel.py:1106-1108`）。

### 4.10 Model tracker 初始化

- `model_trackers: Dict[str, ModelDeltaTracker]`（`557`），key 为 `Trackers` 枚举名（`model_tracker/types.py:88-98`：`DELTA_TRACKER` / `RAW_ID_TRACKER`）。
- 构造期只可能注册 `RAW_ID_TRACKER`（`559-568`），通过 `_init_raw_id_tracker`（`657-664`）构造 `RawIdTracker(model=..., delete_on_read=..., fqns_to_skip=...)`。
- `init_torchrec_delta_tracker(delta_tracker_config)`（`783-794`）：惰性创建 `ModelDeltaTrackerTrec`（`model_delta_tracker.py`），已存在则直接返回；`get_delta_tracker()`（`796-802`）返回或 `None`。
- `_init_delta_tracker`（`644-655`）把 `DeltaTrackerConfig`（`model_tracker/types.py:116-134`：`tracking_mode`、`consumers`、`delete_on_read`、`auto_compact`、`fqns_to_skip`）映射到 `ModelDeltaTrackerTrec`。
- `RawIdTracker`（`model_tracker/trackers/raw_id_tracker.py:38+`）只支持 `ShardedManagedCollisionCollection`，会 `_init_tbe_tracker_wrapper` 注册 TBE 钩子。
- `forward()` 中 `tracker.step()` 推进 `curr_batch_idx`（`model_parallel.py:591-598`）。

---

## 5. `ShardedModule` / `ModuleSharder` 扩展契约

### 5.1 契约总览

```mermaid
classDiagram
    class nnModule["nn.Module"]
    class ShardedModule["ShardedModule[CompIn, DistOut, Out, ShrdCtx]"] {
        +_FORCE_STATE_DICT_LOAD = True
        +create_context() ShrdCtx
        +input_dist(ctx, *input) Awaitable~Awaitable~CompIn~~
        +compute(ctx, dist_input) DistOut
        +output_dist(ctx, output) LazyAwaitable~Out~
        +compute_and_output_dist(ctx, input) LazyAwaitable~Out~
        +forward(*input) LazyAwaitable~Out~
        +sharded_parameter_names(prefix) Iterator~str~
        +unsharded_module_type Type~nn.Module~
        +copy(device) self
    }
    class ShardedEmbeddingModule["ShardedEmbeddingModule"] {
        +_input_dists List~nn.Module~
        +_lookups List~nn.Module~
        +_output_dists List~nn.Module~
        +prefetch(dist_input, stream, ctx)
        +register_post_lookup_tracker_fn(fn)
        +register_post_odist_tracker_fn(fn)
    }
    class ShardedEBC["ShardedEmbeddingBagCollection"]
    class ShardedEC["ShardedEmbeddingCollection"]
    class FusedOptimizerModule["FusedOptimizerModule"] {
        +fused_optimizer KeyedOptimizer
    }
    class ModuleSharder["ModuleSharder[M]"] {
        +shard(module, params, env, device, fqn) ShardedModule
        +module_type Type~M~
        +shardable_parameters(module) Dict~str, Parameter~
        +sharding_types(device_type) List~str~
        +compute_kernels(sharding_type, device_type) List~str~
        +storage_usage(tensor, device_type, kernel) Dict~str,int~
    }
    class BaseEmbeddingSharder["BaseEmbeddingSharder[M]"] {
        +supports_fused_triton bool
        +fused_params
        +key_value_l1_grouping_sharding_types(module)
        +key_value_grouped_configs_per_rank(module, params, env)
    }
    class EBCSharder["EmbeddingBagCollectionSharder"] {
        +shard(...)
        +shardable_parameters(...)
        +reshard(...)
        +sharded_module_type
    }
    class DMP["DistributedModelParallel"]

    nnModule <|-- ShardedModule
    ShardedModule <|-- ShardedEmbeddingModule
    ShardedEmbeddingModule <|-- ShardedEBC
    ShardedEmbeddingModule <|-- ShardedEC
    FusedOptimizerModule <|-- ShardedEBC
    ModuleSharder <|-- BaseEmbeddingSharder
    BaseEmbeddingSharder <|-- EBCSharder
    EBCSharder ..> ShardedEBC : shard() 产出
    DMP o-- ModuleSharder : _sharder_map
    DMP o-- ShardedModule : _shard_modules_impl 替换
    DMP ..> FusedOptimizerModule : _fused_optim_impl 收集
```

### 5.2 `ShardedModule` 侧契约要点

1. **输入输出都是数据并行的**（docstring `types.py:1301-1311`）：`input_dist` 负责 DP→MP，`output_dist` 负责 MP→DP，中间 `compute` 是纯本地。
2. **`input_dist` 返回双层 `Awaitable`**：`forward` 中 `.wait().wait()`（`types.py:1385`）。第一层通常是 KJT splits 的 all-to-all，第二层是 tensors 的 all-to-all。train_pipeline 可以只 wait 第一层就开始预取，实现更细粒度重叠。
3. **`output_dist` 必须返回 `LazyAwaitable`**，否则失去自动重叠能力。
4. **上下文 `ShrdCtx` 必须 `Multistreamable`**（`types.py:1292`），以便在多流之间 `record_stream`。
5. **`_FORCE_STATE_DICT_LOAD`** 让 DMP 把 `load_state_dict` 整段委托给 sharded 模块——因为稀疏权重是 `ShardedTensor`/`DTensor`，无法用 `nn.Module._load_from_state_dict` 的普通张量路径。
6. **`unsharded_module_type`** 是 reshard 的必要条件：sharded 模块必须能"反查"自己来自哪种未分片模块。
7. **`copy()` 返回 `self`**：DMP.copy 时保持引用。

### 5.3 `ModuleSharder` 侧契约要点

1. `shard()` 是唯一"必须实现"的方法，签名固定为 `(module, params: EmbeddingModuleShardingPlan, env: ShardingEnv, device, module_fqn)`；`module_fqn` 用于 trace 标注。
2. `module_type` 决定 `_sharder_map` 的 key，**必须精确匹配**。
3. `shardable_parameters()` 决定 planner 看到哪些表——它同时是 plan 的 key 空间。例如 `EmbeddingBagCollectionSharder.shardable_parameters`（`embeddingbag.py:2555-2561`）返回 `{name.split(".")[0]: param for name, param in module.embedding_bags.named_parameters()}`，即**表名**；`EmbeddingCollectionSharder` 同理用 `module.embeddings`（`embedding.py:2020-2026`）。
4. `sharding_types()` / `compute_kernels()` / `storage_usage()` 是 planner 的搜索空间声明。

### 5.4 `BaseEmbeddingSharder`（`embedding_types.py:609-722`）

- 类属性 `supports_fused_triton: bool = False`（`610`），子类如 `EmbeddingBagCollectionSharder` 置 `True`（`embeddingbag.py:2532`）。
- 构造参数 `fused_params`、`qcomm_codecs_registry`、`sharded_module_order_overwrite`（`612-622`）。
- `sharding_types(compute_device_type)`（`624-649`）：`mtia` 返回 TW/CW/TWCW/RW/TWRW/GRID（**不含 DP**）；其他设备基础集为 DP/TW/CW/TWCW，`cuda`/`tpu` 追加 RW/TWRW/GRID。
- `compute_kernels(sharding_type, compute_device_type)`（`651-681`）：非 DP 时至少 `FUSED`；`cuda` 追加 `FUSED_UVM`/`FUSED_UVM_CACHING`/`KEY_VALUE`/`SSD_VIRTUAL_TABLE`/`DRAM_VIRTUAL_TABLE`/`DRAM_SSD_VIRTUAL_TABLE`，`supports_fused_triton` 时再追加 `FUSED_TRITON`/`TRITON_UVM`；`tpu` 追加 `UNFUSED_TPU`；DP 时只有 `DENSE`。
- `storage_usage()`（`687-696`）委托 `compute_storage_usage(..., StorageUsageType.BASE)`。
- KV L1 记账扩展点：`key_value_l1_grouping_sharding_types()` 默认空集（`698-705`），`key_value_grouped_configs_per_rank()` 默认抛 `NotImplementedError`（`707-722`）。EBC sharder 覆写前者为 `{TABLE_WISE, COLUMN_WISE}`（`embeddingbag.py:2563-2566`），后者复用 `ShardedEmbeddingBagCollection.create_grouped_sharding_infos` + `create_embedding_bag_sharding` 构造每 rank 的 `GroupedEmbeddingConfig`（`2568-2608`），docstring 强调"必须使用 sharding 自身使用的函数，以免分组与运行时漂移"。

### 5.5 `BaseQuantEmbeddingSharder`（`embedding_types.py:738-810`）

- `sharding_types()` 固定 TW/RW/CW（`752-759`）。
- `shardable_parameters()`（`761-783`）从 `module.state_dict()` 中挑出 `*.weight` 并取倒数第二段作为表名（量化权重注册为 buffer），支持 `shardable_params` 白名单，并断言"不能部分分片"。
- `compute_kernels()`（`785-796`）：`QUANT`，`cuda` 追加 `QUANT_UVM`/`QUANT_UVM_CACHING`。
- `storage_usage()` 用 `StorageUsageType.BASE_QUANT`。

### 5.6 具体 sharder 的 `shard()` 通用形态

两个主要 sharder 的 `shard()` 都只是"把参数透传给 sharded 模块构造器"：

```python
# embeddingbag.py:2536-2553
def shard(self, module, params, env, device=None, module_fqn=None):
    return ShardedEmbeddingBagCollection(
        module=module, table_name_to_parameter_sharding=params, env=env,
        fused_params=self.fused_params, device=device,
        qcomm_codecs_registry=self.qcomm_codecs_registry,
        module_fqn=module_fqn,
        sharded_module_order_overwrite=self._sharded_module_order_overwrite)
```

`ShardedEmbeddingBagCollection.__init__`（`embeddingbag.py:740-944`）承担真正的构造工作：`create_grouped_sharding_infos`（按 sharding_type 分组，`990-1049+`）→ 按 `_sharded_module_order_overwrite` 排序 → `create_embedding_bag_sharding` 生成 `_embedding_shardings` → `_create_lookups()` / `_create_output_dist()` → 聚合 TBE 的 `fused_optimizer` 成 `CombinedOptimizer`（`919-932`）→ `init_data_parallel()`（`935`，`958-988`：DP sharding 的 lookup 用 DDP 包装，或在 fp32-grad 场景改用 `init_data_parallel_state` + `register_dp_fp32_grad_allreduce`）→ `_initialize_torch_state()`（`937-938`）→ 非 meta/cpu 时 `load_state_dict(module.state_dict(), strict=False)` 搬权重。

**"通用流程"的边界**：DMP 只负责"找到模块 → 调 `sharder.shard()` → 替换"；分组、lookup 构造、通信器构造、torch state 注册全部在具体 sharded 模块内部。这正是"骨架层"与"实现层"的分界。

---

## 6. `DMPCollection` / `HybridEvalDMP`

### 6.1 `HybridEvalDMP`（`model_parallel.py:1126-1223`）

面向"评估专用 + 分离设备放置"（如 CPU embedding + GPU dense）的 DMP 子类：

- `__init__`（`1139-1146`）：仅把 `init_data_parallel` 默认改为 `False`，其余透传 `**kwargs`。docstring 声称"构造时调用 `self.eval()`"，但**源码中 `__init__` 未见 `self.eval()` 调用**——【待验证】docstring 与实现不一致（可能依赖调用方）。
- `to()`（`1149-1165`）：自定义递归 `_selective_to`，**跳过整个 `ShardedModule` 子树**（`1160-1162`），从而保留 sharded embedding 的设备放置；参数用 `nn.Parameter(param.data.to(...), requires_grad=...)` 重建，buffer 直接 `.to()`。
- `share_embedding_memory(pg)`（`1167-1223`）：收集所有 `ShardedModule` 的 CPU 参数，按 `untyped_storage().data_ptr()` 去重，用 `create_on_rank_and_share_result(pg, 0, creator=..., extractor=..., constructor=...)`（`collective_utils.py:89-218`）把 rank 0 的存储搬进 `/dev/shm`，其他 rank 用 `param.data.set_(new_storage, storage_offset, shape, stride)` 重映射到同一物理内存——**零拷贝共享**。docstring 要求 `pg` 是节点内（host-local）组。

### 6.2 `DMPCollection`（`model_parallel.py:1226-2215`）

2D 并行：把全局 rank 划分成若干 **sharding group**（组内做模型并行），不同 sharding group 之间互为**副本**，通过 `sync()` 在 `replica_pg` 上做 all-reduce 平均。

```mermaid
flowchart LR
    subgraph mesh["DeviceMesh (replicate x shard)"]
        direction TB
        R0["row0 = sharding group 0<br/>ranks [0,2,4,6]"]
        R1["row1 = sharding group 1<br/>ranks [1,3,5,7]"]
    end
    R0 --> S0["sharding_pg = mesh.get_group('shard')<br/>组内模型并行"]
    R1 --> S0
    R0 --> P0["replica_pg = mesh.get_group('replicate')<br/>跨组 allreduce(AVG)"]
    R1 --> P0
```

**`__init__`**（`1326-1477`）：

1. 断言 `device.type in ("cuda", "mtia", "cpu")`（`1346-1350`）。
2. 记录 `_device`/`_pg`/`_global_rank`/`_custom_all_reduce`/`_all_reduce_hook`（`1352-1358`）；`sharders` 缺省 `get_default_sharders()` 并建 `_sharder_map`（`1360-1364`）。
3. 建 `_default_ctx`（`module=None`、`reuse_process_groups=True`，`1367-1377`）与 `_submodule_ctxs`（来自 `submodule_configs: List[DMPCollectionConfig]`，`1379-1393`），合成 `self._ctxs`（`1395-1397`）。
4. `_validate_key_value_tables_excluded_from_sync(self._ctxs, world_size)`（`1398`，实现 `1479-1520`）：若某 ctx 副本数 > 1 且未 `excluded_from_sync`，而其 plan 中有 `compute_kernel == KEY_VALUE` 的表 → `ValueError`（因为 `sync()` 不同步 KV 表，副本会静默漂移）。
5. 对每个 ctx：`_resolve_process_groups`（`1905-1942`，按 `(sharding_group_size, use_inter_host_allreduce, device_mesh_backend_override)` 缓存 PG）→ `_remap_sharding_plan`（`2004-2065`）→ 若 `ctx.module` 则 `ctx.sharded_module = self._sharder_map[ctx.module].sharded_module_type`（`1422-1424`）。
6. 合并 plan：`consolidated_plan = self._default_ctx.plan`，再把各 submodule ctx 的 `plan.plan` 逐 key 覆盖进去（`1426-1429`）；rank 0 打日志 `log_two_dim_sharding_config`（`1436-1447`）。
7. 构造 `default_env = ShardingEnv2D(global_pg, sharding_pg, replica_pg, device_mesh, node_group_size, use_inter_host_allreduce, sharding_strategy)`（`1449-1457`）。
8. `super().__init__(module, default_env, device, consolidated_plan, sharders, init_data_parallel, init_parameters, data_parallel_wrapper)`（`1459-1468`）——**注意未传 `model_tracker_configs` / `skip_data_parallel_grad_sync`**。
9. `_group_sharded_modules(self._ctxs)`（`2067-2117`）+ `_cache_sync_tensors(self._ctxs)`（`2148-2207`）；`FULLY_SHARDED` 且指定 `rs_awaitable_hook_module` 时注册 forward hook（`1473-1477`）。

**进程组构造 `_create_process_groups`**（`1944-2002`）：

- `use_inter_host_allreduce=True`：`peer_matrix = [list(range(i, i+local_size)) for i in range(0, world_size, local_size)]`（连续 rank 段做 sharding，迫使 all-reduce 跨机，同时让 TWRW/GRID 享受节点内通信）。
- 否则：`step = world_size // local_size`；`peers = [step * r + group_rank for r in range(local_size)]`（交替 rank，优先节点内 all-reduce）。
- `DeviceMesh(device_type, mesh=peer_matrix, mesh_dim_names=MESH_DIM_NAMES=("replicate","shard"), backend_override=...)`；`sharding_pg = mesh.get_group("shard")`，`replica_pg = mesh.get_group("replicate")`。

**`_remap_sharding_plan`**（`2004-2065`，就地修改）：`group_start = rank % step`；交替模式下 `new_rank = shard_rank * step + group_start`，连续模式下 `new_rank = shard_rank + group * sharding_group_size`；同时重写 `sharding_spec.shards[i].placement` 为 `_remote_device(f"rank:{shard_rank}/{param_device}")`，其中加速器带设备号 `shard_rank % get_local_size()`（注释解释：只有加速器才带 device index，否则 `Shard.__post_init__` 会拒绝 `"cpu:0"` 与 `"cpu"` 的比较）。

**`_shard_modules_impl` 覆写**（`1522-1588`）：与 DMP 版本几乎相同，差别在于 (a) **没有 `@_populate_updatable_modules` 装饰器**，因此 `DMPCollection.write()` 会因 `_writable_sharded_modules` 为空而抛 `RuntimeError`；(b) 分片时按 `type(module)` 匹配 `_submodule_ctxs`，为该子模块单独构造 `ShardingEnv2D`（`1556-1567`）。【源码确认】此处 `node_group_size=ctx.sharding_group_size`（`1563`），而 `DMPCollectionContext` 有独立的 `node_group_size` 字段——**疑似实现疏漏**，标记为【待验证】。

**同步机制**：

| 方法 | 位置 | 说明 |
| --- | --- | --- |
| `sync(include_optimizer_state=True)` | `1590-1612` | 逐 ctx：跳过 `excluded_from_sync`；有 `hash_zch_modules` 先 `_sync_mcc_modules`；再 `_sync` |
| `_sync(ctx, ...)` | `1732-1777` | 断言 `replica_pg`；`custom_all_reduce is None` 且 `replica_pg.size()==1` 且（无同步模块或全是 triton TBE）时直接返回；`_restore_stashed_sync_tensors`；`opts.reduceOp = ReduceOp.AVG`；先权重后优化器状态 |
| `_allreduce_tensors` | `1779-1820` | 三条路径：`_all_reduce_hook(ctx.replica_pg, tensors)` / `custom_all_reduce(tensors)` / 默认 `ctx.replica_pg.allreduce_coalesced(tensors, opts=opts).wait()`；**按 dtype 分组**逐组发集体操作 |
| `set_all_reduce_hook(reduce_hook)` | `1822-1841` | 覆盖默认 all-reduce；已有自定义时 warning |
| `_restore_stashed_sync_tensors` | `1665-1730` | 内存 stash（EMS）会把张量 HBM `resize_(0)`；若 sync 时仍被 stash，集体通信会读已释放内存（`cudaErrorIllegalAddress`）。检测到后先 `MemoryStashingManager.restore_*` 并让当前流 `wait_stream(h2d_stream())`；稳态下是 no-op |
| `_sync_mcc_modules` | `1614-1663` | MC-ZCH 的 hash identity 跨副本合并 + 权重/优化器同步 |
| `ensure_reduce_scatter_complete()` | `1843-1873` | 仅对 `FULLY_SHARDED` ctx 调用各 sharded module 的同名方法 |
| `_register_sparse_arch_forward_hook` | `1875-1903` | 在指定一级子模块上注册 forward hook，在其前向之前触发 `ensure_reduce_scatter_complete()`，以便在显存峰值前释放表权重 |

**同步张量缓存**：`_group_sharded_modules`（`2067-2117`）收集 `(kernel, parent_module)` 二元组——`SplitTableBatchedEmbeddingBagsCodegen`、`_is_triton_tbe` 模块、`BaseShardedManagedCollisionEmbeddingCollection`（命中后不再下探），并显式遍历 `_lookups` 隐藏引用；`_cache_sync_tensors`（`2148-2207`）按 dtype 缓存 `weights_by_dtype` / `optimizer_tensors_by_dtype`（权重优先取 `parent_module.get_sync_weight_tensors()`，否则 `sync_kernel.split_embedding_weights()`；优化器状态取 `get_optimizer_state()[i]["sum"]`），并收集 `hash_zch_modules`；`excluded_from_sync` 的 ctx 若含 MC 表则 `ValueError`。

`device_mesh` 属性（`2209-2215`）返回 `_default_ctx.device_mesh`。

**相对 DMP 的差异总结**：

| 维度 | DMP | DMPCollection |
| --- | --- | --- |
| 进程组 | 单个 `env.process_group` | 每 ctx 一组 `(device_mesh, sharding_pg, replica_pg)` |
| env | `ShardingEnv` | `ShardingEnv2D`（`output_dtensor=True`） |
| plan | 直接使用 | 先 `_remap_sharding_plan` 重映射 rank，再合并多 ctx plan |
| 权重一致性 | 由 DDP + 各 sharded 模块保证 | 需显式 `sync()`（DEFAULT/PER_MODULE）或 RS/AG（FULLY_SHARDED） |
| 子模块差异化 | 无 | `submodule_configs` 允许按模块类型给不同 plan / group size / strategy |
| 写路径 | `write()` 可用 | `_shard_modules_impl` 无装饰器 → `write()` 不可用 |

---

## 7. 内部调用关系与端到端流程

### 7.1 `shard` 调用链

```mermaid
sequenceDiagram
    participant U as 用户代码
    participant DMP as DistributedModelParallel
    participant Plan as ShardingPlan
    participant Map as _sharder_map
    participant Sh as ModuleSharder
    participant SM as ShardedModule

    U->>DMP: DMP(module, env, device, plan, sharders)
    DMP->>DMP: 参数校验 / env 缺省 / init_collective_validation
    DMP->>DMP: sharders 缺省 get_default_sharders() -> _sharder_map
    DMP->>DMP: plan 缺省 EmbeddingShardingPlanner.collective_plan()
    DMP->>DMP: _init_dmp(module)
    loop named_children 递归
        DMP->>Plan: get_plan_for_module(path)
        alt 命中 plan
            DMP->>Map: _sharder_map[type(module)]
            Map-->>DMP: sharder
            DMP->>Sh: sharder.shard(module, module_sharding_plan, env, device, path)
            Sh->>SM: 构造 ShardedXxx(...)
            SM-->>Sh: sharded_module
            Sh-->>DMP: sharded_module
            DMP->>DMP: module_id_cache[id(module)] = sharded_module<br/>父模块 setattr 替换
        else 未命中
            DMP->>DMP: 继续递归子模块
        end
    end
    DMP->>DMP: _init_optim -> _fused_optim_impl -> CombinedOptimizer
    DMP->>DMP: _init_parameters (meta 物化)
    DMP->>DMP: init_data_parallel -> wrapper.wrap -> DDP
```

### 7.2 前向端到端

```mermaid
flowchart TD
    A["DMP.forward(*args)"] --> B["model_trackers[*].step()"]
    B --> C["_dmp_wrapped_module(...)"]
    C --> D{"是否 ShardedModule?"}
    D -- 否 --> E["普通 nn.Module 前向<br/>(DDP 已在其外层)"]
    E --> F["继续下游"]
    D -- 是 --> G["ShardedModule.forward"]
    G --> G1["ctx = create_context()"]
    G1 --> G2["input_dist(ctx, *input) -> Awaitable[Awaitable[CompIn]]"]
    G2 --> G3[".wait().wait() 得到 dist_input"]
    G3 --> G4["compute_and_output_dist(ctx, dist_input)"]
    G4 --> G5["compute(ctx, dist_input) 本地 lookup"]
    G5 --> G6["output_dist(ctx, output) 发起 all-to-all / reduce-scatter"]
    G6 --> H["返回 LazyAwaitable[Out]"]
    H --> I["下游 torch 算子 / 属性访问 / 运算符"]
    I --> J["__torch_function__ / __getattr__ / 魔法方法<br/>-> _wait_async -> wait()"]
    J --> K["真正等待集合通信完成，取出 KeyedTensor"]
```

### 7.3 状态字典与优化器聚合

```mermaid
flowchart LR
    subgraph state["state_dict 路径"]
        A1["DMP.state_dict(prefix)"] --> A2["get_module(self): 剥 DMP, 保留 DDP"]
        A2 --> A3["DDP.state_dict -> 键带 'module.'"]
        A3 --> A4["consume_prefix_in_state_dict_if_present('module.')"]
        A4 --> A5["ShardedModule 的 post_state_dict_hook<br/>写入 ShardedTensor / DTensor"]
        A5 --> A6["add_prefix_to_state_dict(prefix)"]
    end
    subgraph load["load_state_dict 路径"]
        B1["DMP.load_state_dict(sd, prefix, strict)"] --> B2["_load_state_dict 递归"]
        B2 --> B3{"module 是 DDP?"}
        B3 -- 是 --> B4["consume prefix -> add prefix+'module.'"]
        B3 -- 否 --> B5
        B4 --> B5{"_FORCE_STATE_DICT_LOAD?"}
        B5 -- 是 --> B6["module.load_state_dict(sd, strict)"]
        B5 -- 否 --> B7["module._load_from_state_dict(...)<br/>+ filter_state_dict 递归子模块"]
    end
    subgraph optim["fused optimizer 聚合"]
        C1["_init_optim(wrapped)"] --> C2["_fused_optim_impl 递归"]
        C2 --> C3{"isinstance FusedOptimizerModule?"}
        C3 -- 是 --> C4["module_id_cache 去重<br/>append((path, module.fused_optimizer))<br/>停止下探"]
        C3 -- 否 --> C5["递归 named_children"]
        C4 --> C6["CombinedOptimizer(optims)"]
        C5 --> C6
    end
```

---

## 8. 与其他模块的交互

| 交互方 | 交互点 | 位置 |
| --- | --- | --- |
| `torchrec.distributed.planner` | DMP 默认 plan 来源：`EmbeddingShardingPlanner` + `Topology`；`collective_plan` 在 rank 0 规划后广播 | `model_parallel.py:60`、`514-527`；`planner/planners.py:895-929` |
| `torchrec.distributed.sharding_plan` | `get_default_sharders()`；手工 plan 生成器 | `model_parallel.py:61`；`sharding_plan.py:49-67` |
| `torchrec.distributed.comm` | `get_local_size` / `get_topology_domain_multiple` 用于 Topology | `model_parallel.py:36`、`517-521` |
| `torchrec.distributed.ddp_comm_hooks` | `fp16_stream_compress_hook` / `bf16_stream_compress_hook` / `StreamCompressState` | `model_parallel.py:37-42`、`246-272` |
| `torchrec.distributed.embedding` / `embeddingbag` | `ShardedEmbeddingCollection`（`write()` 路径）、具体 sharder | `model_parallel.py:43`；`embedding.py:1986`、`embeddingbag.py:2527` |
| `torchrec.distributed.mc_embedding_modules` | `BaseShardedManagedCollisionEmbeddingCollection`（2D sync） | `model_parallel.py:46-48`、`2103-2105` |
| `torchrec.distributed.memory_stashing` | `MemoryStashingManager`（局部 import 避免循环依赖） | `model_parallel.py:1687` |
| `torchrec.distributed.model_tracker` | `ModelDeltaTracker` / `ModelDeltaTrackerTrec` / `RawIdTracker` / 配置类型 | `model_parallel.py:49-59` |
| `torchrec.distributed.collective_utils` | `init_collective_validation`、`create_on_rank_and_share_result` | `model_parallel.py:32-35` |
| `torchrec.distributed.logging_handlers` | `log_two_dim_sharding_config` | `model_parallel.py:45`、`1437` |
| `torchrec.modules.embedding_modules` | `mark_data_parallel_skip_grad_sync` / `should_skip_data_parallel_grad_sync` | `model_parallel.py:82`、`736-737`；`modules/embedding_modules.py:35-54` |
| `torchrec.optim` | `FusedOptimizerModule`、`CombinedOptimizer`、`KeyedOptimizer` | `model_parallel.py:83-84` |
| `torchrec.distributed.train_pipeline` | 消费 `ShardedModule.input_dist/compute/output_dist` 与 `is_pipelined` 标志 | `types.py:1326`、`1329-1386` |
| `torch.distributed` | `ShardedTensor` / `Shard` / `ShardedTensorMetadata` / `TensorProperties` / `EnumerableShardingSpec` / `ShardMetadata` / `DeviceMesh` | `types.py:87-99`、`57` |
| FBGEMM | `SplitTableBatchedEmbeddingBagsCodegen`、`CacheAlgorithm`、`MultiPassPrefetchConfig`、`BoundsCheckMode`、`KVZCHTBEConfig`、`TBEStatsReporterConfig` | `model_parallel.py:18-20`；`types.py:32-55` |

---

## 9. 异常处理与边界条件

### 9.1 构造期

| 条件 | 行为 | 位置 |
| --- | --- | --- |
| `skip_data_parallel_grad_sync=True` 且 wrapper 不支持 forward-only | `ValueError` | `model_parallel.py:466-474` |
| `skip_data_parallel_grad_sync=True` 且 `init_data_parallel=False` | `ValueError` | `475-479` |
| `env is None` 且 WORLD 未初始化 | `AssertionError("Process group is not initialized")` | `484-486` |
| forward-only 模式下分片后出现 DDP | `RuntimeError` | `531-537` |
| forward-only + `wrap_forward_only()` 产生了 DDP | `RuntimeError` | `551-555` |
| `init_data_parallel()` 在 forward-only DMP 上调用 | `RuntimeError` | `608-612` |
| `module` setter 在已 DDP/FSDP 包装后调用 | `RuntimeError("module can't be set after calling init_data_parallel(...)")` | `578-587` |

### 9.2 分片期

- plan 命中路径但 `type(module)` 不在 `_sharder_map` → `KeyError`（`model_parallel.py:739`）。
- 同一模块在多处引用 → 命中 `module_id_cache`，`logger.error` 记录后返回同一 sharded 模块（`718-731`）。
- 同一 `FusedOptimizerModule` 在多路径被收集 → `logger.error` 并跳过，避免优化器状态重复（`680-694`）。
- `shard()`（composable）中找不到 sharder → `AssertionError(f"Could not find a valid sharder type for {type(module)}")`（`shard.py:108-110`）。
- `construct_module_sharding_plan` 中 `per_param_sharding` 的 key 与 `shardable_parameters()` 不一致 → `AssertionError`（`sharding_plan.py:973-976`）。

### 9.3 DDP 包装

- `env.process_group is None` → `RuntimeError("Can only init DDP for ProcessGroup-based ShardingEnv")`（`model_parallel.py:305-306`）。
- 所有参数都在忽略列表 → 不创建 DDP，直接返回（`307-309`）。
- `allreduce_comm_precision` 为 `*_stream` 但非 CUDA → warning + 回退 FP32（`262-270`）。

### 9.4 2D / DMPCollection

- `device.type` 非 cuda/mtia/cpu → `AssertionError`（`1346-1350`）。
- 多副本且未 `excluded_from_sync` 的 ctx 含 `KEY_VALUE` 表 → `ValueError`（`1500-1520`）。
- `excluded_from_sync=True` 且 `FULLY_SHARDED` → `ValueError`（`types.py:1095-1102`）。
- `excluded_from_sync` ctx 含 MC 表 → `ValueError`（`model_parallel.py:2162-2172`）。
- `DMPCollectionConfig.module` 传入 `ShardedModule` 实例 → `ValueError`（`types.py:1091-1094`）。
- `rs_awaitable_hook_module` 指定的一级子模块不存在 → `AssertionError`（`model_parallel.py:1897-1899`）。
- `_sync` 中 `replica_pg is None` → `AssertionError`（`1745`）。
- `ShardingEnv2D` 的 `device_mesh.ndim != 2` → `AssertionError`（`types.py:1233`）；`remap_rank` 遇到非 CW/TW/GRID → `ValueError`（`1278-1281`）。
- `_cache_sync_tensors` 中 `output_dtensor=True` 且 kernel 为 `KEY_VALUE` → `assert` 失败（`embeddingbag.py:1466-1469`）；`output_dtensor_for_table`（`embedding_types.py:117-171`）是"是否用 DTensor"的唯一真相源，除 2D + ROW_WISE + KEY_VALUE 回退 ShardedTensor 外一律 `ValueError`。

### 9.5 reshard / state_dict

- `reshard()` 指定的模块不是 `ShardedModule` → `AssertionError("Given module is unsharded")`（`model_parallel.py:1095-1097`）。
- sharder 无 `reshard` → `AssertionError`（`1101-1103`）。
- 找不到可 reshard 的 sharder/模块 → `AssertionError`（`1105-1108`）。
- `changed_shard_to_params` 无对应 fqn → `KeyError`（`1109`）。
- 未 DDP 包装时 `self._dmp_wrapped_module.module` → `AttributeError`（`1120`）。
- DTensor 模式 reshard → `RuntimeError("We do not yet support DTensor for resharding yet")`（`embeddingbag.py:2337-2338`）。
- `write()` 无可写模块 → `RuntimeError`（`model_parallel.py:861-864`）。
- `ShardedModule.update` / `write_dist` 未实现 → `NotImplementedError`（`types.py:1396-1398`、`1403-1405`）。

### 9.6 `LazyAwaitable` 的陷阱

- 未调用 `super().__init__()` 就访问属性 → `RuntimeError("LazyAwaitable type ... has not been initialized properly")`（`types.py:488-492`）。
- 多 `LazyAwaitable` 参数无法保证完美重叠（docstring 自述，`types.py:434-437`）。
- `LocalShardsWrapper.__torch_dispatch__` 遇到未注册的算子 → `NotImplementedError(f"{func} is not supported for LocalShardsWrapper!")`（`shards_wrapper.py:257-259`）。

---

## 10. 性能优化与设计取舍

### 10.1 只替换可分片模块

【源码确认】`_shard_modules_impl` 只在 `self._plan.get_plan_for_module(path)` 为真时替换（`model_parallel.py:734-748`），其余模块原样保留。

【设计推断】取舍理由：

1. **保持稠密部分零开销**。未替换模块仍是普通 `nn.Module`，可直接交给 DDP/FSDP 走成熟优化路径（bucket、static_graph、comm hook）。
2. **避免为"未知模块"生成 plan**。planner 只能为 `shardable_parameters()` 明确的模块做决策；plan 的 key 集合天然就是"可分片模块全集"。
3. **可组合**。同一模型里可以混合多种 sharder（EBC/EC/Quant/MC），每个模块各自决定分片方式。
4. **代价**：类型必须精确匹配 `_sharder_map`，子类不会自动继承父类 sharder，需要显式注册。

### 10.2 fused optimizer 通过 `FusedOptimizerModule` 收集

【源码确认】`_fused_optim_impl` 在第一个 `FusedOptimizerModule` 处收集并停止递归（`model_parallel.py:680-694`）。

【设计推断】理由：fused optimizer 的权重更新发生在 backward 内部（TBE kernel 内部），不存在"参数 → 优化器"的常规映射，只能由模块自报。停止递归避免重复计数（EBC 已在其内部把每个 TBE 的优化器聚合成 `CombinedOptimizer`，见 `embeddingbag.py:919-932`）。`module_id_cache` 进一步防止共享模块导致的状态重复。

### 10.3 延迟 wait（`LazyAwaitable`）

【源码确认】`__torch_function__` / `__getattr__` / 批量安装的运算符魔法方法（`types.py:459-498`、`571-609`）。

【设计推断】收益是"模型作者无需手写 `wait()` 即可获得通信/计算重叠"，代价是 (a) 只对 torch 函数和已安装的魔法方法生效，任意 Python 方法需要自行实现；(b) 多 awaitable 参数时重叠不完美；(c) 调试时堆栈更难读（wait 发生在算子调用处而非通信发起处）。

### 10.4 DDP 参数忽略 + 桶视图

【源码确认】`_ddp_wrap` 使用 `gradient_as_bucket_view=True`、`broadcast_buffers=False`、`static_graph` 默认 `True`，并通过 `_set_params_and_buffers_to_ignore_for_model` 排除模型并行参数（`model_parallel.py:310-325`）。`broadcast_buffers=False` 避免每步广播 buffer（稀疏侧 buffer 由各自 sharded 模块管理）。

### 10.5 forward-only 模式

【源码确认】`skip_data_parallel_grad_sync=True` + `wrap_forward_only()`（`model_parallel.py:188-208`、`543-555`）：只做设备放置与启动期广播，不建 reducer。docstring 明确警告：backward 产生本地未同步梯度，fused embedding optimizer 在各 rank 独立更新，**不可用于分布式训练**（`model_parallel.py:425-431`）。

### 10.6 2D 同步的优化

- **按 dtype 分组** all-reduce（`_allreduce_tensors`，`1819-1820`）：满足集合通信的同 dtype 约束，同时减少调用次数。
- **`_cache_sync_tensors` 预计算**（`2148-2207`）：避免每次 `sync()` 重建映射。
- **单副本快速路径**：`_sync` 在 `replica_pg.size()==1` 且无需同步时直接返回（`1748-1756`）。
- **进程组复用**：`reuse_process_groups` + `pg_cache`（`1905-1942`），默认 ctx 为 `True`。
- **`use_inter_host_allreduce` 开关**：在"跨机 all-reduce（连续 rank 段）"与"节点内 all-reduce（交替 rank）"之间取舍（`1967-1984`）。
- **显存峰值管理**：`rs_awaitable_hook_module` 在指定模块前向之前强制完成 reduce-scatter 与 resize（`1875-1903`）。
- **stash 安全**：`_restore_stashed_sync_tensors` 只在检测到被 stash 的张量时才恢复，稳态零开销（`1665-1730`）。

### 10.7 其他取舍

- `init_data_parallel=False` 支持"延迟初始化"（docstring `model_parallel.py:415-418`），适配 lazy 模块。
- `sharded_model_copy` 用猴补 `__deepcopy__` 而非逐模块实现 copy，换取对任意模块图的通用性，代价是全局副作用（`utils.py:504-547`）。
- `copy_to_device` 只搬 `current_device` 上匹配的张量（`utils.py:560-563`），避免误搬已按 plan 放置在别处的分片。
- `DMPCollection` 同步只覆盖 TBE / triton TBE / MC-ZCH（`2099-2105`），KV 表被显式排除并强制单副本或 `excluded_from_sync`。

---

## 11. 可扩展点 / 二次开发入口

### 11.1 新增一个 sharder（最常见路径）

1. **实现 sharded 模块**：继承 `ShardedModule`（或 `ShardedEmbeddingModule`），实现 `create_context` / `input_dist` / `compute` / `output_dist` / `unsharded_module_type`；如需 fused optimizer 再混入 `FusedOptimizerModule` 并实现 `fused_optimizer`；如需 checkpoint 兼容，实现 `state_dict` / `load_state_dict` / `named_parameters` / `named_buffers` / `sharded_parameter_names`（参考 `embeddingbag.py:2794-2877` 的 `ShardedEmbeddingBag`）。
2. **实现 sharder**：继承 `ModuleSharder`（或 `BaseEmbeddingSharder`），实现 `shard()` 与 `module_type`；覆写 `shardable_parameters` / `sharding_types` / `compute_kernels` / `storage_usage` 声明能力；若要支持动态重分片，再实现 `reshard()`（参考 `embeddingbag.py:2610-2635`）；若要在 DMPCollection 中按类型分组，实现 `sharded_module_type`。
3. **注册**：把 sharder 加进 `get_default_sharders()`（`sharding_plan.py:49-67`），或在使用时显式传 `sharders=[...]`（DMP 构造参数，`model_parallel.py:454`）。
4. **验证**：用 `construct_module_sharding_plan`（`sharding_plan.py:927-988`）手工构造 plan 做单测，再跑 planner 自动规划。

【源码确认】注意 `module_type` 必须精确匹配：`_sharder_map` 以 `type(module)` 为 key（`model_parallel.py:506-508`、`738`）。

### 11.2 自定义数据并行包装

继承 `DataParallelWrapper`（`model_parallel.py:140-180`）实现 `wrap()`；若要支持 forward-only，**必须同时覆写 `wrap_forward_only()`**（否则 `supports_forward_only` 返回 `False`，见 `145-160`）。传入 `data_parallel_wrapper=` 即可。

### 11.3 自定义 all-reduce（2D）

- 构造期传 `custom_all_reduce: Callable[[List[Tensor]], None]`（`model_parallel.py:1341`）；
- 或运行期调 `set_all_reduce_hook(reduce_hook)`（`1822-1841`），hook 签名为 `(pg, tensors) -> None`，需自行处理通信与流同步。

### 11.4 自定义通信量化

实现 `QuantizedCommCodec`（`types.py:233-295`）的 `encode`/`decode`/`quantized_dtype`/`calc_quantized_size`/`create_context`/`padded_size`，包成 `QuantizedCommCodecs(forward=..., backward=...)`，以 `CommOp` 字符串为 key 注册到 `Dict[str, QuantizedCommCodecs]`，传给 sharder 的 `qcomm_codecs_registry`。参考实现：`torchrec/distributed/fbgemm_qcomm_codec.py`。

### 11.5 composable API（不包装整个模型）

- `shard(module, plan, env, device, sharder)`（`shard.py:54-89`）：替换单个模块；plan 可以是 `ModuleShardingPlan`、`Dict[str, ParameterShardingGenerator]` 或单个 generator。
- `shard_modules(module, env, device, plan, sharders, init_params)`（`shard.py:165-212`）：批量替换；`_shard_modules`（`216-320`）用 `_replace` 递归 + `register_module` 替换，末尾可选 `init_parameters` + `module.to(device)` + `reset_module_states_post_sharding(module)`。
- 两者都带 `@contract()` 装饰器（`torch.distributed._composable.contract`）。

### 11.6 其他入口

| 入口 | 位置 | 用途 |
| --- | --- | --- |
| `DMP.init_torchrec_delta_tracker(config)` | `model_parallel.py:783-794` | 运行时启用 delta tracker |
| `DMPCollection(submodule_configs=[DMPCollectionConfig(...)])` | `types.py:1031-1129` | 2D 下按模块类型差异化配置 |
| `DMPCollection.ensure_reduce_scatter_complete()` | `model_parallel.py:1843-1873` | FULLY_SHARDED 手动同步点 |
| `DMP.reshard(changed_shard_to_params, fqn)` | `model_parallel.py:1011` | 动态重分片 |
| `HybridEvalDMP.share_embedding_memory(pg)` | `model_parallel.py:1167` | 节点内零拷贝共享 CPU embedding |
| `torchrec/distributed/composable/table_batched_embedding_slice.py` | 全文 | 把 TBE 权重切片暴露成 `nn.Parameter`（`grad` 与原张量联动） |

---

## 12. 关键源码索引

| 主题 | 位置 |
| --- | --- |
| `_DDP_STATE_DICT_PREFIX = "module."` | `torchrec/distributed/model_parallel.py:93` |
| `_is_triton_tbe` / `_is_embedding_kernel_with_sync_tensors` | `model_parallel.py:96-103` |
| `_populate_updatable_modules` 装饰器 | `model_parallel.py:106-137` |
| `DataParallelWrapper`（含 `supports_forward_only`） | `model_parallel.py:140-180` |
| `DefaultDataParallelWrapper.wrap_forward_only` | `model_parallel.py:188-208` |
| `DefaultDataParallelWrapper._select_allreduce_comm_hook` | `model_parallel.py:226-272` |
| `DefaultDataParallelWrapper._ddp_wrap` | `model_parallel.py:297-327` |
| `DefaultDataParallelWrapper.wrap` | `model_parallel.py:329-349` |
| `get_unwrapped_module` / `get_module` / `find_ddp_modules` | `model_parallel.py:352-400` |
| `class DistributedModelParallel` | `model_parallel.py:403` |
| `DMP.__init__` | `model_parallel.py:448-568` |
| 默认 planner 调用 | `model_parallel.py:514-528` |
| `DMP.module` property / setter | `model_parallel.py:570-587` |
| `DMP.forward` | `model_parallel.py:590-601` |
| `DMP.init_data_parallel` | `model_parallel.py:603-618` |
| `DMP.copy` | `model_parallel.py:620-638` |
| `DMP._init_dmp` / `_init_optim` / `_fused_optim_impl` | `model_parallel.py:640-642`、`666-703` |
| `DMP._shard_modules_impl` | `model_parallel.py:705-758` |
| `DMP._init_parameters` | `model_parallel.py:760-781` |
| `DMP.state_dict` / `load_state_dict` / `_load_state_dict` | `model_parallel.py:830-901` |
| `DMP._named_parameters` / `named_parameters` / `bare_named_parameters` | `model_parallel.py:903-958` |
| `DMP._sharded_parameter_names` | `model_parallel.py:960-969` |
| `DMP._named_buffers` / `named_buffers` | `model_parallel.py:971-994` |
| `DMP.reshard` | `model_parallel.py:1011-1123` |
| `HybridEvalDMP` | `model_parallel.py:1126-1223` |
| `DMPCollection.__init__` | `model_parallel.py:1326-1477` |
| `DMPCollection._validate_key_value_tables_excluded_from_sync` | `model_parallel.py:1479-1520` |
| `DMPCollection._shard_modules_impl` | `model_parallel.py:1522-1588` |
| `DMPCollection.sync` / `_sync` / `_allreduce_tensors` | `model_parallel.py:1590-1612`、`1732-1777`、`1779-1820` |
| `DMPCollection._create_process_groups` | `model_parallel.py:1944-2002` |
| `DMPCollection._remap_sharding_plan` | `model_parallel.py:2004-2065` |
| `DMPCollection._group_sharded_modules` / `_cache_sync_tensors` | `model_parallel.py:2067-2117`、`2148-2207` |
| `ShardingType` | `torchrec/distributed/types.py:142-162` |
| `StorageUsageType` / `ComputeDevice` / `ComputeKernel` | `types.py:203-224` |
| `QuantizedCommCodec` / `NoOpQuantizedCommCodec` / `QuantizedCommCodecs` | `types.py:233-352` |
| `Awaitable` / `NoWait` | `types.py:367-393` |
| `_LazyAwaitableMeta` | `types.py:396-411` |
| `LazyAwaitable`（`__torch_function__` / `__getattr__`） | `types.py:414-498` |
| 魔法方法批量安装 | `types.py:571-609` |
| `LazyGetItemMixin` / `GetItemLazyAwaitable` | `types.py:533-568` |
| `CacheParams` / `KeyValueParams` | `types.py:655-716`、`719-805` |
| `ParameterSharding` | `types.py:808-852` |
| `EmbeddingModuleShardingPlan` | `types.py:855-918` |
| `ShardingPlan` | `types.py:921-960` |
| `ShardingEnv` | `types.py:974-1018` |
| `ShardingStrategy` / `DMPCollectionConfig` / `DMPCollectionContext` | `types.py:1021-1199` |
| `ShardingEnv2D` | `types.py:1202-1281` |
| `ShardedModule` | `types.py:1295-1450` |
| `compute_storage_usage` | `types.py:1469-1501` |
| `ModuleSharder` | `types.py:1504-1592` |
| `ShardingPlanner` | `types.py:1595-1635` |
| `get_default_sharders` / `get_module_to_default_sharders` | `torchrec/distributed/sharding_plan.py:49-71` |
| `placement` / `placement_helper` | `sharding_plan.py:74-91` |
| `_get_compute_kernel` / `_get_parameter_sharding` | `sharding_plan.py:357-393`、`396-441` |
| `ParameterShardingGenerator` / `get_sharding_constructor_from_type` | `sharding_plan.py:444-467` |
| `data_parallel` / `table_wise` / `row_wise` / `column_wise` / `table_row_wise` / `grid_shard` | `sharding_plan.py:470`、`516`、`571`、`673`、`789`、`841` |
| `apply_to_all` / `construct_module_sharding_plan` | `sharding_plan.py:893-924`、`927-988` |
| `shard` / `_shard` / `shard_modules` / `_shard_modules` | `torchrec/distributed/shard.py:54-89`（`@contract()` 在 54，`def shard` 在 55）、`92-162`、`165-212`（装饰器在 165-166，`def shard_modules` 在 167）、`216-320` |
| `init_data_parallel_state` | `torchrec/distributed/utils.py:70-94` |
| `append_prefix` / `filter_state_dict` / `add_prefix_to_state_dict` | `utils.py:384-438` |
| `get_unsharded_module_names` | `utils.py:441-485` |
| `sharded_model_copy` / `copy_to_device` / `CopyableMixin` | `utils.py:488-547`、`550-594`、`597-621` |
| `LocalShardsWrapper` | `torchrec/distributed/shards_wrapper.py:142-635` |
| `EmbeddingComputeKernel` | `torchrec/distributed/embedding_types.py:90-114` |
| `output_dtensor_for_table` | `embedding_types.py:117-171` |
| `GroupedEmbeddingConfig` / `ShardedEmbeddingTable` | `embedding_types.py:318-389` |
| `ShardedEmbeddingModule` | `embedding_types.py:469-603` |
| `BaseEmbeddingSharder` | `embedding_types.py:609-722` |
| `BaseQuantEmbeddingSharder` | `embedding_types.py:738-810` |
| `EmbeddingBagCollectionSharder`（`shard` / `shardable_parameters` / `reshard`） | `torchrec/distributed/embeddingbag.py:2527-2645` |
| `ShardedEmbeddingBagCollection.__init__` / `_initialize_torch_state` / `update_shards` | `embeddingbag.py:740-944`、`1350-1783`、`2312-2421` |
| `EmbeddingCollectionSharder` | `torchrec/distributed/embedding.py:1986-2043` |
| `TableBatchedEmbeddingSlice` | `torchrec/distributed/composable/table_batched_embedding_slice.py:15-106` |
| `Trackers` / `DeltaTrackerConfig` / `RawIdTrackerConfig` / `ModelTrackerConfigs` | `torchrec/distributed/model_tracker/types.py:88-147` |
| `init_collective_validation` / `create_on_rank_and_share_result` | `torchrec/distributed/collective_utils.py:243-271`、`89-218` |
| `FusedOptimizer` / `EmptyFusedOptimizer` / `FusedOptimizerModule` | `torchrec/optim/fused.py:17-56` |
| `CombinedOptimizer` | `torchrec/optim/keyed.py:321-429` |
| `ModuleNoCopyMixin` / `CopyMixIn` | `torchrec/types.py:26-48` |

---

## 13. 待验证与未解决问题

1. **环境无法运行**：当前工作区 `import torchrec` 失败（`torchrec/distributed/types.py:32` → `ModuleNotFoundError: No module named 'fbgemm_gpu'`）。本文全部结论为静态分析，**没有任何运行验证**。需要安装 fbgemm_gpu 后复核：MRO 顺序（`DMP` 同时继承 `nn.Module` 与 `FusedOptimizerModule`）、`LazyAwaitable` 的 fx 可追踪性、`sharded_model_copy` 的猴补在多线程下的安全性。
2. **`HybridEvalDMP` 的 `self.eval()`**：docstring（`model_parallel.py:1132`）声称构造时调用 `self.eval()`，但 `__init__`（`1139-1146`）中未见该调用。【待验证】是 docstring 过时，还是由上游调用方负责。
3. **`DMPCollection._shard_modules_impl` 的 `node_group_size`**（`model_parallel.py:1563`）传入的是 `ctx.sharding_group_size`，而 `DMPCollectionContext` 有独立的 `node_group_size` 字段，且默认 ctx 构造时用的是 `node_group_size=node_group_size`（`1454`）。【待验证】这是否为实现疏漏，会影响 TWRW/GRID 的节点组推导。
4. **`DMP.reshard()` 假定 DDP 已包装**（`model_parallel.py:1120` 访问 `_dmp_wrapped_module.module`）。【待验证】在 `init_data_parallel=False` 的 DMP 上调用是否确实 `AttributeError`，上游是否有额外保护。
5. **`reshard()` 自动发现分支的 `sharder` 变量泄漏**（`model_parallel.py:1070-1087`）：`sharder` 在循环外初始化为 `None`，一旦某个 `ShardedModule` 把它设为非 None 但该 sharder 无 `reshard`，后续非 sharded 模块将不再展开子节点（`if not sharder:` 为假）。【待验证】实际多 sharder 场景下的行为。
6. **`DMPCollection` 不支持 `write()`**：其 `_shard_modules_impl` 覆写未加 `@_populate_updatable_modules`（对比 `model_parallel.py:705` 与 `1522`），因此 `_writable_sharded_modules` 恒空。【待验证】这是有意限制还是遗漏。
7. **`DMPCollection` 未透传 `model_tracker_configs` / `skip_data_parallel_grad_sync`**（`model_parallel.py:1459-1468` 只传 8 个位置参数）。【待验证】2D 场景下 model tracker 与 forward-only 的支持计划。
8. **`ShardedModule` 未声明 `sharded_module_type` 契约**：`DMPCollection` 依赖 sharder 上的该属性（`model_parallel.py:1424`），但 `ModuleSharder` 基类（`types.py:1504-1592`）没有它。【待验证】是否应提升为抽象属性或提供默认实现。
9. **`ShardingEnv.__init__` 中的 `init_device_mesh` 是构造期集体操作**（`types.py:990-997`），而 DMP 只在 PG 为 WORLD 或覆盖全部 rank 时才做集体校验协商（`model_parallel.py:489-496`）。【待验证】子组场景下 `ShardingEnv` 构造是否仍会触发隐式集体调用并潜在死锁。
10. **`Awaitable.callbacks` 的使用方**：基类维护 `_callbacks` 并在 `wait()` 中依次应用（`types.py:368-384`），但本文范围内未找到注册方。【待验证】由 train_pipeline 还是 sharded 模块注册。
11. **`DMPCollection._sync_mcc_modules` 中 `replica_gp_root = mesh[0]`**（`model_parallel.py:1629`）：按 `_create_process_groups` 的构造，`mesh[0]` 是第 0 个 sharding group（行），而 `replica_ranks = mesh[:, col]`（`1633`）才是副本组（列）。命名与维度语义存在张力。【待验证】MC-ZCH 同步的根节点选择是否正确。
12. **`EmbeddingModuleShardingPlan` 继承 `Dict` 时的 `_serialize`**：`ModuleShardingPlan._serialize` 抛 `NotImplementedError`（`types.py:612-614`），子类实现各异；`ObjectPoolShardingPlan`（`types.py:1656-1672`）是另一分支。【待验证】plan 序列化/反序列化的对称性是否有统一测试覆盖。
13. **`_populate_updatable_modules` 的去重 key 空间不一致**：装饰器用 `id(result)`（sharded 模块）查 `module_id_cache`（`model_parallel.py:125-128`），而 `_shard_modules_impl` 用 `id(module)`（未分片模块）写入（`717`、`746-747`）。【待验证】同一 `ShardedEmbeddingCollection` 是否可能被重复 append 到 `_writable_sharded_modules`，导致 `write()` 重复写入。
14. **`HybridEvalDMP` / `DMPCollection` 的 `to()` 与 `copy()` 语义**：`HybridEvalDMP.to()` 跳过 `ShardedModule` 子树（`model_parallel.py:1149-1165`），但 `DMP.copy()` 走 `copy_to_device` + `ModuleNoCopyMixin`（`620-638`）。【待验证】两条路径在"分离设备放置"场景下是否会产生不一致的设备状态。
