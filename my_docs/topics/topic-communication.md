# 专题：TorchRec 分布式通信机制

> 版本：`torchrec 1.11.0a0`，分支 `feat/learning`，commit `23ccabed`
> 本文只依据仓库内真实源码撰写；所有行号均来自实际读取（`Read` / `Grep`）。
> 结论标签：【源码确认】= 直接读到的代码事实；【运行验证】= 有对应测试/用例佐证；【设计推断】= 基于代码的合理推断；【待验证】= 需要实机或上游确认。

---

## 0. 阅读路径

| 你想了解 | 去哪一节 |
| --- | --- |
| 一次训练迭代里到底有哪些集合通信 | [§1 通信全景图](#1-通信全景图) |
| KJT 为什么分两次 all-to-all | [§3 输入侧：两阶段协议](#3-输入侧kjt-all-to-all-的两阶段协议) |
| 反向传播时通信算子做什么 | [§5 autograd 与通信的耦合](#5-autograd-与通信的耦合) |
| 进程组怎么切、为什么要 tag | [§2 进程组与拓扑](#2-进程组与拓扑) / [§4 集合通信编排](#4-集合通信编排collective-tag-与串扰防护) |
| 通信量化怎么省带宽 | [§6 通信量化](#6-通信量化codec) |
| 怎么把通信和计算重叠 | [§7 异步与重叠](#7-异步重叠与流事件语义) |
| 怎么定位通信瓶颈 | [§8 通信量分析与瓶颈定位](#8-通信量分析与瓶颈定位) |

分片策略与模块内部细节见 [../modules/distributed-sharding.md](../modules/distributed-sharding.md)；训练流水线的通信重叠见 [../modules/distributed-train-pipeline.md](../modules/distributed-train-pipeline.md) 与 [topic-pipelining.md](topic-pipelining.md)。

核心文件只有四个：`comm_ops.py`（3577 行，全部通信原语的 autograd 实现）、`dist_data.py`（2989 行，面向业务对象的通信模块）、`comm.py`（521 行，本地拓扑与 intra/cross 进程组）、`collective_utils.py` + `_collective_tag.py`（集合通信控制流与一致性校验），均在 `torchrec/distributed/` 下。

---

## 1. 通信全景图

TorchRec 的分布式训练中，一个 `ShardedModule`（以 `EmbeddingBagCollection` 为例）的一次前向会经历三段通信：**输入分发（input dist）→ 本地查表（lookup）→ 输出分发（output dist）**；反向时输出分发算子的 backward 触发**反向通信**，把梯度送回持有 embedding 分片的 rank。稠密部分则完全交给 `DistributedDataParallel`。

```mermaid
flowchart TB
    subgraph DP["数据并行视角（每个 rank 持有完整 batch 的一份）"]
        KJT["KeyedJaggedTensor<br/>lengths / values / (strides) / (weights)"]
        DENSE["稠密层前向"]
    end

    subgraph IN["① 输入分发 input_dist（torch.no_grad）"]
        BKT["bucketize_kjt_before_all2all<br/>（仅 RW / TWRW / GRID）"]
        S1["阶段一：splits all-to-all<br/>SplitsAllToAllAwaitable<br/>等长 all_to_all_single"]
        S2["阶段二：tensors all-to-all<br/>KJTAllToAllTensorsAwaitable<br/>逐张量 all_to_all_single"]
        RECAT["dist_init + recat<br/>恢复 (key, rank) 顺序"]
        BKT --> S1 --> S2 --> RECAT
    end

    subgraph LOOKUP["② 本地查表 lookup"]
        EMB["batched_embedding / TBE kernel<br/>（无通信）"]
    end

    subgraph OUT["③ 输出分发 output_dist（带 autograd）"]
        direction TB
        POOLED_A2A["TW / CW：alltoall_pooled<br/>All2All_Pooled_Req / _Wait"]
        POOLED_RS["RW：reduce_scatter(_v/_base)<br/>ReduceScatter*_Req / _Wait"]
        SEQ_A2A["sequence：alltoall_sequence<br/>All2All_Seq_Req / _Req_Wait"]
        VB_A2A["VBE：variable_batch_alltoall_pooled<br/>Variable_Batch_All2All_Pooled_*"]
        AG["DP lookup：all_gather_base_pooled"]
    end

    subgraph TWRW["TWRW / GRID 的两级输出通信"]
        INTRA["intra-node：reduce_scatter"]
        CROSS["cross-node：alltoall_pooled"]
        INTRA --> CROSS
    end

    subgraph BWD["反向通信（由 autograd 触发）"]
        direction TB
        B_A2A["All2All_Pooled_Wait.backward<br/>反向 all_to_all_single"]
        B_PERM["_recat_pooled_embedding_grad_out<br/>列重排 + 反向 permute"]
        B_RSAG["ReduceScatter_Wait.backward<br/>all_gather"]
        B_AGRS["AllGatherBase_Wait.backward<br/>reduce_scatter_tensor"]
        B_SEQ["All2All_Seq_Req_Wait.backward<br/>反向 a2a + backward_recat"]
        B_A2A --> B_PERM
    end

    subgraph DDP["稠密梯度 / 参数"]
        DDPAR["torch.nn.parallel.DistributedDataParallel<br/>all_reduce（可选 fp16/bf16 压缩 hook）"]
        PLAN["planner.collective_plan<br/>rank0 计算 + broadcast_object_list"]
    end

    KJT --> BKT
    KJT --> S1
    RECAT --> EMB --> OUT
    EMB --> POOLED_A2A
    EMB --> POOLED_RS
    EMB --> SEQ_A2A
    EMB --> VB_A2A
    EMB --> AG
    POOLED_RS --> INTRA
    OUT --> DENSE --> DDPAR
    POOLED_A2A --> B_A2A
    POOLED_RS --> B_RSAG
    SEQ_A2A --> B_SEQ
    AG --> B_AGRS
    PLAN -.->|启动期一次| IN
```

### 1.1 数据 → 通信原语对照表

| 数据 | 方向 | 通信原语 | 入口 | autograd | 量化 codec |
| --- | --- | --- | --- | --- | --- |
| KJT splits（每个张量发给每个 rank 多少元素） | all-to-all | `dist.all_to_all_single`（等分） | `SplitsAllToAllAwaitable.__init__`，`dist_data.py:703-717` | 无（`torch.no_grad()`） | 不支持 |
| KJT lengths / values / strides / weights | all-to-all | `dist.all_to_all_single`（不等分，逐张量） | `KJTAllToAllTensorsAwaitable.__init__`，`dist_data.py:990-1048` | 无 | 不支持 |
| pooled embedding（TW/CW/TWRW-cross/GRID-cross） | all-to-all | `dist.all_to_all_single`（`async_op=True`） | `All2All_Pooled_Req.forward`，`comm_ops.py:1857-1865` | 有（Req/Wait 一对） | 支持 fwd/bwd |
| pooled embedding（RW / TWRW-intra / GRID-intra） | reduce-scatter | `dist.reduce_scatter` / `reduce_scatter_tensor` | `ReduceScatter_Req.forward`，`comm_ops.py:2968-2974`；`ReduceScatterBase_Req.forward`，`comm_ops.py:3074-3080` | 有 | 支持（FP8/MX4 被降级） |
| pooled embedding（RW 不等分） | reduce-scatter-v | `dist.reduce_scatter(list)` 或 a2a+sum | `ReduceScatterV_Req.forward`，`comm_ops.py:3270-3285` | 有 | 支持 |
| pooled embedding（VBE） | all-to-all | `dist.all_to_all_single` | `Variable_Batch_All2All_Pooled_Req.forward`，`comm_ops.py:2210-2218` | 有 | 支持 |
| sequence embedding | all-to-all + permute | `dist.all_to_all_single` + `permute_2D_sparse_data` | `All2All_Seq_Req.forward`，`comm_ops.py:2602-2610` | 有 | 支持 fwd/bwd |
| DP lookup 的 embedding | all-gather | `dist.all_gather_into_tensor` | `AllGatherBase_Req.forward`，`comm_ops.py:3170-3176` | 有 | 支持 |
| dense 梯度 | all-reduce | DDP reducer（可挂压缩 hook） | `model_parallel.py:315-320`；hook 见 `ddp_comm_hooks.py:41-110` | DDP 内部 | fp16/bf16 压缩 |
| 分片计划 | broadcast | `broadcast_object_list` | `collective_utils.py:46-74`；`planners.py:922-929` | 无 | 不适用 |
| 参数初始化同步 | broadcast | DDP 构造期同步 / `broadcast_buffers=False` | `model_parallel.py:203-208`、`model_parallel.py:315-320` | 无 | 不适用 |
| 共享内存元数据 | broadcast（host-local） | `broadcast_object_list` + `/dev/shm` 映射 | `collective_utils.py:89-218` | 无 | 不适用 |

【源码确认】`PooledEmbeddingsAllToAll`、`PooledEmbeddingsReduceScatter`、`VariableBatchPooledEmbeddingsAllToAll`、`VariableBatchPooledEmbeddingsReduceScatter`、`PooledEmbeddingsAllGather`、`SequenceEmbeddingsAllToAll` 六个模块都在 `dist_data.py` 中，构造时接收 `codecs: Optional[QuantizedCommCodecs]`（例如 `dist_data.py:1643-1657`、`dist_data.py:2144-2151`、`dist_data.py:2403-2431`）。

---

## 2. 进程组与拓扑

### 2.1 本地拓扑推断

`torchrec/distributed/comm.py` 从环境变量推断"一个节点上有几个 rank"：

- `get_local_size()`（`comm.py:131-157`）：依次读 `LOCAL_WORLD_SIZE`、`MPI_LOCALNRANKS`、`OMPI_COMM_WORLD_LOCAL_SIZE`、`MV2_COMM_WORLD_LOCAL_SIZE`，**默认 8**；若读不到（`-1`）或 `world_size % local_size != 0`，打 warning 并退化为 `local_size = world_size`。
- `get_local_rank()`（`comm.py:169-196`）：同上读 `LOCAL_RANK` 等，默认 `-1`；异常时退化为 `global_rank % local_size`。
- `get_group_rank()` / `get_num_groups()`（`comm.py:199-216`）：`rank // local_size` 与 `world_size // local_size`，即"第几个节点"与"共几个节点"。

【源码确认】这两个退化分支都很"软"：日志是 `logging.warning`，不会抛错（`comm.py:152-157`、`comm.py:189-196`）。这意味着**环境变量配错时拓扑会静默改变**，进而影响 TWRW/GRID 的分组。属于需要靠启动脚本保证一致的隐式契约。

### 2.2 NVLink 域（pod）与 planner 的握手

`get_resolved_pod_size()`（`comm.py:232-260`）从 `TORCHREC_RESOLVED_POD_SIZE` 读"一个高带宽域（NVLink）跨几台主机"，注释明确说明这是 planner 解析后导出的值，运行时只读：

> "The value itself is resolved fb-internally ... it reaches this OSS module only through the env var, which is why it is read rather than passed."（`comm.py:236-243`）

`get_topology_group_world_size()`（`comm.py:297-325`）把 `local_world_size` 乘以 pod_size 得到拓扑组宽度，并在不能整除时 `raise ValueError`。这是 1D 路径与 planner 对齐的唯一入口。

2D 路径用 `get_2d_pod_size()`（`comm.py:287-294`）加 JustKnobs 开关 `pytorch/torchrec:enable_2D_support_for_pod_size`（`comm.py:263-284`）。注释解释了为什么两边必须同时开关：planner 若继续按 pod_size 规划、runtime 却不加宽节点组，就会出现"计划与实际放置不一致"，TwRw 会静默丢弃多余分片而 checkpoint 元数据仍宣称完整张量（`comm.py:266-282`、`comm.py:446-452`）。

### 2.3 intra / cross 进程组

`intra_and_cross_node_pg()`（`comm.py:328-397`）构造两组：

- **intra**：`[group_rank * local_size + r for r in range(local_size)]`（`comm.py:374-381`），即同一节点内的连续 rank。
- **cross**：`[l_rank + g * local_size for g in range(group_count)]`（`comm.py:385-393`），即不同节点上相同 local rank 的 rank。

两组都要求**所有 rank 参与 `dist.new_group`**（循环遍历所有 group，即使本 rank 不在其中），并在建完后各做一次 `dist.barrier()`（`comm.py:383`、`comm.py:395`）。这是 NCCL 的硬性要求：建组是集合操作。

【源码确认】`local_size` 在这里取的是 `get_topology_group_world_size(world_size)`（`comm.py:359`），**不是** `get_local_size`；注释 `comm.py:360-361` 承认 `get_group_rank` / `get_num_groups` / `get_local_rank` 还没纳入拓扑组宽度（TODO）。

`intra_and_cross_node_pg_2D()`（`comm.py:400-521`）在 2D 并行下构造分组。注释直白地指出 2D 下"intra / cross node"的概念已经不成立：分片组的 rank 不保证符合物理节点拓扑（`comm.py:405-413`）。它会检查 `sharding_group_size % devices_per_node == 0`，不满足时 `raise ValueError`（`comm.py:463-469`）——注释说明用 `raise` 而不是 `assert`，是为了在 `python -O` 下仍然生效。

### 2.4 虚拟拓扑作用域

`override_local_topology(local_size, local_rank)`（`comm.py:34-120`）允许在不改启动环境的前提下临时改写拓扑，用于测试/模拟。实现上：进程级全局生效，worker 线程也看得到（`comm.py:37-38`）；作用域内创建的进程组在退出时销毁，且必须所有 rank 一起进出（`comm.py:38-44`）；**必须逆序退出**，乱序退出会 `raise RuntimeError` 且不改变任何状态（`comm.py:83-88`）；销毁是 best-effort，失败只 warning，不掩盖作用域主体的异常（`comm.py:104-111`）。

【设计推断】这套机制说明 TorchRec 内部对"分组必须全局一致"有清醒认识——任何 rank 间不一致的分组都会导致 NCCL 挂起。

---

## 3. 输入侧：KJT all-to-all 的两阶段协议

### 3.1 为什么必须两阶段

`dist.all_to_all_single` 需要**每个 rank 事先知道** `output_split_sizes`（从每个 peer 收多少元素）才能预分配接收 buffer。而"我该给 rank r 发多少"取决于对方 batch 里的实际长度，这个值只有对方知道。于是必须：

1. 先用一次**等分**的 all-to-all 交换元数据（splits）；
2. 拿到 splits 后再发起**不等分**的 all-to-all 传数据。

`KJTAllToAll` 的 docstring 写得很清楚（`dist_data.py:1406-1414`）：

> "The first collective call in `KJTAllToAllSplitsAwaitable` will transmit output splits (to allocate correct space for tensors) and batch size per rank. The following collective calls in `KJTAllToAllTensorsAwaitable` will transmit the actual tensors asynchronously."

两阶段都包在 `torch.no_grad()` 里（`dist_data.py:1490-1491`），因为输入分发不参与求导。

### 3.2 阶段一：splits

`KJTAllToAllSplitsAwaitable.__init__`（`dist_data.py:1141-1237`）：

1. 用 `input.dist_labels()` 拿到要传输的张量名（`lengths` / `values` / 可选 `strides` / 可选 `weights`，见 `jagged_tensor.py:3486-3492`）。
2. 用 `input.dist_splits(self._splits)` 算出**每个张量、每个目标 rank 的元素数**（`jagged_tensor.py:3494-3502`）：`batch_size_per_split`、`length_per_split`，VBE 时追加 `key_splits`，有权重时再追加 `length_per_split`。
3. 非 VBE 时额外追加一行 `stride`（本 rank 的 batch size），广播给所有 rank（`dist_data.py:1190-1193`）。这就得到后续 `batch_size_per_rank`。
4. 把这些一维张量交给 `SplitsAllToAllAwaitable`。

`SplitsAllToAllAwaitable.__init__`（`dist_data.py:626-717`）：

- `torch.stack(input_tensors, dim=1).flatten()`（`dist_data.py:709`）把 `k` 个长度为 `W` 的张量堆成 `[W, k]` 再展平为 `[W*k]`；
- 接收 buffer 固定 `num_workers * len(input_tensors)`（`dist_data.py:704-708`）；
- 发起**等分** `dist.all_to_all_single(..., async_op=not is_torchdynamo_compiling())`（`dist_data.py:712-717`），trace 名 `## all2all_data:kjt splits ##`（`dist_data.py:703`）。

`wait()`（`dist_data.py:776-880`）：

- `awaitable.wait()`（`dist_data.py:778-779`）；
- `_safe_tolist_2d(self._output_tensor.view(num_workers, -1).T)`（`dist_data.py:781`）——注意这里 `.tolist()` 是**同步点**，CPU 阻塞等 GPU；
- 紧接着 `_check_pg_for_nccl_error(self._pg)`（`dist_data.py:788`），注释解释这是为了在 "NCCL timeout" 与 "垃圾数据上的 int32 溢出" 之间给出正确的报错（`dist_data.py:783-787`）；
- 返回 `List[List[int]]`，第 `i` 行对应第 `i` 个输入张量。

`KJTAllToAllSplitsAwaitable._wait_impl`（`dist_data.py:1239-1293`）据此拆包：VBE 时 `output_splits = output_list`，非 VBE 时 `output_splits = output_list[:-1]`、`stride_per_rank = output_list[-1]`（`dist_data.py:1249-1253`），然后构造第二阶段。

【源码确认】`_safe_tolist_2d`（`dist_data.py:170-195`）是 `_safe_tolist` 的二维版本，目的是避免 `.tolist()` 触发 device-wide 同步；它把 D2H 拷贝委托给 `_cuda_to_cpu_safe`，并受 JustKnobs `pytorch/torchrec:killswitch_safe_tolist` 控制，关闭时**逐位回退**到原来的 `.tolist()`（`dist_data.py:179-185`）。

### 3.3 阶段二：tensors

`KJTAllToAllTensorsAwaitable.__init__`（`dist_data.py:907-1048`）对**每个张量独立**发起一次 `dist.all_to_all_single`：

```python
awaitable = dist.all_to_all_single(
    output=output_tensor,
    input=input_tensor,
    output_split_sizes=output_split,
    input_split_sizes=input_split,
    group=self._pg,
    async_op=not is_torchdynamo_compiling(),
)
```

（`dist_data.py:1037-1044`），trace 名 `## all2all_data:kjt {label} ##`（`dist_data.py:1036`）。二维张量（权重）会保留列宽（`dist_data.py:1029-1035`）。

`_wait_impl`（`dist_data.py:1086-1120`）：

- 逐个 `awaitable.wait()`（`dist_data.py:1101-1102`），注释说明 `dist.Work.wait()` 幂等，因此 `clear_inputs()` 提前 wait 过也安全（`dist_data.py:1099-1100`）；
- 调 `type(self._input).dist_init(...)` 构造输出 KJT，传入 `recat` 与 `stride_per_rank`（`dist_data.py:1104-1112`）；
- 最后清空 `_output_tensors` / `_awaitables` 以释放接收 buffer——注释指出每个 `dist.Work` 也持有输出张量，两份引用都必须丢弃（`dist_data.py:1115-1119`）。

`clear_inputs()`（`dist_data.py:1050-1070`）是显存优化：**先 wait 所有集合通信，再把输入张量 `storage().resize_(0)`**，返回释放的字节数。

### 3.4 recat：把 all-to-all 的输出顺序还原

all-to-all 之后的 buffer 布局是「按来源 rank 分块」，而 KJT 需要「按 key 连续」。`_get_recat(local_split, num_splits, stagger, device, batch_size_per_rank, cached)`（`dist_data.py:478-544`）生成重排索引：

- `local_split` = 本 rank 的特征数（`splits[rank]`），`num_splits` = rank 数；
- `stagger` 是二级重排，TWRW 下通常为 `WORLD_SIZE / LOCAL_WORLD_SIZE`，且必须是 `num_splits` 的正因子，否则 `_check_stagger` 抛 `ValueError`（`dist_data.py:303-308`）；
- docstring 给了直观例子：`_recat(2,4,1) → [0,2,4,6,1,3,5,7]`，`_recat(2,4,2) → [0,4,2,6,1,5,3,7]`，`local_split=0` 返回 `None`（`dist_data.py:505-512`）。

variable batch per rank 时，`_apply_variable_batch_per_rank_if_needed`（`dist_data.py:319-396`）会把"每特征一个 batch size"的索引展开成"每个样本一个索引"：先算 `batch_size_per_feature`、`input_offset`、`output_offset`，再调 `torch.ops.fbgemm.expand_into_jagged_permute`（`dist_data.py:391-396`）。纯张量版 `_apply_variable_batch_per_rank_tensor_if_needed`（`dist_data.py:399-475`）逻辑相同但全在 device 上做，避免 host 往返。

recat 结果被 `_recat` 属性暴露（`dist_data.py:1072-1084`）：走缓存时返回 `clone()`，防止下游改写污染共享存储；不走缓存时 `_get_recat` 本来就新建张量，直接返回。是否缓存由 JustKnobs `pytorch/torchrec:enable_uniform_recat_cache` 决定（`dist_data.py:122`、`dist_data.py:947-950`）。

【源码确认】缓存路径在 `torch.compile` 下无收益：`lru_cache` 被 Dynamo 追踪但缓存状态不保留（`dist_data.py:498-500`）。

### 3.5 bucketize：RW 的输入预处理

Row-wise 分片下，每个 rank 都要收到"属于自己那段 row 区间"的 id。`RwSparseFeaturesDist.forward`（`rw_sharding.py:500-540`）先 `bucketize_kjt_before_all2all` 再 `KJTAllToAll`：

- `bucketize_kjt_before_all2all`（`embedding_sharding.py:280-365`）调 `torch.ops.fbgemm.block_bucketize_sparse_features`，把 values 按 `block_sizes` 分到 `num_buckets` 个桶，并按需输出 `unbucketize_permute`（`embedding_sharding.py:318-348`）；
- 返回的 KJT 用 `_fx_wrap_gen_list_n_times(kjt.keys(), num_buckets)` 复制 key，注释说明「duplicate keys will be resolved by AllToAll」（`embedding_sharding.py:352-353`）；
- 之后 `KJTAllToAll(pg, splits=[num_features] * world_size)`（`rw_sharding.py:487-490`）。

`unbucketize_permute` 会在 sequence 输出侧被用来还原顺序：`SequenceEmbeddingsAwaitable.__init__` 把它注册成 `index_select` 回调（`dist_data.py:2336-2347`）。

推理路径用 `bucketize_kjt_inference`（`embedding_sharding.py:368-449`），额外返回 `bucket_mapping`，sequence 走 `_fx_wrap_seq_block_bucketize_sparse_features_inference`、pooled 走 none-seq 版本（`embedding_sharding.py:409-438`）。

### 3.6 上下文传递：input dist → output dist

`KJTAllToAllTensorsAwaitable` 携带的元数据会被写进 `EmbeddingShardingContext`，供后续 output dist 使用：

- `_set_sharding_context_intra_a2a`（`embedding_sharding.py:799-818`）：写入 `input_splits` / `output_splits`（取 `values` 张量的 splits）、`sparse_features_recat = awaitable._recat`、`batch_size_per_rank = awaitable._stride_per_rank`；
- `_set_sharding_context_post_a2a`（`embedding_sharding.py:782-796`）：VBE 时把 `kjt.stride_per_key_per_rank()` 转置成 `batch_size_per_rank_per_feature`。

【设计推断】这是 TorchRec 避免"重复通信元数据"的关键设计：output dist 需要的 splits / batch size / recat 全部复用 input dist 的结果，不额外发集合通信。

### 3.7 融合 splits：减少集合通信次数

当模型里有多个 `ShardedModule` 时，`FusedKJTListSplitsAwaitable`（`embedding_sharding.py:961-1134`）会把所有模块的 splits 张量拼成**一次** `SplitsAllToAllAwaitable`：

- 构造时把所有 `KJTSplitsAllToAllMeta` 的 `splits_tensors` 展平（`embedding_sharding.py:994-1002`）；
- `_wait_impl` 拿到结果后按 `self._lengths` 切回各模块，再逐个构造 `KJTAllToAllTensorsAwaitable`（`embedding_sharding.py:1075-1128`）。

【设计推断】这既减少了一次集合通信的固定开销，也降低了跨 rank 集合通信顺序错配的概率（一次通信替代 N 次）。

### 3.8 稠密张量的同类协议

`TensorAllToAll`（`dist_data.py:2910-2989`）对 1-D 张量做同样的两阶段：`TensorAllToAllSplitsAwaitable`（`dist_data.py:2781-2826`，trace `## all2all_data:ids splits ##`）→ `TensorAllToAllValuesAwaitable`（`dist_data.py:2734-2778`，trace `## all2all_data:ids ##`）。`JaggedTensorAllToAll`（`dist_data.py:2620-2731`）则是**先同步** all-to-all 长度、再异步 all-to-all values/weights（`dist_data.py:2654-2661` 同步，`dist_data.py:2695-2720` 异步）。

---

## 4. 集合通信编排：collective tag 与串扰防护

### 4.1 问题

NCCL 语义要求：**同一进程组上的集合通信，所有 rank 必须以相同顺序发起**。如果 rank0 认为第 k 次通信是"模块 A 的 splits"，rank1 认为是"模块 B 的 splits"，那么两者交换的就是不同语义的数据——通常表现为**静默数据损坏**，或最终 hang。

### 4.2 tag 的构造

`torchrec/distributed/_collective_tag.py` 提供了确定性 tag：

- `_collective_tag_from(*parts, per_part_length_limits)`（`_collective_tag.py:72-114`）用 `hashlib.blake2b(digest_size=4)` 把各 part 哈希成 31-bit 非负整数（`& 0x7FFFFFFF`，保证能放进 int32 splits 张量）。
- `_append_bytes`（`_collective_tag.py:27-69`）负责序列化：str/bytes 直接截断；list/tuple 递归并加长度前缀，避免 `["a,b"]` 与 `["a","b"]` 撞车；其他类型 `str()` 后截断。
- 每 part 默认上限 `_COLLECTIVE_TAG_MAX_BYTES = 32768`（`_collective_tag.py:21-24`）；传 `None` 表示不截断（`_collective_tag.py:107-111`）。

【源码确认】注释明确说明为什么 splits 要传 `None`（不截断）："any missed value would let a rank disagreement go undetected"（`_collective_tag.py:87-90`）。而 keys 可以截断——注释承认超长时可能撞车（`_collective_tag.py:55-57`）。

### 4.3 tag 的携带与校验

`KJTAllToAllSplitsAwaitable.__init__`（`dist_data.py:1207-1237`）在 `validate_collectives_enabled()` 且非 Dynamo 编译时构造 tag：

```python
tag_parts = ("KJTAllToAllSplits", input.keys(), tuple(self._splits))
collective_tag = _collective_tag_from(
    *tag_parts,
    per_part_length_limits=[_COLLECTIVE_TAG_MAX_BYTES, _COLLECTIVE_TAG_MAX_BYTES, None],
)
```

注意用的是 **all-to-all 之前的完整 `input.keys()`**，而不是本 rank 的 `keys` 子集——注释解释了原因（`dist_data.py:1212-1218`）。

`SplitsAllToAllAwaitable.__init__`（`dist_data.py:648-671`）把 tag 变成额外一行张量拼进 all-to-all：

```python
tag_tensor = torch.tensor([collective_tag] * self.num_workers, device=..., dtype=dtype)
input_tensors = input_tensors + [tag_tensor]
self._tag_appended = True
```

并在 dtype 装不下时提前报错（`dist_data.py:654-659`）。

`_wait_impl`（`dist_data.py:797-835`）校验：

- 取出 `tag_row = ret[-1]`，把 tag 行从结果里剥掉（`dist_data.py:798-799`）；
- 任何 `tag != expected` 就发一条 `SplitsAllToAllAwaitable.collective_tag_mismatch` 事件（`dist_data.py:728-774`，含 expected / received / 不一致的 peer 全局与 PG 内 rank / pg_name / Work sequence number），然后 `raise RuntimeError`；
- 错误信息里明确写「不要关闭 `TORCHREC_VALIDATE_COLLECTIVES`」（`dist_data.py:832-834`）。

【源码确认】tag 校验在 `torch.compile` 下被跳过：`.tolist()` 返回 unbacked SymInt，与具体 tag 比较会产生 Dynamo 无法 guard 的数据依赖表达式（`dist_data.py:800-808`）；但 tag 行仍会被剥离，下游看到的张量不变。tag 构造本身也跳过编译期，因为 `hashlib.blake2b` 不可追踪（`dist_data.py:1209-1211`）。

### 4.4 开关与一致性

- `validate_collectives_enabled()`（`collective_utils.py:274-275`）返回全局开关。
- `init_collective_validation(pg)`（`collective_utils.py:243-271`）在 `DistributedModelParallel.__init__` 中调用一次：若 `TORCHREC_VALIDATE_COLLECTIVES` 是 `"0"`/`"1"`，各 rank 直接采用（**要求所有 rank 环境一致**，否则没设的 rank 会卡在 broadcast 里，`collective_utils.py:254-256`）；否则 rank0 查 JustKnobs 后广播。JK 查询失败时 fail-closed 返回 `False`，避免 peers 卡死（`collective_utils.py:221-240`）。

### 4.5 其他串扰/一致性风险点

| 风险 | 代码中的处理 |
| --- | --- |
| splits 被污染导致 int32 溢出 | `_check_int_overflow`（`dist_data.py:198-242`），由 `TORCHREC_OVERFLOW_DEBUG=1` 开启；在 a2a 前后、`stride_per_rank` 收发后、`_get_recat` 内部共 8 处调用 |
| 集合通信失败后继续跑 | `_check_pg_for_nccl_error`（`dist_data.py:125-156`），在 `SplitsAllToAllAwaitable._wait_impl` 的 `.tolist()` 之后立刻检查（`dist_data.py:788`） |
| 进程组构造顺序不一致 | `intra_and_cross_node_pg` 遍历所有组 + `dist.barrier()`（`comm.py:373-395`） |
| 拓扑作用域乱序退出 | `override_local_topology` 逆序检查（`comm.py:83-88`） |
| `broadcast_object_list` 的 src 语义 | 统一用 `group_src`（组内编号）而非 `src`（全局编号），见 `collective_utils.py:69-73`、`collective_utils.py:186-190` |

【源码确认】`_check_pg_for_nccl_error` 在 `torch.compile` 下是 no-op，因为 `pg._get_backend()` 在 Dynamo 看来是 OpaqueObject 上的未注册成员，`fullgraph=True` 会报 `UnsafeScriptObjectError`（`dist_data.py:126-135`）。

---

## 5. autograd 与通信的耦合

### 5.1 Req / Wait 二元结构

每个可微通信都被拆成**两个** `torch.autograd.Function`：

- `Xxx_Req.forward`：真正发起 `async_op=True` 的集合通信，把 `dist.Work` 和输出张量塞进 `Request`，返回 `myreq.dummy_tensor`；
- `Xxx_Wait.forward`：等通信完成，做 decode / 重排，返回真正的张量。

两者靠 `Request.dummy_tensor` 连成 autograd 图。`Request.__init__`（`comm_ops.py:383-409`）：

```python
self.dummy_tensor: torch.Tensor = torch.zeros_like(
    torch.empty(1, requires_grad=True, device=device)
)
```

注释说明 dummy tensor 只用于建图，真正的张量存在 `self.tensor`（`comm_ops.py:399-401`），并指出 `torch.zeros` 是 `call_function` 而非 placeholder，因此与 fx.trace 不兼容（`comm_ops.py:402`）。

`Request._wait_impl`（`comm_ops.py:416-428`）：

```python
ret = self.wait_function.apply(self.pg, self, self.dummy_tensor)
if isinstance(ret, torch.Tensor) and ret.device.type == "cuda":
    ret.record_stream(torch.get_device_module(ret.device).current_stream())
self.req = None
self.tensor = None
return ret
```

【源码确认】`Request` 同时实现 `Awaitable` 与 `Multistreamable`（`comm_ops.py:375`），`record_stream` 只对 cuda / mtia 上的张量生效（`comm_ops.py:411-414`）。

### 5.2 每个通信算子的 fwd / bwd 对偶

| 前向（Req） | 前向（Wait） | 反向（Wait.backward，发起） | 反向（Req.backward，收尾） |
| --- | --- | --- | --- |
| `All2All_Pooled_Req.forward` `comm_ops.py:1783-1874` | `All2All_Pooled_Wait.forward` `comm_ops.py:1913-2010` | `comm_ops.py:2014-2112`：列重排 `_recat_pooled_embedding_grad_out` → 反向 `dist.all_to_all_single` | `comm_ops.py:1877-1907`：`req.wait()` → decode → reshape → `div_(world_size)` |
| `Variable_Batch_All2All_Pooled_Req.forward` `comm_ops.py:2118-2227` | `Variable_Batch_All2All_Pooled_Wait.forward` `comm_ops.py:2263-2309` | `comm_ops.py:2313-2383`：反向 a2a（splits 互换） | `comm_ops.py:2230-2257` |
| `All2All_Seq_Req.forward` `comm_ops.py:2535-2623` | `All2All_Seq_Req_Wait.forward` `comm_ops.py:2685-2719` | `comm_ops.py:2723-2772`：encode → 反向 a2a | `comm_ops.py:2626-2679`：decode → `backward_recat` permute → `div_` |
| `All2Allv_Req.forward` `comm_ops.py:2834-2867` | `All2Allv_Wait.forward` `comm_ops.py:2891-2919` | `comm_ops.py:2922-2944` | `comm_ops.py:2870-2885` |
| `ReduceScatter_Req.forward` `comm_ops.py:2950-2982` | `ReduceScatter_Wait.forward` `comm_ops.py:3008-3028` | `comm_ops.py:3032-3056`：`dist.all_gather` | `comm_ops.py:2985-3002`：`div_(world_size)` |
| `ReduceScatterBase_Req.forward` `comm_ops.py:3062-3089` | `ReduceScatterBase_Wait.forward` `comm_ops.py:3111-3131` | `comm_ops.py:3135-3151`：`all_gather_into_tensor` | `comm_ops.py:3092-3105` |
| `AllGatherBase_Req.forward` `comm_ops.py:3157-3183` | `AllGatherBase_Wait.forward` `comm_ops.py:3207-3227` | `comm_ops.py:3231-3248`：`reduce_scatter_tensor` | `comm_ops.py:3186-3201` |
| `ReduceScatterV_Req.forward` `comm_ops.py:3254-3294` | `ReduceScatterV_Wait.forward` `comm_ops.py:3317-3339` | `comm_ops.py:3343-3368`：等分走 `all_gather_into_tensor`，不等分走 `all_gather(list)` | `comm_ops.py:3297-3311` |

**核心规律**【源码确认】：

- all-to-all 的反向**还是 all-to-all**，只是 splits 互换。这不是"重复通信"，而是必需的：前向把 embedding 从持有分片的 rank 送到需要它的 rank，反向必须把梯度按原路送回，否则分片持有者拿不到自己那份梯度。
- reduce-scatter 的反向是 **all-gather**，all-gather 的反向是 **reduce-scatter**——这是它们的数学对偶。
- Req.backward 只做"收尾"：`req.wait()` + decode + reshape + 梯度除法。

### 5.3 梯度在分片维度如何聚合

以 pooled embedding 为例，对比两种分片：

**TW（table-wise）**——`PooledEmbeddingsAllToAll`（`dist_data.py:1726-1781`）：

- 前向：本 rank 持有若干表，查出 `[B_global, D_local_sum]`，`alltoall_pooled` 把它按 `batch_size_per_rank` 切开发给各 rank；每个 rank 收到 `[B_local, sum(dim_sum_per_rank)]`（`All2All_Pooled_Wait.forward` 的 split + cat，`comm_ops.py:1986-2006`）。
- 反向：`All2All_Pooled_Wait.backward` 收到 `[B_local, D_global_sum]` 的梯度，需要把它变成 a2a 的发送 buffer。`_recat_pooled_embedding_grad_out`（`comm_ops.py:1680-1729`）做的是**列重排**：把「按 rank 排好的列」变成「`[rank0 block][rank1 block]...` 每个 block 是 `[B_local, D_rank]` 行主序展平」。然后 `dist.all_to_all_single`（`comm_ops.py:2100-2107`）。
- 聚合语义：不同 rank 上同一张表的不同 batch 样本，梯度本来就该**拼**在一起（不是求和），所以是 all-to-all。

**RW（row-wise）**——`PooledEmbeddingsReduceScatter`（`dist_data.py:2114-2187`）：

- 前向：每个 rank 持有一段 row，收到属于自己 row 的 id，算出**部分和**；`[num_buckets * batch_size, dim]` 按 bucket 切块后 reduce-scatter，每个 rank 得到 `[batch_size, dim]`（`dist_data.py:2119-2123` 的注释）。
- 反向：需要把 `[batch_size, dim]` 的梯度广播回所有 bucket 持有者，于是 `ReduceScatter_Wait.backward` 做 **all_gather**（`comm_ops.py:3047-3053`）。
- 聚合语义：同一 embedding row 可能被不同 bucket 命中，梯度必须**求和**，所以是 reduce-scatter。

【源码确认】RW 路径的 `input_splits` 来自 `sharding_ctx.batch_size_per_rank`（`rw_sharding.py:610-613`），VBE 时走 `VariableBatchPooledEmbeddingsReduceScatter` + `batch_size_per_rank_per_feature`（`rw_sharding.py:603-608`）。

**TWRW / GRID**——两级组合，`TwRwPooledEmbeddingDist.forward`（`twrw_sharding.py:1060-1129`）：

- 先 intra-node `reduce_scatter`（`.wait()` 同步拿结果），再 cross-node `alltoall_pooled`（`twrw_sharding.py:1126-1129` 的 else 分支）；
- variable batch 时要先 `_preprocess_batch_size_per_rank` 把 `batch_size_per_rank` 按 cross group 重新排列（`twrw_sharding.py:1131-1151`），VBE 时还有 `_preprocess_batch_size_per_rank_per_feature`（`twrw_sharding.py:1153-1188`）；
- GRID 用同样的结构（`grid_sharding.py:501-580`、`grid_sharding.py:646-665`）。

### 5.4 梯度除法（GRADIENT_DIVISION）

`GRADIENT_DIVISION: bool = True`（`comm_ops.py:83`），所有 Req.backward 都会做 `grad_input.div_(dist.get_world_size(ctx.pg))`：

- `All2All_Pooled_Req.backward`（`comm_ops.py:1903-1904`）
- `Variable_Batch_All2All_Pooled_Req.backward`（`comm_ops.py:2253-2254`）
- `All2All_Seq_Req.backward`（`comm_ops.py:2677-2678`）
- `ReduceScatter_Req.backward`（`comm_ops.py:2996-2999`，注释 "Make it equivalent to running on a single rank."）
- `ReduceScatterBase_Req.backward`（`comm_ops.py:3101-3102`）、`AllGatherBase_Req.backward`（`comm_ops.py:3197-3198`）、`ReduceScatterV_Req.backward`（`comm_ops.py:3307-3308`）
- 同步路径 `AllToAllSingle.backward`（`comm_ops.py:3405-3406`）

【设计推断】目的是让"分布式运行的梯度"与"单 rank 运行的梯度"数值一致——因为稠密部分 DDP 的 all-reduce 默认是求和后除以 world size（平均），稀疏侧需要同样口径。

【源码确认】`comm_ops.py:82` 的注释是 `# TODO: T96382816, NE Parity Backward compatibility`，说明这个开关存在历史兼容包袱；可用 `set_gradient_division(False)` 关闭（`comm_ops.py:94-101`）。

### 5.5 量化 codec 在 fwd / bwd 的不对称使用

codec 的一对 `forward` / `backward`（`QuantizedCommCodecs`，`types.py:343-352`）在同一个通信原语里**交叉使用**：

- 前向 Req 用 `codecs.forward.encode`（`comm_ops.py:1813-1816`）；
- 前向 Wait 用 `codecs.forward.decode`（`comm_ops.py:1953-1956`）；
- 反向 Wait.backward 用 `codecs.backward.encode`（`comm_ops.py:2081-2084`）；
- 反向 Req.backward 用 `codecs.backward.decode`（`comm_ops.py:1893-1895`，经 `_decode_grad`）。

这解释了 `QCommsConfig` 为什么要分别配 `forward_precision` 和 `backward_precision`（`fbgemm_qcomm_codec.py:59-62`）。

### 5.6 同步（traceable）路径

`get_use_sync_collectives()`（`comm_ops.py:109-111`）返回 `USE_SYNC_COLLECTIVES or is_torchdynamo_compiling()`。开启时走 `*_sync` 函数：

- `all2all_pooled_sync`（`comm_ops.py:914-1031`）：用 `AllToAllSingle.apply`（functional collectives，`comm_ops.py:3371-3408`），D2H 同步、无 Request；
- `variable_batch_all2all_pooled_sync`（`comm_ops.py:1071-1173`）；
- `all2all_sequence_sync`（`comm_ops.py:1249-1326`）；
- `reduce_scatter_sync` / `reduce_scatter_base_sync` / `all_gather_base_sync` / `reduce_scatter_v_sync`（`comm_ops.py:1370-1609`），走 `torch.ops.torchrec.reduce_scatter_tensor` 等 custom op（`comm_ops.py:3412-3527`）。

`_split_1d_cat_2d`（`comm_ops.py:3530-3577`）是专门为编译期加的 custom op：注释说默认实现在 unbacked symint 下反向会失败（`comm_ops.py:996-998`）。

---

## 6. 通信量化（codec）

### 6.1 抽象接口

`QuantizedCommCodec`（`types.py:233-295`）：

| 方法 | 作用 |
| --- | --- |
| `encode(input, ctx)` | 量化，返回 `quantized_dtype` 张量 |
| `decode(input, ctx)` | 反量化 |
| `quantized_dtype` | `encode` 输出 dtype |
| `calc_quantized_size(input_len, ctx)` | 量化后长度（INT8 需要额外 qparams） |
| `create_context()` | 在 encode / decode 之间传递会话参数（如 scale） |
| `padded_size(input, dim_per_rank, my_rank, ctx)` | 返回 `(padded_dim_sum, padding_size)` |

`NoOpQuantizedCommCodec`（`types.py:298-340`）是默认实现：`padded_size` 返回 `(dim_sum, 0)`。`QuantizedCommCodecs`（`types.py:343-352`）是一对 fwd/bwd codec，默认都是 NoOp。

`CommOp` 枚举（`types.py:355-360`）只有三项：`POOLED_EMBEDDINGS_ALL_TO_ALL`、`POOLED_EMBEDDINGS_REDUCE_SCATTER`、`SEQUENCE_EMBEDDINGS_ALL_TO_ALL`——即量化只作用于这三类输出通信，输入侧 KJT a2a 不量化。

### 6.2 配置与构造

`CommType`（`fbgemm_qcomm_codec.py:29-50`）：`fp32 / fp16 / bf16 / fp8 / int8 / mx4`，映射到 fbgemm `SparseType`。

`QCommsConfig`（`fbgemm_qcomm_codec.py:53-127`）字段与校验：

- `forward_precision` / `backward_precision`；
- `forward_loss_scale` / `backward_loss_scale`（FP16 下稳定数值）；
- `fp8_quantize_dim` / `fp8_quantize_dim_bwd` / `fp8_bwd_uses_143`（FP8 用 1-4-3 还是 1-5-2）；
- `mx4_quantize_dim` / `mx4_quantize_dim_bwd` / `mx4_rounding_mode`；
- `output_dtype`（`fp8_output_dtype` 已废弃，`__post_init__` 会迁移并 warning，`fbgemm_qcomm_codec.py:81-85`）。

`__post_init__` 的自洽检查：非 FP8/MX4 却配了对应 dim → 置 None 并 warning（`fbgemm_qcomm_codec.py:87-127`）；backward 精度是 FP8/MX4 但没给 bwd dim → 继承 fwd dim（`fbgemm_qcomm_codec.py:98-105`、`fbgemm_qcomm_codec.py:120-127`）。

`get_qcomm_codecs_registry`（`fbgemm_qcomm_codec.py:184-253`）做**后端降级**：

- fwd/bwd 都是 FP32 → 直接返回 `None`（`fbgemm_qcomm_codec.py:207-211`），完全不走量化；
- reduce-scatter 不支持 FP8/MX4 → fwd 降 FP16、bwd 降 BF16（`fbgemm_qcomm_codec.py:226-236`）；
- CPU/GLOO 不支持 BF16 → 降 FP16（`fbgemm_qcomm_codec.py:238-249`）。

### 6.3 带宽收益

【设计推断】以 fp32 为基线，元素字节数变化：

| 精度 | 每元素字节 | 相对 fp32 | 备注 |
| --- | --- | --- | --- |
| fp16 / bf16 | 2 | 50% | `triton_float_to_bfloat16_quantized`（`triton_quantized_comm.py:263-287`）直接 `empty_like(dtype=bfloat16)` |
| int8（fused 8bit rowwise） | 1 + 8/D | ≈25% | 输出行宽 = `round_up(D,4) + 8`（`triton_quantized_comm.py:178-185`），尾部 8 字节存 scale/bias |
| fp8 | 1 | 25% | 需要 row_dim 对齐，见 §6.4 |
| mx4 | 0.5 + 1/group | ≈16% | 每 32 元素一个 group，打包后 `group_size//2 + 1 = 17` 字节（`triton_quantized_comm.py:333-335`、`triton_quantized_comm.py:370-372`） |

### 6.4 量化对齐 padding

FP8 rowwise / MX4 要求每个 rank 的列数对齐到量化组大小，否则接收端无法独立解码。`comm_ops.py` 有一整套 padding 工具：

- `_qcomm_split_alignment(codec, qcomm_ctx, allow_mx4)`（`comm_ops.py:167-180`）：由 `TORCHREC_ENABLE_FP8_ROWWISE_PADDING` / `TORCHREC_ENABLE_MX4_PADDING` 开关，FP8 用 `qcomm_ctx.row_dim`、MX4 用 `qcomm_ctx.mx_group_size`，0 表示不 pad；
- `_qcomm_padded_splits(splits, alignment)`（`comm_ops.py:183-187`）：`split + (alignment - split % alignment) % alignment`，无变化时返回 `None`（省一次 cat）；
- `_pad_splits` / `_strip_splits`（`comm_ops.py:190-200`）：按 split 逐块 pad / 截断。

用到的位置：

- `All2All_Pooled_Req.forward`：`codecs.forward.padded_size()` 决定输入 pad 量（`comm_ops.py:1803-1812`），`padded_dim_sum_per_rank` 决定 output splits（`comm_ops.py:1817-1829`）；
- `All2All_Pooled_Wait.forward`：decode 后按 `padded_dim_sum_per_rank` split 并 `[:, :dim_sum]` 去 pad（`comm_ops.py:1958-1998`）；
- `All2All_Pooled_Wait.backward`：`padded_input_split_sizes` / `padded_output_split_sizes`，后者存进 `myreq.padded_output_splits` 供 Req.backward 用 `_strip_splits` 还原（`comm_ops.py:2035-2092`、`comm_ops.py:1896-1900`）；
- `Variable_Batch_All2All_Pooled_*` 同理（`comm_ops.py:2159-2177`、`comm_ops.py:2285-2305`、`comm_ops.py:2329-2345`）。

【运行验证】这些 padding 路径有专门测试：`test_alltoall_pooled_fp8_bwd_padding`（`tests/test_comm.py:559`）、`test_variable_batch_alltoall_pooled_fp8_fwd_padding`（`test_comm.py:632`）、`test_alltoall_pooled_mx4_bwd_padding`（`test_comm.py:747`）、`test_variable_batch_alltoall_pooled_mx4_fwd_padding`（`test_comm.py:815`），以及 `tests/test_qcomm_padded_splits.py`。

### 6.5 codec 的可选融合算子

`comm_ops.py:203-224` 定义了 codec 可以额外实现的三个"融合"接口（TorchRec 自带的 codec 都没有实现，注释明确说 "Codecs without these methods (all of TorchRec's) keep today's path"）：

| 算子 | 位置 | 融合掉什么 |
| --- | --- | --- |
| `decode_pooled(received, ctx, layout)` | 接收端 fwd（`comm_ops.py:1938-1951`） | decode + 去 pad + cat + 列重排 |
| `encode_pooled_grad(grad, ctx, layout)` | 发送端 bwd（`comm_ops.py:2041-2051`） | 逆列重排 + rank-major 化 + encode |
| `decode_divided(received, ctx, divisor)` | 接收端 bwd（`comm_ops.py:1772-1776`） | decode + `div_(divisor)` |

【源码确认】`_pooled_codec_op`（`comm_ops.py:247-260`）在**类**上查属性（`getattr(type(codec), name, None)`），因此 mock codec 不会误命中；编译/导出期一律返回 `None`。

`PooledAllToAllLayout`（`comm_ops.py:227-244`）描述输出布局：`batch_size`、`dim_sum_per_rank`、`column_map`（可选列映射）。

### 6.6 Triton 量化实现

`torchrec/sparse/triton_quantized_comm.py` 提供四个 custom op（都注册了 fake 实现，供 compile 使用）：

| custom op | 定义 | 输入约束 |
| --- | --- | --- |
| `torchrec::triton_float_to_fused8bitrowwise_quantized` | `:170-217` | CUDA、contiguous、fp32、行宽 ≤ 4096 |
| `torchrec::triton_fused8bitrowwise_quantized_to_float` | `:220-260` | CUDA、contiguous、uint8、行宽 ≥ 8 且 %4==0 |
| `torchrec::triton_float_to_bfloat16_quantized` / 反向 | `:263-314` | CUDA、contiguous |
| `torchrec::triton_float_to_mx4_quantized` / 反向 | `:317-393` | CUDA、contiguous；`group_size` 必须等于 32 |

int8 核（`:29-71`）逐行算 min/max，`inverse_scale = 255/(range+1e-20)`，尾部 8 字节存 `range/255` 与 `minimum`（`:61-71`）。bf16 核带 clamp + NaN 保留（`:103-114`）。

---

## 7. 异步、重叠与流/事件语义

### 7.1 awaitable 的契约

`Awaitable`（`types.py:367-384`）：

```python
def wait(self) -> W:
    with record_function(f"## {self.__class__.__name__} wait() ##"):
        ret: W = self._wait_impl()
        for callback in self.callbacks:
            ret = callback(ret)
    return ret
```

- `wait()` 本身带 `record_function`（`## {类名} wait() ##`），所以 profiler 里能直接看到"等谁"；`callbacks` 列表允许在 wait 时追加后处理（如 unbucketize 的 `index_select`、mean pooling）；`NoWait`（`types.py:387-393`）用于 world_size ≤ 1 的短路。

【源码确认】`Awaitable` 并不负责流同步，它只负责"完成通信 + 应用 callback"。真正让计算流等通信流的是 `dist.Work.wait()`（对 NCCL 是在当前流上插 event）。

### 7.2 record_stream 为什么必要

CUDA caching allocator 是**按流**记账的：如果张量在流 A 上分配、在流 B 上被异步读取，而 Python 侧在 B 完成前就释放了引用，allocator 可能把同一块显存分给流 A 上的新 kernel，导致 B 读到被覆盖的数据。

代码里的应对：

| 位置 | 行为 |
| --- | --- |
| `Request.record_stream` `comm_ops.py:411-414` / `_wait_impl` `comm_ops.py:423-424` | 对 `self.tensor` / wait 结果调 `record_stream`，仅 cuda/mtia |
| `PooledEmbeddingsAwaitable.record_stream` `dist_data.py:1591-1593` | 转发给内层 awaitable |
| `EmbeddingBagCollectionAwaitable.record_stream` `embeddingbag.py:547-555` / VBE 版 `embeddingbag.py:481-489` | 结果已就绪则对 `values()` 标记，否则逐个转发；VBE 版额外标记 `inverse_indices` 与 permute |
| `ddp_comm_hooks._stream_compress_hook` `ddp_comm_hooks.py:100` | `compressed_tensor.record_stream(stream)`，注释直接说明原因 |
| `train_pipeline/pec_train_pipeline.py:105-116`、`:297-299`、`:539`；`postproc.py:279-289` | 跨流传递 batch / ctx / permute；递归 `record_stream` |

【源码确认】sequence a2a 的反向 record_stream 是**环境变量开关**，默认关闭：

```python
def _seq_a2a_bwd_record_stream() -> bool:
    return os.environ.get(SEQ_A2A_BWD_RECORD_STREAM_ENV, "0") == "1"
```

（`comm_ops.py:324-325`）。打开后，`All2All_Seq_Req.backward`（`comm_ops.py:2638-2648`）对 `sharded_grad_input` 和 `myreq.send_tensor` 都 `record_stream`，注释解释："a2a buffers were allocated on the stream that launched it, and wait() only orders this stream after the collective. Without this, freeing them lets the allocator reuse or unmap (expandable segments) memory the collective and the decode below may still be using."

### 7.3 侧流预计算：event 同步

`SequenceEmbeddingsAllToAll` 支持把前向的 permute + encode 提前到另一条流上跑：

1. `precompute_send()`（`dist_data.py:2434-2490`）在当前流上算好 permute+encode，并记录 event：`ready=torch.get_device_module(...).current_stream().record_event()`（`comm_ops.py:2526-2528`）；
2. `All2All_Seq_Req.forward` 用到时（`comm_ops.py:2560-2571`）：

```python
current_stream = torch.get_device_module(send.send_tensor.device).current_stream()
current_stream.wait_event(send.ready)
send.send_tensor.record_stream(current_stream)
if send.permuted_lengths is not None:
    send.permuted_lengths.record_stream(current_stream)
```

开关是 `TORCHREC_KVZCH_SIDE_STREAM_OUTPUT_ENCODE=1`（`comm_ops.py:320`、`dist_data.py:2463`）。跳过条件在 `_precompute_send_skip_reason`（`dist_data.py:2492-2507`）：world size ≤ 1、rows 需要梯度、variable batch、stochastic rounding（`_rounding_mode == 3`，因为会消耗随机状态）。

`SeqA2APrecomputedSend.mismatch()`（`comm_ops.py:2464-2495`）在真正使用时**逐项校验**：rows 的 `data_ptr/shape/stride/dtype`、lengths 的 `data_ptr/shape/stride`、recat 的**源张量身份**、codecs 身份。任何一项不符就放弃预计算（`dist_data.py:2524-2531`）。

【源码确认】注释解释为什么 recat 用源张量身份比较：前向每次都用 `invert_permute` 重建 forward recat，它是同一个从不被修改的源张量的确定性函数（`comm_ops.py:2472-2477`）。

### 7.4 通信与计算的典型重叠点

| 重叠 | 实现 |
| --- | --- |
| splits a2a 与上一段计算 | `SplitsAllToAllAwaitable` 构造即发起 `async_op=True`（`dist_data.py:712-717`），`.wait()` 推迟到需要 splits 时 |
| KJT tensors a2a | 同样构造即发起，`_wait_impl` 才 wait（`dist_data.py:1101-1102`） |
| pooled/sequence 输出 a2a | Req/Wait 拆分：Req 在 `output_dist` 中发起，Wait 在 `awaitable.wait()` 中收尾 |
| 多个 shard 的输出 | `EmbeddingBagCollectionAwaitable` 逐个 `w.wait()`（`embeddingbag.py:557-565`），前面的 awaitable 已经完成 |
| Triton kernel 与 NCCL | `lookup.wait_for_forward()` 用 CUDA event 保证 Triton kernel 完成后再进 NCCL（`embeddingbag.py:2199-2205`） |

【设计推断】整体思路是"**尽量早发起、尽量晚 wait**"。`KJTAllToAllTensorsAwaitable.clear_inputs()` 是这套思路的极端形式：wait 之后立刻 `storage().resize_(0)` 归还显存（`dist_data.py:1060-1070`）。

### 7.5 常见死锁 / 串扰风险与规避

| 风险 | 症状 | 代码中的规避 |
| --- | --- | --- |
| 不同 rank 集合通信顺序不一致 | NCCL hang / 静默损坏 | collective tag 校验（`dist_data.py:797-835`）；融合 splits 减少通信次数（`embedding_sharding.py:961-1134`） |
| 某个 rank 提前退出 | peers 卡在 broadcast | `init_collective_validation` 要求 env 全 rank 一致（`collective_utils.py:254-256`）；JK 失败 fail-closed（`collective_utils.py:232-240`） |
| NCCL 超时后继续用脏数据 | "int32 overflow on garbage data" | `_check_pg_for_nccl_error` 在 `.tolist()` 之后立刻查（`dist_data.py:788`） |
| 跨流张量提前释放 | 数值随机错误 | `record_stream`（见 §7.2）；sequence 反向由 `TORCHREC_SEQ_A2A_BWD_RECORD_STREAM` 兜底 |
| 进程组构造不是集合调用 | 建组时 hang | `intra_and_cross_node_pg` 遍历所有组 + barrier（`comm.py:373-395`） |
| 2D 节点组不能整除分片组 | 计划无法放置 | `raise ValueError` 而非 assert（`comm.py:463-469`） |
| splits 与 tensors 阶段混用不同 PG | 语义错乱 | 每个 awaitable 持有自己的 `self._pg`（`dist_data.py:922-923`、`dist_data.py:1154-1155`） |

---

## 8. 通信量分析与瓶颈定位

### 8.1 通信量公式

设 world size `W`，本地 batch `B_local`，全局 batch `B_global = Σ B_r`，本 rank 持有表的维度和 `D_local_sum`，全局维度和 `D_global_sum`。

| 场景 | 发送量 | 依据 |
| --- | --- | --- |
| 输入 splits a2a | `W × k` 个元素（`k` 张量个数：2，含权重 3，VBE 再 +1），4~8 B/元素 → 可忽略 | `dist_data.py:704-717` |
| 输入 tensors a2a | `Σ_r lengths 元素数 + values 元素数`；values ≈ `B_local × F × L̄ × 8 B`（`F` 特征数、`L̄` 平均每样本 id 数） | `dist_data.py:1037-1044`【设计推断】 |
| pooled TW a2a | `input_split[r] = D_local_sum × B_r`，`output_split[r] = B_local × D_r`；发送量 = `D_local_sum × B_global` | `comm_ops.py:1839-1842` |
| pooled RW reduce-scatter | 输入 `num_buckets(=W) × B_local × D`，输出 `B_local × D`；通信量 ≈ `(W-1)/W × 输入` | `dist_data.py:2119-2123` |
| sequence a2a | splits 已在 `All2All_Seq_Req.forward` 乘以 `D`，量级同 pooled 但按实际 id 数计 | `comm_ops.py:2547-2549` |
| TWRW / GRID | intra RS ≈ `D × B × (local_size-1)/local_size`；cross a2a ≈ `D_local_sum × B_cross` | `twrw_sharding.py:1126-1129`【设计推断】 |

TWRW/GRID 的收益在于把大流量留在节点内（NVLink），跨节点只传聚合后的结果。

### 8.2 量化后的通信量

量化只影响**输出侧**的三类通信（§6.1）。量化后的 split 为 `codecs.forward.calc_quantized_size(D_local_sum_padded × B_r, ctx)`（`comm_ops.py:1830-1836`）：`fp16` 时每元素 2 B，通信量减半；`int8` 还要加每行 8 字节 qparams。

【待验证】实际收益取决于量化 kernel 自身耗时是否吃掉带宽收益——需要用 profiler 对比 `## All2All_Pooled_fwd ##` 与 encode/decode kernel 的耗时。

### 8.3 用 EmbeddingEvent trace 定位

`EmbeddingEvent`（`types.py:165-176`）定义了五个 trace 事件：

```python
KJT_SPLITS_DIST  = "splits_dist"
KJT_TENSORS_DIST = "tensors_dist"
LOOKUP           = "lookup"
OUTPUT_DIST      = "output_dist"
OUTPUT_DIST_WAIT = "output_dist_wait"   # 注释：用于把反向通信事件关联回前向事件
```

`maybe_annotate_embedding_event(event, module_fqn, sharding_type)`（`utils.py:894-904`）在两者都非 None 时返回 `record_function(f"[{event.value}]_[{module_fqn}]_[{sharding_type}]")`，否则 `nullcontext()`。

发射位置：

| 事件 | 位置 |
| --- | --- |
| `KJT_SPLITS_DIST` | `embeddingbag.py:2105-2110`（包住 `input_dist(features_by_shard)`）；sequence 侧 `embedding.py:1729-1730`；`mc_modules.py:936-937` |
| `KJT_TENSORS_DIST` | `embedding_sharding.py:1111-1113`（包住 `KJTAllToAllTensorsAwaitable(...)` 构造，注释说明因为构造时才发起通信） |
| `LOOKUP` | `embeddingbag.py:2192-2196`；`embedding.py:1826-1827` |
| `OUTPUT_DIST` | `embeddingbag.py:2219-2220`；`embedding.py:1846-1847` |
| `OUTPUT_DIST_WAIT` | `embeddingbag.py:494-499`、`embeddingbag.py:560-565`；`embedding.py:428-429`；`embedding_sharding.py:936-940` |

**定位步骤**【设计推断】：

1. 在 Chrome trace 里按 `[splits_dist]_[<fqn>]_[<sharding>]` 找输入分发，看 `## all2all_data:kjt splits ##`（`dist_data.py:703`）与 `## all2all_data:kjt values ##`（`dist_data.py:1036`）之间的空隙——这就是重叠不足的部分；
2. 看 `[output_dist]` 与 `[output_dist_wait]` 之间的间隔，即"通信已发起但还没被消费"的时间；
3. 找 `## All2All_Pooled_fwd ##` / `## All2All_Pooled_bwd ##`（`comm_ops.py:1857`、`comm_ops.py:2099`）评估输出通信本身耗时；
4. 反向通信靠 `OUTPUT_DIST_WAIT` 事件与前向对齐（这正是该事件存在的理由，`types.py:174-176`）。

| 前向 | 同步路径 `*_sync` | 输出通信 | 反向 |
| --- | --- | --- | --- |
| `all2all_pooled` | `all2all_pooled`（`:972`） | `All2All_Pooled_fwd`（`:1857`） / `All2All_Pooled_bwd`（`:2099`） | 同名 bwd |
| `variable_batch_alltoall_pooled` | `:1140` | `Variable_Batch_All2All_Pooled_fwd`（`:2210`） / `_bwd`（`:2370`） | 同名 bwd |
| `alltoall_sequence` | `all2all_sequence_permute`（`:1267`）+ `all2all_sequence`（`:1311`） | `All2All_Seq_fwd_permute`（`:2397`）+ `All2All_Seq_fwd`（`:2602`） | `All2All_Seq_bwd`（`:2757`）+ `All2All_Seq_bwd_permute`（`:2660`） |
| `all2allv` | — | `All2Allv_fwd`（`:2848`） | `All2Allv_bwd`（`:2933`） |
| `reduce_scatter_pooled` | `reduce_scatter`（`:1379`） | `ReduceScatter_fwd`（`:2968`） | `ReduceScatter_bwd (all_gather)`（`:3047`） |
| `reduce_scatter_base_pooled` | `reduce_scatter_base`（`:1441`） | `ReduceScatterBase_fwd (tensor)`（`:3074`） | `ReduceScatterBase_bwd (all_gather)`（`:3142`） |
| `all_gather_base_pooled` | `all_gather_base`（`:1499`） | `AllGatherBase_fwd (into_tensor)`（`:3170`） | `AllGatherBase_bw (reduce_scatter_tensor)`（`:3238`） |
| `reduce_scatter_v_pooled` | `reduce_scatter_v`（`:1581`）/ `(AllToAllSingle)`（`:1590`） | `ReduceScatterV_fwd (tensor)`（`:3271`）/ `ReduceScatterV_fwd`（`:3279`） | `ReduceScatterV_bwd (all_gather)`（`:3351`）/ `(all_gather_v)`（`:3359`） |

（行号均为 `comm_ops.py`）

### 8.4 额外定位手段

- **collective sequence number**：`SplitsAllToAllAwaitable._get_work_sequence_number()`（`dist_data.py:719-726`）读 `dist.Work._get_sequence_number()`，在 tag 不匹配事件里输出（`dist_data.py:763`）。【源码确认】注释提醒 "The PG counter may already include later collectives"（`dist_data.py:723`）。
- **事件日志**：`EventLoggingHandler.log_event(component=INPUT_DIST, event_name="SplitsAllToAllAwaitable.collective_tag_mismatch", ...)`（`dist_data.py:747-769`）。
- **通信计数器**：`@EventLoggingHandler.event_logger(TorchrecComponent.INPUT_DIST, n=1000, add_wait_counter=True)` 装饰 `TwSparseFeaturesDist.forward`（`tw_sharding.py:305-307`）与 `RwSparseFeaturesDist.forward`（`rw_sharding.py:497-499`），`OUTPUT_DIST` 同理（`tw_sharding.py:366-368`、`rw_sharding.py:579-581`）。`add_wait_counter=True` 意味着会统计 wait 次数。
- **溢出调试**：`TORCHREC_OVERFLOW_DEBUG=1` 打开 `_check_int_overflow`（`dist_data.py:167`），在 8 处埋点打印 `max/min/values` 并在越界时 `raise RuntimeError`（`dist_data.py:227-235`）。

---

## 9. 边界条件与异常处理

### 9.1 world_size ≤ 1 短路

| 入口 | 行为 |
| --- | --- |
| `alltoall_pooled` | `NoWait(permuted(a2a_pooled_embs_tensor))`（`comm_ops.py:833-834`） |
| `variable_batch_alltoall_pooled` | `NoWait(a2a_pooled_embs_tensor)`（`comm_ops.py:1047-1048`） |
| `alltoall_sequence` | `NoWait(a2a_sequence_embs_tensor)`（`comm_ops.py:1225-1226`） |
| `reduce_scatter_pooled` | `NoWait(inputs[group.rank()])`（`comm_ops.py:1355-1356`） |
| `reduce_scatter_base_pooled` / `reduce_scatter_v_pooled` / `all_gather_base_pooled` | `NoWait(input)`（`comm_ops.py:1418-1419`、`1539-1540`、`1480-1481`） |
| `KJTAllToAllSplitsAwaitable` / `KJTAllToAllTensorsAwaitable._wait_impl` | 前者直接 `return`（`dist_data.py:1184-1185`）；后者 `self._input.sync(); return self._input`（`dist_data.py:1094-1096`） |

### 9.2 空张量 / 零特征

- sequence a2a：`local_T == 0` 时跳过 permute（`comm_ops.py:2396`、`comm_ops.py:1266`、`comm_ops.py:1292-1294`）；
- `_get_recat`：`local_split == 0` 返回 `None`（`dist_data.py:517-518`）；
- Triton recat：`batch_size == 0 or total == 0` 直接返回空输出（`pooled_recat.py:132-133`）；
- `rank_major_to_batch_major` 前置断言：`flat.is_cuda`、`dim()==1`、`is_contiguous()`、`len(padded_dims)==len(dims)`、所有 `p >= d`、`flat.numel() == batch_size * sum(padded_dims)`（`pooled_recat.py:126-129`）。

### 9.3 断言与显式报错

| 检查 | 位置 |
| --- | --- |
| `B_global == sum(batch_size_per_rank)` | `comm_ops.py:1798`、`comm_ops.py:925` |
| `sum(dim_sum_per_rank) == D_global_sum` | `comm_ops.py:2024` |
| `column_permute` 与 `column_map` 必须成对 | `comm_ops.py:827-828` |
| `B_global % pg.size() == 0`（未给 `batch_size_per_rank` 时） | `dist_data.py:1745-1748` |
| `len(splits) == pg.size()` | `dist_data.py:1467`（`torch._check`） |
| stagger 必须整除 num_splits | `dist_data.py:1468` → `_check_stagger`（`dist_data.py:303-308`） |
| `reduce_scatter_base` 输入行数整除 world size | `comm_ops.py:3070`、`comm_ops.py:1437` |
| collective tag 超出 splits dtype 范围 | `dist_data.py:654-659` |
| 未注册的 PG 调 `is_fake_pg` | `comm_ops.py:903-911` |
| 折叠 row permute 后走反向 | `raise RuntimeError`（`comm_ops.py:2729-2733`） |
| int32 溢出（offset） | `dist_data.py:416-423`、`dist_data.py:347-389` |
| `local_size <= 0` 或 `local_rank` 越界 | `comm.py:60-64` |
| 2D 节点组不整除分片组 | `comm.py:463-469` |
| `TORCHREC_RESOLVED_POD_SIZE` 非正整数 | `comm.py:251-259` |
| world size 不是拓扑组倍数 | `comm.py:321-324` |

### 9.4 降级与警告（不抛错）

- **拓扑推断**：`get_local_size` / `get_local_rank` 环境变量缺失 → 退化（`comm.py:152-157`、`comm.py:189-196`）；`get_topology_group_world_size` 未设 pod size → 退化为 `local_world_size` 并 warning（`comm.py:312-316`）；进程组销毁失败 → warning（`comm.py:104-111`）。
- **通信安全检查**：`_check_pg_for_nccl_error` 拿不到 cuda backend（CPU 机器）→ `log_api_usage_once` 后返回（`dist_data.py:136-144`），backend 没有 `get_error` → 直接返回（`dist_data.py:145-146`）；事件日志失败 → `logger.exception` 但不吞掉调用方的诊断异常（`dist_data.py:770-774`）。
- **可选依赖**：`_safe_tolist` / `_cuda_to_cpu_safe` / `logging_handlers` 导入失败 → 提供 fallback（`dist_data.py:65-84`、`dist_data.py:102-117`）。
- **量化精度不被后端支持** → 自动降级并 warning（`fbgemm_qcomm_codec.py:226-249`）。

### 9.5 torch.compile / export 特殊路径

| 场景 | 处理 |
| --- | --- |
| Dynamo 编译期 | 走 `*_sync` + functional collectives（`comm_ops.py:109-111`、`comm_ops.py:3371-3408`） |
| Dynamo + fake PG | 用 `input_tensor[:n//2].repeat(2)` 之类构造假输出（`dist_data.py:679-688`、`dist_data.py:1000-1018`、`comm_ops.py:1141-1150`） |
| unbacked symint | `torch._check_is_size` 逐值标注（`dist_data.py:875-878`、`dist_data.py:1269-1279`）；`_split_1d_cat_2d` custom op（`comm_ops.py:1011-1013`） |
| tag / NCCL 检查 | 编译期跳过（`dist_data.py:800-808`、`dist_data.py:134-135`） |
| `lru_cache` recat | 编译期无缓存收益（`dist_data.py:498-500`） |
| `is_non_strict_exporting` | 关闭 Triton recat 与 codec 融合算子（`comm_ops.py:1972-1973`、`comm_ops.py:254-259`） |

---

## 10. 关键源码索引表

### 10.1 `torchrec/distributed/comm_ops.py`

| 行号 | 符号 | 说明 |
| --- | --- | --- |
| 45-70 | `_permute_2D_sparse_data` | fbgemm 或 Triton 的 permute 分派 |
| 83-91 | `GRADIENT_DIVISION` / `USE_*` | 全局开关 |
| 151-156 | `torchrec_use_sync_collectives` | 同步 collectives 上下文 |
| 159-200 | `_is_fp8_rowwise_padding_enabled` / `_qcomm_split_alignment` / `_qcomm_padded_splits` / `_pad_splits` / `_strip_splits` | 量化对齐 |
| 227-260 | `PooledAllToAllLayout` / `_pooled_codec_op` | codec 融合算子契约 |
| 263-316 | `_COLUMN_PERMUTE_BUFFERS` / `_column_permute_map` / `_apply_column_permute` | 列重排 |
| 319-325 | `SEQ_PERMUTE_BEFORE_DECODE_ENV` / `SIDE_STREAM_OUTPUT_ENCODE_ENV` / `SEQ_A2A_BWD_RECORD_STREAM_ENV` | 环境变量 |
| 336-372 | `Comm` | 通信原语抽象（分配策略 / 内存位置） |
| 375-428 | `Request` | 请求对象，dummy tensor 建图 |
| 432-642 | `All2AllPooledInfo` / `VariableBatchAll2AllPooledInfo` / `All2AllSequenceInfo` / `All2AllVInfo` / `ReduceScatterInfo` / `ReduceScatterBaseInfo` / `AllGatherBaseInfo` / `ReduceScatterVInfo` / `All2AllDenseInfo` | 通信元数据 |
| 662-754 | `All2AllSingle` / `DefaultAllocMixin` / `DefaultAll2AllSingle` | 可替换的 a2a 后端 |
| 757-894 | `alltoall_pooled` | 入口（含 TPU uneven 分支） |
| 897-911 | `pg_name` / `is_fake_pg` | functional collectives 辅助 |
| 914-1031 | `all2all_pooled_sync` | 同步路径 |
| 1034-1173 | `variable_batch_alltoall_pooled(_sync)` | VBE a2a |
| 1176-1326 | `alltoall_sequence(_sync)` | sequence a2a |
| 1329-1609 | `reduce_scatter_pooled` / `_base` / `_v` 及 sync；`1454-1509` `all_gather_base_pooled` / sync；`1612-1672` `reduce_scatter_v_per_feature_pooled` | RS / AG 家族入口 |
| 1680-1729 | `_recat_pooled_embedding_grad_out` | 反向列重排 |
| 1732-1760 | `_recat_seq_embedding` | 【待验证】当前无调用点 |
| 1763-1777 | `_decode_grad` | 反向 decode + 梯度除法 |
| 1780-2112 | `All2All_Pooled_Req` / `_Wait` | 核心 pooled a2a |
| 2115-2383 | `Variable_Batch_All2All_Pooled_Req` / `_Wait` | VBE |
| 2386-2529 | `_seq_a2a_permute_and_encode` / `SeqA2APrecomputedSend` / `precompute_seq_a2a_send` | 侧流预计算 |
| 2532-2772 | `All2All_Seq_Req` / `_Req_Wait` | sequence a2a |
| 2775-2828 | `_select_encoded_rows` / `fold_row_permute_into_seq_decode` | MX4 行选择折叠 |
| 2831-2944 | `All2Allv_Req` / `_Wait` | all2allv |
| 2947-3368 | `ReduceScatter*` / `AllGatherBase*` | RS / AG 家族 |
| 3371-3408 | `AllToAllSingle` | functional a2a autograd 包装 |
| 3412-3527 | `torchrec::reduce_scatter_tensor` / `all_gather_into_tensor` | custom op + autograd |
| 3530-3577 | `torchrec::_split_1d_cat_2d` | 编译期 split+cat |

### 10.2 `torchrec/distributed/dist_data.py`

| 行号 | 符号 |
| --- | --- |
| 125-156 | `_check_pg_for_nccl_error` |
| 170-195 | `_safe_tolist_2d` |
| 198-242 | `_check_int_overflow` |
| 245-300 | `_get_recat_data` / `_get_recat_tensor` / `_get_recat_data_cached` |
| 303-316 | `_check_stagger` / `_normalize_recat_device` |
| 319-475 | `_apply_variable_batch_per_rank(_tensor)_if_needed` |
| 478-544 | `_get_recat` |
| 617-880 | `SplitsAllToAllAwaitable`（含 tag 校验、事件日志） |
| 883-1120 | `KJTAllToAllTensorsAwaitable` |
| 1123-1293 | `KJTAllToAllSplitsAwaitable` |
| 1296-1401 / 1404-1507 | `KJEAllToAll` / `KJTAllToAll` |
| 1510-1572 | `KJTOneToAll` |
| 1575-1608 / 1611-1785 | `PooledEmbeddingsAwaitable` / `PooledEmbeddingsAllToAll` |
| 1788-1963 | `VariableBatchPooledEmbeddingsAllToAll` |
| 1966-2112 | `EmbeddingsAllToOneReduce` / `EmbeddingsAllToOne` / `SeqEmbeddingsAllToOne` |
| 2114-2187 / 2190-2259 | `PooledEmbeddingsReduceScatter` / `VariableBatch...ReduceScatter` |
| 2262-2312 | `PooledEmbeddingsAllGather` |
| 2315-2358 / 2374-2617 | `SequenceEmbeddingsAwaitable` / `SequenceEmbeddingsAllToAll` |
| 2620-2731 | `JaggedTensorAllToAll` |
| 2734-2989 | `TensorAllToAll*` / `TensorValuesAllToAll` |

### 10.3 其他文件

| 文件:行号 | 内容 |
| --- | --- |
| `distributed/comm.py:34-120` / `:131-216` | `override_local_topology`；`get_local_size` / `get_local_rank` / `get_group_rank` / `get_num_groups` |
| `distributed/comm.py:232-325` | pod size / 拓扑组宽度 |
| `distributed/comm.py:328-397` / `:400-521` | `intra_and_cross_node_pg` / `intra_and_cross_node_pg_2D` |
| `distributed/collective_utils.py:27-74` / `:89-218` / `:221-275` | `invoke_on_rank_and_broadcast_result` / `create_on_rank_and_share_result`（/dev/shm） / collective validation 开关 |
| `distributed/_collective_tag.py:27-114` | tag 序列化与哈希 |
| `distributed/fbgemm_qcomm_codec.py:29-127` / `:130-253` | `CommType` / `QCommsConfig`；`get_qcomm_codecs(_registry)` |
| `distributed/types.py:165-176` / `:233-360` / `:367-393` | `EmbeddingEvent`；codec 接口 / `CommOp`；`Awaitable` / `NoWait` |
| `distributed/pooled_recat.py:104-154` | `rank_major_to_batch_major`（Triton recat） |
| `sparse/triton_quantized_comm.py:170-393` | Triton 量化 custom ops |
| `sparse/jagged_tensor.py:3486-3609+` | `dist_labels` / `dist_splits` / `dist_tensors` / `dist_init` |
| `distributed/embedding_sharding.py:280-449` / `:782-818` / `:898-1134` | bucketize；sharding context 传递；`KJTListSplitsAwaitable` / `FusedKJTListSplitsAwaitable` |
| `distributed/sharding/tw_sharding.py:284-422` | `TwSparseFeaturesDist` / `TwPooledEmbeddingDist` |
| `distributed/sharding/rw_sharding.py:487-627` | `RwSparseFeaturesDist` / `RwPooledEmbeddingDist` |
| `distributed/sharding/twrw_sharding.py:1060-1188` | TWRW 两级输出通信 |
| `distributed/sharding/grid_sharding.py:501-665` | GRID 两级输出通信 |
| `distributed/ddp_comm_hooks.py:41-146` | fp16/bf16 stream 压缩 hook |
| `distributed/model_parallel.py:190-320` | DDP 包装与 comm hook 注册 |
| `distributed/model_parallel.py:1749-1841` | fused optimizer 的 all-reduce hook |
| `distributed/planner/planners.py:895-929` | `collective_plan`（rank0 + broadcast） |
| `distributed/utils.py:894-904` | `maybe_annotate_embedding_event` |
| `torchrec/streamable.py:16-28` | `Multistreamable` |

---

## 11. 待验证问题

1. **`_recat_seq_embedding`（`comm_ops.py:1732-1760`）当前是否有调用点？** 全仓 grep 只匹配到定义处，未见调用。可能是历史遗留死代码，需要确认是否可删除。
2. **`GRADIENT_DIVISION=True` 与 DDP 的 all-reduce 语义是否始终一致？** `comm_ops.py:82` 标注了 "NE Parity Backward compatibility" TODO。开启/关闭对收敛性的影响需要实机验证；`tests/test_comm.py` 的各测试是否覆盖 `GRADIENT_DIVISION=False` 分支，尚未逐个核对。
3. **`TORCHREC_SEQ_A2A_BWD_RECORD_STREAM` 默认关闭是否有已知问题？** 注释（`comm_ops.py:2639-2642`）说明不开启时 allocator 可能复用集合通信仍在使用的内存（尤其 expandable segments）。默认关闭可能意味着当前部署环境不会触发，但需要在大规模 + expandable segments 配置下实测。
4. **量化通信的实际净收益。** `int8`（每行 +8 字节 qparams）、`fp8`（需 row_dim 对齐 + padding）、`mx4`（每 32 元素 +1 字节）的理论带宽收益见 §6.3，但 encode/decode kernel 耗时与通信耗时需要 profiler 实测对比。
5. **`FusedKJTListSplitsAwaitable` 在 tag 校验开启时的开销。** tag parts 数量随模块数线性增长（`embedding_sharding.py:1034-1063`），超宽模型下 blake2b 的 host 侧耗时需要测量。
6. **`get_local_size` 默认值 8 的合理性。** 若启动器未设 `LOCAL_WORLD_SIZE` 且 world size 不是 8 的倍数，会退化到 `world_size`（即视为单节点），TWRW/GRID 的 intra/cross 分组随之改变。是否有启动期校验待确认。
7. **`All2Allv_Req` / `All2Allv_Wait`（`comm_ops.py:2831-2944`）的实际使用者。** 本次未追踪到 dist_data / sharding 中的调用点，其 codec 调用只传一个参数（`comm_ops.py:2845`、`comm_ops.py:2877`），与其它路径的 `(tensor, ctx)` 签名不一致，需确认是否有外部调用方。
8. **TPU uneven all-to-all 分支**（`comm_ops.py:849-877`、`dist_data.py:971-988`、`dist_data.py:1910-1939`）在本仓库的可用性——依赖 `torchrec.experimental.torch_tpu.uneven_all_to_all`，未在本次阅读中展开。
9. **Fake PG 下的 `repeat(2)` 构造**（`dist_data.py:686-688`、`dist_data.py:1016-1018`）只是形状占位，是否会影响 `torch.compile` 产物的数值正确性测试覆盖，需确认。
10. **`override_local_topology` 的实际使用场景**（`comm.py:34-120`）——看起来是测试/模拟用途，是否有生产路径依赖待确认。

---

## 附：一次迭代的通信时序（简化）

```mermaid
sequenceDiagram
    participant M as 主计算流
    participant PG as ProcessGroup(NCCL)
    M->>PG: splits a2a（等分, async）
    M->>M: wait() → output_splits / stride_per_rank
    M->>PG: tensors a2a × k（不等分, async）
    M->>M: wait() → dist_init + recat → KJT → lookup
    M->>PG: All2All_Pooled_Req.forward → a2a(async)
    M->>M: wait() → All2All_Pooled_Wait.forward（decode + split + cat）
    M->>M: 稠密层前向 + loss
    M->>PG: All2All_Pooled_Wait.backward（recat + 反向 a2a）
    M->>M: All2All_Pooled_Req.backward（wait + decode + div_(W)）
    M->>PG: 稠密梯度 DDP all_reduce
```
