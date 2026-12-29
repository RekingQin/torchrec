# 训练流水线与计算/通信重叠（Train Pipeline & Compute/Comm Overlap）

> 分析基准：仓库 `/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 标签约定：【源码确认】【运行验证】【设计推断】【待验证】。
> 本机环境缺少 `fbgemm_gpu`（`python -c "import torchrec"` 在 `torchrec/distributed/types.py:32` 报 `ModuleNotFoundError: No module named 'fbgemm_gpu'`），因此**本文没有任何结论来自运行验证**；涉及运行期行为的一律标【设计推断】或【待验证】。
> 模块级细节（每个类的完整 API、逐文件符号表）见 [../modules/distributed-train-pipeline.md](../modules/distributed-train-pipeline.md)，本文只讲"为什么这么设计"和"跨模块的时序契约"。

---

## 1. 为什么需要流水线

### 1.1 一个训练 step 的三类开销

推荐系统模型（DLRM 类）的一个 step 里存在三段彼此独立、可以并行的开销：

| 段 | 做什么 | 天然的执行体 | 典型瓶颈 |
| --- | --- | --- | --- |
| ① H2D 拷贝 | dataloader 产出的 batch（pinned CPU memory）搬到 GPU | 拷贝引擎（DMA），不占 SM | PCIe 带宽 |
| ② `input_dist` | `ShardedModule.input_dist()`：先 all-to-all 交换 splits（长度信息），再 all-to-all 交换 values/lengths/weights 实际数据 | NCCL 内部 stream，不占 SM | 网络带宽 / 跨节点延迟 |
| ③ 计算 | embedding lookup（TBE kernel）→ output_dist all-to-all → dense forward/backward → optimizer | SM | 算力 |

【源码确认】`TrainPipelineSparseDist` 的类文档把这三段直接写成了三条 CUDA stream（`torchrec/distributed/train_pipeline/train_pipelines.py:739-741`）：

```
stage 3: forward, backward - uses default CUDA stream
stage 2: ShardedModule.input_dist() - uses data_dist CUDA stream
stage 1: device transfer - uses memcpy CUDA stream
```

【源码确认】`torchrec/distributed/train_pipeline/types.py:119-164` 的 `PipelinePhase` 枚举把一个 step 拆得更细，是理解"哪些阶段可移动"的最好索引：`COPY_BATCH_TO_DEVICE` → `INPUT_POST_PROC` → `INPUT_SPLITS_DIST` → `INPUT_DATA_DIST` → `EMBEDDING_LOOKUP` → `EMBEDDING_OUTPUT_DIST` → `DENSE_FORWARD` → `DENSE_BACKWARD` → `EMBEDDING_GRAD_DIST` → `EMBEDDING_BACKWARD` → `EMBEDDING_UPDATE` → `DENSE_OPTIMIZER_STEP`。**流水线做的事，本质就是把这个列表里的阶段重新排布到不同 stream / 不同 step 上**。

### 1.2 串行 vs 重叠

朴素串行执行（每个 step 内三段首尾相接）：

```mermaid
sequenceDiagram
    autonumber
    participant H as Host (dataloader)
    participant G as GPU 单 stream
    Note over H,G: step i
    H->>G: next() 阻塞取 batch i
    G->>G: H2D copy batch i
    G->>G: input_dist splits a2a (batch i)
    G->>G: input_dist tensor a2a (batch i)
    G->>G: emb lookup + output_dist + dense fwd
    G->>G: backward
    G->>G: optimizer.step()
    Note over H,G: step i+1（GPU 在 H2D/a2a 期间空转）
    H->>G: next() 阻塞取 batch i+1
    G->>G: H2D copy batch i+1
```

`TrainPipelineSparseDist` 的稳态（`batches[0]=i`、`batches[1]=i+1`、`batches[2]=i+2`）：

```mermaid
sequenceDiagram
    autonumber
    participant H as Host (dataloader)
    participant MC as memcpy stream
    participant DD as data_dist stream
    participant CT as default / compute stream
    Note over MC,CT: step i 稳态，batches 依次为 i / i+1 / i+2
    H->>MC: enqueue_batch → next() batch i+2
    MC->>MC: H2D copy batch i+2 (non_blocking)
    CT->>CT: zero_grad
    CT->>DD: _wait_for_batch: current.wait_stream(data_dist)
    DD->>MC: start_sparse_data_dist: data_dist.wait_stream(memcpy)
    DD->>DD: input_dist splits a2a (batch i+1)
    CT->>CT: forward(batch i)：PipelinedForward 消费 i 的 tensor request
    DD->>DD: wait_sparse_data_dist：splits.wait() → 发起 tensor a2a (i+1)
    CT->>CT: backward(batch i) + emb fused update
    CT->>CT: optimizer.step()
    Note over MC,CT: step i+1 复用同一套 stream，i+1 已在 data_dist 上就绪
```

关键差异有三点：

1. **H2D 提前一个 step**：batch `i+2` 的拷贝在 step `i` 内就下发，与 step `i` 的 forward/backward 抢的是 PCIe 与 SM 的不同资源。
2. **`input_dist` 提前一个 step 且拆成两半**：`start_sparse_data_dist` 只发起 splits a2a（`train_pipelines.py:1465-1489`），真正的 tensor a2a 要等 `wait_sparse_data_dist` 里 `awaitable.wait()` 才发起（`torchrec/distributed/train_pipeline/utils.py:363-366`）。两半之间正好夹着 forward，让 tensor a2a 与 forward compute 重叠。
3. **语义不变**：batch `i` 的 forward 仍然读到"上一 step 的 optimizer 已更新完"的权重，所以 loss 轨迹与同步训练一致。

【源码确认】`PrefetchTrainPipelineSparseDist.progress` 的注释把这个"两半夹 forward"的意图写得很直白（`train_pipelines.py:2772-2776`）：

> Wait for sparse data dist for batch i+1 ... By doing this **BEFORE forward**, the tensor data transfer overlaps with forward compute.

### 1.3 重叠生效的前提

【源码确认】`train_pipelines.py:743-748` 声明了 `TrainPipelineSparseDist` 的硬前提：

- `input_dist()` **只对调用图中的 top-level sharded module** 做——该模块的输入只能由对 batch 的 `getattr` 得到；
- 模型必须能被符号化 trace（`ShardedModule` 与 `DistributedDataParallel` 除外）。

这两条是后续所有复杂度的根源：要在 forward **之前**就发起 `input_dist`，流水线必须把 sharded module 的 forward 从模型 forward 里"摘出来"，这由 `_rewrite_model` 用 FX tracing 完成（§3.2）。

【源码确认】其余前提：

| 前提 | 位置 | 说明 |
| --- | --- | --- |
| batch 实现 `Pipelineable` | `torchrec/streamable.py:30-48` | `_to_device` 断言 `isinstance(batch, (torch.Tensor, Pipelineable))`（`utils.py:187-189`） |
| batch / module context 实现 `Multistreamable` | `torchrec/streamable.py:15-27` | `_wait_for_batch` 在 `record_stream=True` 时断言（`utils.py:243-247`） |
| 非 Dynamo 编译 | `train_pipelines.py:828-834` | `device.type == "cuda"` 时 `assert not is_torchdynamo_compiling()`——"Train Pipelines rely on cuda streams, which is not supported by Dynamo" |
| `is_pipelined` 标记 | `torchrec/distributed/types.py:1326-1327` | 由 `_rewrite_model` 翻转（`utils.py:720`），分片模块据此走不同路径 |
| 设备类型 | `train_pipelines.py:842-851` | 只有 `device.type in ["cuda", "mtia"]` 才建 stream；否则 `_memcpy_stream`/`_data_dist_stream` 为 `None`，流水线退化为串行 |

---

## 2. 流水线架构：抽象、状态机与 batch 交错

### 2.1 `TrainPipeline` 抽象契约

【源码确认】`train_pipelines.py:211-303`。整个模块只暴露一个必选方法：

```python
class TrainPipeline(abc.ABC, Generic[In, Out]):
    @abc.abstractmethod
    def progress(self, dataloader_iter: Iterator[In]) -> Out: ...
```

配套的可选契约：

| 成员 | 位置 | 用途 |
| --- | --- | --- |
| `_state: PipelineState` | `train_pipelines.py:218-221` | 训练恢复场景用；`IDLE` / `CALL_FWD` / `CALL_BWD` / `UNKNOWN`（`types.py:85-97`） |
| `supports_batch_attribution` | `train_pipelines.py:226-234` | 默认 `False`；各子类用 `type(self).progress is X.progress` 判断自己是否覆写了 `progress` |
| `_get_optimizer_context()` | `train_pipelines.py:236-240` | 梯度累积用来给 optimizer step 归属 batch |
| `get_last_processed_batch_metadata()` / `get_current_batch_index()` | `train_pipelines.py:242-256` | batch 归属（异常归因、checkpoint） |
| `sync_embeddings()` | `train_pipelines.py:258-289` | 2D sharding 下按 `index % interval_batches` 调 `DMPCollection.sync()` |
| `reset()` | `train_pipelines.py:291-303` | 换 dataloader 迭代器前丢弃在飞 batch 与 context |

【设计推断】`supports_batch_attribution` 用 `type(self).progress is Cls.progress` 而不是 `isinstance` 判断，是一个"子类覆写即失效"的保守设计：一旦有人继承并改写 `progress`，归属契约自动降级为不支持，避免给出错误的 batch 元数据。

### 2.2 batch 交错模型：一个 deque + 一个 context deque

【源码确认】`TrainPipelineSparseDist` 用两个并行 deque 承载"在飞 batch"（`train_pipelines.py:862-872`）：

```python
self._next_index: int = 0
self.contexts: Deque[TrainPipelineContext] = deque()
self._pipelined_modules: List[ShardedModule] = []
self._pipelined_postprocs: List[PipelinedPostproc] = []
self.batches: Deque[Optional[In]] = deque()
```

容量与推进：

- `fill_pipeline`（`train_pipelines.py:1042-1082`）：`len(batches) >= 2` 直接返回。冷启动时入队 batch `i`、改写模型 forward、跑完 `i` 的完整 `input_dist`（start + wait），再入队 batch `i+1`。
- `progress`（`train_pipelines.py:1116-1196`）：入口 `len == 2` → `enqueue_batch` 变 3 → 末尾 `dequeue_batch` 回 2。**稳态峰值 3 个 batch 在飞**，与 `progress` docstring 写的 "max pipelined batches == 3 (capacity)" 一致（`train_pipelines.py:1121-1125`）。
- `dequeue_batch`（`train_pipelines.py:1030-1040`）：`batches.popleft()` + `contexts.popleft()`，并在队列非空时 `_set_module_context(self.contexts[0])`——把 pipelined forward 的 context 指向"下一个要 forward 的 batch"。

各变体容量不同，但都是同一个 deque 模型：

| 变体 | `fill_pipeline` 容量 | 稳态在飞 | 位置 |
| --- | --- | --- | --- |
| `TrainPipelineBase` | 1（`_connect` 只取一个） | 2（`_cur_batch` + `next_batch`） | `train_pipelines.py:402-423, 502-575` |
| `TrainPipelineSparseDist` | 2 | 3 | `train_pipelines.py:1042-1082, 1116-1196` |
| `TrainPipelineSparseDistLite` | 1 | 2 | `train_pipelines.py:1691-1703, 1721-1772` |
| `TrainPipelineSemiSync` | 3 | 3 | `train_pipelines.py:2285-2317, 2337-2416` |
| `PrefetchTrainPipelineSparseDist` | 2 | 3 | `train_pipelines.py:2680-2716, 2733-2813` |
| `StagedTrainPipeline` | `num_stages` | `num_stages` | `train_pipelines.py:3471-3505, 3544-3614` |

### 2.3 状态机视图

```mermaid
stateDiagram-v2
    [*] --> IDLE: progress() 入口
    IDLE --> IDLE: fill_pipeline / _wait_for_batch / start_sparse_data_dist for i+1
    IDLE --> CALL_FWD: 进入 forward
    CALL_FWD --> CALL_BWD: 进入 backward
    CALL_BWD --> IDLE: optimizer.step() 与 dequeue_batch()
    IDLE --> [*]: batches 为空，抛 StopIteration
    CALL_FWD --> [*]: model.training 为 False（eval 路径，无 backward）
```

【源码确认】`_state` 只在少数位置被写入：`TrainPipelineBase` 完全不写（靠 `attributed_logger` 归属），`TrainPipelineSparseDist` 在 `progress` 里写 `IDLE`/`CALL_FWD`/`CALL_BWD`（`train_pipelines.py:1127, 1167, 1182`），`TrainPipelinePT2` 写 `IDLE`/`CALL_FWD`/`CALL_BWD`（`train_pipelines.py:656, 692, 639`）。`TrainPipelineSemiSync` 与 `EvalPipelineSparseDist` 不写。

【设计推断】`_state` 是给训练恢复（checkpoint / 故障定位）用的粗粒度标记，不是流水线的驱动状态；真正的驱动状态是 `self.batches` / `self.contexts` 两个 deque。

---

## 3. `TrainPipelineSparseDist` 实现细节

### 3.1 三条 stream

【源码确认】`train_pipelines.py:842-851`：

```python
self._memcpy_stream = torch.get_device_module(device).Stream(priority=-1)   # H2D
self._data_dist_stream = torch.get_device_module(device).Stream(priority=-1) # input_dist
# 计算走 torch.get_device_module(self._device).current_stream()（默认 stream）
```

【源码确认】两条 stream 都用 `priority=-1`（高优先级）。对比 `TrainPipelineBase` 的 `_memcpy_stream` 没有指定 priority（`train_pipelines.py:357-361`）。

【设计推断】`priority=-1` 的意图是让拷贝/通信 kernel 抢占 SM 调度，避免被长尾的 TBE kernel 饿住；但这也意味着 H2D 拷贝可能与 embedding lookup 争 PCIe——`enqueue_batch_after_forward` 选项正是为此而生（见 §3.6）。

【源码确认】stream 上下文管理器按设备类型选择：`torch.get_device_module(self._device).stream` 用于 cuda/mtia，否则退回 `torch.cuda.stream`（`train_pipelines.py:836-840`）。

### 3.2 forward 如何被改写：`_rewrite_model`

【源码确认】`torchrec/distributed/train_pipeline/utils.py:605-770`。流程：

1. **解包 DMP**：`if isinstance(model, DistributedModelParallel): model = model.module`（`utils.py:639-640`）。
2. **收集 sharded module**：`named_modules()` 里 `isinstance(m, ShardedModule)` 的全部记入 `sharded_modules: Dict[fqn, ShardedModule]`（`utils.py:643-646`）。
3. **FX trace**：`Tracer(leaf_modules=_get_leaf_module_names(model))`，`concrete_args` 由 batch 的 `to_proxy()` / `to_proxy_tuple(model)` 提供（`utils.py:649-680`）。`_get_leaf_module_names`（`tracing.py:724-797`）只下钻到"含 ShardedModule 的最小深度"，其余模块当 leaf，除非标了 `_is_pytorch_fx_traceable = True`。
4. **筛 top-level sharded module**：遍历 `graph.nodes`，只处理 `node.op == "call_module" and node.target in sharded_modules`（`utils.py:698-701`）；用 `NodeArgsHelper.get_node_args`（`tracing.py:694-721`）把每个入参回溯成一条 `ArgInfo` 步骤链，只有 `num_found == total_num_args` 才算可流水线化（`utils.py:711-715`）。
5. **替换 forward**（`utils.py:715-730`）：

```python
original_forwards.append(child.forward)
child.is_pipelined = True          # 翻转 types.py:1327 的标记
child.forward = pipelined_forward(node.target, arg_info_list, child, context, dist_stream)
```

6. **JIT（可选）**：`apply_jit=True` 时对不含 ShardedModule 的子树 `torch.jit.script`（`utils.py:743-748`、`utils.py:531-557`）。
7. **诊断**：不可流水线化的模块连同原因（`PipeliningDiagnosticReason`，`types.py:167-199`）交给 `log_pipeline_module_info`（`utils.py:750-762`）。

【源码确认】`_pipelined_forward_type` 是类属性，各变体通过覆写它切换 forward 语义（`train_pipelines.py:778`）：

| 变体 | `_pipelined_forward_type` | 语义 |
| --- | --- | --- |
| `TrainPipelineSparseDist` | `PipelinedForward`（`train_pipelines.py:778`） | forward 时才 `wait()` tensor request 并调 `compute_and_output_dist` |
| `TrainPipelineSemiSync` | `EmbeddingPipelinedForward`（`train_pipelines.py:2226`） | lookup 已提前做完，forward 只 `wait()` `embedding_a2a_requests`，并 `detach` embedding |
| `TrainPipelineFusedSparseDist` | `InSyncEmbeddingPipelinedForward`（`train_pipelines.py:1869`） | 同上，但不做 detach（保留 fused-TBE 的反向） |
| `PrefetchTrainPipelineSparseDist` | `PrefetchPipelinedForward`（`train_pipelines.py:2632`） | 从 `module_input_post_prefetch` 取已 prefetch 的输入 |

【源码确认】`_rewrite_model` 之后还要覆盖 `input_dist` 的内部 forward，才能把 splits 集合通信融合掉：`_override_input_dist_forwards` 把每个 `input_dist._dist.forward` 换成 `KJTAllToAllForward`（`utils.py:773-803`；实现在 `runtime_forwards.py:501-562`，返回 `KJTSplitsAllToAllMeta`）。这一步在 `_pipeline_model` 末尾、**第一次 `start_sparse_data_dist` 之后**调用（`train_pipelines.py:1246-1249`），注释明确要求 "this can only be called after the input dists are initialized"（`utils.py:777-778`）。

【源码确认】`detach()` / `attach()` 是 `_rewrite_model` 的逆操作：`_pipeline_detach_model` 还原 `mod.forward`、`kjt_dist.forward`，并用路径感知的 `rpartition(".")` 把 `PipelinedPostproc` 换回原模块（`utils.py:560-602`）。`TrainPipelineSparseDist.detach`/`attach` 在 `train_pipelines.py:925-973`。

### 3.3 context 如何在 step 间传递

【源码确认】`TrainPipelineContext` 的字段（`torchrec/distributed/train_pipeline/pipeline_context.py:39-89`）：

| 字段 | 写入方 | 消费方 |
| --- | --- | --- |
| `input_dist_splits_requests: Dict[str, Awaitable]` | `_start_data_dist`（`utils.py:350-352`） | `_fuse_input_dist_splits`（`utils.py:497-528`） |
| `fused_splits_awaitables` | `_fuse_input_dist_splits`（`utils.py:509-527`） | `_wait_data_dist`（`utils.py:363-366`），`wait_sparse_data_dist` 末尾 clear（`train_pipelines.py:1503-1504`） |
| `input_dist_tensors_requests: Dict[str, Awaitable]` | `_wait_data_dist`（`utils.py:366`） | `PipelinedForward.__call__`（`runtime_forwards.py:127`）、`prefetch_embeddings`（`utils.py:1002`）、`_clear_input_dist_tensors`（`utils.py:303-307`） |
| `module_contexts: Dict[str, Multistreamable]` | `_start_data_dist`（`utils.py:349`） | `PipelinedForward.__call__`（`runtime_forwards.py:142`）、`_start_embedding_lookup`（`utils.py:414`） |
| `module_contexts_next_batch` | 仅 `version == 0`（`utils.py:347`） | 兼容旧代码 |
| `postproc_fwd_results` | `PipelinedPostproc.forward`（`postproc.py:203`） | `PipelinedPostproc.forward` 命中缓存（`postproc.py:115-144`） |
| `events` | SemiSync 的三个 `record()` 点（`train_pipelines.py:2479-2481, 2510-2512, 2536-2538`） | `_wait_for_events`（`utils.py:250-266`） |
| `index` / `batch_metadata` | `_create_context`（`train_pipelines.py:1208-1211`） | 日志、归属、2D sync |

关键机制是 **`_set_module_context`**（`train_pipelines.py:975-988`）：

```python
for module in self._pipelined_modules:
    module.forward.set_context(context)
for postproc_module in self._pipelined_postprocs:
    postproc_module.set_context(context)
```

【源码确认】`_set_module_context` 在三个地方被调：`progress` 开头（`train_pipelines.py:1144`）、`dequeue_batch`（`train_pipelines.py:1040`）、`_init_pipelined_modules` 复用路径（`train_pipelines.py:1275`）。`BaseForward.set_context` 只是替换 `self._context`（`runtime_forwards.py:98-99`），所以 **context 是"当前 forward 的 batch"与"pipelined forward 对象"之间的唯一纽带**。

【源码确认】`start_sparse_data_dist` 里还有一次临时换 context，用于让 postproc 模块提前为"下一个 batch"填缓存（`train_pipelines.py:1483-1489`）：

```python
with use_context_for_postprocs(self._pipelined_postprocs, context):
    _start_data_dist(self._pipelined_modules, batch, context=context)
```

`use_context_for_postprocs` 在 `finally` 里换回原 context，并明确说明"失败的 body 仍会留下未 wait 的 input-dist 集合通信"（`utils.py:1094-1115`）。

### 3.4 awaitable 何时 wait：两段式 `input_dist`

【源码确认】`input_dist` 被拆成两段：

```mermaid
flowchart LR
    A["start_sparse_data_dist(batch i+1)<br/>train_pipelines.py:1465-1489"] --> B["_wait_for_batch(batch, memcpy_stream)<br/>data_dist.wait_stream(memcpy)"]
    B --> C["_start_data_dist<br/>utils.py:312-359"]
    C --> C1["module.create_context() → context.module_contexts"]
    C --> C2["module.input_dist(ctx, *args) → context.input_dist_splits_requests"]
    C --> C3["_clear_releasable_inputs(context)"]
    C --> C4["_fuse_input_dist_splits(context)"]
    C4 --> D["wait_sparse_data_dist(context i+1)<br/>train_pipelines.py:1491-1504"]
    D --> D1["_wait_data_dist<br/>fused.awaitable.wait() → input_dist_tensors_requests"]
    D --> D2["clear splits_requests / fused_splits_awaitables"]
    D1 --> E["PipelinedForward.__call__<br/>runtime_forwards.py:112-156"]
    E --> E1["pop tensor request → 在 dist stream 上 wait()"]
    E --> E2["pop module_context → current.wait_stream(dist)"]
    E --> E3["record_stream(data, cur) / record_stream(ctx, cur)"]
    E --> E4["module.compute_and_output_dist(ctx, data)"]
```

要点：

- 【源码确认】`wait_sparse_data_dist` 是在 **forward 之后** 调用的（`train_pipelines.py:1176-1178`），所以 splits 的 `wait()`（含主机侧同步 + 发起 tensor a2a）不会挡住 forward；tensor a2a 的 `wait()` 推迟到 `PipelinedForward.__call__` 里、在 dist stream 上做（`runtime_forwards.py:129-138`）。
- 【源码确认】`_wait_data_dist` 的 `wait()` 返回的是 **tensor awaitable**，不是最终数据（`utils.py:363-366`）——真正的数据要到 `PipelinedForward` 里 `request.wait()` 才落定。
- 【源码确认】`PipelinedForward.__call__` 对"同一模块被调用两次"有硬断言：`input_dist_tensors_requests` 里没有自己的名字就抛 `AssertionError`，错误信息直接点名"embedding module 被调用了多次"（`runtime_forwards.py:113-127`）。
- 【源码确认】`_start_data_dist` 在所有模块的 `input_dist` 之后立刻做 `_clear_releasable_inputs(context)`，再 `_fuse_input_dist_splits(context)`（`utils.py:354-359`）——即"提前释放"发生在 splits 融合之前。

### 3.5 `record_stream` 与 stream 栅栏

【源码确认】`_wait_for_batch`（`utils.py:210-247`）做了两件事：

```python
curr_stream.wait_stream(stream)      # 跨 stream 顺序
if record_stream:
    batch.record_stream(curr_stream) # 告诉 caching allocator "这条 stream 也用了这块显存"
```

docstring 解释了为什么必须 `record_stream`：PyTorch caching allocator 默认只按"创建该 tensor 的 stream"追踪使用情况，跨 stream 使用不登记就可能被提前复用（`utils.py:218-229`）。

【源码确认】`record_stream` 的**三处开关**，这是理解显存正确性的核心：

| 场景 | `record_stream` | 位置 | 理由 |
| --- | --- | --- | --- |
| 常规拷贝（目标分配在 memcpy stream） | `True` | `train_pipelines.py:1479` | 目标在 memcpy stream 分配、在 data_dist / default stream 消费 |
| `enable_inplace_copy_batch` | `False` | `train_pipelines.py:1101-1103` | 目标分配在调用者当前 stream，与消费 stream 相同；allocator 对"分配 stream 自身"会 early-return，注释说"省掉约 780 次/leaf tensor/step 的 no-op 调用" |
| `skip_batch_record_stream` | `False` | `train_pipelines.py:1101-1103, 1479` | 改用"每次 batch 拷贝前让 memcpy stream 等所有消费 stream"来替代逐 tensor 登记 |

【源码确认】第三种替代方案由 `_wait_for_consumer_streams` 实现（`train_pipelines.py:990-1008`）：让 `_memcpy_stream` 先后 `wait_stream(current_stream)` 和 `wait_stream(_data_dist_stream)`。注释给出的正确性论证是：一个 block 在 CPU 上被 free 后只能被 memcpy stream 上的后续分配复用，而该 tensor 的所有消费都在 free 之前入队、因此也在这次 wait 之前——**前提是 batch 拷贝与 free 发生在同一线程**。子类若引入更多消费 stream 必须覆写此方法（`train_pipelines.py:997-999`）。

【源码确认】开关门控很严：`self._skip_batch_record_stream = skip_batch_record_stream and not enable_inplace_copy_batch and device.type in ["cuda", "mtia"]`（`train_pipelines.py:808-812`）。

【源码确认】`_wait_for_batch` 的注释特别强调 `record_stream` 这个 gate 是"load-bearing"的：没有 in-place copy 时目标分配在 memcpy stream，登记是必需的，除非 `_wait_for_consumer_streams` 替代了它（`train_pipelines.py:1093-1100`）。

### 3.6 `progress()` 的完整下发顺序

【源码确认】`train_pipelines.py:1116-1196`，按顺序：

1. `attach`（若被 `detach` 过）→ `fill_pipeline` → 空则 `StopIteration`。
2. `_set_module_context(contexts[0])`（注释：`TODO: Remove once Bulk Eval migrated`）。
3. `zero_grad`。
4. `_wait_for_batch()`：让默认 stream 等 data_dist stream 上 batch `i` 的 input_dist 收尾。
5. `clear_sparse_data_dist_inputs(contexts[0])`（可选）。
6. `start_sparse_data_dist(batches[1], contexts[1])`——**splits a2a 提前**。
7. `enqueue_batch(dataloader_iter)`——batch `i+2` 的 H2D（默认在 forward 之前）。
8. `forward(batches[0])`。
9. `wait_sparse_data_dist(contexts[1])`——发起 tensor a2a，与 forward 重叠。
10. `backward` → `sync_embeddings`（2D）→ `optimizer_step`。
11. `dequeue_batch()`，返回 output。

【源码确认】`enqueue_batch_after_forward=True` 把第 7 步挪到 forward 之后，注释说明动机是"H2D 拷贝不要和 UVM/UVM_CACHING 的 embedding lookup 抢 PCIe 带宽"（`train_pipelines.py:1170-1174`）。`TrainPipelineFusedSparseDist` 继承同一开关（`train_pipelines.py:2171-2177`）。

【源码确认】`_free_features_storage_early` 由 `_pipeline_model` 打到每个 pipelined module 上（`train_pipelines.py:1235-1244`）：

```python
for module in self._pipelined_modules:
    if hasattr(module, "_free_features_storage_early"):
        module._free_features_storage_early = True
```

### 3.7 H2D 拷贝的三种实现

【源码确认】同一个 `enqueue_batch`（`train_pipelines.py:1010-1028`）按开关分派：

| 模式 | 入口 | 关键点 |
| --- | --- | --- |
| 常规 | `copy_batch_to_gpu`（`train_pipelines.py:1334-1368`） | 在 `with self._stream_context(self._memcpy_stream)` 里 `next()` + `_to_device(non_blocking=True)` |
| in-place | `inplace_copy_batch_to_gpu`（`train_pipelines.py:1370-1423`） | 不切 stream 上下文，直接 `_to_device(..., data_copy_stream=self._memcpy_stream)`——目标在调用者当前 stream 预分配、在 memcpy stream 内 `copy_` |
| in-place + 异步线程 | 同上 + `self._async_inplace_copy`（`train_pipelines.py:1392-1406`） | `_submit_inplace_copy` 返回 `Future`，`self.batches` 换成 `FutureDeque` |

【源码确认】`AsyncInplaceCopyMixin`（`utils.py:1155-1306`）的正确性论证：in-place copy 的目标分配在**调用者当前 stream**，所以不需要 `record_stream`；但 worker 线程有自己的 current stream，因此提交时在主线程捕获 `alloc_stream`、worker 内重新进入它，"reproducing the synchronous semantics exactly, independent of per-thread-default-stream builds"（`utils.py:1169-1173`、`utils.py:1238-1254`）。

【源码确认】`FutureDeque`（`utils.py:1118-1141`）在 `__getitem__`/`pop`/`popleft` 里惰性 `Future.result()`，把"等待"推迟到真正消费。

【源码确认】`async_next_batch` 是独立开关：只在另一个线程里提前跑一次 `next(dataloader_iter)`，**H2D 拷贝仍由调用者下发**，所以不多占设备显存（`utils.py:1266-1294`）。

【源码确认】`EvalPipelineSparseDist` 用的是第三种路线——`DataLoadingThread`（`utils.py:818-961`）：一个 daemon 线程，用 `_buffer_empty_event` / `_buffer_filled_event` 两个 `threading.Event` 做单槽握手，把 `next()` + H2D 整个搬到后台。`get_next_batch_with_metadata` 明确"不是线程安全的，只应从训练主线程调用"（`utils.py:936-945`）。

---

## 4. 变体对比

### 4.1 主线变体

| 变体 | 解决的问题 | 代价 | 适用场景 | 关键位置 |
| --- | --- | --- | --- | --- |
| `TrainPipelineBase` | 只重叠 H2D 与 compute（2 段） | 不隐藏 `input_dist` 延迟；`_memcpy_stream` 无 priority | 无稀疏分片 / baseline 对照 | `train_pipelines.py:325-579` |
| `TrainPipelineSparseDist` | 3 段重叠：H2D / `input_dist` / compute | 3 个 batch 在飞（显存）；依赖 FX trace + top-level 约束 | 默认首选 | `train_pipelines.py:733-1585` |
| `TrainPipelineSparseDistLite` | 显存受限：只保留 1 个 batch 做传输 | `input_dist` 回到关键路径（不重叠）；文档称相比 Base 约 +4-5% QPS | 显存吃紧、SDD 全量开销不可接受 | `train_pipelines.py:1587-1772` |
| `TrainPipelineFusedSparseDist` | 把 embedding lookup 挪到独立 stream，与上一步 optimizer 重叠 | 假设 embedding 由 fused-TBE 在 backward 原地更新；**有 feature processor 时不成立**；文档自称 experimental，要求跑 NE parity | fused-TBE、无 feature processor | `train_pipelines.py:1807-2195` |
| `TrainPipelineSemiSync` | embedding a2a 与 forward 完全重叠（半同步） | batch `B` 的预测用 `B-2` 时的参数；`stash_gradients=True` 才是"真半同步" | 追求峰值吞吐、能接受收敛差异 | `train_pipelines.py:2198-2538` |
| `PrefetchTrainPipelineSparseDist` | 4 段：再加一条 prefetch stream 隐藏 cache 访问延迟 | 3 个 batch 在飞 + 额外 stream；文档称 cache 收益大时约 1.5-2x 于 SDD | embedding lookup 延迟显著（UVM/caching） | `train_pipelines.py:2541-2846` |
| `EvalPipelineSparseDist` | 推理/评估：后台线程做 H2D，2 段重叠 | 无 backward/optimizer；`DataLoadingThread` 非线程安全 | eval / inference | `train_pipelines.py:2849-2997` |
| `StagedTrainPipeline` | 通用可组合 stage 流水线（SDD 必须是最后一级） | 模型 forward 在流水线外由调用者执行，需自己 `event.wait(compute_stream)` | 需要自定义前置处理（H2D、GPU postproc）编排 | `train_pipelines.py:3197-3614` |
| `TrainPipelineSparseDistCompAutograd` | 在 compiled autograd 上下文里跑 `progress`，让 inductor 做 compute/comm 重排 | 打开 `torch._logging.set_logs(compiled_autograd_verbose=True)`；依赖 `torchrec_use_sync_collectives` | 想用编译器做重叠而非手写 stream | `train_pipelines.py:3617-3763` |
| `TrainPipelinePT2` | 单 stream + `torch.compile`（`compile_on_iter=3`） | 拷贝是 `non_blocking=False`（同步）；`assert` 禁止 Dynamo + stream | PT2 编译路径 | `train_pipelines.py:582-730` |

【源码确认】`TrainPipelineSparseDistLite` 的 `_data_dist_stream` 被显式置 `None`（`train_pipelines.py:1686-1689`），所以 `start_sparse_data_dist` / `wait_sparse_data_dist` 里的 `with self._stream_context(None)` 实际落到默认 stream——`input_dist` 完全在关键路径上。它的 `_wait_for_batch` 只等 `_memcpy_stream`（`train_pipelines.py:1705-1716`）。

【源码确认】`TrainPipelineFusedSparseDist` 的 lookup 落点由 `_resolve_embedding_lookup_phase` 三选一（`train_pipelines.py:1775-1804`），两个开关同时为 `True` 会 `raise ValueError`：

| phase | 触发点 | 说明 |
| --- | --- | --- |
| `PROGRESS_START` | `progress` 开头（`train_pipelines.py:2143`） | 默认；与上一步 optimizer 重叠 |
| `AFTER_DATA_DIST` | forward 之前（`train_pipelines.py:2165`） | 等 tensor a2a 发起后再 lookup |
| `BEFORE_OPTIMIZER` | backward 之后、dense optimizer 之前（`train_pipelines.py:2187`） | batch 0 的 lookup 在 `fill_pipeline` 里 prime（`train_pipelines.py:1958-1971`） |

【源码确认】`BEFORE_OPTIMIZER` 的安全性边界写得很清楚："Safe only for tables updated by backward-fused optimizers. Tables updated by the dense optimizer, such as `DATA_PARALLEL` shards, would otherwise read weights one iteration stale."（`train_pipelines.py:1853-1855`）

【源码确认】`TrainPipelineSemiSync` 的 `fill_pipeline` 一次填 3 个 batch，并且显式 `_validate_optimizer()`——如果 pipelined module 与 optimizer 共享参数就告警（`strict=True` 时抛异常），因为这"could lead to convergence issues"（`train_pipelines.py:2274-2283`）。它还有一条特殊路径：非半同步阶段必须 `torch.get_device_module(self._device).synchronize()`，注释 "needed to avoid race condition"（`train_pipelines.py:2409-2414`）。

【源码确认】`StagedTrainPipeline` 的"反序执行"约定：`progress` 里 `for stage_idx in range(self.num_stages): stage_output_idx = self.num_stages - 1 - stage_idx`（`train_pipelines.py:3586-3592`）——stage 0 处理最新数据、stage n 处理最旧数据。每个 stage 用 `_run_with_event` 在自己的 stream 上跑，并 `new_event.record(stream)`（`train_pipelines.py:3330-3353`）；返回给调用者前显式 `event.wait(self._compute_stream)` + `_record_stream`（`train_pipelines.py:3594-3604`）。

### 4.2 实验性变体（`experimental_pipelines.py`，不在默认导出面）

| 变体 | 解决的问题 | 机制 | 位置 |
| --- | --- | --- | --- |
| `TrainEvalHybridPipelineBase` | train/eval 在同一流水线里切换 | 用 `model.training` 决定是否 backward/optimizer；eval 耗尽时进入 draining | `experimental_pipelines.py:101-320` |
| `EvalPipelineCPUSparse` | CPU embedding + GPU dense 的 eval | `CPUEmbeddingTrainPipelineContext` + `CPUEmbeddingPipelinedForward` | `experimental_pipelines.py:321-760` |
| `TrainPipelineSparseDistT` | 传输重叠变体 | 继承 SDD | `experimental_pipelines.py:761-879` |
| `TrainPipelineSparseDistBwdOpt` | optimizer 与 backward 的 output-dist a2a 重叠 | `register_backward_hook` + `OutputDistTensorFinder`，`progress` 里删掉显式 `optimizer.step()` | `experimental_pipelines.py:880-1021` |
| `TrainPipelineSparseDistOptStash` | 释放 optimizer state 占用的 HBM（Shampoo Kronecker 因子） | step 后 stash 到 CPU；backward 的 output-dist site 上 restore，与 a2a 重叠 | `experimental_pipelines.py:1022-1197` |
| `TrainPipelineSparseDistEmbStash` | 释放 embedding 权重 HBM | lookup forward 后在模块内 stash；backward 的 injection site 上 restore | `experimental_pipelines.py:1199-1342` |
| `TrainPipelinePrefetchEMS` | EMO（fused_uvm_caching）+ EMS 统一 | 继承 `EmbStash` | `experimental_pipelines.py:1344-1497` |
| `EvalPipelinePrefetchSparseDist` | eval + prefetch | `EvalPipelineStage` 枚举 + stage hook | `experimental_pipelines.py:1498-2210` |
| `PrefetchTrainPipelineFusedSparseDist` | prefetch + hoisted lookup | `PrefetchEmbeddingTrainPipelineContext` | `experimental_pipelines.py:2211-2415` |
| `TrainPipelinePEC` | PEC（Precomputed Embedding Collection）compute-ahead | `PECTrainPipelineContext` + `PECPipelinedForward`；OL/NOL 分区 compute 提前、梯度 a2a pipeline-triggered | `pec_train_pipeline.py:36-601` |

【源码确认】`TrainPipelineSparseDistBwdOpt` 的 hook work 是 `pipeline._optimizer_step()`（`experimental_pipelines.py:943-947`），hook 挂在 `InjectionSite(fqn=site_fqn, tensor_finder=OutputDistTensorFinder(sharding_type), target_type=ACTIVATION)` 上（`experimental_pipelines.py:929-933`）。

【源码确认】`TrainPipelineSparseDistOptStash` 有一个易踩的时序约束：必须在 backward 之前 `self._stash_future.result()`，因为 backward hook 里的 restore 会对**同一批 tensor** 做 `resize_(storage_size)`，而 stash 做 `resize_(0)`（`experimental_pipelines.py:1162-1168`）。

---

## 5. 梯度累积、反向注入、延迟反向、FSDP 同步抑制

### 5.1 梯度累积：包装器而非流水线

【源码确认】`GradientAccumulationWrapper`（`gradient_accumulation.py:577-1121`）是**包装器**，不改流水线内部：

- 构造时把 `pipeline._optimizer` 替换成 `_GAOptimizerWrapper`（`gradient_accumulation.py:621-633`），并检查"不能重复包装"。
- `progress`（`gradient_accumulation.py:835-946`）负责：决定是否 `no_sync`、是否 restore/suppress FSDP2、是否强制 step。

【源码确认】同步判定 `_should_sync_grad`（`gradient_accumulation.py:635-648`）：

```python
if is_last_batch:          return True
if self.current_step == 0: return True   # DDP static_graph 需要一次同步 backward 初始化 reducer
if self.current_step < self._config.num_warmup_steps: return True
return self._optimizer_wrapper._should_step()
```

【源码确认】`_GAOptimizerWrapper.zero_grad` 每个窗口只清一次（`_needs_zero_grad` 门控），`accumulate_into_buckets=True` 且 `K > 1` 时改走 `_window_start_zero_grad` 保留 DDP bucket-view 别名（`gradient_accumulation.py:450-470`）。

【源码确认】窗口边界与缩放：`micro_batches_into_window = (current_step - window_base) % k`，`_should_step()` 是 `(micro_batches_into_window + 1) % k == 0`（`gradient_accumulation.py:378-385`）。`scale_grads` 支持把缩放折进 gradient clipper（`_FoldableGradClipper` 协议，`gradient_accumulation.py:60-67`；规划在 `_plan_folds`，`gradient_accumulation.py:140-169`），折不了就退回"所有梯度乘一遍"。

【源码确认】窗口未满而输入耗尽时，`PartialWindowPolicy` 三选一（`gradient_accumulation.py:234-255`）：

| 策略 | 行为 | 风险 |
| --- | --- | --- |
| `STEP` | 用残余梯度 step | 多 rank 下这些梯度**未同步**，副本会发散；若有原生 FSDP2 的 pending all-reduce，会被 `clear_partial` 丢弃（`gradient_accumulation.py:801-816`） |
| `RAISE` | 抛错；多 rank 先 `_ga_abort_all_process_groups` | 避免其他 rank 卡在下一次集合通信（`gradient_accumulation.py:211-231`） |
| `DISCARD` | 清梯度不 step | 只有所有 rank 同时耗尽才安全 |

【源码确认】`_flush_accumulated_gradients` 的 `STEP` 分支会先 `restore` FSDP 标志，再 `_apply_gradients(grad_scale=grad_scale(_micro_batches_counted))`（`gradient_accumulation.py:816-826`）——注意缩放按**实际累积的 micro-batch 数**算，不是 `k`。

【源码确认】异常路径也会清理：`except BaseException` 里 `_discard_fsdp_window()` + `restore` + `zero_grad` + `realign_window()`，因为"重启一个失败的窗口会让所有已累积梯度失效"（`gradient_accumulation.py:913-927`）。

### 5.2 反向注入（backward injection）

【源码确认】`backward_injection.py` 提供三种挂钩机制，由 `InjectionTargetType` 选择（`backward_injection.py:110-135`）：

| 机制 | 实现 | 适用 |
| --- | --- | --- |
| `PARAM_GRAD` | `Tensor.register_post_accumulate_grad_hook` | dense 模块；普通 leaf param 与 FSDP2 DTensor param 都支持；`torch.compile` 不会剥掉 |
| `ACTIVATION` | forward hook + `site.tensor_finder` 定位张量 + `tensor.register_hook` | sparse/pipelined 模块（EC/EBC），必须挂在 output-dist 通信张量上 |
| `FORWARD_MARKER` | 往 forward 输入里插一个 side-effecting custom op，其 backward 执行 work | 需要扛住 SimpleFSDP 的 `swap_dtensor_with_tensor`（每次 forward 换新 param、丢掉旧 hook） |

【源码确认】`InjectionSite` = `fqn` + `tensor_finder` + `target_type` + `hook_position`（`backward_injection.py:202-226`）。`hook_position ∈ [0.0, 1.0]` 在 `module.parameters()` 顺序里选参数（`_position_to_index`，`backward_injection.py:397-401`）。

【源码确认】`OutputDistTensorFinder` 从 EC/EBC awaitable 里挑出匹配 `sharding_type` 的 awaitable，取其 `_tensor_awaitable.dummy_tensor`（`backward_injection.py:616-681`）；它会跳过 `NoWait`（DP 分片没有异步通信边界），匹配不到就抛 `RuntimeError`。

【源码确认】`_register_activation_hook` 每次 forward 都重新 `tensor.register_hook(hook_fn)`（`backward_injection.py:592-613`）——**这是 per-forward 注册，不是持久化的**；找不到 grad-requiring 张量直接抛错。

【源码确认】`TrainPipelineSparseDist.register_backward_hook` 的两个细节（`train_pipelines.py:1281-1332`）：

- DMP 不覆写 `named_modules()`，FQN 带 `_dmp_wrapped_module` 前缀，所以要先 `model.module` 解包才能匹配用户侧 FQN。
- 注释警告：`detach()` / `attach()` 会重跑 `_pipeline_model`，**调用者必须先 `handle.remove()`，否则 hook 会在同一模块上叠加**。

### 5.3 延迟反向（delayed backward）

【源码确认】`delayed_backward.py` 的机制：

1. `detach_output_dist_tensors(output)`（`delayed_backward.py:82-117`）：从 awaitable 输出里递归找出所有 `Request`（`NoWait` 分支被有意忽略，因为没有异步通信边界，`delayed_backward.py:38-79`），然后把 `request.dummy_tensor` 换成 `original_tensor.detach().requires_grad_()` 得到的 `proxy_tensor`。**上游图留在 `original_tensor` 上，下游梯度累积在 `proxy_tensor` 上**。
2. `run_delayed_backward(records)`（`delayed_backward.py:151-173`）：把所有有梯度的 record 收集成一次 `torch.autograd.backward(tensors, gradients)`；`grad is None` 的 record 被跳过但仍被消费。
3. `restore_delayed_backward_tensors(records)`（`delayed_backward.py:139-148`）：只重连，不跑 backward（用于 wait 之前的回滚）。

【源码确认】不变量检查很严：`_validate_active_records`（`delayed_backward.py:120-137`）会检查"record 未被重复提供"、"未被消费"、"record 仍拥有其 request"、"request 仍引用其 proxy"；`detach_output_dist_tensors` 在同一 request 上重复 detach 会抛 `RuntimeError("Output-dist request is already detached")`（`delayed_backward.py:93-94`）。

【源码确认】**重要现状**：`TrainPipelineContext` 里有 `delayed_backward_tensors: List[DelayedBackwardTensor]` 与 `delay_backward: bool = True` 两个字段（`pipeline_context.py:88-89`），但全仓库 grep（`delay_backward`）只在 `pipeline_context.py` 命中，`detach_output_dist_tensors` / `run_delayed_backward` 只在 `train_pipeline/tests/test_delayed_backward.py` 和 `distributed/tests/test_dist_data.py` 里被使用。**即：延迟反向目前是可用原语，但没有任何流水线类接入它。**

### 5.4 FSDP 同步抑制

【源码确认】`FsdpSyncSuppression`（`fsdp_sync_suppression.py:20-111`）：

| 方法 | 行为 | 位置 |
| --- | --- | --- |
| `collect` | BFS 找所有 `FSDPModule`，**排除带 `_name_to_simplefsdp_managed_attr_getter` 标记的 SimpleFSDP**（它自己管梯度累积） | `fsdp_sync_suppression.py:30-42` |
| `suppress` | `set_requires_all_reduce(False)` + 条件 `set_reshard_after_backward(False)` | `fsdp_sync_suppression.py:44-52` |
| `restore` | 反向恢复两个标志 | `fsdp_sync_suppression.py:54-63` |
| `ensure_sharded` | optimizer step 前 `module.reshard()`，仍有 group 未 sharded 就抛 `RuntimeError` | `fsdp_sync_suppression.py:65-79` |
| `clear_partial` | 根模块 `reset_iter_state()`，丢弃 FSDP2 梯度状态 | `fsdp_sync_suppression.py:81-91` |
| `has_partial` | 检查 `group._partial_reduce_output is not None` | `fsdp_sync_suppression.py:93-99` |

【源码确认】两条**永不写入**的标志及理由（`fsdp_sync_suppression.py:26-27`）：

> `set_requires_gradient_sync` and `set_is_last_backward` are never written: the first accumulates unsharded gradients, the second skips the reduction completion wait.

即：reduce-scatter 保持开启（累积用 sharded 梯度），只推迟 all-reduce。

【源码确认】`_defers_reshard` 只在"每个 param group 都显式 `reshard_after_forward=False`"时才推迟 post-backward reshard，并排除默认 root 的自动设置（`fsdp_sync_suppression.py:101-111`）。

【源码确认】在 `GradientAccumulationWrapper.progress` 里的调用点：step 边界或 eval 时 `restore`，否则 `suppress`（`gradient_accumulation.py:889-895`）；`_apply_gradients` 前 `ensure_sharded`（`gradient_accumulation.py:487-490`），因为"delayed resharding 可能让参数在 micro-batch 之间保持 unsharded，而 optimizer 必须读 sharded 参数"。

### 5.5 DDP bucket-view 原地清零

【源码确认】`BucketViewZeroing`（`bucket_view_zeroing.py:21-156`）解决的问题：DDP 用 `gradient_as_bucket_view=True` 时 `p.grad` 是 reducer bucket 的视图，`zero_grad(set_to_none=True)` 会丢掉这个别名，下一次 backward 可能再分配一份 dense 梯度（`bucket_view_zeroing.py:22-28`）。

【源码确认】`collect` 的排除条件（`bucket_view_zeroing.py:33-116`）：非 DDP、`gradient_as_bucket_view=False`、`find_unused_parameters=True`（used 集合每个 micro-batch 变）、参数被两个不同 DDP reducer 拥有、参数不在 optimizer 的 `param_groups` 里、`grad is None`、sparse 或非 strided 布局、`grad._base is None`（standalone 梯度）。每次跳过都会按 reason 只 warn 一次（`bucket_view_zeroing.py:139-154`）。

【源码确认】`zero` 的做法：先把选中梯度临时 `p.grad = None` → `optimizer.zero_grad(set_to_none=True)` → `finally` 里恢复 → 按 `(device, dtype)` 分组 `torch._foreach_zero_`（`bucket_view_zeroing.py:118-137`）。注释提示 static-graph bucket rebuild 可能替换视图，所以要重建分组。

---

## 6. 显存与正确性

### 6.1 三个"提前释放"机制

| 机制 | 开关 | 释放什么 | 位置 |
| --- | --- | --- | --- |
| `free_features_storage_early` | 构造参数 | 原始 batch KJT 的 `_values`/`_lengths`/`_offsets`/`_weights` storage | `train_pipelines.py:1235-1244` → `utils.py:269-291` → `jagged_tensor.py:3505-3524` |
| `clear_data_dist_inputs` | 构造参数 | in-flight all-to-all 的**输入** tensor storage | `train_pipelines.py:1506-1517` → `utils.py:294-309` → `dist_data.py:1050-1067` |
| `PipelinedForward._use_main_stream_for_dist_init` | 由上一项隐式打开 | —（改变 wait 所在 stream） | `train_pipelines.py:887-888` |

【源码确认】`free_features_storage_early` 的完整链条：

1. 分片模块在 `input_dist` 里 permute 之后把**原始** KJT 追加到 `ctx.early_releasable_inputs`（`torchrec/distributed/embeddingbag.py:2063-2067`、`embedding.py:1714-1715, 1750-1754`、`mc_embeddingbag.py:143-145`、`mc_modules.py:881-882`）。
2. 注释解释为什么是"延迟到所有模块的 `input_dist` 完成之后"：`to avoid freeing shared features that other modules need`（`embeddingbag.py:2064-2066`）。EC 的 VBE 路径还要更晚——`_compute_sequence_vbe_context` 仍需要未 padding 的原始 features（`embedding.py:1709-1713`）。
3. `_start_data_dist` 在所有模块循环结束后调 `_clear_releasable_inputs(context)`（`utils.py:354-357`），它对每个 `early_releasable_inputs` 里的 KJT 调 `kjt.clear_storage()`，累加字节数上报 `log_free_features_storage_early`（`utils.py:282-291`）。
4. `KeyedJaggedTensor.clear_storage` 把 untyped storage `resize_(0)`，Python 对象仍存活但数据释放（`jagged_tensor.py:3505-3524`）。

【源码确认】安全性依据：`TrainPipelineSparseDist` 的 docstring 写明 "Safe because PipelinedForward ignores the KJT args during model forward."（`train_pipelines.py:762-764`）——因为 `PipelinedForward.__call__(*input, **kwargs)` 确实完全忽略传入的 KJT，只消费 context 里的 request（`runtime_forwards.py:112`）。

【源码确认】`clear_data_dist_inputs` 的两道限制：

- `KJTAllToAllTensorsAwaitable.clear_inputs()` 在 `self._workers == 1` 或 dynamo 编译时直接返回 0（`dist_data.py:1057-1058`）。
- 它会先 `awaitable.wait()` 等 a2a 完成再 `tensor.storage().resize_(0)`（`dist_data.py:1060-1067`）——所以这是一个**同步点**，注释也写明"This waits for the AllToAll collectives to complete"（`utils.py:298-300`）。

【源码确认】开启 `clear_data_dist_inputs` 还会顺带打开 `PipelinedForward._use_main_stream_for_dist_init = True`（`train_pipelines.py:887-888`），让 `PipelinedForward` 在主 stream 而非 dist stream 上 `wait()`（`runtime_forwards.py:130-138`）。

### 6.2 跨 step 的张量生命周期

【源码确认】context 持有大量跨 step 引用，`dequeue_batch` 之前都不会释放（`pipeline_context.py:68-89`）。`TrainPipelineSemiSync` 是唯一显式做 early delete 的（`train_pipelines.py:2364-2373, 2397`）：

```python
self.dequeue_batch()
del batch                      # batch no longer needed - delete to free up memory
del context.postproc_fwd_results  # cached postproc fwd results no longer needed
...
del context                    # context is no longer needed, deleting to free up memory
```

【源码确认】`PrefetchTrainPipelineSparseDist` 在 forward 之后立刻清 batch `i` 的 prefetch 交接字典，让 caching allocator 能把 block 复用给 batch `i+1` 的 prefetch（`train_pipelines.py:2784-2791`）：

```python
cast(PrefetchTrainPipelineContext, self.contexts[0]).module_input_post_prefetch.clear()
cast(PrefetchTrainPipelineContext, self.contexts[0]).module_contexts_post_prefetch.clear()
```

【源码确认】`PipelinedForward.__call__` 与 `prefetch_embeddings` 都用 `pop` 而非 `[]` 取 request / module context（`runtime_forwards.py:127, 142`、`utils.py:1002, 1037`），所以**消费即释放引用**；这也意味着"同一个模块在一个 forward 里被调用两次"必然第二次失败（`runtime_forwards.py:113-127`）。

【源码确认】`PrefetchEmbeddingPipelinedForward.__call__` 在返回 awaitable 前把 `self._compute_and_output_dist_awaitable = None`，注释："Keeping it would keep its embeddings alive until the next batch."（`runtime_forwards.py:496-498`）。

### 6.3 Stashing（HBM ↔ CPU）

【源码确认】`MemoryStashingManager`（`torchrec/distributed/memory_stashing.py:192-1530`）提供三类技术，由 `OptimizationTechnique` 区分（`experimental_pipelines.py:1091, 1274`）：

| 技术 |  stash 对象 | restore 时机 | 入口 |
| --- | --- | --- | --- |
| OMS（optimizer state stashing） | optimizer state（如 Shampoo Kronecker 因子） | `step()` 之后 stash；下一次 backward 的 output-dist site restore | `experimental_pipelines.py:1107-1121, 1188-1193` |
| EMS（embedding memory stashing） | embedding 权重 | lookup forward 内在模块里 stash；backward 的 injection site restore | `experimental_pipelines.py:1316-1341` |
| EMO | fused_uvm_caching 的 cache | `restore_emo_cache` / `stash_emo_cache` | `memory_stashing.py:1136-1307` |

【源码确认】EMS 的 `delay_stash` 可以把 stash 执行点从"lookup 之后"推迟到一个指定模块的 forward pre-hook，理由是"在峰值显存模块运行前释放 HBM，避免与 `start_sparse_data_dist` 的 H2D 抢 PCIe"（`experimental_pipelines.py:1287-1314`）。若没指定 `stash_site_fqn`，就退回用 backward hook 执行（`experimental_pipelines.py:1324-1331`）。

【源码确认】`online_fqn_ranker.py`（1561 行）是为 EMS 自动挑选 restore hook 的在线排序器：`OnlineFQNRanker`（`online_fqn_ranker.py:302-899`）用 `CUDAMemoryPeakPoller`（`online_fqn_ranker.py:235-300`）观测显存峰值，对候选 FQN 按 `peak_timing_score` / `restore_overlap_score` / `memory_benefit_score` / `stability_score` / `coverage_score` 加减惩罚打分（`online_fqn_ranker.py:37-52`），并支持跨 rank 共识（`build_cross_rank_consensus`，`online_fqn_ranker.py:1049-1208`）。

### 6.4 正确性不变量小结

| 不变量 | 违反后果 | 保护位置 |
| --- | --- | --- |
| 每个 embedding 模块每次 forward 只调用一次 | `AssertionError`（有明确提示） | `runtime_forwards.py:113-127, 178-186, 343-352, 414-418` |
| 跨 stream 使用的张量必须 `record_stream` 或有等效栅栏 | CUDA illegal memory access / NaN | `utils.py:240-247`、`train_pipelines.py:990-1008` |
| postproc 输出类型必须是 Tensor/Pipelineable/Iterable/Dict/`@pipeline_dataclass` | 告警 + 潜在 NaN / illegal memory | `postproc.py:177-198` |
| postproc 必须有 default 与 dist stream | 构造时告警 "may cause race conditions and NaNs" | `postproc.py:78-87` |
| embedding lookup stream 必须与 input-dist 产出 stream 有序 | 读到未完成的 a2a 输出 | `utils.py:397-450`（stream-synced 版本） |
| `defer_pipeline_stream_fences` 开启时每个模块必须有 event | `RuntimeError` | `runtime_forwards.py:307-311`、`postproc.py:134-138` |
| batch 拷贝与 free 必须同线程（`skip_batch_record_stream`） | 提前复用显存 | `train_pipelines.py:997-999` |

【源码确认】`utils.py:369-394` 的 `_start_embedding_lookup_legacy` 的 docstring 直接写明它会 race：

> Races when the embedding lookup runs on a stream other than source_stream: nothing orders the lookup after the stream producing its input, and the stream that actually consumes the KJT is never registered with the caching allocator.

修复版 `_start_embedding_lookup_stream_synced`（`utils.py:397-450`）在 `source_stream` 上 record event、让 lookup 所在 stream `wait_event`，并对 `{current_stream, target_stream} - {source_stream}` 逐个 `record_stream`。两者由 justknob `pytorch/torchrec:killswitch_emb_lookup_stream_sync` 切换（`utils.py:453-469`）。

【源码确认】`defer_pipeline_stream_fences` 是把"整条 stream 的 wait"换成"per-module event"：`TrainPipelineFusedSparseDist._record_embedding_lookup_event` 在 lookup 后 `event.record()` 存进 `context.embedding_lookup_events`（`train_pipelines.py:1996-2010`），`InSyncEmbeddingPipelinedForward._wait_for_lookup_stream` 改为 `cur_stream.wait_event(event)`（`runtime_forwards.py:303-312`）。同一个开关也作用于 postproc（`postproc.py:129-143, 163-175`）。缺少 event 时抛 `RuntimeError`，重复 event 也抛（`train_pipelines.py:2006-2007`）。

---

## 7. 常见陷阱与调试方法

### 7.1 常见陷阱

1. **模块没被流水线化而不自知。** 【源码确认】`_rewrite_model` 会 `logger.warning` + `one_time_rank0_logger.warning`（`utils.py:731-737`），并把原因结构化上报 `log_pipeline_module_info`（`utils.py:757-762`）。常见原因见 `PipeliningDiagnosticReason`（`types.py:167-199`）：`POSTPROC_DISABLED`（默认 `pipeline_postproc=False`，见 `tracing.py:371-380`）、`POSTPROC_TRAINABLE_PARAMS`、`POSTPROC_FX_UNTRACEABLE`、`POSTPROC_KJT_FROM_MODULE` 等。**排查第一步：搜日志里的 "will NOT be pipelined"。**

2. **H2D 拷贝与 UVM lookup 抢 PCIe。** 【源码确认】解法是 `enqueue_batch_after_forward=True`（`train_pipelines.py:1170-1174`）。

3. **in-place copy 与 `record_stream` 的交互被误改。** 【源码确认】`train_pipelines.py:1093-1100` 的注释明确说这个 gate 是 load-bearing 的：如果有人为了省开销去掉 `record_stream`，而目标其实分配在 memcpy stream，就会静默出现 illegal memory access。

4. **`skip_batch_record_stream` 的线程前提。** 【源码确认】要求"batch 拷贝与 free 发生在同一线程"（`train_pipelines.py:997-999`）。若把 H2D 下发挪到别的线程（如 `async_inplace_copy`），这个优化就不再成立。

5. **`async_inplace_copy` 改变 `batches` 的类型。** 【源码确认】`self.batches` 被换成 `FutureDeque`（`utils.py:1225`），任何直接索引 `self.batches[0]` 的代码都会触发一次 `Future.result()` 阻塞（`utils.py:1123-1129`）——包括 `attach()`（`train_pipelines.py:964`）和 `dequeue_batch`（`train_pipelines.py:1034`）。

6. **`_dataloader_exhausted` 与 `next()` 的重复调用。** 【源码确认】`_next_batch` 用 `_dataloader_exhausted` 标志防止对已耗尽迭代器再调 `next()`（"which can cause hanging"，`train_pipelines.py:1425-1450`）。`TrainPipelineBase` 用 `_data_iter_stopped`（`train_pipelines.py:425-436`）。

7. **`execute_all_batches` 与耗尽时的语义。** 【源码确认】`fill_pipeline` 里有一处 `TODO: this _execute_all_batches doesn't really work here D43546239. it will just throw an exception at copy_to_gpu when the dataloader is exhausted`（`train_pipelines.py:1058-1061`）。

8. **2D sharding 的 sync 间隔。** 【源码确认】`dmp_collection_sync_interval_batches` 默认 1；置 `None` 关闭。`sync_embeddings` 在 `context` 为空时只打 warning 并禁用（`train_pipelines.py:276-281`）。`TrainPipelineSparseDistLite` 强制传 `None`（`train_pipelines.py:1678`）。

9. **`detach()`/`attach()` 后 backward hook 叠加。** 【源码确认】`train_pipelines.py:1303-1307` 明确要求调用者先 `remove()` 旧 handle。

10. **梯度累积与半同步/多 optimizer 的交互。** 【源码确认】`_GAOptimizerWrapper` 只包装 `pipeline._optimizer`；绕过它直接 step 的 split optimizer 需要显式 `set_stepped_optimizers`（`gradient_accumulation.py:402-409`）并通过 `GAStepGradScale` 协议应用缩放（`gradient_accumulation.py:172-195`）。

### 7.2 调试方法

**（1）`record_function` 标注体系。** 流水线几乎每个阶段都包了 `record_function`，用 `## ... ##` 命名（TorchRec 惯例，便于在 profiler 里过滤）。【源码确认】完整清单：

| 标注 | 位置 |
| --- | --- |
| `## load batch {i} from dataloader (host) ##` | `train_pipelines.py:427-429` |
| `## next_batch ##` / `## next_batch (async) ##` | `train_pipelines.py:1438`、`utils.py:1260` |
| `## copy_batch_to_gpu {i} ##` / `## inplace_copy_batch_to_gpu {i} ##` | `train_pipelines.py:1346, 1382` |
| `## start_sparse_data_dist {i} ##` | `train_pipelines.py:1473` |
| `## wait_sparse_data_dist {i} ##` | `train_pipelines.py:1499` |
| `## wait_for_batch {i} ##` | `train_pipelines.py:1089` |
| `## forward {i} ##` / `## eval {i} ##` | `train_pipelines.py:1166, 3130` |
| `## backward {i} ##` / `## emb_backward {i} ##` | `train_pipelines.py:1113, 2386-2388` |
| `## optimizer {i} ##` / `## zero_grad {i} ##` | `train_pipelines.py:1192, 2404` |
| `## start_embedding_lookup {i} ##` | `train_pipelines.py:2079` |
| `## sharded_module_prefetch {i} ##` / `## _prefetch_embeddings {name}: {i} ##` | `train_pipelines.py:2835`、`utils.py:1005-1007` |
| `## runtime_forward_assemble_KJT ##` | `runtime_forwards.py:129` |
| `## input_postproc {type} {i} ##` | `postproc.py:155-157` |
| `## all2all_data:kjt {label} ##` | `dist_data.py:1036` |
| `## Pipeline Stage {idx} : {name} for batch {n} ##` | `train_pipelines.py:3414-3416` |
| `## dmp_collection_sync ##` | `train_pipelines.py:288` |
| `## restore_optimizer_state ##` / `## stash_optimizer_state ##` / `## restore_embedding_weights ##` / `## execute_pending_stashes ##` | `experimental_pipelines.py:1116, 1188, 1338, 1307` |

**（2）事件/日志上报。** 【源码确认】

- `EventLoggingHandler.event_logger(TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True)` 装饰每个 `progress`（如 `train_pipelines.py:1084-1086`）——每 1000 次采样，带 wait counter，可用来发现"流水线在等谁"。
- `attributed_logger("forward"/"backward"/"optimizer"/"copy_to_device"/"wait_for_batch"/"input_dist_start"/"input_dist_wait", owner=...)`（`train_pipelines.py:198-208, 458, 469, 1107, 1204`；`utils.py:177, 210, 312, 362`）——把操作归到具体 batch context。
- 一次性 rank0 日志 `one_time_rank0_logger`：`TrainPipeline class: {type}`（`train_pipelines.py:224`）、`training stopped at {n} batches`（`train_pipelines.py:1138-1140`）、`async_inplace_copy: ENABLED/DISABLED`（`utils.py:1212-1227`）、`[Sparse 2D] DMP collection will sync every {n} batches`（`train_pipelines.py:912-919`）。
- 显存相关：`log_free_features_storage_early(size)`（`utils.py:291`）、`log_clear_input_dist_tensors(size)`（`utils.py:309`）、`log_inplace_copy_batch(size)`（`train_pipelines.py:479, 1391`）、`log_pipeline_module_info(...)`（`utils.py:757-762`）、`log_memory_stashing_config(...)`（`experimental_pipelines.py:1087, 1270`）。

**（3）`debug_mode`。** 【源码确认】`StagedTrainPipeline(debug_mode=True)` 会为每个 stage 的 run/skip/finish 打印日志（`train_pipelines.py:3409-3412, 3432-3435, 3445-3448, 3457-3460, 3462-3467`），是排查 stage 编排最快的开关。

**（4）事件驱动的 stream 同步检查。** 【源码确认】`TrainPipelineSemiSync` 用 `context.events` + `_wait_for_events`（`utils.py:250-266`）而不是 `wait_stream`——每个阶段 `event.record()`，消费端 `event.wait()`。若怀疑 stream 顺序问题，可以对照 SemiSync 的写法检查目标流水线是否缺了某个 `record`/`wait`。

**（5）单测作为行为规约。** 【源码确认】`torchrec/distributed/train_pipeline/tests/` 有 22 个测试文件（`test_train_pipelines.py`、`test_train_pipelines_base.py`、`test_train_pipeline_fused_sparse_dist.py`、`test_train_pipeline_prefetch_sparse_dist.py`、`test_train_pipelines_utils.py`、`test_tracing.py`、`test_postproc.py`、`test_backward_injection.py`、`test_delayed_backward.py`、`test_gradient_accumulation*.py`、`test_fsdp_sync_suppression.py`、`test_pec_train_pipeline.py`、`test_online_fqn_ranker.py`、`test_batch_attribution.py`、`test_semisync_attribution.py`、`test_sparse_data_dist_attribution.py`、`test_training_step_attribution.py`、`test_eval_pipeline_prefetch_sparse_dist.py`、`test_prefetch_embedding_pipelined_forward.py`、`test_pipeline_dataclass.py`）。**本机无法运行（缺 `fbgemm_gpu`）**，见 §9。

**（6）编译路径排查。** 【源码确认】`TrainPipelineSparseDistCompAutograd` 打开 `torch._logging.set_logs(compiled_autograd_verbose=True)`（`train_pipelines.py:3655`），并设置 `torch._inductor.config.reorder_for_compute_comm_overlap = True` + `reorder_for_compute_comm_overlap_passes = ["sink_waits", "raise_comms", "reorder_compute_for_overlap"]`（`train_pipelines.py:3680-3686`）。

---

## 8. 关键源码索引表

### 8.1 流水线主类（`torchrec/distributed/train_pipeline/train_pipelines.py`）

| 符号 | 行号 | 要点 |
| --- | --- | --- |
| `ModelDetachedException` | 194-195 | detach 相关异常类型 |
| `_attributed_model_forward` | 198-208 | 包一层 `attributed_logger("forward", owner=...)` |
| `TrainPipeline` | 211-303 | 抽象基类；`progress` / `_state` / `supports_batch_attribution` / `sync_embeddings` / `reset` |
| `TorchCompileConfig` | 306-322 | `fullgraph` / `dynamic` / `backend` / `compile_on_iter=3` |
| `TrainPipelineBase.__init__` | 337-384 | 两条 stream（`_memcpy_stream` 无 priority） |
| `TrainPipelineBase._connect` | 402-423 | 冷启动取第一个 batch 并拷到 GPU |
| `TrainPipelineBase._wait_for_batch` | 448-456 | `record_stream=not enable_inplace_copy_batch` |
| `TrainPipelineBase._copy_batch_to_gpu` | 473-497 | 两条路径：in-place vs `stream_context(memcpy)` |
| `TrainPipelineBase.progress` | 499-575 | 2 段重叠；H2D 在 backward 之后下发 |
| `TrainPipelinePT2` | 582-730 | 单 stream + `torch.compile`；`non_blocking=False` |
| `TrainPipelineSparseDist`（类文档） | 733-771 | 3 段设计 + top-level / traceable 前提 + 4 个新开关 |
| `.__init__` | 780-898 | 三条 stream（`priority=-1`）、deque、`_setup_async_inplace_copy` |
| `.detach` / `.attach` | 925-973 | 还原/重装 pipelined forward |
| `._set_module_context` | 975-988 | pipelined forward ↔ context 的唯一纽带 |
| `._wait_for_consumer_streams` | 990-1008 | `skip_batch_record_stream` 的等效栅栏 |
| `.enqueue_batch` / `.dequeue_batch` | 1010-1040 | 队列推进 + 换 context |
| `.fill_pipeline` | 1042-1082 | 容量 2；冷启动跑完 batch 0 的完整 `input_dist` |
| `._wait_for_batch` | 1084-1105 | 三种 `record_stream` 门控 |
| `.progress` | 1116-1196 | 稳态 3 batch；`start`(i+1) → forward(i) → `wait`(i+1) |
| `._pipeline_model` | 1213-1249 | `_rewrite_model` + `free_features_storage_early` + `_override_input_dist_forwards` |
| `.register_backward_hook` | 1281-1332 | 解包 DMP；警告 hook 叠加 |
| `.copy_batch_to_gpu` | 1334-1368 | 常规 H2D |
| `.inplace_copy_batch_to_gpu` | 1370-1423 | in-place H2D；可选 `Future` |
| `._next_batch` | 1425-1450 | `_dataloader_exhausted` 防重复 `next()` |
| `.start_sparse_data_dist` | 1462-1489 | 等 memcpy → `_start_data_dist`（含 postproc 换 context） |
| `.wait_sparse_data_dist` | 1491-1504 | `_wait_data_dist` + clear splits |
| `.clear_sparse_data_dist_inputs` | 1506-1517 | 提前释放 a2a 输入 |
| `.reset` | 1251-1261 | 清空 deque 与 index |
| `EmbeddingLookupPhase` / `_resolve_embedding_lookup_phase` | 1775-1804 | 三种 lookup 落点 |
| `TrainPipelineFusedSparseDist` | 1807-2195 | `_pipelined_forward_type = InSyncEmbeddingPipelinedForward`；`emb_lookup_stream` 四种取值；`defer_pipeline_stream_fences` |
| `.start_embedding_lookup` | 2063-2111 | per-module 或 selective 单模块换 stream |
| `.progress` | 2113-2195 | 三个 phase 的下发点 |
| `TrainPipelineSemiSync` | 2198-2538 | 容量 3；`_grad_swap`；`embedding_backward`；非半同步需 `synchronize()` |
| `.embedding_backward` | 2427-2459 | `torch.autograd.backward(embs_to_backprop, grads_to_use)` |
| `PrefetchTrainPipelineSparseDist` | 2541-2846 | 4 段；`_prefetch_stream`；forward 后清 post-prefetch 字典 |
| `EvalPipelineSparseDist` | 2849-2997 | `DataLoadingThread`；无 backward |
| `EvalPipelineFusedSparseDist` | 3000-3194 | `enable_embedding_lookup_prefetch` 的 overlap 变体 |
| `StagedTrainPipeline` | 3197-3614 | 通用 stage 编排；`_run_with_event`；`_advance`；`set_flush`/`flush_end` |
| `TrainPipelineSparseDistCompAutograd` | 3617-3763 | compiled autograd + inductor overlap passes |

### 8.2 工具（`torchrec/distributed/train_pipeline/utils.py`）

| 符号 | 行号 | 要点 |
| --- | --- | --- |
| `is_deferred_dp_supported` | 128-135 | `EmbeddingCollectionContext` / `EmbeddingBagCollectionContext` |
| `find_ddp_modules` | 140-158 | 含 `_lookups` 里隐藏的 DDP |
| `_batch_tensor_size` | 161-174 | pytree + dataclass 兜底 |
| `_to_device` | 177-207 | 透传 `data_copy_stream` |
| `_wait_for_batch` | 210-247 | `wait_stream` + 可选 `record_stream`；docstring 解释 allocator |
| `_wait_for_events` | 250-266 | 事件版同步 |
| `_clear_releasable_inputs` | 269-291 | 提前释放原始 KJT storage |
| `_clear_input_dist_tensors` | 294-309 | 提前释放 a2a 输入 storage |
| `_start_data_dist` | 312-359 | build args → `preprocess_input` → `create_context` → `input_dist` → clear releasable → fuse splits |
| `_wait_data_dist` | 362-366 | splits `wait()` → tensor requests |
| `_start_embedding_lookup_legacy` | 369-394 | 有 race（docstring 明说） |
| `_start_embedding_lookup_stream_synced` | 397-450 | event + 多消费 stream `record_stream` |
| `_start_embedding_lookup` | 453-469 | justknob `killswitch_emb_lookup_stream_sync` |
| `start_embedding_lookup_post_prefetch` | 472-494 | 从 post-prefetch 字典取输入 |
| `_fuse_input_dist_splits` | 497-528 | 按 pg 分组 → `FusedKJTListSplitsAwaitable` |
| `_jit_modules` | 531-557 | 对不含 ShardedModule 的子树 `jit.script` |
| `_pipeline_detach_model` | 560-602 | 还原 forward / kjt_dist forward / postproc |
| `_rewrite_model` | 605-770 | FX trace → 筛 top-level → 换 forward → 诊断 |
| `_override_input_dist_forwards` | 773-803 | 换 `KJTAllToAllForward` |
| `DataLoadingThread` | 818-961 | 双 Event 单槽握手；可重试异常跳过 |
| `prefetch_embeddings` | 964-1038 | 等 dist → `record_stream` → `sharded_module.prefetch` → 填 post-prefetch 字典 |
| `_prefetch_embeddings`（legacy） | 1041-1091 | 返回 `Dict[str, KJTList]` |
| `use_context_for_postprocs` | 1094-1115 | 临时换 postproc context |
| `FutureDeque` | 1118-1141 | 惰性 `Future.result()` |
| `AsyncInplaceCopyMixin` | 1155-1306 | `_setup_async_inplace_copy` / `_submit_inplace_copy` / `_take_async_next_batch` / `_shutdown_async_inplace_copy` |

### 8.3 其余文件

| 文件 | 关键符号与行号 |
| --- | --- |
| `pipeline_context.py` | `TrainPipelineContextLite` 26-36；`TrainPipelineContext` 39-89；`PrefetchTrainPipelineContext` 92-105；`EmbeddingTrainPipelineContext` 108-125；`PrefetchEmbeddingTrainPipelineContext` 128-137；`PECTrainPipelineContext` 140-177；`CPUEmbeddingTrainPipelineContext` 180-184 |
| `runtime_forwards.py` | `BaseForward` 74-102；`PipelinedForward` 105-156；`EmbeddingPipelinedForward` 159-270；`CPUEmbeddingPipelinedForward` 273-295；`InSyncEmbeddingPipelinedForward` 298-329；`InSyncPrefetchEmbeddingPipelinedForward` 332-352；`PECPipelinedForward` 355-388；`PrefetchPipelinedForward` 391-435；`PrefetchEmbeddingPipelinedForward` 438-498；`KJTAllToAllForward` 501-562 |
| `types.py` | `ArgInfo` 37-69；`CallArgs` 72-82；`PipelineState` 85-97；`PipelinePhase` 100-164；`PipeliningDiagnosticReason` 167-199；`PipeliningDiagnostic` 202-216 |
| `tracing.py` | `ArgInfoStepFactory` 121-162；`NodeArgsHelper` 228-721（`_handle_placeholder` 327-349、`_handle_module` 351-447、`get_node_args` 694-721）；`_get_leaf_module_names` 724-797；`Tracer` 799-859 |
| `postproc.py` | `PipelinedPostproc` 38-296（`forward` 107-205：缓存命中 115-144、计算路径 146-205） |
| `pipeline_stage.py` | `PipelineStage` 73-100；`SparseDataDistUtil` 103-724 |
| `pipeline_dataclass.py` | `is_pipeline_dataclass` 36-45；`pipeline_dataclass` 47-85；`_check_fields` 111-141 |
| `gradient_accumulation.py` | `PartialWindowPolicy` 234-255；`GradientAccumulationConfig` 258-289；`_GAOptimizerWrapper` 298-574；`GradientAccumulationWrapper` 577-1121（`_should_sync_grad` 635-648、`_compose_no_sync_contexts` 701-714、`_flush_accumulated_gradients` 740-827、`progress` 835-946） |
| `backward_injection.py` | `InjectionTargetType` 110-135；`FirstGradTensorFinder` 156-199；`InjectionSite` 202-226；`register_backward_hook` 229-288；`_register_activation_hook` 592-613；`OutputDistTensorFinder` 616-681 |
| `delayed_backward.py` | `DelayedBackwardTensor` 28-35；`get_output_dist_requests` 38-79；`detach_output_dist_tensors` 82-117；`restore_delayed_backward_tensors` 139-148；`run_delayed_backward` 151-173 |
| `fsdp_sync_suppression.py` | `FsdpSyncSuppression` 20-111（`collect` 30-42、`suppress` 44-52、`restore` 54-63、`ensure_sharded` 65-79、`clear_partial` 81-91、`has_partial` 93-99、`_defers_reshard` 101-111） |
| `bucket_view_zeroing.py` | `BucketViewZeroing` 21-156（`collect` 33-116、`zero` 118-137） |
| `pec_train_pipeline.py` | `TrainPipelinePEC` 36-601（`fill_pipeline` 424-468、`progress` 470-601） |
| `online_fqn_ranker.py` | `FQNScoreDetails` 37-52；`CUDAMemoryPeakPoller` 235-300；`OnlineFQNRanker` 302-899；`build_cross_rank_consensus` 1049-1208 |
| `experimental_pipelines.py` | `TrainEvalHybridPipelineBase` 101-320；`EvalPipelineCPUSparse` 321-760；`TrainPipelineSparseDistT` 761-879；`TrainPipelineSparseDistBwdOpt` 880-1021；`TrainPipelineSparseDistOptStash` 1022-1197；`TrainPipelineSparseDistEmbStash` 1199-1342；`TrainPipelinePrefetchEMS` 1344-1497；`EvalPipelinePrefetchSparseDist` 1556-2210；`PrefetchTrainPipelineFusedSparseDist` 2211-2415 |
| `torchrec/streamable.py` | `Multistreamable` 15-27；`Pipelineable` 30-48 |
| `torchrec/distributed/types.py` | `ShardedModule.is_pipelined` 1326-1327 |
| `torchrec/sparse/jagged_tensor.py` | `KeyedJaggedTensor.clear_storage` 3505-3524 |
| `torchrec/distributed/dist_data.py` | `KJTAllToAllTensorsAwaitable.clear_inputs` 1050-1067 |
| `torchrec/distributed/embeddingbag.py` | `EmbeddingBagCollectionContext` 580-597；`early_releasable_inputs.append` 2063-2067 |
| `torchrec/distributed/embedding.py` | `EmbeddingCollectionContext` 344-353；`early_releasable_inputs.append` 1714-1715, 1750-1754 |
| `torchrec/distributed/memory_stashing.py` | `chunked_copy_` 108-190；`MemoryStashingManager` 192-1530 |

---

## 9. 待验证问题

以下全部为【待验证】——本机缺 `fbgemm_gpu`，无法 import `torchrec`，因此没有任何运行期观察。

1. **实际重叠收益。** `TrainPipelineSparseDistLite` docstring 声称"~4-5% QPS improvement over TrainPipelineBase"（`train_pipelines.py:1616`），`PrefetchTrainPipelineSparseDist` 声称"~1.5-2x throughput improvement over TrainPipelineSparseDist when cache prefetching benefits are significant"（`train_pipelines.py:2589-2590`）。这两个数字**没有可复现的基准脚本在仓库里**（`torchrec/distributed/benchmark/` 下未见对应 pipeline benchmark），也未标注硬件/模型配置。
2. **`priority=-1` 的实际影响。** `_memcpy_stream` / `_data_dist_stream` 用 `priority=-1`（`train_pipelines.py:843, 848`）是否真的改善了 overlap，还是反而与 TBE kernel 抢 SM，需要 profiler 对比。
3. **`skip_batch_record_stream` 的收益与风险。** 注释称它替代了"逐 tensor `record_stream`"（`train_pipelines.py:766-770`），但没给出量化收益；其正确性依赖"拷贝与 free 同线程"，在 `async_inplace_copy` / `DataLoadingThread` 场景下是否成立需要验证。
4. **`record_stream` 的 "~780 no-op calls per leaf tensor per step"** 这个数字（`train_pipelines.py:1096-1097`）来源不明，未标注测量条件。
5. **`fill_pipeline` 的 `execute_all_batches` TODO。** `train_pipelines.py:1058-1061` 自述 "doesn't really work here D43546239"，具体失败模式未验证。
6. **justknob 默认值。** `killswitch_emb_lookup_stream_sync`（`utils.py:460-462`）与 `killswitch_rewrite_model_patch_nested_fx_trace`（`utils.py:674-676`）在开源构建下的实际取值未知——决定走 `_start_embedding_lookup_legacy`（有 race）还是 stream-synced 版本。
7. **`delayed_backward` 的接入状态。** context 字段存在（`pipeline_context.py:88-89`）但无流水线读取（§5.3）。是否由仓库外的下游代码使用，需要确认。
8. **`TrainPipelineFusedSparseDist` 的收敛等价性。** 文档自称 experimental 并要求跑 NE parity（`train_pipelines.py:1815-1816`）；`BEFORE_OPTIMIZER` 落点对 `DATA_PARALLEL` 分片会读到"上一迭代的陈旧权重"（`train_pipelines.py:1853-1855`），实际影响面未量化。
9. **`EvalPipelineFusedSparseDist` 的 SM 争用假设。** 文档说 overlap 只在 "UVM forward (TBE) kernel does not monopolize the SMs" 时有收益，并建议配合 `FBGEMM_FORWARD_UVM_BLOCK_LIMIT`（`train_pipelines.py:3015-3019`）——该 env var 的效果未验证。
10. **`TrainPipelineSemiSync` 的 `synchronize()` 必要性。** `train_pipelines.py:2409-2412` 注释只写 "needed to avoid race condition"，未说明具体 race 是什么、是否可以用 event 替代（那会是一次明显的吞吐损失）。
11. **梯度累积与 2D sharding 的交互。** `GradientAccumulationWrapper` 只管 `sync_embeddings` 之外的 optimizer 边界；`DMPCollection.sync()` 的间隔（`train_pipelines.py:258-289`）与 GA 窗口边界是否需要对齐，代码里没有约束。
12. **`PartialWindowPolicy.STEP` + 多 rank 的发散幅度。** 警告信息很明确（`gradient_accumulation.py:788-800`），但没有给出"安全的上限"或自动检测手段。
13. **`TrainPipelineSparseDistCompAutograd` 的实际可用性。** 它打开 `compiled_autograd_verbose=True`（`train_pipelines.py:3655`）并依赖 `torchrec_use_sync_collectives()`（`train_pipelines.py:3746, 3755`），在 `torch.compile` + 多 stream 下是否稳定，未验证。
14. **`online_fqn_ranker` 的自动调参效果。** 打分公式（`online_fqn_ranker.py:37-52`）的权重与阈值来源不明；`build_cross_rank_consensus`（`online_fqn_ranker.py:1049-1208`）在 rank 数很多时的收敛性未验证。
15. **测试覆盖度。** `torchrec/distributed/train_pipeline/tests/` 有 22 个测试文件，但 `TrainPipelineSparseDistLite`、`EvalPipelineFusedSparseDist`、`TrainPipelineSparseDistT`、`EvalPipelineCPUSparse`、`TrainPipelinePrefetchEMS` 等变体未见对应测试文件——它们的行为规约只能从源码推断。
