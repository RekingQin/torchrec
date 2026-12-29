# torchrec.distributed.train_pipeline —— 训练流水线与运行时机制

> 分析基准：仓库 `/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 标签约定：【源码确认】【运行验证】【设计推断】【待验证】。
> 说明：本文所有行号均来自实际读取源码；本机环境缺少 `fbgemm_gpu`（`python -c "import torchrec"` 报 `ModuleNotFoundError: No module named 'fbgemm_gpu'`），因此**没有任何结论来自运行验证**，涉及运行期行为的一律标【待验证】或【设计推断】。

---

## 1. 模块定位与设计目标

推荐系统模型的一个 step 里存在三类彼此独立、可以并行的开销：

1. **H2D 拷贝**：dataloader 产出的 batch 在 CPU（pinned memory），需要搬到 GPU。
2. **稀疏特征的 input_dist**：`ShardedModule.input_dist()` 内部是 all-to-all——先交换 splits（长度信息），再交换 values/lengths/weights 实际数据。两次集合通信。
3. **计算**：embedding lookup（TBE kernel）+ dense forward/backward + optimizer。

朴素串行执行时，这三段首尾相接，GPU 在等待 CPU 拷贝和等待通信时大量空转。`train_pipeline` 的目标就是把这三段放到**不同的 CUDA stream** 上，让它们跨 step 重叠，同时**不改变训练的数学语义**（loss 轨迹与同步训练一致）。

【源码确认】`torchrec/distributed/train_pipeline/train_pipelines.py:734-748` 的类文档直接写明 `TrainPipelineSparseDist` 的三段式设计：

```
stage 3: forward, backward - uses default CUDA stream
stage 2: ShardedModule.input_dist() - uses data_dist CUDA stream
stage 1: device transfer - uses memcpy CUDA stream
```

【源码确认】其前提条件（`train_pipelines.py:743-748`）：

- `input_dist()` 只对调用图中的 **top-level** sharded module 做，即该模块的输入只能由对 batch 的 `getattr` 得到；
- 模型必须能被符号化 trace（`ShardedModule` 与 `DistributedDataParallel` 除外）。

这两条约束是整个模块其余复杂度的根源：因为要在 forward 之前就发起 input_dist，流水线必须**把 sharded module 的 forward 从模型 forward 里"摘出来"**，这由 `_rewrite_model` 用 FX tracing 完成（见 §8）。

【源码确认】模块还需与这些外部机制协作：

| 协作对象 | 位置 | 关系 |
| --- | --- | --- |
| `ShardedModule` | `torchrec/distributed/types.py:1295-1386` | `input_dist` / `compute` / `output_dist` / `compute_and_output_dist` / `prefetch`；`is_pipelined` 标记由流水线翻转（`types.py:1326-1327`） |
| `DistributedModelParallel` / `DMPCollection` | `torchrec/distributed/model_parallel.py` | `_rewrite_model` 会解包 DMP（`utils.py:639-640`）；2D sharding 下按 batch 间隔调用 `model.sync()`（`train_pipelines.py:258-289`） |
| `Multistreamable` / `Pipelineable` | `torchrec/streamable.py:15-46` | batch 与 module context 必须实现 `record_stream`；batch 必须实现 `to(device, non_blocking)` |
| `EmbeddingBagCollectionContext` | `torchrec/distributed/embeddingbag.py:580-597` | module context，实现 `record_stream`；带 `early_releasable_inputs`、`defer_dp_lookup` |
| FBGEMM TBE / 融合 optimizer | `torchrec/distributed/batched_embedding_kernel.py` | `TrainPipelineFusedSparseDist` 假设 embedding 在 fused backward 里原地更新（`train_pipelines.py:1809-1816`） |

---

## 2. 目录与文件组织

【源码确认】`torchrec/distributed/train_pipeline/` 共 20 个源文件（约 14.9k 行），加 `torchrec/distributed/` 下 6 个相关文件：

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `train_pipelines.py` | 3763 | 所有单体流水线：`TrainPipeline` 抽象、`TrainPipelineBase`、`TrainPipelinePT2`、`TrainPipelineSparseDist`、`TrainPipelineSparseDistLite`、`TrainPipelineFusedSparseDist`、`TrainPipelineSemiSync`、`PrefetchTrainPipelineSparseDist`、`EvalPipelineSparseDist`、`EvalPipelineFusedSparseDist`、`StagedTrainPipeline`、`TrainPipelineSparseDistCompAutograd` |
| `utils.py` | 1306 | 核心工具：`_to_device`、`_wait_for_batch`、`_start_data_dist`/`_wait_data_dist`、embedding lookup 启动、`_rewrite_model`/`_pipeline_detach_model`、`DataLoadingThread`、prefetch、`AsyncInplaceCopyMixin`/`FutureDeque` |
| `pipeline_stage.py` | 725 | 通用 stage 抽象 `PipelineStage` 与 `SparseDataDistUtil`（供 `StagedTrainPipeline` 使用） |
| `pipeline_context.py` | 184 | per-batch 上下文家族：`TrainPipelineContextLite` / `TrainPipelineContext` / `Prefetch*` / `Embedding*` / `PEC*` / `CPUEmbedding*` |
| `runtime_forwards.py` | 562 | forward 替换体：`BaseForward`、`PipelinedForward`、`EmbeddingPipelinedForward`、`InSync*`、`PEC*`、`Prefetch*`、`KJTAllToAllForward` |
| `tracing.py` | 860 | FX `Tracer`（自定义 leaf）、`NodeArgsHelper`、各类 `ArgInfoStep` |
| `postproc.py` | 297 | `PipelinedPostproc`（把 postproc 模块的执行前移到 input_dist 阶段并缓存结果） |
| `types.py` | 216 | `ArgInfo`/`CallArgs`/`BaseArgInfoStep`、`PipelineState`、`PipelinePhase`、`PipeliningDiagnostic*` |
| `pipeline_dataclass.py` | 146 | `@pipeline_dataclass`：可被流水线重放构造的 frozen dataclass 约束校验 |
| `gradient_accumulation.py` | 1121 | `GradientAccumulationConfig`、`GradientAccumulationWrapper`、`_GAOptimizerWrapper` |
| `backward_injection.py` | 681 | 反向 hook 注入：`InjectionSite`、`InjectionTargetType`、`OutputDistTensorFinder` 等 |
| `delayed_backward.py` | 173 | 跨 output-dist 边界延迟反向：`DelayedBackwardTensor`、`detach_output_dist_tensors`、`run_delayed_backward` |
| `bucket_view_zeroing.py` | 156 | 梯度累积窗口起点保留 DDP bucket-view 别名的原地清零 |
| `fsdp_sync_suppression.py` | 111 | 梯度累积期间抑制原生 FSDP2 的 all-reduce / reshard |
| `online_fqn_ranker.py` | 1561 | 在线为 memory-bouncer 选择 restore hook 的 FQN 排序器 |
| `pec_train_pipeline.py` | 601 | `TrainPipelinePEC`（Precomputed Embedding Collection 的 compute-ahead 流水线） |
| `experimental_pipelines.py` | 2415 | 实验性流水线：train/eval hybrid、CPU eval、bwd-opt、opt-stash、emb-stash、prefetch-EMS、eval-prefetch、prefetch-fused |
| `batch_attribution.py` | 24 | 仅转发 `torchrec/distributed/batch_attribution.py` 的符号 |
| `__init__.py` | 47 | 公共导出面 |
| `tests/` | 22 个文件 | 单测（未运行，见 §13） |
| `../memory_stashing.py` | 1766 | `MemoryStashingManager`、`chunked_copy_`、`StashingConfig`（HBM↔CPU 暂存） |
| `../tensor_pool.py` / `../keyed_jagged_tensor_pool.py` / `../object_pool.py` | 648 / 717 / 150 | **分布式 K-V 存储**（`ShardedModule` 子类），不是流水线显存复用池，见 §7.3 |
| `../batch_attribution.py` | 144 | `AttributedBatch`、异常归属 |
| `../attributed_logging.py` | 159 | `attributed_logger` 装饰器 |

【源码确认】`__init__.py:9-47` 的公共 API 仅暴露：`GradientAccumulationConfig`/`Wrapper`、`In`/`Out`/`TrainPipelineContext`/`TrainPipelineContextLite`、`SparseDataDistUtil`/`StageOut`、`ArgInfoStepFactory`/`Tracer`、8 个流水线类、`ArgInfo`/`CallArgs`、以及 `utils` 里 6 个函数。`experimental_pipelines`、`pec_train_pipeline`、`online_fqn_ranker`、`backward_injection` 都不在默认导出面。

---

## 3. Pipeline 抽象与类体系

### 3.1 `TrainPipeline` 抽象基类

【源码确认】`train_pipelines.py:211-303`。核心只有**一个抽象方法**：

```python
class TrainPipeline(abc.ABC, Generic[In, Out]):
    @abc.abstractmethod
    def progress(self, dataloader_iter: Iterator[In]) -> Out: ...   # :214-216
```

其余都是带默认实现的钩子：

| 成员 | 位置 | 默认行为 |
| --- | --- | --- |
| `__init__` | `:218-224` | 初始化 `_state = PipelineState.IDLE`、`_last_processed_batch_metadata = None`，并打日志（`logger.info` + `one_time_rank0_logger.info`） |
| `supports_batch_attribution` | `:226-234` | `False`；子类用 `type(self).progress is X.progress` 判断自己是否**未覆写** `progress`（见 `:334-335`、`:774-775`） |
| `_get_optimizer_context` | `:236-240` | `None` |
| `get_last_processed_batch_metadata` | `:242-248` | 返回 `_last_processed_batch_metadata`；**处理失败时不得推进** |
| `get_current_batch_index` | `:250-256` | `None` |
| `sync_embeddings` | `:258-289` | 仅当 `model` 是 `DMPCollection` 且 `interval_batches` 非 None 时，每 N 个 batch 调用 `model.sync()`（2D sharding） |
| `reset` | `:291-303` | no-op；文档明确其语义：**丢弃所有 in-flight batch 与 context、清除 dataloader 耗尽状态**，使得切换 iterator 后不会消费旧 iterator 预取的数据 |

【源码确认】`supports_batch_attribution` 的实现模式很特别（`:334-335`）：

```python
@property
def supports_batch_attribution(self) -> bool:
    return type(self).progress is TrainPipelineBase.progress
```

即：**只有直接继承 `progress` 而不覆写的子类才声明支持 batch 归属**。一旦子类覆写了 `progress` 却忘了实现归属契约，该属性自动变 `False`（保守失败）。【设计推断】这是为了避免"子类改了 batch 所有权却没同步归属访问器"的静默错误。

### 3.2 类继承关系

```mermaid
classDiagram
    class TrainPipeline~In,Out~ {
        <<abstract>>
        +progress(dataloader_iter) Out
        +reset()
        +sync_embeddings(model, interval, context)
        +get_current_batch_index()
        +get_last_processed_batch_metadata()
        +supports_batch_attribution
        -_state: PipelineState
    }
    class TrainPipelineBase~In,Out~ {
        -_memcpy_stream
        -_cur_batch / _cur_context / _prev_context
        +progress()
    }
    class TrainPipelinePT2~In,Out~
    class TrainPipelineSparseDist~In,Out~ {
        -_memcpy_stream
        -_data_dist_stream
        +batches: Deque
        +contexts: Deque
        +enqueue_batch() / dequeue_batch()
        +start_sparse_data_dist() / wait_sparse_data_dist()
        +detach() / attach()
        +register_backward_hook()
    }
    class AsyncInplaceCopyMixin~In~
    class TrainPipelineSparseDistLite
    class TrainPipelineFusedSparseDist
    class TrainPipelineSemiSync
    class PrefetchTrainPipelineSparseDist
    class EvalPipelineSparseDist
    class EvalPipelineFusedSparseDist
    class TrainPipelineSparseDistCompAutograd
    class StagedTrainPipeline~In,StageOut~
    class TrainPipelinePEC

    TrainPipeline <|-- TrainPipelineBase
    TrainPipelineBase <|-- TrainPipelinePT2
    TrainPipeline <|-- TrainPipelineSparseDist
    AsyncInplaceCopyMixin <|-- TrainPipelineSparseDist
    TrainPipelineSparseDist <|-- TrainPipelineSparseDistLite
    TrainPipelineSparseDist <|-- TrainPipelineFusedSparseDist
    TrainPipelineSparseDist <|-- TrainPipelineSemiSync
    TrainPipelineSparseDist <|-- PrefetchTrainPipelineSparseDist
    TrainPipelineSparseDist <|-- EvalPipelineSparseDist
    TrainPipelineFusedSparseDist <|-- EvalPipelineFusedSparseDist
    TrainPipelineSparseDist <|-- TrainPipelineSparseDistCompAutograd
    TrainPipelineSparseDist <|-- TrainPipelinePEC
    TrainPipeline <|-- StagedTrainPipeline
```

【源码确认】类定义行：`TrainPipeline` `:211`、`TrainPipelineBase` `:325`、`TrainPipelinePT2` `:582`、`TrainPipelineSparseDist` `:733`、`TrainPipelineSparseDistLite` `:1587`、`TrainPipelineFusedSparseDist` `:1807`、`TrainPipelineSemiSync` `:2198`、`PrefetchTrainPipelineSparseDist` `:2541`、`EvalPipelineSparseDist` `:2849`、`EvalPipelineFusedSparseDist` `:3000`、`StagedTrainPipeline` `:3197`、`TrainPipelineSparseDistCompAutograd` `:3617`；`TrainPipelinePEC` 在 `pec_train_pipeline.py:36`。

【源码确认】`_pipelined_forward_type` 是子类切换 forward 替换体的开关：`PipelinedForward`（`:778`）、`InSyncEmbeddingPipelinedForward`（`:1869`）、`EmbeddingPipelinedForward`（`:2226`）、`PrefetchPipelinedForward`（`:2632`）、`PECPipelinedForward`（`pec_train_pipeline.py:42`）。

### 3.3 `TrainPipelineBase`：两段式（只有 H2D 重叠）

【源码确认】`:325-579`。文档（`:326-331`）：只用两条 stream——`self._memcpy_stream` 搬数据，default stream 跑 forward/backward/optimizer。

- `_memcpy_stream` 仅在 `device.type in ["cuda","mtia"]` 时创建（`:357-361`），`_stream_context` 同理（`:369-373`）。
- `_connect`（`:402-423`）：首次 `progress` 时取第一个 batch、创建 `TrainPipelineContextLite`、并发起 H2D。
- `progress`（`:502-575`）的顺序是：`reset_data_iter_if_needed` → `_connect`（若未连接）→ 取 next batch（**host 侧先取下一个 batch**）→ `zero_grad` → `_wait_for_batch(cur_batch)` → forward → **立即把 `_cur_batch`/`_cur_context` 推进到 next**（`:550-552`），保留 `_prev_context` 供 backward/optimizer 归属 → backward → `_copy_batch_to_gpu(next)` → optimizer step。
- 【源码确认】`:567-573`：只有 backward/copy/optimizer 全部成功，才更新 `_last_processed_batch_metadata`；`finally` 里清空 `_prev_context`。

【源码确认】`_wait_for_batch`（`:448-456`）在 in-place copy 模式下传 `record_stream=False`，注释说明 in-place 拷贝的目标张量分配在调用方当前 stream 上，allocator 会自行早退。

### 3.4 状态机

【源码确认】`PipelineState` 定义于 `types.py:85-97`（`IDLE` / `CALL_FWD` / `CALL_BWD` / `UNKNOWN`）。`TrainPipelineSparseDist.progress` 中：

- `:1127` `self._state = PipelineState.IDLE`
- `:1167` forward 前 `CALL_FWD`
- `:1182` backward 前 `CALL_BWD`

`TrainPipelineBase` 与 `TrainPipelinePT2` **不设置** `_state`（【源码确认】`:502-575` 中无赋值）。

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> CALL_FWD: progress() 入口置 IDLE<br/>fill_pipeline / zero_grad / wait_for_batch 之后
    CALL_FWD --> CALL_BWD: _model_fwd 返回 (losses, output)<br/>training=True
    CALL_FWD --> IDLE: eval 模式 / model.training=False
    CALL_BWD --> IDLE: backward + sync_embeddings + optimizer_step + dequeue_batch
    IDLE --> [*]: batches 为空 → raise StopIteration
```

【源码确认】`train_pipelines.py:219` 注释说明 `_state` "used in training recover scenarios"。【设计推断】恢复训练时据此判断中断发生在 forward 还是 backward，从而决定是否需要重跑 optimizer；仓库内未见读取方，属【待验证】。

`PipelinePhase`（`types.py:100-164`）是另一套**更细的阶段枚举**（`COPY_BATCH_TO_DEVICE` / `INPUT_SPLITS_DIST` / `INPUT_DATA_DIST` / `EMBEDDING_LOOKUP` / `EMBEDDING_OUTPUT_DIST` / `DENSE_FORWARD` / `DENSE_BACKWARD` / `EMBEDDING_GRAD_DIST` / `EMBEDDING_BACKWARD` / `EMBEDDING_UPDATE` / `DENSE_OPTIMIZER_STEP`），目前**在 `train_pipeline/` 内无任何引用**（grep 无命中），属预留枚举。

---

## 4. `TrainPipelineSparseDist` 深入剖析

### 4.1 状态载体：两条 deque

【源码确认】`:863-866`：

```python
self._next_index: int = 0
self.contexts: Deque[TrainPipelineContext] = deque()
self._pipelined_modules: List[ShardedModule] = []
self._pipelined_postprocs: List[PipelinedPostproc] = []
self.batches: Deque[Optional[In]] = deque()
```

【源码确认】`progress` 文档（`:1120-1125`）声明容量为 3：

```
batches[0]: current batch, emb_lookup + output_dist + fwd/bwd/opt (expecting input_dist)
batches[1]: next batch, input_dist (expecting copied to device)
batches[2]: i+2 batch, copy_batch_to_gpu (expecting non-exhausted dataloader iter)
```

稳态下 `progress` 开头 `len(batches) == 2`（`fill_pipeline` 在 `>=2` 时直接返回，`:1055-1056`），中途 `enqueue_batch` 变成 3，末尾 `dequeue_batch` 回到 2。`fill_pipeline` 的注释（`:1045`）说 "max pipelined len(batches) == 2 (capacity)"，与 `progress` 的 3 是**不同视角**（前者指 fill 阶段的目标，后者指 step 内的瞬时峰值）。

- `enqueue_batch`（`:1010-1028`）：取 batch + H2D + 建 context，`batches.append` / `contexts.append`，`_batch_count += 1`；返回 `False` 表示 dataloader 已空。
- `dequeue_batch`（`:1030-1040`）：`popleft` 两条 deque，**此时才**更新 `_last_processed_batch_metadata`，并在队列仍非空时 `_set_module_context(self.contexts[0])`——把 forward 替换体的 context 切到下一个 batch。

### 4.2 三条 stream 与创建方式

【源码确认】`:842-851`：

```python
self._memcpy_stream    = Stream(priority=-1)   # H2D
self._data_dist_stream = Stream(priority=-1)   # input_dist (all2all)
```

两条 stream 都用 `priority=-1`（高优先级）。default stream 不显式创建，用 `torch.get_device_module(device).current_stream()` 现取（`:1229`）。

【源码确认】`:828-834`：CUDA 设备上断言 `not is_torchdynamo_compiling()`——"Train Pipelines rely on cuda streams, which is not supported by Dynamo"。

### 4.3 一次 step 的完整分解

【源码确认】`progress`（`:1119-1196`）逐步：

| # | 代码 | 位置 | 所在 stream | 作用 |
| --- | --- | --- | --- | --- |
| 0 | `_state = IDLE`；未 attach 则 `attach()` | `:1127-1131` | — | 兜底 re-attach |
| 1 | `fill_pipeline(dataloader_iter)` | `:1134` | — | 仅冷启动生效 |
| 2 | `if not self.batches: raise StopIteration` | `:1137-1141` | — | 正常终止 |
| 3 | `_set_module_context(self.contexts[0])` | `:1144` | — | 让 forward 替换体指向 batch i |
| 4 | `optimizer.zero_grad()` | `:1146-1148` | default | 仅 training |
| 5 | `_wait_for_batch()` | `:1152` | default ← data_dist | default stream 等 data_dist stream |
| 6 | `clear_sparse_data_dist_inputs(contexts[0])` | `:1154-1155` | data_dist | 可选，提前释放 a2a 输入 |
| 7 | `start_sparse_data_dist(batches[1], contexts[1])` | `:1157-1159` | data_dist ← memcpy | batch i+1 的 splits a2a |
| 8 | `enqueue_batch(dataloader_iter)` | `:1161-1163` | memcpy | batch i+2 的 H2D（默认在 forward **之前**） |
| 9 | `_model_fwd(batches[0])` | `:1166-1168` | default | forward；内部 `PipelinedForward` 消费 batch i 的 input_dist 结果并发起 lookup/output_dist |
| 10 | `enqueue_batch`（若 `enqueue_batch_after_forward`） | `:1170-1174` | memcpy | 把 H2D 挪到 forward 之后，避免与 UVM lookup 抢 PCIe |
| 11 | `wait_sparse_data_dist(contexts[1])` | `:1176-1178` | data_dist | 完成 splits a2a → 发起数据 a2a |
| 12 | `_backward(losses)` | `:1180-1183` | default | `torch.sum(losses, dim=0).backward()` |
| 13 | `sync_embeddings(...)` | `:1185-1189` | default | 2D sharding 同步 |
| 14 | `_optimizer_step()` | `:1192-1193` | default | dense optimizer |
| 15 | `dequeue_batch()` | `:1195` | — | 出队 + 切 context |

【源码确认】`enqueue_batch_after_forward` 的注释（`:1171-1173`）说明动机：H2D 拷贝放在 forward 之后，"so that the H2D copy doesn't compete for pcie bandwidth with embedding lookup from UVM/UVM_CACHING"。

### 4.4 stream / event 同步点

【源码确认】三个关键同步：

1. **data_dist 等 memcpy**（`start_sparse_data_dist`，`:1465-1489`）：在 `with self._stream_context(self._data_dist_stream)` 内先 `_wait_for_batch(batch, self._memcpy_stream, record_stream=not self._skip_batch_record_stream, context=context)`（`:1476-1481`），再 `_start_data_dist`。
2. **default 等 data_dist**（`_wait_for_batch`，`:1087-1105`）：`_wait_for_batch(batches[0], self._data_dist_stream, ...)`。
3. **forward 内的 data_dist → default**（`PipelinedForward.__call__`，`runtime_forwards.py:129-156`）：在 dist stream 上下文里 `request.wait()`（`:129-138`），随后 `current_stream().wait_stream(self._stream)`（`:144-147`），并对 `data` 与 `ctx` 调 `record_stream(cur_stream)`（`:153-154`）。

【源码确认】`_wait_for_batch` 的实现语义（`utils.py:210-247`）：`curr_stream.wait_stream(stream)`，若 `record_stream=True` 再 `batch.record_stream(curr_stream)`；docstring 详细解释了 caching allocator 只追踪创建 stream 的默认行为，以及跨 stream 使用必须 `record_stream`。

【源码确认】`skip_batch_record_stream`（`:765-770`、`:990-1008`）提供另一种方案：不做逐张量 `record_stream`，而是在每次 batch copy 前让 memcpy stream `wait_stream` 消费方 stream（default 与 data_dist），注释说明其前提是"batch copy 与 free 发生在同一线程"。

```mermaid
sequenceDiagram
    autonumber
    participant CPU as 主线程
    participant M as memcpy_stream
    participant D as data_dist_stream
    participant C as default_stream(compute)

    Note over CPU: step N 开始，batches=[i, i+1, i+2]
    CPU->>D: start_sparse_data_dist(batches[i+1])
    D->>M: _wait_for_batch → D.wait_stream(M)
    D->>D: _start_data_dist: module.input_dist() → splits a2a
    CPU->>M: enqueue_batch → copy_batch_to_gpu(batches[i+2]) (non_blocking H2D)
    CPU->>C: _wait_for_batch(batches[i]) → C.wait_stream(D)
    CPU->>C: forward: PipelinedForward<br/>在 D 上 request.wait() → tensors a2a 完成<br/>C.wait_stream(D) + record_stream<br/>compute_and_output_dist (lookup + output_dist)
    CPU->>D: wait_sparse_data_dist(contexts[i+1]) → 发起数据 a2a
    CPU->>C: backward / sync_embeddings / optimizer.step
    CPU->>CPU: dequeue_batch → _set_module_context(contexts[1])
```

### 4.5 awaitable 如何实现跨 step 流水

【源码确认】`_start_data_dist`（`utils.py:312-359`）对每个 pipelined module：

1. `forward.args.build_args_kwargs(batch)` 从 batch 重建实参（`types.py:77-82`）；
2. `module.preprocess_input(args, kwargs)`；
3. `module_ctx = module.create_context()`，按 `context.version` 存入 `module_contexts`（v1）或 `module_contexts_next_batch`（v0）；
4. `context.input_dist_splits_requests[forward.name] = module.input_dist(module_ctx, *args, **kwargs)` —— 得到 **splits awaitable**；
5. `_clear_releasable_inputs(context)`（`:357`）：所有 module 的 input_dist 调用完成后，清掉原始 KJT 的 storage（`utils.py:269-291`，按 `early_releasable_inputs` 调 `kjt.clear_storage()`）；
6. `_fuse_input_dist_splits(context)`（`:359` → `:497-528`）：按 process group 把多个 `KJTListSplitsAwaitable` 合并为 `FusedKJTListSplitsAwaitable`，减少 splits 阶段的集合通信次数。

【源码确认】`_wait_data_dist`（`utils.py:362-366`）：

```python
for names, awaitable in context.fused_splits_awaitables:
    for name, request in zip(names, awaitable.wait()):
        context.input_dist_tensors_requests[name] = request
```

即：**splits a2a 完成 → 返回"数据 a2a 的 awaitable"**。`wait_sparse_data_dist`（`train_pipelines.py:1491-1504`）在 data_dist stream 上调用它，然后清空 `input_dist_splits_requests` 与 `fused_splits_awaitables`。

【源码确认】`PipelinedForward.__call__`（`runtime_forwards.py:112-156`）在 forward 时 `pop` 掉 `input_dist_tensors_requests[self._name]` 并 `wait()`，得到 `KJTList`；随后 `ctx = self._context.module_contexts.pop(self._name)`，返回 `self._module.compute_and_output_dist(ctx, data)`——即 lookup + output_dist 的 `LazyAwaitable`。

【源码确认】`PipelinedForward` 有两条硬约束：

- 同一 embedding module **一次 forward 只能被调用一次**（`:113-127`，错误信息明确列出可用 names）；
- 找不到 input_dist 结果时抛 `AssertionError`（`:115-124`）。

【源码确认】`_override_input_dist_forwards`（`utils.py:773-803`）把每个 `input_dist._dist.forward`（`KJTAllToAll`）替换成 `KJTAllToAllForward`（`runtime_forwards.py:501-562`），后者直接构造 `KJTSplitsAllToAllMeta` 并对 splits 做 int32 溢出检查（`_check_int_overflow`）。这一步必须在 input dist 初始化之后调用（`:778` 注释）。

【源码确认】`_fuse_input_dist_splits` 的效果是"把同一个 PG 上多个 module 的 splits a2a 合成一次"，从而让 `_wait_data_dist` 的 `awaitable.wait()` 一次拿到所有 module 的 tensors request。

### 4.6 冷启动：`fill_pipeline`

【源码确认】`:1042-1082`：

- `len(batches) >= 2` → 直接返回（稳态 no-op）；
- `batches` 非空且 `_execute_all_batches` → 返回（只剩最后一个 batch）；
- 否则 `enqueue_batch` 取 batch i → `_init_pipelined_modules(batches[0], contexts[0], _pipelined_forward_type)` → `wait_sparse_data_dist(contexts[0])` → 再 `enqueue_batch` 取 batch i+1。

`_init_pipelined_modules`（`:1263-1279`）：若 `_pipelined_modules` 已非空，只做 `_set_module_context` + `start_sparse_data_dist`；否则走 `_pipeline_model`（`:1213-1249`）：`_rewrite_model` → 可选 `_free_features_storage_early` → `start_sparse_data_dist(batch, context)` → `_override_input_dist_forwards`。

【源码确认】`:1059-1060` 的 TODO 指出 `_execute_all_batches` 在 `fill_pipeline` 里"并不真的工作"，dataloader 耗尽时会在 `copy_to_gpu` 抛异常。

### 4.7 H2D 的三种模式

| 模式 | 入口 | 位置 | 特点 |
| --- | --- | --- | --- |
| 普通 copy | `copy_batch_to_gpu` | `:1334-1368` | 在 memcpy stream 上下文里 `_to_device(batch, device, non_blocking=True)`；目标张量分配在 memcpy stream，因此后续 `record_stream` **必须**保留 |
| in-place copy | `inplace_copy_batch_to_gpu` | `:1370-1423` | `_to_device(..., data_copy_stream=self._memcpy_stream)`；目标分配在调用方当前 stream，`record_stream` 变 no-op，可省掉大量调用（`:1093-1103` 注释说"~780 no-op calls per leaf tensor per step"） |
| 异步 in-place copy | `AsyncInplaceCopyMixin` | `utils.py:1155-1306` | 把 H2D 的 **dispatch** 丢到后台单线程；batch 队列换成 `FutureDeque`（`utils.py:1118-1141`），在消费时惰性 `Future.result()` |

【源码确认】异步 in-place copy 的正确性论证（`utils.py:1169-1173`）：worker 线程有自己的 current stream，因此在**主线程**捕获 `alloc_stream = current_stream(device)`（`:1240`），在 worker 里重新进入它（`:1242-1251`），从而复现同步语义。

【源码确认】`async_next_batch`（`utils.py:1256-1294`）独立于 `async_inplace_copy`：只把 `next(dataloader_iter)` 提前放到另一个线程，不额外占用 device batch；换 iterator 时取消 pending future（`:1276-1281`）。

### 4.8 detach / attach

【源码确认】`detach`（`:925-948`）：调 `_pipeline_detach_model`（`utils.py:560-602`）还原 pipelined module 的 `forward`、`KJTAllToAll.forward`，并按**嵌套 fqn 路径**还原 postproc 模块（`:599-602`），返回原模型；in-flight batch 保留。`attach`（`:950-973`）：若有 context 则用 `contexts[0]` 重新 `_pipeline_model`；否则清空 `_pipelined_modules`/`_pipelined_postprocs`，等下次 `progress` 重写。

【源码确认】`register_backward_hook` 的注释（`:1305-1307`）提醒：重新 attach 会重跑 `_pipeline_model`，**调用方必须先 remove 旧 handle**，否则 hook 会在同一模块上叠加。

---

## 5. Prefetch / Eval / 实验性流水线

### 5.1 `PrefetchTrainPipelineSparseDist`

【源码确认】`:2541-2846`。文档（`:2550-2592`）声明 4 段、3 个 in-flight batch：

| Stage | batch | stream | 操作 |
| --- | --- | --- | --- |
| 1 | i+2 | memcpy | H2D |
| 2 | i+1 | data_dist | input_dist |
| 3 | i+1 | prefetch | embedding cache prefetch |
| 4 | i | default | forward/backward/optimizer |

与 `TrainPipelineSparseDist` 的差异（【源码确认】）：

| 维度 | SDD | Prefetch SDD |
| --- | --- | --- |
| forward 替换体 | `PipelinedForward`（`:778`） | `PrefetchPipelinedForward`（`:2632`） |
| stream 数量 | 3 | 4（多 `_prefetch_stream` 与 `_default_stream`，`:2669-2678`） |
| `_wait_for_batch` 等的 stream | `_data_dist_stream`（`:1092`） | `_prefetch_stream`（`:2726`） |
| forward 时的数据来源 | `input_dist_tensors_requests` | `module_input_post_prefetch`（`runtime_forwards.py:413-435`） |
| step 内顺序 | start_dist(i+1) 在 forward 前，wait_dist(i+1) 在 forward 后 | `wait_sparse_data_dist(i+1)` 在 forward **前**（`:2777-2778`），`_prefetch(i+1)` 在 forward **后**（`:2796-2797`），`start_sparse_data_dist(i+2)` 在 step **末尾**（`:2808-2809`） |
| 显存 | 2~3 batch | 3 batch（文档 `:2591`） |

【源码确认】`progress`（`:2733-2813`）的关键注释：

- `:2772-2776`：在 forward 之前完成 i+1 的 splits a2a 并发起数据 a2a，"so the tensor data transfer overlaps with forward compute"；
- `:2784-2791`：forward 之后立刻 `clear()` 掉 batch i 的 `module_input_post_prefetch` / `module_contexts_post_prefetch`，让 caching allocator 能把块复用给 i+1 的 prefetch；
- `:2793-2795`：数据 a2a 有整个 forward 的时间完成，所以 prefetch 里的 `request.wait()` 应该很快返回。

【源码确认】`prefetch_embeddings`（`utils.py:964-1038`）：

1. `data_dist_stream is None` 直接返回（`:989-990`）；
2. 在 data_dist stream 上 `request.wait()` 得到 `dist_input`（`:1010-1014`）；
3. `cur_stream.wait_stream(data_dist_stream)`（`:1018`）；
4. 对 `dist_input` 与 `module_context` 在 `cur_stream` 和 `forward_stream` 上 `record_stream`（`:1024-1028`）；
5. `sharded_module.prefetch(ctx=..., dist_input=..., forward_stream=...)`（`:1030-1034`）；
6. 结果写入 `context.module_input_post_prefetch` / `module_contexts_post_prefetch`，并从 `module_contexts` 中 `pop`（`:1035-1038`）。

`_prefetch_embeddings`（`utils.py:1041-1091`）是 `SparseDataDistUtil.prefetch` 用的旧版，返回 `Dict[str, KJTList]`。

### 5.2 `EvalPipelineSparseDist`

【源码确认】`:2849-2997`。用 `DataLoadingThread`（`utils.py:818-961`）在后台线程做 H2D：

- 线程是 daemon（`:829`），run 里先 `torch.cuda.set_device(self._device)`（`:856-861`）；
- 双 `threading.Event` 做单槽缓冲：`_buffer_empty_event` / `_buffer_filled_event`（`:831-832`）；
- dataloader 抛 `StopIteration` → `_stop=True` + set filled（`:874-877`）；
- **可重试异常**（`exception.is_retryable`，`utils.py:810-815`）跳过该 batch 并 `continue`（`:878-885`）；不可重试异常存 `_exception` 并退出（`:886-893`），主线程 `get_next_batch_with_metadata` 时重新抛出（`:946-950`）；
- 拷贝在 `torch.get_device_module(device).stream(self._memcpy_stream)` 内进行（`:900-908`），memcpy stream 由外部传入（`:2937`）并带 `priority=-1`。

`progress`（`:2930-2997`）：首次调用创建线程、取 batch 0、`_init_pipelined_modules`、`wait_sparse_data_dist(contexts[0])`；之后每 step：取下一个 batch → `_wait_for_batch(batches[0], _data_dist_stream)` → `start_sparse_data_dist(batches[1])` → forward（`_eval_model_forward`，`:2917-2925`）→ `wait_sparse_data_dist(contexts[1])` → `dequeue_batch`。**没有 backward/optimizer**。

【源码确认】`reset`（`:2911-2915`）会 `stop()` 并丢弃线程；耗尽时也调 `reset()`（`:2973`），保证下次从新 iterator 开始。

### 5.3 `TrainPipelineFusedSparseDist`

【源码确认】`:1807-2195`。把 embedding lookup 放到独立 stream，与上一个 step 的 optimizer 重叠。前提（`:1811-1815`）：**embedding 在 fused backward 中原地更新**，因此 lookup 不依赖 optimizer；"这个假设在有 feature processor 时不成立"、"仍是实验性，需要 NE parity 测试"。

【源码确认】`emb_lookup_stream` 四种取值（`:1928-1956`）：`new`（新 stream）、`current`（默认 stream）、`data_dist`（默认，注释说"减少每个 stream 的 caching allocator 预留显存"）、`new_for:<FQN>`（只把指定 module 移到新 stream）。

【源码确认】lookup 的放置点由 `_resolve_embedding_lookup_phase`（`:1782-1805`）解析为 `EmbeddingLookupPhase`：`PROGRESS_START`（默认）、`AFTER_DATA_DIST`、`BEFORE_OPTIMIZER`（两者同时为 True 会 `ValueError`）。放置点由 `_maybe_start_embedding_lookup_at`（`:1973-1985`）在 `progress` 的三个位置触发（`:2143`、`:2165`、`:2187`）；`BEFORE_OPTIMIZER` 模式下 batch 0 的 lookup 在 `fill_pipeline` 里补发（`:1958-1971`）。

【源码确认】`defer_pipeline_stream_fences`（`:1996-2011`、`runtime_forwards.py:298-329`）：不整条 stream `wait_stream`，而是每个 module 记一个 `Event`（`context.embedding_lookup_events`），forward 时 `cur_stream.wait_event(event)`；`detach_embeddings` 改为只做 `record_stream`（不 detach），让 `loss.backward()` 直接流到 fused-TBE。

【源码确认】`defer_dp_lookup`（`:2046-2061`）：给支持的 module context（`EmbeddingCollectionContext` / `EmbeddingBagCollectionContext`，判定见 `utils.py:128-135`）打 `defer_dp_lookup = True`，把 data-parallel lookup 推迟到 runtime forward 消费 embedding 时。

【源码确认】`_start_embedding_lookup` 有两条实现（`utils.py:453-469`），由 justknob `pytorch/torchrec:killswitch_emb_lookup_stream_sync` 切换：

- legacy（`:369-394`）：只在 target stream 上 `record_stream`，当 lookup 跑在第三条 stream 上时存在竞争；
- stream-synced（`:397-450`）：在 source stream 上 `record_event`，让 consumer `wait_event`，并对所有消费 stream 做 `record_stream`；注释特别说明用 `discard()` 而非 `!=`，因为 `torch.Stream.__ne__` 对 `None` 一律返回 False。

### 5.4 `TrainPipelineSemiSync`

【源码确认】`:2198-2538`。"半同步"：batch B 的预测使用 B-2 更新的参数，从而让 B 的 embedding all-to-all 能与 B-1 的 forward 完全重叠（`:2200-2204`）。

- forward 替换体 `EmbeddingPipelinedForward`（`:2226`），在 forward 里把 embedding **detach** 并 `retain_grad`（`runtime_forwards.py:224-270`），把 `embedding_tensors` / `embedding_features` / `detached_embedding_tensors` 存进 context；
- `embedding_backward`（`:2427-2459`）在 dense backward 之后单独 `torch.autograd.backward(embs_to_backprop, grads_to_use)`；对 `grad is None` 且 `numel != 1` 的特征跳过并在 index==0 时告警；
- `start_batch`（默认 900，`:2235`）之前是同步训练；`is_semi_sync`（`:2319-2323`）依据 `contexts[0].index >= start_batch`；
- `stash_gradients=True` 时用 `_grad_swap`（`:2267-2272`）把 dense 梯度存起来延后一步应用，实现"真半同步"；
- **用 Event 而不是 wait_stream**：`copy_batch_to_gpu`（`:2461-2482`）、`start_sparse_data_dist`（`:2487-2512`）、`start_embedding_lookup`（`:2514-2538`）都往 `context.events` 里 append `Event`，由 `_wait_for_events`（`utils.py:250-266`）统一 `event.wait()` 后清空；
- 非半同步阶段显式 `synchronize()` 避免竞争（`:2409-2412`）。

### 5.5 `TrainPipelineSparseDistLite`

【源码确认】`:1587-1772`。把 `_data_dist_stream` 设为 `None`（`:1689`），只保留 memcpy stream；`fill_pipeline` 只填 1 个 batch（`:1691-1703`）；`progress`（`:1721-1772`）里 input_dist **留在关键路径上**（`_init_pipelined_modules` → `wait_sparse_data_dist` → forward）。文档声称约 4-5% QPS 提升、显存开销约 1 个 batch（`:1616-1617`，【设计推断】为经验数字，未在本仓库验证）。

### 5.6 `StagedTrainPipeline` 与 `SparseDataDistUtil`

【源码确认】`StagedTrainPipeline`（`:3197-3614`）是**唯一不接管 model forward** 的流水线：用户自己跑 `model(batch_for_forward)`（`:3239-3243`）。

- `PipelineStage`（`pipeline_stage.py:73-100`）：`name` / `runnable` / `stream` / `fill_callback` / `data_exhausted_callback` / `pass_batch_context`。
- `_fill_pipeline`（`:3471-3505`）：3 stage 时 batch0 跑 stage0/1/2，batch1 跑 stage0/1，batch2 跑 stage0。
- `progress`（`:3544-3614`）：`_advance()` 左移所有 stage 输出（`:3319-3328`）→ 从**最旧 batch 的最后 stage** 往外逐个 `_run_stage`（`:3586-3592`）→ `event.wait(self._compute_stream)` + `_record_stream`（`:3594-3604`）。
- `_run_with_event`（`:3330-3353`）：进入 stage stream → `event.wait(stream)` → `inputs.record_stream(stream)` → 执行 runnable → `new_event.record(stream)`。**每个 stage 的输出都带一个 event**，这是 stage 间唯一的同步手段。
- `set_flush` / `flush_end`（`:3507-3521`）：flush 期间不再取新数据，跑完剩余 stage 后回调 `on_flush_end` 并重新 fill。
- `reset`（`:3523-3539`）：只清 pipeline 自己的 stage 输出，**不清 stage 内部状态**（如 `SparseDataDistUtil` 的 contexts）。

【源码确认】`SparseDataDistUtil`（`pipeline_stage.py:103-725`）：

- 通过 `prefetch_stream` / `embedding_lookup_stream` 是否为 None 决定 forward 替换体（`:228-238`），且**两者互斥**（`:210-212`）；
- context 管理用 deque，注释（`:294-320`）详细解释"named context"：`_contexts[0]` 给 model forward，`[1]` 给 prefetch/lookup，`[2]` 给 start/wait dist；
- `_initialize_or_reattach`（`:502-575`）在模型上注册一个 **forward hook**（`:554-573`）：在 batch N 的 forward 结束时调 `wait_sparse_data_dist()` 再 `_advance_context()`——顺序不可颠倒，注释引用 PR #2239；
- `wait_sdd_fill_callback`（`:577-587`）供 fill 阶段（无 forward）使用；`data_exhausted_callback`（`:589-593`）进入 `_exhausting_mode`，关闭 context 不变量断言（`:266-274`）。

### 5.7 实验性流水线（`experimental_pipelines.py`）

【源码确认】主要类（行号为类定义处）：

| 类 | 位置 | 机制 |
| --- | --- | --- |
| `TrainEvalHybridPipelineBase` | `:101` | train/eval 混合 |
| `EvalPipelineCPUSparse` | `:321` | CPU eval 三段式，`CPUEmbeddingPipelinedForward` 从 `ctx.gpu_embedding_outputs` 取结果（`runtime_forwards.py:273-295`） |
| `TrainPipelineSparseDistT` | `:761` | T 变体 |
| `TrainPipelineSparseDistBwdOpt` | `:880` | 用 `OutputDistTensorFinder` + `ACTIVATION` 在 **output-dist 张量的梯度**处触发 `optimizer.step()`，与 backward a2a 重叠；`progress` 里删掉了显式 optimizer step（`:1007-1017`） |
| `TrainPipelineSparseDistOptStash` | `:1022` | optimizer.step() 后把 optimizer state stash 到 CPU，下一次 backward 的 hook 里 restore（`:1034-1037` 时间线） |
| `TrainPipelineSparseDistEmbStash` | `:1199` | stash 发生在 sharded embedding 模块内部（`embeddingbag.py:2207` / `embedding.py:1832`），pipeline 只注册 restore hook（`:1210-1212`） |
| `TrainPipelinePrefetchEMS` | `:1344` | EmbStash + prefetch |
| `EvalPipelinePrefetchSparseDist` | `:1556` | eval + prefetch，可把 prefetch dispatch 放到 worker 线程（`:2136-2168`），用 `_join_prefetch`（`:2170-2184`）在消费前 join |
| `PrefetchTrainPipelineFusedSparseDist` | `:2211` | prefetch + fused lookup |

【源码确认】`TrainPipelineSparseDistBwdOpt._pipeline_model`（`:935-947`）：先 `super()._pipeline_model(...)`，再 `self.register_backward_hook(self._output_dist_site, work)`，work 里执行 `pipeline._optimizer_step()`。

【源码确认】`TrainPipelineSparseDistOptStash.progress`（`:1123-1196`）的时序：backward 前先 `self._stash_future.result()`（`:1166-1168`，因为 restore 会对同一批 tensor 做 `resize_`，必须等上一次 stash 完成）；backward 中 hook 触发 `restore_optimizer_state_threaded()`；optimizer 前 `self._restore_future.result()` + `self._await_restore()`（`:1182-1186`）；optimizer 后 `stash_optimizer_state_threaded()`（`:1188-1193`）。

【源码确认】`EvalPipelinePrefetchSparseDist._submit_prefetch` 的两条安全论证（`:2146-2162`）：prefetch stage **不发集合通信**（所有 input_dist a2a 由主线程的 `wait_sparse_data_dist` 发起），因此不会打乱 PG 上集合通信的 per-rank 顺序；它只操作 batch i+1 的 context，而 `_check_hook_site_not_too_early`（`:1842`）已拒绝早于 batch i 稀疏模块的 hook 位置。

### 5.8 `TrainPipelinePEC`

【源码确认】`pec_train_pipeline.py:36-601`，forward 替换体 `PECPipelinedForward`（`runtime_forwards.py:355-388`）。`progress`（`:470-601`）是"compute-ahead + in-sync-backward"：OL（overlap lookup）与非 PEC 的 compute 在主 stream 提前做（`:504-508`），`overlap_dist(N+1)` 与 `input_dist(N+2)` 在 data_dist stream 上与 forward N 并发（`:510-519`），NOL（non-overlap lookup）梯度 AllToAll 延后一步（`:521-524`、`:590-598`）。

【源码确认】它刻意**不做** `_wait_for_batch`（`:526-539` 注释）：`wait_stream(data_dist)` 会把 forward 串行到刚发起的 data-dist 通信之后，破坏重叠；改为显式 `self.batches[0].record_stream(main_stream)` 保证 allocator 不提前复用。

---

## 6. 梯度累积、backward 注入与延迟反向

### 6.1 `GradientAccumulationWrapper`

【源码确认】`gradient_accumulation.py:577-1120`。它**包裹**一个已有 pipeline，而不是继承：

```python
GradientAccumulationWrapper(pipeline, optimizer, model, config,
                            partial_window_policy=PartialWindowPolicy.STEP,
                            window_observer=None)   # :591-599
```

核心手法：把 `pipeline._optimizer` 换成 `_GAOptimizerWrapper`（`:621-633`），于是流水线里原有的 `self._optimizer.zero_grad()` / `.step()` 自动变成"按窗口边界"的行为；需要 pipeline 暴露 `_optimizer` 属性。

`GradientAccumulationConfig`（`:258-289`）：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `is_enabled` | `False` | `num_steps > 1` 时自动置 True（`:288-289`） |
| `num_steps` | 1 | 每窗口 micro-batch 数 K |
| `num_warmup_steps` | 1 | 至少 1（DDP `static_graph` 需要一次同步 backward 初始化 reducer，`:283-287`） |
| `accumulate_into_buckets` | `False` | 窗口起点原地清零 bucket-view 梯度（见 §6.2） |

【源码确认】`_GAOptimizerWrapper`（`:298-574`）：

- `zero_grad`（`:450-470`）：每窗口只在起点清一次（`_needs_zero_grad` 门控）；
- `step`（`:472-476`）：仅在 `_should_step()`（`(micro_batches_into_window + 1) % k == 0`，`:383-385`）或 `_force_step` 时真正 `_apply_gradients`；
- `_apply_gradients`（`:478-497`）：先 `ensure_sharded`（FSDP2 延迟 reshard 可能让参数处于 unsharded 状态，optimizer 必须读 sharded 参数）→ 应用 `grad_scale` → `optimizer.step()` → 置 `_needs_zero_grad = True`；
- `scale_grads`（`:411-437`）：把 scale 折叠进 NORM clipper（`set_step_grad_scale`）或用 `torch._foreach_mul_`；按 `type(param.grad)` 分组以避免 DTensor 与普通 tensor 混在一个 foreach 里（`:430-436`）；
- `_validate_completed_window`（`:518-541`）：窗口起点对齐却不足 K 个 micro-batch 时 **raise**，非对齐（`set_step()` 造成）只 warn。

【源码确认】`GradientAccumulationWrapper.progress`（`:835-946`）流程：

```mermaid
flowchart TD
    A[progress] --> B{is_enabled?}
    B -- 否 --> C[直接 pipeline.progress<br/>_optimizer_step_completed = training]
    B -- 是 --> D[_should_sync_grad: last_batch / step==0 / warmup / 边界]
    D --> E{is_last_batch 且 policy=RAISE<br/>且非边界?}
    E -- 是 --> F[_ga_abort_all_process_groups + raise RuntimeError]
    E -- 否 --> G[计算 should_step / at_window_start<br/>通知 window_observer]
    G --> H{should_sync?}
    H -- 否 --> I[DDP no_sync 上下文<br/>FSDP2 suppress]
    H -- 是 --> J[FSDP2 restore]
    I --> K[pipeline.progress]
    J --> K
    K -- StopIteration --> L[restore + ensure_sharded<br/>按 policy flush 残余梯度<br/>realign_window]
    K -- 其他异常 --> M[丢弃 FSDP2 窗口 + zero_grad<br/>realign_window 后重抛]
    K -- 正常 --> N[更新 _pending_uncommitted<br/>_optimizer_step_completed<br/>_advance_state]
```

【源码确认】`_should_sync_grad`（`:635-648`）：`is_last_batch` 或 `current_step == 0` 或 `current_step < num_warmup_steps` 时同步；否则用 `_optimizer_wrapper._should_step()`。`_get_ddp_modules`（`:658-690`）会解包 `_dmp_wrapped_module`，收集所有注册的 `DistributedDataParallel`；**放在普通 Python 容器里的 DDP 不会被管理**（`:652-654` 注释）。

【源码确认】`PartialWindowPolicy`（`:234-255`）：

- `STEP`：用残余梯度更新权重（即使未跨 rank 同步）；若原生 FSDP2 还有待 all-reduce 的组，会清掉所有 FSDP2 梯度；
- `RAISE`：多 rank 下先 `_ga_abort_all_process_groups`（`:211-231`），避免其他 rank 卡死；
- `DISCARD`：清梯度不 step，仅当所有 rank 同时耗尽才安全。

【源码确认】batch 归属在 GA 里的处理：`_record_optimizer_contributor`（`:335-352`）在 `step()` 时读取 `pipeline._get_optimizer_context()`，把 `(batch_metadata, index)` 追加到 `_window_contributors`；`batch_metadata` 属性返回**整个窗口**的元数据列表（`:357-363`），`index` 返回最后一个贡献者（`:365-376`）。

### 6.2 `BucketViewZeroing`

【源码确认】`bucket_view_zeroing.py:21-156`。DDP `gradient_as_bucket_view=True` 时 `p.grad` 是 reducer bucket 的 view，`set_to_none` 会丢掉别名并导致下次 backward 额外分配一份 dense 梯度。

`collect`（`:33-116`）的准入条件：模块是真正的 `DistributedDataParallel`、暴露 `_module_parameters`、`gradient_as_bucket_view=True`、`find_unused_parameters=False`、参数 `requires_grad`、不被两个不同 DDP reducer 拥有、属于 optimizer 的 `param_groups`、`grad` 非 None、非 sparse、`grad._base` 存在（否则 warn "standalone_grad"）。

`zero`（`:118-137`）：先把目标 `p.grad` 摘下 → `optimizer.zero_grad(set_to_none=True)`（`finally` 里恢复）→ 按 `(device, dtype)` 分组 `torch._foreach_zero_`。注释指出 static-graph bucket 重建可能替换 view，所以要重新分组。

### 6.3 `FsdpSyncSuppression`

【源码确认】`fsdp_sync_suppression.py:20-111`。原生 FSDP2 不认 `no_sync()`，需要单独控制：

- `collect`（`:30-42`）：BFS 收集所有 `FSDPModule`，**排除** 带 `_name_to_simplefsdp_managed_attr_getter` 标记的 SimpleFSDP 模块；
- `suppress`（`:44-52`）：`set_requires_all_reduce(False)` + 条件性 `set_reshard_after_backward(False)`；**reduce-scatter 保持开启**，这样累积的是 sharded 梯度；
- `restore`（`:54-63`）：必须在**下一次同步 backward 之前**调用；改 flag 不会补做 reshard；
- `ensure_sharded`（`:65-79`）：optimizer step 前 `module.reshard()`，若仍有 group 未 sharded 则 raise；
- `clear_partial`（`:81-91`）：`zero_grad()` 不会清 FSDP2 的 pending reduction buffer，必须 `reset_iter_state()`；
- `_defers_reshard`（`:101-111`）：只有所有 param group 显式 `reshard_after_forward=False` 且非 auto 时才允许延迟 reshard。

### 6.4 `backward_injection.py`

【源码确认】`:1-681`。三种注入机制（`:17-38`、`:110-135`）：

| `InjectionTargetType` | 机制 | 适用 |
| --- | --- | --- |
| `PARAM_GRAD` | `Tensor.register_post_accumulate_grad_hook` | 普通 leaf 参数与 FSDP2 DTensor 参数；**compile-safe** |
| `ACTIVATION` | forward hook + `site.tensor_finder` + `tensor.register_hook` | 稀疏/pipelined 模块，需要卡在 output-dist 通信张量上 |
| `FORWARD_MARKER` | 把自定义 op `torch.ops.torchrec_sdd.marker` 插进模块 forward 输入 | SimpleFSDP 每 forward 换新参数对象、丢弃参数级 hook 的场景 |

【源码确认】关键细节：

- `will_hook_fire`（`:290-298`）：`p.is_leaf and p.requires_grad and type(p).__name__ != "ShardedTensor"`——ShardedTensor（FBGEMM TBE 的分片 embedding）由 fused C++ backward 写梯度，**不认**这个 hook dict，会被静默丢弃；
- `_select_param_index`（`:403-434`）：`hook_position ∈ [0,1]` 映射到参数下标（`_position_to_index`，`:397-400`），若该参数不满足 `will_hook_fire` 则 `_walk_outward`（`:382-394`）向外找最近可用参数；找不到则 assert 并给出 `_summarize_unhookable` 统计（`:301-319`）；
- `_install_marker`（`:554-589`）：pre-hook 用 `@torch._dynamo.dont_skip_tracing` 装饰（否则本文件在 `FBCODE_SKIP_TORCHREC_DIRS` 下会被 Dynamo 跳过，导致每次调用都 graph break）；`not torch.is_grad_enabled()` 或无 callback 时跳过 marker（`:574-575`）；
- `OutputDistTensorFinder`（`:616-681`）：从 EC/EBC awaitable 里按 `sharding_type` 找 `_tensor_awaitable.dummy_tensor`，**跳过 `NoWait`（DP）分支**；用 `hasattr` 检测以兼容 torch.package（`:644-646`）。

【源码确认】pipeline 侧入口 `TrainPipelineSparseDist.register_backward_hook`（`train_pipelines.py:1281-1332`）：DMP 不会覆写 `named_modules()`，因此 FQN 带 `_dmp_wrapped_module` 前缀，这里先 `model.module` 解包（`:1324-1326`）再 `register_backward_hook(site, model, hook_fn)`。

### 6.5 `delayed_backward.py`

【源码确认】`:1-173`。用于**跨 output-dist 边界推迟反向**：

- `get_output_dist_requests`（`:38-79`）：从 awaitable 输出里递归找出所有 `Request`；显式跳过 `NoWait`（无异步通信边界），并用 `seen_*` 集合去重；只沿 `_awaitables` / `_awaitables_per_sharding` / `_tensor_awaitable` 三个属性下钻；
- `detach_output_dist_tensors`（`:82-117`）：把 `request.dummy_tensor` 换成 `original.detach().requires_grad_()` 作为 proxy，原张量保留上游图；一个 request 同时只能有一个活跃边界（`:93-94` raise）；
- `run_delayed_backward`（`:151-173`）：对 `proxy.grad is not None` 的记录收集 `(original_tensor, grad)`，**一次性** `torch.autograd.backward(tensors, gradients)`；无梯度的 proxy 视为未参与 loss 而跳过，但记录照样消费；不 restore，因为 wait 已经消费了 proxy；
- `restore_delayed_backward_tensors`（`:139-148`）：只重连边界、不跑反向，用于 wait 之前的回滚。

【源码确认】context 侧字段 `TrainPipelineContext.delayed_backward_tensors` / `delay_backward`（`pipeline_context.py:88-89`）。【待验证】`train_pipeline/` 内未检索到 `detach_output_dist_tensors` / `run_delayed_backward` 的调用方，只有 `tests/test_delayed_backward.py`——该机制目前像是**为外部/未来流水线准备的原语**。

---

## 7. 显存优化：memory stashing 与各类 pool

### 7.1 `MemoryStashingManager`

【源码确认】`torchrec/distributed/memory_stashing.py:192-…`。**类级单例**（全 classmethod + 类变量，`:196-201`），持有：

- `_host_to_device_stream` / `_device_to_host_stream`（`:204-205`）；
- 三类 restore callback 栈：`_embedding_weight_restore_callbacks` / `_optimizer_state_restore_callbacks` / `_emo_cache_restore_callbacks`（`:206-208`）；
- `_stash_executor`（后台线程池）、`_delay_stash` + `_pending_stash_callbacks`（`:209-211`）；
- 四个方向的 trunk size（embedding/optimizer × stash/restore，`:237-240`），默认 32 MiB（`:50`）。

【源码确认】use case 到优化技术的映射（`:61-76`）：`embedding → EMS`、`optimizer_state → OMS`、`activation → NONE`；**未注册的 use case 直接 raise**，以免把别的技术误记成 EMS。

#### stash / restore 的三段式

【源码确认】`_stash_tensors`（`:669-1006`）返回三个回调：`(await_restore, restore, execute_stash)`。

`execute_stash`（D2H + 释放 HBM）：

- 用 `chunked_copy_`（`:108-189`）分块拷贝，块间插入一个 1 元素 `dummy.add_(1)`——注释（`:136-140`）说仅分块不够，"under current-stream-first scheduling consecutive same-stream copies run back-to-back as one uninterrupted block"；
- **两遍释放**：先全部 enqueue 拷贝，再统一 `untyped_storage().resize_(0)`（`:852-863`），因为多个 tensor 可能共享同一 storage；
- 把 tensor 的 `.data` 指向 pinned CPU buffer（`:865-866`）；
- 记 `stash_done_event`（`:873-877`）。

`restore`（H2D，`:879-991`）：

- 若 stash 的 D2H 未完成，**CPU 侧 `synchronize()`**（`:907-908`）——注释解释：allocator 的复用决策在 `resize_()` 时于 CPU 侧做出，GPU stream wait 不够，否则会 double-buffer 约 2x；
- 在 **default stream** 上重新 `resize_` 原 storage 并 `set_`（`:910-940`），注释说明 side-stream 恢复会让 allocator 分配出 default stream 永远无法复用的块；
- 在 `h2d_stream` 上 `chunked_copy_` 拷回，并用**临时 tensor view** 绕开 autograd（`:954-980`），否则 `copy_()` 会递增 version counter 导致 backward 报 "modified by inplace operation"；
- `finally` 里 `_drop_staging_redirect`（`:986-991`），避免 redirect 注册表跨 checkpoint 泄漏。

`await_restore`（`:993-996`）：`current_stream().wait_event(restore_event)`。

#### 与流水线的耦合点

【源码确认】三个实际调用点：

| 位置 | 行为 |
| --- | --- |
| `torchrec/distributed/embeddingbag.py:2206-2212` | lookup forward 之后立刻 `stash_embedding_weights(lookup, caller=...)`，并把 `await_restore` 注册为 `embs.register_hook` |
| `torchrec/distributed/embedding.py:1832` | EC 侧同样 |
| `torchrec/distributed/model_parallel.py:1720-1730` | DMP 2D sync 前检测到 stashed tensor 时先 restore，再 `current_stream().wait_stream(h2d_stream())`，避免 allreduce 访问非法地址 |

【源码确认】`stash_embedding_weights`（`:1009-1133`）：只收集 `GroupedEmbeddingConfig` 中**至少一张表 `stash_weights=True`** 的 TBE 组的 `weights_dev`（`:1075-1088`）；`_delay_stash=True` 时返回的 `_deferred_stash` 会被追加到 `_pending_stash_callbacks`，由 `execute_pending_stashes()`（`:524`）统一触发。

【源码确认】`staged_cpu_view_for`（`:576-606`）：为 checkpoint（DCP staging）提供 CPU view——当 CUDA storage 已被 `resize_(0)` 释放时，按 `storage._cdata` 查 `_staged_storage_buffers`，重建 pinned buffer 的切片并 `d2h_event.synchronize()`；注释强调必须用 **contiguous** 视图重建，否则会把转置/乱序数据写进 checkpoint。

【源码确认】`StashingConfig` + `log_memory_stashing_config`（`:1641-1688`）：按请求的技术各发一条 `ems_config` / `oms_config` 事件；被关掉的技术记为 `OptimizationTechnique.NONE` 以免污染采纳率统计；**日志失败不得导致 pipeline 构造失败**（`:1685-1688`）。

### 7.2 流水线内的"显存优化"清单

【源码确认】除 stashing 外，`train_pipeline` 自身提供的显存手段：

| 手段 | 位置 | 说明 |
| --- | --- | --- |
| `free_features_storage_early` | `train_pipelines.py:1235-1244` + `utils.py:269-291` | input_dist permute 之后立刻 `kjt.clear_storage()` 释放原始 KJT |
| `clear_data_dist_inputs` | `train_pipelines.py:1506-1517` + `utils.py:294-309` | 对 `KJTAllToAllTensorsAwaitable` 调 `clear_inputs()`，在 `_wait_impl()` 之前释放 a2a 输入 |
| `enable_inplace_copy_batch` | `:1370-1423` | 复用 pinned/device buffer，避免重复分配 |
| prefetch 后清 post-prefetch 字典 | `:2784-2791` | 让 allocator 把块复用给下一个 batch 的 prefetch |
| `TrainPipelineSparseDistLite` | `:1587-1772` | 只有 1 个 in-flight batch |
| SemiSync 手动 `del batch` / `del context.postproc_fwd_results` | `:2370-2373` | 显式提前释放 |

【源码确认】`clear_data_dist_inputs=True` 会把 `PipelinedForward._use_main_stream_for_dist_init` 置 True（`:887-888`），使 forward 里的 `request.wait()` 不再进入 dist stream（`runtime_forwards.py:130-134`）。

### 7.3 关于 `tensor_pool` / `keyed_jagged_tensor_pool` / `object_pool`

**重要更正**：任务描述中"tensor_pool / keyed_jagged_tensor_pool / object_pool 的复用机制"这一说法与源码不符。

【源码确认】`torchrec/distributed/object_pool.py:25-150` 的 `ShardedObjectPool` 是一个**抽象的分布式 K-V 存储**（`ObjectPool[Out]` + `ShardedModule`），`forward`/`lookup` 的三段是"ids all2all → 本地 lookup → values all2all"（`:79-97`），`update` 四段（`:104-126`）。它**不是**显存复用池。

【源码确认】`tensor_pool.py:82-…` 的 `ShardedTensorPool`（行式分片的 tensor 池）、`keyed_jagged_tensor_pool.py:134-…` 的 `ShardedKeyedJaggedTensorPool` 都是它的具体实现，各带 `*Sharder`（`tensor_pool.py:604`、`keyed_jagged_tensor_pool.py:679`）与推理版本（`ShardedInference*`）。

【源码确认】`ShardedObjectPool` 的 `input_dist` / `compute` / `output_dist` 全是 `pass`（`object_pool.py:128-146`），并注明"These below aren't used"。因此：

【设计推断】如果一个模型里包含 `Sharded*Pool` 且被 `_rewrite_model` 选中（它确实是 `ShardedModule`），`PipelinedForward` 会调用 `module.compute_and_output_dist(ctx, data)`，落到 `ShardedModule.compute_and_output_dist`（`types.py:1362-1371`）→ `self.compute(ctx, input)` → 返回 `None` → `output_dist` 也返回 `None`，**流水线会静默产出错误结果或 None**。结论：pool 类模块不应与 SDD 流水线混用，或需要在 `_rewrite_model` 中显式排除。【待验证】仓库内无测试覆盖该组合。

真正与"复用"有关的机制只有：`FutureDeque`（`utils.py:1118-1141`）、context/batch deque 的滚动复用、以及 in-place copy 的 buffer 复用。

---

## 8. tracing 与可观测性

### 8.1 `_rewrite_model`：把 sharded forward 摘出来

【源码确认】`utils.py:605-770`，流程：

1. DMP 解包（`:639-640`）；
2. 收集所有 `ShardedModule`（`fqn -> module`，`:643-646`）；
3. 构造 `concrete_args`：batch 支持 `to_proxy()` / `to_proxy_tuple(model)`（`:656-665`）；
4. `Tracer(leaf_modules=_get_leaf_module_names(model))` 并 trace（`:667-680`）；若 justknob `killswitch_rewrite_model_patch_nested_fx_trace` 打开，会临时 `error_on_nested_fx_trace=False`（`:674-678`），让 FX 能 trace 含 `torch.compile` 模块的模型；
5. 遍历 `graph.nodes`，只处理 `call_module` 且 target 是 sharded module 的节点（`:698-701`）；零输入节点跳过并 warn（`:703-707`）；
6. `args_helper.get_node_args(node, diagnostics=diagnostics)` 得到 `CallArgs`；**只有 `num_found == total_num_args` 才 pipeline**（`:715-730`），否则记录 `non_pipelined_reasons`；
7. 被 pipeline 的模块：`child.is_pipelined = True`、`child.forward = pipelined_forward(node.target, arg_info_list, child, context, dist_stream)`；
8. 可选 `apply_jit`（`_jit_modules`，`:531-557`，对不含 sharded child 的子树 `torch.jit.script`，失败只 warn）；
9. `log_pipeline_module_info(...)`（`:757-762`）。

【源码确认】"top-level"判定的含义：`ArgInfo` 的 steps 只能由 `getattr` / `getitem` / 常量 / postproc 组成（`tracing.py:38-120`）。任何无法回放的 fx 节点都会让该 sharded module **不被 pipeline**，只打 warning（`utils.py:731-741`）——这是"部分 pipeline"仍然能跑的原因。

### 8.2 `Tracer` 与 leaf 规则

【源码确认】`tracing.py:799-859`：

- `proxy_buffer_attributes = False`（`:810`），注释说有些模型会改 buffer 值导致 trace 报错；
- `is_leaf_module`（`:831-842`）：`ShardedModule`、显式 leaf FQN、`FSDP`、`FSDP2` 一律视为 leaf；
- `_get_leaf_module_names`（`:724-796`）：只有"含 sharded child 的混合模块"才把其非 sharded 子模块标为 leaf，且可用 `_is_pytorch_fx_traceable = True` 覆盖；docstring 用一个 `umbrella_module` 例子说明其局限（`:731-751`）。

### 8.3 `NodeArgsHelper` 与 postproc

【源码确认】`tracing.py:228-721`。`_handle_module`（`:351-446`）是 postproc 判定的核心，拒绝原因逐条记录为 `PipeliningDiagnostic`：

| 原因 | 位置 |
| --- | --- |
| `POSTPROC_DISABLED`（`pipeline_postproc=False`） | `:371-380` |
| `POSTPROC_NOT_FOUND` / `POSTPROC_NOT_MODULE` | `:382-398` |
| `POSTPROC_TRAINABLE_PARAMS`（`_check_postproc_pipelineable` 失败） | `:401-403` |
| `POSTPROC_NO_INPUT`（零参数调用，假定修改了 KJT） | `:406-410` |
| 参数无法全部回放 | `:415-420` 不满足则 `return None` |

通过时构造 `PipelinedPostproc` 并**在模型树里做 module swap**（`:428-444`，`_swap_postproc_module_recursive` `:248-273`）。

【源码确认】`PipelinedPostproc.forward`（`postproc.py:107-205`）双模态：

- 若 `self._fqn in context.postproc_fwd_results` → 直接返回缓存（model forward 阶段避免重复计算；也覆盖多个 postproc 共享同一上游的情况，`:116-127`）；
- 否则在 **dist stream** 上执行真实模块（`:155-161`），把结果写进 `postproc_fwd_results`（`:200-203`），并做 stream fence：默认 `default_stream.wait_stream(dist_stream)` + `recursive_record_stream`（`:176-190`）；`defer_pipeline_stream_fences=True` 时改为记 `postproc_ready_events`，消费侧 `wait_event`（`:129-143`）。

【源码确认】`recursive_record_stream`（`:278-297`）递归处理 Tensor / `Pipelineable` / list / tuple / dict / `@pipeline_dataclass` 字段；其它类型只在 `index == 0` 时 warn 一次（`:191-198`），明确提示可能 NaN 或 CUDA Illegal Memory。

【源码确认】`use_context_for_postprocs`（`utils.py:1094-1115`）：`_start_data_dist` 期间临时把 postproc 的 context 换成"下一个 batch"的 context 以填充缓存，结束后恢复；注释警告"失败的 body 仍会留下未 wait 的 input-dist 集合通信"（`:1112-1113`）。

### 8.4 `@pipeline_dataclass`

【源码确认】`pipeline_dataclass.py:36-146`。存在理由（`:50-56`）：SDD 阶段会在下一个 batch 上**重放构造函数**并把重建实例交给 pipelined module，因此类必须"只赋值字段且之后不可变"。校验：

- 禁止自定义 `__init__` / `__new__` / `__post_init__` / `__getattribute__`（`:22`、`:93-98`）；
- 禁止 `init=False` 字段、`InitVar`（`:115-117`、`:134-140`）；
- 禁止 `default_factory`，默认值必须是不可变常量（`:119-132`，`_is_immutable_constant` 递归支持 tuple，`:143-146`）；
- 禁止自定义元类、基类必须是另一个 pipeline dataclass（`:100-108`）；
- 结果是 `frozen=True, eq=False` 的 dataclass（`:79`）；不可变性是**浅**的（`:66-68`）。

### 8.5 tracing 与 trace（profiler）标注

【源码确认】所有关键路径都包在 `record_function` 里，命名带 batch index，可直接用于 PyTorch Profiler：

| 标注 | 位置 |
| --- | --- |
| `## load batch {n} from dataloader (host) ##` | `train_pipelines.py:427-429` |
| `## copy_batch_to_gpu {index} ##` / `## inplace_copy_batch_to_gpu {index} ##` | `:1346`、`:1382` |
| `## wait_for_batch {id} ##` | `:1089` |
| `## start_sparse_data_dist {index} ##` | `:1473` |
| `## wait_sparse_data_dist {index} ##` | `:1499` |
| `## forward {index} ##` / `## backward {id} ##` / `## optimizer {index} ##` | `:1166`、`:1113`、`:1192` |
| `## runtime_forward_assemble_KJT ##` | `runtime_forwards.py:129` |
| `## input_postproc {type} {index} ##` | `postproc.py:155-157` |
| `## sharded_module_prefetch {index} ##` | `train_pipelines.py:2835` |
| `## Pipeline Stage {i} : {name} for batch {n} ##` | `train_pipelines.py:3414-3416` |
| `## dmp_collection_sync ##` | `train_pipelines.py:288` |
| `## backward_hook {site} ##` | `train_pipelines.py:1329` |
| `## next_batch (async) ##` | `utils.py:1260` |

【源码确认】结构化日志/事件：`EventLoggingHandler.event_logger(TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True)` 装饰所有 `progress`（如 `:1116-1118`）；`one_time_rank0_logger` 用于 rank0 一次性信息；`log_pipeline_module_info`、`log_inplace_copy_batch`、`log_free_features_storage_early`、`log_clear_input_dist_tensors` 上报优化项采纳情况（`utils.py:51-69`）。

### 8.6 `online_fqn_ranker.py`

【源码确认】`:1-1561`。用途（文件 docstring `:8`）：**在线为 Memory Bouncer（EMS/OMS）选择 restore hook 的 FQN**。

工作方式：

- `OnlineFQNRanker`（`:302-…`）在候选参数上注册 `register_post_accumulate_grad_hook`（`:401-424`），记录每个候选 hook 的**触发时刻**（`_fire_times`）；
- 峰值检测由 `IterPeakDetector` 协议（`:203-211`）提供，默认实现 `CUDAMemoryPeakPoller`（`:235-300`）在 backward 期间轮询 CUDA 显存峰值；
- 每 iteration：`on_iter_start`（`:432-439`）→ `on_backward_start`（`:441-449`）→ `record_peak`（`:451-468`）→ `on_backward_end`（`:474-505`）打分；warmup、测量频率、稳态判定（`_is_steady_peak` 用峰值 CV 阈值，`:866-880`）、收敛判定（`is_stable`，`:519-…`）；
- 打分维度见 `FQNScoreDetails`（`:36-52`）：`peak_timing_score` / `restore_overlap_score` / `memory_benefit_score` / `stability_score` / `coverage_score` 与三个惩罚项；
- 候选枚举 `_iter_hook_candidates`（`:1327-1353`）：遍历 `named_modules()`，限制 `_fqn_depth <= max_depth`、allowlist/blocklist、`max_candidates`，每个 `(fqn, hook_position)` 用与 `backward_injection` 相同的 `_position_to_index` / `_walk_outward` / `will_hook_fire` 选参数（`:1356-1381`）；
- 跨 rank 共识 `build_cross_rank_consensus`（`:1049-…`）、Hydra/Apex payload 构造（`:900-1048`）。

【源码确认】**仓库内没有任何其它模块引用 `OnlineFQNRanker` / `CUDAMemoryPeakPoller`**（grep 全仓，除自身与 `tests/test_online_fqn_ranker.py` 外无命中）。它目前是**独立工具库**，需要训练脚本自行在 iter 边界调用。

---

## 9. 异常处理与边界条件

### 9.1 dataloader 耗尽与 StopIteration

【源码确认】`TrainPipelineSparseDist._next_batch`（`:1425-1450`）：

- 换 iterator 时重置 `_dataloader_exhausted`（`:1431-1433`）；
- **已耗尽则不再调用 `next()`**（`:1435-1436`，注释：避免对已耗尽 iterator 再次 `next` 导致 hang）；
- `batch is None` 时置 `_dataloader_exhausted = True`（`:1444-1445`）。

`copy_batch_to_gpu`（`:1359-1367`）与 `inplace_copy_batch_to_gpu`（`:1414-1422`）：batch 为 None 时，`_execute_all_batches=False` → `raise StopIteration`；`True` → 返回 None batch（"exhaustive data iter 下某些 rank 先耗尽，但其它 rank 仍需推进"）。

`progress`（`:1137-1141`）：`batches` 空 → 打 `training stopped at N batches` 并 `raise StopIteration`。

### 9.2 使用错误与断言

| 场景 | 行为 | 位置 |
| --- | --- | --- |
| 同一 embedding module 一次 forward 调用两次 | `AssertionError`，列出可用 names | `runtime_forwards.py:113-127`、`:178-186`、`:343-352` |
| 直接调 `model.forward()`（prefetch 流水线） | assert `"Invalid PrefetchPipelinedForward usage, please do not directly call model.forward()"` | `runtime_forwards.py:413-416` |
| `PrefetchEmbeddingPipelinedForward` 未先 `compute_and_output_dist` | `Exception` | `runtime_forwards.py:490-498` |
| `defer_pipeline_stream_fences` 但缺 event | `RuntimeError("Missing lookup completion event ...")` | `runtime_forwards.py:307-311`、`postproc.py:134-138` |
| `DelayedBackwardTensor` 重复 detach / 重复消费 / request 被换 | `RuntimeError`（`_validate_active_records`） | `delayed_backward.py:120-137` |
| `TrainPipelineSparseDist` + Dynamo | assert "Train Pipelines rely on cuda streams, which is not supported by Dynamo" | `train_pipelines.py:832-834` |
| `emb_lookup_stream` 未知值 / `new_for:` 缺 FQN | `RuntimeError` | `train_pipelines.py:1928-1956` |
| postproc 无 default/dist stream | 只 warn（"may cause race conditions and NaNs"） | `postproc.py:78-87` |
| pipeline dataclass 违规 | `TypeError`（类定义时） | `pipeline_dataclass.py:87-146` |

### 9.3 batch 归属与异常归因

【源码确认】`torchrec/distributed/batch_attribution.py`：

- `AttributedBatch`（`:47-71`）在入口把 batch 与不透明 metadata 绑定；`_torchrec_attributed_batch_carrier` 类标记（`:57`、`:74-81`）保证跨 `torch.package` 命名空间仍可识别；
- `unwrap_attributed_batch`（`:84-90`）对裸 batch 直接透传；
- `attach_exception_attribution`（`:119-144`）**不覆盖已有归属**（`:127-129`），失败时静默返回（诊断用途不得掩盖原始异常）。

【源码确认】`attributed_logging.py:98-159` 的 `attributed_logger`：

- `owner`（从第一个参数解析）与 `owner_kwarg` **必须二选一**（`:117-118`）；
- 只支持同步可调用对象（`:121-126`）；
- `StopIteration` 直接透传（`:145-146`）；其它异常在 metadata 非 None 时附加归属（`:147-155`）；
- owner 解析失败只 warn 一次（`:23-43`）。

【源码确认】流水线里被装饰的操作：`copy_to_device`（`utils.py:177`）、`wait_for_batch`（`:210`）、`input_dist_start`（`:312`）、`input_dist_wait`（`:362`）、`forward`（`train_pipelines.py:198-208`）、`backward`（`:458`、`:1107`）、`optimizer`（`:469`、`:1204`）、`preprocessing`（`:632`）、`record_stream`（`:3355`）。装饰器的 `owner` 多数是 `lambda self: self.contexts[0]`，即"当前 batch"。

【源码确认】**归属推进时机**：
- `TrainPipelineBase`：forward 后立刻推进 `_cur_context`，backward/optimizer 用 `_prev_context`（`:548-552`），失败不更新 `_last_processed_batch_metadata`（`:567-573`）；
- `TrainPipelineSparseDist`：`dequeue_batch` 时才更新（`:1036`），因此 `contexts[0]` 在整个 step 内稳定指向 batch i；
- `TrainPipelineSemiSync`：`_get_optimizer_context` 返回 `None`（`:2331-2332`）——半同步下 optimizer 更新的是**上一个** batch 的梯度，归属被显式禁用。

### 9.4 线程与生命周期

【源码确认】`DataLoadingThread` 是 daemon（`utils.py:829`），`stop()` 会同时 set 两个 event 解除阻塞（`:919-925`）；`EvalPipelineSparseDist.__del__` 调 `stop()`（`train_pipelines.py:2907-2909`）。`AsyncInplaceCopyMixin` 的 executor 在 `__del__` 里 `shutdown(wait=False)`（`utils.py:1296-1306`、`train_pipelines.py:921-923`）。

【源码确认】`_take_async_next_batch` 在换 iterator 时 `pending.cancel()`（`utils.py:1276-1281`），耗尽后不再重提交（`:1287-1293`），"so the worker does not call next() on a dead iterator"。

---

## 10. 性能优化与设计取舍

### 10.1 各流水线的取舍矩阵

| 流水线 | in-flight batch | stream 数 | 语义 | 适用场景 |
| --- | --- | --- | --- | --- |
| `TrainPipelineBase` | 1~2 | 2 | 严格同步 | baseline，无稀疏通信 |
| `TrainPipelineSparseDist` | 3 | 3 | 严格同步 | 通用默认 |
| `TrainPipelineSparseDistLite` | 1~2 | 2 | 严格同步 | 显存受限（input_dist 留在关键路径） |
| `PrefetchTrainPipelineSparseDist` | 3 | 4 | 严格同步 | UVM/缓存 lookup 延迟大 |
| `TrainPipelineFusedSparseDist` | 3 | 3~4 | 严格同步（假设 fused backward 更新） | 融合 optimizer |
| `TrainPipelineSemiSync` | 3 | 3 | **半同步**（参数滞后 B-2） | 极致吞吐，需收敛性验证 |
| `TrainPipelineSparseDistBwdOpt` | 3 | 3 | 严格同步 | optimizer 与 backward a2a 重叠 |
| `TrainPipelinePEC` | 3 | 3 | 严格同步 | PEC embedding |
| `StagedTrainPipeline` | = stage 数 | 每 stage 1 | 取决于 stage | 自定义前处理链 |

### 10.2 关键取舍

1. **重叠 vs 显存**：每个 in-flight batch 都要占一份 device batch + 一份 input_dist 结果 + module context。`Lite` 用吞吐换显存；`Prefetch` 额外保留两份 embedding 输出（`train_pipelines.py:3021-3023` 明确警告 peak memory 上升）。

2. **splits a2a 融合 vs 灵活性**：`_fuse_input_dist_splits` 按 PG 合并，减少集合通信次数；代价是所有 module 的 splits 必须同时 ready（`:497-528`）。

3. **`record_stream` vs stream fence**：`skip_batch_record_stream` 用"memcpy stream 等消费方 stream"替代逐张量 `record_stream`（`:990-1008`），注释指出前提是"batch copy 与 free 同线程"，且要求所有消费方使用都排在 default/data_dist stream 上。

4. **in-place copy vs 普通 copy**：in-place 省分配与 `record_stream` 调用（`:1093-1103` 注释：约 780 次 no-op/leaf tensor/step），但要求 batch 支持 `to(..., data_copy_stream=...)`。

5. **异步 dispatch vs 线程安全**：`async_inplace_copy` / `async_next_batch` 把 CPU 侧 dispatch 挪到后台线程；`EvalPipelinePrefetchSparseDist` 进一步把 prefetch dispatch 挪到 worker，但严格论证了"不发集合通信、不碰并发 forward 的模块"（`experimental_pipelines.py:2146-2162`）。

6. **`wait_stream` vs `Event`**：SemiSync 全程用 Event（`context.events`），粒度更细；Fused SDD 的 `defer_pipeline_stream_fences` 用 per-module event 替代整条 stream wait（`:1996-2011`）。

7. **chunked copy**：memory stashing 用 32 MiB trunk + 块间 dummy op 让 copy engine 在块之间让步（`memory_stashing.py:108-189`），用少量带宽损失换主 stream 小拷贝不被阻塞。

### 10.3 已知性能陷阱（源码注释）

| 陷阱 | 位置 |
| --- | --- |
| `enqueue_batch_after_forward=False` 时 H2D 与 UVM lookup 抢 PCIe | `train_pipelines.py:1170-1174` |
| `_execute_all_batches` 在 `fill_pipeline` 里并不真的工作 | `train_pipelines.py:1059-1060` |
| `TrainPipelineFusedSparseDist` 在有 feature processor 时前提不成立 | `train_pipelines.py:1815` |
| Fused SDD 的 lookup 位置在 `current` stream 上放 `progress()` 顶部无收益 | `train_pipelines.py:1843-1851` |
| `TrainPipelineSparseDistCompAutograd` 依赖 `torchrec_use_sync_collectives` | `train_pipelines.py:3746`、`:3755` |
| 恢复 HBM 时若 D2H 未完成会 double-buffer | `memory_stashing.py:897-908` |
| 在 side stream 上 restore 会分配出 default stream 无法复用的块 | `memory_stashing.py:910-915` |

---

## 11. 可扩展点 / 二次开发入口

### 11.1 新增一个单体流水线

继承 `TrainPipelineSparseDist`，按需覆写：

| 覆写点 | 位置 | 用途 |
| --- | --- | --- |
| `_pipelined_forward_type` | `:778` | 选择 forward 替换体 |
| `context_type`（`__init__` 参数） | `:788` | 自定义 context（需继承 `TrainPipelineContext`） |
| `fill_pipeline` | `:1042` | 冷启动顺序（如 Fused 的 lookup 预热 `:1958-1971`） |
| `progress` | `:1119` | step 编排（注意：覆写后 `supports_batch_attribution` 自动变 False，见 §3.1） |
| `start_sparse_data_dist` / `wait_sparse_data_dist` | `:1465`、`:1494` | 改变同步方式（SemiSync 换成 Event） |
| `_wait_for_batch` | `:1087` | 换等待的 stream（Prefetch 换 prefetch stream） |
| `_pipeline_model` | `:1213` | 追加 hook 注册（BwdOpt/OptStash 的做法） |
| `copy_batch_to_gpu` / `inplace_copy_batch_to_gpu` | `:1334`、`:1370` | 自定义 H2D |

### 11.2 新增 forward 替换体

继承 `BaseForward[TForwardContext]`（`runtime_forwards.py:74-102`），实现 `__call__`。必须处理：

- 从 context 里 `pop`（不是 `get`）出请求与 module context，避免重复消费；
- `record_stream` 到消费方 stream；
- 缺失时给出可读的错误信息（参考 `:113-127`）。

### 11.3 新增 pipeline stage（`StagedTrainPipeline`）

【源码确认】`pipeline_stage.py:119-179` 给出两个完整示例（prefetch / embedding lookup）。要点：

- SDD stage **必须是最后一个**（`train_pipelines.py:3203-3204`）；
- `fill_callback` 用于 fill 阶段补做 forward hook 的工作（`wait_sdd_fill_callback`，`:577-587`）；
- 需要 `context` 的 runnable 设 `pass_batch_context=True`（`PipelineStage` 的 kw-only 字段，`:100`）；
- 自定义 stage 若操作 `SparseDataDistUtil` 的 context，注意"named context"约定（`:294-320`）。

### 11.4 让一个模块可被 pipeline

1. 若是 postproc：保证无 trainable 参数、输入可从 batch 回放，设 `pipeline_postproc=True`；
2. 若是自定义数据结构：用 `@pipeline_dataclass`（`pipeline_dataclass.py:47`）保证可重放构造；
3. 若要注入 backward 工作：用 `pipeline.register_backward_hook(InjectionSite(...), work)`（`train_pipelines.py:1281`），并选对 `InjectionTargetType`（注意 ShardedTensor 不支持 `PARAM_GRAD`）。

### 11.5 与梯度累积 / stashing 组合

- 梯度累积：包一层 `GradientAccumulationWrapper`（需要 pipeline 暴露 `_optimizer`）；
- EMS/OMS：`experimental_pipelines.py` 的 `TrainPipelineSparseDistEmbStash` / `OptStash` / `TrainPipelinePrefetchEMS` 是现成范式；自己组合时注意 `MemoryStashingManager.set_streams(...)`（`experimental_pipelines.py:1083-1086`）与 restore hook 的位置。

---

## 12. 关键源码索引

| 主题 | 位置 |
| --- | --- |
| `TrainPipeline` 抽象 | `train_pipelines.py:211-303` |
| `TrainPipelineBase`（两段式） | `train_pipelines.py:325-579`（`progress` `:502-575`） |
| `TrainPipelineSparseDist` | `train_pipelines.py:733-1584` |
| ├ stream 创建 | `:842-851` |
| ├ `enqueue_batch` / `dequeue_batch` / `fill_pipeline` | `:1010-1028` / `:1030-1040` / `:1042-1082` |
| ├ `progress`（step 分解） | `:1119-1196` |
| ├ `start_sparse_data_dist` / `wait_sparse_data_dist` | `:1465-1489` / `:1494-1504` |
| ├ `_set_module_context` | `:975-988` |
| ├ `detach` / `attach` | `:925-948` / `:950-973` |
| └ `register_backward_hook` | `:1281-1332` |
| `TrainPipelineSparseDistLite` | `:1587-1772` |
| `TrainPipelineFusedSparseDist` | `:1807-2195`（lookup phase `:1775-1805`） |
| `TrainPipelineSemiSync` | `:2198-2538`（`embedding_backward` `:2427-2459`） |
| `PrefetchTrainPipelineSparseDist` | `:2541-2846`（`progress` `:2733-2813`） |
| `EvalPipelineSparseDist` | `:2849-2997` |
| `EvalPipelineFusedSparseDist` | `:3000-3194` |
| `StagedTrainPipeline` | `:3197-3614` |
| `TrainPipelineSparseDistCompAutograd` | `:3617-3762` |
| `_to_device` / `_wait_for_batch` / `_wait_for_events` | `utils.py:178-207` / `:211-247` / `:250-266` |
| `_start_data_dist` / `_wait_data_dist` | `utils.py:313-359` / `:363-366` |
| `_fuse_input_dist_splits` | `utils.py:497-528` |
| `_start_embedding_lookup`（legacy / synced） | `utils.py:369-394` / `:397-450` / `:453-469` |
| `_rewrite_model` / `_pipeline_detach_model` | `utils.py:605-770` / `:560-602` |
| `_override_input_dist_forwards` | `utils.py:773-803` |
| `DataLoadingThread` | `utils.py:818-961` |
| `prefetch_embeddings` | `utils.py:964-1038` |
| `use_context_for_postprocs` | `utils.py:1094-1115` |
| `FutureDeque` / `AsyncInplaceCopyMixin` | `utils.py:1118-1141` / `:1155-1306` |
| `TrainPipelineContext` 家族 | `pipeline_context.py:26-184` |
| `PipelineStage` / `SparseDataDistUtil` | `pipeline_stage.py:73-100` / `:103-725` |
| `PipelinedForward` | `runtime_forwards.py:105-156` |
| `EmbeddingPipelinedForward`（detach） | `runtime_forwards.py:159-270` |
| `InSyncEmbeddingPipelinedForward` | `runtime_forwards.py:298-329` |
| `PrefetchPipelinedForward` | `runtime_forwards.py:391-435` |
| `KJTAllToAllForward` | `runtime_forwards.py:501-562` |
| `PipelinedPostproc` | `postproc.py:38-297` |
| `NodeArgsHelper` / `Tracer` | `tracing.py:228-721` / `:799-859` |
| `PipelineState` / `PipelinePhase` | `types.py:85-97` / `:100-164` |
| `@pipeline_dataclass` | `pipeline_dataclass.py:47-146` |
| `GradientAccumulationWrapper` | `gradient_accumulation.py:577-1120`（`progress` `:835-946`） |
| `_GAOptimizerWrapper` | `gradient_accumulation.py:298-574` |
| `BucketViewZeroing` | `bucket_view_zeroing.py:21-156` |
| `FsdpSyncSuppression` | `fsdp_sync_suppression.py:20-111` |
| `InjectionSite` / `register_backward_hook` | `backward_injection.py:202-226` / `:229-287` |
| `OutputDistTensorFinder` | `backward_injection.py:616-681` |
| `DelayedBackwardTensor` / `run_delayed_backward` | `delayed_backward.py:28-35` / `:151-173` |
| `OnlineFQNRanker` | `online_fqn_ranker.py:302-…`（hooks `:401-424`，打分 `:474-505`） |
| `TrainPipelinePEC` | `pec_train_pipeline.py:36-601`（`progress` `:470-601`） |
| BwdOpt / OptStash / EmbStash | `experimental_pipelines.py:880-1019` / `:1022-1196` / `:1199-…` |
| `EvalPipelinePrefetchSparseDist` | `experimental_pipelines.py:1556-2208` |
| `MemoryStashingManager` | `memory_stashing.py:192-…`（`_stash_tensors` `:669-1006`） |
| `chunked_copy_` | `memory_stashing.py:108-189` |
| `ShardedObjectPool` | `object_pool.py:25-150` |
| `AttributedBatch` / 异常归属 | `batch_attribution.py:47-144` |
| `attributed_logger` | `attributed_logging.py:98-159` |
| `ShardedModule` 接口 | `torchrec/distributed/types.py:1295-1386` |
| `Multistreamable` / `Pipelineable` | `torchrec/streamable.py:15-46` |
| `EmbeddingBagCollectionContext` | `torchrec/distributed/embeddingbag.py:580-597` |

---

## 13. 待验证与未解决问题

1. **无运行验证**：本机缺 `fbgemm_gpu`，`import torchrec` 直接失败，所有结论均来自静态阅读。`torchrec/distributed/train_pipeline/tests/` 下 22 个测试文件**未执行**。
2. **`PipelineState` 无读取方**：`train_pipeline/` 内只写不读（`train_pipelines.py:219` 注释称用于 training recover）。【待验证】是否有仓库外消费者。
3. **`PipelinePhase` 完全未被引用**：定义在 `types.py:100-164`，全仓 grep 无使用点，疑为预留。
4. **`delayed_backward.py` 无生产调用方**：只有 `tests/test_delayed_backward.py`；`TrainPipelineContext.delayed_backward_tensors` / `delay_backward` 字段也无写入方。【待验证】是否由外部流水线使用。
5. **`OnlineFQNRanker` 无生产调用方**：需训练脚本自行在 iter/backward 边界调用 `on_iter_start` / `on_backward_start` / `on_backward_end`。
6. **pool 类模块与 SDD 流水线的兼容性**：见 §7.3，`ShardedObjectPool` 的 `input_dist`/`compute`/`output_dist` 是 `pass`，若被 `_rewrite_model` 选中会静默失效。【待验证】
7. **`_execute_all_batches` 语义**：`:1059-1060` 的 TODO 明确它在 `fill_pipeline` 中"并不真的工作"。
8. **`version=0` context 路径**：`module_contexts_next_batch` 等字段标为 deprecated（`pipeline_context.py:71-73`），但 `_start_data_dist` / `_fuse_input_dist_splits` / `_clear_releasable_inputs` 仍保留分支。哪些外部子类还在用 v0，未确认。
9. **文档中的性能数字**：`PrefetchTrainPipelineSparseDist` 的 "~1.5-2x"（`:2589`）、Lite 的 "~4-5% QPS"（`:1616`）、in-place copy 的 "~780 no-op calls"（`:1096`）均来自源码注释，未在本仓库复现。
10. **`TrainPipelineSemiSync` 的 `strict` 参数**：`_validate_optimizer`（`:2274-2283`）只在 `strict=True` 时对"pipeline module 与 optimizer 共享参数"抛错，默认只 warn——收敛风险需自行评估。
11. **`TrainPipelineSparseDistCompAutograd`**：构造时直接改全局 `torch._dynamo.config` / `torch._functorch.config` / `torch._inductor.config`（`:3670-3686`），对同进程其它编译路径有副作用，【待验证】。
