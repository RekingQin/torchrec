# 可观测性专题：日志、trace 事件、统计与模型跟踪

> 分析基准：`/data/ruiqinchen/torchrec`（版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`）。
> 标签约定：【源码确认】= 直接读源码得到；【运行验证】= 实际执行得到；【设计推断】= 基于代码意图的合理推断；【待验证】= 需要环境/实验才能定论。
> 本文档所有行号均来自对当前工作区文件的实际读取；未实际执行分布式训练，环境缺少 `fbgemm_gpu`（`import torchrec` 直接失败），因此涉及运行期行为的结论一律标注为【设计推断】或【待验证】。

本文只讲「怎么观测」，不重复模块内部实现细节：

- planner 内部机制见 [../modules/distributed-planner.md](../modules/distributed-planner.md)（其 §9 已覆盖 stats 报表结构）
- 训练流水线见 [../modules/distributed-train-pipeline.md](../modules/distributed-train-pipeline.md)
- 分片与通信编排见 [../modules/distributed-sharding.md](../modules/distributed-sharding.md)
- DMP / model tracker 的宿主见 [../modules/distributed-dmp.md](../modules/distributed-dmp.md)
- metric 的具体实现见 `my_docs/modules/` 下由 models-doc 产出的 metrics 相关文档

---

## 1. 可观测性全景图

TorchRec 的可观测性由**五条彼此独立、回答不同问题**的通道组成。它们没有统一的后端，也没有统一的开关，这是阅读本仓库时最容易踩的坑。

```mermaid
flowchart TB
    subgraph L["① 日志（logging）"]
        L1["torchrec.distributed.logger<br/>7 个预置 logger"]
        L2["logging_handlers.EventLoggingHandler<br/>结构化事件（OSS no-op）"]
        L3["attributed_logging / batch_attribution<br/>批次归因"]
        L4["logging.getLogger(__name__)<br/>模块级 logger（主流）"]
    end

    subgraph T["② 性能 trace（torch.profiler）"]
        T1["EmbeddingEvent 五事件<br/>maybe_annotate_embedding_event"]
        T2["流水线 ## ... ## 标注"]
        T3["通信 / kernel 级 record_function"]
    end

    subgraph P["③ Planner 可观测性"]
        P1["EmbeddingStats 文本报表"]
        P2["log_* 结构化事件（OSS no-op）"]
        P3["PlanReporter seam"]
    end

    subgraph M["④ Model tracker"]
        M1["ModelDeltaTrackerTrec<br/>唯一 ID / embedding / 优化器状态"]
        M2["RawIdTracker<br/>raw id + runtime_meta"]
    end

    subgraph K["⑤ 指标（torchrec.metrics）"]
        K1["RecMetric 状态 + 跨 rank sync"]
        K2["ThroughputMetric / TowerQPSMetric"]
    end

    Q1{{"这次调用为什么失败？<br/>是哪个 batch 的？"}} --> L3
    Q2{{"这个模块/这次分片为什么慢？"}} --> T1
    Q3{{"planner 选了什么方案？<br/>为什么规划失败？"}} --> P1
    Q4{{"哪些行被更新了？<br/>该 checkpoint / 同步哪些行？"}} --> M1
    Q5{{"模型效果与吞吐如何？"}} --> K1
    Q6{{"代码路径被走到没有？<br/>参数是什么？"}} --> L1
    Q7{{"事件流能否接内部观测平台？"}} --> L2
```

| 通道 | 回答的问题 | 主要载体 | OSS 可用性 |
| --- | --- | --- | --- |
| 日志 | 发生了什么、参数是什么、哪一批次失败 | `logging` 标准库 | 部分可用（`torchrec.distributed.logger` 需手工挂 handler） |
| trace 事件 | 时间花在哪个阶段、哪个模块、哪种分片 | `record_function` 标注 | 完全可用 |
| planner stats | 规划结果、每 rank 显存/perf 预估、不均衡归因 | 文本报表 + 结构化事件 | 报表可用；结构化事件 no-op |
| model tracker | 哪些 embedding 行被更新、更新了多少 | 张量存储 + 回调 | 完全可用 |
| metrics | 模型指标、吞吐/QPS | `torchmetrics` 风格模块 | 完全可用 |

【源码确认】五条通道之间**没有交叉引用**：planner stats 不读 trace，tracker 不写日志指标，metrics 不感知 tracker。唯一的「跨通道」耦合是 `EventLoggingHandler`——它同时被 planner（`torchrec/distributed/planner/stats.py:29`）、pipeline（`torchrec/distributed/train_pipeline/train_pipelines.py:499-501`）、sharder（`torchrec/distributed/embedding.py:1998`）与 metrics（`torchrec/metrics/metric_module.py:785-787`）使用，但 OSS 下它是空实现（见 §2.6）。

---

## 2. 日志体系

### 2.1 三个文件的分工

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `torchrec/distributed/logging_utils.py` | 163 | 纯枚举 + 抽象基类，定义事件日志**契约**；不产生任何日志 |
| `torchrec/distributed/logging_handlers.py` | 592 | destination 常量、组件枚举、OSS no-op 的事件 handler、约 50 个 `log_*` stub、handler 注册表 |
| `torchrec/distributed/logger.py` | 434 | 真正创建 `logging.Logger` 的工厂、7 个预置 logger、方法级日志装饰器、惰性字符串 |

### 2.2 七个预置 logger 与命名规范

【源码确认】`torchrec/distributed/logger.py:171-179` 在**模块导入时**创建全部 logger：

```python
unfiltered_logger        = _get_or_create_logger(UnfilteredLogger)
method_logger            = _get_or_create_logger(MethodLogger)
static_logger            = _get_or_create_logger(SingleRankStaticLogger)
all_rank_logger          = _get_or_create_logger(AllRankStaticLogger)
capped_logger            = _get_or_create_logger(CappedLogger)
one_time_logger          = _get_or_create_logger(Cap1Logger)
one_time_rank0_logger    = _get_or_create_logger(Cap01Logger)
```

`destination` 是 `logging_handlers.py:26-32` 定义的**字符串常量**（不是类）：`UnfilteredLogger` / `SingleRankStaticLogger` / `AllRankStaticLogger` / `CappedLogger` / `Cap1Logger` / `Cap01Logger` / `MethodLogger`。

工厂 `_get_or_create_logger`（`logger.py:113-148`）的固定约定：

- **logger 名** = `f"{destination}-{handler_class_name}"`（`logger.py:139`），因此名字里带 handler 的类名，便于溯源；
- **level 固定 DEBUG**（`logger.py:140`），过滤完全交给 handler；
- **formatter**：`"%(asctime)s %(filename)s:%(lineno)s %(levelname)s p:%(processName)s t:%(threadName)s: %(message)s"`（`logger.py:141-143`），带进程/线程名，适配多进程多线程的训练进程；
- **`propagate = False`**（`logger.py:145`），**不会**冒泡到 root logger——这是 OSS 用户「配了 `basicConfig` 却看不到 TorchRec 日志」的直接原因；
- handler 只在 `logger.handlers` 为空时挂载（`logger.py:146-147`），重复调用不会叠加。

destination 的**语义约定**（docstring `logger.py:120-129`）：`SingleRankStaticLogger` 只在 rank 0 打；`AllRankStaticLogger` 全 rank 打；`CappedLogger` 每位置每 rank 限 10 条；`Cap1Logger` 每位置 1 条；`Cap01Logger` rank 0 每位置 1 条；`MethodLogger` 打方法入参出参；`UnfilteredLogger` 是兜底（专门用来捕获 logger 自身故障）。

### 2.3 【运行验证】OSS 下的真实状态：全部静默

`logging_handlers.py:592` 是整个体系的关键一行：

```python
_log_handlers: dict[str, logging.Handler] = defaultdict(logging.NullHandler)
```

即：**OSS 构建里没有任何真实 handler**，所有 destination 都退化成 `NullHandler`。由于 `logger.propagate=False` 且 level=DEBUG，这七个 logger 在 OSS 下**默认一条日志都不会输出**。

实测（用 `importlib` 隔离加载 `logging_utils.py` / `logging_handlers.py` / `logger.py`，绕开 `fbgemm_gpu` 缺失导致的 `import torchrec` 失败）：

```
_log_handlers: {'UnfilteredLogger': <NullHandler>, 'MethodLogger': <NullHandler>,
                'SingleRankStaticLogger': <NullHandler>, 'AllRankStaticLogger': <NullHandler>,
                'CappedLogger': <NullHandler>, 'Cap1Logger': <NullHandler>, 'Cap01Logger': <NullHandler>}
'SingleRankStaticLogger-NullHandler' level=10 propagate=False handlers=['NullHandler']
'AllRankStaticLogger-NullHandler'    level=10 propagate=False handlers=['NullHandler']
'CappedLogger-NullHandler'           level=10 propagate=False handlers=['NullHandler']
'Cap1Logger-NullHandler'             level=10 propagate=False handlers=['NullHandler']
'Cap01Logger-NullHandler'            level=10 propagate=False handlers=['NullHandler']
'MethodLogger-NullHandler'           level=10 propagate=False handlers=['NullHandler']
'UnfilteredLogger-NullHandler'       level=10 propagate=False handlers=['NullHandler']
```

给已创建的 logger 追加 handler 后可正常输出（实测打印出 `hello from one_time_rank0_logger`）。

由此得到两个必须写进文档的结论：

1. 【运行验证】**rank 过滤与限流语义在 OSS 中不存在**。`static_logger` 不会只打 rank 0，`capped_logger` / `one_time_logger` 也不会限流——这些行为由 Meta 内部的 handler 类实现，OSS 侧只有字符串常量。仓库里 `one_time_rank0_logger` 被大量使用（`train_pipeline/train_pipelines.py:224` 等 20 余处），在 OSS 下它们等价于「一个默认静默的普通 logger」。
2. 【运行验证】OSS 开启这些日志只有两条路：
   - **导入前**预置 `_log_handlers[destination] = handler`（必须在 `torchrec.distributed.logger` 首次导入之前，因为 logger 在 import 期就创建完毕，`logger.py:171-179`）；
   - **导入后**按名字取 logger 再挂 handler：`logging.getLogger("SingleRankStaticLogger-NullHandler").addHandler(logging.StreamHandler())`。

### 2.4 方法级日志装饰器

【源码确认】`_torchrec_method_logger()`（`logger.py:198-309`）包装函数，自动记录：

- 成功：`method_logger.info(msg_dict)`，含 `func_name` / `input` / `output`（`logger.py:290-297`）；
- 异常：`method_logger.error(msg_dict)`（含 `error` 字段）后**重新抛出**（`logger.py:280-288`）；
- 日志自身失败：`unfiltered_logger.fatal(...)` 兜底，绝不影响业务（`logger.py:299-303`）。

辅助函数：

- `_get_input_from_func`（`logger.py:317-392`）：用 `inspect.signature` + `bind_partial` + `apply_defaults` 还原全部入参；`int`/`float` 保留原值，其余转 `str`；**超过 `ARG_SIZE_LIMIT = 800000`（`logger.py:110`）的入参直接替换为「Argument removed due to size limit」**，避免把 KJT/大张量打进日志；对 `__init__` 会把类名前缀进 `func_name`（`logger.py:370-373`）。
- `_get_msg_dict`（`logger.py:395-434`）：`dist.is_initialized()` 时附加 `group` / `world_size` / `rank`，这是分布式场景定位问题的关键字段。

生产使用点很少但位置关键：`torchrec/distributed/shard.py:166`、`215`（shard 入口），`torchrec/distributed/planner/planners.py:804`（`EmbeddingShardingPlanner.__init__`）、`932`（`plan`）。`planners.py:90-107` 与 `shard.py:38-41` 都为该装饰器提供了 import 失败时的 no-op 兜底（torch.package 场景）。

`LazyStr`（`logger.py:81-105`）用于把昂贵的消息构造推迟到真正格式化时；level 未命中时回调**不会被执行**。

### 2.5 模块级 `logging.getLogger(__name__)` —— 实际主流

【源码确认】仓库中绝大多数日志并不走上面的七个 logger，而是各模块自己的 `logging.getLogger(__name__)`：

| 位置 | 用途 |
| --- | --- |
| `torchrec/distributed/planner/stats.py:72` | planner 报表逐行 `logger.info`（`stats.py:402-403`） |
| `torchrec/distributed/planner/planners.py:171` | 规划过程 warning/info（`1040`、`1060`、`1121`） |
| `torchrec/distributed/train_pipeline/tracing.py:35` | FX trace 阶段的 warning（`208-210`、`372-378`、`473-478`、`648-651`） |
| `torchrec/distributed/model_tracker/model_delta_tracker.py:8` | tracker 初始化与映射信息（`176`、`184`、`209`、`510`、`534`、`543`） |
| `torchrec/utils/percentile_logger.py:14` | 分位数日志（`58-62`） |
| `torchrec/metrics/throughput.py:32` | 窗口上限告警（`104-106`） |
| `torchrec/distributed/utils.py:57` | 量化/重建 embedding 的 info（`1186`、`1230`） |

这些 logger **会**冒泡到 root，因此只要 `logging.basicConfig(level=logging.INFO)` 就能看到——**planner 报表正是靠这条路径输出的**。注意 `torchrec/distributed/utils.py:1297`、`1311` 直接用了 `logging.info(...)`（root logger），属于遗留写法。

### 2.6 结构化事件日志（OSS no-op）

【源码确认】`logging_utils.py` 定义契约：

- `EventType`（`15-22`）：`START` / `SUCCESS` / `FAILURE` / `INFO`；
- `StackLayer`（`44-52`）：`torchrec` / `fbgemm` / `framework` / `dpp`；
- `OptimizationTechnique`（`54-72`）：`none` / `emo` / `itep` / `albt` / `ssd_offloading` / `two_dim_sharding` / `ems` / `oms` / `mpzch` / `kvzch` / `zorm` / `inplace_copy_batch` / `clear_input_dist` / `free_features_storage_early`；
- `EventScope`（`74-82`）：`job` / `table` / `tbe` / `pipeline_module`；
- `EventLoggingHandlerBase`（`84-163`）：4 个抽象方法 + 类级 `batches_processed` 计数器与 `update_batches_processed`；
- `mark_secondary_failure` / `is_secondary_failure` / `is_peer_exit_error`（`25-41`）：把「对端进程已退出」这类**次生失败**标记成 INFO 而非 FAILURE，避免误报——这是分布式场景里非常实用的一段设计。

`logging_handlers.py` 侧：

- `TorchrecComponent`（`37-49`）：`planner` / `sharder` / `train_pipeline` / `input_dist` / `output_dist` / `lookup` / `rec_metrics` / `itep` / `distributed_model_parallel` / `albt`；
- `EventLoggingHandler`（`52-171`）：`log_event` / `log_event_context` / `n_batch_log_event` / `n_batch_log_event_context` **全部 `pass` 或空 `yield`**（实测 `log_event.__code__.co_consts == (None,)`，确认是空实现）；
- `TrainingOptimizationLogger`（`174-205`）：同样 no-op；
- `detect_technique`（`208-210`）：OSS 恒返回 `OptimizationTechnique.NONE`；
- `log_*` stub（`213-591`）：`log_planning_result` / `log_storage_reservation` / `log_planner_config` / `log_search_space_summary` / `log_proposer_result` / `log_table_assignment` / `log_table_constraints` / `log_offloading_summary` / `log_ssd_offloading_config` / `log_mpzch_summary` / `log_kvzch_summary` / `log_itep_*` / `log_albt_*` / `log_ems_*` / `log_emo_*` / `log_kernel_changed` / `log_pipeline_module_info` 等约 50 个函数体都是 `pass`。

【源码确认】事件装饰器 `@EventLoggingHandler.event_logger(component, prefix="", n=None, add_wait_counter=False)`（`logging_handlers.py:58-121`）：事件名 = `f"{prefix}{func.__qualname__}"`；`n` 非 `None` 时改用 `n_batch_log_event_context`（每 n 个 batch 才记录一次，用于高频热路径）。生产使用点（节选）：

| 位置 | 组件 | 采样 |
| --- | --- | --- |
| `planner/planners.py:674`（`collective_plan`）、`894`、`931`（`plan`） | PLANNER | 每次 |
| `planner/shard_estimators.py:105`、`170`（`estimate`） | PLANNER | 每次 |
| `planner/estimator/estimator.py:1736` | PLANNER，`prefix="v2_"` | 每次 |
| `distributed/embedding.py:1998`（`shard`）、`fused_embeddingbag.py:93`、`tensor_pool.py:615`、`embedding_tower_sharding.py:889/992` | SHARDER | 每次 |
| `distributed/embedding_lookup.py:422`、`1131`（lookup `forward`） | LOOKUP | `n=1000` |
| `distributed/sharding/rw_sharding.py:497`（input dist `forward`） | INPUT_DIST | `n=1000` |
| `distributed/sharding/rw_sharding.py:579`（output dist `forward`） | OUTPUT_DIST | `n=1000` |
| `train_pipeline/train_pipelines.py:499`、`652`、`1084`、`1116`、`1462`、`1491`、`1718`、`2113`、`2334`、`2718`、`2730`、`2927`、`3075`、`3541`、`3705` | TRAIN_PIPELINE | `n=1000, add_wait_counter=True` |
| `metrics/metric_module.py:785`（`update`）、`891`（`compute`） | REC_METRICS | `n=1000, add_wait_counter=True` |

【设计推断】`add_wait_counter=True` 意味着内部实现会在上下文期间维护一个「等待计数器」，用于区分「自身耗时」与「等待其他 rank 的耗时」；OSS 侧无实现，无法验证其语义。

### 2.7 批次归因（attributed logging）

这是本仓库比较新的一层可观测性：**把同步失败归因到具体的训练批次**。

- `torchrec/distributed/batch_attribution.py`：
  - `AttributedBatch[T]`（`47-71`）：batch 与**不透明** metadata 的载体，TorchRec 不解释 metadata 内容；用普通类而非 dataclass，注释说明是为了 `torch.package` 加载兼容（`52-54`）；
  - `_torchrec_attributed_batch_carrier`（`57`）+ `_is_attributed_batch`（`74-81`）：跨 `torch.package` 命名空间识别载体的稳定标记；
  - `unwrap_attributed_batch`（`84-90`）：普通 batch 原样透传；
  - `ExceptionAttribution`（`20-44`）与 `attach_exception_attribution` / `get_exception_attribution`（`93-144`）：把 `(operation, metadata, batch_index)` 挂到异常对象上（属性名 `_torchrec_exception_attribution`，`17`），**不替换异常、不覆盖内层归因**（`126-129`），并沿 `__cause__` 链向上查找（`93-116`）。
- `torchrec/distributed/attributed_logging.py`：
  - `attributed_logger(operation, *, owner=None, owner_kwarg=None)`（`98-159`）：必须**恰好**给一个 owner 来源（`117-118`）；只支持同步可调用对象（协程/生成器直接 `TypeError`，`121-126`）；从 owner 解析 `batch_metadata` / `index`（`65-95`）；`StopIteration` 直接抛出不归因（`145-146`）；owner 解析失败**只 warn 一次**且不影响调用（`23-43`、`131`）；
  - docstring 明确：异步 launch / wait 需分别装饰，延迟暴露的 CUDA 错误只能在后续同步点做 best-effort 归因（`110-114`）。

【源码确认】生产使用点（全部在训练流水线）：

| 位置 | operation |
| --- | --- |
| `train_pipeline/utils.py:177` | `copy_to_device` |
| `train_pipeline/utils.py:210` | `wait_for_batch` |
| `train_pipeline/utils.py:312` | `input_dist_start` |
| `train_pipeline/utils.py:362` | `input_dist_wait` |
| `train_pipeline/train_pipelines.py:208`（`_attributed_model_forward`） | `forward` |
| `train_pipeline/train_pipelines.py:458`、`636`、`1107`、`2917` | `backward` |
| `train_pipeline/train_pipelines.py:469`、`648`、`1204` | `optimizer` |
| `train_pipeline/train_pipelines.py:632` | `preprocessing` |
| `train_pipeline/train_pipelines.py:3355` | `record_stream` |
| `train_pipeline/experimental_pipelines.py:613` | `copy_to_device` |
| `train_pipeline/gradient_accumulation.py:478` | `optimizer` |

流水线侧契约：`TrainPipeline.supports_batch_attribution`（`train_pipelines.py:227-235`，默认 `False`）与 `get_last_processed_batch_metadata()`（`242-248`，失败时不得前进）。用户侧的用法是：dataloader 产出 `AttributedBatch(batch, metadata)`，训练失败时用 `get_exception_attribution(error)` 取出 metadata 去定位原始样本。

### 2.8 其他专用 logger

| 组件 | 路径 | 说明 |
| --- | --- | --- |
| `PercentileLogger` | `torchrec/utils/percentile_logger.py:17-62` | 环形窗口（默认 1000 样本）统计 p50/p90/p99/p999，每 `log_interval`（默认 100）次 `add` 打一条 INFO（`45-46`、`48-62`）。适合挂在 step 时间、queue 深度等标量上 |
| `EMOLogger` | `torchrec/utils/emo_logger/__init__.py:65-98` | 单例（`74-80`）+ 线程锁；`DecisionCategory`（`21-27`：`clf`/`kernel`/`proposer`）与 `EMODecision`/`EMOSummary`（`29-62`）；`log()` 同时累积到 summary 并 `logger.log(level, f"[EMO] ...")`（`82-92`）；`get_summary()` / `reset()`（`94-98`）。用于回溯 EMO 的决策链 |
| `PruningLogger` | `torchrec/modules/pruning_logger.py:18-49` | 抽象 `pruning_logger(event, trainer, publisher)` 上下文管理器 + `PruningLoggerDefault`（no-op，`36-49`）。ITEP/剪枝相关事件的可插拔出口 |
| `hash_mc_metrics` 文件日志 | `torchrec/modules/hash_mc_metrics.py:66-67` | 唯一使用 `logging.FileHandler` 的模块（写文件而非控制台） |

---

## 3. 性能 trace：EmbeddingEvent 与 record_function

### 3.1 五个事件点

【源码确认】`torchrec/distributed/types.py:165-176`：

```python
class EmbeddingEvent(Enum):
    """Events in sharded embedding module's forward, used for trace annotations"""
    KJT_SPLITS_DIST   = "splits_dist"
    KJT_TENSORS_DIST  = "tensors_dist"
    LOOKUP            = "lookup"
    OUTPUT_DIST       = "output_dist"
    # When .wait() is called on output_dist awaitable
    # Useful for linking backward comms event in trace to forward event
    OUTPUT_DIST_WAIT  = "output_dist_wait"
```

标注函数 `maybe_annotate_embedding_event`（`torchrec/distributed/utils.py:894-904`）：

```python
if module_fqn and sharding_type:
    annotation = f"[{event.value}]_[{module_fqn}]_[{sharding_type}]"
    return record_function(annotation)
else:
    return nullcontext()
```

三个必须记住的点：

1. **标注名格式固定**：`[{event}]_[{module_fqn}]_[{sharding_type}]`（注意中间是 `]_[` 这种不寻常的分隔符）。在 trace viewer 里按 `[lookup]_` 或 `_[table_row_wise]` 前缀过滤即可定位。
2. **`module_fqn` 或 `sharding_type` 任一为 `None` 时整段不标注**（返回 `nullcontext`）。这意味着某些路径在 trace 里「消失」不是没执行，而是标签缺失——`mc_modules.py:939` 就有 `self._sharding_types[i] if i < len(self._sharding_types) else None` 这样的兜底。【待验证】实际训练中哪些模块会落到 `None` 分支。
3. `record_function` 来自 `torch.autograd.profiler`（`utils.py:28`），而流水线侧用的是 `torch.profiler.record_function`（`train_pipeline/utils.py:37`）；二者在当前 PyTorch 中是同一实现，但**导入来源不统一**。

### 3.2 全部标注点（12 处生产代码）

| 事件 | 位置 | 包裹的实际动作 |
| --- | --- | --- |
| `KJT_SPLITS_DIST` | `embedding.py:1729-1732` | EC 的 `input_dist(features)`（splits all-to-all 发起） |
| `KJT_SPLITS_DIST` | `embeddingbag.py:2105-2109` | EBC 的 `input_dist(features_by_shard)` |
| `KJT_SPLITS_DIST` | `mc_modules.py:936-941` | MC 包装模块的 `input_dist(feature_split)` |
| `KJT_TENSORS_DIST` | `embedding_sharding.py:1111-1128` | 构造 `KJTAllToAllTensorsAwaitable`；注释明确「构造函数即发起 AlltoAll，所以标注构造而非后续 `.wait()`」（`1108-1109`） |
| `LOOKUP` | `embedding.py:1826-1844` | `lookup(features)` + memory stashing + resize awaitable + `post_lookup_tracker_fn` |
| `LOOKUP` | `embeddingbag.py:2192-2217` | 同上，另有 Triton kernel 的 `wait_for_forward()` 同步（`2199-2205`） |
| `OUTPUT_DIST` | `embedding.py:1846-1852` | `odist(embs.view(-1, dim), ctx)` + `post_odist_tracker_fn` |
| `OUTPUT_DIST` | `embeddingbag.py:2219-2226` | `dist(embs, sharding_context)` + `post_odist_tracker_fn` |
| `OUTPUT_DIST` | `mc_modules.py:1197-1198` | MC 模块的 output dist |
| `OUTPUT_DIST_WAIT` | `embedding.py:428-433` | `EmbeddingCollectionAwaitable._wait_impl` 中的 `w.wait()` |
| `OUTPUT_DIST_WAIT` | `embeddingbag.py:494-495` | `VariableBatchEmbeddingBagCollectionAwaitable._wait_impl` |
| `OUTPUT_DIST_WAIT` | `embeddingbag.py:560-561` | `EmbeddingBagCollectionAwaitable._wait_impl` |
| `OUTPUT_DIST_WAIT` | `embedding_sharding.py:936-941` | `KJTListSplitsAwaitable._wait_impl`（见下方注意事项） |

【源码确认】+【待验证】`embedding_sharding.py:936-941` 位于 `KJTListSplitsAwaitable._wait_impl`（类定义 `898`，方法 `922`），它 await 的是 **input dist 的 splits awaitable**（`self.awaitables` 来自 `KJTAllToAll` 的 forward，docstring `903-904`），但使用的标签是 `OUTPUT_DIST_WAIT`。这看起来是命名遗留或刻意复用，trace 上会表现为「input dist 的 splits 等待」被标成 `output_dist_wait`。若要按事件名统计各阶段耗时，这里会重复计入。

### 3.3 如何用 profiler 关联前向与反向通信事件

【源码确认】`OUTPUT_DIST_WAIT` 的存在理由写在枚举注释里（`types.py:174-176`）：「当对 output_dist awaitable 调用 `.wait()` 时；用于把 trace 中的反向通信事件关联到前向事件」。

【设计推断】实际关联方式是**靠命名而非靠机制**：前向 odist 的 `wait()` 落在 `[output_dist_wait]_[fqn]_[sharding]` 区间内，反向的 all-to-all / reduce-scatter 紧随其后被 profiler 记录，因此可以在 trace 时间线上以 `output_dist_wait` 区间为锚点，把紧随其后的反向通信 kernel 归到同一个 `(module_fqn, sharding_type)` 上。仓库中**没有**任何代码级的前反向事件自动关联（例如打配对 id），这一点属于工具侧人工分析。

配套的通信/kernel 级 `record_function`（节选，均为 `## ... ##` 风格）：

| 位置 | 标注 |
| --- | --- |
| `dist_data.py:515` | `## all2all_data:recat_permute_gen ##` |
| `dist_data.py:676`、`703` | `## all2all_data:kjt splits ##` |
| `dist_data.py:999`、`1036` | `## all2all_data:kjt {label} ##` |
| `dist_data.py:2764`、`2807` | `## all2all_data:ids ##` / `## all2all_data:ids splits ##` |
| `batched_embedding_kernel.py:3766`、`6232` | `## 2d_allgather_fully_sharded ##` |
| `batched_embedding_kernel.py:3857`、`6385` | `## 2d_reduce_scatter_fully_sharded ##` |
| `batched_embedding_kernel.py:5886` | `## chunked_sharded_triton_tbe_lookup ##` |
| `batched_embedding_kernel.py:6096`、`6299` | `## wait_fs_2d_allgather ##` |
| `model_parallel.py:1804`、`1810`、`1816` | DDP 通信 hook（`{annotation}` / `{annotation}_custom_hook`） |
| `embedding.py:1547` | `## dedup_ec_indices ##` |
| `embeddingbag.py:2934`、`3013` | `## ebc create mean pooling callback ##` / `## ebc apply mean pooling ##` |
| `feature_score_utils.py:151` | `## collect_feature_score ##` |
| `metrics/metric_module.py:795`、`817`、`900`、`982` | `## RecMetricModule:update / update_micro_batch / compute ##`、`## RecMetricModule: {state} all gather ##` |
| `metrics/rec_metric.py:518` | `## {MetricClass}:compute ##` |

### 3.4 流水线 trace 的内容

【源码确认】`train_pipeline/` 下的标注都以 `## ... ##` 包裹，并且**带 batch/iteration 序号**，因此可以直接观察跨 batch 的重叠情况：

| 阶段 | 位置 | 标注 |
| --- | --- | --- |
| 取数 | `train_pipelines.py:427-428`、`1438`、`utils.py:869`、`1260` | `## load batch {n} from dataloader (host) ##`、`## next_batch ##`、`## load_batch ##`、`## next_batch (async) ##` |
| H2D 拷贝 | `train_pipelines.py:480`、`489`、`1346`、`1382`、`2466`、`utils.py:894` | `## inplace_copy_batch_to_gpu ##`、`## copy_batch_to_gpu {index} ##` |
| 稀疏分发 | `train_pipelines.py:1473`、`1499`、`1551`、`2500`、`pipeline_stage.py:607`、`623` | `## start_sparse_data_dist {index} ##`、`## wait_sparse_data_dist {index} ##` |
| lookup / prefetch | `train_pipelines.py:2079`、`2525`、`pipeline_stage.py:687`、`utils.py:1005-1007`、`1057-1059` | `## start_embedding_lookup {index} ##`、`## _prefetch_embeddings {name}: {index} ##` |
| postproc | `postproc.py:155-156` | `## input_postproc {module} {index} ##` |
| 训练主循环 | `train_pipelines.py:449`、`460`、`537`、`545`、`564`、`1089`、`1113`、`1166`、`1192`、`2386-2404` | `## wait_for_batch ##`、`## backward {batch_id} ##`、`## zero_grad ##`、`## forward {index} ##`、`## optimizer {index} ##`、`## emb_backward {iteration} ##` |
| 2D / DMP 同步 | `train_pipelines.py:288` | `## dmp_collection_sync ##` |

注意 `train_pipelines.py:499-501` 等处 `progress()` 同时被 `@EventLoggingHandler.event_logger(TRAIN_PIPELINE, n=1000, add_wait_counter=True)` 装饰——OSS 下是 no-op，只剩 `record_function`。

### 3.5 `train_pipeline/tracing.py`：这里的 trace 是 FX trace，不是 profiler trace

【源码确认】`tracing.py`（860 行）与性能 trace 无关，它是**为流水线改造模型而做的 FX 符号追踪**：

- `Tracer`（`799-860`）：把 `ShardedModule`、`FSDP`/`FSDP2` 与显式 leaf 名单视为叶子模块（`831-842`）；`extend_leaf_fqn=True` 时把 leaf FQN 的子模块也当叶子，并打 `static_logger.info`（`829`）与 `static_logger.warning`（`855-858`）；`proxy_buffer_attributes = False`（`810`）；
- `_get_leaf_module_names`（`724-796`）：浅层遍历，只把「不含 ShardedModule 且未标 `_is_pytorch_fx_traceable`」的模块当 leaf；
- `NodeArgsHelper`（`228-721`）：把 fx 图上的参数依赖还原成 `ArgInfo` 步骤链（`getattr` / `getitem` / `postproc` / dataclass 重建），失败时记录 `PipeliningDiagnostic(reason, fx_node, fx_target)`（`283-287`、`362-369`、`623-629`、`652-658`）；
- 可观测性价值：**「为什么这个模块没被 pipeline」有结构化原因**——`PipeliningDiagnosticReason`（`POSTPROC_DISABLED` / `POSTPROC_NOT_FOUND` / `POSTPROC_NOT_MODULE` / `POSTPROC_TRAINABLE_PARAMS` / `POSTPROC_NO_INPUT` / `POSTPROC_FX_UNTRACEABLE` / `POSTPROC_KJT_FROM_MODULE`）配合 warning 日志（`208-210`、`372-378`、`394-396`、`473-478`、`485-489`、`499-503`、`648-651`）。
- 调用点：`train_pipeline/utils.py:667-680`（`_rewrite_model`），并在 `torch._dynamo.config.patch(error_on_nested_fx_trace=False)` 下 trace（`675-678`）。

---

## 4. Planner 可观测性

### 4.1 三个层次

| 层 | 载体 | OSS 状态 |
| --- | --- | --- |
| ① 文本报表 | `EmbeddingStats.log()` → `logging.getLogger("torchrec.distributed.planner.stats")`，逐行 `logger.info`（`stats.py:72`、`402-403`） | 可用 |
| ② 结构化事件 | `EventLoggingHandler.log_event` + 约 50 个 `log_*`（`stats.py:1197-1202`、`planners.py:980-1215`） | 全部 no-op |
| ③ Reporter seam | `PlanReporter.build_stats(ctx, sku)`（`reporter.py:26-38`） | 默认只返回 `EmbeddingStats()`（`reporter.py:41-51`） |

【源码确认】`reporter.py:9-18` 的模块 docstring 把设计意图说得很清楚：报表是**编排层（orchestrator）的横切关注点**，在共享的 `plan` 循环里写一次，dry-run 与生产复用；`DefaultPlanReporter` 是 OSS 默认（仅控制台），Meta 的 `FbPlanReporter`（`torchrec/fb`）在此之上追加 Manifold + Scuba；reporter 被注入到 orchestrator 而非 provider，从而「可观测性集中在一处」。

### 4.2 报表结构与字段

`EmbeddingStats.log()`（`stats.py:150-403`）输出以 `#` 围边的文本表，宽度自适应（`MIN_WIDTH = 90`，`stats.py:75`；`self._width` 在 `853`、`1002` 处按实际表格宽度扩展）。结构（行号均来自 `stats.py`）：

1. **表头**（`307-320`）：`--- Planner Statistics ---` + `--- Evaluated {num_proposals} proposal(s), found {num_plans} possible plan(s), ran for {run_time:.2f}s ---`；
2. **per-rank 表**（`_log_rank_mem_usage_and_perf`，`782-854`）：列 `Rank / HBM (GB) / DDR (GB) / Perf (ms) / Input (MB) / Output (MB) / Shards`；HBM/DDR 带占用百分比（`815-833`），`Shards` 列是 `CW: 3 RW: 2` 形式的分片类型计数（`837-840`）；
3. **图例**（`326-334`）：明确 `Perf` 括号内依次为 `Forward compute, Forward comms, Backward compute, Backward comms, Prefetch compute`（格式化见 `_format_perf_breakdown`，`1051-1063`；<1 ms 用一位有效数字，`round_to_one_sigfig`，`1212-1213`）；`Input/Output` 单位是 MB/iteration；`HBM` 是 shards + dense + KJT 的峰值估算；
4. **Parameter Info 表**（`_log_sharding_plan`，`856-1003`，仅 `debug=True`）：16 列（+ 可选 `Batch Sizes`），含 `Cache Load Factor`（仅 `fused_uvm_caching` 有意义，`873-888`）、`Emb Dim (CW Dim)`（`863-871`）、`Ranks`（连续 rank 折叠，`1226-1230`）；
5. **Batch Size**（`343-345`）；无 plan 时额外打 `World Size`（`347-350`）；
6. **compute kernel 四段**（`352-375`）：数量、权重 GB、优化器状态 GB、总估算内存（HBM/DDR/SSD）；以及 hardcoded vs auto 约束统计（`750-780`）；
7. **debug 段**：不均衡统计（`_log_plan_imbalance_stats`，`473-516`；四种度量定义在 `78-148`）、最大 perf/HBM 归因（`_log_max_perf_and_max_hbm`，`518-656`）、存储预留明细（`_log_storage_reservation_stats`，`658-713`）、Top5 不均衡表（`_log_imbalance_tables`，`715-736`）。

字段语义与公式的完整说明见仓库自带文档 `torchrec/docs/wiki/understand_sharding_stats.md`（425 行，§3 per-rank、§4 parameter info、§6 imbalance、§7 max perf、§8 分布、§9 critical path、§10 峰值分层、§11 存储预留、§12 Top5 表），本专题不重复。

### 4.3 如何解读 `sharding_stats_example.txt`

【源码确认】`torchrec/docs/wiki/sharding_stats_example.txt`（2122 行，96 rank）实测结构：

- `:2-3` 表头：`Evaluated 0 proposal(s), found 0 possible plan(s), ran for 48.19s`——`0 proposal` 说明**该计划不是搜索出来的**（来自约束或 `plan_loader` 加载），`48.19s` 是 planner 墙钟耗时；
- `:5-7` per-rank 表头与 rank 0：`99.737 (72%)` HBM、`1026.65 (66,408,132,420,0)` perf、`CW: 3 RW: 2`；
- 瓶颈 rank：`:35` rank 28 的 `Perf 1300.325`、`Output 15279.23 MB`、`HBM 100.041` 均为全表最高；`:50` rank 43 的 HBM 与 rank 28 并列最高；`:37` rank 30 的 HBM `96.875` 最低。与 `understand_sharding_stats.md` §7/§8 中「Maximum of Total Perf: 1300.325 ms on rank 28」「Max HBM: 100.041 GB on ranks [28, 43]」完全对应；
- 读法建议：**先看 §7 的 max/mean 差值判断是否不均衡 → 再看 per-component 最大值判断是 compute-bound 还是 comms-bound → 再看 §12 的 Top5 表定位具体表 → 最后看 §11 判断 dense/KJT 预留是否吃掉预算**。

### 4.4 结构化事件与 `log_*` 调用点

【源码确认】`_observability_log_storage_and_perf`（`stats.py:1163-1202`）在 `log()` 中被调用（`271-280`），上报 `reserved_hbm_percent`、`dense_storage_*`、`kjt_storage_*` 以及**每 rank** 的 `sparse_hbm` / `used_hbm` / `used_ddr` / `perf_fwd_compute` / `perf_fwd_comms` / `perf_bwd_compute` / `perf_bwd_comms` / `perf_input_dist_comms` / `perf_prefetch_compute` / `perf_total`——这是把文本报表变成可聚合时序的关键入口（OSS 下 no-op）。

planner 侧的 `log_*` 调用点：

| 位置 | 内容 |
| --- | --- |
| `planners.py:980-992` | `log_storage_reservation`：预留类型、百分比、dense/KJT HBM、原始与可用 HBM、`hbm_reserved_bytes` |
| `planners.py:994-1008` | `log_planner_config`：`planner_type` / `proposers` / `partitioner` / `perf_model` / `timeout_s` / `num_table_constraints` |
| `planners.py:1009-1012` | `log_table_constraints` |
| `planners.py:1026` | `log_search_space_summary` |
| `planners.py:1191-1195` | `log_planning_result`（成功）：`num_proposals` / `num_plans` / `planner_time_seconds` / `total_failed_proposals` / `num_proposers` / `proposer_classes` / `proposals_per_proposer` / `success` / `num_shardable_tables` / `sharding_type_distribution` / `plan_source`（`loaded` 或 `solved`）/ `best_perf_rating` |
| `planners.py:1197-1215` | `log_offloading_summary` / `log_table_assignment` / `log_ssd_offloading_config` / `log_mpzch_summary` / `log_kvzch_summary` |
| `planners.py:1308-1351` | `log_planning_result`（失败）：`error_type`（`INSUFFIC_STORAGE` / `STRICT_CONSTRAINTS`）、`storage_gap`（hbm/ddr/ssd 的 capacity/available/required/gap）、`exceeded_storage_tiers` |
| `planners.py:1486-1495` | `log_proposer_result`：每个 proposer 的 proposals/plans/best_perf_rating/is_winning |

【源码确认】`planners.py:110-168` 为这些 `log_*` 提供了 import 失败兜底（返回 `None` 或 `pass`），保证 torch.package 推理侧也能加载 planner。

### 4.5 开关与扩展点

- `debug`（`planners.py:664`）控制 Parameter Info 表与全部 debug 段；
- `stats` 参数可为单个或列表（`planners.py:660-662`），默认 `[EmbeddingStats()]`；`NoopEmbeddingStats`（`stats.py:1300-1321`）用于彻底关闭报表；
- `get_search_space()`（基类 `planners.py:760-770` 返回 `None`；`EmbeddingShardingPlanner` 在 `876-879` 返回最近一次 `plan()` 的枚举候选，`1021` 赋值）——**可选观测钩子**，`None`（未枚举/未运行）与 `[]`（枚举了但无候选）语义刻意区分；
- 编排层结果（`ShardingPlanResult` 的 `critical_path_ms` / `perf_imbalance_ratio` 等）与 dry-run CLI 见 [../modules/distributed-planner.md](../modules/distributed-planner.md) §9.3-9.4。

---

## 5. Model tracker：增量行跟踪

### 5.1 定位与两类实现

【源码确认】`torchrec/distributed/model_tracker/` 提供「**哪些 embedding 行被更新了**」的答案，用于 topk 增量 checkpoint 与在线训练中 predictor→trainer 的行级同步（`model_delta_tracker.py:66-72`）。

| 实现 | 路径 | 跟踪对象 | 支持模块 |
| --- | --- | --- | --- |
| `ModelDeltaTrackerTrec` | `model_tracker/model_delta_tracker.py:138-652` | 唯一 ID + 可选 embedding / momentum / rowwise-adagrad 状态 | `ShardedEmbeddingCollection`、`ShardedEmbeddingBagCollection`（`61-62`） |
| `RawIdTracker` | `model_tracker/trackers/raw_id_tracker.py:38-345` | raw id（ZCH identity）+ `runtime_meta` | `ShardedManagedCollisionCollection`（`30`） |

存储层：`DeltaStoreTrec`（`delta_store.py:143-272`）与 `RawIdTrackerStore`（`275-340`），抽象接口 `DeltaStore`（`71-140`）。

### 5.2 跟踪什么、何时记录

【源码确认】记录时机通过三个回调注册（`model_delta_tracker.py:599-652`）：

| 回调 | 注册方式 | 触发点 |
| --- | --- | --- |
| post-lookup | `module.register_post_lookup_tracker_fn(self.record_lookup)`（`614`） | `embedding.py:1843-1844`、`embeddingbag.py:2216-2217`（在 `LOOKUP` 标注区间内） |
| optim state | `lookup.register_optim_state_tracker_fn(self.record_lookup)`（`622`、`644`） | `embedding_lookup.py:437-440`、`1064`、`1127` |
| post-odist | `module.register_post_odist_tracker_fn(self.trigger_compaction)`（`652`，仅 `auto_compact=True`） | `embedding.py:1851-1852`、`embeddingbag.py:2225-2226`（在 `OUTPUT_DIST` 标注区间内） |

注册接口定义在 `embedding_types.py:552-593`（重复注册会 warning 并覆盖，`572-576`、`589-593`）与 `embedding_lookup.py:555-568`、`1319`。

RawIdTracker 侧由 MC 模块触发：`mc_modules.py:1014-1021` 把 `mcm._hash_zch_identities` 与可选 `_hash_zch_runtime_meta` 按 `indices` index_select 后传入 `post_lookup_tracker_fn`。

**step 语义**：`DistributedModelParallel.forward` 在每次 forward 前对所有 tracker 调 `step()`（`model_parallel.py:590-598`），实现是 `curr_batch_idx += 1`（`model_delta_tracker.py:211-213`）。所有记录都带 `batch_idx`，consumer 游标 `per_consumer_batch_idx` 决定「上次读到哪」。**因此 tracker 的 batch 边界 = DMP.forward 边界**。

### 5.3 TrackingMode × UpdateMode

【源码确认】`UPDATE_MODE_MAP`（`model_delta_tracker.py:37-59`）：

| TrackingMode | UpdateMode | 语义（源码注释） |
| --- | --- | --- |
| `ID_ONLY` | `NONE` | 只跟踪 ID，不存状态，最省显存 |
| `EMBEDDING` | `FIRST` | 存「上次 checkpoint/snapshot 以来最早的值」，topk delta = `(new_emb - old_emb).norm().topk()`（`40-44`） |
| `MOMENTUM_LAST` | `LAST` | 存最近一次 momentum，支持近似 topk（`momentum.norm().topk()`，`45-50`） |
| `MOMENTUM_DIFF` | `FIRST` | 记录梯度平方和的起始值，`get_delta` 时再查最新值做差（`51-56`） |
| `ROWWISE_ADAGRAD` | `FIRST` | 同上，向后兼容别名（`57-58`） |

去重与「取哪一次」的实现：`_compute_unique_rows`（`delta_store.py:23-68`）——`NONE` 模式直接 `torch.cat(ids).unique()`；否则 `unique(sorted=False, return_inverse=True)` + `scatter_reduce(..., reduce="amin")` 取**首次出现**下标；`LAST` 模式先 `flip(dims=[0])` 再取 amin，从而得到最后一次出现（`43-45`、`62-64`）。

`compact(start_idx, end_idx)`（`delta_store.py:196-233`）用 `bisect_left` 定位窗口，把窗口内多条 `IndexedLookup` 合并成一条（`210-212` 时跳过），避免存储随 step 线性膨胀。

### 5.4 读取路径与 topk

【源码确认】`get_unique(consumer, top_percentage, per_table_percentage, sorted_by_indices)`（`model_delta_tracker.py:446-487`）：

1. `index_end = curr_batch_idx + 1`，`index_start = max(per_consumer_batch_idx.values())`；若 `index_start < index_end` 先 `compact`（`464-470`）；
2. `store.get_unique(from_idx=per_consumer_batch_idx[consumer])`（`471-473`），随后把该 consumer 游标推进到 `index_end`（`474`）；
3. `delete_on_read=True` 时删除到 `min(per_consumer_batch_idx.values())`（`475-476`），多 consumer 下不会误删别人还要的数据；
4. `MOMENTUM_DIFF` / `ROWWISE_ADAGRAD` 模式下用 `get_latest()`（`407-433`，直接读 TBE 的 `split_optimizer_states()`）与记录的起始值做差（`478-485`）。

【源码确认】**`top_percentage` / `per_table_percentage` / `sorted_by_indices` 三个参数在两个 tracker 实现里都只出现在签名中、从未被使用**（全仓库仅 `model_delta_tracker.py:109-111`、`449-451` 与 `raw_id_tracker.py:297-299`）。也就是说 **topk 选择必须由调用方自己做**（`UPDATE_MODE_MAP` 注释给出的做法是 `(new_emb - old_emb).norm().topk()`）。这是一个容易被 API 名字误导的点。

`clear(consumer)`（`559-578`）：`consumer=None` 或单 consumer 时直接清空 store；多 consumer 分支目前没有实现（`576-578` 之后直接返回）。

### 5.5 RawIdTracker 的差异

【源码确认】`raw_id_tracker.py`：

- `record_lookup`（`178-252`）在 `raw_ids is None`、`kjt.values()` 为空、形状不是 `kjt.values().numel()` 的整数倍时**跳过并打 debug/warning**（`191-212`），保证不污染存储；
- 通过 `emb.init_raw_id_tracker(self.get_indexed_lookups, self.delete)` 把 TBE 接到 tracker，并把 **TBE 的 `uuid` 注册为 consumer**（`270-289`）——所以 `per_consumer_batch_idx` 必须在 `_init_tbe_tracker_wrapper` 之后初始化（注释 `69-71`）；
- `get_unique` / `get_unique_ids` / `clear` 都是空实现（`291-304`），真正的出口是 `get_indexed_lookups(tables, consumer)`（`306-342`），返回 `{table: (raw_ids_list, runtime_meta_list)}`；
- `RawIdTrackerStore.compact` 是 `pass`（`delta_store.py:322-323`），`get_unique` 返回 `{}`（`339-340`）——它不做去重压缩，只做窗口读取 + `delete_on_read` 清理。

### 5.6 配置项与启用方式

【源码确认】`model_tracker/types.py`：

- `TrackingMode`（`51-70`）、`UpdateMode`（`73-85`）、`Trackers`（`88-98`：`DELTA_TRACKER` / `RAW_ID_TRACKER`）；
- `DeltaTrackerConfig`（`116-134`）：`tracking_mode`（默认 `ID_ONLY`）、`consumers`、`delete_on_read=True`、`auto_compact=False`、`fqns_to_skip=[]`；
- `RawIdTrackerConfig`（`101-113`）：`delete_on_read=True`、`fqns_to_skip=[]`；
- `ModelTrackerConfigs`（`137-147`）：**只有 `raw_id_tracker_config` 一个字段**。

启用路径：

| 目标 | 方式 |
| --- | --- |
| RawIdTracker | DMP 构造参数 `model_tracker_configs=ModelTrackerConfigs(raw_id_tracker_config=...)`（`model_parallel.py:458`、`557-568`） |
| DeltaTracker | 构造后调用 `dmp.init_torchrec_delta_tracker(DeltaTrackerConfig(...))`（`model_parallel.py:783-794`），用 `dmp.get_delta_tracker()` 取回（`796-802`） |

两者最终都落到 `self.model_trackers: Dict[str, ModelDeltaTracker]`（`model_parallel.py:557`），由 `forward` 统一 `step()`。

### 5.7 限制与坑（均来自源码）

- 仅支持 `ShardedEmbeddingCollection` / `ShardedEmbeddingBagCollection`（`model_delta_tracker.py:61-62`）；
- `EMBEDDING` 模式**不支持 EBC**（pooled 输出无法还原逐 ID embedding，断言在 `602-606`）；
- `MOMENTUM_LAST` 读的是**上一迭代**的 momentum，源码自带 `FIXME`（`351-352`）；`record_momentum` 只支持单表 group（`355-357`）；
- `ROWWISE_ADAGRAD` / `MOMENTUM_DIFF` 要求优化器为 `EXACT_ROWWISE_ADAGRAD` 或 `PARTIAL_ROWWISE_ADAM`（`634-643`，注意该断言的 `and/or` 优先级写法可疑）；
- `fqns_to_skip` 是「`fqn.split('.')` 后包含该片段」的匹配（`507-514`），不是前缀匹配；重复 feature 名只 warning 不报错（`539-543`）；
- `_clean_fqn_fn` 会剥掉 `_dmp_wrapped_module.module.` 与 `module.` 前缀以对齐 `state_dict` key（`590-597`）；
- 存储是**显存内的 CUDA 张量**（`delta_store.py:149-151`），`EMBEDDING` 模式显存开销最大（`types.py:56-59`）——排查显存时别忘了 tracker；
- maglev 的调度**直接拒绝**带 tracker 的 DMP（`maglev/data_parallel.py:149-166`）：因为 DMP 每次 forward 都 `step()`，而一个 stage 每 batch 会多次调用模块，会重复计数。

---

## 6. 指标与监控

### 6.1 分布式同步方式

【源码确认】`torchrec/metrics` 的同步是「**先本地累积状态，再显式聚合**」，不是自动 all-reduce：

- `RecMetricModule.sync()` / `unsync()`（`metric_module.py:935-939`）→ `RecMetric.sync()` 逐 computation 调 `sync()`（`rec_metric.py:1179-1188`）；
- `RecMetricComputation._sync_dist`（`rec_metric.py:373-408`）默认用 `gather_all_tensors`；若满足固定形状契约则改走 `_fixed_shape_gather`（`177-180`，`gather_all_tensors(..., assume_same_shape=True)`）；
- **是否启用固定形状路径由 killswitch 决定**：`pytorch/torchrec:enable_fixed_shape_metric_sync`（`rec_metric.py:139`），在 rank 0 上用 `justknobs_check` 求值后广播到全组（`183-207`），并按 process group 缓存（`359-371`）；
- 首次走某条同步路径时，rank 0 打一条 INFO 记录 `metric` / `path`（`fixed_shape` / `variable_shape` / `custom`）/ `states` 数量（`395-408`）——这是判断「为什么 metric 同步变慢」的第一手线索；
- 计算只在 rank 0 或 `compute_on_all_ranks=True` 时执行（`rec_metric.py:517-522`）；`local_compute()` 不做聚合（`524-525`），调试用；
- 状态导出/离线聚合：`get_pre_compute_states()`（`metric_module.py:1050-1083`）→ `_get_metric_states`（`957-1020`）按每个 state 的 `reduction_fn` 做 all_gather 后归约；list 型状态先 `torch.cat` 再**单次** all_gather（`992-1005`）；`_all_gather_tensor`（`1283-1287`）；2D 并行下取 DeviceMesh 的 `shard` 维（`1026-1036`）；
- 计算间隔自适应：`_adjust_compute_interval`（`838-886`）用 `dist.all_reduce(..., ReduceOp.MAX)` 让所有 rank 用同一个 `compute_interval_steps`（`882`）。

### 6.2 吞吐 / QPS

【源码确认】`ThroughputMetric`（`metrics/throughput.py:35-376`）：

- 定义：全 rank 训练样本数 / 单步时间（`37-39`）；构造参数 `batch_size` / `world_size` / `window_seconds` / `warmup_steps=100` / `batch_size_stages`（`82-115`）；
- 校验：`window_seconds < 1` 或 `warmup_steps < 1` 直接报错（`92-101`）；`window_seconds > MAX_WINDOW_TS`（2 小时，`30`）时告警并截断（`103-107`）；
- 状态 buffer：`total_examples` / `warmup_examples` / `time_lapse_after_warmup` 持久化，`attempt_*` 非持久化（`124-142`）；窗口用 `deque(maxlen=MAX_WINDOW_TS)`（`144`）；
- `update_at`（`234-279`）：warmup 期内只累计样本数，warmup 结束那一刻才记 `_previous_ts`（`244-250`）；之后累加时间差并维护窗口，**deque 满时先减再 append**，源码用长注释解释了不做这一步会导致分子分母同时错（`257-278`）；
- `compute()`（`281-344`）输出 `total_examples` / `attempt_examples` / `attempt_warmup_examples` / `attempt_time_lapse_after_warmup`，以及 `lifetime` / `window` / `attempt` 三种 throughput；注释明确 **attempt throughput 是比率，不能跨 attempt 平均**（`285-291`）；
- `batch_size_stages` 支持分阶段 batch size（`113-122`、`201-222`、`332-341`），`set_num_batch` 用于 checkpoint 恢复后对齐阶段（`193-199`），`state_dict` hook 保存 `num_batch`（`346-376`）；
- `RecMetricModule.compute_throughput()`（`919-924`）**不做跨 rank collective**，可单独取吞吐。

`TowerQPSMetric`（`metrics/tower_qps.py`）：`_compute_tower_qps`（`31-34`，`time_lapse<=0` 时返回 0）、`_max_reduction`（`36-37`）、`WARMUP_STEPS = 100`（`29`）。它是一个标准 `RecMetricComputation`，因此会走 §6.1 的同步路径。

### 6.3 指标侧的 trace / 事件

【源码确认】`RecMetricModule.update`（`metric_module.py:785-801`）与 `compute`（`891-917`）都被 `@EventLoggingHandler.event_logger(REC_METRICS, n=1000, add_wait_counter=True)` 装饰，并各自包了 `record_function`（`795`、`900`）；状态聚合逐 state 打 `## RecMetricModule: {state_name} all gather ##`（`982`）；`RecMetricComputation.compute` 打 `## {ClassName}:compute ##`（`rec_metric.py:518`）。梯度累积场景用 `update_micro_batch`（`803-821`，不推进 `trained_batches`，但推进 throughput）。

### 6.4 与其他通道的关系

- 吞吐与指标**不感知** tracker / planner / trace；
- `ThroughputMetric` 的 `window_throughput` 是判断「流水线是否真的重叠起来了」的最好单一指标：先用它确认退化，再用 §3.4 的流水线标注定位具体阶段。

---

## 7. 实战：四类问题的观测路径

### 7.1 通信慢

| 步骤 | 看什么 | 位置 |
| --- | --- | --- |
| 1 | trace 里 `[output_dist_wait]_[fqn]_[sharding]` 区间长度 = odist 等待时间 | `utils.py:894-904`；调用点 `embedding.py:428`、`embeddingbag.py:494/560`、`embedding_sharding.py:936` |
| 2 | all-to-all 细分：`## all2all_data:kjt splits ##` / `## all2all_data:kjt {label} ##` / `## all2all_data:ids ##` | `dist_data.py:676/703/999/1036/2764/2807` |
| 3 | 反向：`## 2d_reduce_scatter_fully_sharded ##`、`## wait_fs_2d_allgather ##` | `batched_embedding_kernel.py:3857/6385`、`6096/6299` |
| 4 | 流水线是否重叠：`## start_sparse_data_dist {index} ##` 与 `## wait_sparse_data_dist {index} ##` 的间隔 | `train_pipelines.py:1473/1499`、`pipeline_stage.py:607/623` |
| 5 | planner 预估：`Maximum of Forward Comms` / `Backward Comms`、`Critical Path (comms)`、per-rank Perf 括号第 2/4 分量 | `stats.py:546-549`、`605-613`、`1051-1063` |
| 6 | 端到端：`window_throughput` | `throughput.py:310-314` |

注意：`embedding_sharding.py:936` 那个 `OUTPUT_DIST_WAIT` 实际包的是 **input dist splits 的 wait**（§3.2），按事件名统计时不要重复计入。

### 7.2 lookup 慢

| 步骤 | 看什么 | 位置 |
| --- | --- | --- |
| 1 | `[lookup]_[fqn]_[sharding]` 区间 | `embedding.py:1826-1844`、`embeddingbag.py:2192-2217` |
| 2 | kernel 级：`## chunked_sharded_triton_tbe_lookup ##` | `batched_embedding_kernel.py:5886` |
| 3 | prefetch：`## _prefetch_embeddings {name}: {index} ##` | `train_pipeline/utils.py:1005-1007`、`1057-1059` |
| 4 | planner 侧：`Maximum of Forward Compute`、Parameter Info 的 `Perf` 与 `Cache Load Factor`（UVM caching 才有意义） | `stats.py:546`、`873-888` |
| 5 | 排除干扰：先关掉 model tracker | `post_lookup_tracker_fn` 在 LOOKUP 区间内被调用（`embedding.py:1843-1844`），会污染 lookup 耗时 |

【设计推断】`LOOKUP` 区间内还包含 memory stashing（`embedding.py:1831-1837`）、resize awaitable 收集（`1839-1841`）与 EBC 的 `wait_for_forward()`（`embeddingbag.py:2199-2205`），因此「lookup 慢」可能是 Triton/NCCL 同步或 stash 导致，需结合 kernel 级标注判断。

### 7.3 显存高

| 步骤 | 看什么 | 位置 |
| --- | --- | --- |
| 1 | per-rank HBM 百分比、Top Tier #1~#5 峰值分层 | `stats.py:815-833`、`628-656` |
| 2 | `Top 5 Tables Causing Max HBM`（含每 shard GB 与 rank） | `stats.py:715-736` |
| 3 | `Sparse only Max HBM` 与 `Max HBM` 的差 = dense + KJT 固定开销 | `stats.py:580-598` |
| 4 | `Reserved Memory` / `Planning Memory` / `Dense Storage` / `KJT Storage` | `stats.py:658-713` |
| 5 | 结构化事件里逐 rank 的 `used_hbm` / `sparse_hbm` / `used_ddr` | `stats.py:1182-1196` |
| 6 | metric 自身显存：`RecMetric.get_memory_usage()` | `rec_metric.py:1195+` |
| 7 | tracker 显存：`DeltaStoreTrec` 常驻 CUDA 张量，`EMBEDDING` 模式最贵 | `delta_store.py:149-151`、`types.py:56-59` |

### 7.4 规划失败

| 步骤 | 看什么 | 位置 |
| --- | --- | --- |
| 1 | 异常类型：`PlannerError(INSUFFICIENT_STORAGE)` 或 `PlannerError(STRICT_CONSTRAINTS)` | `planners.py:1353-1366` |
| 2 | 异常文本里的四条建议 + 全局容量/每 rank 硬件/可用/需求 | `planners.py:1264-1277` |
| 3 | 失败时仍会打印 stats（`best_plan=last_proposal`，所有 shard `rank=-1`） | `planners.py:1280-1301` |
| 4 | 结构化失败 metadata：`error_type` / `storage_gap` / `exceeded_storage_tiers` | `planners.py:1303-1346`（OSS no-op，需靠异常文本） |
| 5 | 没有任何可分片参数时直接返回空 plan（不报错） | `planners.py:1022-1024` |
| 6 | 搜索空间为空 vs 未运行：`get_search_space()` 返回 `[]` vs `None` | `planners.py:760-770`、`876-879` |
| 7 | 规划超时/回退：`_search` 的 `stats_key_prefix` 会给回退搜索的 stats 加前缀 | `planners.py:1072-1078`、`1376` |

---

## 8. 关键源码索引

| 主题 | 路径:行 |
| --- | --- |
| 七个预置 logger 创建 | `torchrec/distributed/logger.py:171-179` |
| logger 工厂（命名/level/formatter/propagate） | `torchrec/distributed/logger.py:113-148` |
| handler 注册表（OSS = NullHandler） | `torchrec/distributed/logging_handlers.py:592` |
| destination 常量 | `torchrec/distributed/logging_handlers.py:26-32` |
| 方法日志装饰器 | `torchrec/distributed/logger.py:198-309` |
| 入参提取与大小上限 | `torchrec/distributed/logger.py:110`、`317-392` |
| 分布式上下文字段 | `torchrec/distributed/logger.py:395-434` |
| 惰性字符串 | `torchrec/distributed/logger.py:81-105` |
| 事件契约（枚举 + 抽象基类） | `torchrec/distributed/logging_utils.py:15-163` |
| 次生失败标记 | `torchrec/distributed/logging_utils.py:25-41` |
| 事件装饰器 | `torchrec/distributed/logging_handlers.py:58-121` |
| 组件枚举 | `torchrec/distributed/logging_handlers.py:37-49` |
| `log_*` no-op stub 全集 | `torchrec/distributed/logging_handlers.py:213-591` |
| 批次归因载体与异常挂载 | `torchrec/distributed/batch_attribution.py:17-144` |
| 归因装饰器 | `torchrec/distributed/attributed_logging.py:98-159` |
| 归因在流水线中的使用 | `train_pipeline/utils.py:177/210/312/362`、`train_pipeline/train_pipelines.py:208/458/469/632/636/648/1107/1204/2917/3355` |
| EmbeddingEvent 定义 | `torchrec/distributed/types.py:165-176` |
| 标注函数 | `torchrec/distributed/utils.py:894-904` |
| EC 侧标注 | `torchrec/distributed/embedding.py:428-433`、`1729-1732`、`1826-1852` |
| EBC 侧标注 | `torchrec/distributed/embeddingbag.py:494-495`、`560-561`、`2105-2109`、`2192-2226` |
| KJT tensors dist 标注 | `torchrec/distributed/embedding_sharding.py:1111-1128` |
| splits wait 的 OUTPUT_DIST_WAIT | `torchrec/distributed/embedding_sharding.py:936-941` |
| MC 模块标注与 raw id 回调 | `torchrec/distributed/mc_modules.py:936-941`、`1014-1021`、`1197-1198` |
| 流水线 FX trace | `torchrec/distributed/train_pipeline/tracing.py:228-860` |
| 流水线 record_function | `train_pipeline/train_pipelines.py`（约 40 处）、`pipeline_stage.py:607/623/687`、`postproc.py:155-156`、`utils.py:869/894/1005/1057/1260` |
| planner 报表 | `torchrec/distributed/planner/stats.py:150-1003` |
| planner 结构化事件 | `torchrec/distributed/planner/stats.py:1163-1202` |
| planner 失败诊断 | `torchrec/distributed/planner/planners.py:1218-1366` |
| planner 成功/配置事件 | `torchrec/distributed/planner/planners.py:974-1215` |
| proposer 结果事件 | `torchrec/distributed/planner/planners.py:1486-1503` |
| Reporter seam | `torchrec/distributed/planner/reporter.py:26-51` |
| stats 解读文档 | `torchrec/docs/wiki/understand_sharding_stats.md`（425 行） |
| stats 示例输出 | `torchrec/docs/wiki/sharding_stats_example.txt:2-3`（表头）、`:5-7`（per-rank 表头与 rank0）、`:35`（瓶颈 rank 28） |
| Delta tracker | `torchrec/distributed/model_tracker/model_delta_tracker.py:37-652` |
| Delta store | `torchrec/distributed/model_tracker/delta_store.py:23-340` |
| Raw id tracker | `torchrec/distributed/model_tracker/trackers/raw_id_tracker.py:30-345` |
| tracker 配置 | `torchrec/distributed/model_tracker/types.py:51-147` |
| tracker 注册接口 | `torchrec/distributed/embedding_types.py:552-593`、`embedding_lookup.py:555-568` |
| DMP 集成（step / 启用） | `torchrec/distributed/model_parallel.py:458`、`557-568`、`590-601`、`644-664`、`783-802` |
| maglev 拒绝 tracker | `torchrec/distributed/maglev/data_parallel.py:149-166` |
| 分位数日志 | `torchrec/utils/percentile_logger.py:17-62` |
| EMO 决策日志 | `torchrec/utils/emo_logger/__init__.py:21-114` |
| 剪枝日志接口 | `torchrec/modules/pruning_logger.py:18-49` |
| 特征分数采集标注 | `torchrec/distributed/feature_score_utils.py:143-181` |
| metric 同步 | `torchrec/metrics/rec_metric.py:139-207`、`351-408`、`517-525`、`1179-1193` |
| metric 状态聚合 | `torchrec/metrics/metric_module.py:947-1083`、`1283-1287` |
| 吞吐 | `torchrec/metrics/throughput.py:30-376` |
| Tower QPS | `torchrec/metrics/tower_qps.py:29-41` |

---

## 9. 待验证问题

1. 【待验证】`embedding_sharding.py:936-941` 在 **input dist splits 的 wait** 上使用 `EmbeddingEvent.OUTPUT_DIST_WAIT`——是命名遗留还是刻意复用？若按事件名统计阶段耗时会重复计入，需要实际抓一次 trace 确认。
2. 【待验证】`maybe_annotate_embedding_event` 在 `module_fqn` 或 `sharding_type` 为 `None` 时完全不打标注（`utils.py:900-904`）。实际训练中哪些模块/分片会落到 `None`（例如 `mc_modules.py:939` 的越界兜底）？这决定 trace 覆盖率。
3. 【待验证】`add_wait_counter=True` 的 `_WaitCounter` 语义（`logging_handlers.py:64`、`78-79`）在 OSS 中无实现，无法验证「自身耗时 vs 等待他 rank 耗时」的拆分口径。
4. 【待验证】OSS 下给七个预置 logger 挂 handler 后，`static_logger` / `capped_logger` / `one_time_logger` 的**限流与 rank 过滤语义完全缺失**——若用户依赖这些语义做告警去重，会得到与内部实现不同的行为（已验证 handler 为 `NullHandler`，但内部实现不可见）。
5. 【待验证】`ModelDeltaTrackerTrec.get_unique` 的 `top_percentage` / `per_table_percentage` / `sorted_by_indices` 参数从未被使用（`model_delta_tracker.py:449-451`）。是有意的「调用方自算 topk」，还是未完成的功能？
6. 【待验证】`model_delta_tracker.py:634-643` 的断言 `isinstance(...) and emb._emb_module.optimizer == OptimType.EXACT_ROWWISE_ADAGRAD or OptimType.PARTIAL_ROWWISE_ADAM` 因 `and/or` 优先级而几乎恒为真——这会让不支持的优化器也注册 tracker 吗？需要构造 `PARTIAL_ROWWISE_ADAM` 之外的优化器实测。
7. 【待验证】`record_momentum` 使用上一迭代 momentum（源码 `FIXME`，`model_delta_tracker.py:351-352`）对 topk 排序质量的影响幅度。
8. 【待验证】`DeltaStoreTrec` 常驻 CUDA 张量在长周期训练中的显存增长曲线（`compact` 是否足够）；`auto_compact=True` 把 compaction 放到 odist 之后（`model_delta_tracker.py:224-228`）能否真正被通信掩盖。
9. 【待验证】`RecMetric` 固定形状同步的 killswitch `pytorch/torchrec:enable_fixed_shape_metric_sync` 在 OSS 下的默认值（`justknobs_check(..., default=False)`，`rec_metric.py:186-188`）——OSS 是否永远走 variable-shape 路径。
10. 【待验证】`ThroughputMetric` 的 deque 满时「先减后加」修正（`throughput.py:273-278`）在 `window_seconds` 被截断到 `MAX_WINDOW_TS` 的场景下是否完全消除窗口漂移；源码注释自陈该场景下 corruption 是「routine」的。
11. 【待验证】`EmbeddingStats` 在 `plan_source="loaded"`（从 storage 加载计划）时 `num_proposals` / `num_plans` 为 0（示例文件 `:3`），此时 `best_perf_rating` 也不上报（`planners.py:1189-1190`）——下游看板是否会把这类运行误判为「规划失败」。
12. 【待验证】`AttributedBatch` 的 metadata 在多级流水线（`TrainPipelineSparseDist` + postproc + 梯度累积）下是否始终与 batch 一一对应；`supports_batch_attribution` 默认 `False`（`train_pipelines.py:227-235`）意味着多数现有流水线并未实现该契约。
