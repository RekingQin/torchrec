# torchrec.experimental / utils / csrc / 示例与基准

> 分析基线：仓库 `/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，HEAD `23ccabed`。
> 本文所有结论均来自实际读取的源码；行号形如 `path:120-180`，均取自本次读取结果。
> 标签约定：【源码确认】= 直接读到的代码事实；【运行验证】= 本次在本机实际执行过；【设计推断】= 基于代码的合理推断，非代码明写；【待验证】= 仓库内无法确认、需外部环境或内部代码。

---

## 1. 各部分定位与设计目标

| 部分 | 定位 | 核心设计目标 |
| --- | --- | --- |
| `torchrec/experimental/memory_plan/` | 画像引导的显存规划（PMP，Profile-guided Memory Planning） | 从 CUDA memory snapshot 中学习"每个训练 step 重复出现的大块短命分配"，给它们在一块 arena 里分配固定偏移，按生命周期装箱，从而避免 caching allocator 的碎片空洞【源码确认】`torchrec/experimental/memory_plan/planner.py:10-24` |
| `torchrec/experimental/memory_plan/tools/savings_estimate.py` | 离线收益评估工具 | 不跑训练，只凭一份 snapshot 估算"若采用 memory plan 能省多少 reserved 显存"，用于给作业排序【源码确认】`torchrec/experimental/memory_plan/tools/savings_estimate.py:10-27` |
| `torchrec/experimental/torch_tpu/` | Google TPU SparseCore 上的 TorchRec 替代实现 | 用硬件加速的 SparseCore 取代 CPU/GPU 上的 EBC/EC + DMP 分片，优化器更新融合进 backward【源码确认】`torchrec/experimental/torch_tpu/README.md:1-30` |
| `torchrec/utils/memory_snapshot_replay.py` | 分配回放器 | 把 snapshot 里的 alloc/free 按原顺序/原 stream 重放到真实 caching allocator 上，几秒内测量"某种分配器配置对该作业碎片的应对能力"【源码确认】`torchrec/utils/memory_snapshot_replay.py:10-33` |
| `torchrec/utils/experimental.py` | 实验性 API 标记装饰器 | 首次调用时发一次 `UserWarning`，声明 API 不稳定【源码确认】`torchrec/utils/experimental.py:20-88` |
| `torchrec/utils/percentile_logger.py` | 指标分位数滑窗日志 | 固定窗口内统计 p50/p90/p99/p999 并定期打日志【源码确认】`torchrec/utils/percentile_logger.py:17-62` |
| `torchrec/utils/emo_logger/` | EMO（Embedding Offload）决策日志 | 单例聚合 CLF/KERNEL/PROPOSER 三类决策，便于回溯为何这样放置/选核【源码确认】`torchrec/utils/emo_logger/__init__.py:21-114` |
| `torchrec/csrc/dynamic_embedding/` | C++ 动态 embedding（in-tree 版） | global ID → cache ID 变换、LFU/LRU 淘汰、与外部 PS（Redis 等）异步换入换出【源码确认】`torchrec/csrc/dynamic_embedding/bind.cpp:16-48` |
| `contrib/dynamic_embedding/` | 动态 embedding 的可安装 Python 扩展 | 通过 `python setup.py install` 产出 `torchrec_dynamic_embedding` 包，对外唯一 API 是 `tde.wrap`【源码确认】`contrib/dynamic_embedding/README.md:1-60` |
| `torchrec/tensor_types.py` / `types.py` / `streamable.py` | 根级公共抽象 | 亚字节张量子类（uint4/uint2）、跨模块共享的 mixin 与 `DataType`、跨 stream/跨设备的 pipeline 协议【源码确认】`torchrec/tensor_types.py:61-189`、`torchrec/types.py:17-72`、`torchrec/streamable.py:15-48` |
| `torchrec/linter/` | 自定义 docstring lint | 用 AST 检查 TorchRec `nn.Module` 的 docstring/示例/Args/构造参数个数【源码确认】`torchrec/linter/module_linter.py:85-279` |
| `torchrec/test_utils/`、`torchrec/distributed/test_utils/` | 测试脚手架 | 端口/进程组初始化、ASAN 跳过、状态比对；多进程测试基类、可配置模型/表/分片配置、benchmark 启动器 |
| `benchmarks/`、`examples/`、`tools/` | 基准、示例与工程工具 | EBC vs FusedEBC 性能对比、C++ 微基准；覆盖训练/分片/检索/推理/部署的示例；black/usort lint 驱动 |

关键判断：**memory_plan 与 memory_snapshot_replay 是互补而非同一链路**。前者纯离线分析 snapshot 并产出 `MemoryPlan`（JSON 可落盘），后者把 snapshot 的分配序列真实回放给 allocator 以测量碎片；两者读同一份 `torch.cuda.memory._snapshot()` pickle，但 replay **不加载也不应用任何 plan**（`replay()` 只按记录尺寸 `torch.empty` + 在 `free_completed` 时释放，见 `torchrec/utils/memory_snapshot_replay.py:197-212`）【源码确认】。

---

## 2. 目录与文件组织

### 2.1 `torchrec/experimental/`

| 路径 | 行数/规模 | 说明 |
| --- | --- | --- |
| `torchrec/experimental/__init__.py` | 6 行 | 仅版权头，无导出【源码确认】 |
| `torchrec/experimental/memory_plan/__init__.py` | 6 行 | 仅版权头；符号需从子模块直接导入【源码确认】 |
| `torchrec/experimental/memory_plan/planner.py` | 570 行 | `MemoryPlan`/`Packer`/`CyclicFirstFit`/`MemoryPlanner`/`plan_owned`/`unplanned_peak`【源码确认】 |
| `torchrec/experimental/memory_plan/read_snapshot.py` | 237 行 | 只读 snapshot：step 边界、候选分配、生命周期、reserved 曲线【源码确认】 |
| `torchrec/experimental/memory_plan/plan_file.py` | 99 行 | plan 的 JSON 落盘/读取【源码确认】 |
| `torchrec/experimental/memory_plan/tools/savings_estimate.py` | 267 行 | CLI + `estimate()` + `PlanEstimate`【源码确认】 |
| `torchrec/experimental/memory_plan/tests/` | 5 文件 / 808 行 | `fake_snapshot.py`（合成 snapshot）、`test_planner.py`(398)、`test_read_snapshot.py`(139)、`test_plan_file.py`(96)、`test_planner_gpu.py`(74)【源码确认】 |
| `torchrec/experimental/memory_plan/tools/tests/test_savings_estimate.py` | 138 行 | 估算工具测试【源码确认】 |
| `torchrec/experimental/torch_tpu/` | 8 个子目录 | `modules/`、`pallas/`、`datasets/`、`checkpoint/`、`pipelining/`、`benchmarks/`、`scripts/`、`tests/`，另有 `tpu_utils.py`(12.6 KB)、`uneven_all_to_all.py`(32.6 KB)、`README.md`(19.4 KB)【源码确认】 |

### 2.2 `torchrec/utils/`、`torchrec/linter/`、根级

| 路径 | 说明 |
| --- | --- |
| `torchrec/utils/__init__.py` | 只 `from . import experimental`【源码确认】`torchrec/utils/__init__.py:10` |
| `torchrec/utils/experimental.py` (88) / `percentile_logger.py` (62) / `memory_snapshot_replay.py` (279) | 见第 6 节 |
| `torchrec/utils/emo_logger/{__init__.py,README.md}` | 决策日志 + 集成点说明 |
| `torchrec/utils/tests/{test_experimental.py,test_memory_snapshot_replay.py}` | 单测 |
| `torchrec/linter/module_linter.py` (347) + `tests/test_module_linter.py` | AST docstring lint |
| `torchrec/{__init__.py,conftest.py,streamable.py,tensor_types.py,types.py}` | 根级抽象，见第 5 节 |

### 2.3 `torchrec/csrc/dynamic_embedding/`

| 路径 | 说明 |
| --- | --- |
| `bind.cpp` (49) | `TORCH_LIBRARY(tde, m)` 注册 `register_io` op 与 5 个自定义类【源码确认】`torchrec/csrc/dynamic_embedding/bind.cpp:16-48` |
| `id_transformer_wrapper.{h,cpp}` (53/132) | 面向 Python 的线程安全包装：transform/evict/save |
| `ps.{h,cpp}` (171/183) | `LocalShard`/`LocalShardList`/`PS`/`FetchHandle` |
| `details/id_transformer.h` (73) + `naive_id_transformer.h`(55)/`naive_id_transformer_impl.h`(83) | 抽象接口与 flat_hash_map 实现 |
| `details/bitmap.h`(54)/`bitmap_impl.h`(56) | 空闲 cache id 位图（`ctz` 找下一个空闲位） |
| `details/bits_op.h`(49) + `clz_impl.cpp`/`ctz_impl.cpp` | `std::countl_zero`/`countr_zero` 封装【源码确认】`torchrec/csrc/dynamic_embedding/details/clz_impl.cpp:16-31` |
| `details/lxu_strategy.h`(41) + `mixed_lfu_lru_strategy.h`(140) | 淘汰策略抽象与混合 LFU/LRU 实现 |
| `details/random_bits_generator.{h,cpp}` | 随机位流，用于概率式 LFU 计数 |
| `details/io.h`(92)/`io.cpp`(148)/`io_registry.{h,cpp}`(47/75)/`io_parameter.h`(47) | PS 存取抽象 + `dlopen` 插件注册 |
| `details/notification.{h,cpp}` | 条件变量封装的多线程通知 |
| `details/redis/{redis_io.h,redis_io.cpp,url.h,CMakeLists.txt}` | hiredis 后端，独立 `.so` 插件 |
| `torchrec/csrc/CMakeLists.txt`(7) / `dynamic_embedding/CMakeLists.txt`(27) | 构建定义 |

### 2.4 其他

| 路径 | 说明 |
| --- | --- |
| `benchmarks/{ebc_benchmarks.py,ebc_benchmarks_utils.py,README.md,EBC_benchmarks_dlrm_emb.png}` | EBC vs FusedEBC 基准 |
| `benchmarks/cpp/dynamic_embedding/` | 4 个 Google Benchmark 微基准 + `CMakeLists.txt` |
| `test/cpp/dynamic_embedding/` | 5 个 gtest + `redis/` 子目录 |
| `contrib/dynamic_embedding/{CMakeLists.txt,setup.py,README.md,src,tests,tools}` | 可安装的动态 embedding 扩展 |
| `tools/lint/{black_linter.py,usort_linter.py,pip_init.py,utils.py}` | 格式化/import 排序 lint 驱动 |
| `examples/` | 12 个示例目录 + `INTEGRATION_GUIDE.md` |
| `torchrec/test_utils/{__init__.py,gpu.py}`、`torchrec/distributed/test_utils/`（18 个文件 / 约 13.5k 行） | 测试脚手架 |

---

## 3. memory_plan：显存规划（重点）

### 3.1 问题与思路

训练每一步都会发出几乎相同的一串"大块、短命"分配。CUDA caching allocator 先到先得地摆放它们，交错的生命周期把空闲内存切成后续请求用不上的空洞。memory plan 的做法是：给每个周期性重复的分配在**同一块 arena** 里一个**固定偏移**，按生命周期装箱，使这些内存不再碎片化【源码确认】`torchrec/experimental/memory_plan/planner.py:13-17`。

模块边界写得很清楚：**学习与规划在本模块内；运行时真正按 plan 服务分配需要 allocator 支持，而该支持不在本模块内**（"Serving a plan at runtime needs allocator support that is not part of this module."）【源码确认】`torchrec/experimental/memory_plan/planner.py:22-23`。

### 3.2 数据流

```mermaid
flowchart TD
    A["训练作业<br/>torch.cuda.memory._record_memory_history()"] --> B["snapshot<br/>torch.cuda.memory._snapshot()"]
    B --> C["read_snapshot.py<br/>iteration_bounds / candidates / lifetimes / by_period"]
    C --> D["MemoryPlanner._align<br/>选模板期 + 逐位置对齐"]
    D --> E["_merge_positions<br/>最大尺寸 / 最长生命周期 / 释放延迟"]
    E --> F["MemoryPlanner._size_and_pack<br/>slot 尺寸 + 是否纳入 + Packer.pack"]
    F --> G["MemoryPlan<br/>sizes/slots/offsets/arena/min_size/lives"]
    G --> H["plan_file.write_plan<br/>JSON 落盘"]
    G --> I["plan_owned + unplanned_peak"]
    I --> J["tools/savings_estimate.estimate<br/>PlanEstimate.saving"]
    B --> K["utils/memory_snapshot_replay.replay<br/>真实 allocator 回放"]
    G -.->|"运行时服务：需外部 allocator 支持（不在本仓库）"| L["PlannedPool.load_plan（仅 docstring 提及）"]
```

### 3.3 读 snapshot（`read_snapshot.py`）

只读，不录制【源码确认】`torchrec/experimental/memory_plan/read_snapshot.py:10-21`。核心概念：

| 概念 | 实现 | 说明 |
| --- | --- | --- |
| step 边界 | `iteration_bounds()` `read_snapshot.py:55-68` | 取 `external_annotations` 中 `name==marker && stage=="END"` 的时间，并裁剪到 trace 时间窗内（annotation 可能覆盖整个作业而 trace 只留尾部） |
| 默认 marker | `STEP_MARKER = "## memory_plan_step ##"` `read_snapshot.py:45` | 由 `torch.profiler.record_function(STEP_MARKER)` 每步打一次 |
| 候选分配 | `candidates()` `read_snapshot.py:71-88` | 仅 `action=="alloc"`、`stream in (0, None)`（默认流）、`round_size(size) >= round_size(min_bytes)`；尺寸统一按 512 字节取整比较 |
| 释放时刻 | `frees()` `read_snapshot.py:91-103` | 返回 `free_requested` 与 `free_completed` 两个"trace 下标 → 分配下标"映射 |
| 生命周期 | `lifetimes()` `read_snapshot.py:106-122` | 以"候选分配个数（position）"为单位；`requested` 到 free_requested 为止，`completed` 到 free_completed 为止；两者差异即 `record_stream` 造成的延迟；trace 内未完成释放记 `NEVER = 10**9` |
| 分期 | `by_period()` `read_snapshot.py:125-133` | 用 `bisect_right(bounds, time_us)` 把候选分到各 period；**period k 位于 marker k 与 k+1 之间**，period 0 与 `len(bounds)` 被 trace 首尾截断 |
| 规整窗口 | `regular_window()` `read_snapshot.py:136-174` | 找"大请求个数等于众数"的最近 `train` 个连续 period，先要求精确相等，再放宽到 2%，以排除每 N 步一次的 metric/optimizer 额外工作 |
| 已分配字节 | `allocated_by_event()` `read_snapshot.py:177-199` | 从 snapshot 时刻的 active block（含 `active_pending_free`）**倒推**每个 trace 事件后的 requested bytes（trace 事件只带 requested size，不带 allocator 取整后的 block size） |
| reserved 曲线 | `reserved_bytes()`/`window_reserved_peak()` `read_snapshot.py:202-237` | reserved 只在 snapshot 时刻已知，通过倒推 `segment_alloc/map`/`segment_free/unmap` 还原任意时刻值 |

### 3.4 学习 plan（`planner.py`）

`MemoryPlanner` 的形状刻意对齐 TorchRec 的 `EmbeddingShardingPlanner`：planner 拥有配置、决定**哪些位置被规划**以及它们的 slot 尺寸和生命周期；**slot 放在 arena 的哪里交给注入的 `Packer`**【源码确认】`torchrec/experimental/memory_plan/planner.py:339-370`。

#### (1) 选模板与对齐

- `_pick_template()` `planner.py:236-248`：取"分配个数众数"的那些 period，再按"逐位置与其他 period 的一致度之和"选最高的那个作为模板。
- `_aligned_positions()` `planner.py:163-208`：等长且逐位置在容差内 → 直接一一对应；否则先剥掉公共前缀/后缀，只对中间段跑 `difflib.SequenceMatcher(autojunk=False)`，并对 `replace` 段做"从两端向内"的容差配对。注释明确说明 SequenceMatcher 对"同一尺寸重复次数"是平方复杂度，因此只喂中间段【源码确认】`planner.py:176-188`。
- `_matches_template()` `planner.py:251-258`：判定某 period 是否与模板一一对应（trace 末尾被截断的 period 只比较开头）。
- `_merge_positions()` `planner.py:261-296`：每个位置取**见过的最大尺寸**（`slot`）、**到 free_requested 的最长/最短生命周期**（`requested`/`requested_min`）、释放延迟列表（`completed - requested`）、尺寸是否变化过（`varies`）。生命周期**只在与模板一一对应的 period 上学习**（`planner.py:286-287`），因为生命周期以 position 计数，只有位置一一对应时才有意义；最后一步中"trace 结束后才释放"的张量生命周期未知，跳过（`planner.py:290-291`）；没有任何已知生命周期的位置保持不规划（`planner.py:294-295`）。
- `_unmatched()` `planner.py:299-313`：统计"没有任何模板位置匹配"的字节占比 `out_of_tolerance` 及对应 trace 下标——即运行时会 miss plan 的请求。

#### (2) 定尺寸与装箱

- 释放延迟：默认取每个位置延迟的中位数；若给了 `release_delay_quantile`，按**尺寸类别（MiB）**池化后取该分位数【源码确认】`_pooled_delays()` `planner.py:211-223`。
- `lives = requested + delay`（`planner.py:475`）。
- slot 尺寸：`_slot_sizes()` `planner.py:316-327` —— 尺寸**变化过**的位置加 `headroom`（默认等于 `tolerance`），尺寸稳定的加 `fixed_headroom`（默认 0，即原样）。
- 是否纳入规划：`life < n`（活满一个 period 的不规划）且生命周期抖动不超过 `max_life_jitter`（`planner.py:480-487`）；不规划的 position 生命周期置 `-1`。
- 装箱：`CyclicFirstFit.pack()` `planner.py:94-108` 分别按"最大 slot 优先"和"最长命优先"各跑一次环形 first-fit，**取 arena 更小的那个**。`_pack_cyclic()` `planner.py:111-160` 在长度为 `period` 的**环形时间线**上做贪心 first-fit（生命周期可跨 period 回绕），并用宽度 64 的时间桶索引避免每次放置都全量扫描已放置片段【源码确认】`planner.py:120-123,139-149`。
- arena 最终向上取整到 2 MiB，`min_size = round_size(min_bytes)`【源码确认】`planner.py:494-495`。

#### (3) 默认参数

`MemoryPlanner.__init__` `planner.py:372-386`：`tolerance=0.3`、`slot_headroom=None`（回落到 tolerance）、`release_delay_quantile=None`（每位置中位数）、`max_life_jitter=None`（全规划）、`min_bytes=8<<20`（8 MiB）。

`plan()` `planner.py:388-411` 额外接受 `train_start=1`、`steps_per_period=1`（一个 period 跨多步，便于跨 iteration 边界的张量如 memory stashing 也能落进一个 period）、`fixed_headroom=0.0`、`gate_periods=()`（参与对齐但只计入 `out_of_tolerance`，用于"验证期"）。

### 3.5 评估：plan 会服务谁、能省多少

- `plan_owned()` `planner.py:502-527`：返回某几个 period 内"匹配某个已规划位置（容差内）且放得下其 slot"的分配 trace 下标集合。docstring 明说这是**miss 数的下界**——arena 还可能拒绝超出规划生命周期的分配【源码确认】`planner.py:513-515`。
- `unplanned_peak()` `planner.py:530-570`：给定 `owned`，求该窗口内"arena 之外一切"的 requested 峰值。`lend_arena` 打开时允许其余分配借用 arena 中未使用的空间（乐观上界，因为运行时 arena 只能把请求放进"后续 slot 都不需要"的连续空隙）【源码确认】`planner.py:540-546,567-568`。
- `tools/savings_estimate.py`：
  - `estimate()` `savings_estimate.py:118-189`：用 `MemoryPlanManager` 的默认设置（`min_bytes=8 MiB`、`tolerance=0.3`、`slot_headroom=0.15`、`release_delay_quantile=0.9`，见 `savings_estimate.py:52-58`）在 `train` 步上学习，在其后最多 `score` 步上打分（默认各 10 步）；`train_start=None` 时用 `regular_window` 选"最近的规整窗口"，且**绝不使用 trace 最后一步**（可能被 snapshot 截断）。
  - `PlanEstimate` `savings_estimate.py:61-115`：`overhead = max(1, reserved_peak / requested_peak)`，`planned_footprint = arena + ceil(unplanned_peak * overhead)`，`saving = reserved_peak - planned_footprint`（可为负），`optimistic_saving = reserved_peak - arena - shared_peak`。
  - CLI `main()` `savings_estimate.py:192-263`：`python -m torchrec.experimental.memory_plan.tools.savings_estimate snapshot.pickle --marker ... --train 10 -o plan.json`，支持 `--json`。
  - docstring 自我提示：`unplanned_peak` 是 requested 字节，回退部分仍要付原生 allocator 的取整与碎片，因此按作业自身的 reserved/requested 比缩放；**用它给作业排序前需要用 A/B 的 reserved 内存校准**【源码确认】`savings_estimate.py:16-21`。

### 3.6 plan 的持久化

`plan_file.write_plan()` `plan_file.py:47-78`：把 `tolerance/arena/min_size` + 四列（`sizes/slots/offsets/lives`）写成 JSON，先写 `.tmp` 再 `os.replace` 原子替换，异常时清理临时文件；metadata 不允许覆盖 plan 键。`read_plan()` `plan_file.py:81-99` 校验必须为 dict、必须含全部 plan 键、四列等长。docstring 强调：**作业运行时不读这个文件来服务 plan，planner 在内存里把 plan 交给 allocator**【源码确认】`plan_file.py:22-23`。

### 3.7 测试与本次实测

【运行验证】本机无 GPU、且未安装 `fbgemm_gpu`（`import torchrec` 会失败），因此通过注入一个只带 `__path__` 的 `torchrec` 桩模块绕过顶层 `__init__` 执行，直接加载子模块运行单测：

- `torchrec.experimental.memory_plan.tests.{test_read_snapshot,test_planner,test_plan_file}` + `tools.tests.test_savings_estimate`：**52 个用例全部通过**（0.187 s）。
- 用 `FakeSnapshot`（`tests/fake_snapshot.py:19-101`，一步内 A=4 MiB 活到 C 分配、B=2 MiB 活到 C 释放、C=4 MiB 活到步末）构造 5 步 snapshot，`min_bytes=1 MiB` 学 3 步得到：`sizes=[4,2,4] MiB`、`lives=[2,2,1]`、`offsets=[0,4,0] MiB`、`arena=6 MiB`、`out_of_tolerance=0.0`——A 与 C 生命周期不重叠，共享偏移 0，与 `test_disjoint_lifetimes_share_an_offset`（`tests/test_planner.py:126-133`）的断言一致。
- 同 snapshot 调 `estimate(train=2, score=1, train_start=1)`：`planned_footprint=204135985 B`、`saving=5579215 B`、`optimistic_saving=98566144 B`（resident 100 MiB / reserved 200 MiB 的合成场景）。
- `tests/test_planner_gpu.py:52-74`（真实 GPU 上录 snapshot 再学 plan）与 `torchrec/utils/tests/test_memory_snapshot_replay.py` 中 8 个 `ReplayTest` 用例**未运行**：本机 `nvidia-smi` 不存在。

---

## 4. C++ dynamic embedding

### 4.1 结构

```mermaid
flowchart LR
    PY["Python<br/>torch.classes.tde.*"] --> W["IDTransformerWrapper<br/>mutex + NoGradGuard"]
    W --> T["IDTransformer<br/>NaiveIDTransformer<br/>flat_hash_map + Bitmap"]
    W --> S["LXUStrategy<br/>MixedLFULRUStrategy"]
    W --> R["TransformResult<br/>success + ids_to_fetch[N,2]"]
    R --> P["PS.fetch(ids,time,reinit)"]
    P --> IO["IO (schema://cfg)<br/>IORegistry.resolve"]
    IO --> DL["dlopen 插件<br/>IO_type / IO_Initialize / IO_Fetch / IO_Push / IO_Finalize"]
    DL --> RD["redis_io.so (hiredis)"]
    P --> N["Notification 队列<br/>FetchHandle.wait()"]
    W --> EV["evict(num) → PS.evict(ids)<br/>分块 push"]
```

核心类与职责【源码确认】：

| 类 | 位置 | 职责 |
| --- | --- | --- |
| `IDTransformer`（抽象） | `details/id_transformer.h:28-71` | `transform(global_ids→cache_ids, update, fetch)` / `evict` / `iterator()`；返回 `false` 表示需要淘汰 |
| `NaiveIDTransformer<Bitmap>` | `details/naive_id_transformer.h:26-55`、`naive_id_transformer_impl.h:14-83` | `ska::flat_hash_map<int64_t, CacheValue>` + `Bitmap<uint32_t>` 分配空闲 cache id；已存在则调 `update` 刷新 LXU 记录，不存在且位图未满则取 `next_free_bit()` 并调 `fetch` 记录待拉取 ID；位图满则返回 `false` |
| `Bitmap<T>` | `details/bitmap.h:21-50`、`bitmap_impl.h:15-56` | 全 1 初始化，`next_free_bit()` 用 `value & (value-1)` 清最低位 + `ctz` 定位下一个空闲位；`full()` 即 `next_free_bit_ >= num_total_bits_` |
| `LXUStrategy` / `MixedLFULRUStrategy` | `details/lxu_strategy.h:15-39`、`mixed_lfu_lru_strategy.h:41-138` | 32 位记录 = 27 位逻辑时间 + 5 位 `freq_power`；频率用"随机取 n 位全 0 则进位"的概率计数（`is_next_n_bits_all_zero`）；`evict()` 用容量为 `num_to_evict` 的优先队列扫描迭代器，先淘汰低频再淘汰久未使用 |
| `RandomBitsGenerator` | `details/random_bits_generator.h:23-75` | `mt19937_64` + `BitScanner`，判断"接下来 n 位是否全 0"，概率约 `1/2^n` |
| `IDTransformerWrapper` | `id_transformer_wrapper.h:29-51`、`id_transformer_wrapper.cpp:15-130` | 加锁 + `NoGradGuard`；构造时 `TORCH_CHECK` 只接受 `"naive"` 与 `"mixed_lru_lfu"`（`cpp:21-22`）；`transform` 要求时间单调（`cpp:36`）、global/cache 列表等长（`cpp:38`），用原子偏移把"新 ID 对"写进 `ids_to_fetch_` 并以 `at::from_blob` 包成 `[N,2]` CPU 张量返回；`evict` 先让策略选 ID，再反查 cache id 并从 transformer 移除；`save` 遍历迭代器导出 `time > last_save_time_` 的 ID 对 |
| `LocalShard` / `LocalShardList` | `ps.h:26-84` | 一个 shard = 行区间 + 该行的参数与优化器状态张量列表；`LocalShardList` 用 `intrusive_ptr` 让所有 shard 共享引用计数 |
| `PS` | `ps.h:88-155`、`ps.cpp:14-181` | `fetch` 过滤出本 rank 的 cache id → 注册 `Notification` → 异步 `io_.fetch`；回调里按 `reinit` 决定缺失 ID 是 `uniform_` 重初始化（优化器状态清零）还是直接跳过；`evict` 先 `synchronize_fetch()` 再**分块**（`num_ids_per_chunk_ = chunk_size / col_size / num_optimizer_stats`）`torch::cat(...).cpu()` 后 push，**同一时刻只有一个在途 chunk**（用 `Notification` 串行）；`synchronize_fetch(time)` 按时间戳顺序等待 |
| `FetchHandle` | `ps.h:157-169` | 持时间戳与 `PS` 的 non-owning `intrusive_ptr`（`unsafe_reclaim_from_nonowning`），`wait()` 同步到该时间戳 |
| `IO` / `IORegistry` | `details/io.h:17-90`、`io.cpp:13-148`、`io_registry.{h,cpp}` | 配置串格式必须是 `schema://cfg`（`io.cpp:13-26`）；`IORegistry::register_plugin` 用 `dlopen(RTLD_LAZY|RTLD_LOCAL)` + `dlsym` 取 `IO_type`/`IO_Initialize`/`IO_Finalize`/`IO_Fetch`/`IO_Push` 五个符号（`io_registry.cpp:26-54`）；重复注册同名 provider 只告警（`io_registry.cpp:18-21`）；`resolve` 未注册时 `TORCH_CHECK` 失败 |
| `Notification` | `details/notification.h:19-37` | `mutex` + `condition_variable` 的 `done()/wait()/clear()`，注释明确 `clear()` 非线程安全 |
| Redis 后端 | `details/redis/redis_io.h:22-108` | `Option`（host/port/db/线程数/prefix/超时/心跳/重试/chunk_size）、IO 线程池 + 任务队列；导出 C 符号供 `dlopen` 插件协议使用 |

### 4.2 构建方式

- 顶层 `CMakeLists.txt`：`cmake_minimum_required 3.11`、`find_package(Torch)`、**C++20**、`-D_GLIBCXX_USE_CXX11_ABI=0`、`add_subdirectory(torchrec/csrc)`（第 22 行）；`BUILD_TEST=ON` 时 FetchContent 拉 googletest v1.12.0 / google-benchmark v1.5.6 并加入 `benchmarks/cpp`、`test/cpp`【源码确认】`CMakeLists.txt:7-43`。
- `torchrec/csrc/dynamic_embedding/CMakeLists.txt:7-27`：把 `bind.cpp`、`id_transformer_wrapper.cpp`、`ps.cpp` 与 `details/` 下 7 个实现编成**对象库 `tde_cpp_objs`**（`-fPIC`，链接 `${TORCH_LIBRARIES}` 与 `${CMAKE_DL_LIBS}`）；`BUILD_REDIS_IO` 打开时才构建 `details/redis`。
- Redis 插件：`details/redis/CMakeLists.txt:7-27` 用 FetchContent 拉 hiredis（固定 commit），编出 **SHARED 库 `redis_io`**（同样 `-fPIC`）。
- C++ 测试/基准：`test/cpp/dynamic_embedding/CMakeLists.txt` 的 `add_tde_test()` 链接 `tde_cpp_objs + gtest`；`benchmarks/cpp/dynamic_embedding/CMakeLists.txt` 的 `add_tde_benchmark()` 链接 `benchmark::benchmark`。

【源码确认】**in-tree 版本没有把 `tde_cpp_objs` 链接成 Python 可加载的 `.so` 的目标**，根 `setup.py` 也没有 `ext_modules`/cmake 调用（`setup.py:84-126` 的 `setup()` 只声明 packages）。因此 `bind.cpp` 里注册的 `torch.classes.tde.*` 在 OSS 安装中默认不可用。

- 可安装形态在 `contrib/dynamic_embedding/`：`setup.py` 用 `skbuild` + `cmake_args`（`-DTDE_TORCH_BASE_DIR`、`-DTDE_WITH_TESTING=OFF`，并自动探测 nvcc）构建；`src/tde/CMakeLists.txt:22-25` 定义 `add_library(tde_cpp MODULE bind.cpp)` 并 `INSTALL(TARGETS tde_cpp DESTINATION torchrec_dynamic_embedding)`。Python 侧通过 `torch.classes.tde.IDTransformer/PS/LocalShardList/FetchHandle` 与 `torch.ops.tde.register_io(so_path)` 使用【源码确认】`contrib/dynamic_embedding/src/torchrec_dynamic_embedding/ps.py:46,70`、`contrib/dynamic_embedding/tests/utils.py:20`。
- 两版差异（【源码确认】对比 `contrib/dynamic_embedding/src/tde/bind.cpp` 与 `torchrec/csrc/dynamic_embedding/bind.cpp`）：contrib 版注册了默认 IO（`RegisterAllDefaultIOs()`）、提供 `TensorList` 类、`IDTransformer` 构造接收 JSON 配置串，并额外含 `cacheline_id_transformer`、`id_transformer_variant`、`redis_io_v1`、`move_only_function` 等实现与基准；in-tree 版精简为 `IDTransformerWrapper` + 字符串类型名（仅接受 `naive`/`mixed_lru_lfu`），使用 C++20 `std::span`，且**没有** `TensorList` 与默认 IO 注册。

---

## 5. 根级抽象（tensor_types / types / streamable / conftest / `__init__`）

| 文件 | 内容 | 被谁使用 |
| --- | --- | --- |
| `torchrec/tensor_types.py` | `UIntXTensor`（uint8 包装的 X 位张量子类，`__torch_function__` 被禁用，走 `__torch_dispatch__`）：`__new__` 用 `_make_wrapper_subclass` 把逻辑 shape 放大 N 倍（`tensor_types.py:77-82`）；支持 `detach/clone/copy_/view(dtype=uint8)/_to_copy(仅 device)/slice/view/select`，其余 op 抛 `NotImplementedError`（`:97-167`）。`UInt4Tensor.N=2`、`UInt2Tensor.N=4`（`:170-189`）。辅助函数 `down_size/up_size/fill_defaults/find_arg_of_type`（`:18-58`） | `torchrec/quant/embedding_modules.py:75,495-498`（INT4/INT2 量化权重注册为 buffer）、`torchrec/distributed/quant_state.py:41,151-153`、`torchrec/distributed/types.py:59,1453-1466`（`get_tensor_size_bytes` 按 2/4 折算字节数）、`torchrec/quant/tests/test_tensor_types.py`【源码确认】 |
| `torchrec/types.py` | `CacheMixin`（`clear_cache`）、`CopyMixIn`/`ModuleCopyMixin`/`ModuleNoCopyMixin`（DMP 拷贝行为覆写）、`DataType` 枚举（FP32/FP16/BF16/INT64/INT32/INT8/UINT8/INT4/INT2/NFP8，注释说明"为避免循环 import 放在这里"）`types.py:17-72` | `DataType`：`modules/embedding_configs.py:29`、`distributed/types.py:60`、`distributed/test_utils/table_config.py:23` 等 20+ 处；`CopyMixIn`：`distributed/utils.py:55`、`modules/feature_processor_.py:19`；`ModuleNoCopyMixin`：`quant/embedding_modules.py:76`、`distributed/types.py:60`；`CacheMixin`：`modules/utils.py:21`、`modules/regroup.py:20`【源码确认】 |
| `torchrec/streamable.py` | `Multistreamable`（`record_stream`）与 `Pipelineable`（`to(device, non_blocking)`）两个 ABC，`streamable.py:15-48` | 由 `torch.Tensor`、`(Keyed)JaggedTensor` 实现；`torchrec/__init__.py:28` 重导出；`torchrec/distributed/test_utils/model_input.py:23` 的 `ModelInput(Pipelineable)` 是典型实现【源码确认】 |
| `torchrec/conftest.py` | pytest 配置（仅 OSS `python -m pytest torchrec` 生效，Buck 目标不加载）：当 PyTorch 构建缺失 TorchScript 时，把 `torch.jit.script/trace` 缺失引发的 `AttributeError` 报告为 skipped 而非 failed；**只转换这一种 AttributeError**（`conftest.py:22-39`） | pytest 收集阶段 |
| `torchrec/__init__.py` | 顶层 API 面：`torchrec.distributed`、`torchrec.quant`、`fx.tracer`、`EmbeddingBagConfig/EmbeddingConfig/PoolingType/DataType`、`EmbeddingBagCollection(Interface)/EmbeddingCollection`、`JaggedTensor/KeyedJaggedTensor/KeyedTensor`、`Multistreamable/Pipelineable`；`version` 缺失时静默跳过（`__init__.py:9-35`） | 全仓库 |

---

## 6. utils 与 linter

### 6.1 `utils/memory_snapshot_replay.py`

| 函数 | 位置 | 说明 |
| --- | --- | --- |
| `_step_ends` | `:48-62` | 取 marker 的 END 时间（裁剪到 trace 窗内）；无 marker 时返回空 |
| `recorded_peak_reserved` | `:65-83` | 从 snapshot 的 segments 总量出发倒推 segment 事件，得到**录制作业**的 reserved 峰值（对照基线） |
| `preexisting_blocks` | `:86-116` | 收集"trace 开始前就已存在"的块：被 free 却从未 alloc 的地址，以及 snapshot 时刻仍 active/pending_free 且 trace 内未 alloc 的块，按地址序返回 `(addr, size, stream)` |
| `replay` | `:144-225` | 先按地址序分配 preexisting blocks（放不下计入 `early_ooms`），`reset_peak_memory_stats`/`reset_accumulated_memory_stats`；然后逐事件：alloc → 在对应 stream 上 `torch.empty(size*scale, uint8)`（stream 0/None 用默认流，其余各建一条 CUDA stream），`free_completed` → `live.pop`；遇到 step 边界记录该步 reserved 峰值，可选 `empty_cache()`。`finally` 里清空 live 并 `empty_cache()` |
| `ReplayResult` | `:119-141` | `peak_reserved`、`peak_allocated`（**扣除进程已持有内存** `held_before`，见 `:186,220`）、`recorded_peak_reserved`、`peak_reserved_by_step`、`alloc_retries`、`ooms` |
| `main` | `:228-275` | CLI：`--device/--scale/--marker/--empty-cache-after/--cap-gib/--json`；`--cap-gib` 通过 `set_per_process_memory_fraction` 施加显存上限 |

用途定位：**几秒内评估一种 allocator 配置（`PYTORCH_CUDA_ALLOC_CONF`）对某个作业碎片的处理能力**，而不必重跑训练【源码确认】`memory_snapshot_replay.py:12-16`。分配器配置照常从环境变量读取，模块本身不改 allocator。

### 6.2 `utils/experimental.py`

`experimental(obj, feature=None, since=None)` `experimental.py:20-88`：类 → 包装 `__init__`；函数 → `functools.wraps` 包装；告警通过 `functools.lru_cache(maxsize=1)` 的 `_issue_warning()` **只发一次**，`stacklevel=3`；消息含可选 `[since x.y.z]` 前缀。

【源码确认】全仓库除 `torchrec/utils/tests/test_experimental.py` 外**没有任何生产代码使用 `@experimental`**（grep `@experimental`、`utils.experimental import` 仅命中该测试文件），即该装饰器目前是"有实现、未铺开"状态。

### 6.3 `utils/percentile_logger.py`

`PercentileLogger(metric_name, window_size=1000, log_interval=100)` `percentile_logger.py:17-62`：环形写入 `torch.zeros(window_size)`，每 `log_interval` 次 `add` 用 `torch.quantile` 打 p50/p90/p99/p999 与样本数。唯一使用方是 `torchrec/metrics/cpu_offloaded_metric_module.py:92,486-501`（6 个 logger：update job time / update queue size / compute queue size / compute job time / compute metrics time / all_gather time）【源码确认】。

### 6.4 `utils/emo_logger/`

`DecisionCategory`（CLF/KERNEL/PROPOSER）、`EMODecision`、`EMOSummary`、`EMOLogger`（双检锁单例）、`get_logger()`、`log_emo_decision()` `emo_logger/__init__.py:21-114`。`log()` 既累积到 summary 又按给定 level 打 `[EMO] <category>: <description>`。

【源码确认】仓库内**无任何调用点**；`emo_logger/README.md:25-29` 列出的集成点中只有 `proposers.py` 存在于本仓库（`torchrec/distributed/planner/proposers.py`），`sparsenn_configs.py`、`embedding_stats.py` 在本仓库中不存在。【待验证】这些集成点是否已在内部分支落地。

### 6.5 `linter/module_linter.py`

- 规则（`check_class_definition` `:85-279`）：仅检查继承 `LazyModuleExtensionMixin` 或 `*.Module` 的类，且跳过路径含 `tests` 的文件（`:101-121`）；要求类 docstring 存在、含 `"Example:"`、含 `"Args:"`；`__init__` 除 `self` 外参数数 ≤ `MAX_NUM_ARGS_IN_MODULE_CTOR = 5`（`:16,174-186`）；`__init__`/`forward` 的每个参数名必须出现在 docstring 中，`forward` 还必须有 `"Returns:"`（`:218-276`）。
- 输出：`print_error_message()` `:19-48` 打印一行 JSON（path/line/char/severity/name/description），兼容内部工具；`linter_one_file()` `:296-327` 用 `ast.parse` 遍历顶层 `ClassDef`，`SyntaxError` 时输出带 `bypassChangedLineFiltering` 的告警项。
- CLI：`python -m torchrec.linter.module_linter <files...>`（支持 `@file` 参数文件）`:330-347`。
- 【运行验证】`torchrec/linter/tests/test_module_linter.py` 依赖 `hypothesis`，本机未安装，**未能运行**。

### 6.6 `tools/lint/`

`black_linter.py`（并发调用 black，输出 `LintMessage` JSON）、`usort_linter.py`（用 `usort.config` 的 known_factory + `__strict__`/`__static__` 置顶分类做 import 排序检查）、`pip_init.py`（安装 lint 依赖）、`utils.py`（`LintSeverity`/`LintMessage`/`IS_WINDOWS`/`as_posix`）【源码确认】。

---

## 7. examples 与 benchmarks 概览

### 7.1 examples（12 个示例 + 集成指南）

| 示例 | 入口脚本 | 演示重点 | 运行方式（取自各自 README） |
| --- | --- | --- | --- |
| `dlrm` | 无代码，仅 `README.MD` | 指向官方 DLRM 实现（facebookresearch/dlrm 的 torchrec_dlrm），本目录只给架构说明【源码确认】`examples/dlrm/README.MD:1-10` | — |
| `golden_training` | `train_dlrm.py`、`train_dlrm_data_parallel.py` | 生产级 DLRM 模型并行训练：EBC 分片、`apply_optimizer_in_backward`、`TrainPipelineSparseDist`、QComms 压缩、`EmbeddingShardingPlanner`【源码确认】`examples/golden_training/train_dlrm_data_parallel.py:14-34` | `torchrun --nproc_per_node=2 train_dlrm.py`；`torchx run -s local_cwd dist.ddp -j 1x2 --script train_dlrm.py`（`README.md:453-481`） |
| `sharding` | `sharding.ipynb`、`uvm.ipynb` | Notebook 形式演示分片与 UVM/UVM-caching | 交互式 |
| `retrieval` | `two_tower_train.py`（训练）、`two_tower_retrieval.py`（检索）、`knn_index.py`（FAISS IVFPQ 索引构建） | 双塔训练 + FAISS 候选召回 + 量化推理；`knn_index.get_index()` 返回 GPU/CPU 的 `IndexIVFPQ`【源码确认】`examples/retrieval/knn_index.py:17-40` | `torchrun --nproc_per_node=2 two_tower_train.py --save_dir ./checkpoints`；torchx local_cwd/slurm（`README.md:377-383`） |
| `bert4rec` | `bert4rec_main.py`（+ `models/bert4rec.py`、`dataloader/`、`data/`、`bert4rec_metrics.py`） | 序列推荐：数据并行 Transformer + 模型并行 item embedding；随机 dataloader 或 MovieLens；`--mode dmp`【源码确认】`examples/bert4rec/README.MD:1-10,391` | `torchx run -s local_cwd dist.ddp -j 1x8 --script bert4rec_main.py -- --dataset_name random ... --mode dmp` |
| `prediction` | `predict_using_torchrec.py`（+ `test_predict_using_torchrec.py`） | 用 EBC + KJT 搭 DLRM，随机数据训练、评估并做样例预测 | `python predict_using_torchrec.py`（`README.md:242-254`） |
| `inference_legacy` | `dlrm_packager.py`、`dlrm_predict.py`、`dlrm_predict_single_gpu.py`、`dlrm_client.py` | `torch.package` 打包含 TorchRec 分片的模型（TorchScript 做不到），供 `torch::deploy` 做 GPU 推理；`DLRMPredictFactory` / `DLRMPredictSingleGPUFactory`【源码确认】`examples/inference_legacy/README.md:9-32` | `python dlrm_packager.py --output_path /tmp/model_package.zip` → `python dlrm_client.py` |
| `nvt_dataloader` | `train_torchrec.py`、`nvt_binary_dataloader.py`、`aws_component.py` | NVTabular GPU 预处理 + Parquet + TorchRec 分布式训练（Criteo） | `torchx run -s local_cwd dist.ddp -j 1x8 --script train_torchrec.py -- --binary_path ...`（`README.md:159`） |
| `ray` | `train_torchrec.py`、`compute_world_size.py` | 用 TorchX + Ray scheduler 在 Ray 集群上跑分布式训练 | `torchx run -s ray ...`；本地回退 `torchx run -s local_cwd dist.ddp -j 1x2 --script train_torchrec.py`（`README.md:185-216`） |
| `zch` | `main.py`（+ `sparse_arch.py`、`zero_collision_hash_tutorial.ipynb`） | 托管碰撞哈希：sorted MCH 与 MPZCH（Multi-Probe Zero Collision Hash）的碰撞率与前向耗时对比【源码确认】`examples/zch/Readme.md:1-60` | `python main.py [--use_mpzch] [--batch_size 8 --num_iters 100 ...]` |
| `transfer_learning` | `train_from_pretrained_embedding.py` | 用预训练 embedding 初始化分布式模型；大 embedding 用 `share_memory_()` 跨进程共享 | `python train_from_pretrained_embedding.py` 或 torchx（`README.md:392-395`） |
| `cloud_deployment` | `aws/cloud_component.py`、`azure/cloud_component.py`、`gcp/cloud_component.py`、`quickstart/{train_torchrec_quickstart.py,Dockerfile,kubernetes_job.yaml}` | 三大云的部署模板 + Kubernetes Job 快速开始 | 见各云 README |

另有 `examples/INTEGRATION_GUIDE.md`：把 retrieval（召回）+ golden_training（排序）+ 推理/部署串成完整推荐链路。

### 7.2 benchmarks

| 路径 | 说明 |
| --- | --- |
| `benchmarks/ebc_benchmarks.py` | 三种 `--mode`：`ebc_comparison_dlrm`（默认，EBC vs FusedEBC，DLRM 26 张表，5 张最大表按 128/64/32 倍缩小）、`fused_ebc_uvm`（全尺寸表 + UVM / UVM-caching）、`ebc_comparison_scaling`（num_tables × embedding_dim × num_embeddings 网格）；`--cpu_only` 开关；`get_ebc_comparison()` 返回 (ebc_avg, ebc_std, fused_avg, fused_std, speedup)【源码确认】`benchmarks/ebc_benchmarks.py:60-157,160-237,240-254` |
| `benchmarks/ebc_benchmarks_utils.py` | `get_random_dataset()`（基于 `RandomRecDataset`，默认 pooling factor 64）、`train_one_epoch()`、`train_one_epoch_fused_optimizer()`、`train()`【源码确认】`benchmarks/ebc_benchmarks_utils.py:21-101` |
| `benchmarks/README.md` | 记录方法学与历史结果（V100×8、CUDA 11.7）：EBC→FusedEBC 在 DLRM EMB 上 13×/18×/23× 加速；UVM-caching 0.06 s vs 纯 UVM 0.62 s |
| `benchmarks/cpp/dynamic_embedding/` | `naive_id_transformer_benchmark`、`random_bits_generator_benchmark`、`mixed_lfu_lru_strategy_benchmark`、`mixed_lfu_lru_strategy_evict_benchmark`，由 `add_tde_benchmark()` 链接 `tde_cpp_objs` + google benchmark；需顶层 `-DBUILD_TEST=ON`【源码确认】`benchmarks/cpp/dynamic_embedding/CMakeLists.txt:7-14` |

与 memory_plan 的衔接：`torchrec/distributed/benchmark/base.py:1332-1384` 在 `memory_snapshot=True` 时 `_record_memory_history` 并 `_dump_snapshot` 到 `{output_dir}/memory-{name}-rank{rank}.pickle`（文件名由 `torchrec/distributed/benchmark/utils.py:96-99` 生成）——这正是 `memory_snapshot_replay` / `savings_estimate` 的输入格式【源码确认】。

---

## 8. 与其他模块的交互

```mermaid
flowchart LR
    subgraph 根级抽象
        TT["tensor_types.UInt4/UInt2Tensor"]
        TY["types.DataType / CopyMixIn / CacheMixin"]
        ST["streamable.Pipelineable"]
    end
    subgraph 消费方
        Q["quant/embedding_modules.py"]
        QS["distributed/quant_state.py"]
        DT["distributed/types.py"]
        EC["modules/embedding_configs.py"]
        DU["distributed/utils.py"]
        MI["distributed/test_utils/model_input.py"]
    end
    TT --> Q
    TT --> QS
    TT --> DT
    TY --> EC
    TY --> DT
    TY --> DU
    ST --> MI
    subgraph 工具层
        PL["utils/percentile_logger"]
        EX["utils/experimental"]
        EM["utils/emo_logger"]
        RP["utils/memory_snapshot_replay"]
    end
    PL --> MET["metrics/cpu_offloaded_metric_module.py"]
    subgraph 显存规划
        MP["experimental/memory_plan"]
        SE["tools/savings_estimate"]
    end
    MP --> SE
    RP -.->|"同一 snapshot 格式"| MP
    BM["distributed/benchmark/base.py"] -.->|"dump memory-*.pickle"| RP
    BM -.-> MP
```

要点【源码确认】：
- `memory_plan` **不依赖** torchrec 其他模块（只 import 自身子模块，见 `planner.py:35-44`），反过来仓库内也没有其他模块 import 它——它是独立的离线分析工具。
- `memory_snapshot_replay` 只依赖 `torch`（`memory_snapshot_replay.py:43`），同样独立。
- 根级抽象被 quant / distributed / modules 广泛消费（见第 5 节表格）。
- `contrib/dynamic_embedding` 与 torchrec 主包解耦：它自带 `torchrec_dynamic_embedding` 包，通过 `torch.classes.tde.*` 与 in-tree/contrib 的 C++ 库通信。

---

## 9. 异常处理与边界条件

### memory_plan

| 场景 | 行为 | 位置 |
| --- | --- | --- |
| 训练期内没有大分配 | `ValueError("no allocations in periods ...")` | `planner.py:433-436` |
| 空 trace | `iteration_bounds` 返回 `[]` → `train_ids` 为空 → 同样 `ValueError`；`unplanned_peak` 亦抛 `ValueError` | `read_snapshot.py:58-60`、`planner.py:431-436,549-553` |
| period 被 trace 首尾截断 | period 0 与 `len(bounds)` 不参与学习（`full = range(max(1, train_start), min(train_start+train, len(bounds)))`） | `planner.py:430-431` |
| 张量在 trace 结束后才释放 | 生命周期未知，跳过该样本（不参与 `requested` 统计） | `planner.py:290-291` |
| 位置生命周期未知 | 保持不规划（`NEVER`） | `planner.py:294-295` |
| 生命周期抖动过大 | `max_life_jitter` 超出则不规划（offset = -1） | `planner.py:480-488` |
| 活满一个 period | 不规划（`life < n` 判定） | `planner.py:481` |
| 侧流（非默认 stream）分配 | 不作为候选 | `read_snapshot.py:82-84` |
| 尺寸在容差外 | 计入 `out_of_tolerance` 并记录 trace 下标 | `planner.py:299-313` |
| 阈值落在取整台阶之间 | 学习与 plan 的 `min_size` 都用 `round_size` 比较，保证选到同一批请求 | `read_snapshot.py:51-52,79-87`、`planner.py:495`；测试 `tests/test_planner.py:377-384` |
| `unplanned_peak` 窗口越界 | `ValueError("periods ... are outside the trace's full periods")` | `planner.py:549-553` |
| plan 文件 metadata 覆盖 plan 键 | `ValueError` | `plan_file.py:58-60` |
| plan 文件损坏/列长不等 | `ValueError` | `plan_file.py:85-89` |
| 写 plan 中途失败 | 删除 `.tmp` 后重抛 | `plan_file.py:75-78` |
| `estimate` 参数非法 | `train/score < 1`、marker 数不足、`train_start` 越界均 `ValueError` | `savings_estimate.py:136-157` |

### memory_snapshot_replay

`scale <= 0` → `ValueError`（`:157-158`）；`empty_cache_after` 指向 trace 之外的 step → `ValueError`（`:176-180`）；回放中 OOM **不抛异常**，计入 `num_ooms`（`:204-208`）；preexisting block 放不下计入 `early_ooms`（`:188-192`）；`finally` 保证清空 live 张量并 `empty_cache()`（`:215-217`）；`peak_allocated` 扣除进程先前已持有的内存（`:186,220`）。

### C++ dynamic embedding

`TORCH_CHECK` 覆盖：不支持的 transformer/strategy 类型（`id_transformer_wrapper.cpp:21-22`）、时间倒退（`:36`）、global/cache 列表不等长（`:38`）、chunk 太小导致 `num_ids_per_chunk_ <= 0`（`ps.h:102`）、cache id 不属于任何本地 shard（`ps.cpp:159`）、ids 非连续或非二维（`ps.cpp:166-167`）、IO 配置缺 `://`（`io.cpp:17-19`）、provider 未注册（`io_registry.cpp:65-66`）、`dlopen`/`dlsym` 失败（`io_registry.cpp:28-50`）、`dlclose` 失败（`:60`）；重复注册 provider 仅 `TORCH_WARN`（`:18-21`）。`PS::fetch` 对"PS 中不存在该 ID"的情况按 `reinit` 分支处理（`ps.cpp:49-58`）。

### 其他

`UIntXTensor.__torch_dispatch__` 对未覆盖的 op 抛 `NotImplementedError`（`tensor_types.py:167`），对末维 `slice` 的 `step != 1`（`:139`）与末维 `select`（`:165`）显式拒绝。`conftest.py` 只把"TorchScript 缺失导致的 AttributeError"转成 skip（`conftest.py:32-39`）。

---

## 10. 性能优化与设计取舍

| 取舍 | 说明 | 位置 |
| --- | --- | --- |
| 生命周期以"position"计而非时间 | 使 slot 复用判定与分配顺序直接对应，代价是只有在 period 与模板一一对应时才能学生命周期 | `planner.py:282-287`、`read_snapshot.py:106-122` |
| 环形 first-fit + 时间桶索引 | 生命周期可跨 period 回绕；`width=64` 的桶让每次放置只检查与自身生命周期重叠的片段，避免 O(n²) | `planner.py:120-123,139-159` |
| 两种排序取更小 arena | `CyclicFirstFit` 同时跑 size-first 与 life-first，保留 arena 更小者（贪心，无最优性保证） | `planner.py:102-108` |
| 对齐只在中间段用 SequenceMatcher | 规避"同一尺寸大量重复"时的平方复杂度；测试用 10 万位置验证（`test_extra_request_in_a_long_step_aligns_quickly`） | `planner.py:176-188`、`tests/test_planner.py:235-240` |
| headroom 只给"尺寸变过"的位置 | 稳定尺寸不加余量（除非显式给 `fixed_headroom`），避免 arena 虚胖 | `planner.py:316-327` |
| 释放延迟按尺寸类别池化分位数 | `record_stream` 造成的延迟在同类张量间共享统计，比单位置中位数更稳 | `planner.py:211-223` |
| 估算用 reserved/requested 比缩放 | 承认"requested 峰值 ≠ 实际 reserved"，用作业自身的开销系数近似，避免乐观估计 | `savings_estimate.py:96-110` |
| replay 用 `scale` 缩放 | 让超出本机显存的 trace 也能回放，结果再除回 scale | `memory_snapshot_replay.py:151-156,219-222` |
| replay 在 `free_completed` 而非 `free_requested` 释放 | 复现"其他 stream 仍在用"的真实空闲时机 | `memory_snapshot_replay.py:210-211` |
| 位图 + `ctz` 找空闲 cache id | 均摊 O(1)，比线性扫描空闲列表快 | `bitmap_impl.h:25-42` |
| LFU 用随机位概率计数 | 5 位 `freq_power` + 27 位时间压进一个 `uint32`，避免为每个 ID 存计数器 | `mixed_lfu_lru_strategy.h:62-80,124-132` |
| 淘汰用定长优先队列 | 扫描全部 ID 但只保留 `num_to_evict` 个最该淘汰者，O(n log k) | `mixed_lfu_lru_strategy.h:90-121` |
| PS 分块 push 且单块在途 | 控制峰值内存（`torch::cat(...).cpu()` 的临时张量）与并发 | `ps.cpp:97-131` |
| torch_tpu 包级懒加载（PEP 562） | 避免任一子模块 import 时把 `jax`/`etils`/pybind 扩展等可选依赖全部拉进来，使纯 torch 的 `uneven_all_to_all` 在 OSS 可用 | `torchrec/experimental/torch_tpu/__init__.py:8-20,88-95` |

---

## 11. 可扩展点 / 二次开发入口

1. **换装箱算法**：实现 `Packer.pack(slots, lives, period)` 并注入 `MemoryPlanner(packer=...)`；源码 TODO 明确提到可做 LP/ILP 变体（对齐 sharding planner 的做法）【源码确认】`planner.py:77-91,98-99`；注入行为有测试保证（`tests/test_planner.py:96-122`）。
2. **调学习策略**：`tolerance` / `slot_headroom` / `release_delay_quantile` / `max_life_jitter` / `min_bytes` / `fixed_headroom` / `gate_periods` / `steps_per_period`（`planner.py:372-386,388-407`）。
3. **plan 落盘与复用**：`plan_file.write_plan/read_plan` 的 `metadata` 可携带 fingerprint、period、预期 footprint 等自定义信息（`plan_file.py:16-23,47-78`）。
4. **自定义 PS 后端**：编译一个导出 `IO_type`/`IO_Initialize`/`IO_Finalize`/`IO_Fetch`/`IO_Push` 的 `.so`，用 `torch.ops.tde.register_io(path)` 注册，再以 `"<IO_type>://<cfg>"` 形式传给 `PS`（`io_registry.cpp:26-54`、`io.cpp:13-26`；contrib README 有完整说明）。
5. **新淘汰策略 / ID transformer**：实现 `LXUStrategy`（`lxu_strategy.h:15-39`）或 `IDTransformer`（`id_transformer.h:28-71`）；注意 in-tree 的 `IDTransformerWrapper` 构造目前硬编码只接受 `"naive"`/`"mixed_lru_lfu"`，扩展需同步放宽 `TORCH_CHECK`（`id_transformer_wrapper.cpp:21-22`）。
6. **标记实验性 API**：`@experimental(feature=..., since=...)`（`utils/experimental.py:20-88`）。
7. **新增 lint 规则**：`linter/module_linter.py` 的 `check_class_definition()` 内追加检查，输出统一走 `print_error_message()`。
8. **自定义 sharder 的测试**：`torchrec/distributed/test_utils/emb_sharder.py` 提供 `TestEBCSharder`/`TestECSharder`/`TestMCSharder`/`TestFusedEBCSharder`/`TestEBSharder`/`TestETSharder`/`TestETCSharder` 等模板（`:39-292`）。

---

## 12. 关键源码索引

| 主题 | 位置 |
| --- | --- |
| PMP 目标与模块边界 | `torchrec/experimental/memory_plan/planner.py:10-24` |
| `MemoryPlan` 字段语义 | `torchrec/experimental/memory_plan/planner.py:56-74` |
| `Packer` 抽象 / `CyclicFirstFit` | `torchrec/experimental/memory_plan/planner.py:77-108` |
| 环形 first-fit 装箱 | `torchrec/experimental/memory_plan/planner.py:111-160` |
| 模板对齐（difflib + 容差） | `torchrec/experimental/memory_plan/planner.py:163-208` |
| 释放延迟池化分位数 | `torchrec/experimental/memory_plan/planner.py:211-223` |
| 模板期选取 | `torchrec/experimental/memory_plan/planner.py:236-248` |
| 生命周期/尺寸合并 | `torchrec/experimental/memory_plan/planner.py:261-296` |
| 未匹配字节统计 | `torchrec/experimental/memory_plan/planner.py:299-313` |
| slot 尺寸与 headroom | `torchrec/experimental/memory_plan/planner.py:316-327` |
| `MemoryPlanner` 语义与默认参数 | `torchrec/experimental/memory_plan/planner.py:339-386` |
| `plan()` / `_align()` / `_size_and_pack()` | `torchrec/experimental/memory_plan/planner.py:388-499` |
| `plan_owned()` / `unplanned_peak()` | `torchrec/experimental/memory_plan/planner.py:502-570` |
| step 边界 / 候选 / 生命周期 / 分期 | `torchrec/experimental/memory_plan/read_snapshot.py:55-133` |
| 规整窗口选取 | `torchrec/experimental/memory_plan/read_snapshot.py:136-174` |
| requested / reserved 曲线还原 | `torchrec/experimental/memory_plan/read_snapshot.py:177-237` |
| plan JSON 读写 | `torchrec/experimental/memory_plan/plan_file.py:37-99` |
| 节省量估算 | `torchrec/experimental/memory_plan/tools/savings_estimate.py:61-189` |
| 合成 snapshot 夹具 | `torchrec/experimental/memory_plan/tests/fake_snapshot.py:19-101` |
| planner 单测（含装箱参考实现） | `torchrec/experimental/memory_plan/tests/test_planner.py:52-398` |
| 真实 GPU snapshot 测试 | `torchrec/experimental/memory_plan/tests/test_planner_gpu.py:26-74` |
| 回放器 | `torchrec/utils/memory_snapshot_replay.py:48-275` |
| 回放器单测 | `torchrec/utils/tests/test_memory_snapshot_replay.py:95-210` |
| `@experimental` 装饰器 | `torchrec/utils/experimental.py:20-88` |
| 分位数日志 | `torchrec/utils/percentile_logger.py:17-62` |
| EMO 决策日志 | `torchrec/utils/emo_logger/__init__.py:21-114` |
| docstring lint | `torchrec/linter/module_linter.py:16-347` |
| 亚字节张量子类 | `torchrec/tensor_types.py:18-189` |
| mixin 与 `DataType` | `torchrec/types.py:17-72` |
| `Multistreamable` / `Pipelineable` | `torchrec/streamable.py:15-48` |
| pytest TorchScript 兜底 | `torchrec/conftest.py:22-39` |
| 顶层导出 | `torchrec/__init__.py:9-35` |
| TPU SparseCore 懒加载导出 | `torchrec/experimental/torch_tpu/__init__.py:8-123` |
| pybind/TORCH_LIBRARY 绑定 | `torchrec/csrc/dynamic_embedding/bind.cpp:16-48` |
| ID transformer 包装 | `torchrec/csrc/dynamic_embedding/id_transformer_wrapper.cpp:15-130` |
| PS fetch/evict/同步 | `torchrec/csrc/dynamic_embedding/ps.cpp:14-181` |
| 混合 LFU/LRU | `torchrec/csrc/dynamic_embedding/details/mixed_lfu_lru_strategy.h:41-138` |
| 位图 | `torchrec/csrc/dynamic_embedding/details/bitmap_impl.h:15-56` |
| IO 抽象与插件注册 | `torchrec/csrc/dynamic_embedding/details/io.cpp:13-148`、`io_registry.cpp:15-73` |
| Redis 插件 | `torchrec/csrc/dynamic_embedding/details/redis/redis_io.h:22-108`、`redis/CMakeLists.txt:7-27` |
| C++ 构建 | `CMakeLists.txt:7-43`、`torchrec/csrc/dynamic_embedding/CMakeLists.txt:7-27` |
| contrib 可安装扩展 | `contrib/dynamic_embedding/src/tde/CMakeLists.txt:2-25`、`contrib/dynamic_embedding/setup.py:48-57` |
| 测试脚手架（进程组/端口/ASAN） | `torchrec/test_utils/__init__.py:32-230`、`torchrec/test_utils/gpu.py:17-59` |
| 多进程测试基类 | `torchrec/distributed/test_utils/multi_process.py:67-272`、`process_runner.py:112-388` |
| 可配置测试模型/表/分片 | `torchrec/distributed/test_utils/model_config.py:46-393`、`table_config.py:83-274`、`sharding_config.py:92-673` |
| benchmark 启动器 | `torchrec/distributed/test_utils/benchmark_utils/benchmark_launcher.py:96-370` |
| EBC 基准 | `benchmarks/ebc_benchmarks.py:60-254`、`benchmarks/ebc_benchmarks_utils.py:21-101` |
| benchmark 录制 memory snapshot | `torchrec/distributed/benchmark/base.py:1332-1384`、`torchrec/distributed/benchmark/utils.py:96-99` |

---

## 13. 待验证与未解决问题

1. **运行时服务链路不在本仓库**【待验证】：`planner.py:19-23,60-61` 提到 `MemoryPlanManager`（在 learning 子进程中学习）、`PlannedPool.load_plan`（arena 按 plan 加载）、`learning.MemoryHistorySource`（作业内自行录制）、APF 的 `trainer.memory_snapshot` 插件（存 Manifold）。全仓库 grep 均无这些符号的实现，OSS 侧只能做"学习 + 估算 + 落盘"，**无法验证 plan 在真实 allocator 上的收益**。
2. **savings_estimate 的准确性**【待验证】：docstring 自述 `unplanned_peak` 是 requested 字节、回退部分仍付原生 allocator 的取整与碎片，用作业自身 reserved/requested 比缩放属近似，**要求在 A/B 中用 reserved 内存校准后再用于作业排序**（`savings_estimate.py:16-21`）。
3. **GPU 相关路径未实测**【待验证】：本机无 CUDA，`tests/test_planner_gpu.py` 与 `test_memory_snapshot_replay.py` 的 8 个 `ReplayTest` 用例（`torchrec/utils/tests/test_memory_snapshot_replay.py:139-210`）未运行。
4. **in-tree C++ 扩展的 Python 可用性**【待验证】：`torchrec/csrc` 只产出对象库 `tde_cpp_objs`，仓库内无链接成 Python 可加载 `.so` 的目标，根 `setup.py` 也不编译扩展；`torch.classes.tde.*` 在 OSS 安装中默认不可用。实际可用形态是 `contrib/dynamic_embedding`（`tde_cpp` MODULE + `torchrec_dynamic_embedding` 包）。
5. **contrib 与 in-tree 的演进关系**【待验证】：contrib 版功能更全（`TensorList`、JSON 配置、默认 IO 注册、cacheline/variant transformer、redis v1），in-tree 版更精简且用 C++20。两者的维护/同步策略仓库内无说明。
6. **emo_logger 集成点**【待验证】：`emo_logger/README.md:25-29` 列出的 `sparsenn_configs.py`、`embedding_stats.py` 在本仓库不存在，`proposers.py` 存在但未调用 `log_emo_decision`；仓库内无任何调用点。
7. **`@experimental` 未铺开**【源码确认】：仅测试文件使用，生产代码零调用点，其"首次调用告警一次"语义在真实 API 上的效果未验证。
8. **linter 测试未运行**【待验证】：`torchrec/linter/tests/test_module_linter.py` 依赖 `hypothesis`，本机缺失。
9. **`min_bytes` 阈值与 allocator 行为耦合**【设计推断】：`candidates()` 用 `round_size`（512 字节）比较尺寸，且注释说"与转发分配器比较 `min_size` 的方式一致"（`read_snapshot.py:74-77`）；真实的 arena 侧匹配规则（容差、slot 溢出、生命周期超期）不在本仓库，估算与运行时可能存在偏差。
10. **本次验证的局限**【运行验证】：由于未安装 `fbgemm_gpu`，`import torchrec` 失败，上述 52 + 29 个单测是通过注入 `torchrec` 桩模块（仅设置 `__path__`）后加载子模块运行的，未经过真实的包初始化路径。
