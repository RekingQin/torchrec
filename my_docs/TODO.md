# 待验证清单与后续工作（TODO）

> 本文件汇总全知识库的【待验证】项、已确认的代码缺陷、未覆盖范围与验证计划。
> 各文档自身的详细待验证列表见其末节（本文件只做跨文档汇总与优先级排序）。

---

## 0. 首要限制：分析环境无法运行 TorchRec

【运行验证】在 `/data/ruiqinchen/torchrec` 实际执行：

```
$ python3 -c "import torch; print(torch.__version__)"      → torch 2.9.1+cu128
$ python3 -c "import fbgemm_gpu"                            → ModuleNotFoundError: No module named 'fbgemm_gpu'
$ python3 -c "import torchrec"                              → torchrec/distributed/types.py:32
                                                              ModuleNotFoundError: No module named 'fbgemm_gpu'
```

**影响**：`torchrec/distributed`（规划器、分片、通信、内核、流水线）**全部结论均为静态源码分析**，无任何运行验证。仅以下可独立加载的子模块被实际执行过：

| 已运行验证的范围 | 验证方式 | 详见 |
| --- | --- | --- |
| `torchrec/sparse/jagged_tensor.py`、`jagged_tensor_validator.py` | 独立加载模块文件后执行 | [modules/sparse.md](modules/sparse.md) §12 |
| `torchrec/experimental/memory_plan`（4 个测试模块 52 用例全通过）、`torchrec/utils`（29 用例，8 个因无 CUDA 跳过） | 注入 `torchrec` 命名空间桩后加载子模块 | [modules/experimental-and-utils.md](modules/experimental-and-utils.md) §13 |
| `torchrec/optim`（state_dict 键、稀疏梯度、`CombinedOptimizer` 前缀、Warmup lr、裁剪结果） | 同上（桩注入） | [modules/optim-quant-inference.md](modules/optim-quant-inference.md) |

**解除限制所需**：安装与 `torch 2.9.1+cu128` 通道匹配的 `fbgemm-gpu`（`pip install fbgemm-gpu --index-url https://download.pytorch.org/whl/nightly/cu128` 或对应 release 通道），以及（可选）多卡 GPU 环境。

---

## 1. 高优先级待验证项（按影响排序）

| # | 问题 | 位置 | 为什么重要 | 来源文档 |
| --- | --- | --- | --- | --- |
| 1 | `HybridEvalDMP` docstring 声称构造时调用 `self.eval()`，但 `__init__` 无该调用 | `torchrec/distributed/model_parallel.py:1132`（docstring）vs `:1139-1146` | 推理/评测路径的 train/eval 模式可能与文档承诺不符 | [distributed-dmp.md](modules/distributed-dmp.md) |
| 2 | `DMPCollection._shard_modules_impl` 用 `ctx.sharding_group_size` 填充 `node_group_size` | `torchrec/distributed/model_parallel.py:1563` | 可能影响 2D 并行下 TWRW/GRID 的节点组推导 | [distributed-dmp.md](modules/distributed-dmp.md) |
| 3 | `_populate_updatable_modules` 去重 key 空间不一致（`id(result)` vs `id(module)`） | `torchrec/distributed/model_parallel.py:125-128` vs `:717`、`:746-747` | 可能导致 `write()` 重复写入 | [distributed-dmp.md](modules/distributed-dmp.md) |
| 4 | `DMPCollection` 未透传 `model_tracker_configs` / `skip_data_parallel_grad_sync`，且覆写的 `_shard_modules_impl` 未加 `@_populate_updatable_modules` | `torchrec/distributed/model_parallel.py:1459-1468`、`:1522` | 2D 并行下 model tracker 与 `write()` 能力缺失 | [distributed-dmp.md](modules/distributed-dmp.md) |
| 5 | `KeyedJaggedTensor.to()` 沿用 `_jt_dict` 缓存 | `torchrec/sparse/jagged_tensor.py:3366-3432`（`:3394`、`:3430`） | 先 `to_dict()` 再跨 device 可能读到旧 device 张量 | [sparse.md](modules/sparse.md) |
| 6 | `permute()` / `split()` 产出的 KJT 一律 `inverse_indices=None` | `torchrec/sparse/jagged_tensor.py:3215`、`:3009`、`:3056`、`:3093` | VBE 场景信息丢失风险，需确认调用方是否重挂 | [sparse.md](modules/sparse.md) |
| 7 | `group_tables` 分组键对量化 kernel 的判定只认 `== QUANT`，不含 `QUANT_UVM*` | `torchrec/distributed/embedding_sharding.py:561-567` | 推理混用 UVM 量化 kernel 时分组行为可能不符预期 | [distributed-kernels.md](modules/distributed-kernels.md) |
| 8 | `config.fused_params` 被原地 `pop`/`del`/赋值 | `torchrec/distributed/batched_embedding_kernel.py:344-399`、`:3555-3564`、`:4788-4799` | 同一 config 二次实例化（checkpoint 重建、模块复制）可能缺参数 | [distributed-kernels.md](modules/distributed-kernels.md) |
| 9 | `justknobs_check("torchrec/checkpoint:enable_local_shard_row_slicing")` 在 OSS 的返回值 | `torchrec/distributed/batched_embedding_kernel.py:2370-2372`、`:2430-2432` | 决定同表多 shard 的切分方式，影响 checkpoint 兼容性 | [distributed-kernels.md](modules/distributed-kernels.md) |
| 10 | planner 成本模型的定量准确性（经验系数、GRID_SHARD 偏乐观、`Perf.total` 不含 input_dist） | `torchrec/distributed/planner/constants.py:37-44`、`planner/types.py:84-107`、`:1755-1778` | 直接决定自动分片方案质量 | [distributed-planner.md](modules/distributed-planner.md) |
| 11 | `PlanDebugStats` 被构造并传入 stats，但 `EmbeddingStats.log` 从未读取 | `torchrec/distributed/planner/planners.py:1161-1165`、`planner/stats.py:173` | 可观测性缺口（OSS 侧无 sink） | [distributed-planner.md](modules/distributed-planner.md) |
| 12 | `SKU_AWARE` 存储预留策略类已实现但 OSS provider 抛 `NotImplementedError`；`PlanLoader` 仅抽象接口 | `torchrec/distributed/planner/storage_reservations.py:269-475`、`planner/provider.py:233-236` | OSS 无法使用 SKU 感知预留与 plan 复用 | [distributed-planner.md](modules/distributed-planner.md) |
| 13 | 2D 并行下各分片的 `remap_rank` 实现不一致（TWRW 走 `get_process_group_ranks(pg).index(...)`，其他走 `env.remap_rank`） | `torchrec/distributed/sharding/twrw_sharding.py:520-547` vs `tw_sharding.py:150-156` 等 | 2D 并行正确性 | [distributed-sharding.md](modules/distributed-sharding.md) |
| 14 | `dynamic_sharding` 是否支持 sharding type 变更（代码 TODO 自陈不支持） | `torchrec/distributed/sharding/dynamic_sharding.py:788-822` | 限制在线重分片能力 | [distributed-sharding.md](modules/distributed-sharding.md) |
| 15 | `ShardedObjectPool` 的 `input_dist`/`compute`/`output_dist` 全为 `pass` | `torchrec/distributed/object_pool.py:128-146` | 若被流水线 `_rewrite_model` 选中会静默失效 | [distributed-train-pipeline.md](modules/distributed-train-pipeline.md) |
| 16 | 流水线源码注释中的性能数字（"~1.5-2x"、"~4-5% QPS"、"~780 no-op calls"） | `torchrec/distributed/train_pipeline/train_pipelines.py:2589`、`:1616`、`:1096` | 未经复现，不可作为选型依据 | [distributed-train-pipeline.md](modules/distributed-train-pipeline.md) |
| 17 | memory_plan 的运行时应用链路不在本仓库（`MemoryPlanManager` / `PlannedPool.load_plan` 仅出现在 docstring） | `torchrec/experimental/memory_plan/planner.py:19-23`、`:60-61` | OSS 只能"学习+估算+落盘"，无法验证真实收益 | [experimental-and-utils.md](modules/experimental-and-utils.md) |
| 18 | in-tree C++ dynamic embedding 无 Python 可加载目标，`torch.classes.tde.*` 默认不可用 | `torchrec/csrc/`（仅 `tde_cpp_objs` 对象库）、`setup.py` 不编译扩展 | 需改用 `contrib/dynamic_embedding` | [experimental-and-utils.md](modules/experimental-and-utils.md) |
| 19 | 稀疏梯度与 `GradientClippingOptimizer` 的关系（代码无 sparse 分支） | `torchrec/optim/clipping.py` | 裁剪是否覆盖稀疏参数影响训练正确性 | [optim-quant-inference.md](modules/optim-quant-inference.md) |
| 20 | 量化权重尾 4 列 scale+shift 的字节布局 | `torchrec/quant/embedding_modules.py:281-289`（依赖 FBGEMM `split_embedding_weights_with_scale_bias(mode=2)`） | 本仓库无从核对 | [optim-quant-inference.md](modules/optim-quant-inference.md) |

---

## 2. 已确认的代码缺陷（可直接提 issue / PR）

以下均经实际读取源码复核（【源码确认】）：

| # | 缺陷 | 位置 | 实际行为 |
| --- | --- | --- | --- |
| 1 | 裸 `raise`（无活跃异常） | `torchrec/modules/feature_processor.py:179-181`、`feature_processor_.py:204-206` | 抛 `RuntimeError: No active exception to reraise` |
| 2 | 恒真断言 | `torchrec/modules/mlp.py:179-182` | `assert (ValueError), "..."` 永真，非法 activation 不被拦截 |
| 3 | 断言文案与条件不符 | `torchrec/modules/mc_modules.py:1124` | 条件 `> 0`，文案 "must be > 1" |
| 4 | `dlrm_packager.py` 调用缺参 | `torchrec/inference/dlrm_packager.py:104` 调用 `create_predict_module(world_size=1)`，而 `torchrec/inference/dlrm_predict.py:162` 签名为 `(self, world_size: int, device: str)` | `TypeError`，README 中的打包命令当前无法执行 |
| 5 | CMake 硬编码个人绝对路径 | `torchrec/inference/CMakeLists.txt:11`（`/home/paulzhan/grpc/...`）与 `:15`（`/home/paulzhan/torchrec/...`） | 开箱不可构建 |
| 6 | `server.cpp` 自检 dtype 与真实路径不一致 | `torchrec/inference/server.cpp:161-166`（`kLong`）vs `:81-88`（`kInt32`） | 启动自检不能覆盖真实请求 |
| 7 | 未分片 EBC 静默降精度 | `torchrec/modules/embedding_modules.py:223-227` | BF16/INT8/INT4 一律降为 fp16，与 sharded 语义不一致（是否有意【待验证】） |
| 8 | EC 的 `reset_parameters()` 从不在 `__init__` 调用 | `torchrec/modules/embedding_modules.py:575`（定义）vs `:254`（EBC 在 `__init__` 调用） | EBC/EC 初始化行为不一致（是否有意【待验证】） |
| 9 | ITEP 加载 Meta 内部库失败被吞 | `torchrec/modules/itep_modules.py:69-73` | OSS 下功能静默不可用 |
| 10 | `meta_to_cpu_placement` 丢弃权重 | `torchrec/quant/utils.py:72-116` | 不传 `table_name_to_quantized_weights`，触发重新初始化 |
| 11 | 死代码 | `torchrec/optim/clipping.py:21`（`log_grad_norm`）、`:657-671`（`_dedup_to_base_tensors`）、`torchrec/inference/client.py:65` 与 `:120`（两个 `if __name__ == "__main__":` 块） | 全仓无调用方 / 重复块 |
| 12 | 未接入生产路径的模块 | `torchrec/distributed/train_pipeline/online_fqn_ranker.py`、`delayed_backward.py`、`torchrec/distributed/train_pipeline/types.py:101`（`PipelinePhase`） | 仅测试或完全无引用 |

---

## 2.1 第二批文档复核确认的缺陷与风险

以下条目由工作流/专题文档发现，并经本次独立复核（【源码确认】）：

| # | 问题 | 位置 | 说明 |
| --- | --- | --- | --- |
| 13 | 数据集死代码：`_load_data_for_rank` 从未被调用 | `torchrec/datasets/criteo.py:858`（`__init__` 在 `:790` 调的是 `_shuffle_and_load_data_for_rank`） | docstring 声称"每 rank 只读自己那份"，实际是全量加载 + 交错 |
| 14 | 恒真表达式 | `torchrec/datasets/random.py:214` | `num_batches if not None else sys.maxsize` 恒取 `num_batches` |
| 15 | 通信算子疑似死代码 | `torchrec/distributed/comm_ops.py:1732-1760`（`_recat_seq_embedding`）、`:2831-2944`（`All2Allv_Req/_Wait`） | 全仓无调用方；后者 codec 调用签名与其他路径不一致 |
| 16 | 序列反向 `record_stream` 默认关闭 | `torchrec/distributed/comm_ops.py:2638-2646` | 注释明确：不开启时 allocator 可能复用集合通信仍在使用的内存 |
| 17 | `get_local_size` 的默认值与退化 | `torchrec/distributed/comm.py:148-157` | 默认取 8；无法从环境解析时 `warning` 后退化为 `world_size`，会改变 TWRW/GRID 分组 |
| 18 | EMS（权重 stashing）未进入 planner 预算 | `torchrec/distributed/planner/types.py:1357-1359` docstring 声称已反映，但 `planner/shard_estimators.py`、`planner/storage_reservations.py` 中**无任何 `stash` 引用** | 规划出的显存预算可能高估 |
| 19 | `CACHELINE_BUCKETS` 已实现但未被 `group_tables` 使用 | `torchrec/distributed/embedding_dim_bucketer.py:28`、`:127-147` | 仅在 docstring 中被推荐 |
| 20 | 流水线 lookup 旧路径存在已知 race | `torchrec/distributed/train_pipeline/utils.py:376-382`（docstring 自述）、修复版 `:397-450`、killswitch `:460-462` | 旧路径不保证 lookup 与其输入的 stream 顺序；开源默认值【待验证】 |
| 21 | `fill_pipeline` 的 `_execute_all_batches` 自述不工作 | `torchrec/distributed/train_pipeline/train_pipelines.py:1058-1061` | 源码 TODO 明确说明会在 dataloader 耗尽时抛异常 |
| 22 | 指标注册缺口 | `torchrec/metrics/metric_module.py:238-279`（`REC_METRICS_MAPPING`） | `RecMetricEnum.LOG_LOSS` / `SERVING_AE_LOSS` 无映射；`GAUCMetric`（`gauc.py:262`）未注册 |
| 23 | metrics README 与实现不符 | `torchrec/metrics/README.md:6` vs `torchrec/metrics/rec_metric.py:539` | README 称继承 TorchMetrics，实际 `class RecMetric(nn.Module, abc.ABC)` |
| 24 | trace 标注语义可疑 | `torchrec/distributed/embedding_sharding.py:936-941` | `KJTListSplitsAwaitable` 用 `OUTPUT_DIST_WAIT` 标注 input dist 的 splits wait；默认路径不产生 `tensors_dist` 标注 |
| 25 | 懒初始化隐含契约 | `torchrec/distributed/embeddingbag.py:2043-2052` | 绕过 `_has_uninitialized_input_dist` 的调用方必须自行补调 `_init_mean_pooling_callback` / `_create_inverse_indices_permute_indices`，否则 mean pooling 可能静默错误 |
| 26 | 编译期跳过集合通信校验 | `torchrec/distributed/dist_data.py:800-808`、`:134-135` | `torch.compile` 下 collective tag 校验与 `_check_pg_for_nccl_error` 被跳过 |
| 27 | 示例中的量化调用可能不生效 | `examples/retrieval/two_tower_train.py:228` | `quantize_inference_model` 只登记未分片 EBC/EC，对 DMP 包装后的模型可能为空操作 |
| 28 | 安装验证脚本的 step 顺序异常 | `test_installation.py:135-137` | 顺序为 `backward()` → `zero_grad()` → `step()`，与常规 `zero_grad()` → `backward()` → `step()` 不同（对融合优化器无影响，但会误导读者）【待验证】是否有意的示例写法 |
| 29 | 流水线硬假设"每个 embedding 模块每次 forward 只调用一次" | `torchrec/distributed/train_pipeline/runtime_forwards.py:112-127` | 共享同一 EBC 实例会在第二次调用时抛 `AssertionError`（注释引用 PR #3294） |
| 30 | 仓库无独立 checkpoint 模块 | `torchrec/distributed/benchmark/benchmark_model_lifecycle.py:236-249`（唯一真实用例） | 分片 state_dict 交给 PyTorch DCP；两个示例脚本均不做 checkpoint |

---


## 3. 分析过程中被纠正的输入假设（防止错误传播）

| 错误假设 | 实际情况 |
| --- | --- |
| `EnumeratedShardingOption` 存在 | 不存在；枚举产物即普通 `ShardingOption`（`planner/types.py`） |
| `create_embedding_sharding_info` / `GroupedEmbeddingShardingInfo` 存在 | 不存在；对应 `EmbeddingShardingInfo`（`embedding_sharding.py:1332-1337`）与 `create_sharding_infos_by_sharding_device_group`（`embeddingbag.py:269-424`） |
| `EmbeddingBagCollectionInterface` 含 `shardings()` | 不含；只有 `forward` / `embedding_bag_configs()` / `is_weighted()`（`embedding_modules.py:84-104`），`shardings` 在 `ModuleShardingMixIn`（`embedding_types.py:438-445`） |
| `tensor_pool` / `keyed_jagged_tensor_pool` / `object_pool` 是显存复用池 | 不是；它们是分片的对象/KJT/张量池模块（`ShardedObjectPool`，`object_pool.py:25-150`），有独立 `rw_*_pool_sharding` 实现 |
| KJT 有 `_lengths_offset_cumsum` 字段 | 不存在；对应 `_lengths_offset_per_key`（`jagged_tensor.py:2131-2144`） |
| 梯度裁剪对稀疏梯度"按 key 裁剪" | 代码无 sparse 分支；稀疏参数由融合优化器在反向内消费（【设计推断】） |
| `optimizers.py` 的 SGD/Adam/Adagrad 等实现优化算法 | 均为 `step()` 抛 `NotImplementedError` 的类型标识占位符，真实计算在 FBGEMM TBE |

---

## 4. 未覆盖范围

| 范围 | 说明 |
| --- | --- |
| `torchrec/distributed/maglev/` | 独立子系统，未纳入模块文档（仅在规模统计中出现） |
| `torchrec/experimental/torch_tpu/`（含 pallas） | 近期提交活跃区（近 80 次提交中占 22 次），未做深入分析 |
| `torchrec/distributed/triton_tbe/cute_tbe.py`（195KB） | 仅在 kernel 文档中概述定位，未逐算子分析 |
| `torchrec/distributed/mc_*`、`pec_*`、`itep_*`、`hash_mc_*` | 仅做定位与入口类说明，未深入实现 |
| `contrib/dynamic_embedding/` | 仅说明与 in-tree 版差异，未逐文件分析 |
| `torchrec/distributed/benchmark/` | 仅提及用途，未分析基准实现 |
| 内部（fbcode）路径 | `torchrec.fb.*`、justknobs、内部 plan loader / memory plan 运行时服务等无法在 OSS 验证 |
| 定量性能数据 | 无实测：通信量、显存占用、kernel 吞吐、规划耗时均未测量 |

---

## 5. 后续验证计划（建议执行顺序）

1. **环境就绪**：安装匹配通道的 `fbgemm-gpu`，确认 `import torchrec` 成功；单卡跑 `python test_installation.py --cpu_only` 或 README 中的 torchx 命令。
2. **最小闭环验证**：用 `test_installation.py` 走通 DMP + DLRM + KJT 的完整 step，把 `workflows/` 中的关键调用链标注升级为【运行验证】。
3. **分片路径验证**：单机构 2–4 卡跑 `torchrec/distributed/tests/` 中各 sharding type 的测试，核对 `modules/distributed-sharding.md` 的通信描述。
4. **规划器验证**：跑 `torchrec/distributed/planner/tests/`，用真实 step time 校准 `shard_estimators.py` 成本模型。
5. **流水线验证**：跑 `torchrec/distributed/train_pipeline/tests/`（22 个文件），并用 profiler + `EmbeddingEvent` 核对 stream/event 时序。
6. **显存与内核验证**：跑 `benchmarks/ebc_benchmarks.py`；用 `torch.cuda.memory._snapshot()` + `torchrec/utils/memory_snapshot_replay.py` + `experimental/memory_plan` 验证显存收益。
7. **推理验证**：修复 `dlrm_packager.py` 与 `inference/CMakeLists.txt` 的已知缺陷后，验证量化→打包→`server.cpp` 链路。

---

## 6. 文档质量检查记录

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 源码引用有效性 | 脚本提取全部 `文件:行号` 引用，校验"文件存在 + 行号未越界" | 已对全部已交付文档执行；未发现越界引用 |
| 文档间相对链接 | 脚本校验 Markdown 相对链接目标是否存在 | 已执行；仅在对应文档尚未生成时出现临时断链，交付后复检 |
| 关键断言抽查 | 人工复核代表性断言（分组键 12 元组、`object_pool` 的 `pass` 实现、`HybridEvalDMP` docstring、`group_tables`、`dlrm_packager` 调用、模块缺陷等） | 抽查项全部与源码一致 |
| 事实/推断标注 | 每篇文档使用四类标签 | 已覆盖 |
