# torchrec.models / datasets / metrics —— 模型、数据与指标

> 代码基线：`/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 本文所有结论均来自实际读取源码；行号格式为 `路径:起-止`。
> 标签约定：【源码确认】= 直接读到的代码事实；【运行验证】= 实际跑过；【设计推断】= 基于代码的合理推断；【待验证】= 需要运行或上游信息才能确认。
> **运行验证说明**：本机环境缺少 `fbgemm_gpu` 与 `torchmetrics`（`import torchrec` 在 `torchrec/distributed/types.py:32` 即失败），因此本文**没有**任何【运行验证】结论，全部为静态源码分析。

---

## 1. 三个模块的定位与设计目标

这三个模块构成 TorchRec 的"上层应用面"：模型定义、数据供给、指标观测。它们共同的特点是**只依赖 `torchrec.modules` / `torchrec.sparse` 的原语，不感知分布式分片细节**。

| 模块 | 定位 | 关键抽象 |
| --- | --- | --- |
| `torchrec/models/` | 端到端推荐模型参考实现（"教科书 + 基准"） | `DLRM` 四段式 arch（`SparseArch` / `DenseArch` / `InteractionArch` / `OverArch`） |
| `torchrec/datasets/` | 数据读取与预处理流水线 | `Batch`（`Pipelineable`）、`IterDataPipe` 链、`InMemoryBinaryCriteoIterDataPipe` |
| `torchrec/metrics/` | 分布式训练指标框架 | `RecMetric` + `RecMetricComputation` + `RecMetricModule` 三层 |

【源码确认】三个模块之间的耦合点非常少：

- `models` 依赖 `datasets`：**只有** `torchrec/models/dlrm.py:14` 一处 `from torchrec.datasets.utils import Batch`，用于 `DLRMTrain.forward(batch: Batch)`（`torchrec/models/dlrm.py:940-953`）。
- `datasets` 依赖 `models`：**无**（`torchrec/datasets/*.py` 中没有任何 `torchrec.models` 导入）。
- `metrics` 依赖前两者：**无**。`metrics` 只依赖 `torchrec.distributed.{logging_handlers, collective_utils, logging_utils, types}` 与 `torchrec.pt2.utils`（`torchrec/metrics/rec_metric.py:46-75`）。

【设计推断】这种"单向依赖 + 薄胶水"的布局说明：模型与数据集是被当作**可替换的示例**，而 metrics 是**平台级基础设施**——它必须能在不引入模型/数据依赖的前提下被 trainer 装配（`torchrec/distributed/benchmark/benchmark_train_pipeline.py:73` 即直接导入 `RecMetricModule`）。

`torchrec/models/__init__.py:29` 只导出 `deepfm` 与 `dlrm` 两个子模块；`torchrec/metrics/__init__.py` 是**空文件（0 字节）**【源码确认】，所有指标必须走显式路径导入（如 `from torchrec.metrics.ne import NEMetric`）。

---

## 2. 目录与文件组织

### 2.1 `torchrec/models/`

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `torchrec/models/dlrm.py` | 985 | `SparseArch`/`DenseArch`/`InteractionArch`/`InteractionDCNArch`/`InteractionProjectionArch`/`OverArch`，`DLRM`/`DLRM_Projection`/`DLRM_DCN`/`DLRMTrain`/`DLRMWrapper`，`choose()` |
| `torchrec/models/deepfm.py` | 385 | `SimpleDeepFMNN` 及同构四段 arch，`SimpleDeepFMNNWrapper` |
| `torchrec/models/cuda_graph_utils.py` | 113 | 未分片 DLRM 构造、合成 batch 生成、CUDA Graph replay 下的输出收集 |
| `torchrec/models/cuda_graph_benchmark.py` | 271 | 单卡 CUDA Graph 前后性能/数值一致性 benchmark 脚本 |
| `torchrec/models/experimental/transformerdlrm.py` | 190 | `InteractionTransformerArch` + `DLRM_Transformer`（benchmark 用途） |
| `torchrec/models/__init__.py` | 29 | 仅 `from torchrec.models import deepfm, dlrm` |
| `torchrec/models/tests/` | 3 个测试 | `test_dlrm.py` / `test_deepfm.py` / `test_cuda_graph.py` |

【源码确认】任务书中提到的 `torchrec/models/masknet.py`、`torchrec/models/random.py` 在本仓库**不存在**；`random.py` 实际位于 `torchrec/datasets/random.py`。`DLRMV2` 也不在 `torchrec/models/` 下，而在 `torchrec/distributed/benchmark/benchmark_zch/models/models/dlrmv2.py:25-59`（它 wrap 的仍是 `torchrec.models.dlrm.DLRM` + `DLRMTrain`）。详见 §12。

### 2.2 `torchrec/datasets/`

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `torchrec/datasets/criteo.py` | 1050 | TSV 流式 datapipe（`CriteoIterDataPipe`）、`BinaryCriteoUtils`（npy 预处理/切分/连续化/洗牌）、`InMemoryBinaryCriteoIterDataPipe` |
| `torchrec/datasets/utils.py` | 350 | `Batch`、train/val 切分、`Limit`、`ReadLinesFromCSV`、`LoadFiles`、`ParallelReadConcat` |
| `torchrec/datasets/random.py` | 220 | `RandomRecDataset` / `_RandomRecBatch`，随机合成 `Batch` |
| `torchrec/datasets/movielens.py` | 135 | `movielens_20m` / `movielens_25m`，ratings+movies join |
| `torchrec/datasets/scripts/npy_preproc_criteo.py` | 93 | TSV → 三个 npy（dense/sparse/labels） |
| `torchrec/datasets/scripts/contiguous_preproc_criteo.py` | 83 | sparse npy → 连续 ID npy（含频次阈值） |
| `torchrec/datasets/scripts/shuffle_preproc_criteo.py` | 109 | 多进程统计行数 + 全量洗牌重切 |
| `torchrec/datasets/scripts/nvt/*` | 555 | NVTabular GPU 预处理链（tsv→parquet→transform→binary→按特征拆分） |
| `torchrec/datasets/test_utils/criteo_test_utils.py` | 154 | `CriteoTest`：生成 mock TSV / npy 与样本校验 |
| `torchrec/datasets/tests/` | 4 个测试 | `test_criteo.py` / `test_movielens.py` / `test_random.py` / `test_utils.py` |

### 2.3 `torchrec/metrics/`（57 个 `.py`，约 17k 行）

| 分组 | 文件（行数） |
| --- | --- |
| 核心抽象 | `rec_metric.py`(1336)、`metric_module.py`(1288)、`metrics_config.py`(322)、`metrics_namespace.py`(233)、`model_utils.py`(195) |
| 点估计/比率类 | `ne.py`(228)、`ne_positive.py`(187)、`unweighted_ne.py`(203)、`cali_free_ne.py`(229)、`calibration.py`(114)、`ctr.py`(110)、`mae.py`(119)、`mse.py`(208)、`nmse.py`(165)、`average.py`(141)、`weighted_avg.py`(92)、`scalar.py`、`sum_weights.py`、`num_positive_samples.py`、`num_missing_labels.py`、`weighted_sum_predictions.py`、`tensor_weighted_avg.py`(215) |
| 排序/曲线类 | `auc.py`(424)、`auprc.py`(551)、`rauc.py`(463)、`xauc.py`(254)、`gauc.py`(265)、`ndcg.py`(488)、`session_pairwise_auc.py`(416) |
| 阈值/分类类 | `accuracy.py`、`precision.py`(144)、`recall.py`(144)、`multiclass_recall.py`(175)、`multi_label_precision.py`(245)、`hindsight_target_pr.py`(240) |
| session 类 | `precision_session.py`(257)、`recall_session.py`(296) |
| 校准/服务类 | `calibration_with_recalibration.py`、`ne_with_recalibration.py`、`segmented_ne.py`(788)、`serving_ne.py`(161)、`serving_calibration.py`、`output.py` |
| 系统/吞吐类 | `throughput.py`(376)、`tower_qps.py`(398) |
| CPU 卸载（ZORM） | `cpu_offloaded_metric_module.py`(1506)、`cpu_offloaded_metric_process.py`(1077)、`cpu_offloaded_metric_worker.py`(676)、`cpu_offloaded_metric_ipc.py`(243)、`cpu_comms_metric_module.py`(156)、`metric_state_snapshot.py`(125)、`metric_job_types.py`(106)、`deferrable_metrics.py`(305)、`noop_metric_module.py`(90) |
| 文档/测试 | `README.md`(207)、`tests/`(55 个测试)、`test_utils/__init__.py`(752) |

【源码确认】任务书列出的 `cali.py` / `serving_cali.py` / `num_positive.py` / `f1.py` / `hamming.py` 在本仓库**不存在**；对应实现分别是 `calibration.py`、`serving_calibration.py`、`num_positive_samples.py`，而 F1 / Hamming 没有实现。

---

## 3. models：DLRM 如何基于 TorchRec 原语组装

### 3.1 四段式 arch 与张量形状

DLRM 全文使用统一记号（`torchrec/models/dlrm.py:456-459`）：`F` = sparse 特征数，`D` = embedding 维度，`B` = batch size。

```
dense (B, num_dense) ──► DenseArch(MLP) ──► (B, D) ─┐
                                                     ├─► InteractionArch ──► (B, D+F+C(F,2)) ──► OverArch ──► (B, 1)
sparse KJT ──► SparseArch(EBC) ──► (B, F, D) ───────┘
```

**`SparseArch`（`torchrec/models/dlrm.py:38-113`）**【源码确认】

- 构造时从 `EmbeddingBagCollection.embedding_bag_configs()` 取**第 0 张表**的 `embedding_dim` 作为全局 `D`（`:79-81`），并把**所有表的所有 feature_names 展平**成 `self._sparse_feature_names`（`:82-86`），`F = len(...)`（`:88`）。
- `forward`（`:90-109`）：`KeyedJaggedTensor → EmbeddingBagCollection → KeyedTensor`，`to_dict()` 后**按 `sparse_feature_names` 顺序**取出每特征 `(B, D)`，`torch.cat(dim=1)` 后 `reshape(-1, F, D)`。
- 关键点：这里是**唯一**让"多表 / 多特征共享同一表"语义生效的地方——`feature_names` 的顺序决定了拼接顺序，也决定了后续 pairwise 交互的配对顺序。

**`DenseArch`（`:116-152`）**：薄封装 `MLP(in_features, layer_sizes, bias=True, activation="relu")`（`:140-142`），把 dense 特征投影到与 embedding **同维**的空间。

**`InteractionArch`（`:155-222`）**【源码确认】

- 构造时注册一个 `persistent=False` 的 buffer `triu_indices = torch.triu_indices(F+1, F+1, offset=1)`（`:189-193`），即上三角（不含对角）的 `(F+1)·F/2` 个索引。
- `forward`（`:195-222`）：`combined = cat([dense.unsqueeze(1), sparse], dim=1)` 得到 `(B, F+1, D)`，一次 `torch.bmm(combined, combinedᵀ)` 得到 `(B, F+1, F+1)` 的 Gram 矩阵，再用 `triu_indices` 索引出 `F + C(F,2)` 个交互值（`:216-220`），最后与 `dense_features` 拼接（`:222`）。
- 边界：`F <= 0` 时直接返回 `dense_features`（`:206-207`）。
- 【设计推断】这里刻意用"Gram 矩阵 + 上三角索引"而非 Python 双重循环，一次 bmm 覆盖 dense-sparse 与 sparse-sparse 两类交互；`triu_indices` 作为 buffer 避免了每 step 重建索引。

**`OverArch`（`:394-439`）**：`MLP(in_features, layer_sizes[:-1])` + 末尾裸 `nn.Linear(layer_sizes[-2], layer_sizes[-1])`（`:420-429`）——**最后一层不加激活**，因为输出是 logits。`len(layer_sizes) <= 1` 时抛 `ValueError`（`:418-419`）。

### 3.2 `DLRM` 组装与约束校验

`DLRM.__init__`（`torchrec/models/dlrm.py:520-571`）【源码确认】：

1. 断言至少一张 embedding 表（`:532-534`）；
2. 断言**所有表 embedding_dim 相同**（`:535-540`）；
3. 校验 `dense_arch_layer_sizes[-1] == embedding_dim`，不等则 `ValueError`（`:544-548`）——这是 `InteractionArch` 能做 dot product 的前提；
4. `over_in_features = D + C(F,2) + F`（`:563-565`），与 `InteractionArch` 的输出宽度严格对应；
5. `num_sparse_features` 来自 `len(self.sparse_arch.sparse_feature_names)`（`:551`），即**特征数而非表数**。

`forward`（`:611-630`）就是四段串联，无任何分支逻辑。

### 3.3 三个变体：只替换 `inter_arch` + `over_arch`

`DLRM_Projection`（`:633-777`）与 `DLRM_DCN`（`:780-899`）都**先 `super().__init__()` 建好 sparse/dense arch，再覆盖 `inter_arch` 与 `over_arch`**——`sparse_arch` / `dense_arch` 完全复用【源码确认】。

| 变体 | inter_arch | over_in_features | 关键约束 |
| --- | --- | --- | --- |
| `DLRM` | `InteractionArch`（`:559-561`） | `D + C(F,2) + F`（`:563-565`） | dense 末层 == D |
| `DLRM_Projection` | `InteractionProjectionArch`（`:765-769`） | `D + F1·F2`（`:771`） | 两个分支末层必须是 D 的倍数，否则 `ValueError`（`:734-740`、`:749-755`） |
| `DLRM_DCN` | `InteractionDCNArch` + `LowRankCrossNet`（`:881-891`） | `(F+1)·D`（`:893`） | `dcn_num_layers` / `dcn_low_rank_dim` |

`InteractionProjectionArch`（`:293-391`）把 `(B, F+1, D)` 展平成 `(B, (F+1)·D)` 后分别过两个 MLP，再 reshape 成 `(B, F1, D)` 与 `(B, D, F2)` 做 bmm（`:377-389`），得到 `F1·F2` 个交互。`InteractionDCNArch`（`:225-290`）则把展平向量直接喂给 `LowRankCrossNet`（`:290`），输入输出同宽。

【设计推断】"构造完再覆盖"是这三个类共用的手法，好处是 `compile_dense_path()` 等基类方法在子类实例上依然有效——源码注释明确点了这一点（`:593-595`）。

### 3.4 `compile_dense_path()`：CUDA Graph 只包 dense 路径

`torchrec/models/dlrm.py:573-609`【源码确认】：

- 用 `torch.compile(mode="reduce-overhead")` 分别包 `dense_arch` / `inter_arch` / `over_arch`（`:604-608`）；
- **故意不包 `sparse_arch`**，理由写在 `:584-586`：EBC 对 KJT 的 lookup 形状逐 batch 变化，与 CUDA Graph capture 不兼容；
- 幂等：`self._cuda_graph_enabled` 置位后再次调用直接 return（`:601-602`）；
- 调用契约写在 docstring `:588-595`：需在模型已搬到 CUDA 之后调用一次，并由调用方的 `enable_cuda_graph` 开关门控。

配套的 `torchrec/models/cuda_graph_utils.py` 给出 replay 协议：`collect_outputs()`（`:96-113`）在每次 forward 前调 `torch.compiler.cudagraph_mark_step_begin()`，并对输出 `.detach().clone()`——因为 `reduce-overhead` 会 replay 到**静态 buffer**，不 clone 会被后续 replay 覆盖（`:101-105`）。

### 3.5 训练/评测 wrapper

- `DLRMTrain`（`:902-953`）：包一层 `nn.BCEWithLogitsLoss()`（`:938`），`forward(batch: Batch)` 返回 `(loss, (loss.detach(), logits.detach(), labels.detach()))`（`:949-953`）。这个三元组是 `TrainPipelineSparseDist` 等 pipeline 的标准输出约定。
- `DLRMWrapper`（`:956-985`）：接受 `ModelInput` 而非 `Batch`，`self.training` 时返回 `(loss, pred)`，否则只返回 `pred`（`:977-985`）。它被 `torchrec/distributed/test_utils/model_config.py:229-234` 用于分片测试。
- `SimpleDeepFMNNWrapper`（`torchrec/models/deepfm.py:356-385`）是同构设计。

### 3.6 DeepFM：同构四段，不同交互

`torchrec/models/deepfm.py`【源码确认】：

- `SparseArch`（`:20-69`）**直接返回 `KeyedTensor`**，不做 `(B,F,D)` reshape——因为 FM 需要的是"每特征一个向量"的列表语义。
- `DenseArch`（`:72-118`）是手写 `Linear→ReLU→Linear→ReLU`（`:103-108`），末层输出 `embedding_dim`。
- `FMInteractionArch`（`:121-191`）把 `dense_features` 与各 sparse 特征拼成 `tensor_list`，同时喂给 `DeepFM`（deep 分支，`:188`）与 `FactorizationMachine`（`:189`），输出 `cat([dense, deep_interaction, fm_interaction])`（`:191`），宽度 `D + DI + 1`。
- `OverArch`（`:194-223`）是 `Linear(in, 1) + Sigmoid`——**注意这里输出的是概率而非 logits**（`:210-213`），与 DLRM 不同。
- `SimpleDeepFMNN`（`:226-353`）在构造时逐表逐特征累加 `fm_in_features`（`:314-318`），同样断言所有表同维（`:302-307`）。

### 3.7 实验性：Transformer 交互层

`torchrec/models/experimental/transformerdlrm.py`：`InteractionTransformerArch`（`:18-91`）把 `(B, F+1, D)` 当作序列喂给 `nn.TransformerEncoder`（`:64-70`、`:89`），展平后返回 `(B, (F+1)·D)`（`:90-91`）；`DLRM_Transformer`（`:94-190`）同样只覆盖 `inter_arch` / `over_arch`（`:179-190`）。docstring 明确写了"**仅供 benchmark，不追求收敛指标**"（`:24-25`）。

### 3.8 作为端到端示例的意义

【设计推断】`models/` 的价值不在模型本身（DLRM/DeepFM 都是公开论文复现），而在于：

1. 它是 `EmbeddingBagCollection` + `MLP` + `KeyedJaggedTensor` 的**最小可运行组合**，是分片/训练/推理各模块的共同测试对象——`torchrec/distributed/tests/test_emb_anomaly.py:27`、`torchrec/experimental/torch_tpu/benchmarks/train_dlrm_mlperf_tpu.py:73`、`torchrec/inference/dlrm_predict.py:33` 全部复用它；
2. `DLRMTrain` + `Batch` 的组合演示了 TorchRec 训练 pipeline 期望的 I/O 契约；
3. `compile_dense_path()` 演示了"稀疏路径保持 eager、稠密路径可 capture"这一 CUDA Graph 落地范式。

---

## 4. datasets：数据加载与预处理流水线

### 4.1 `Batch`：跨设备的数据载体

`torchrec/datasets/utils.py:38-66`【源码确认】：

```python
@dataclass
class Batch(Pipelineable):
    dense_features: torch.Tensor
    sparse_features: KeyedJaggedTensor
    labels: torch.Tensor
```

实现 `Pipelineable` 的三个方法：`to(device, non_blocking)`（`:44-53`）、`record_stream(stream)`（`:55-59`）、`pin_memory()`（`:61-66`）。三者都是逐字段转发，`sparse_features` 走 KJT 自己的实现。`Pipelineable` 来自 `torchrec/streamable.py`（`:30` 导入），是 train pipeline 做 H2D 拷贝与 stream 同步的接口。

### 4.2 TSV 流式路径（`CriteoIterDataPipe`）

`torchrec/datasets/criteo.py:89-139`【源码确认】：

```
paths ──► LoadFiles(mode="r") ──► ReadLinesFromCSV(delimiter="\t") ──► dp.iter.Mapper(row_mapper) ──► dict
```

- **多 worker 分片在 `__iter__` 内完成**（`:127-134`）：`paths` 按 `idx % num_workers == worker_id` 过滤，即**按文件粒度**分给 worker，而不是按行。
- `row_mapper` 默认是 `_default_row_mapper`（`:81-86`）：`DEFAULT_COLUMN_NAMES`（`:67-71`）与 `COLUMN_TYPE_CASTERS`（`:74-78`）**同时 `reversed()`**，再对 `reversed(example)` 配对——等价于按原始列序映射，但避免了构造反向索引。
- 列定义：1 label + 13 int + 26 cat（`:61-66`）；`TOTAL_TRAINING_SAMPLES = 4195197692`（day 0-22，day 23 留作 val/test，`:72`）。
- `criteo_terabyte`（`:142-167`）与 `criteo_kaggle`（`:170-194`）只是 `CriteoIterDataPipe` 的薄封装，后者固定单文件。
- **这条路径产出的是 `Dict[str, int|str]`，不构造 KJT**。要变成 `Batch` 需要调用方自己接 `dp.iter.Batcher` + `dp.iter.Collator`（docstring `:110-112`）或自定义 collate。

### 4.3 二进制（npy）路径：`BinaryCriteoUtils`

| 静态方法 | 位置 | 作用 |
| --- | --- | --- |
| `tsv_to_npys` | `:203-297` | TSV → 三个 npy；dense 存 `float32`（`log(x)` 变换）、sparse 存 `int64`、labels 存 `int32` |
| `get_shape_from_npy` | `:299-320` | 只读 npy header 拿 shape，避免全量加载 |
| `get_file_row_ranges_and_remainder` | `:322-389` | 按 rank/world_size 计算"每个 rank 负责哪些文件的哪些行区间"，保证各 rank 行数相同且**尽量连续**（减少 seek） |
| `load_npy_range` | `:391-444` | 用 header + `seek` + `np.fromfile` 局部读取；`mmap_mode=True` 时改走 `np.load(mmap_mode="r")` |
| `sparse_to_contiguous` | `:446-553` | 按列统计频次，低于 `frequency_threshold` 的 ID 重映射为 **1**，其余从 **2** 开始连续编号（`:525-545`） |
| `shuffle` | `:555-711` | 把 day 0..22 拼成 `(total_rows, 13+26+1)` 的 `float32` 大数组，`np.random.shuffle` 后按天重新切回 dense/sparse/labels；**最后一天原样 copy**（`:700-711`） |

【源码确认】几个容易踩坑的细节：

- `tsv_to_npys` 对 criteo_kaggle 的 test 集（无 label）注入 `label = -1` 的 `row_mapper_with_fake_label_constant`（`:236-247`，选择逻辑在 `:264-268`）；
- sparse 列用 `int(row[i] or "0", 16)` 解析（`:253-257`），即 **16 进制字符串 → int**；
- dense 做 `dense_np -= dense_np.min() - 2` 再 `np.log`（`:284-285`），注释说明"log 在运行时算很贵"（`:283`）——等价于 NVT 路径的 `log(x+2)`；
- `load_npy_range` 对 `start_row` / `num_rows` 做显式越界检查（`:426-435`），且要求 ndim == 2（`:421-424`）；
- `sparse_to_contiguous` 的 ID 在**列内**唯一、**列间不唯一**（`:459-461`），且所有输入文件必须一起处理（`:456-458`）。

### 4.4 `InMemoryBinaryCriteoIterDataPipe`：KJT 构造的核心

`torchrec/datasets/criteo.py:714-1050`，这是一个 `IterableDataset`（不是 `IterDataPipe`）【源码确认】。

**构造期（`:751-856`）**：

1. 两条加载路径（`:789-803`）：
   - `shuffle_training_set and stage == "train"` → `_shuffle_and_load_data_for_rank()`（`:901-943`），它用 mmap 读全部文件、生成全局 permutation、按 rank 取子集，**并把 `world_size` 置 1、`rank` 置 0**（`:791-792`）——因为数据已经按 rank 物化了；
   - 否则直接 `np.load` 全部文件（`mmap_mode` 时为 `"r"`）。
2. val/test 切分（`:804-813`）：对**第 0 个文件**按 `len//2 + len%2` 切，前半 val、后半 test。这与 `shuffle` 脚本"最后一天留作 val/test"的约定对应。
3. hash 取模（`:814-819`）：非 mmap 模式下在构造期就 `sparse_arr %= self.hashes`；mmap 模式推迟到 `__iter__`（`:1035-1036`）。
4. **batch 划分与 rank 归属**（`:821-836`）：
   - `num_full_batches = total_rows // batch_size // world_size * world_size`（`:823-825`），即"能被所有 rank 整除的完整 batch 数"；
   - `remainder` 不足时用 `last_batch_sizes` 数组记录每个 rank 的尾批大小（`:826-836`），且 `remainder < world_size` 时会**回退一整轮**（`num_full_batches -= world_size`，`:832-833`），保证每个 rank 至少有一个尾批。
5. **KJT 元数据预计算**（`:838-856`）：`keys = DEFAULT_CAT_NAMES`；`lengths` 是一整块 `torch.ones`（`:843-845`），`offsets` 是 `torch.arange`（`:846-848`）——因为 Criteo 每条样本每个 cat 特征**恰好一个 ID**。`length_per_key` / `offset_per_key` / `index_per_key` 一并预计算，注释明确说"这些值对所有 batch 的 KJT 都相同，所以只算一次，避免 KJT sync 函数的额外开销"（`:838-840`）。

**`_np_arrays_to_batch`（`:945-980`）**【源码确认】：

```python
Batch(
    dense_features=torch.from_numpy(dense),
    sparse_features=KeyedJaggedTensor(
        keys=self.keys,
        values=torch.from_numpy(sparse.transpose(1, 0).reshape(-1)),  # (B,26) → (26,B) → 展平
        lengths=self.lengths[:num_ids_in_batch],
        offsets=self.offsets[: num_ids_in_batch + 1],
        stride=batch_size,
        length_per_key=length_per_key, offset_per_key=offset_per_key,
        index_per_key=self.index_per_key,
    ),
    labels=torch.from_numpy(labels.reshape(-1)),
)
```

注意 `:970-971` 的注释：`transpose + reshape(-1)` **会产生一次额外拷贝**。这是"每特征恰好 1 个 ID"这一 Criteo 特殊性换来的简化——`lengths` 全 1，所以不需要真正的 jagged 长度数组。

**`__iter__`（`:982-1047`）**【源码确认】：

- 维护一个"不超过 `batch_size` 行"的 buffer（`:983-995`），跨文件累积；
- **rank 归属用 `batch_idx % world_size == rank`**（`:1011`、`:1030`）——是**按 batch 交错**而非按行区间切分；
- 尾批大小在进入尾批区间后动态调整（`:1016-1021`）；
- `__len__`（`:1049-1050`）= `num_full_batches // world_size + (last_batch_sizes[0] > 0)`。

【源码确认】**重要发现**：`_load_data_for_rank`（`:858-899`）定义在类里，但**在构造流程中从未被调用**——`__init__` 只在 shuffle 分支调 `_shuffle_and_load_data_for_rank`（`:790`），否则直接全量 `np.load`（`:795-803`）。全仓库对 `_load_data_for_rank` 的引用只有定义本身（`grep` 结果：仅 `criteo.py:858`）。这意味着 `get_file_row_ranges_and_remainder` / `load_npy_range` 这套"按 rank 读连续行区间"的能力在当前 `InMemoryBinaryCriteoIterDataPipe` 里是**死代码**（仅 `tests/test_criteo.py:167-175` 直接测 `get_file_row_ranges_and_remainder`）。这与类 docstring `:717-718` 声称的"Each rank reads only the data for the portion of the dataset it is responsible for"**不一致**——实际语义是"每个 rank 都加载全量，迭代时按 batch 序号取自己那份"。详见 §12。

### 4.5 `RandomRecDataset`：benchmark 用的合成数据

`torchrec/datasets/random.py`【源码确认】：

- `_RandomRecBatch`（`:19-121`）在构造时**预生成 `num_generated_batches` 个 batch 并缓存**（`:56-58`），`__next__` 循环复用（`:69-71`）；`num_generated_batches < 0` 时才即时生成（`:72-73`）。
- `_generate_batch`（`:77-121`）：每特征独立采样 `length ~ U[min_ids, max_ids]`（`:85-91`）与 `value ~ U[0, hash_size)`（`:92-94`），用 `KeyedJaggedTensor.from_lengths_sync` 组装（`:98-102`）；dense 是 `torch.randn`（`:104-108`），labels 是 `randint(0,2)`（`:109-114`）。
- `RandomRecDataset`（`:124-220`）把标量参数展开成 per-key 列表（`:176-201`），并用 `itertools.islice` 控制 batch 数（`:216-217`）。
- 【源码确认】`:214` 有明显 bug：`self.num_batches: int = cast(int, num_batches if not None else sys.maxsize)`——`num_batches if not None` 恒为 `num_batches`（`not None` 是 `True`），所以 `num_batches=None` 时 `num_batches` 仍是 `None`，`cast` 不做运行时转换，`__len__` 会拿到 `None`。见 §12。

### 4.6 MovieLens：join 型 datapipe

`torchrec/datasets/movielens.py`【源码确认】：`_movielens`（`:61-77`）= `LoadFiles(ratings.csv)` → `ReadLinesFromCSV(skip_first_line=True, delimiter=",")` →（可选）`_join_with_movies`（`:43-58`，把 `movies.csv` 读成 `dict[movieId] → [title, genres]` 后逐行 append，`:55-58`）→ `map(row_mapper)`。`movielens_20m` / `movielens_25m` 只是 `_movielens` 的别名（`:101-106`、`:130-135`）。这条路径同样**只产出 dict，不构造 KJT**。

### 4.7 预处理脚本链

【源码确认】三条独立链路：

**（a）npy 链**（纯 numpy，无需 GPU）：

```
npy_preproc_criteo.py       tsv → day_x_{dense,sparse,labels}.npy
        ↓ (可选)
contiguous_preproc_criteo.py  sparse → *_contig_freq.npy（频次阈值 + 连续 ID）
        ↓ (可选)
shuffle_preproc_criteo.py     多进程统计 rows_per_file → BinaryCriteoUtils.shuffle
```

`shuffle_preproc_criteo.py:83-95` 用 `multiprocessing.Process` + `Manager().dict()` 并行统计 23 天的行数；`contiguous_preproc_criteo.py:40-45` 的 `--frequency_threshold` 默认 **0**（脚本默认不做阈值过滤），而 `BinaryCriteoUtils.sparse_to_contiguous` 的默认是 `FREQUENCY_THRESHOLD = 3`（`criteo.py:60`、`:450`）——**脚本默认值覆盖了库默认值**。

**（b）NVTabular 链**（GPU，`torchrec/datasets/scripts/nvt/`）：

`nvt_preproc.sh` 串起四步：`convert_tsv_to_parquet.py` → `process_criteo_parquet.py` → `convert_parquet_to_binary.py` → `split_binary_dataset.py`。`process_criteo_parquet.py:70-84` 的变换与 npy 链语义对齐：

- cat 特征：`FillMissing() >> Categorify(num_buckets=NUM_EMBEDDINGS_PER_FEATURE_DICT)`；
- cont 特征：`FillMissing() >> LambdaOp(col+2) >> LogOp()`，注释说明"缺失值填 -2 使 `log(1+2-2)=0`"（`:79-80`）；
- 训练集可 `Shuffle.PER_WORKER`，**val/test 显式不 shuffle**（`:104-121`）。

`utils/criteo_constant.py` 单独复制了一份常量（`:15-57`），注释解释原因："NVTabular 会因 import torchrec criteo datasets 而产生大量 ghost 进程"（`:9-10`）。

**（c）TSV 直读**：即 §4.2 的 `CriteoIterDataPipe`，无预处理。

### 4.8 DataLoader 集成

`torchrec/datasets/utils.py:310-350` 的 `ParallelReadConcat`【源码确认】：把 N 个已 `.batch().collate()` 的 datapipe 串起来，配合 `DataLoader(num_workers=N, batch_size=None)` 使用。`_default_dp_selector`（`:290-307`）按 worker 数把 datapipes 尽量均分（`math.ceil(remaining / num_workers)`，`:302-307`），并在 `num_workers > len(datapipes)` 时抛 `ValueError`（`:297-301`）。docstring `:320-332` 给出完整用法示例。

`LoadFiles`（`:230-287`）是 `LoadFilesFromDisk` 的改写版，支持 iopath `PathManager`（`:263-264`），iopath 缺失时抛带安装提示的 `ImportError`（`:255-261`）；mode 非法时 `ValueError`（`:249-250`）；`__len__` 在 `length == -1` 时抛 `NotImplementedError`（`:284-287`）。

train/val 切分有两种【源码确认】：

- `idx_split_train_val`（`:105-116`）：基于 `(key_fn(idx) % 10**decimal_places) < round(train_perc * 10**decimal_places)`（`:87-93`），**确定性**、无需随机数，但需要能遍历两遍（返回两个独立 `_IdxFilter`）；
- `rand_split_train_val`（`:150-181`）：`_RandFilter` 在每次 `__iter__` 开头 `setstate(rand_gen_init_state)`（`:133`），保证**两个 split 用同一个随机序列**、样本互补且可复现。

---

## 5. metrics：RecMetric 抽象与 MetricModule 架构

### 5.1 三层分工

```
MetricsConfig ──► generate_metric_module() ──► RecMetricModule
                                                    │
                            ┌───────────────────────┼───────────────────────┐
                            ▼                       ▼                       ▼
                     RecMetricList          ThroughputMetric          StateMetric(s)
                            │
                   ┌────────┴────────┐
                   ▼                 ▼
              RecMetric         RecMetric      (每 task 一个实例，UNFUSED 模式)
                   │
                   ▼
        RecMetricComputation  (继承 torchmetrics.Metric)
```

【源码确认】`torchrec/metrics/README.md:25-29` 明确了三者关系：*"RecMetric contains the task information and the actual computation object... RecMetricComputation is the subclass of TorchMetrics.Metrics. It adds the logic for window metrics and local metrics."*

但 README `:6` 写的是 *"RecMetric is inherited from TorchMetrics.Metrics"*，**这与代码不符**——`class RecMetric(nn.Module, abc.ABC)`（`rec_metric.py:539`），只有 `RecMetricComputation(Metric, abc.ABC)`（`:272`）继承 torchmetrics。代码里也留了 TODO："consider to inherit from TorchMetrics.Metric or TorchMetrics.MetricCollection"（`:617-618`、`:1267-1269`）。

### 5.2 `RecMetricComputation`：状态、窗口、sync

`torchrec/metrics/rec_metric.py:272-536`【源码确认】。

**状态声明 `_add_state`（`:417-459`）**：包装 `torchmetrics.Metric.add_state`，额外做两件事：

1. 若 `add_window_state=True`，自动注册一个 `window_{name}` 状态（`:446-454`），默认 `persistent=False`（`:445`）；
2. 为每个 window 状态创建 `WindowBuffer(max_size=self._window_size, max_buffer_count=MAX_BUFFER_COUNT)`（`:456-459`），`MAX_BUFFER_COUNT = 1000`（`:138`）。

window 未启用时（`window_size <= 0`）注册 window 状态会抛 `RuntimeError`（`:441-444`）。

**`WindowBuffer`（`:218-269`）**：滑动窗口用"入队 + 累加 / 出队 + 减"实现（`:237-248`）：

```python
if len(self._buffers) == self._buffers.maxlen:
    remove(window_state)          # window_state -= 最老的一条
self._buffers.append(curr_state.clone())
window_state += curr_state
while self._window_used_size > self._max_size and len(self._buffers) > 1:
    remove(window_state)
```

- `curr_state.clone()` 有明确注释：防止 Inductor 复用它不知道的 alias 存储（`:243-244`）；
- `len(self._buffers) > 1` 是**防退化守卫**（`:250-265` 的长注释）：若单次 update 的 size 就超过整个窗口，会把自己 evict 掉导致窗口为 0、所有 `window_*` 指标变成 `0/0 = NaN`。保留最新一条退化为"窗口 = 最后一次 update"。
- 聚合入口 `aggregate_state`（`:229-232`）走 `torch.library.custom_op("torchrec::window_buffer_aggregate_state")`（`:150-162`），通过 `_WINDOW_BUFFER_REGISTRY`（`WeakValueDictionary`，`:140-144`）用 handle 反查 Python 对象——这是为了让 `torch.compile` 不因 Python 对象而 graph break。

**`_window_num_samples`（`:474-484`）**：默认取 `predictions.shape[-1]`；调用方可在 kwargs 里传 `num_samples` 覆盖（用于"带零权重 padding 列"的场景，注释 `:476-482`）。

**compute 三件套**：

| 方法 | 位置 | 语义 |
| --- | --- | --- |
| `pre_compute()` | `:508-515` | 可选钩子，在全局聚合**之前**对本地状态做预处理 |
| `compute()` | `:517-522` | 由 torchmetrics 的 `_wrap_compute` 包裹，**先做跨 rank 聚合再调 `_compute()`**；且**仅在 `my_rank == 0` 或 `compute_on_all_ranks` 时返回结果**，否则返回 `[]`（`:519-522`） |
| `local_compute()` | `:524-525` | 直接调 `_compute()`，不做聚合，用于 per-trainer 调试 |

抽象方法只有两个：`update(*, predictions, labels, weights, **kwargs)`（`:492-502`）与 `_compute() -> List[MetricComputationReport]`（`:504-506`）。子类**只实现这两个**。

**`_sync_dist` 覆写（`:373-408`）**：在 torchmetrics 的实现之上加了"fixed-shape sync"优化路径：

- 默认 `dist_sync_fn = gather_all_tensors`（`:378-379`）；
- 若 metric 声明 `_use_fixed_shape_sync = True`（类属性，默认 `False`，`:294`）且所有 state default 都是 Tensor（`_has_fixed_shape_state_contract`，`:351-357`），则走 `_fixed_shape_gather`（`gather_all_tensors(..., assume_same_shape=True)`，`:177-180`）；
- 开关由 `invoke_on_rank_and_broadcast_result` 在 **rank 0 上用 justknobs 判定后广播**（`:183-207`），并按 process group 缓存（`:359-371`）；
- 三条路径（`fixed_shape` / `variable_shape` / `custom`）在 rank 0 首次命中时各打一条 `logger.info`（`:395-408`）。

**`reset()`（`:527-536`）**：除了调父类，还会**重建所有 `WindowBuffer`**——因为 deque 里的历史 buffer 必须清空。

### 5.3 `RecMetric`：任务信息 + 输入整形 + fused update

`torchrec/metrics/rec_metric.py:539-1235`【源码确认】。docstring `:547-549` 明确：*"A new metric that inherits RecMetric must override the following attributes in its own `__init__()`: `_namespace` and `_metrics_computations`. No other methods should be overridden."*

**构造（`:600-708`）**：

- 拒绝 `FUSED_TASKS_*` 与 `fused_update_limit > 0` 同时开启（`:619-629`）；
- **本地窗口 = 全局窗口 / world_size 向上取整**（`self._window_size = math.ceil(window_size / world_size)`，`:633`），且必须 `>= batch_size`，否则 `ValueError`（`:662-665`）；
- UNFUSED 模式为**每个 task 建一个 computation**（`n_tasks=1`），FUSED 模式只建一个（`n_tasks=len(tasks)`）（`:667-708`）；
- `kwargs` 会被 `_snapshot_init_kwargs` 深拷贝快照（`:655-660`），供 `_new_like()` 重建同构实例（`:710-727`）；
- `batch_size_stages` 在此被**静默丢弃**（`:654` `kwargs.pop("batch_size_stages", None)`），只有覆写了 `update` 的 metric（如 `TowerQPSMetric`）自己处理。

**update 路径**：

```
RecMetric.update (1125-1150, @pt2_compile_callable)
   ├─ fused_update_limit > 0 → 缓冲 N 次 → _check_fused_update (820-838) → _fuse_update_buffers (796-818) → _update
   └─ 否则 → _update (1099-1123)
                ├─ _update_fused   (912-999)   dict → stack → (n_tasks, B)
                └─ _update_unfused (1001-1097) 逐 task view(1, -1)
```

- `_update_fused`（`:912-999`）：按 `task.name` 顺序 `torch.stack` 成 `(n_tasks, batch)`；多分类模型（`predictions.dim() == labels.dim() + 1`）走 `view(n_tasks, -1, C)`（`:957-963`）；`required_inputs` 里的 `tensor_name` 张量也会被 stack（`:943-955`）。
- `_update_unfused`（`:1001-1097`）：逐 task 处理，**空张量直接 continue**（`:1023-1032`），`required_inputs` 每轮从原始输入重新 reshape 避免读到上一 task 的变形结果（`:1080-1090`）。
- `should_validate_update=True` 时，用 `has_valid_update` 状态（`:339-346`，`dist_reduce_fx = any`）记录"该 task 是否有过非零权重"，全零权重的 batch 被跳过（`:973-991`、`:1068-1079`），compute 时无效 task 的值被 mask 成 0（`:764-768`、`:786-792`）。
- `_create_default_weights`（`:840-845`）按 `predictions.size()` **缓存全 1 权重张量**，避免每 step 重新分配。
- `_log_tensor_sizes`（`:891-910`）带 `@torch.compiler.disable`，且 `n_batch_log_event` 每 1000 次才上报一次（`:904`）。

**compute / sync / reset**：

| 方法 | 位置 | 说明 |
| --- | --- | --- |
| `compute()` | `:1154-1165` | 先 `_check_fused_update(force=True)` 冲刷缓冲，再遍历 `_tasks_iter("")`，用 `compose_metric_key` 拼 key |
| `local_compute()` | `:1167-1177` | 同上但 `compute_scope = "local_"` |
| `sync()` / `unsync()` / `reset()` | `:1179-1193` | 逐 computation 转发；`unsync` 只对 `_is_synced` 的实例生效 |
| `state_dict()` | `:1215-1232` | **先冲刷 fused buffer** 再序列化（`:1222-1223`），保证 checkpoint 正确性 |
| `get_memory_usage()` | `:1195-1213` | BFS 遍历 `__dict__`，递归进 `WindowBuffer.buffers` / Mapping / Sequence |

**`RecMetricList`（`:1238-1336`）**：把多个 `RecMetric` 装进 `nn.ModuleList`，提供统一接口；`required_inputs` 取**并集**（`:1273-1280`）；`update` 时只有第 0 个 metric 打 tensor-size 日志（`_log_tensors=(i == 0)`，`:1305`）。

### 5.4 `MetricsConfig`：配置体系

`torchrec/metrics/metrics_config.py`【源码确认】：

| 类型 | 位置 | 说明 |
| --- | --- | --- |
| `RecMetricEnum` | `:21-61` | 40 个枚举值（`NE` / `AUC` / `CALIBRATION` / `TOWER_QPS` / ...） |
| `RecTaskInfo` | `:75-86` | `name` / `label_name` / `prediction_name` / `weight_name` / `session_metric_def` / `is_negative_task` / `tensor_name` / `weighted` |
| `SessionMetricDef` | `:64-72` | session 级指标超参（`session_var_name` / `top_threshold` / `run_ranking_of_labels`） |
| `RecComputeMode` | `:89-103` | `FUSED_TASKS_COMPUTATION` / `UNFUSED_TASKS_COMPUTATION` / `FUSED_TASKS_AND_STATES_COMPUTATION` |
| `RecMetricDef` | `:136-156` | `rec_tasks` **或** `rec_task_indices`（二选一）、`window_size`、`arguments` |
| `ThroughputDef` | `:164-167` | `window_size`（秒，默认 100）、`warmup_steps`（默认 100） |
| `MetricsConfig` | `:170-254` | 汇总配置 |
| `LossAggregation` | `:114-133` | `MERGEABLE_RATIO` / `SUM` / `NON_MERGEABLE` |
| `BatchSizeStage` | `:293-307` | 变 batch size 阶段 |

默认值：`_DEFAULT_WINDOW_SIZE = 10_000_000`（`:106`）。`DefaultMetricsConfig`（`:265-275`、`:289`）= 单 `DefaultTaskInfo` + `NE` + `ThroughputDef`；`EmptyMetricsConfig`（`:278-290`）显式置空。

`MetricsConfig.__post_init__`（`:231-254`）做三项校验：`num_micro_batches_per_step >= 1`、`loss_aggregation` 值必须是 `LossAggregation` 成员（因为"消费者按身份比较枚举"，`:238-239`）、`rec_task_indices` 越界检查。

`validate_batch_size_stages`（`:310-322`）要求**最后一个 stage 的 `max_iters` 必须为 `None`**。

### 5.5 `RecMetricModule`：收集 / 路由 / 聚合

`torchrec/metrics/metric_module.py:478-1130`【源码确认】。docstring `:480-489` 定义三类指标：`RecMetric`（来自模型输出）、`Throughput`（时间维度，独立类型）、`StateMetric`（组件内部状态，如 optimizer）。

**注册表 `REC_METRICS_MAPPING`（`:238-279`）**：`RecMetricEnum → RecMetric` 子类的字典，38 条映射。注释 `:276-277` 强调"新指标必须 append，以保持已有指标在 checkpoint 中的索引稳定"。

【源码确认】枚举与注册表**不完全对齐**：`RecMetricEnum.LOG_LOSS` 与 `RecMetricEnum.SERVING_AE_LOSS`（`metrics_config.py:27`、`:49`）**没有对应映射**——`LOG_LOSS` 是 `NEMetric` 的 `include_logloss=True` 副产物（`ne.py:199-221`），不是独立指标。另有一个反向缺口：`GAUCMetric`（`gauc.py:262-265`）**未注册**进 `REC_METRICS_MAPPING`，只能直接实例化使用（`tests/test_gauc.py`、`tests/test_metric_fqn_backward_compatibility.py:81`）。

**`generate_metric_module`（`:1220-1277`）** 是唯一装配入口：

1. `_generate_rec_metrics`（`:1141-1193`）：遍历 `rec_metrics` 配置，解析 `rec_tasks` / `rec_task_indices`（**两者都填或都不填都报错**，`:1161-1176`），注入 `enable_pt2_compile` / `should_clone_update_inputs` / `batch_size_stages`；
2. 按需建 `ThroughputMetric`（`:1243-1252`）；
3. `_generate_state_metrics`（`:1202-1217`）：未知 `StateMetricEnum` 抛 `ValueError`；
4. 构造 `metric_class`（`:1254-1265`）；
5. **构造后**再调 `_configure_debug_mode` / `set_loss_aggregation` / `set_under_micro_batching`（`:1266-1275`），注释解释"子类 `__init__` 签名固定，所以后置配置"，且用 `getattr` 兼容旧 `MetricsConfig` 子类。

**update 路径（`:785-821`）**：

```
update(model_out)  →  _update_rec_metrics (761-783)
                         ├─ _prepare_model_out_for_metrics (750-759)   ← 子类可覆写的归一化钩子
                         ├─ parse_task_model_outputs (model_utils.py:154-195)
                         ├─ _validate_rec_metric_inputs (678-688)      ← 仅 debug_mode
                         └─ rec_metrics.update(...)
                      + throughput_metric.update()
                      + trained_batches += 1
                      + (PER_OPTIMIZER_STEP 时) _accumulate_loss_metrics
```

`parse_task_model_outputs`（`torchrec/metrics/model_utils.py:154-195`）按 task 从 `model_out` 字典里取 `label_name` / `prediction_name` / `weight_name`；`parse_model_outputs`（`:53-130`）做严格校验：缺 key 抛 `ValueError`（`:59-60`、`:66-67`、`:70-71`），`squeeze()` 后校验元素数一致（`:112-122`），多分类走 `numel(labels) == numel(predictions) / C` 分支（`:119-122`），0 维张量自动 `unsqueeze(0)`（`:125-128`）。`required_inputs` 由 `parse_required_inputs`（`:133-151`）抽取，NDCG 场景会把 `List[str]` 的 session id 转成张量（`:142-148`，转换函数 `:20-38`）。

**compute 路径（`:891-917`）**：返回 `DeferrableMetrics`（不是裸 dict）。依次聚合 `rec_metrics` / `throughput_metric` / `state_metrics`（后者用 `compose_customized_metric_key` 拼 key，`:906-913`），`PER_OPTIMIZER_STEP` 时再并入 `_loss_acc.reduced_losses()`（`:915-916`）。

**compute 间隔自适应（`:838-886`）**：`should_compute()` 是 `trained_batches % compute_interval_steps == 0`（`:888-889`）。若配置了 `min/max_compute_interval`，第二次 `compute()` 时按实测 `per_step_time` 反推新的 `compute_interval_steps`，并用 `dist.all_reduce(MAX)` 让**所有 rank 达成一致**（`:882`）。

**跨 rank 状态聚合（`:957-1020`）**：`_get_metric_states` 对每个 state 调 `_all_gather_tensor`（`:1280-1288`）。**list 型 state（如 AUC）先本地 `torch.cat` 成单张量再做一次 all_gather**（`:994-999`），把 N 次 collective 压成 1 次；随后统一应用 `reduction_fn`（`:1002-1005`）。注释 `:974-975` 说明这套做法"对任意 reduction 函数都成立，不要求结合律"。`get_pre_compute_states`（`:1050-1083`）/ `load_pre_compute_states`（`:1104-1124`）构成对称的导出/导入对，用于 CPU 卸载与 checkpoint。

**loss 聚合（`:315-475`）**：`_LossAccumulator` 处理"一个 optimizer step 跨多个 reader batch"的场景。`stage()`（`:374-437`）先**校验再返回增量**，任一 key 失败则整批不入账；`commit()`（`:439-455`）才落盘。`_reduce`（`:465-475`）对 ratio 型 loss 用 `sum(loss·denom)/sum(denom)`，分母为 0 时用 `torch.where` 替换成 1（**不用 clamp**，以免改变合法小数，`:472-473`）。`MERGEABLE_RATIO` 缺分母会抛 `RecMetricException`（`:392-397`），同一 step 内分母时有时无也会抛（`:404-409`），缺少分母的 key 会打一次 warning（`:441-449`）。

### 5.6 与 torchmetrics 的关系

【源码确认】

- **继承点**：`RecMetricComputation(Metric, abc.ABC)`（`rec_metric.py:272`）。`add_state` / `_sync_dist` / `reset` / `compute` 的"先聚合后计算"语义都来自 torchmetrics。
- **兼容处理**：`__init__`（`:312-327`）用 `inspect.signature(Metric.__init__)` 探测 torchmetrics 版本是否支持 `fuse_state_tensors` / `compute_mode`，按 `compute_mode == FUSED_TASKS_AND_STATES_COMPUTATION` 决定是否开 `fuse_state_tensors`。
- **PT2 编译**：`RecMetric.update` / `compute` 用 `@pt2_compile_callable`（`rec_metric.py:1125`、`:1154`；实现见 `torchrec/pt2/utils.py:162-182`，按 `enable_pt2_compile` 属性惰性 `torch.compile`）；`RecMetricComputation._maybe_compile`（`:486-490`）用于编译 state 计算函数（如 `ne.py:150`）。
- **刻意的 graph break**：`AUCMetricComputation.update` 标了 `@torch.compiler.disable`（`auc.py:257`），注释解释 AUC 的 state 是"不断增长的 tensor list"，每个 warm-up step 都会触发重编译（`auc.py:252-256`）。
- **未走 torchmetrics 的部分**：`RecMetric` 本身是 `nn.Module`（不是 `Metric`），`RecMetricList` 也不是 `MetricCollection`（两处 TODO：`:617-618`、`:1267-1269`）。README `:183` 也承认"目前 `RecMetricModule` 无法直接包含 TorchMetric"。

### 5.7 命名空间与 key 格式

`torchrec/metrics/metrics_namespace.py`【源码确认】：

```
key = f"{namespace}-{task_name}|{metric_prefix}{metric_name}{description}"
```

- `compose_metric_namespace`（`:201-206`）、`compose_customized_metric_key`（`:209-218`）、`compose_metric_key`（`:221-233`）三级拼接；
- `MetricPrefix`（`:181-186`）：`DEFAULT=""` / `LIFETIME="lifetime_"` / `WINDOW="window_"` / `ATTEMPT="attempt_"`；
- `task_wildcard_metrics_pattern`（`:188-198`）给出跨 task 的正则 `rf"{namespace}-.+\|{metric_prefix}{metric_name}"`，动机是"过去硬编码 pattern 导致命名变更时测试失败"（`:194-197`）。

README `:74` 给出的实际输出示例：`'ne-task_name|lifetime_ne': tensor([0.8873])`。

### 5.8 代表性指标实现

#### (1) NE（Normalized Entropy）——`torchrec/metrics/ne.py`

【源码确认】四个状态（`:121-148`），全部 `torch.double` + `dist_reduce_fx="sum"` + `persistent=True` + `add_window_state=True`：

| state | 计算 |
| --- | --- |
| `cross_entropy_sum` | `Σ -w·y·log2(p) - w·(1-y)·log2(1-p)`（`compute_cross_entropy`，`:22-33`） |
| `weighted_num_samples` | `Σ w` |
| `pos_labels` | `Σ w·y` |
| `neg_labels` | `Σ w·(1-y)` |

`get_ne_states`（`:79-93`）一次返回这四个，`update`（`:152-170`）循环累加并同步推进窗口状态。

`compute_ne`（`:49-65`）= `ce_sum / ce_norm`，其中 `ce_norm` 是"用全局平均 label 算的熵"（`_compute_cross_entropy_norm`，`:36-46`）。两个数值保护：

- `predictions.clamp_(min=eta, max=1-eta)`（`:29`）、`mean_label.clamp_(...)`（`:43`）、`weighted_num_samples.clamp(min=eta)`（`:58`），`eta = 1e-12`（`:149`）；
- `allow_missing_label_with_zero_weight=True` 时对 `weighted_num_samples == 0` 的位置返回 `eta` 而非 inf（`:62-64`）。

`@torch.fx.wrap` 标在 `compute_ne` 上（`:49`），说明它被设计为可被 FX trace 的叶子函数。`NEMetricComputation._use_fixed_shape_sync = True`（`:107`）——四个 state 都是定长 Tensor，天然满足 fixed-shape 契约。

`_compute`（`:172-222`）返回 lifetime + window 两条 report；`include_logloss=True` 时再追加 `LOG_LOSS` 的两条（`:199-221`）。

#### (2) Calibration ——`torchrec/metrics/calibration.py`

【源码确认】最简实现，只有两个状态（`:54-67`）：

```python
CALIBRATION_NUM   = Σ predictions · weights   # 预测总量
CALIBRATION_DENOM = Σ labels · weights        # 转化总量
```

`compute_calibration`（`:26-31`）用 `torch.where(denom <= 0.0, 0.0, num/denom)` 做零分母保护，再 `.double()`。`update`（`:70-88`）用 `self._window_num_samples(predictions, kwargs)`（`:82`）取窗口样本数。`CalibrationMetric`（`:111-114`）只声明 `_namespace` + `_computation_class`，无任何覆写——这是"新指标只需 2 个类属性"的最小样板。

对照 `serving_calibration.py` / `serving_ne.py`：后者的 `num_examples` 状态统计 `count_nonzero(weights)`（`serving_ne.py:122-124`），并把 `MetricName.TOTAL_EXAMPLES` 一起报出（`:150-154`）——"serving"语义即"排除 weight=0 的样本"。

#### (3) AUC ——`torchrec/metrics/auc.py`（list-state 的反面教材）

【源码确认】AUC 的状态**不是**规约量，而是**原始样本列表**（`:197-217`）：

```python
self._add_state(PREDICTIONS, [], add_window_state=False,
                dist_reduce_fx=_state_reduction, persistent=False)
```

`_state_reduction`（`:161-162`）= `lambda state: [torch.cat(state, dim=1)]`。这带来三个连锁设计：

1. **初始化占位**（`_init_states`，`:236-250`）：state 是 list 时 torchmetrics 的 `sync()` 在聚合空 list 会抛浮点异常，所以预先塞一个 `(n_tasks, 1)` 的零张量；第一次 `update` 时再 `pop(0)` 掉（`:290-293`）。注释 `:228-235` 完整解释了这套 workaround。
2. **手写窗口**（`:301-316`）：AUC 不用 `WindowBuffer`，而是在 `update` 里自己维护 `_num_samples`，超窗时整块 `pop(0)` 或对首元素做 `[:, diff:]` 切片。注释 `:310` 承认"off by one potentially - keeping legacy behaviour"。
3. **覆写 `_sync_dist`**（`:365-379`）：在 all_gather 前把所有 list 元素 `torch.cat` 成单张量，注释解释"直接改 attribute 是可以的，因为函数末尾会把 attribute 设成 reduce 后的值"（`:371-374`）。

`_compute_auc_helper`（`:58-81`）：`argsort(descending)` → `index_select` 重排 label/weight → `cumsum` 累计 FP/TP → `torch.trapz(cum_tp, cum_fp) / cum_fp[-1] / cum_tp[-1]`；`cum_fp[-1] * cum_tp[-1] == 0` 时返回 **0.5**（无信号默认值，`:73-77`），空张量同样返回 0.5（`:78-80`）。`apply_bin=True` 时对软标签按 `>= 0.039` 二值化（`:66-68`，带 TODO）。

`grouped_auc`（`:108-158`）按 `grouping_keys` 分组算 AUC 再平均；与 `fused_update_limit` **互斥**，同时开启抛 `RecMetricException`（`:189-192`）。`AUCMetric.__init__`（`:391-424`）在 `grouped_auc` 时把 `grouping_keys` 加入 `_required_inputs`（`:418-419`），并在 `FUSED_TASKS_AND_STATES_COMPUTATION` 模式下打 warning——"它的 state 不是 1D Tensor，只有 FUSED_TASKS 会生效"（`:420-424`）。

#### (4) Tower QPS ——非 sum 归约的例子

`torchrec/metrics/tower_qps.py`【源码确认】：`TIME_LAPSE` 状态的 `dist_reduce_fx = _max_reduction`（`:74-80`，实现 `:42-43`），而非 `sum`。语义在 docstring `:143-146` 写明：*"training example count = sum(examples for trainer 1..n)，time = max(time for trainer 1..n)"*——QPS 的瓶颈是**最慢的 rank**。

`update`（`:84-111`）用 `time.monotonic()`，前 `warmup_steps` 步只累计 `warmup_examples` 不计时间（`:98-102`）。`_compute`（`:113-137`）用 `num_examples - warmup_examples` 除 `time_lapse`；`_compute_tower_qps`（`:36-39`）对 `time_lapse <= 0` 返回 0。

`TowerQPSMetric` **覆写了 `update`**（`:241-347`）以支持 `batch_size_stages`，且在 `fused_update_limit > 0` 时抛异常（`:203-204`）。它还通过 `state_dict` post-hook / `load_state_dict` pre-hook 保存/恢复 `_num_batch`（`:365-398`），注释解释"不注册成 buffer 是因为有时在 CPU workload 里访问 GPU 张量，D2H 调用昂贵且阻塞"（`:373-377`）。

#### (5) Throughput ——不是 RecMetric

`torchrec/metrics/throughput.py:35-376`【源码确认】：`ThroughputMetric(nn.Module)`，**不继承 `RecMetric`**，也没有 `RecMetricComputation`。原因（README `:21-22`）：它是时间维度的。

- 状态是 `register_buffer`（`:124-142`）：`total_examples` / `warmup_examples` / `time_lapse_after_warmup` 是 persistent；`attempt_*` 三个是 `persistent=False`（"attempt" = 本次运行尝试，重启后归零）。
- `update_at(timestamp)`（`:234-279`）：warmup 内只累计样本数；warmup 后累加 `time_lapse` 并维护一个 `deque(maxlen=MAX_WINDOW_TS)` 的时间窗口。
- 【源码确认】`:257-278` 有一段很长的注释，解释一个已修复的 bug：`deque` 满时 `append` 会**静默丢弃最左元素**，必须先手动 `popleft` 减去，否则 `_window_time_lapse == sum(buffer)` 的不变量永久破坏，`_check_window()` 会过度 pop，导致 window throughput 分子分母都错。可达条件是 `MAX_WINDOW_TS`(7200) 同时被用作"秒数上限"和"deque maxlen"，当 `window_seconds` 被 clamp 到 7200 时阈值退化到约 1 update/秒，梯度累积下更容易触发。
- `compute()`（`:281-344`）返回 lifetime / window / attempt 三种 throughput；`attempt_throughput` 是比率，注释 `:286-289` 强调"跨 attempt 不能平均，聚合方必须分别 sum 分子分母"。

### 5.9 CPU 卸载（ZORM）与异步返回

【源码确认】`cpu_offloaded_metric_module.py:339-...` 的 `CPUOffloadedRecMetricModule` 用**两条队列**把 update / compute 移出 trainer 线程：

- **update queue**：存 `MetricUpdateJob` 与 `SynchronizationMarker`（`metric_job_types.py:18-106`），worker 更新本地 state；
- **compute queue**：存 `MetricComputeJob`，worker 把 state 装进 `CPUCommsRecMetricModule`（`cpu_comms_metric_module.py:27-...`），做 GLOO all_gather 并计算，结果写进 `Future`。

为什么分两条队列（`:358-364`）：compute 是 CPU 密集的，放同一队列会造成 head-of-line blocking；`SynchronizationMarker` 保证"所有 rank 都处理到第 N 个 update job"后才快照，避免各 rank 用不一致的 state 做 all_gather。

关键工程细节：

- worker 侧 micro-batching：每次 drain 最多 K 个 job，在 GPU 上 `torch.cat` 合并后一次 `rec_metrics.update`，减少 PyBind 穿越（`:397-403`）；
- 语义依赖逻辑 batch 边界的指标必须 opt out：`supports_cpu_offloaded_metric_module`（`rec_metric.py:589-592`），目前 `SessionPairwiseAUCMetric` 设为 `False`（`session_pairwise_auc.py:370-373`），`CPUOffloadedRecMetricModule.__init__` 会拒绝不支持的指标（`:428-438`）；
- all_gather 用独立 gloo group（`_resolve_cpu_process_group`，`:367-376`）；
- `DeferrableMetrics`（`deferrable_metrics.py:127-305`）是统一返回类型，实现 `Mapping` 所以可当 dict 用（`:138-139`），但 Future-backed 时 dict 式访问会阻塞并打一次 warning（`:157-165`）。`transfer_tensors_to_cpu`（`:58-124`）在**专用 CUDA stream** 上把张量拷到 pinned CPU，并用 `record_stream` 防止 caching allocator 提前回收源内存（`:110-117`）。
- `ProcessIsolatedCPUOffloadedRecMetricModule`（`cpu_offloaded_metric_process.py:9-16`）进一步把 worker 移到**独立进程**，通过 pinned 共享内存 ring slot 传数据，避免与 trainer 抢 GIL。
- `NoOpMetricModule`（`noop_metric_module.py:21-90`）提供"关闭指标但保留接口"的空实现。

---

## 6. 内部调用关系

### 6.1 模型 + 数据 + 指标的端到端数据流

```mermaid
flowchart TD
    subgraph PRE["离线预处理（可选）"]
        TSV["Criteo TSV<br/>day_0..day_23"]
        NPY["npy_preproc_criteo.py<br/>→ *_dense/_sparse/_labels.npy"]
        CONTIG["contiguous_preproc_criteo.py<br/>→ *_contig_freq.npy"]
        SHUF["shuffle_preproc_criteo.py<br/>→ 洗牌后按天重切"]
        NVT["scripts/nvt/*<br/>NVTabular GPU 链"]
        TSV --> NPY --> CONTIG --> SHUF
        TSV --> NVT
    end

    subgraph LOAD["数据加载"]
        RD["RandomRecDataset<br/>datasets/random.py:124"]
        CDP["CriteoIterDataPipe<br/>datasets/criteo.py:89"]
        IMEM["InMemoryBinaryCriteoIterDataPipe<br/>datasets/criteo.py:714"]
        ML["movielens_20m/25m<br/>datasets/movielens.py:80"]
        BATCH["Batch<br/>datasets/utils.py:39"]
        RD --> BATCH
        CDP -.->|"需调用方自行<br/>Batcher+Collator"| BATCH
        IMEM -->|"_np_arrays_to_batch<br/>criteo.py:945"| BATCH
        ML -.-> BATCH
    end

    SHUF --> IMEM
    NPY --> IMEM
    NVT -.->|"ParametricDataset<br/>examples/nvt_dataloader"| BATCH

    subgraph MODEL["模型"]
        EBC["EmbeddingBagCollection<br/>modules/embedding_modules.py:129"]
        SA["SparseArch<br/>dlrm.py:38"]
        DA["DenseArch<br/>dlrm.py:116"]
        IA["InteractionArch / DCN / Projection<br/>dlrm.py:155 / 225 / 293"]
        OA["OverArch<br/>dlrm.py:394"]
        TR["DLRMTrain<br/>dlrm.py:902"]
        BATCH -->|"dense_features"| DA
        BATCH -->|"sparse_features KJT"| SA
        EBC --> SA
        SA --> IA
        DA --> IA
        IA --> OA
        OA --> TR
    end

    subgraph METRIC["指标"]
        MM["RecMetricModule.update<br/>metric_module.py:788"]
        PARSE["parse_task_model_outputs<br/>model_utils.py:154"]
        RL["RecMetricList<br/>rec_metric.py:1238"]
        RM["RecMetric.update<br/>rec_metric.py:1126"]
        RC["RecMetricComputation.update<br/>rec_metric.py:494"]
        WB["WindowBuffer<br/>rec_metric.py:218"]
        SYNC["torchmetrics _sync_dist<br/>+ fixed-shape 优化"]
        CMP["RecMetricModule.compute<br/>metric_module.py:894"]
        DM["DeferrableMetrics<br/>deferrable_metrics.py:127"]
        TR -->|"loss, logits, labels"| MM
        MM --> PARSE --> RL --> RM --> RC --> WB
        CMP --> RL
        RC --> SYNC
        SYNC --> DM
    end
```

### 6.2 metrics 内部类图

```mermaid
classDiagram
    class RecMetricModule {
        +rec_tasks: List~RecTaskInfo~
        +rec_metrics: RecMetricList
        +throughput_metric: ThroughputMetric
        +state_metrics: Dict~str, StateMetric~
        +update(model_out)
        +update_micro_batch(model_out)
        +should_compute() bool
        +compute() DeferrableMetrics
        +local_compute() DeferrableMetrics
        +sync() / unsync() / reset()
        +get_pre_compute_states(pg)
        +load_pre_compute_states(src)
    }
    class OffloadedRecMetricModule
    class CPUOffloadedRecMetricModule
    class ProcessIsolatedCPUOffloadedRecMetricModule
    class CPUCommsRecMetricModule
    class NoOpMetricModule
    class RecMetricList {
        +rec_metrics: ModuleList
        +update / compute / local_compute
        +sync / unsync / reset
    }
    class RecMetric {
        <<abstract>>
        #_namespace: MetricNamespace
        #_computation_class: Type
        #_metrics_computations: ModuleList
        #_tasks: List~RecTaskInfo~
        +update(predictions, labels, weights)
        +compute() Dict
        +local_compute() Dict
        +sync / unsync / reset
        +get_required_inputs() Set
    }
    class RecMetricComputation {
        <<abstract>>
        #_n_tasks / _batch_size / _window_size
        #_batch_window_buffers: Dict
        +_add_state(name, default, add_window_state)
        +_aggregate_window_state(name, state, n)
        +update()* 
        +_compute()*
        +pre_compute()
        +compute() / local_compute()
    }
    class Metric {
        <<torchmetrics>>
        +add_state
        +_sync_dist
        +reset
    }
    class WindowBuffer {
        +_buffers: Deque~Tensor~
        +aggregate_state(ws, cs, size)
    }
    class MetricsConfig {
        +rec_tasks
        +rec_metrics: Dict~RecMetricEnum, RecMetricDef~
        +rec_compute_mode
        +fused_update_limit
        +loss_aggregation
    }

    RecMetricModule <|-- OffloadedRecMetricModule
    OffloadedRecMetricModule <|-- CPUOffloadedRecMetricModule
    CPUOffloadedRecMetricModule <|-- ProcessIsolatedCPUOffloadedRecMetricModule
    RecMetricModule <|-- CPUCommsRecMetricModule
    RecMetricModule <|-- NoOpMetricModule
    RecMetricModule *-- RecMetricList
    RecMetricModule *-- MetricsConfig : 由 generate_metric_module 消费
    RecMetricList *-- RecMetric
    RecMetric *-- RecMetricComputation : _metrics_computations
    RecMetricComputation <|-- Metric
    RecMetricComputation *-- WindowBuffer
```

### 6.3 update / compute 时序（含分布式聚合）

```mermaid
sequenceDiagram
    autonumber
    participant T as Trainer (每 rank)
    participant MM as RecMetricModule
    participant RL as RecMetricList
    participant RM as RecMetric
    participant RC as RecMetricComputation
    participant WB as WindowBuffer
    participant PG as ProcessGroup

    T->>MM: update(model_out)  [metric_module.py:788]
    MM->>MM: _prepare_model_out_for_metrics
    MM->>MM: parse_task_model_outputs [model_utils.py:154]
    MM->>RL: update(predictions, labels, weights)
    RL->>RM: update(...) [rec_metric.py:1126]
    alt fused_update_limit > 0
        RM->>RM: 缓冲 N 次 → _fuse_update_buffers [796]
    end
    RM->>RC: update(predictions, labels, weights)
    RC->>RC: 本地 state += delta
    RC->>WB: _aggregate_window_state [461]
    WB-->>RC: window_state 滑动维护

    T->>MM: compute() [metric_module.py:894]
    MM->>RL: compute()
    RL->>RM: compute() [rec_metric.py:1155]
    RM->>RC: computation.compute()  ← torchmetrics _wrap_compute
    RC->>PG: _sync_dist(all_gather) [rec_metric.py:373]
    Note over RC,PG: fixed_shape / variable_shape / custom 三选一<br/>仅 rank0 或 compute_on_all_ranks 返回结果
    PG-->>RC: 全局 state
    RC-->>RM: List~MetricComputationReport~
    RM-->>MM: {key: value}（compose_metric_key）
    MM-->>T: DeferrableMetrics
```

---

## 7. 与其他模块的交互

【源码确认】基于全仓库 import 扫描：

| 方向 | 位置 | 说明 |
| --- | --- | --- |
| `models` → `datasets` | `torchrec/models/dlrm.py:14` | 仅 `Batch`，用于 `DLRMTrain` |
| `models` → `modules` | `dlrm.py:16-18`、`deepfm.py:15-16` | `LowRankCrossNet` / `EmbeddingBagCollection` / `MLP` / `DeepFM` / `FactorizationMachine` |
| `models` → `sparse` | `dlrm.py:19` | `KeyedJaggedTensor` / `KeyedTensor` |
| `models` → `distributed.test_utils` | `dlrm.py:15`、`deepfm.py:14` | `ModelInput`（仅两个 `*Wrapper` 用） |
| `datasets` → `sparse` / `streamable` | `criteo.py:37`、`utils.py:29-30` | `KeyedJaggedTensor`、`Pipelineable` |
| `datasets` → 外部 | `utils.py:255-264`、`criteo.py:49-57` | `iopath` `PathManager`（**可选依赖**，缺失时抛带 `pip install torchrec[datasets]` 提示的 `ImportError`） |
| `metrics` → `distributed` | `rec_metric.py:46-67` | `logging_handlers`（try/except 降级，`:46-62`）、`collective_utils.invoke_on_rank_and_broadcast_result`、`logging_utils.EventType`、`types.get_tensor_size_bytes` |
| `metrics` → `pt2` | `rec_metric.py:75` | `pt2_compile_callable` |
| `metrics` → `torchmetrics` | `rec_metric.py:43-44` | `Metric`、`gather_all_tensors` |

**被外部消费的方式**【源码确认】：

- `models`：`torchrec/distributed/test_utils/model_config.py:39-40`（分片测试）、`torchrec/inference/dlrm_predict.py:33`（推理打包）、`torchrec/distributed/benchmark/benchmark_zch/models/models/dlrmv2.py:18`、`examples/{golden_training,nvt_dataloader,ray,inference_legacy}/`。
- `datasets`：`torchrec/inference/{client,dlrm_predict,dlrm_packager}.py`、`benchmarks/ebc_benchmarks_utils.py:16-17`、`examples/retrieval/*`。
- `metrics`：`torchrec/distributed/benchmark/benchmark_train_pipeline.py:73`、`torchrec/distributed/benchmark/benchmark_zch/data/get_metric_modules.py:15-19`、`torchrec/distributed/test_utils/metric_config.py:15-21`、`examples/nvt_dataloader/train_torchrec.py:34`。

【设计推断】`metrics` 对 `torchrec.distributed.logging_handlers` 的 try/except 降级（`rec_metric.py:46-62`、`metric_module.py:38-75`）说明 metrics 模块被设计为**可随推理侧模型代码一起打包**（注释明说"这是针对 torch package 问题的安全措施"，`metric_module.py:39-42`），因此不能硬依赖 trainer 侧组件。

---

## 8. 异常处理与边界条件

### 8.1 models

| 位置 | 条件 | 行为 |
| --- | --- | --- |
| `dlrm.py:76-78` | EBC 为空 | `assert` |
| `dlrm.py:532-534` | 无 embedding 表 | `assert` |
| `dlrm.py:535-540` | 表间 `embedding_dim` 不一致 | `assert` |
| `dlrm.py:544-548` | `dense_arch_layer_sizes[-1] != D` | `ValueError` |
| `dlrm.py:418-419` | `OverArch` 层数 <= 1 | `ValueError` |
| `dlrm.py:734-740` / `:749-755` | Projection 分支末层非 D 倍数 | `ValueError` |
| `dlrm.py:206-207` / `:281-282` / `:369-370` | `F <= 0` | 直接返回 `dense_features`（降级而非报错） |
| `dlrm.py:601-602` | `compile_dense_path()` 重复调用 | 幂等 no-op |
| `deepfm.py:179-180` | `sparse_feature_names` 为空 | 直接返回 `dense_features` |
| `deepfm.py:299-307` | 无表 / 表间维度不一致 | `assert` |

### 8.2 datasets

| 位置 | 条件 | 行为 |
| --- | --- | --- |
| `utils.py:111-112` / `:174-175` | `train_perc` 不在 (0,1) | `ValueError` |
| `utils.py:249-250` | `LoadFiles` mode 非法 | `ValueError` |
| `utils.py:273-278` | pathname 非 str | `TypeError` |
| `utils.py:284-287` | `length == -1` 时调 `__len__` | `NotImplementedError` |
| `utils.py:297-301` | `num_workers > len(datapipes)` | `ValueError` |
| `utils.py:255-261` | iopath 缺失 | `ImportError`（带安装提示） |
| `criteo.py:421-424` | npy ndim != 2 | `ValueError` |
| `criteo.py:426-435` | `start_row` / `num_rows` 越界 | `ValueError`（带具体数值） |
| `criteo.py:805-813` | `stage` 为 val/test | 切第 0 个文件的前/后半 |
| `criteo.py:829-836` | `remainder < world_size` | 回退一整轮 `num_full_batches -= world_size` |
| `criteo.py:1010` | buffer 满或文件耗尽 | 产出 batch 并重置 buffer |
| `random.py:176-201` | `hash_sizes` / `ids_per_features` 长度 != keys | `assert` |

### 8.3 metrics

【源码确认】异常类型层次：`RecMetricException`（`rec_metric.py:210`）← `RecMetricValidationError`（`:214`）。

| 位置 | 条件 | 行为 |
| --- | --- | --- |
| `rec_metric.py:619-629` | FUSED 模式 + `fused_update_limit > 0` | `ValueError` |
| `rec_metric.py:662-665` | 本地窗口 < batch size | `ValueError` |
| `rec_metric.py:441-444` / `:464-467` | window 关闭时操作 window state | `RuntimeError` |
| `rec_metric.py:449` | window state 的 default 不是 Tensor | `assert` |
| `rec_metric.py:264-265` | 单次 update 超过整个窗口 | **保留最新一条**（防 NaN 退化） |
| `rec_metric.py:816` | fused buffer 里 WEIGHTS 为空 | `assert key == self.WEIGHTS`（唯一允许为空的 key） |
| `metric_module.py:392-397` | `MERGEABLE_RATIO` 缺分母 | `RecMetricException` |
| `metric_module.py:404-409` | 同一 step 内分母时有时无 | `RecMetricException` |
| `metric_module.py:472-473` | ratio 分母为 0 | `torch.where(denom>0, denom, 1)`（不用 clamp） |
| `metric_module.py:579-582` | `max/min_compute_interval` 非法 | `ValueError` |
| `metric_module.py:811-816` | 未 `set_under_micro_batching(True)` 就调 `update_micro_batch` | `RecMetricException` |
| `metric_module.py:1129-1130` | `RecMetricModule.async_compute()` | 直接抛 `RecMetricException`（不支持） |
| `metric_module.py:1161-1176` | `rec_tasks` 与 `rec_task_indices` 都填/都不填 | `ValueError` |
| `metric_module.py:1211-1212` | 未知 `StateMetricEnum` | `ValueError` |
| `metric_module.py:678-688` | debug 模式下输入含 NaN/Inf | `RecMetricValidationError`（带逐张量统计，`:227-235`） |
| `model_utils.py:59-71` | model_out 缺 label/prediction/weight key | `ValueError` |
| `model_utils.py:112-122` | labels/predictions/weights 元素数不一致 | `assert` |
| `auc.py:189-192` | `grouped_auc` + `fused_update_limit` | `RecMetricException` |
| `auc.py:318-324` | grouped 模式缺 `grouping_keys` | `RecMetricException` |
| `auc.py:73-80` | AUC 无信号 / 空张量 | 返回 **0.5** |
| `tower_qps.py:203-204` | `fused_update_limit > 0` | `RecMetricException` |
| `throughput.py:92-101` | `window_seconds < 1` / `warmup_steps < 1` | `ValueError` |
| `throughput.py:103-107` | `window_seconds > 2h` | clamp + warning |
| `throughput.py:293-331` | warmup 未结束或 time_lapse 为 0 | 只返回计数器，不报 throughput |
| `ne.py:29/43/58` | 概率为 0/1 或分母为 0 | `clamp(eta=1e-12)` |
| `calibration.py:29-31` / `ctr.py:27` | 分母 <= 0 | `torch.where` 返回 0 |
| `cpu_offloaded_metric_module.py:428-438` | 指标不支持 CPU 卸载 | `RecMetricException`（列出全部不支持的指标名） |

**输入校验策略**（`rec_metric.py:594-598`）：类属性 `allowed_nan_inputs` / `ignored_input_values` 是 `frozenset`，默认空。目前只有三个指标定制：`weighted_sum_predictions.py:95-96`（允许 predictions 为 NaN、忽略 labels）、`num_missing_labels.py:93-94` 与 `num_positive_samples.py:93-94`（允许 labels 为 NaN、忽略 predictions）。**Infinities 永远被拒绝**（`metric_module.py:632-640`）。注意这套校验**只在 `debug_mode=True` 时生效**（`:684-685`）。

---

## 9. 性能优化与设计取舍

### 9.1 models

| 优化 | 位置 | 取舍 |
| --- | --- | --- |
| Gram 矩阵 + 上三角 buffer 一次 bmm 完成全部 pairwise 交互 | `dlrm.py:189-193`、`:216-220` | 用 `(F+1)²` 的中间矩阵换掉 Python 循环；`triu_indices` 不 persistent，不进 checkpoint |
| `compile_dense_path()` CUDA Graph | `dlrm.py:573-609` | **只编译 dense 路径**：sparse lookup 形状动态，与 graph capture 不兼容（`:584-586`）。需调用方在模型已上 CUDA 后显式开启 |
| 稀疏路径保持 eager | `dlrm.py:584-586` | 放弃稀疏侧的 launch overhead 收益 |
| `collect_outputs` 的 `cudagraph_mark_step_begin` + clone | `cuda_graph_utils.py:109-112` | replay 写静态 buffer，不 clone 会被后续 replay 覆盖 |
| 合成 batch 直接在 device 上创建 | `cuda_graph_utils.py:84-89` | 注释"never CPU-then-.to(device)" |

### 9.2 datasets

| 优化 | 位置 | 取舍 |
| --- | --- | --- |
| KJT 元数据预计算（lengths/offsets/length_per_key/offset_per_key/index_per_key） | `criteo.py:838-856` | 依赖 Criteo"每特征恰好 1 个 ID"的特殊性；换成真 jagged 数据就失效 |
| `lengths` 复用一整块 `torch.ones` | `criteo.py:843-845` | 避免每 batch 分配；靠切片 `[:num_ids_in_batch]` 适配尾批 |
| `load_npy_range` 只读 header + seek + `fromfile` | `criteo.py:391-444` | 局部读，避免全量 `np.load`；`mmap_mode` 时改走 mmap |
| `get_shape_from_npy` 只读 header | `criteo.py:299-320` | 统计行数不需要读数据 |
| `get_file_row_ranges_and_remainder` 让每 rank 拿**连续**行区间 | `criteo.py:336-338` | "减少每个 rank 需要读的数据量，同时避免 seek" |
| 预生成并缓存 N 个随机 batch | `random.py:56-58`、`:69-71` | benchmark 时避免随机数开销；代价是内存与数据多样性（`num_generated_batches < 0` 可关闭） |
| dense 在预处理期做 log | `criteo.py:283-285` | "log 在运行时算很贵" |
| dense 用 `int32`、sparse 用 `int64` | `criteo.py:274-281` | 注释说明"PyTorch tensor 不支持 uint32，用 int64 省空间"；numpy 自动处理 >= 2³¹ 的 dense |
| 全量洗牌用单一大 `float32` 数组 | `criteo.py:594-651` | 简单但**内存峰值 = 整个训练集**；`shuffle_preproc_criteo.py` 需 2.5TB 磁盘（nvt README `:30`） |
| 多 worker 按文件分片 | `criteo.py:127-134` | 文件数 < worker 数时会不均衡（无显式报错） |
| `ParallelReadConcat` 按 worker 均分 datapipes | `utils.py:290-307` | 超过则报错而非降级 |

### 9.3 metrics

| 优化 | 位置 | 取舍 |
| --- | --- | --- |
| `_add_state` 自动派生 window state + `WindowBuffer` | `rec_metric.py:417-459` | 指标实现者零成本获得 window 指标；代价是每 state 一个 deque（`MAX_BUFFER_COUNT=1000`） |
| window 聚合走 `torch.library.custom_op` | `rec_metric.py:150-162` | 让 `torch.compile` 不因 Python 对象 graph break；代价是需要全局 handle registry（`WeakValueDictionary`） |
| fixed-shape sync（`assume_same_shape=True`） | `rec_metric.py:165-207`、`:359-408` | 省掉 all_gather 前的 shape 交换；需 justknobs 开关 + rank0 广播保证全局一致，且要求所有 state 都是定长 Tensor |
| 默认权重张量按 shape 缓存 | `rec_metric.py:840-845` | 避免每 step 分配全 1 张量；形状种类多时缓存会膨胀（无淘汰） |
| `fused_update_limit` 合并多次 update | `rec_metric.py:796-838` | 减少 kernel launch；**与 FUSED_TASKS 互斥**（`:619-629`），且 AUC 的 grouped 模式不支持（`auc.py:189-192`）、TowerQPS 不支持（`tower_qps.py:203-204`） |
| `_maybe_compile` / `@pt2_compile_callable` | `rec_metric.py:486-490`、`pt2/utils.py:162-182` | 按 `enable_pt2_compile` 惰性编译；AUC 显式 `@torch.compiler.disable`（`auc.py:257`）避免重编译风暴 |
| list state 先本地 `cat` 再单次 all_gather | `metric_module.py:987-1005` | N 次 collective → 1 次；对任意 reduction 函数都成立（不要求结合律） |
| `compute_interval_steps` 自适应 + `all_reduce(MAX)` | `metric_module.py:838-886` | 减少 compute 频率；`all_reduce` 保证各 rank 步调一致（否则 collective 会错位） |
| `EventLoggingHandler.n_batch_log_event(n=1000)` | `rec_metric.py:904-910`、`metric_module.py:785-787` | 采样上报，避免每 batch 打 Scuba；`_log_tensor_sizes` 标 `@torch.compiler.disable` |
| ZORM 双队列 + 专用 CUDA stream + pinned 内存 | `cpu_offloaded_metric_module.py:339-...`、`deferrable_metrics.py:58-124` | 把 metric 工作完全移出 trainer 关键路径；代价是语义依赖 batch 边界的指标必须 opt out，且 `DeferrableMetrics` 的 dict 式访问会阻塞 |
| worker 侧 micro-batching（K 个 job 合并） | `cpu_offloaded_metric_module.py:397-403` | 减少 PyBind 穿越；`SynchronizationMarker` 处停止 drain 保证快照一致 |
| `MetricStateSnapshot` 在入队前先 reduce | `metric_state_snapshot.py:47-55` | "Apply reductions BEFORE queuing to reduce memory footprint" |
| 进程隔离 + pinned 共享内存 ring | `cpu_offloaded_metric_process.py:9-16` | 连 GIL 都不抢；代价是 IPC 复杂度与进程生命周期管理 |

**总体取舍观察**【设计推断】：

1. **正确性优先于统一性**：宁可让 `RecMetric` 不继承 torchmetrics `Metric`、让 AUC 用 list state + 自定义 `_sync_dist`、让 `TowerQPS` 用 `max` 归约，也不强行把异构指标塞进同一套抽象。
2. **window 语义是"约等于"**：AUC 的手写窗口自带 "off by one potentially - keeping legacy behaviour" 注释（`auc.py:310`），`WindowBuffer` 的 `len > 1` 守卫也是"最接近的良定义答案"（`rec_metric.py:253-254`）。这说明 window 指标被定位为**趋势观测**而非精确统计。
3. **向后兼容被显式编码**：`load_state_dict_hook` 移除 `_trained_batches`（`metric_module.py:732-748`）、`__setstate__` 补齐缺失属性（`:690-696`）、`REC_METRICS_MAPPING` 要求 append-only（`:276-277`）、`getattr(metrics_config, ...)` 兼容旧配置子类（`:1271-1275`）。

---

## 10. 可扩展点 / 二次开发入口

### 10.1 新增模型

**方式 A：替换 DLRM 的交互层**（最小改动）

```python
class MyInteractionArch(nn.Module):
    def forward(self, dense_features, sparse_features):  # (B,D), (B,F,D)
        ...
        return out  # (B, X)

class MyDLRM(DLRM):
    def __init__(self, ...):
        super().__init__(...)                    # 复用 sparse_arch / dense_arch
        self.inter_arch = MyInteractionArch(...) # 覆盖
        self.over_arch = OverArch(in_features=X, layer_sizes=..., device=dense_device)
```

参考 `DLRM_DCN`（`dlrm.py:854-899`）与 `DLRM_Transformer`（`experimental/transformerdlrm.py:155-190`）。注意 `compile_dense_path()` 对子类同样有效（`dlrm.py:593-595`）。

**方式 B：全新模型**——复用 `SparseArch`（`dlrm.py:38`）/ `DenseArch`（`:116`）/ `OverArch`（`:394`）这些独立可用的积木，或直接用 `torchrec.modules` 的 `EmbeddingBagCollection` + `MLP`。

**必须满足的契约**：

- 训练入口返回 `(loss, (loss, logits, labels))`（`DLRMTrain.forward`，`:940-953`）——train pipeline 依赖这个形状；
- 分片测试/推理打包需要 `*Wrapper(model_input: ModelInput)` 形式（`:956-985`）。

### 10.2 新增数据集

**方式 A：TSV/CSV 流式**——实现 `row_mapper: Callable[[List[str]], Any]`，传给 `CriteoIterDataPipe`（`criteo.py:115-124`）或自己串 `LoadFiles` + `ReadLinesFromCSV`（`utils.py:230`、`:208`）。注意这条路径**不产出 KJT**，需要自己写 collate。

**方式 B：二进制 + rank 分片**——继承或参照 `InMemoryBinaryCriteoIterDataPipe`（`criteo.py:714`）。要点：

- 产出必须是 `Batch`（`utils.py:39`）以兼容 train pipeline；
- KJT 元数据尽量在 `__init__` 预计算（`criteo.py:838-856` 的模式）；
- rank 归属：当前实现用 `batch_idx % world_size == rank`（`:1011`），若要按连续行区间切分可启用 `_load_data_for_rank`（`:858-899`，**当前是死代码**）。

**方式 C：合成数据**——参照 `RandomRecDataset`（`random.py:124`），用于 benchmark / 单测。

**预处理脚本**——放到 `torchrec/datasets/scripts/`，复用 `BinaryCriteoUtils` 的静态方法（`criteo.py:197-711`）。若引入新外部依赖，遵循 `utils.py:255-261` 的"延迟 import + 友好 ImportError"模式。

### 10.3 新增指标

**标准流程**（README `:10-17` + `rec_metric.py:547-549`）：

1. **在 `metrics_namespace.py` 补枚举**：`MetricName`（`:39-109`）加指标名，`MetricNamespace`（`:116-178`）加命名空间；
2. **在 `metrics_config.py` 补 `RecMetricEnum`**（`:21-61`）；
3. **写 `XxxMetricComputation(RecMetricComputation)`**：
   - `__init__` 里用 `self._add_state(name, torch.zeros(self._n_tasks, dtype=torch.double), add_window_state=True, dist_reduce_fx="sum", persistent=True)` 声明状态；
   - 实现 `update(*, predictions, labels, weights, **kwargs)`：累加 state，并调 `self._aggregate_window_state(state_name, state_value, num_samples)`（`rec_metric.py:461-472`）；`num_samples` 推荐用 `self._window_num_samples(predictions, kwargs)`（`:474-484`）；
   - 实现 `_compute() -> List[MetricComputationReport]`，同时产出 `MetricPrefix.LIFETIME` 与 `MetricPrefix.WINDOW` 两条；
   - 若 state 是 list（如 AUC），覆写 `_sync_dist`（`auc.py:365-379`）并实现 `_init_states`（`:236-250`）；
   - 若能安全走 fixed-shape sync，置 `_use_fixed_shape_sync = True`（如 `ne.py:107`）；
   - 可选：`self._maybe_compile(get_xxx_states)`（`rec_metric.py:486-490`）编译 state 计算；
4. **写 `XxxMetric(RecMetric)`**：只设 `_namespace` 与 `_computation_class`（如 `calibration.py:111-114`）；
5. **注册到 `REC_METRICS_MAPPING`**（`metric_module.py:238-279`）——**必须 append 到末尾**（`:276-277` 注释：保持 checkpoint 索引稳定）；
6. **若语义依赖逻辑 batch 边界**，设 `supports_cpu_offloaded_metric_module = False`（`rec_metric.py:589-592`，参考 `session_pairwise_auc.py:373`）；
7. **若需要额外输入**（如 session id），覆写 `_get_task_required_inputs`（`rec_metric.py:734-737`，参考 `ndcg.py:474-488`、`recall_session.py:283-295`）或直接在 `__init__` 里 `self._required_inputs.add(...)`（`ndcg.py:468-472`）；
8. **配置化**：通过 `RecMetricDef.arguments`（`metrics_config.py:156`）传自定义参数，`_generate_rec_metrics` 会原样透传（`metric_module.py:1152-1158`）。

**自定义 MetricModule**——继承 `RecMetricModule` 并覆写 `_prepare_model_out_for_metrics`（`metric_module.py:750-759`）来适配非标准 model_out 格式；或继承 `OffloadedRecMetricModule`（`:1133-1138`）实现 `async_compute()`。

---

## 11. 关键源码索引

### 11.1 models

| 主题 | 位置 |
| --- | --- |
| `choose()` 组合数（Python 3.7 兼容） | `torchrec/models/dlrm.py:22-35` |
| `SparseArch` 构造（展平 feature_names） | `torchrec/models/dlrm.py:73-88` |
| `SparseArch.forward`（KJT→(B,F,D)） | `torchrec/models/dlrm.py:90-109` |
| `DenseArch`（MLP 封装） | `torchrec/models/dlrm.py:116-152` |
| `InteractionArch`（triu_indices buffer + bmm） | `torchrec/models/dlrm.py:186-222` |
| `InteractionDCNArch` | `torchrec/models/dlrm.py:265-290` |
| `InteractionProjectionArch`（双分支 bmm） | `torchrec/models/dlrm.py:346-391` |
| `OverArch`（末层无激活） | `torchrec/models/dlrm.py:411-439` |
| `DLRM.__init__`（约束校验 + over_in_features） | `torchrec/models/dlrm.py:520-571` |
| `DLRM.compile_dense_path()`（CUDA Graph） | `torchrec/models/dlrm.py:573-609` |
| `DLRM.forward` | `torchrec/models/dlrm.py:611-630` |
| `DLRM_Projection` 覆盖 inter/over | `torchrec/models/dlrm.py:708-777` |
| `DLRM_DCN` + `LowRankCrossNet` | `torchrec/models/dlrm.py:854-899` |
| `DLRMTrain`（loss 三元组） | `torchrec/models/dlrm.py:932-953` |
| `DLRMWrapper`（ModelInput 适配） | `torchrec/models/dlrm.py:956-985` |
| `SimpleDeepFMNN` 四段 | `torchrec/models/deepfm.py:20-353` |
| `InteractionTransformerArch` / `DLRM_Transformer` | `torchrec/models/experimental/transformerdlrm.py:18-190` |
| CUDA Graph replay 协议 | `torchrec/models/cuda_graph_utils.py:96-113` |

### 11.2 datasets

| 主题 | 位置 |
| --- | --- |
| `Batch`（`Pipelineable`） | `torchrec/datasets/utils.py:38-66` |
| `idx_split_train_val` / `rand_split_train_val` | `torchrec/datasets/utils.py:105-116` / `:150-181` |
| `ReadLinesFromCSV` / `LoadFiles` | `torchrec/datasets/utils.py:208-227` / `:230-287` |
| `ParallelReadConcat` + `_default_dp_selector` | `torchrec/datasets/utils.py:310-350` / `:290-307` |
| Criteo 列定义与常量 | `torchrec/datasets/criteo.py:60-78` |
| `CriteoIterDataPipe`（worker 分片 + row_mapper） | `torchrec/datasets/criteo.py:89-139` |
| `BinaryCriteoUtils.tsv_to_npys` | `torchrec/datasets/criteo.py:203-297` |
| `get_file_row_ranges_and_remainder` | `torchrec/datasets/criteo.py:322-389` |
| `load_npy_range`（header + seek） | `torchrec/datasets/criteo.py:391-444` |
| `sparse_to_contiguous`（频次阈值） | `torchrec/datasets/criteo.py:446-553` |
| `shuffle`（全量洗牌重切） | `torchrec/datasets/criteo.py:555-711` |
| `InMemoryBinaryCriteoIterDataPipe.__init__` | `torchrec/datasets/criteo.py:751-856` |
| KJT 元数据预计算 | `torchrec/datasets/criteo.py:838-856` |
| `_load_data_for_rank`（**未被调用**） | `torchrec/datasets/criteo.py:858-899` |
| `_shuffle_and_load_data_for_rank` | `torchrec/datasets/criteo.py:901-943` |
| `_np_arrays_to_batch`（KJT 构造） | `torchrec/datasets/criteo.py:945-980` |
| `__iter__`（buffer + rank 交错） | `torchrec/datasets/criteo.py:982-1047` |
| `RandomRecDataset` / `_generate_batch` | `torchrec/datasets/random.py:124-220` / `:77-121` |
| `movielens_20m` / `_join_with_movies` | `torchrec/datasets/movielens.py:80-106` / `:43-58` |
| NVT 变换链 | `torchrec/datasets/scripts/nvt/process_criteo_parquet.py:70-84` |

### 11.3 metrics

| 主题 | 位置 |
| --- | --- |
| `MetricComputationReport` | `torchrec/metrics/rec_metric.py:83-88` |
| `WindowBuffer` + custom op | `torchrec/metrics/rec_metric.py:218-269` / `:150-162` |
| fixed-shape sync 判定与广播 | `torchrec/metrics/rec_metric.py:165-207`、`:351-408` |
| `RecMetricComputation._add_state` | `torchrec/metrics/rec_metric.py:417-459` |
| `_aggregate_window_state` / `_window_num_samples` | `torchrec/metrics/rec_metric.py:461-472` / `:474-484` |
| `compute` / `local_compute` / `pre_compute` | `torchrec/metrics/rec_metric.py:517-525` / `:508-515` |
| `RecMetric.__init__`（窗口切分 + computation 装配） | `torchrec/metrics/rec_metric.py:600-708` |
| `_fused_tasks_iter` / `_unfused_tasks_iter` | `torchrec/metrics/rec_metric.py:741-769` / `:771-794` |
| fused update 缓冲与冲刷 | `torchrec/metrics/rec_metric.py:796-838` |
| `_update_fused` / `_update_unfused` | `torchrec/metrics/rec_metric.py:912-999` / `:1001-1097` |
| `RecMetric.update` / `compute` / `local_compute` | `torchrec/metrics/rec_metric.py:1125-1150` / `:1154-1165` / `:1167-1177` |
| `state_dict`（冲刷 fused buffer） | `torchrec/metrics/rec_metric.py:1215-1232` |
| `RecMetricList` | `torchrec/metrics/rec_metric.py:1238-1336` |
| `REC_METRICS_MAPPING`（append-only） | `torchrec/metrics/metric_module.py:238-279` |
| `_LossAccumulator`（stage/commit/reduce） | `torchrec/metrics/metric_module.py:329-475` |
| 输入 NaN/Inf 校验（debug only） | `torchrec/metrics/metric_module.py:600-688` |
| `RecMetricModule.update` / `update_micro_batch` | `torchrec/metrics/metric_module.py:785-801` / `:803-821` |
| `_adjust_compute_interval`（含 all_reduce MAX） | `torchrec/metrics/metric_module.py:838-886` |
| `RecMetricModule.compute` | `torchrec/metrics/metric_module.py:891-917` |
| `_get_metric_states`（list state 单次 all_gather） | `torchrec/metrics/metric_module.py:957-1020` |
| `get_pre_compute_states` / `load_pre_compute_states` | `torchrec/metrics/metric_module.py:1050-1083` / `:1104-1124` |
| `_generate_rec_metrics` / `generate_metric_module` | `torchrec/metrics/metric_module.py:1141-1193` / `:1220-1277` |
| `MetricsConfig` / `RecTaskInfo` / `RecComputeMode` | `torchrec/metrics/metrics_config.py:170-254` / `:75-86` / `:89-103` |
| `compose_metric_key` | `torchrec/metrics/metrics_namespace.py:221-233` |
| `parse_task_model_outputs` / `parse_model_outputs` | `torchrec/metrics/model_utils.py:154-195` / `:53-130` |
| NE（4 state + clamp 保护） | `torchrec/metrics/ne.py:22-228` |
| Calibration（2 state 极简样板） | `torchrec/metrics/calibration.py:26-114` |
| AUC（list state + 自定义窗口 + `_sync_dist`） | `torchrec/metrics/auc.py:161-383` |
| Tower QPS（max 归约） | `torchrec/metrics/tower_qps.py:36-137` |
| Throughput（deque 窗口 + 已知 bug 注释） | `torchrec/metrics/throughput.py:234-344` |
| `DeferrableMetrics` + 专用 stream DtoH | `torchrec/metrics/deferrable_metrics.py:127-305` / `:58-124` |
| ZORM 双队列设计 | `torchrec/metrics/cpu_offloaded_metric_module.py:339-469` |
| 进程隔离 worker | `torchrec/metrics/cpu_offloaded_metric_process.py:9-90` |

---

## 12. 待验证与未解决问题

### 12.1 任务书与仓库实际不一致（已核实）

【源码确认】以下文件在本仓库**不存在**：

| 任务书提到 | 实际情况 |
| --- | --- |
| `torchrec/models/masknet.py` | 不存在（全仓库无 `masknet` 命名文件） |
| `torchrec/models/random.py` | 应为 `torchrec/datasets/random.py` |
| `torchrec/models/dlrm.py` 中的 `DLRMV2` | `torchrec/models/dlrm.py` 只有 `DLRM` / `DLRM_Projection` / `DLRM_DCN`；`DLRMv2` 在 `torchrec/distributed/benchmark/benchmark_zch/models/models/dlrmv2.py:25`，是 `DLRM` + `DLRMTrain` 的 wrapper |
| `torchrec/metrics/cali.py` | 应为 `calibration.py` |
| `torchrec/metrics/serving_cali.py` | 应为 `serving_calibration.py` |
| `torchrec/metrics/num_positive.py` | 应为 `num_positive_samples.py` |
| `torchrec/metrics/f1.py` / `hamming.py` | 不存在（无 F1 / Hamming 实现） |

### 12.2 已确认的代码问题

1. **`InMemoryBinaryCriteoIterDataPipe._load_data_for_rank` 是死代码**【源码确认】
   `torchrec/datasets/criteo.py:858-899` 定义了完整的"按 rank 读连续行区间"逻辑（用 `get_file_row_ranges_and_remainder` + `load_npy_range`），但 `__init__`（`:789-803`）**从不调用它**——非 shuffle 分支直接 `np.load` 全部文件。这导致：
   - 类 docstring `:717-718` 的 "Each rank reads only the data for the portion of the dataset it is responsible for" 与实际行为不符；
   - 内存峰值 = 全量数据 × world_size；
   - `get_file_row_ranges_and_remainder` / `load_npy_range` 只被测试（`tests/test_criteo.py:167-175`）与这条死路径使用。
   【待验证】这是有意为之（例如 `_load_data_for_rank` 是历史遗留、当前统一改为 batch 交错）还是回归 bug，需上游确认。

2. **`RandomRecDataset.num_batches` 的 `if not None` 恒真**【源码确认】
   `torchrec/datasets/random.py:214`：`self.num_batches: int = cast(int, num_batches if not None else sys.maxsize)`。`not None` 恒为 `True`，因此 `num_batches=None` 时该属性就是 `None`，`__len__`（`:219-220`）返回 `None` 会让 `len()` 抛 `TypeError`；`__iter__`（`:216-217`）的 `itertools.islice(..., None)` 反而是合法的（表示无限）。【待验证】需运行确认 `num_batches=None` 时 `len(dataset)` 的实际行为。

3. **`RecMetricEnum` 与 `REC_METRICS_MAPPING` 不对齐**【源码确认】
   - `LOG_LOSS`（`metrics_config.py:27`）与 `SERVING_AE_LOSS`（`:49`）没有映射——前者是 `NEMetric(include_logloss=True)` 的副产物（`ne.py:199-221`），后者疑似废弃；
   - `GAUCMetric`（`gauc.py:262-265`）未注册，只能直接实例化。
   【设计推断】这三处都是"可从配置体系绕过"的缺口：`MetricsConfig` 里配 `RecMetricEnum.LOG_LOSS` 会在 `_generate_rec_metrics`（`metric_module.py:1179`）抛 `KeyError` 而非友好错误。

4. **`README.md` 对继承关系的描述与代码不符**【源码确认】
   `torchrec/metrics/README.md:6` 称 "RecMetric is inherited from TorchMetrics.Metrics"，但 `rec_metric.py:539` 是 `class RecMetric(nn.Module, abc.ABC)`。只有 `RecMetricComputation`（`:272`）继承 `torchmetrics.Metric`。代码里两处 TODO（`:617-618`、`:1267-1269`）确认这是**已知待办**而非笔误。

5. **`_window_num_samples` 未被所有指标采用**【源码确认】
   `rec_metric.py:474-484` 提供了统一的窗口样本数口径（默认 `predictions.shape[-1]`，可用 `num_samples` 覆盖），但只有 `calibration.py:82` / `ctr.py:78` / `mae.py:89` / `mse.py:136` / `ne.py:165` / `ne_positive.py:147` 使用它；其余 20+ 个指标仍直接写 `predictions.shape[-1]` 或 `labels.shape[-1]`（如 `weighted_avg.py:56`、`precision.py:112`）。【待验证】这是否会导致"带零权重 padding 列"的场景下各指标窗口大小不一致。

### 12.3 无法在本环境验证的事项

【待验证】本机 `import torchrec` 失败（缺 `fbgemm_gpu`，`torchrec/distributed/types.py:32`）且缺 `torchmetrics`，因此以下均未实测：

- DLRM 各变体的实际输出形状与数值；
- `compile_dense_path()` 的 CUDA Graph 加速比与数值一致性（需 GPU）；
- `InMemoryBinaryCriteoIterDataPipe` 在多 rank 下的 batch 划分与 `__len__` 正确性；
- `RecMetricModule` 的分布式 sync 路径（fixed_shape vs variable_shape）在真实 PG 上的选择；
- `CPUOffloadedRecMetricModule` / `ProcessIsolated...` 的队列行为与 GLOO all_gather；
- `_LossAccumulator` 在梯度累积下的 ratio 重组数值。

### 12.4 需要上游信息才能确认的设计意图

- `MetricsConfig.use_cpu_offloaded_rec_metric_module`（`metrics_config.py:226`）在 `generate_metric_module`（`metric_module.py:1220-1277`）中**没有被读取**——它由谁消费（推断是 `torchrec/distributed/test_utils/metric_config.py` 之类的调用方）。
- `RecMetricComputation.__init__` 接受 `fused_update_limit`（`rec_metric.py:307`）并传给父类，但 `RecMetricComputation` 本身不使用它（只有 `AUCMetricComputation` 从 kwargs 取出做互斥检查，`auc.py:185-192`）。
- `RecMetric._new_like`（`rec_metric.py:714-727`）在 `torchrec/metrics/` 内的唯一调用方是 `CPUCommsRecMetricModule._clone_rec_metrics`（`cpu_comms_metric_module.py:141`），用于克隆一套"不做自动 sync"的指标副本；`TowerQPSMetric` 覆写 `_get_new_like_kwargs`（`tower_qps.py:235-239`）以保留 `batch_size_stages`。**这条链路在 `metric_module.py` 的同步路径中不可见**，克隆出的副本如何与原实例共享/隔离状态需上游说明。
