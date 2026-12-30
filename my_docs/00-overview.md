# TorchRec 项目摸底（Phase 0）

> 分析基准：仓库根目录 `/data/ruiqinchen/torchrec`，以下所有结论均基于当前工作区实际源码。
> 标签约定：【源码确认】【运行验证】【设计推断】【待验证】。

---

## 1. 项目基本信息

| 项目 | 值 | 证据 |
| --- | --- | --- |
| 项目名 | TorchRec（PyTorch 领域库，面向推荐系统） | `README.MD:1-5` |
| 版本号 | `1.11.0a0` | `version.txt:1` |
| Git 分支 | `feat/learning` | `git rev-parse --abbrev-ref HEAD` |
| Commit SHA | `23ccabedeca70566e414a92d8586131fe6833283`（短 SHA `23ccabed`） | `git rev-parse HEAD` |
| HEAD 提交 | "Stop recompiling the capped Triton TBE forwards per batch size (#5326)" | `git log --oneline -1` |
| Tag | 无（`git describe --tags` 回退到短 SHA） | `git describe --tags --always` |
| 工作区状态 | 干净（`git status --porcelain` 无输出） | 实际执行 git 命令 |
| 许可证 | BSD-3-Clause | `LICENSE`、`setup.py` 中 `license="BSD-3"` |
| Python 要求 | `>=3.11`（分类器声明支持 3.11–3.15） | `setup.py:103`、`setup.py` classifiers |
| 平台 | 仅 Linux | `test_installation.py:26-28`（非 linux 抛 `EnvironmentError`） |
| 上游仓库 | `https://github.com/meta-pytorch/torchrec` | `setup.py` 中 `url=` |

【源码确认】`setup.py:20-46` 的版本生成逻辑：优先取环境变量 `BUILD_VERSION`，否则读 `version.txt`；若能取到 git SHA 且未设置 `OFFICIAL_RELEASE`，则追加 `+<sha7>`，并写入 `torchrec/version.py`（`_export_version`）。因此**源码构建出的版本号会带 commit 后缀**，与 `version.txt` 的 `1.11.0a0` 不完全一致。

---

## 2. 项目背景与定位：它解决什么问题

### 2.1 问题域

推荐系统模型与常规深度学习模型的关键差异在于**高基数类别型稀疏特征**：每个特征对应一张可能上亿行的 embedding 表，单表显存即可达数十 GB，远超单卡容量；同时这些表的访问是**稀疏、动态、长度可变**的（每个样本每个特征命中的 ID 数量不同）。

由此产生四类工程问题，TorchRec 逐一给出答案：

1. **模型放不下** → 需要把 embedding 表切分到多卡/多机（模型并行），并与稠密部分的数据并行混合。
2. **切分策略难选** → 需要一套自动规划器，根据拓扑、带宽、显存约束搜索分片方案。
3. **切分后通信昂贵** → 需要把稀疏特征（KJT）与 pooled 输出通过 all-to-all 高效交换，并与计算重叠。
4. **稀疏算子慢** → 需要融合 kernel（FBGEMM TBE）以及 optimizer 与反向融合。

【源码确认】`README.MD:5-11` 明确其定位："提供大规模推荐系统所需的稀疏与并行原语……支持跨多 GPU 分片的大 embedding 表模型的训练与推理"，并列举了 DLRM、Twitter the-algorithm-ml、Databricks 等使用方。

【源码确认】`README.MD` 引用论文的 BibTeX 摘要指出 TorchRec 帮助 Meta 的推荐平台"从 CPU 异步训练迁移到加速器上的全同步训练"——这是理解其设计取舍（同步 all-to-all、确定性规划、融合 optimizer）的关键背景。

### 2.2 核心能力清单（README 与源码交叉确认）

| 能力 | 源码落点 |
| --- | --- |
| 混合数据并行/模型并行原语 | `torchrec/distributed/model_parallel.py`（`DistributedModelParallel`） |
| 多种分片策略（DP/TW/RW/CW/TWRW/TWCW/Grid） | `torchrec/distributed/sharding/*.py`、`torchrec/distributed/types.py:142` `ShardingType` |
| 自动分片规划器 | `torchrec/distributed/planner/` |
| 流水线训练（H2D / input_dist / 计算重叠） | `torchrec/distributed/train_pipeline/train_pipelines.py` |
| FBGEMM 优化的 RecSys kernel | `torchrec/distributed/batched_embedding_kernel.py`、`torchrec/distributed/embedding_kernel.py` |
| 量化训练/推理与 C++ 推理 | `torchrec/quant/`、`torchrec/inference/` |
| RecSys 通用模块 | `torchrec/modules/` |
| 数据集（criteo / movielens） | `torchrec/datasets/` |
| 端到端示例（DLRM） | `torchrec/models/dlrm.py`、`examples/` |

---

## 3. 目录结构全景

### 3.1 仓库根目录

```mermaid
graph TD
    R[torchrec 仓库根] --> T[torchrec/ 库源码]
    R --> E[examples/ 端到端示例]
    R --> B[benchmarks/ 基准]
    R --> C[contrib/ 外部贡献模块]
    R --> D[docs/ Sphinx 文档]
    R --> TT[test/ C++ 测试]
    R --> TL[tools/ lint 工具]
    R --> RFC[rfc/ 设计提案]
    R --> CFG[setup.py / CMakeLists.txt / requirements*.txt / version.txt]
    R --> NB[*.ipynb 交互教程]
    R --> MY[my_docs/ 本次分析产出]
```

### 3.2 `torchrec/` 子模块与规模

规模数据来自对当前工作区 `*.py` 的实际统计（文件数 / 总行数）：

| 子模块 | 文件数 | 行数 | 角色 |
| --- | --- | --- | --- |
| `distributed/` | 384 | ~253,000 | **核心**：模型并行、分片、通信、规划、流水线、kernel |
| `metrics/` | 114 | ~44,400 | 推荐指标（NE/AUC/cali 等）与分布式聚合 |
| `experimental/` | 72 | ~24,600 | 实验特性（memory_plan、TPU 等） |
| `modules/` | 58 | ~23,000 | 建模原语（EBC/EC、feature processor、MLP/CrossNet 等） |
| `sparse/` | 29 | ~16,300 | JaggedTensor / KeyedJaggedTensor / KeyedTensor 与 Triton 内核 |
| `optim/` | 17 | ~4,900 | KeyedOptimizer、fused optimizer、裁剪、rowwise adagrad |
| `models/` | 12 | ~4,200 | DLRM 等参考模型 |
| `datasets/` | 24 | ~3,800 | criteo / movielens 数据加载 |
| `ir/` | 5 | ~3,000 | 模块 IR 序列化 |
| `quant/` | 6 | ~2,900 | 量化 EBC/EC |
| `inference/` | 16 | ~2,500 | 推理打包、预测、C++ server |
| `utils/` | 8 | ~1,100 | memory snapshot 重放、percentile logger 等 |
| `schema/` | 10 | ~1,600 | API schema 校验 |
| `fx/` | 4 | ~390 | 自定义 FX Tracer |
| `pt2/` | 3 | ~330 | PT2 兼容性检查 |
| `linter/` | 2 | ~640 | 自定义 lint 规则 |
| `test_utils/` | 4 | ~480 | 测试辅助 |
| `csrc/` | C++ | — | dynamic embedding C++ 实现 |
| 根级 `*.py` | 5 | 383 | `__init__.py`、`types.py`、`streamable.py`、`tensor_types.py`、`conftest.py` |

【源码确认】`distributed/` 占全库 Python 代码约 72%。下图按职责组织核心文件，箭头从使用方指向其依赖的模块，不表示执行顺序。

```mermaid
graph TD
    subgraph entry["入口层"]
        TP["train_pipeline/"]
        DMP["model_parallel.py<br/>DistributedModelParallel"]
    end
    subgraph planning["规划与分片器选择"]
        PL["planner/"]
        SP["sharding_plan.py<br/>get_default_sharders"]
    end
    subgraph modules["分片模块实现"]
        EB["embeddingbag.py"]
        EMB["embedding.py"]
        QE["quant_embedding.py<br/>quant_embeddingbag.py"]
    end
    subgraph contracts["契约层"]
        TY["types.py<br/>ShardedModule / ModuleSharder<br/>ShardingEnv"]
        ET["embedding_types.py"]
    end
    subgraph sharding["分片与通信层"]
        SH["sharding/ 各类策略"]
        ES["embedding_sharding.py"]
        DD["dist_data.py"]
        CO["comm_ops.py"]
    end
    subgraph compute["计算层"]
        EL["embedding_lookup.py"]
        BEK["batched_embedding_kernel.py"]
        EK["embedding_kernel.py"]
        QEK["quant_embedding_kernel.py"]
    end

    TP --> DMP
    DMP --> PL
    DMP --> SP
    DMP --> TY
    PL --> TY
    SP --> EB
    SP --> EMB
    SP --> QE

    EB --> SH
    EMB --> SH
    QE --> SH
    SH --> ES
    ES --> ET
    SH --> DD
    DD --> CO

    SH --> EL
    EL --> BEK
    BEK --> EK
    EL --> QEK
```

### 3.3 关键文件速查（按"要理解 X 就读 Y"组织）

| 想理解 | 入口文件 |
| --- | --- |
| 模型并行总入口 | `torchrec/distributed/model_parallel.py:403`（`DistributedModelParallel`） |
| 分布式抽象契约 | `torchrec/distributed/types.py`（`ShardingType:142`、`ShardedModule:1295`、`ModuleSharder:1504`、`ShardingEnv:974`） |
| 分片计划如何描述 | `torchrec/distributed/types.py:809`（`ParameterSharding`）、`torchrec/distributed/sharding_plan.py:49`（`get_default_sharders`） |
| 自动规划 | `torchrec/distributed/planner/planners.py:933`（`EmbeddingShardingPlanner.plan`） |
| 稀疏数据表达 | `torchrec/sparse/jagged_tensor.py`（`JaggedTensor` / `KeyedJaggedTensor` / `KeyedTensor`） |
| 建模原语 | `torchrec/modules/embedding_modules.py`（`EmbeddingBagCollection` / `EmbeddingCollection`） |
| 分片后模块 | `torchrec/distributed/embeddingbag.py:600`（`ShardedEmbeddingBagCollection`） |
| 计算内核 | `torchrec/distributed/batched_embedding_kernel.py`、`torchrec/distributed/embedding_lookup.py` |
| 通信原语 | `torchrec/distributed/comm_ops.py`、`torchrec/distributed/dist_data.py` |
| 训练流水线 | `torchrec/distributed/train_pipeline/train_pipelines.py` |
| 优化器融合 | `torchrec/optim/keyed.py`、`torchrec/optim/apply_optimizer_in_backward.py` |
| 推理与量化 | `torchrec/quant/embedding_modules.py`、`torchrec/inference/` |

---

## 4. 技术栈与主要依赖

### 4.1 语言与运行时

- **Python ≥ 3.11**（`setup.py:103`），CI 覆盖 3.11–3.14（`.github/workflows/unittest_ci.yml` 的 matrix）。
- **C++20**：`CMakeLists.txt` 中 `set(CMAKE_CXX_STANDARD 20)`，编译 `torchrec/csrc`；构建时强制 `-D_GLIBCXX_USE_CXX11_ABI=0`（`CMakeLists.txt`）。
- **CUDA / Triton**：`torchrec/sparse/triton_*.py`、`torchrec/distributed/triton_tbe/`。

### 4.2 关键依赖

| 依赖 | 版本要求 | 用途 |
| --- | --- | --- |
| `torch` | 夜间/发布版（README 要求与 fbgemm 通道匹配） | 基础框架、`torch.distributed`、autograd、FX、TorchScript |
| `fbgemm-gpu` | `>=1.4.0`（`requirements.txt`） | **核心**：TBE（Table Batched Embedding）融合 kernel、量化 kernel、SSD/UVM offload |
| `torchmetrics` | `==1.0.3` | 指标基类 |
| `tensordict` | — | 张量容器 |
| `torchx` | — | 分布式作业启动（README 的安装验证命令使用 `torchx run`） |
| `iopath` | 可选（`setup.py` extras `datasets`） | 数据集文件读取 |
| `numpy` / `pandas` | — | 数据处理 |
| `pyre-extensions` | — | 类型标注 |
| `hypothesis==6.70.1`、`parameterized`、`expecttest` | — | 测试 |
| `black` / `usort` / `ufmt` | black 24.2.0、usort 1.0.8 | 格式化（`.pre-commit-config.yaml`、`.lintrunner.toml`） |
| `scikit-build` / `cmake` | — | C++ 扩展构建 |

【源码确认】`install-requirements.txt` 仅 5 行（fbgemm-gpu、tensordict、torchmetrics、tqdm、pyre-extensions），即**安装态强依赖很少**，其余在 `requirements.txt` 中属于开发/测试依赖。

### 4.3 内部技术栈关键词

`torch.distributed`（ProcessGroup / all_to_all_single / reduce_scatter）、`ShardedTensor`、`DistributedDataParallel` / `FullyShardedDataParallel`、CUDA Stream/Event、`torch.fx` 自定义 Tracer、TorchScript（`torch.jit.script`）、`torch.compile`/PT2 检查、FBGEMM TBE、SSD/UVM cache、Triton 内核。

---

## 5. 核心入口与核心执行程序

### 5.1 库入口

【源码确认】`torchrec/__init__.py:9-31` 顶层只导出少量核心符号，说明"最小公共 API"的设计意图：

- `torchrec.distributed`、`torchrec.quant`（副作用导入）
- `torchrec.fx.tracer`
- `EmbeddingBagConfig` / `EmbeddingConfig` / `DataType` / `PoolingType`
- `EmbeddingBagCollection` / `EmbeddingBagCollectionInterface` / `EmbeddingCollection`
- `JaggedTensor` / `KeyedJaggedTensor` / `KeyedTensor`
- `Multistreamable` / `Pipelineable`

【源码确认】`torchrec/distributed/__init__.py:9-32` 的模块 docstring 是理解分布式层职责的一手说明：模型并行入口、集合通信封装、sharded 模块与 sharder、多种 compute kernel、流水线训练、量化支持；导出的关键符号包括 `DistributedModelParallel`、`TrainPipelineSparseDist`、`PrefetchTrainPipelineSparseDist`、`EvalPipelineSparseDist`、`ModuleSharder`、`ShardedModule`、`ShardingEnv`、`ShardingPlanner`、`ShardedTensor`、`ParameterSharding`。

### 5.2 典型执行程序（库的使用方式）

TorchRec 是**库**而非可执行程序，其"核心执行程序"体现为两类脚本：

1. **安装验证脚本** `test_installation.py`：构造随机 KJT + DLRM 模型 → `DistributedModelParallel` 包装 → `KeyedOptimizerWrapper` 优化 → 前向/反向；通过 `torchx run -s local_cwd dist.ddp -j 1x2 --script test_installation.py` 启动（`README.MD`）。它是理解"最小可用训练循环"的最短路径。
2. **示例程序** `examples/`：见下表。

| 示例目录 | 入口脚本 | 演示重点 |
| --- | --- | --- |
| `examples/golden_training/` | `train_dlrm.py`、`train_dlrm_data_parallel.py` | DLRM 训练（含数据并行基线） |
| `examples/retrieval/` | `two_tower_train.py`、`two_tower_retrieval.py`、`knn_index.py` | 双塔召回训练与 ANN 检索 |
| `examples/ray/` | `train_torchrec.py`、`compute_world_size.py` | Ray 上启动 TorchRec 训练 |
| `examples/nvt_dataloader/` | `nvt_binary_dataloader.py`、`train_torchrec.py` | NVIDIA Merlin 数据加载器集成 |
| `examples/prediction/` | `predict_using_torchrec.py` | 训练后推理预测 |
| `examples/inference_legacy/` | `dlrm_packager.py`、`dlrm_predict.py`、`dlrm_client.py` | 打包 + 预测服务 + 客户端 |
| `examples/zch/` | `main.py`、`sparse_arch.py` | Zero-Crash-Hash 稀疏架构 |
| `examples/bert4rec/` | `bert4rec_main.py`、`bert4rec_metrics.py` | 序列推荐模型 |
| `examples/transfer_learning/` | `train_from_pretrained_embedding.py` | 预训练 embedding 迁移 |
| `examples/sharding/` | `sharding.ipynb`、`uvm.ipynb` | 分片与 UVM offload 交互教程 |
| `examples/dlrm/` | `README.MD` | 指向外部 DLRM 仓库 |
| `examples/cloud_deployment/` | — | 云上部署说明（`examples/INTEGRATION_GUIDE.md`） |

### 5.3 基准与工具

- `benchmarks/ebc_benchmarks.py`、`benchmarks/ebc_benchmarks_utils.py`、`benchmarks/README.md`：EBC/DLRM embedding 基准（附结果图 `EBC_benchmarks_dlrm_emb.png`）。
- `benchmarks/cpp/dynamic_embedding/*`：C++ dynamic embedding 的 gbenchmark 基准（由 `CMakeLists.txt` 的 `BUILD_TEST` 选项引入 googletest/google-benchmark）。
- `tools/lint/`：`black_linter.py`、`usort_linter.py`、`pip_init.py`（`.lintrunner.toml` 调用）。
- `contrib/dynamic_embedding/`：带独立 `setup.py`/`CMakeLists.txt` 的动态 embedding 贡献模块。

---

## 6. 配置文件

| 文件 | 作用 |
| --- | --- |
| `version.txt` | 基础版本号 `1.11.0a0` |
| `setup.py` | 打包、版本注入（写 `torchrec/version.py`）、依赖与分类器 |
| `requirements.txt` | 开发/测试全量依赖 |
| `install-requirements.txt` | 安装态依赖（5 项） |
| `pyproject.toml` | 仅含 `[tool.usort]`（`first_party_detection = false`） |
| `CMakeLists.txt` | C++ 构建（TorchRec CXX、`torchrec/csrc`、可选 `BUILD_TEST`） |
| `torchrec/inference/CMakeLists.txt` | 推理 C++ server 构建 |
| `.pre-commit-config.yaml` / `.lintrunner.toml` | ufmt（black+usort）格式化与 lint |
| `.github/workflows/*.yml` | CI（见下） |
| `docs/source/conf.py` | Sphinx 文档（`pytorch_sphinx_theme2`） |

【源码确认】仓库中**没有**运行时 YAML/JSON 业务配置：TorchRec 的"配置"以 Python dataclass 形式存在（如 `EmbeddingBagConfig`、planner 的 `ParameterConstraints`、pipeline 参数），这是其作为库的设计取向。

---

## 7. 测试体系

- **单元测试**：当前工作区共 322 个 `test_*.py`（其中 315 个位于各模块的 `tests/` 目录），与源码同目录共置（`torchrec/<module>/tests/`）。
- **测试辅助**：`torchrec/test_utils/`、`torchrec/distributed/test_utils/`、`torchrec/*/test_utils/`（如 `torchrec/sparse/test_utils`、`torchrec/optim/test_utils`）。
- **pytest 配置**：`torchrec/conftest.py` 定义 `pytest_runtest_makereport` hook——当 PyTorch 构建缺少 TorchScript 时，把 `torch.jit` 相关的 `AttributeError` 失败降级为 skip（【源码确认】`torchrec/conftest.py:1-39`）。
- **C++ 测试**：`test/cpp/dynamic_embedding/*`（gtest），通过 `CMakeLists.txt` 的 `BUILD_TEST=ON` 构建。
- **安装冒烟测试**：`test_installation.py`（CPU / GPU 两种模式）。
- **API 兼容性测试**：`torchrec/schema/api_tests/`、`torchrec/schema/test_schema_utils.py`。
- **属性测试**：`hypothesis`（`requirements.txt` 固定 `6.70.1`）。

### CI 工作流（`.github/workflows/`）

| 工作流 | 说明 |
| --- | --- |
| `unittest_ci.yml` | CUDA 单测（matrix：cu126/cu130 × py311–py314） |
| `unittest_ci_cpu.yml` | CPU 单测 |
| `cpp_unittest_ci_cpu.yml` | C++ 单测（CPU） |
| `benchmark-nightly.yml` | 夜间基准 |
| `build-wheels-linux.yml` / `release_build.yml` / `build_dynamic_embedding_wheels.yml` | 构建 wheel（含 dynamic embedding） |
| `validate-binaries.yml` / `validate-nightly-binaries.yml` | 二进制校验 |
| `docs.yml` / `docs_preview.yml` | 文档构建与预览 |
| `pyre.yml` / `codeql.yml` | 静态类型检查与安全扫描 |
| `pre-commit.yaml` | 格式化检查 |

---

## 8. 构建与部署方式

1. **安装（推荐）**：按 `README.MD`，先装匹配的 `torch`（cu126 / cu130 / cpu 通道），再装同通道 `fbgemm-gpu`，最后 `pip install -r requirements.txt && python setup.py install develop`。
2. **源码构建 C++**：`cmake`（≥3.11）+ `find_package(Torch)`，C++20，ABI 固定 `_GLIBCXX_USE_CXX11_ABI=0`；`BUILD_TEST=ON` 时额外拉取 googletest v1.12.0 与 google-benchmark v1.5.6。
3. **打包**：`setup.py` 使用 `find_packages`，排除 `*tests`、`*test`、`examples`、`*benchmarks`、`*build`、`*rfc`（【源码确认】`setup.py:71-81`）。
4. **部署**：训练作业通过 `torchx`（`dist.ddp` 等组件）或 Ray（`examples/ray`）启动；推理通过 `torchrec/inference` 的 packager + `server.cpp` 或 `dlrm_predict.py` 提供服务。
5. **文档**：`docs/`（Sphinx，`docs/Makefile`、`docs/make.bat`），API 参考按模块拆分（`model-parallel-api-reference.rst`、`planner-api-reference.rst`、`modules-api-reference.rst`、`datatypes-api-reference.rst`、`inference-api-reference.rst`）。

---

## 9. 项目知识地图（后续文档的导航基线）

```mermaid
graph TD
    A[用户模型<br/>nn.Module + EBC/EC] --> B[DistributedModelParallel]
    B --> C[EmbeddingShardingPlanner<br/>生成 ShardingPlan]
    B --> D[ShardedModule 树<br/>ShardedEmbeddingBagCollection 等]
    D --> E[InputDist<br/>KJTAllToAll]
    E --> F[Lookup<br/>GroupedEmbeddingsLookup]
    F --> G[FBGEMM TBE Kernel<br/>+ fused optimizer]
    G --> H[OutputDist<br/>PooledEmbeddingsAllToAll]
    H --> I[KeyedTensor 输出]
    J[TrainPipelineSparseDist] -.重叠调度.-> E
    J -.重叠调度.-> G
    K[KeyedJaggedTensor] --> E
    L[KeyedOptimizer / CombinedOptimizer] --> G
```

各模块的深入分析见 `my_docs/modules/`，端到端流程见 `my_docs/workflows/`，专题见 `my_docs/topics/`。

---

## 10. 待验证与未解决问题

- 【待验证】当前分支 `feat/learning` 与上游 `main` 的差异未做系统性比对（仅确认 HEAD 提交涉及 Triton TBE 前向重编译与 memory plan）；若文档用于长期维护，建议记录与上游的 diff 范围。
- 【待验证】`torchrec/version.py` 在当前工作区是否存在（由 `setup.py` 构建时生成，未在仓库中跟踪）；`torchrec/__init__.py:27-31` 对其导入做了 `try/except ImportError` 兜底。
- 【待验证】各模块行数为本次统计脚本结果，未逐文件复核；仅用于规模导航，不作为精确指标。
- 【待验证】CI 的 GPU runner（`mt-l-x86aavx2-45-167-a10g-4`）为内部机型，OSS 环境无法复现 GPU 单测路径。
