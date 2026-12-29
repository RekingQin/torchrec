# TorchRec 工程实践指南

> 分析基准：仓库根目录 `/data/ruiqinchen/torchrec`，版本 `1.11.0a0`（`version.txt:1`），分支 `feat/learning`，commit `23ccabed`。
> 标签约定：【源码确认】【运行验证】【设计推断】【待验证】。所有 `path:line` 均来自本工作区实际读取。
> 本文只覆盖「工程侧」：安装、配置、测试、调试、Profiling、部署、CI/CD、版本兼容、代码规范。算法与模块语义见 `my_docs/modules/`、`my_docs/topics/`。

---

## 0. 全局速查：工程侧关键文件

| 关注点 | 入口文件 | 关键行 |
| --- | --- | --- |
| 构建入口（Python 包） | `setup.py` | `setup.py:52-126`（`main`） |
| 运行时依赖（完整） | `requirements.txt` | `requirements.txt:1-20` |
| wheel 安装依赖（精简） | `install-requirements.txt` | `install-requirements.txt:1-5` |
| C++ 构建 | `CMakeLists.txt` | `CMakeLists.txt:7-43` |
| 推理 C++ server 构建 | `torchrec/inference/CMakeLists.txt` | `torchrec/inference/CMakeLists.txt:7-63` |
| 安装冒烟测试 | `test_installation.py` | `test_installation.py:74-141` |
| pytest 全局行为 | `torchrec/conftest.py` | `torchrec/conftest.py:22-39` |
| 单测工具 | `torchrec/test_utils/__init__.py` | `torchrec/test_utils/__init__.py:33-187` |
| 分布式多进程测试 | `torchrec/distributed/test_utils/multi_process.py` | `multi_process.py:159-324` |
| 单进程/torchrun 入口 | `torchrec/distributed/test_utils/process_runner.py` | `process_runner.py:67-94`、`112-140` |
| 分布式日志 | `torchrec/distributed/logger.py` | `logger.py:113-179`、`198-309` |
| 事件日志（OSS 为 no-op） | `torchrec/distributed/logging_handlers.py` | `logging_handlers.py:52-171` |
| 显存快照重放 | `torchrec/utils/memory_snapshot_replay.py` | `memory_snapshot_replay.py:144-279` |
| 基准框架 | `torchrec/distributed/benchmark/base.py` | `base.py:1287-1384`、`1607-1673` |
| Planner 成本模型 | `torchrec/distributed/planner/constants.py`、`estimator/estimator.py` | `constants.py:16-50`、`estimator.py:1823-1932` |
| CI 编排 | `.github/workflows/*.yml` | 见第 7 节 |
| 代码规范 | `.pre-commit-config.yaml`、`.lintrunner.toml` | 见第 9 节 |
| 模块 docstring linter | `torchrec/linter/module_linter.py` | `module_linter.py:16`、`85-280` |
| API/Schema 兼容性测试 | `torchrec/schema/api_tests/`、`torchrec/schema/utils.py` | `utils.py:38-116` |
| PT2 编译期判定 | `torchrec/pt2/checks.py` | `checks.py:45-136` |
| 文档构建 | `docs/source/conf.py`、`docs/Makefile` | `conf.py:44-52`、`Makefile:5-20` |

---

## 1. 环境与安装

### 1.1 平台与 Python 版本

【源码确认】`test_installation.py:23-26` 在非 Linux 平台直接抛 `EnvironmentError`：

```python
if sys.platform not in ["linux", "linux2"]:
    raise EnvironmentError(
        f"Torchrec does not currently support {sys.platform}. Only linux is supported."
    )
```

【源码确认】`setup.py:103` 要求 `python_requires=">=3.11"`；`setup.py:113-125` 的 classifiers 声明支持 Python 3.11 / 3.12 / 3.13 / 3.14 / 3.15。

【源码确认】CI 实际覆盖矩阵（`unittest_ci.yml:50-68`、`unittest_ci_cpu.yml:49-67`）：3.11、3.12、3.13、3.14（GIL）、3.14（free-threaded）、3.15（GIL）、3.15（free-threaded）。也就是说 **free-threaded 构建只在 3.14/3.15 上被测试**。

【待验证】`docs/source/setup-torchrec.rst:26-31` 仍写着 "Python 3.9, 3.10, 3.11, 3.12" 与 "CUDA 11.8 / 12.1 / 12.4"，与 `setup.py:103` 的 `>=3.11` 和 CI 的 cu126/cu130 不一致——文档明显滞后于代码，**以 `setup.py` 与 CI 为准**。

### 1.2 依赖矩阵（torch / fbgemm-gpu 通道匹配）

TorchRec 的核心依赖只有两个重依赖：**PyTorch** 与 **FBGEMM-GPU**，且两者必须从**同一个 channel + 同一个 CUDA tag** 的 index 安装。

【源码确认】`README.MD:41-75` 给出三档通道（以 nightly 为例）：

```bash
# CUDA 12.6
pip install torch --index-url https://download.pytorch.org/whl/nightly/cu126
pip install fbgemm-gpu --index-url https://download.pytorch.org/whl/nightly/cu126

# CUDA 13.0
pip install torch --index-url https://download.pytorch.org/whl/nightly/cu130
pip install fbgemm-gpu --index-url https://download.pytorch.org/whl/nightly/cu130

# CPU
pip install torch --index-url https://download.pytorch.org/whl/nightly/cpu
pip install fbgemm-gpu --index-url https://download.pytorch.org/whl/nightly/cpu
```

【源码确认】CI 的通道选择逻辑（`unittest_ci.yml:180-186`）：

```bash
if [[ "${{ inputs.channel }}" = "release" ]]; then
  index_url=https://download.pytorch.org/whl/${{ matrix.cuda-tag }}
elif [ -z "${{ inputs.channel }}" ]]; then
  index_url=https://download.pytorch.org/whl/nightly/${{ matrix.cuda-tag }}
else
  index_url=https://download.pytorch.org/whl/${{ inputs.channel }}/${{ matrix.cuda-tag }}
fi
```

`workflow_dispatch` 可选 `release` / `nightly` / `test`（`unittest_ci.yml:31-40`），**默认（未指定 channel）走 nightly**。

【源码确认】**torchrec 与 torch 的版本映射规则**写在 `.github/scripts/validate_binaries.sh:9-20`：

```bash
# Auto version mapping: torchrec 1.X -> torch 2.(X+5)
# e.g. torchrec 1.4 -> torch 2.9, 1.5 -> 2.10, 1.6 -> torch 2.11
get_expected_torch_version() {
    local torchrec_ver="$1"
    local minor
    minor=$(echo "$torchrec_ver" | cut -d'.' -f2)
    ...
    echo "2.$((minor + 5))"
}
```

对本仓库 `version.txt = 1.11.0a0` → 期望 `torch 2.16.*`，且 `fbgemm_gpu` 版本前缀必须等于 `1.11.0a0`（`validate_binaries.sh:31-56`）。这条规则是 release 二进制校验的硬性断言。

【源码确认】`requirements.txt:4` 要求 `fbgemm-gpu>=1.4.0`；`install-requirements.txt:1-5` 只列 `fbgemm-gpu`、`tensordict`、`torchmetrics==1.0.3`、`tqdm`、`pyre-extensions`——即 **wheel 的 `install_requires` 故意不含 torch**（`setup.py:59-64` 读的就是这个文件），torch 由用户按通道自行安装。

【源码确认】开发/测试全量依赖（`requirements.txt:1-20`）：`black`、`click`、`cmake`、`fbgemm-gpu>=1.4.0`、`hypothesis==6.70.1`、`importlib-metadata`、`iopath`、`numpy`、`pandas`、`pyre-extensions`、`scikit-build`、`tensordict`、`torchmetrics==1.0.3`、`torchx`、`tqdm`、`usort`、`parameterized`、`PyYAML`、`psutil`、`expecttest>=0.3.0`。

【源码确认】`setup.py:105-109` 提供可选 extras：

```python
extras_require={
    # Optional dependencies for the example dataset loaders
    # (torchrec.datasets, e.g. Criteo/MovieLens file loading).
    "datasets": ["iopath"],
},
```

### 1.3 从源码安装

【源码确认】`README.MD:39-96` 的完整步骤：

```bash
# 1. 安装 pytorch（按 CUDA 版本选 index）
pip install torch --index-url https://download.pytorch.org/whl/nightly/cu126

# 2. clone
git clone --recursive https://github.com/meta-pytorch/torchrec
cd torchrec

# 3. 安装 FBGEMM（同一 index）
pip install fbgemm-gpu --index-url https://download.pytorch.org/whl/nightly/cu126

# 4. 其余依赖
pip install -r requirements.txt

# 5. 安装 TorchRec
python setup.py install develop

# 6. 冒烟测试（GPU 2 卡）
torchx run -s local_cwd dist.ddp -j 1x2 --gpu 2 --script test_installation.py
# CPU
torchx run -s local_cwd dist.ddp -j 1x2 --script test_installation.py -- --cpu_only
```

【源码确认】`setup.py:20-44` 的版本生成逻辑值得注意：

```python
def _get_version():
    try:
        cmd = ["git", "rev-parse", "HEAD"]
        sha = subprocess.check_output(cmd, cwd=str(ROOT_DIR)).decode("ascii").strip()
    except Exception:
        sha = None

    if "BUILD_VERSION" in os.environ:
        version = os.environ["BUILD_VERSION"]
    else:
        with open(os.path.join(ROOT_DIR, "version.txt"), "r") as f:
            version = f.readline().strip()
        if sha is not None and "OFFICIAL_RELEASE" not in os.environ:
            version += "+" + sha[:7]
    ...
```

即：**源码安装得到的版本号会带 `+<sha7>` 后缀**（如 `1.11.0a0+23ccabe`），除非设置 `OFFICIAL_RELEASE`。`release_build.yml:90-91` 正是用 `OFFICIAL_RELEASE: 1` 来产出干净版本号。版本号被写入 `torchrec/version.py`（`setup.py:40-44` `_export_version`）。

【源码确认】`setup.py:71-81` 的 `find_packages` 排除了 `*tests`、`*test`、`examples`、`*examples.*`、`*benchmarks`、`*build`、`*rfc`——**测试与示例不会进 wheel**。

### 1.4 C++ 部分如何构建

TorchRec 的 Python wheel **不含**任何编译产物；C++ 部分（TDE / dynamic embedding）是独立 CMake 工程，需要手工构建。

【源码确认】顶层 `CMakeLists.txt:7-43`：

```cmake
cmake_minimum_required(VERSION 3.11.0 FATAL_ERROR)
project(TorchRec LANGUAGES CXX C)
find_package(Torch REQUIRED)
set(CMAKE_CXX_STANDARD 20)
include(FetchContent)
option(BUILD_TEST "Build C++ test binaries (need gtest and gbenchmark)" OFF)
add_definitions("-D_GLIBCXX_USE_CXX11_ABI=0")
add_subdirectory(torchrec/csrc)
if (BUILD_TEST)
    FetchContent_Declare(googletest GIT_REPOSITORY ... GIT_TAG v1.12.0)
    FetchContent_Declare(google_benchmark GIT_REPOSITORY ... GIT_TAG v1.5.6)
    ...
    enable_testing()
    add_subdirectory(benchmarks/cpp)
    add_subdirectory(test/cpp)
endif()
```

【源码确认】注意 `CMakeLists.txt:20` 的 `add_definitions("-D_GLIBCXX_USE_CXX11_ABI=0")`——**默认使用旧 C++11 ABI**（与 conda 安装的 libtorch 默认行为一致，见 `contrib/dynamic_embedding/CMakeLists.txt:29` 的注释 "libtorch installed by conda is not use it by default"）。**这是 ABI 不匹配问题最常见的根因**。

【源码确认】C++ 目标的实际构建（`cpp_unittest_ci_cpu.yml:63-70`）：

```bash
mkdir cpp-build
cd cpp-build
conda run -n build_binary cmake \
    -DBUILD_TEST=ON \
    -DBUILD_REDIS_IO=ON \
    -DCMAKE_PREFIX_PATH=/opt/conda/envs/build_binary/lib/python3.11/site-packages/torch/share/cmake ..
conda run -n build_binary make -j
conda run -n build_binary ctest -V .
```

注意 `-DBUILD_REDIS_IO=ON` 是**开启 Redis IO 插件**（`torchrec/csrc/dynamic_embedding/CMakeLists.txt:18-20` 条件 `add_subdirectory(details/redis)`），CI 同时启了 `redis-server`（`cpp_unittest_ci_cpu.yml:61-62`）。

【源码确认】C++ 测试清单（`test/cpp/dynamic_embedding/CMakeLists.txt:7-17`）：`bits_op_test`、`naive_id_transformer_test`、`random_bits_generator_test`、`mixed_lfu_lru_strategy_test`、`notification_test`，以及 `BUILD_REDIS_IO` 下的 `redis` 子目录。

【源码确认】`contrib/dynamic_embedding` 是独立的 scikit-build 包（`contrib/dynamic_embedding/setup.py:48-60`），它会：

- 自动探测 `nvcc`（`setup.py:18-37`），找不到就 `raise RuntimeError`；
- 传 `-DTDE_TORCH_BASE_DIR=<torch 目录>`（`setup.py:54`），而 `contrib/dynamic_embedding/CMakeLists.txt:9-17` 明确要求该变量，否则 `FATAL_ERROR`；
- 默认 `-DTDE_WITH_TESTING=OFF`（`setup.py:55`）；`contrib/dynamic_embedding/CMakeLists.txt:26` 的默认值是「作为顶层工程时 ON」。

【源码确认】推理 C++ server 是**另一套**独立 CMake（`torchrec/inference/CMakeLists.txt`），且**当前状态是不可直接使用的**：它 `include(/home/paulzhan/grpc/examples/cpp/cmake/common.cmake)`（`:11`）并硬编码 `/home/paulzhan/torchrec/...` 的 proto 路径（`:15`）。这是个人开发机路径残留。正确步骤见 `torchrec/inference/README.md:50-66`。

### 1.5 常见安装坑

| 症状 | 根因 | 定位 | 处置 |
| --- | --- | --- | --- |
| `ModuleNotFoundError: No module named 'fbgemm_gpu'` | 未装 FBGEMM，或装到了另一个 venv | `torchrec/distributed/types.py:32` 处 import 失败 | 从与 torch **相同** index 安装 fbgemm-gpu |
| `undefined symbol: ...cxx11...` / `_GLIBCXX_USE_CXX11_ABI` 链接错误 | torch 与 TDE/自建 C++ 扩展的 C++11 ABI 标志不一致 | `CMakeLists.txt:20`（默认 `=0`） | 用 `-DTDE_WITH_CXX11_ABI=ON`（`contrib/dynamic_embedding/CMakeLists.txt:29-34`）或改 `-D_GLIBCXX_USE_CXX11_ABI=1` 与 torch 对齐 |
| fbgemm 运行时报找不到 `libnvrtc.so` | `LD_LIBRARY_PATH` 未含 CUDA lib | `.github/scripts/install_libs.sh:13-16`、`validate_binaries.sh:150-155` | `conda env config vars set LD_LIBRARY_PATH="/usr/local/lib:${CUDA_HOME}/lib64:${CONDA_PREFIX}/lib:..."` |
| Inductor 编译模块报缺 `GLIBCXX_3.4.32` | runner 的 `/lib64/libstdc++` 太旧 | `unittest_ci_cpu.yml:167-174` | `conda install -c conda-forge "libstdcxx>=14"` 并 `LD_PRELOAD=$prefix/lib/libstdc++.so.6` |
| 版本号带 `+23ccabe` 与期望不符 | 未设 `OFFICIAL_RELEASE` | `setup.py:32-33` | 打包发布时设 `OFFICIAL_RELEASE=1`（`release_build.yml:91`） |
| torchrec 装上后 `import torchrec` 报缺 `iopath` | datasets extras 未装 | `setup.py:105-109` | `pip install torchrec[datasets]` 或 `pip install iopath` |
| 通道不匹配（torch nightly + fbgemm release） | 两个 index 混用 | `unittest_ci.yml:180-199` | 统一 `--index-url`，并 `python -c "import torch, fbgemm_gpu"` 双方校验 |
| free-threaded Python 下 C 扩展异常 | 3.13t/3.14t/3.15t 尚在预发布 | `unittest_ci_cpu.yml:102-106` | 3.15 需要 `conda-forge/label/python_rc` 通道 |

【运行验证】本工作区当前环境 `torch 2.9.1+cu128`，**未安装 `fbgemm_gpu`**，因此：

```
$ python -m pytest torchrec/modules/tests/test_embedding_modules.py -q
ImportError while loading conftest '/data/ruiqinchen/torchrec/torchrec/conftest.py'.
torchrec/distributed/types.py:32: in <module>
    from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
E   ModuleNotFoundError: No module named 'fbgemm_gpu'
```

**本仓库在当前环境无法运行任何 Python 测试**——这是评估「跑测试」这一步时的首要前置条件。

---

## 2. 配置管理

【设计推断】TorchRec **没有运行时配置文件**（无 YAML/JSON 配置加载器作为公共 API）。配置以 Python `dataclass` 的形式存在于代码中，由调用方直接构造。唯一的例外是 benchmark 目录下的 YAML（`torchrec/distributed/benchmark/yaml/*.yml`，共 40+ 个预设，见 `run_benchmarks.sh:21-22`），但它只是**基准脚本的输入**，不是框架级配置。

### 2.1 表级配置：`BaseEmbeddingConfig` 及其子类

【源码确认】`torchrec/modules/embedding_configs.py:378-456` 定义 `BaseEmbeddingConfig`，字段（`:411-434`）：

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `num_embeddings` | `int` | 必填 | 表行数 |
| `embedding_dim` | `int` | 必填 | embedding 维度 |
| `name` | `str` | `""` | 表名（planner constraint 的 key） |
| `data_type` | `DataType` | `DataType.FP32` | 权重精度 |
| `feature_names` | `List[str]` | `[]` | 映射到该表的特征名 |
| `weight_init_max/min` | `Optional[float]` | `None` | 默认 `±sqrt(1/num_embeddings)`（`:436-445`） |
| `num_embeddings_post_pruning` | `Optional[int]` | `None` | 推理剪枝后行数 |
| `init_fn` | `Optional[Callable]` | `None` | `__post_init__` 默认 `uniform_(a=min, b=max)`（`:448-455`） |
| `need_pos` | `bool` | `False` | position-weighted 表用于 RW 分片 |
| `input_dim` | `Optional[int]` | `None` | 特例处理 |
| `total_num_buckets` | `Optional[int]` | `None` | 全局 bucket 数 |
| `use_virtual_table` | `bool` | `False` | 虚拟表（内存动态物化） |
| `virtual_table_eviction_policy` | `Optional[VirtualTableEvictionPolicy]` | `None` | 虚拟表淘汰策略（定义于 `:181`） |
| `enable_embedding_update` | `bool` | `False` | 训练期写回 |
| `stash_weights` | `bool` | `False` | 权重 stash |
| `grouped_int4_group_size` | `int`（kw-only） | `0` | INT4 虚拟表分组量化粒度，0 表示 rowwise |
| `kv_zch_gpu_bucket_wise` | `bool`（kw-only） | `False` | ZCH GPU bucket-wise |

三个子类：

- `EmbeddingTableConfig`（`:461-467`）：额外 `pooling` / `is_weighted` / `has_feature_processor` / `embedding_names`；注释标注 "will be deprecated after migration"。
- `EmbeddingBagConfig`（`:469-480`）：只加 `pooling: PoolingType = PoolingType.SUM`。
- `EmbeddingConfig`（`:482-486`）：无额外字段（序列 embedding 用）。

【源码确认】典型用法（`test_installation.py:83-91`）：

```python
configs = [
    EmbeddingBagConfig(
        name=f"table{id}",
        embedding_dim=64,
        num_embeddings=num_embeddings,
        feature_names=[f"feature{id}"],
    )
    for id in range(num_sparse)
]
```

【源码确认】`PoolingType` 定义于 `torchrec/modules/embedding_configs.py:33`；`QuantConfig` 是 NamedTuple（`:489-493`），含 `activation` / `weight` observer 与 `per_table_weight_dtype`。

### 2.2 Planner 侧：`Topology` / `ParameterConstraints` / `PlannerConfig`

【源码确认】`Topology`（`torchrec/distributed/planner/types.py:986-1080`）：

```python
def __init__(
    self,
    world_size: int,
    compute_device: str,
    hbm_cap: Optional[int] = None,
    ddr_cap: Optional[int] = None,
    ssd_cap: Optional[int] = None,
    local_world_size: Optional[int] = None,
    pod_size: Optional[int] = None,
    hbm_mem_bw: float = HBM_MEM_BW,
    ddr_mem_bw: float = DDR_MEM_BW,
    ssd_mem_bw: float = SSD_MEM_BW,
    hbm_to_ddr_mem_bw: float = HBM_TO_DDR_MEM_BW,
    intra_host_bw: float = INTRA_NODE_BANDWIDTH,
    inter_host_bw: float = CROSS_NODE_BANDWIDTH,
    bwd_compute_multiplier: float = BWD_COMPUTE_MULTIPLIER,
    custom_topology_data: Optional[CustomTopologyData] = None,
    weighted_feature_bwd_compute_multiplier: float = WEIGHTED_FEATURE_BWD_COMPUTE_MULTIPLIER,
    uneven_sharding_perf_multiplier: float = 1.0,
    generalized_comms_bandwidths: Optional[GeneralizedCommsBandwidth] = None,
    created_by_factory: bool = False,
) -> None:
```

【源码确认】`compute_device` 只允许 `"cpu" | "cuda" | "mtia" | "tpu"`（`:1021-1027` 断言）；`pod_size > world_size` 会抛 `ValueError`（`:1028-1031`）。默认容量常量（`torchrec/distributed/planner/constants.py:24-26`）：`HBM_CAP=32GB`、`DDR_CAP=128GB`、`SSD_CAP=2TB`；默认带宽（`:16-32`）：`INTRA_NODE_BANDWIDTH=600GB/s`、`CROSS_NODE_BANDWIDTH=12.5GB/s`、`HBM_MEM_BW=897GB/s`、`DDR_MEM_BW=51GB/s`、`SSD_MEM_BW=100MB/s`、`HBM_TO_DDR_MEM_BW=32GB/s`；`BWD_COMPUTE_MULTIPLIER=2`（`:41`，注释 "empirical studies"）。

【源码确认】`ParameterConstraints`（`planner/types.py:1645` 起）关键字段：`sharding_types`、`compute_kernels`、`min_partition`、`pooling_factors`、`num_poolings`、`batch_sizes`、`is_weighted`、`cache_params`、`enforce_hbm`、`stochastic_rounding`、`bounds_check_mode`、`feature_names`、`output_dtype`、`device_group`、`key_value_params`、`use_virtual_table`、`quantized_weight_dtype`、`num_twrw_groups`。

【源码确认】benchmark YAML 里的最小 constraints 例子（`torchrec/distributed/benchmark/yaml/base_pipeline_light.yml:38-41`）：

```yaml
PlannerConfig:
  pooling_factors: [10.0]  # Must match ModelInputConfig.feature_pooling_avg
  additional_constraints:
    large_table:
      sharding_types: [column_wise]
```

【源码确认】`PlannerConfig`（`planner/types.py:2332` 起）是「plan-affecting knobs」，字段包括 `planner_variant`、`storage_reservation_policy`、`storage_reservation_percentage`、`proposer_type` / `proposer_config`、`partitioner_type`、`use_hardware_based_compute`、`use_hardware_based_bandwidth`、`bwd_compute_multiplier`、`manifold_path`、`debug`、`timeout_seconds`、`pipeline_type`、`dense_tensor_estimate`、`balance_modules`、`partitioner_sort_by`、`memory_balanced_*`、`performance_model`、`model_base_bytes`、`parameter_multiplier`（默认 `6.0`）、`home_sku`、`reserve_module_terms`。注释明确它是「可序列化、可 hash 的数据」，会进 `request_hash` / cache key。

【源码确认】`EmbeddingShardingPlanner` 构造（`planner/planners.py:805-823`）默认参数：

```python
topology=None, batch_size=None, enumerator=None, storage_reservation=None,
proposer=None, partitioner=None, performance_model=None, stats=None,
constraints=None, debug=True, callbacks=None, timeout_seconds=None,
plan_loader=None, key_value_l1_booking=KeyValueL1Booking.PER_SHARD
```

注意 `debug: bool = True`（**默认打开**）。默认 proposer 列表（`:848-853`）：`GridSearchProposer()`、`GreedyProposer()`、`GreedyProposer(use_depth=False)`、`UniformProposer()`；默认 partitioner `GreedyPerfPartitioner()`（`:845`）；默认 perf model `NoopPerfModel(topology=...)`（`:855-859`）。

### 2.3 DMP 与 pipeline 参数

【源码确认】`DistributedModelParallel.__init__`（`torchrec/distributed/model_parallel.py:448-459`）：

```python
module, env=None, device=None, plan=None, sharders=None,
init_data_parallel=True, init_parameters=True,
data_parallel_wrapper=None, model_tracker_configs=None,
skip_data_parallel_grad_sync=False
```

不传 `plan` 时会自动构造 planner 并 `collective_plan`（`:517-531`），且 topology 取 `local_world_size=get_local_size(world_size)`、`pod_size=get_topology_domain_multiple()`。

【源码确认】`TrainPipelineSparseDist.__init__`（`train_pipeline/train_pipelines.py:776-797`）的关键开关：

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `execute_all_batches` | `True` | dataloader 耗尽后跑完 pipeline 中剩余 batch |
| `apply_jit` | `False` | 对非 pipelined 模块 `torch.jit.script` |
| `context_type` | `TrainPipelineContext` | 上下文类型 |
| `pipeline_postproc` | `False` | 允许 pipeline 检查 postproc 模块可否安全前移 |
| `custom_model_fwd` | `None` | 自定义 forward |
| `dmp_collection_sync_interval_batches` | `1` | 2D sharding 下 DMP 同步间隔，`None` 关闭 |
| `enqueue_batch_after_forward` | `False` | — |
| `enable_inplace_copy_batch` | `False` | — |
| `free_features_storage_early` | `False` | input_dist permute 后立即释放原始 KJT storage |
| `clear_data_dist_inputs` | `False` | — |
| `async_inplace_copy` / `async_next_batch` | `False` | — |
| `skip_batch_record_stream` | `False` | 用一次 memcpy-stream wait 替代逐 tensor `record_stream` |

【源码确认】pipeline 家族（`train_pipelines.py`）：`TrainPipelineSparseDist`（`:733`）、`TrainPipelineSparseDistLite`（`:1587`）、`TrainPipelineFusedSparseDist`（`:1807`）、`TrainPipelineSemiSync`（`:2198`）、`TrainPipelineSparseDistCompAutograd`（`:3617`）。

### 2.4 `fused_params`

【源码确认】`fused_params` 是 `Optional[Dict[str, Any]]`，出现在 `ShardedEmbeddingTable`（`torchrec/distributed/embedding_types.py:324`）与 `GroupedEmbeddingConfig`（`:335`），由 sharder 构造时传入（`BaseEmbeddingSharder.__init__` 在 `:741-746` 做 `copy.deepcopy`）。

【源码确认】TorchRec 内部识别的「私有」fused param 键（`torchrec/distributed/fused_params.py:18-59`），它们**不会**下传给 FBGEMM TBE（`tbe_fused_params` 在 `:161-191` 逐个 pop）：

```
__register_tbes_in_named_modules        FUSED_PARAM_REGISTER_TBE_BOOL
__register_quant_state_dict_split_scale_bias
__register_tbe_row_alignment
__register_tbe_bounds_check_mode
__register_enable_fs_2d_async_allgather
__register_lengths_to_offsets_lookup
__register_is_device_ro
__use_cpu_kjt_for_fx_tracing
__nobag_max_bag_len
checkpoint_load_concat_on_cpu
__register_ssd_table_list / __register_is_ssd_table
embedding_table_index_type / embedding_table_offset_type
__dp_tables_use_rowwise_adagrad
```

【设计推断】因此 `fused_params` 是一个**双层结构**：TorchRec 自己的控制键（前缀 `__`）+ 直接透传给 FBGEMM TBE 的键（如 `cache_load_factor`，见 `planner/shard_estimators.py:188-190` 的注释 "TODO: remove after deprecating fused_params in sharder"）。

### 2.5 `CacheParams` / `KeyValueParams`

【源码确认】`CacheParams`（`torchrec/distributed/types.py:656-712`）字段：`algorithm`（`CacheAlgorithm`，LRU/LFU）、`load_factor`、`reserved_memory`、`precision`、`prefetch_pipeline`、`stats`（`CacheStatistics`）、`multipass_prefetch_config`（`MultiPassPrefetchConfig`）。实现了 `stable_fingerprint()`（`:683-699`）与 `__hash__`（`:701-711`）——因为会进 planner 的请求哈希。

【源码确认】`KeyValueParams`（`torchrec/distributed/types.py:720-790`）用于 SSD TBE / PS：`ssd_storage_directory`（支持 `@local_rank` 占位）、`ssd_rocksdb_write_buffer_size`、`ssd_rocksdb_shards`、`gather_ssd_cache_stats`、`stats_reporter_config`、`use_passed_in_path`、`l2_cache_size`（GB）、`max_l1_cache_size`（MB）、`enable_async_update`、`bulk_init_chunk_size`、`lazy_bulk_init_enabled`、`enable_raw_embedding_streaming`、`res_store_shards`、`kvzch_tbe_config`、`load_ckpt_without_opt`，以及 PS 段 `ps_hosts`、`ps_client_thread_num`、`ps_max_key_per_request`、`ps_max_local_index_length`、`ssd_rocksdb_stats_dump_period_sec`。

---

## 3. 测试体系

### 3.1 组织方式

【源码确认】每个子包下有 `tests/` 目录（`torchrec/datasets/tests`、`torchrec/distributed/tests`、`torchrec/modules/tests` 等）；`torchrec/distributed/tests` 下有 100+ 个 `test_*.py`。命名约定清晰：

- **GPU-only 测试**：文件名带 `_gpu` 后缀，如 `test_collective_utils_gpu.py`、`test_deferrable_metrics_gpu.py`、`test_mc_modules_gpu.py`（`unittest_ci_cpu.yml:177-185` 逐一 `--ignore`）。
- **backend 变体**：`test_model_parallel_nccl.py` / `test_model_parallel_gloo.py` 只是给基类设 `backend`（`torchrec/distributed/tests/test_model_parallel_nccl.py:9-13`）：

```python
class ModelParallelTestNccl(_ModelParallelNonGlooBase):
    backend = "nccl"

del _ModelParallelNonGlooBase
```

【源码确认】`torchrec/distributed/test_utils/` 是**共享测试基础设施**（不是测试本身，CI 用 `--ignore-glob=**/test_utils/` 排除，`unittest_ci.yml:232`）：`multi_process.py`、`process_runner.py`、`test_model.py`、`test_model_parallel_base.py`、`test_sharding.py`、`test_modules.py`、`emb_sharder.py`、`infer_utils.py`，以及 `model_config.py` / `input_config.py` / `table_config.py` / `pipeline_config.py` / `sharding_config.py` / `metric_config.py`（benchmark 与测试共用的配置 dataclass）。

### 3.2 pytest 行为（TorchScript 缺失时的 skip）

【源码确认】`torchrec/conftest.py` 是 **OSS pytest 专用**（模块 docstring `:8-15` 明确 "the Buck test targets do not load it"），核心逻辑 `:22-39`：

```python
_NO_TORCHSCRIPT: bool = not hasattr(torch.jit, "script")
_MISSING_JIT = "module 'torch.jit' has no attribute"

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    exc = call.excinfo.value if call.excinfo is not None else None
    if _NO_TORCHSCRIPT and isinstance(exc, AttributeError) and _MISSING_JIT in str(exc):
        report = outcome.get_result()
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           f"TorchScript is not available in this PyTorch build: {exc}")
```

要点：
1. 只有在 `torch.jit.script` **不存在**时才降级为 skipped；
2. 只有 `AttributeError` 且消息含 `module 'torch.jit' has no attribute` 才降级；
3. 其他任何失败仍然 fail。

【源码确认】这个 skip 机制有真实的 CI 对应：`unittest_ci_cpu.yml:132-141` 在 nightly 通道下**硬钉**了「最后一个还带 `torch.jit.script` 的 nightly wheel」：

```bash
if [ -z "${{ inputs.channel }}" ]; then
  # TODO(T<TBD>): temporary pin to the last nightly with torch.jit.script.
  py="cp$(echo "${{ matrix.python.version }}" | tr -d .)"
  whl="${py}-${py}${{ matrix.python.free_threaded && 't' || '' }}-manylinux_2_28_x86_64.whl"
  torch_spec="https://download.pytorch.org/whl/nightly/cpu/torch-2.16.0.dev20261109%2Bcpu-$whl"
  fbgemm_spec="https://download.pytorch.org/whl/nightly/cpu/fbgemm_gpu-2026.10.12%2Bcpu-$whl"
  ...
fi
```

【设计推断】CPU CI 钉版本是为了**让 TorchScript 相关测试真正跑起来**，而不是被 conftest 静默 skip——两者是互补关系，不是冗余。

### 3.3 分布式测试如何启动

TorchRec 有**两条**分布式测试路径：

**（a）本地多进程（legacy）** —— `torchrec/distributed/test_utils/multi_process.py`

【源码确认】`MultiProcessTestBase`（`:159`）：

- 启动模式自动选择（`:165-179`）：CUDA ≥ 12.8、HIP、或 Python ≥ 3.14 用 `spawn`，否则 `forkserver`。注释说明原因（CUDA 12.8 forkserver hang、AMD HIP `hipMalloc` 失败、Python 3.14 forkserver 缓存首次环境变量）。
- `setUp`（`:181-194`，装饰 `@seed_and_log`）设置 `MASTER_ADDR=localhost`、`MASTER_PORT=get_free_port()`、`GLOO_DEVICE_TRANSPORT=TCP`、`NCCL_NET=Socket`、`NCCL_SOCKET_IFNAME=lo`、`NCCL_DEBUG=WARN`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，并 `torch.use_deterministic_algorithms(True)`。
- `_run_multi_process_test`（`:205-242`）用 `ctx.Pool(world_size)` + `apply_async`，worker 异常经 `_picklable_exception_wrapper`（`:33-52`）转成带 traceback 的 `RuntimeError`（避免 pickling 失败丢原始错误），`KeyboardInterrupt`/`SystemExit` 原样抛出。
- `_close_and_join_pool`（`:55-64`）先 `close()` 让 worker 自己退出（以便保存 coverage），60s 超时后 `terminate`。
- `run_multi_process_func`（`:282-324`）是 benchmark 用的函数式版本；`world_size==1` 时**跳过 multiprocessing 直接调用**（`:306-311`）。

【源码确认】`MultiProcessContext`（`:67-156`）的 docstring 明确：「Prefer `SingleProcessContext` for new code…`MultiProcessContext` is retained for the existing callers (largely unit tests) and is being phased out; do not add new usages.」

**（b）torchrun/torchelastic 入口（推荐）** —— `torchrec/distributed/test_utils/process_runner.py`

【源码确认】`SingleProcessContext`（`:112`）读 `RANK` / `WORLD_SIZE` / `LOCAL_RANK`（`:135-137`），用 `env://` rendezvous init 并 barrier。必需环境变量（`:67-74`）：

```python
REQUIRED_ENV_VARS: Tuple[str, ...] = (
    "MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
)
```

缺失时 `check_required_env_vars()`（`:77-94`）抛 `RuntimeError`，并提示 "Launch this process via torch.distributed.run (e.g. torchx on MAST), or use run_local_multi_process_func for the local spawn path."

【源码确认】`DEFAULT_PG_TIMEOUT = timedelta(minutes=10)`（`:59`），注释说明 torch 默认 30 分钟太长——一个 rank 中途死掉会让其他 rank 在 barrier 上白等。

【源码确认】`_init_tpu_runtime()`（`:97-110`）说明 TPU 路径必须在任何 TPU 使用前 import `torch_tpu` 与 `torchrec.experimental.torch_tpu.pallas`。

**（c）单 rank 进程组** —— `torchrec/test_utils/__init__.py:75-96` 的 `init_process_group_single_rank`：

```python
def init_process_group_single_rank(backend: str = "gloo", **kwargs: Any) -> None:
    """init_process_group for a single-rank group, without picking a port first.

    HashStore lives in process memory, so there is no port to lose. Going through
    MASTER_PORT instead leaves a window where another process can take the port,
    which surfaces as EADDRINUSE.
    ...
```

`init_distributed_single_host`（`:151-174`）在 `world_size == 1` 时也用 `dist.HashStore()`（`:164`）。

### 3.4 C++ 测试

【源码确认】见 1.4 节；`test/cpp/CMakeLists.txt:7` 只有 `add_subdirectory(dynamic_embedding)`。C++ 测试**不经过 pytest**，用 `ctest -V .`（`cpp_unittest_ci_cpu.yml:70`）。CI 矩阵（`:32-44`）是 Python 3.9/3.10/3.11/3.12 + `gxx_linux-64` + `redis`。

【待验证】C++ CI 仍测 Python 3.9/3.10，而 Python 侧 `setup.py:103` 要求 `>=3.11`——两套矩阵是否有意分离（C++ 扩展与 torch python 版本绑定方式不同）尚无法从仓库确认。

### 3.5 Schema / API 兼容性测试

【源码确认】`torchrec/schema/utils.py:38-116` 的 `is_signature_compatible` 实现「BC 判定」规则：

- 参数数量变少 → 直接不兼容（`:55-56`）；
- 参数 `kind` 不同 → 不兼容，除非 expected 是 `VAR_KEYWORD`（`:82-87`）；
- 位置参数：名字、注解、默认值都必须一致（`:91-102`）；
- keyword-only 参数：名字必须仍存在（`:106-109`）；
- 返回注解必须兼容（`:112-115`），`_is_annot_compatible`（`:14-35`）递归比对 `typing.get_origin` / `get_args`。

【源码确认】`torchrec/schema/api_tests/` 有 7 个文件：`test_embedding_config_schema.py`、`test_embedding_module_schema.py`、`test_inference_schema.py`、`test_jagged_tensor_schema.py`、`test_model_parallel_schema.py`、`test_optimizer_schema.py`、`test_planner_schema.py`。

【源码确认】测试手法是「冻结一份签名快照」再比对（`test_embedding_config_schema.py:26-48`）：

```python
@dataclass
class StableEmbeddingBagConfig:
    num_embeddings: int
    embedding_dim: int
    name: str = ""
    data_type: DataType = DataType.FP32
    ...
    pooling: PoolingType = PoolingType.SUM
```

【设计推断】这是**防止 API 意外破坏**的回归网：新增字段（带默认值）允许，删字段/改类型/改位置参数名/改默认值都会让测试失败。修改 `torchrec/schema/api_tests/*` 里的 `Stable*` 快照等于显式声明「这里我接受 BC break」。

【源码确认】另有 `torchrec/schema/test_schema_utils.py` 直接测 `is_signature_compatible` 本身。

### 3.6 只跑某个模块的测试

```bash
# 单个文件
python -m pytest torchrec/modules/tests/test_embedding_modules.py -v -s

# 整个子包
python -m pytest torchrec/modules -v -s

# 单个类 / 单个用例
python -m pytest torchrec/modules/tests/test_embedding_modules.py::EmbeddingBagCollectionTest::test_unweighted

# 排除（CI 用的就是这个）
python -m pytest torchrec -v -s \
  --continue-on-collection-errors \
  --ignore=torchrec/distributed/tests/test_comm.py \
  --ignore-glob=**/test_utils/ \
  -k "not _disabled_in_oss_compatibility"

# 看最慢的 50 个（CI CPU 用的）
python -m pytest torchrec -v -s --durations=50 -k "not _disabled_in_oss_compatibility"
```

【源码确认】`-k "not _disabled_in_oss_compatibility"` 是**两个 CI 的共同约定**（`unittest_ci.yml:238`、`unittest_ci_cpu.yml:188`）；`-W ignore::pytest.PytestCollectionWarning` + `--continue-on-collection-errors` 也是共同配置（`unittest_ci.yml:217-218`、`unittest_ci_cpu.yml:175`）。

【源码确认】GPU CI 额外先单跑一个 GPU 指标测试（`unittest_ci.yml:213-214`）：

```bash
conda run --no-capture-output -n build_binary \
  python -m pytest torchrec/metrics/tests/test_deferrable_metrics_gpu.py -v -s
```

【源码确认】测试基类示例风格（`torchrec/modules/tests/test_embedding_modules.py:1-60`）：BSD 头 + `# pyre-strict` + `unittest.TestCase` 子类 + 方法内直接构造 `EmbeddingBagConfig` / `KeyedJaggedTensor.from_offsets_sync` 并断言输出。

---

## 4. Debug 方法

### 4.1 日志开关

【源码确认】`torchrec/distributed/logger.py` 提供 5 个预置 logger（`:172-179`）：

```python
unfiltered_logger        = _get_or_create_logger(UnfilteredLogger)
method_logger            = _get_or_create_logger(MethodLogger)
static_logger            = _get_or_create_logger(SingleRankStaticLogger)
all_rank_logger          = _get_or_create_logger(AllRankStaticLogger)
capped_logger            = _get_or_create_logger(CappedLogger)
one_time_logger          = _get_or_create_logger(Cap1Logger)
one_time_rank0_logger    = _get_or_create_logger(Cap01Logger)
```

| logger | 语义（`logger.py:124-129` docstring） |
| --- | --- |
| `static_logger` | 仅 rank 0 |
| `all_rank_logger` | 所有 rank |
| `capped_logger` | 每位置限流 10 条 |
| `one_time_logger`（`Cap1Logger`） | 每位置每 rank 1 条 |
| `one_time_rank0_logger`（`Cap01Logger`） | 每位置仅 rank 0 的 1 条 |
| `method_logger` | 方法入参/出参 |
| `unfiltered_logger` | 兜底（logging 自身故障时用） |

【源码确认】`_get_or_create_logger`（`:113-148`）把 logger level 设为 `DEBUG`、格式为 `"%(asctime)s %(filename)s:%(lineno)s %(levelname)s p:%(processName)s t:%(threadName)s: %(message)s"`，并 `propagate = False`（避免重复输出）。**关键点**：这些 logger 不受 root logger level 影响，需要单独调整它们的 handler/level 才能静默。

【源码确认】`LazyStr`（`:81-106`）用于避免昂贵字符串在日志级别未开启时被求值：

```python
logger.debug(LazyStr(lambda: f"freed {expensive()} KJTs"))
```

【源码确认】`ARG_SIZE_LIMIT = 800000`（`:110`）——超大入参在日志里被替换为 "Argument removed due to size limit"（`:380-383`）。

【源码确认】`_torchrec_method_logger()` 装饰器（`:198-309`）自动记录：成功时 DEBUG/INFO 记入参+出参（`:290-298`），失败时 ERROR 记入参+错误再 re-raise（`:280-288`）；logging 自身出错不会影响业务（`:299-303`）。已被用于 `EmbeddingShardingPlanner.__init__`（`planner/planners.py:804`）、`EmbeddingStorageEstimator.__init__`（`planner/shard_estimators.py:155`）等。

【源码确认】普通模块用标准 `logging`：`tracing.py:35` `logger = logging.getLogger(__name__)`。基准脚本有 `loglevel` 字段（`benchmark/base.py:1618`，默认 `"WARNING"`），由 `BenchFuncConfig.set_log_level()`（`:1661-1663`）设到 `logging.root`。

### 4.2 Trace 事件（`EmbeddingEvent`）

【源码确认】`EmbeddingEvent`（`torchrec/distributed/types.py:165-177`）：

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

【源码确认】标注函数 `maybe_annotate_embedding_event`（`torchrec/distributed/utils.py:894-904`）：

```python
def maybe_annotate_embedding_event(event, module_fqn, sharding_type) -> AbstractContextManager[None]:
    if module_fqn and sharding_type:
        annotation = f"[{event.value}]_[{module_fqn}]_[{sharding_type}]"
        return record_function(annotation)
    else:
        return nullcontext()
```

即 trace 中的区间名形如 `[lookup]_[sparse.ebc]_[table_wise]`。调用点：`embedding.py:1730`（`KJT_SPLITS_DIST`）、`:1827`（`LOOKUP`）、`:1847`（`OUTPUT_DIST`）、`:429`（`OUTPUT_DIST_WAIT`）；`embedding_sharding.py:937`（`OUTPUT_DIST_WAIT`）、`:1112`（`KJT_TENSORS_DIST`）。

【设计推断】**这是 TorchRec 性能分析的主抓手**：在 chrome trace 里按 `[<event>]_[<module_fqn>]_[<sharding_type>]` 过滤，就能直接读出「输入分发 / lookup / 输出分发」三段各自耗时，并按模块和分片类型切分。缺 `module_fqn` 或 `sharding_type` 时降级为 `nullcontext()`——**trace 里没有标注通常意味着这两者没传，不一定是没跑到**。

【源码确认】`TorchrecComponent`（`logging_handlers.py:37-49`）枚举了可标注组件：`planner` / `sharder` / `train_pipeline` / `input_dist` / `output_dist` / `lookup` / `rec_metrics` / `itep` / `distributed_model_parallel` / `albt`。

【源码确认】**`EventLoggingHandler` 在 OSS 是 no-op**（`logging_handlers.py:52-56` docstring: "No-op event logging handler for open-source builds"）：`log_event`（`:124-134`）、`log_event_context`（`:136-145`）、`n_batch_log_event`（`:148-159`）全部 `pass`/`yield`。`TrainingOptimizationLogger`（`:174`）与大量 `log_*` 函数（`:213-592`）也都是 "No-op OSS stub"。`event_logger` 装饰器（`:58-121`）仍可用于给方法打点，但产物为空。

【源码确认】`_log_handlers: dict[str, logging.Handler] = defaultdict(logging.NullHandler)`（`:592`）——日志 handler 同样默认丢弃。

### 4.3 Planner 统计与失败诊断

【源码确认】`EmbeddingStats.log()`（`torchrec/distributed/planner/stats.py:150/159`）在 `planner/planners.py:1147-1173`（成功）与 `:1287-1313`（失败）被调用，接收 `sharding_plan`、`topology`、`batch_size`、`storage_reservation`、`num_proposals`、`num_plans`、`run_time`、`best_plan`、`constraints`、`sharders`、`enumerator`、`debug`。

【源码确认】**无解时**的诊断文本（`planners.py:1255-1279`）非常具体：

```
Planner evaluated {N} proposals.
Possible solutions:
  1) Increase the number of devices ({world_size})
  2) Reduce the model size (
      Global storage: {X} GB,
      Per rank hardware memory: {...},
      Storage reservation percentage: {p},
      Global storage available for model parallel: {...},
      Global storage requirement for model parallel: {...})
  3) Reduce local batch size ({batch_size})
  4) Remove planner constraints that might be reducing search space or available storage

Last planner error:
	{last_planner_error}
```

【源码确认】抛出的是 `PlannerError`，分两种（`planners.py:1353-1368`）：

```python
if is_storage_failure:
    raise PlannerError(error_type=PlannerErrorType.INSUFFICIENT_STORAGE,
        message="Unable to find a plan for this model because of insufficient storage. \n" + ...)
else:
    raise PlannerError(error_type=PlannerErrorType.STRICT_CONSTRAINTS,
        message="Unable to find a plan for this model because of the strict constraints. \n" + ...)
```

`PlannerErrorType.INSUFFICIENT_STORAGE = "insufficient_storage"`（`planner/types.py:1861`）。

【源码确认】failure metadata（`planners.py:1312-1345`）含 `error_message`、`num_proposals`、`num_plans`、`planner_time_seconds`、`total_failed_proposals`、`num_proposers`、`proposer_classes`、`proposals_per_proposer`、`success`、`num_shardable_tables`、`exceeded_storage_tiers`（`:1340-1345` 逐 tier 比较 hbm/ddr/ssd）。

【源码确认】`SKUAwareStorageReservation` 也有专门报错（`planner/storage_reservations.py:454-467`）："The SKU-aware storage reservation (...) meets or exceeds the available hbm storage per rank (...), leaving no hbm for sharded embedding tables"，并给出编号 solutions（减少静态占用 / 减少 local batch size / 换更高 hbm cap 的硬件）。

【源码确认】`get_selected_options()`（`planners.py:865-868`）、`get_search_space()`（`:870-873`）、`get_key_value_l1_per_rank()`（`:875-886`）是事后查看 planner 结果的入口。注意 `get_search_space()` 返回 `None` 表示「`plan()` 没跑过」，`[]` 表示「跑了但候选为空」。

### 4.4 Memory snapshot 重放

【源码确认】`torchrec/utils/memory_snapshot_replay.py`（文件头 `# pyre-strict`，`:8`）的用途：不加载模型，只按记录的**分配/释放事件序列（大小、顺序、stream）**重放，秒级测出「某种 allocator 配置对某个 job 的碎片化表现」。

```bash
python -m torchrec.utils.memory_snapshot_replay \
    snapshot.pickle --scale 0.5 --marker "## zero_grad ##"
```

【源码确认】CLI 参数（`:229-250`）：`snapshot`（`torch.cuda.memory._snapshot()` 的 pickle）、`--device`（默认 0）、`--scale`（按比例缩放所有 size，结果再除回去，用于让大 trace 装进小 GPU）、`--marker`（`record_function` 名，其 END 作为 step 边界）、`--empty-cache-after`（1-based，可重复）、`--cap-gib`（限制进程可用显存）、`--json`。

【源码确认】`ReplayResult`（`:119-141`）字段：`peak_reserved`、`peak_allocated`、`recorded_peak_reserved`（对照值）、`peak_reserved_by_step`、`alloc_retries`、`ooms`。

【源码确认】关键实现点：
- `preexisting_blocks`（`:86-116`）：trace 开始前就存在的 block（参数、optimizer state）无 alloc 事件，按地址序先分配；
- `recorded_peak_reserved`（`:65-83`）：从 snapshot 的 `segments` 总量出发，反向遍历 segment 事件还原每个时刻的 reserved；
- `replay`（`:144-225`）：每个记录 stream 建独立 CUDA stream（`:161-174`）；OOM 被吞掉并计入 `num_ooms`（`:203-208`）；`finally` 里 `live.clear()` + `empty_cache()`（`:215-217`）。

【源码确认】生成 snapshot 的方式在 benchmark 侧：`torch.cuda.memory._record_memory_history(max_entries=MAX_NUM_OF_MEM_EVENTS_PER_SNAPSHOT)`（`benchmark/base.py:1332-1336`），结束后 `_dump_snapshot(f"{output_dir}/{create_snapshot_file_name(name, rank)}")`（`:1375-1378`），再 `_record_memory_history(enabled=None)`（`:1384`）。只在 `all_rank_traces or rank == 0` 时做。

### 4.5 常见报错与排查路径

| 报错 / 现象 | 排查入口 | 关键定位 |
| --- | --- | --- |
| `PlannerError: insufficient storage` | 读 message 里的 4 条 solutions | `planner/planners.py:1353-1359`、`storage_reservations.py:454-467` |
| `PlannerError: strict constraints` | 检查 `ParameterConstraints` 是否过严（尤其 `sharding_types` / `compute_kernels` / `min_partition`） | `planner/planners.py:1361-1367` |
| 进程组未初始化 | `DistributedModelParallel` 断言 `dist.GroupMember.WORLD` 非空 | `model_parallel.py:484-486` |
| `EADDRINUSE`（端口被抢） | 单 rank 用 `init_process_group_single_rank`（HashStore） | `test_utils/__init__.py:75-96` |
| 多进程测试 worker 静默丢失错误 | `_picklable_exception_wrapper` 已把异常转成 `RuntimeError` + traceback 字符串 | `multi_process.py:33-52` |
| 缺 torchrun 环境变量 | `check_required_env_vars()` 的报错会列出缺失名 | `process_runner.py:77-94` |
| 日志没有输出 | OSS 的 `_log_handlers` 默认 `NullHandler`；`static_logger` 等 level 固定 `DEBUG` 且 `propagate=False` | `logging_handlers.py:592`、`logger.py:140-147` |
| 事件日志没有产物 | OSS 的 `EventLoggingHandler` 全是 no-op | `logging_handlers.py:52-171` |
| trace 里看不到 `[lookup]_...` 标注 | `module_fqn` 或 `sharding_type` 为空 → 走 `nullcontext()` | `distributed/utils.py:894-904` |
| postproc 模块没被 pipelined | 看 `PipeliningDiagnostic` / `PipeliningDiagnosticReason`；`pipeline_postproc=False`（默认）时直接拒绝 | `train_pipeline/tracing.py:371-379`、`283-288`、`647-659` |
| `fx node ... can't be handled correctly for postproc module` | fx 图里有未支持的节点类型 | `train_pipeline/tracing.py:647-651` |
| 候选数为 0 vs plan 没跑 | `get_search_space()` 返回 `None` = 没跑，`[]` = 空候选 | `planner/planners.py:870-873` |

【源码确认】`ForkedPdb`（`torchrec/distributed/utils.py:906-925`）用于多进程调试：

```python
from torchrec.multiprocessing_utils import ForkedPdb
if dist.get_rank() == 0:
    ForkedPdb().set_trace()
dist.barrier()
```

【源码确认】基准脚本支持 `debug_mode`（`benchmark_train_pipeline.py:368-372`），但仅对 vscode 生效（`from fbvscode import attach_debugger`），且**没有 OSS fallback**。

【源码确认】`PercentileLogger`（`torchrec/utils/percentile_logger.py:17-60`）用于指标分位数观测：窗口 `window_size=1000`、每 `log_interval=100` 输出 p50/p90/p99/p999。

---

## 5. 性能 Profiling

### 5.1 基准脚本

【源码确认】主入口 `torchrec/distributed/benchmark/benchmark_train_pipeline.py`，用法（文件 docstring `:8-20`）：

```bash
# OSS
python -m torchrec.distributed.benchmark.benchmark_train_pipeline \
    --world_size=4 --pipeline=sparse --batch_size=10
```

【源码确认】`torchrec/distributed/benchmark/README.md:2-14` 给出 YAML 驱动形式：

```bash
python -m torchrec.distributed.benchmark.benchmark_train_pipeline \
    --yaml_config=torchrec/distributed/benchmark/yaml/sparse_data_dist_base.yml \
    --name=sparse_data_dist_base_$(git rev-parse --short HEAD)
```

【源码确认】其他基准（`torchrec/distributed/benchmark/`）：`benchmark_comms`（README `:16-26`）、`benchmark_primitive` / `benchmark_ebc`（经 `benchmark_launcher`，README `:28-43`）、`benchmark_train`、`benchmark_inference`、`benchmark_maglev`、`benchmark_model_lifecycle`、`benchmark_split_table_batched_embeddings`、`benchmark_triton_ops` / `benchmark_triton_tbe`、`benchmark_chained_autograd`、`benchmark_set_sharding_context_post_a2a`、`benchmark_zch`。

【源码确认】`benchmark_launcher` 的 TPU 用法（`README.md:36-43`）：

```bash
eval "$(python -m torch.tpu.distributed)"
python -m torch.distributed.run --nproc_per_node="${WORLD_SIZE}" \
    -m torchrec.distributed.test_utils.benchmark_utils.benchmark_launcher \
    --mode=remote --backend=tpu_dist --benchmark=module --name=column_wise
```

【源码确认】`benchmarks/ebc_benchmarks.py`（旧式 EBC vs FusedEBC 对比，`benchmarks/README.md:25-33`）：

```bash
python ebc_benchmarks.py [--mode MODE] [--cpu_only]
# MODE: ebc_comparison_dlrm (默认) / fused_ebc_uvm / ebc_comparison_scaling
```

它用 DLRM 真实表大小（`ebc_benchmarks.py:23-50` 的 `DLRM_NUM_EMBEDDINGS_PER_FEATURE`），并按 `reduction_degree ∈ {128, 64, 32}` 缩减 5 张最大表（`:53-57`）。【待验证】`benchmarks/README.md:21-22` 记录的硬件是 CUDA 11.7 + 8×V100，与当前 CI 的 cu126/cu130 + A10G 差距很大，结论数字不宜直接引用。

### 5.2 profiler 与 `EmbeddingEvent` 的配合

【源码确认】`_run_cuda_profiling`（`benchmark/base.py:1287-1384`）的 profiler 配置（`:1345-1363`）：

```python
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_flops=True,
    with_modules=True,
    with_stack=export_stacks,
    on_trace_ready=_trace_handler,
    experimental_config=experimental_config,
) as prof:
```

产物（`_trace_handler`，`:1306-1329`）：
- `{output_dir}/{create_trace_file_name(name, rank)}` —— chrome trace；
- `stacks-cpu-{name}.stacks` / `stacks-cuda-{name}.stacks` —— 仅当 `export_stacks=True`；
- **只在 rank 0 写**（除非 `all_rank_traces=True`，`:1307-1309`）。

【源码确认】两条重要的健壮性设计：
1. `profile_all_threads` 用 `torch.profiler._ExperimentalConfig(profile_all_threads=True)`（`:1341-1344`），注释说明默认 thread-local callback 会**漏掉非 profiling 线程上的 op**；
2. 写产物失败**降级为 warning 而非抛异常**（`:1310-1328`），因为「一个 rank 在这里抛异常会停止参与后续 collective，让其他 rank 在 `PerfWrapper.measure` 的 barrier 上挂到 process group 超时」。

【源码确认】`BenchFuncConfig`（`base.py:1607-1673`）的 profiling 旋钮：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `profile_dir` | `""` | 空则不做 profiling |
| `num_profiles` / `num_benchmarks` | 必填 | profiling 轮数 / 计时轮数 |
| `memory_snapshot` | `False` | 开启 `torch.cuda.memory` 历史记录与 dump |
| `export_stacks` | `False` | 导出 CPU/CUDA stacks |
| `all_rank_traces` | `False` | 所有 rank 都写 trace |
| `profile_all_threads` | `False` | 抓非 profiling 线程的 op |
| `pre_gpu_load` | `0` | 预占显存，制造生产级碎片 |
| `gpu_backlog_ms` | `0.0` | 用 `torch.cuda._sleep` 制造 GPU backlog |
| `expandable_segments` | `False` | 开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| `loglevel` | `"WARNING"` | 传给 `logging.root` |
| `device_type` | `"cuda"` | — |

【源码确认】`profile_model_init` 的约束（`benchmark_train_pipeline.py:377-384`）：需要 `num_benchmarks=0`、`num_profiles>0` 且 `profile_dir` 非空，否则 `ValueError`。此时模型初始化被包在 `record_function("## model init ##")`（`:437`）里，所以 snapshot replay 的 `--marker "## model init ##"` 可用。

【源码确认】`expandable_segments` 的正确用法（`base.py:1622-1642` 注释 + `:1665-1673` `maybe_enable_expandable_segments`）：
- **必须在 CUDA 初始化之前**在每个 worker 里调用（allocator 只在首次 CUDA 使用时读一次 `PYTORCH_CUDA_ALLOC_CONF`）；
- `set_expandable_segments_env`（`:513-531`）负责把 `expandable_segments:True` 合并进已有配置；
- **必须写显式值** `--expandable_segments=true`，裸 flag 会被 `@cmd_conf` 的 bool 解析拒绝；
- 该字段**故意不进** `benchmark_func_kwargs()`（`:1638-1639`）。

【设计推断】profiler + `EmbeddingEvent` 的典型分析闭环：`--profile_dir=. --memory_snapshot=True` 跑一次 → 在 chrome trace 里按 `[lookup]_[<fqn>]_[<sharding>]` 切分 → 用 `memory_snapshot_replay` 对不同 `PYTORCH_CUDA_ALLOC_CONF` 做秒级 A/B（不需要重跑训练）→ 用 `--expandable_segments=true` 验证碎片收益。

### 5.3 显存分析

【源码确认】`benchmark/base.py` 提供 `CPUMemoryStats` / `GPUMemoryStats`（`:38-39` 的 import）用于基准结果中的显存统计。

【源码确认】CI 基准流水线会把 snapshot 与 trace 一起归档（`benchmark-nightly.yml:89-92`）：

```bash
mv dist no-upload-dist # don't upload the dist folder
mkdir -p artifacts-to-be-uploaded
mv trace-*.json.gz memory-*.pickle artifacts-to-be-uploaded
```

【源码确认】`replay` 的 `--cap-gib` 用 `torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gib * _GIB * scale / total))`（`memory_snapshot_replay.py:257-263`）模拟小显存设备。

### 5.4 planner 成本模型校准入口

【源码确认】`EmbeddingPerfEstimatorFactory`（`torchrec/distributed/planner/estimator/estimator.py:1823`）是注册表式工厂：

```python
class EmbeddingPerfEstimatorFactory:
    _registry: Dict[str, Type[HardwarePerfConfig]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[HardwarePerfConfig]], Type[HardwarePerfConfig]]:
        ...
    @classmethod
    def create(cls, hardware_name: str, is_inference=False, topology=None,
               constraints=None,
               use_batch_inputs_for_expected_cache_fetches=False,
               use_linear_regression_prefetch_estimate=False,
               split_triton_uvm_lookup_bw=False) -> EmbeddingPerfEstimator:
```

`create` 对未注册名字抛 `ValueError`，并提示 "Use 'default' for OSS defaults."（`:1904-1910`）。

【源码确认】`DEFAULT_PERF_ESTIMATOR = "default_estimator"`（`planner/constants.py:50`），由 `EmbeddingPerfEstimator.__init__` 通过 `EmbeddingPerfEstimatorFactory.create(DEFAULT_PERF_ESTIMATOR, ...)` 使用（`planner/shard_estimators.py:97-103`）。

【源码确认】自定义硬件配置的方式（`estimator/annotations.py:251` 等多处示例）：

```python
@EmbeddingPerfEstimatorFactory.register("my_hardware")
class MyHardwarePerfConfig(DefaultHardwarePerfConfig):
    ...
```

【待验证】仓库内 `register("...")` 仅出现在 `estimator.py:1832/1859` 的 **docstring 示例**中，没有实际注册的硬件配置类；`annotations.py` 中的 `MyHardwarePerfConfig` / `AthenaHardwarePerfConfig` / `FBHardwarePerfConfig` 等也都在 docstring 上下文里。因此 OSS 侧 `_registry` 很可能只有 `default_estimator`（或为空），实际可用硬件名需运行时 `EmbeddingPerfEstimatorFactory._registry.keys()` 确认。

【源码确认】成本模型的另一层入口是 `Topology` 的带宽/乘数参数（见 2.2）与 `PlannerConfig.bwd_compute_multiplier` / `use_hardware_based_compute` / `use_hardware_based_bandwidth`（`planner/types.py:2332` 起）。

【源码确认】`EmbeddingPerfEstimator.estimate`（`planner/shard_estimators.py:105-130`）在估计后调用 `_validate_perf(shard.perf, name, sharding_type)` 做校验；`EmbeddingStorageEstimator`（`:134`）的 `pipeline_type` 与 `run_embedding_at_peak_memory` 是显存估计的关键旋钮（`:155-169`）。

---

## 6. 部署

### 6.1 训练作业启动

**（a）torchrun（推荐，测试/基准已对齐）**

【源码确认】`validate_binaries.sh:186-190` 的冒烟方式：

```bash
conda run -n "${CONDA_ENV}" torchrun --nnodes=1 --nproc_per_node=gpu test_installation.py
# CPU
conda run -n "${CONDA_ENV}" torchrun --nnodes=1 --nproc_per_node=1 test_installation.py --cpu_only
```

【源码确认】`process_runner.py` 的 `SingleProcessContext` 就是为 torchrun/torchelastic 设计的（`:15-24` docstring），多机时 **GPU 索引必须用 `LOCAL_RANK` 而非全局 `RANK`**（`:20-21`）。

**（b）torchx**

【源码确认】`README.MD:91-97`：

```bash
torchx run -s local_cwd dist.ddp -j 1x2 --gpu 2 --script test_installation.py
```

`torchx` 在 `requirements.txt:14` 中是开发依赖。

**（c）Ray**

【源码确认】`examples/ray/train_torchrec.py` 用 `torchrec.datasets.criteo` + `RandomRecDataset` + `DLRMTrain` + `DistributedModelParallel` + `TrainPipelineSparseDist`；`examples/ray/compute_world_size.py:19-30` 用 `RANK` / `WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT` 环境变量 + `init_process_group(init_method=f"tcp://{master_addr}:{master_port}")` 初始化。

【待验证】`examples/ray/README.md` 与 `requirements.txt` 未在本次阅读中逐行确认；`examples/ray` 未被任何 CI workflow 覆盖（`unittest_ci*.yml` 只跑 `torchrec/`），其可运行性属未验证状态。

**（d）云厂商模板**：`examples/cloud_deployment/{aws,azure,gcp,quickstart}`（目录存在，本次未深入）。

【源码确认】DMP 的自动规划路径（`model_parallel.py:517-531`）在未传 `plan` 时会在**构造期**跑 planner 并做 collective（`collective_plan`）。多机训练若要避免每 rank 重复求解，应显式传 `plan` 或用 `collective_plan`（仅 rank 0 求解）。

### 6.2 推理打包与 C++ server

【源码确认】`torchrec/inference/README.md:1-6` 定位：「Experimental Release」，用 `torch.fx` 抓图 + TorchScript 在 C++ 中推理；`inference_legacy/` 是废弃的 torch.package/torch.deploy 方案，仅供参考。

【源码确认】完整流程（`torchrec/inference/README.md:14-103`）：

```bash
# 1. 依赖：C++17，GCC >= 9；GRPC for C++ 装到 $HOME/.local；确认 protoc 来自该安装
# 2. 导出 FBGEMM 动态库
find $HOME -name fbgemm_gpu_py.so
export FBGEMM_LIB=""

# 3. 生成 TorchScript 模型
cd ~/torchrec/torchrec/inference/
python3 dlrm_packager.py --output_path /tmp/model.pt

# 4. 生成 Python 客户端 stub + 构建 server
python -m grpc_tools.protoc -I protos --python_out=. --grpc_python_out=. protos/predictor.proto
cmake -S . -B build/ -DCMAKE_PREFIX_PATH="$(python -c 'import torch.utils; print(torch.utils.cmake_prefix_path)');" -DFBGEMM_LIB="$FBGEMM_LIB"
cd build && make -j

# 5. 启动 server + 发请求
./server /tmp/model.pt
python client.py
```

【源码确认】相关文件：`torchrec/inference/dlrm_packager.py`、`dlrm_predict.py`、`model_packager.py`、`server.cpp`、`client.py`、`modules.py`、`state_dict_transform.py`、`protos/predictor.proto`。

【源码确认】**当前 CMakeLists 不可直接使用**（`torchrec/inference/CMakeLists.txt:11` 硬编码 `/home/paulzhan/grpc/examples/cpp/cmake/common.cmake`，`:15` 硬编码 `/home/paulzhan/torchrec/torchrec/inference/protos/predictor.proto`）。构建前必须替换为本地路径，或按 README 的 `-S . -B build/` + `-DFBGEMM_LIB` 形式配合修正后的 CMake。

【待验证】该 server 是否在当前 commit 上仍能编译运行，无 CI 覆盖（`unittest_ci.yml:236` 反而 `--ignore-glob='torchrec/inference/inference_legacy/tests*'`），无法从仓库确认。

### 6.3 wheel 构建与发布流水线

【源码确认】**三条构建路径**：

| 路径 | workflow | 触发 | 产物 |
| --- | --- | --- | --- |
| nightly / 主流 | `build-wheels-linux.yml` | push（nightly/main/release/*）、`v*.*.*-rc*` tag、**schedule 每天 11:30 UTC**、workflow_dispatch | 复用 `pytorch/test-infra` 的 `generate_binary_build_matrix` + `build_wheels_linux`，`post-script=.github/scripts/install_libs.sh`（`:95`） |
| 正式 PyPI 发布 | `release_build.yml` | `workflow_call` / `workflow_dispatch` | CPU 机构建 → GHA artifact → GPU 机冒烟 → `twine upload --skip-existing`（`:188-198`） |
| dynamic_embedding | `build_dynamic_embedding_wheels.yml` | `contrib/*` 变更的 PR、main push、release published | `cibuildwheel`，manylinux_2_28，CUDA 12.1/12.4 |

【源码确认】`build-wheels-linux.yml:35-37` 的重要说明：nightly 直接从 main 的 tip 构建，`nightly` 分支**不再 cut**（"a push to it needs to get past the Meta CLA ruleset"），上传权限由 `trigger-event: schedule` 授予而非分支名（`:98-101`）。

【源码确认】`release_build.yml` 的两阶段：

- `build_on_cpu`（`:17-101`）：矩阵 Python 3.11–3.15 × cu126，容器 `pytorch/almalinux-builder:cpu`，设 `OFFICIAL_RELEASE: 1`（`:91`）后 `python setup.py bdist_wheel --python-tag=...`，artifact 名 `torchrec_{pyver}_{cuda-tag}.whl`。
- `sanity_check_on_gpu_and_push`（`:104-198`）：GPU runner（`mt-l-x86aavx2-11-41-a10g`）+ `--gpus all`；下载 wheel → `pip install *.whl` → `import fbgemm_gpu` / `import torchrec` → `twine upload`。注释提醒 "the glibc version should match the version of the one we used to build the binary"（`:123`）。

【源码确认】`build_dynamic_embedding_wheels.yml:46-53` 的 cibuildwheel 配置：

```yaml
package-dir: contrib/dynamic_embedding
env:
  CIBW_BEFORE_BUILD: "env CUDA_VERSION=${{ matrix.cuver }} contrib/dynamic_embedding/tools/before_linux_build.sh"
  CIBW_BUILD: "${{ matrix.pyver }}-manylinux_x86_64"
  CIBW_REPAIR_WHEEL_COMMAND: "env CUDA_VERSION=${{ matrix.cuver }} contrib/dynamic_embedding/tools/repair_wheel.sh {wheel} {dest_dir}"
  CIBW_MANYLINUX_X86_64_IMAGE: "manylinux_2_28"
```

并在 `:55-57` 用 `git diff --exit-code` 验证构建过程没有污染工作区。

【源码确认】`install_libs.sh`（wheel 构建的 post-script）负责设 `LD_LIBRARY_PATH`（修 `libnvrtc.so` 找不到）并按 `CHANNEL` 补装 fbgemm-gpu + `pip install -r requirements.txt`。

---

## 7. CI/CD

### 7.1 Workflow 触发条件与覆盖矩阵

| Workflow | 触发 | Runner | 覆盖 | timeout |
| --- | --- | --- | --- | --- |
| `unittest_ci.yml`（CUDA Unit Test CI） | push `main`/`nightly`；PR；`workflow_dispatch`（channel: release/nightly/test） | `mt-l-x86aavx2-45-167-a10g-4` | cu126 × {3.11, 3.14, 3.15, 3.15t}；cu130 × {3.12, 3.13, 3.14, 3.14t}（PR/main 各有 exclude 裁剪） | 60 min（`:162`） |
| `unittest_ci_cpu.yml`（CPU Unit Test CI） | 同上 | `mt-l-x86iavx512-8-64` | 3.11/3.12/3.13/3.14/3.14t/3.15/3.15t | 45 min（`:99`） |
| `cpp_unittest_ci_cpu.yml` | push `main`/`nightly`、**`v*.*.*-rc*` tag**、PR | `mt-l-x86iavx512-8-64` | Python 3.9–3.12 + gxx_linux-64 + redis | 15 min（`:51`） |
| `benchmark-nightly.yml` | schedule **每天 14:30 UTC**；`workflow_dispatch`；仅当自身 yml 或 `run_benchmarks.sh` 变更时的 push/PR | `mt-l-x86aavx2-45-167-a10g-4` | cu126/cu130 × py313（PR 排除 cu126） | 60 min（`:51`） |
| `build-wheels-linux.yml` | PR；push nightly/main/release/*；`v*.*.*-rc*` tag；schedule 11:30 UTC；dispatch（`publish` bool） | `linux.24_04.4x` + test-infra 复用 | 由 `generate_binary_build_matrix` + `.github/scripts/filter.py` 决定 | — |
| `release_build.yml` | `workflow_call`（可传 `PYPI_TOKEN`）、`workflow_dispatch` | CPU 8-64 / GPU a10g | py3.11–3.15 × cu126 | — |
| `validate-binaries.yml` | `workflow_call`（channel/ref）、`workflow_dispatch` | `matrix.validation_runner` | `with-cuda: enable`，`with-rocm: false` | — |
| `validate-nightly-binaries.yml` | schedule **每天 17:30 UTC**；dispatch；自身/脚本变更时的 push/PR | 复用 `validate-binaries.yml`（channel=nightly） | 同上 | — |
| `pyre.yml` | push `main`；PR | `ubuntu-22.04` + miniconda py3.9 | `pyre check` | — |
| `codeql.yml` | push/PR `main`；schedule **每周一 09:17 UTC** | `ubuntu-latest` | Python CodeQL 分析 | — |
| `docs.yml` | push `main`；dispatch；PR | `linux.24_04.4x` + py3.14 | Sphinx `make html` → artifact `Built-Docs`；`main` 上部署到 `gh-pages` | — |
| `docs_preview.yml` | `workflow_run`（`Generate documentation` completed） | `mt-l-x86iavx512-8-64` | PR 文档上传到 `docs-preview.pytorch.org`（S3 `doc-previews`，保留 14 天） | — |
| `pre-commit.yaml` | push `main`/`nightly`；`v*.*.*-rc*` tag；**所有 PR** | `ubuntu-latest` + py3.12 | ufmt/black/usort（`:23-26`） | — |
| `build_dynamic_embedding_wheels.yml` | 见 6.3 | `ubuntu-latest` | cp39–cp312 × CUDA 12.1/12.4 | — |

【源码确认】`paths-ignore` 普遍排除 `docs/*`、`third_party/*`、`.gitignore`、`*.md` 以及 `.github/workflows/[bcdprv]*.yml`（字母集因 workflow 而异，见 `unittest_ci.yml:12-30`）。`concurrency` 普遍设 `cancel-in-progress: true`（如 `unittest_ci.yml:240-242`）。

### 7.2 GPU CI 的测试裁剪

【源码确认】`unittest_ci.yml:216-238` 的完整 pytest 调用显式 `--ignore` 了 13 个文件 + 7 个 glob：

```
--ignore=torchrec/distributed/tests/test_comm.py
--ignore=torchrec/distributed/tests/test_infer_shardings.py
--ignore=torchrec/distributed/tests/test_keyed_jagged_tensor_pool.py
--ignore=torchrec/distributed/tests/test_pt2_multiprocess.py
--ignore=torchrec/distributed/tests/test_pt2.py
--ignore=torchrec/distributed/tests/test_quant_model_parallel.py
--ignore=torchrec/distributed/tests/test_quant_pruning.py
--ignore=torchrec/distributed/tests/test_quant_sequence_model_parallel.py
--ignore=torchrec/distributed/tests/test_cache_prefetch.py
--ignore=torchrec/distributed/tests/test_fp_embeddingbag_single_rank.py
--ignore=torchrec/distributed/tests/test_infer_utils.py
--ignore=torchrec/distributed/tests/test_fx_jit.py
--ignore=torchrec/distributed/tests/test_model_parallel_hierarchical.py
--ignore-glob=**/test_utils/
--ignore-glob='torchrec/metrics/'
--ignore-glob='*test_train_pipeline*'
--ignore-glob='torchrec/distributed/tests/test_model_parallel_gloo*'
--ignore-glob='torchrec/inference/inference_legacy/tests*'
--ignore-glob='*test_model_parallel_nccl*'
-k "not _disabled_in_oss_compatibility"
```

【设计推断】这些被忽略的用例大多需要**多卡 NCCL 或特殊硬件**（4 卡 A10G 机器上 2-rank 尚可，但 hierarchical / nccl 系列要更多卡或特定拓扑）。**在单卡/双卡机器上复现 CI 结果时，必须照抄这份 ignore 列表**，否则会看到大量与代码无关的失败。

【源码确认】CPU CI 的忽略列表不同（`unittest_ci_cpu.yml:176-188`），多了 `--deselect=torchrec/distributed/tests/test_mc_embedding.py::ShardedMCEmbeddingCollectionParallelTest::test_sharding_zch_uneven_buckets_per_rank`（单点 deselect 说明是已知 flaky）以及 `--durations=50`。

【源码确认】`unittest_ci_cpu.yml:96-99` 的注释解释了 timeout 从 30 提到 45 的原因：「The serial CPU suite takes 27-31 min per job as of Nov 2026, so the free-threaded 3.14t job keeps hitting a 30 min limit.」

### 7.3 发布与二进制校验流程

【源码确认】`validate_binaries.sh` 的完整校验链（该脚本约 250 行）：

1. 从 `version.txt` 推导期望 torch 版本（`:9-20`）；
2. 按 `MATRIX_PYTHON_VERSION` 建 conda env，特判 3.13t / 3.14t / 3.15 / 3.15t（`:64-93`）；
3. 按 `MATRIX_GPU_ARCH_TYPE` / `MATRIX_GPU_ARCH_VERSION` 映射 `CUDA_VERSION`：`11.8→cu118`、`12.1→cu121`、`12.6→cu126`、`12.8→cu128`、`12.9→cu129`、`13.0→cu130`、**其他 fallback 到 `cu126`**（`:99-121`）；
4. 按 `MATRIX_CHANNEL` 选 index：nightly/test/release（`:123-132`）；
5. 设 `LD_LIBRARY_PATH`（`:150-155`）；
6. 装 torch / fbgemm-gpu / requirements / **torchrec（从 index 装，不是本地构建）**（`:163-173`）；
7. import 冒烟 + `torch.cuda.is_available()` + `torch.version.cuda`（`:176-183`）；
8. `torchrun test_installation.py`（GPU: `--nproc_per_node=gpu`；CPU: `--nproc_per_node=1 --cpu_only`）（`:185-190`）；
9. **版本三方校验**（release/test 通道；nightly 跳过因为版本号是 dev/date 格式）（`:192-197` + `:31-56`）；
10. 若是 `release` 通道且 CUDA 恰好是 12.6，再走一遍 **PyPI 路径**（`pip install torch / fbgemm-gpu / torchrec` 无 index）+ 再次 `validate_versions`（`:199-246`）。

【源码确认】`validate-binaries.yml:83-93` 从 `RUNNER_TEMP/github_env_${GITHUB_RUN_ID}` 读回 `MATRIX_*`（注释说明 `linux_job_v3` 不像 v2 那样导出 MATRIX_* 文件），值可能含空格所以按第一个 `=` 切分。

【源码确认】`filter.py` 是 release-branch 相关的矩阵过滤器，`validate-binaries.yml:55-57` 明确 `filter.py` 必须来自被校验的 ref 而非默认分支。

### 7.4 文档流水线

【源码确认】`docs.yml:83-102`：装 `docs/requirements.txt` → `cd docs && make html` → 上传 `Built-Docs` → 仅 `refs/heads/main` 时用 `JamesIves/github-pages-deploy-action` 推到 `gh-pages`。

【源码确认】`docs_preview.yml:3-6` 的设计说明很值得注意：fork 的 PR 拿不到 AWS OIDC 凭证，所以改用 `workflow_run`（从 main 运行）来上传 PR 文档预览；artifact 来自 PR 代码，所以**只上传不执行**（`:26`）。

【源码确认】`docs/source/conf.py:44-52` 的 Sphinx 扩展：`sphinx.ext.napoleon`、`autodoc`、`autosummary`、`doctest`、`intersphinx`、`sphinx_copybutton`、`mathjax`、`sphinx_design`；主题 `pytorch_sphinx_theme2`（`:69-71`）。`conf.py:36` 有个可疑写法：`version = "1.0.0"  # TODO: Hardcode stable version for now`（包在 `try` 里但不会抛异常）——**文档版本号硬编码为 1.0.0，与 `version.txt` 的 1.11.0a0 不一致**。

【源码确认】`docs/Makefile:5-20` 是最小 Makefile：`SOURCEDIR=source`、`BUILDDIR=build`，`make html` 等价于 `sphinx-build -M html source build`。

---

## 8. 版本兼容性

### 8.1 Python / CUDA / torch / fbgemm 矩阵

| 维度 | 声明来源 | 值 |
| --- | --- | --- |
| Python（下限） | `setup.py:103` | `>=3.11` |
| Python（分类器） | `setup.py:119-123` | 3.11 / 3.12 / 3.13 / 3.14 / 3.15 |
| Python（CI 实测） | `unittest_ci.yml:50-68`、`unittest_ci_cpu.yml:49-67` | 3.11–3.15，含 3.14t / 3.15t free-threaded |
| CUDA（CI） | `unittest_ci.yml:47`、`benchmark-nightly.yml:34` | `cu126`、`cu130` |
| CUDA（二进制校验） | `validate_binaries.sh:99-121` | cu118 / cu121 / cu126 / cu128 / cu129 / cu130，**默认 fallback cu126** |
| CUDA（dynamic_embedding wheel） | `build_dynamic_embedding_wheels.yml:26` | 12.1 / 12.4 |
| fbgemm-gpu 下限 | `requirements.txt:4` | `>=1.4.0` |
| torch ↔ torchrec | `validate_binaries.sh:9-20` | `torchrec 1.X → torch 2.(X+5)`；本仓库 → `torch 2.16.*` |
| fbgemm ↔ torchrec | `validate_binaries.sh:31-56` | fbgemm_gpu 版本前缀必须等于 torchrec 版本 |

【源码确认】`docs/source/setup-torchrec.rst:41-56` 给出的旧版映射（TorchRec 1.0 ↔ FBGEMM 1.0 ↔ PyTorch 2.5；TorchRec 0.8 ↔ FBGEMM 0.8 ↔ PyTorch 2.4）与 `validate_binaries.sh` 的 `2.(X+5)` 规则**在 1.0 上是一致的**（1.0 → 2.5），可以认为该脚本把文档里的映射公式化了。

【待验证】文档的 Python/CUDA 列表（3.9–3.12 / cu118–cu124）明显过期，与 `setup.py:103` 和 CI 冲突；该文档未被 CI 校验（`docs.yml` 只做 `make html`，不做内容检查）。

### 8.2 PT2 检查的用途

【源码确认】`torchrec/pt2/checks.py` 解决的是「同一段 Python 代码要在 eager / TorchScript / torch.compile 三种模式下都工作」的问题：

- `USE_TORCHDYNAMO_COMPILING_PATH` 全局开关 + `set_use_torchdynamo_compiling_path` / `get_use_torchdynamo_compiling_path`（`:45-55`）；
- `is_torchdynamo_compiling()`（`:67-73`）注释解释了为什么不能用全局变量：「Can not use global variable here, as it is not supported in TorchScript (It parses full method src even there is a guard torch.jit.is_scripting())」；
- `is_non_strict_exporting()`（`:75-76`）= `not is_torchdynamo_compiling() and is_compiler_compiling()`；
- `is_pt2_compiling()`（`:89-90`）= dynamo 或 compiler。

【源码确认】所有 `pt2_*` 函数都以 `if torch.jit.is_scripting() or not is_pt2_compiling(): return` 开头（`:96-97`、`:108-109`、`:117-118`、`:126-127`、`:133-134`），即**TorchScript 与 eager 下零开销**，只有真编译时才插 `torch._check` / `guard_or_*`。

【源码确认】前向兼容 fallback（`:14-42`）：老 torch 没有 `guard_or_false`/`guard_or_true` 时退回 `guard_size_oblivious`。注释说明这个 fallback「never actually invoked in practice」——老 torch 只出现在反序列化/降级后端，那时 `is_pt2_compiling()` 为 False。**保持在模块作用域而非函数内联，因为 TorchScript 拒绝函数内 import**（`:33-35`）。

【源码确认】`try/except` 包住 compiler import（`:58-86`），失败时降级为「BC for torch versions without compiler and torch deploy path」并打 `torch._C._log_api_usage_once("torchrec.pt2.checks.import_failure.torch_compiler")`（`:80`）。

### 8.3 Schema 检查的用途

见 3.5。补充两点：

【源码确认】`is_signature_compatible` 的 TODO 明确了两处未覆盖的 BC 情形：`# TODO: Account for Union Types?`（`:96`、`:111`）——**Union 类型的注解变更不会被判为不兼容**。

【设计推断】`torchrec/schema/api_tests/` 只覆盖 7 个模块面（embedding config / embedding module / inference / jagged tensor / model parallel / optimizer / planner）。**不在此列表内的 API 没有任何 BC 保护**——修改这些模块的签名不会被 CI 拦下。

---

## 9. 贡献与代码规范

### 9.1 格式化：ufmt（black + usort）

【源码确认】`.pre-commit-config.yaml:1-16`：

```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.5.0
    hooks:
      - id: check-toml
      - id: check-yaml
        exclude: packaging/.*
      - id: end-of-file-fixer

  - repo: https://github.com/omnilib/ufmt
    rev: v2.5.1
    hooks:
      - id: ufmt
        additional_dependencies:
          - black == 24.2.0
          - usort == 1.0.8.post1
```

**版本必须严格对齐**：`ufmt 2.5.1` + `black 24.2.0` + `usort 1.0.8.post1`。CI（`pre-commit.yaml:23-26`）用 `ufmt==2.5.1` / `black==24.2.0` / `usort==1.0.8` 预装。

【源码确认】`pyproject.toml:1-3` 只有 usort 配置：

```toml
[tool.usort]

first_party_detection = false
```

【源码确认】`usort_linter.py:22-30` 里还有 cinder 相关的特殊分类：`known["__strict__"]` 与 `known["__static__"]` 归入 `top_of_file` 类别（"cinder magic imports must be on top (after future imports)"）。

### 9.2 lintrunner

【源码确认】`.lintrunner.toml:1-33` 配了两个 linter：

| code | command | init_command | formatter |
| --- | --- | --- | --- |
| `BLACK` | `python3 tools/lint/black_linter.py -- @{{PATHSFILE}}` | `python3 tools/lint/pip_init.py --dry-run={{DRYRUN}} black==24.2.0` | 是 |
| `USORT` | `python3 tools/lint/usort_linter.py -- @{{PATHSFILE}}` | `python3 tools/lint/pip_init.py --dry-run={{DRYRUN}} usort==1.0.8` | 是 |

`tools/lint/pip_init.py:27-45` 接受 `packages`（nargs="+"）与 `--dry-run`；lintrunner 用 `--dry-run={{DRYRUN}}` 传参。

【源码确认】`CONTRIBUTING.md:14-24` 的用法：

```bash
pip install lintrunner
lintrunner init          # 安装
lintrunner               # lint 本地改动
lintrunner f             # 格式化本地改动
lintrunner --all-files   # lint 全部文件
```

【源码确认】`torchrec/linter/module_linter.py` 是**独立于 lintrunner 的** docstring linter（`tools/lint/` 下没有它的注册项）：

- `MAX_NUM_ARGS_IN_MODULE_CTOR = 5`（`:16`）——**TorchRec module 构造函数最多 5 个参数**（不含 `self`）；
- 判定为 TorchRec module 的条件（`:110-118`）：基类含 `LazyModuleExtensionMixin`，或基类 `.attr == "Module"`；
- **跳过 `tests` 路径下的文件**（`:102`、`:120-121`）；
- 必须有 class docstring（`:123-132`）、必须含 `"Example:"` 段（`:135-142`）、必须含 `"Args:"` 段（`:145-159`）；
- `__init__` 与 `forward` 的每个参数名都必须出现在 docstring 中（`:170-216`、`:218-276`），`forward` 还必须有 `"Returns:"` 段（`:263-276`）；
- 输出是 JSON lint item（`:38-48`），格式 `path` / `line` / `char` / `severity` / `name` / `description`；
- 语法错误降级为 `syntax-error` warning（`:313-327`），并设 `bypassChangedLineFiltering: True`；
- 自身有单测 `torchrec/linter/tests/test_module_linter.py`（用 `hypothesis` + `unittest.mock.patch`）。

【设计推断】由于 `module_linter.py` 不在 `.lintrunner.toml` 也不在 pre-commit 中，**OSS CI 不强制执行 docstring 规范**；它更像是内部（Buck）流程的工具。贡献者仍应遵守，否则内部同步时会失败。

### 9.3 类型检查：pyre / pyrefly

【源码确认】`pyre.yml:26-33`：

```yaml
- name: Install dependencies
  run: >
    pip install torch --index-url https://download.pytorch.org/whl/nightly/cpu &&
    pip install fbgemm-gpu --index-url https://download.pytorch.org/whl/nightly/cpu &&
    pip install -r requirements.txt &&
    pip install pyre-check-nightly==$(cat .pyre_configuration | grep version | awk '{print $2}' | sed 's/\"//g')
- name: Pyre check
  run: pyre check
```

【待验证】**仓库根目录不存在 `.pyre_configuration` 文件**（本次 `find . -maxdepth 2 -name ".pyre_configuration"` 无结果，`ls -a` 也不含）。这意味着 `pyre.yml` 的 `cat .pyre_configuration` 会失败，pyre job 在当前工作区状态下**很可能直接报错**。可能是被 `.gitignore` 排除的内部文件，或该 workflow 已废弃但未删除。

【源码确认】代码中大量使用三种抑制/严格标记：

- `# pyre-strict`：仓库内 **336 个** Python 文件（`grep -rl "# pyre-strict" torchrec/ --include=*.py | wc -l`），如 `torchrec/utils/memory_snapshot_replay.py:8`、`torchrec/distributed/train_pipeline/tracing.py:8`、`torchrec/schema/utils.py:8`、`torchrec/linter/module_linter.py:8`、`torchrec/distributed/test_utils/multi_process.py:8`、`torchrec/distributed/test_utils/process_runner.py:8`；
- `# pyre-ignore[7]`（如 `tracing.py:119`）；
- `# pyrefly: ignore[...]`（如 `planner/planners.py:230`、`logger.py:170`、`tracing.py:75`）——**pyrefly 是与 pyre 并行的另一个检查器**，注释形式 `# pyrefly: ignore[bad-argument-type]`。

【设计推断】新代码应遵循「文件头加 `# pyre-strict` + 全量类型注解 + 局部用 `# pyrefly: ignore[<code>]` / `# pyre-ignore[<code>]` 精确抑制」的模式。仓库里没有 `mypy` / `pyright` 配置，也没有 `setup.cfg` / `pytest.ini` / `tox.ini`。

### 9.4 其它

【源码确认】`CONTRIBUTING.md:1-43`：PR 需 fork + 从 `main` 建分支、加测试、改 API 要更新文档、跑通测试、lint 通过、完成 CLA。

【源码确认】`codeql.yml:3-4` 注释说明 CodeQL 限定在 `main` 分支，是为了「never runs on the generated gh-pages branch, which contains only built HTML and no Python source」。

---

## 10. 关键源码/文件索引表

### 10.1 构建与依赖

| 文件 | 作用 | 关键行 |
| --- | --- | --- |
| `setup.py` | 版本生成、依赖读取、`find_packages`、metadata | `20-44`、`52-126` |
| `requirements.txt` | 开发/测试全量依赖 | `1-20` |
| `install-requirements.txt` | wheel 的 `install_requires`（不含 torch） | `1-5` |
| `pyproject.toml` | 仅 usort 配置 | `1-3` |
| `version.txt` | `1.11.0a0` | `1` |
| `CMakeLists.txt` | C++ 顶层；`BUILD_TEST` 选项；ABI 定义 | `7-43` |
| `torchrec/csrc/dynamic_embedding/CMakeLists.txt` | `tde_cpp_objs` 目标；`BUILD_REDIS_IO` | `7-25` |
| `test/cpp/dynamic_embedding/CMakeLists.txt` | 5 个 gtest 目标 | `7-17` |
| `contrib/dynamic_embedding/setup.py` | scikit-build 打包；nvcc 探测 | `16-60` |
| `contrib/dynamic_embedding/CMakeLists.txt` | `TDE_TORCH_BASE_DIR` / `TDE_WITH_CXX11_ABI` / `TDE_WITH_TESTING` | `7-41` |
| `torchrec/inference/CMakeLists.txt` | 推理 server（**路径硬编码，当前不可直接用**） | `11`、`15` |
| `torchrec/inference/README.md` | 推理完整构建/运行流程 | `14-103` |

### 10.2 测试

| 文件 | 作用 | 关键行 |
| --- | --- | --- |
| `torchrec/conftest.py` | TorchScript 缺失 → skipped | `22-39` |
| `test_installation.py` | 安装冒烟（2-rank DLRM 训练 10 步） | `23-26`、`74-141` |
| `torchrec/test_utils/__init__.py` | `get_free_port` / `init_process_group_single_rank` / `init_distributed_single_host` / `seed_and_log` / `skip_if_asan*` / `cuda_device_count` | `33-187` |
| `torchrec/test_utils/gpu.py` | `require_cuda_devices`（打印 GPU 诊断 JSON） | `17-59` |
| `torchrec/distributed/test_utils/multi_process.py` | `MultiProcessContext` / `MultiProcessTestBase` / `run_multi_process_func` | `67-156`、`159-324` |
| `torchrec/distributed/test_utils/process_runner.py` | `SingleProcessContext` / `check_required_env_vars` / `run_local_multi_process_func` | `59-94`、`112-140` |
| `torchrec/distributed/test_utils/test_model_parallel_base.py` | 各类 `ModelParallel*Base` 测试基类 | `76`、`198-223`、`336-354`、`582-593` |
| `torchrec/schema/utils.py` | `is_signature_compatible` | `38-116` |
| `torchrec/schema/api_tests/` | 7 个 API BC 快照测试 | — |
| `torchrec/linter/module_linter.py` | docstring linter | `16`、`85-280` |

### 10.3 调试与剖析

| 文件 | 作用 | 关键行 |
| --- | --- | --- |
| `torchrec/distributed/logger.py` | 5 类 logger、`LazyStr`、`_torchrec_method_logger` | `81-110`、`113-179`、`198-309` |
| `torchrec/distributed/logging_handlers.py` | `TorchrecComponent` / OSS no-op event logger / `_log_handlers` | `37-49`、`52-171`、`592` |
| `torchrec/distributed/types.py` | `EmbeddingEvent` / `CacheParams` / `KeyValueParams` | `165-177`、`656-712`、`720-790` |
| `torchrec/distributed/utils.py` | `maybe_annotate_embedding_event` / `ForkedPdb` | `894-904`、`906-925` |
| `torchrec/utils/memory_snapshot_replay.py` | 快照重放 CLI + `replay()` | `144-279` |
| `torchrec/utils/percentile_logger.py` | 指标分位数 | `17-60` |
| `torchrec/distributed/benchmark/base.py` | `BenchFuncConfig` / `_run_cuda_profiling` / `set_expandable_segments_env` | `513-531`、`1287-1384`、`1607-1673` |
| `torchrec/distributed/benchmark/benchmark_train_pipeline.py` | pipeline 基准主入口 | `74-180`、`340-460`、`608` |
| `torchrec/distributed/benchmark/yaml/*.yml` | 40+ 基准预设 | `base_pipeline_light.yml:1-41` |
| `benchmarks/ebc_benchmarks.py` | EBC vs FusedEBC（legacy） | `23-57`、`60-80` |
| `benchmarks/README.md` | legacy 基准结论（CUDA 11.7 / V100） | `1-124` |

### 10.4 Planner

| 文件 | 作用 | 关键行 |
| --- | --- | --- |
| `torchrec/distributed/planner/constants.py` | 带宽/容量/乘数常量、`DEFAULT_PERF_ESTIMATOR` | `16-50` |
| `torchrec/distributed/planner/types.py` | `Topology` / `ParameterConstraints` / `PlannerConfig` / `PerfModel` / `PlannerErrorType` | `986-1080`、`1645-1760`、`1861`、`1941-1959`、`2332-2420` |
| `torchrec/distributed/planner/planners.py` | `EmbeddingShardingPlanner`；成功/失败路径与诊断文本 | `773-886`、`1255-1368` |
| `torchrec/distributed/planner/stats.py` | `EmbeddingStats` | `150-159` |
| `torchrec/distributed/planner/shard_estimators.py` | `EmbeddingPerfEstimator` / `EmbeddingStorageEstimator` | `95-130`、`134-200` |
| `torchrec/distributed/planner/estimator/estimator.py` | `EmbeddingPerfEstimatorFactory` | `1823-1932` |
| `torchrec/distributed/planner/storage_reservations.py` | SKU-aware 报错 | `440-467` |
| `torchrec/distributed/planner/perf_models.py` | `NoopPerfModel` | `20` |

### 10.5 CI / 规范

| 文件 | 作用 |
| --- | --- |
| `.github/workflows/unittest_ci.yml` | GPU 单测矩阵（242 行） |
| `.github/workflows/unittest_ci_cpu.yml` | CPU 单测矩阵（191 行） |
| `.github/workflows/cpp_unittest_ci_cpu.yml` | C++ ctest |
| `.github/workflows/benchmark-nightly.yml` | 每日基准 + artifact |
| `.github/workflows/build-wheels-linux.yml` | nightly/release wheel |
| `.github/workflows/release_build.yml` | PyPI 发布 |
| `.github/workflows/validate-binaries.yml` + `validate-nightly-binaries.yml` | 二进制校验 |
| `.github/workflows/pyre.yml` / `codeql.yml` / `pre-commit.yaml` / `docs.yml` / `docs_preview.yml` / `build_dynamic_embedding_wheels.yml` | 静态检查、格式化、文档 |
| `.github/scripts/validate_binaries.sh` | 版本映射 + 冒烟 + 版本校验 |
| `.github/scripts/install_libs.sh` | wheel post-script（LD_LIBRARY_PATH + fbgemm） |
| `.github/scripts/run_benchmarks.sh` | 3 个基准用例（base pipeline / SDD / jagged tensor） |
| `.github/scripts/filter.py` / `split_snapshot.py` | 矩阵过滤 / snapshot 拆分 |
| `.pre-commit-config.yaml` / `.lintrunner.toml` / `tools/lint/*` | 格式化与 lint |
| `docs/source/conf.py` / `docs/Makefile` / `docs/requirements.txt` | Sphinx 构建 |

---

## 11. 待验证问题

1. **`.pyre_configuration` 缺失**：`.github/workflows/pyre.yml:31` 依赖 `cat .pyre_configuration`，但仓库中不存在该文件。pyre job 在当前状态下是否必然失败？是否被 `.gitignore` 排除？
2. **`docs/source/setup-torchrec.rst:26-31` 的兼容矩阵过期**：写着 Python 3.9–3.12 / CUDA 11.8–12.4，与 `setup.py:103`（`>=3.11`）和 CI（cu126/cu130）冲突。是否应更新？
3. **`docs/source/conf.py:36` 版本号硬编码 `1.0.0`**（且包在不会抛异常的 `try` 里），与 `version.txt:1` 的 `1.11.0a0` 不符。
4. **`EmbeddingPerfEstimatorFactory` 实际注册表内容**：`register("...")` 只出现在 `estimator.py:1832/1859` 的 docstring 里。OSS 侧 `_registry` 是否只有 `default_estimator`？可用硬件名需运行时 `_registry.keys()` 确认。
5. **`torchrec/inference/CMakeLists.txt:11/15` 的个人机路径**（`/home/paulzhan/...`）——该 server 构建当前不可用，且无 CI 覆盖。
6. **`unittest_ci_cpu.yml:136-137` 的临时 pin**（`torch-2.16.0.dev20261109+cpu`、`fbgemm_gpu-2026.10.12+cpu`）带 `TODO(T<TBD>)`，何时解除？
7. **C++ CI 测 Python 3.9/3.10**（`cpp_unittest_ci_cpu.yml:34-44`）而 Python 包要求 `>=3.11`——两套矩阵是否有意分离？
8. **CI 忽略列表与硬件的关系**：`unittest_ci.yml:216-238` 忽略的 13 个文件 + 7 个 glob 究竟是因为需要 >4 卡、特定拓扑，还是已知不稳定？仓库中无注释说明。
9. **`examples/ray`、`examples/cloud_deployment` 无 CI 覆盖**，可运行性未验证。
10. **`benchmarks/README.md:21-22` 的结论基于 CUDA 11.7 + V100**，与当前 cu126/cu130 + A10G 环境差异大，数字不可直接引用。
11. **`module_linter.py` 未接入 lintrunner / pre-commit**，OSS CI 是否完全不校验 docstring 规范？
12. **本工作区未装 `fbgemm_gpu`**，所有 Python 测试无法运行；`torch 2.9.1+cu128` 与 `version.txt` 推导的期望 `torch 2.16.*` 也不一致（`validate_binaries.sh:9-20`）。
