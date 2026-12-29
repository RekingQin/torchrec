# 工作流：训练模型 → 量化 → 打包 → 推理服务，以及 checkpoint 保存/加载

> 分析基准：仓库根目录 `/data/ruiqinchen/torchrec`，版本 `1.11.0a0`，分支 `feat/learning`，commit `23ccabed`。
> 标签约定：【源码确认】【运行验证】【设计推断】【待验证】。本文所有 `path:line` 均来自对当前工作区源码的实际读取。
> 模块内部细节（类/函数的逐行语义）不在本文展开，见：
> - 量化 / 推理 / IR / optim：[`../modules/optim-quant-inference.md`](../modules/optim-quant-inference.md)
> - DMP / 状态字典接口：[`../modules/distributed-dmp.md`](../modules/distributed-dmp.md)
> - 分片策略与通信：[`../modules/distributed-sharding.md`](../modules/distributed-sharding.md)
> - 计算内核（含量化 kernel）：[`../modules/distributed-kernels.md`](../modules/distributed-kernels.md)
> - 规划器：[`../modules/distributed-planner.md`](../modules/distributed-planner.md)
> - 建模原语：[`../modules/modeling-modules.md`](../modules/modeling-modules.md)

---

## 1. 文档定位与范围

本文回答两个问题：

1. **一个训练好的 TorchRec 模型，怎样变成一个可以在线提供服务的推理产物？**（工作流 A）
2. **训练过程中的模型权重与优化器状态怎样落盘、怎样再读回来？**（工作流 B）

两条工作流在"权重"这一层交汇：工作流 A 的输入正是工作流 B 的输出（或其派生的 state_dict）。本文按"阶段 → 入口函数 → 完整调用链 → 关键对象 → 失败/边界条件"组织，不重复模块文档中已有的逐函数解释。

【源码确认】TorchRec 自身**不提供** checkpoint 落盘/读取的实现（仓库中没有 `torchrec/distributed/checkpoint.py` 之类的文件）；它提供的是"把状态以 `ShardedTensor`/`DTensor` 形态暴露出来"与"把读回的状态正确分发到各分片"的机制，落盘由 `torch.save` 或 `torch.distributed.checkpoint`（DCP）完成。仓库内 DCP 的使用集中在测试与基准（`torchrec/distributed/tests/test_cw_checkpoint.py:16`、`test_twrw_checkpoint.py:17`、`torchrec/distributed/benchmark/benchmark_model_lifecycle.py:68`）。

---

## 2. 两条工作流总览

### 2.1 工作流 A：训练模型 → 量化 → 打包 → 推理服务

```mermaid
graph TD
    subgraph TRAIN["训练态（未分片或 DMP 分片）"]
      T0["用户模型<br/>EmbeddingBagCollection / EmbeddingCollection<br/>+ 稠密 arch"] --> T1["quantize_inference_model<br/>inference/modules.py:373"]
    end

    subgraph QUANT["量化"]
      T1 --> Q1["quantize_embeddings<br/>inference/modules.py:138<br/>torch.quantization.quantize_dynamic"]
      Q1 --> Q2["QuantEmbeddingBagCollection.from_float<br/>quant/embedding_modules.py:590"]
      Q2 --> Q3["quantize_state_dict<br/>quant/embedding_modules.py:217<br/>FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf"]
      Q3 --> Q4["IntNBitTableBatchedEmbeddingBagsCodegen<br/>uint8 weight + qscale/qbias"]
    end

    subgraph SHARD["推理分片"]
      Q4 --> S1["shard_quant_model<br/>inference/modules.py:491"]
      S1 --> S2["EmbeddingShardingPlanner(is_inference=True)<br/>inference/modules.py:594-619"]
      S2 --> S3["_shard_modules<br/>distributed/shard.py:216"]
      S3 --> S4["ShardedQuantEmbeddingBagCollection<br/>distributed/quant_embeddingbag.py:171"]
      S4 --> S5["QuantBatchedEmbeddingBag<br/>distributed/quant_embedding_kernel.py:332"]
      S5 --> S6["get_table_to_weights_from_tbe /<br/>assign_weights_to_tbe<br/>inference/modules.py:635 / :650"]
    end

    subgraph PACK["打包"]
      S6 --> P1["torchrec.fx.Tracer<br/>fx/tracer.py:27"]
      P1 --> P2["torch.fx.GraphModule"]
      P2 --> P3["torch.jit.script"]
      P3 --> P4["scripted_gm.save(output_path)<br/>inference/dlrm_packager.py:106"]
    end

    subgraph SERVE["服务"]
      P4 --> V1["server.cpp: torch::jit::load<br/>inference/server.cpp:146"]
      V1 --> V2["PredictorServiceHandler::Predict<br/>inference/server.cpp:50"]
      V2 --> V3["client.py: PredictorStub.Predict<br/>inference/client.py:115-118"]
    end

    LEG["legacy 路线：torch.package<br/>PredictFactoryPackager<br/>inference/model_packager.py:49"] -.替代打包.-> P4
    IR["IR 路线：encapsulate_ir_modules → torch.export<br/>ir/utils.py:135"] -.替代导出.-> P2
```

### 2.2 工作流 B：checkpoint 保存与加载

```mermaid
graph TD
    A["DMP.state_dict()<br/>model_parallel.py:830"] --> B["get_module() 剥掉 DMP 包装<br/>model_parallel.py:370"]
    B --> C["ShardedEmbeddingBagCollection.state_dict()"]
    C --> D["_pre_state_dict_hook<br/>embeddingbag.py:1193<br/>对每个 lookup 调 flush()"]
    D --> E["GroupedPooledEmbeddingsLookup.state_dict<br/>embedding_lookup.py:1219"]
    E --> F["BaseBatchedEmbeddingBag.state_dict<br/>batched_embedding_kernel.py:2564"]
    F --> G["get_state_dict<br/>embedding_kernel.py:417"]
    G --> H["ShardedTensor 或 DTensor<br/>embedding_kernel.py:592-626"]
    C --> I["post_state_dict_hook<br/>embeddingbag.py:1653<br/>写入 embedding_bags.{table}.weight"]
    I --> H

    J["DMP.fused_optimizer<br/>model_parallel.py:996"] --> K["CombinedOptimizer.state_dict<br/>optim/keyed.py:168"]
    K --> L["EmbeddingFusedOptimizer<br/>batched_embedding_kernel.py:1888"]
    L --> M["state[weight]['{table}.momentum1'] = ShardedTensor<br/>batched_embedding_kernel.py:2310"]

    H --> N["外部落盘<br/>torch.save / DCP save"]
    M --> N
    N --> O["外部读回<br/>torch.load / DCP load"]
    O --> P["DMP.load_state_dict<br/>model_parallel.py:849"]
    P --> Q["_load_state_dict<br/>model_parallel.py:869"]
    Q --> R["_FORCE_STATE_DICT_LOAD=True<br/>types.py:1313 → module.load_state_dict"]
    R --> S["_pre_load_state_dict_hook<br/>embeddingbag.py:1205<br/>ShardedTensor → 本地 Tensor"]
    S --> T["lookup.load_state_dict<br/>embedding_lookup.py:1238"]
    T --> U["lookup.purge()<br/>embeddingbag.py:1344-1348"]
    O --> V["optimizer.load_state_dict<br/>optim/keyed.py:206<br/>原地 copy 进已有 state 张量"]
```

### 2.3 两条工作流的交汇点

| 交汇点 | 训练侧 | 推理侧 | 证据 |
| --- | --- | --- | --- |
| 权重形态 | `ShardedTensor`/`DTensor`（fp32/fp16） | `uint8` 量化权重 + `weight_qscale` / `weight_qbias` | `embedding_kernel.py:417-627` vs `quant_state.py:57-98` |
| 键命名 | `<path>.embedding_bags.<table>.weight` | 同左（`post_state_dict_hook` 复用同一前缀） | `embeddingbag.py:1664` vs `quant_state.py:70` |
| 优化器状态 | `fused_optimizer.state_dict()`，键 `<path>.<table>.weight` → `{<table>.momentum1: ShardedTensor}` | **不存在**（量化路径不读取 optimizer state） | `batched_embedding_kernel.py:2169-2312`；`quant/embedding_modules.py` 全文无 `optimizer` 引用 |
| 分片元数据 | `ShardedEmbeddingTable.local_metadata` / `global_metadata` | 同一结构，但列宽按 `rounded_row_size_in_bytes` 重新计算 | `quant_embedding_kernel.py:60-100` |

【源码确认】量化路径完全丢弃 optimizer state：`quantize_state_dict` 只遍历 `module.state_dict()` 并断言末段为 `"weight"`（`quant/embedding_modules.py:227-232`），整个 `torchrec/quant/` 目录没有对 optimizer / `_in_backward_optimizers` 的任何引用。

---

## 3. 工作流 A：训练模型 → 量化 → 打包 → 推理服务

### 3.1 阶段 0：训练态产物的两种来源

| 来源 | 形态 | 能否直接量化 |
| --- | --- | --- |
| 未分片的训练脚本模型（`EmbeddingBagCollection` + 稠密 arch） | 普通 `nn.Module`，权重为 `nn.Parameter` | **可以**，`quantize_inference_model` 按 `torch.typename` 匹配 |
| `DistributedModelParallel` 包装后的模型 | 稀疏部分已被替换为 `ShardedEmbeddingBagCollection` | **不能**，`DEFAULT_QUANT_MAPPING` 中没有分片模块的键 |

【源码确认】`quantize_inference_model` 通过 `torch.typename(m)` 与 `DEFAULT_QUANT_MAPPING` 做字符串匹配（`inference/modules.py:451-456`），而 `DEFAULT_QUANT_MAPPING` 只登记了 `EmbeddingBagCollection` 与 `EmbeddingCollection`（`inference/modules.py:106-113`）。因此**量化必须发生在分片之前**。

【源码确认】唯一直接面向 DMP 的量化辅助是 `torchrec/quant/utils.py:72-116` 的 `meta_to_cpu_placement`：它检测 `_dmp_wrapped_module` 属性并 `assert type(module) == DistributedModelParallel`（`quant/utils.py:76`），把仍处于 `meta` 设备的 `QuantEmbeddingBagCollection` / `QuantEmbeddingCollection` 替换为 CPU 版本。这说明存在"先在 meta 设备上构建 DMP → 量化 → 落 CPU"的用法，但它作用于**已量化的子模块**，不是把分片模块转成量化模块。

### 3.2 阶段 1：量化

#### 3.2.1 入口与完整调用链

```
quantize_inference_model(model, quantization_mapping=None, per_table_weight_dtype=None,
                         fp_weight_dtype=torch.int8, quantization_dtype=torch.int8,
                         output_dtype=torch.float)                       # inference/modules.py:373
  ├─ 遍历 model.named_modules()                                           # :451
  │    ├─ typename 命中 quantization_mapping → 记入 additional_qconfig_spec_keys
  │    │                                 与 additional_mapping          # :454-456
  │    └─ typename == FEATURE_PROCESSED_EBC_TYPE → _quantize_fp_module   # :417-446 / :457-468
  │         （quant_prep_* → 写 qconfig → parent.register_module(name,
  │           QuantFeatureProcessedEmbeddingBagCollection.from_float(fp_module))）
  ├─ quant_prep_enable_register_tbes / _enable_cache_features_order      # :470-473
  └─ quantize_embeddings(...)                                            # :474-482
       └─ torch.quantization.quantize_dynamic(module, qconfig_spec, mapping, inplace)  # :163-168
            └─ (PyTorch 内部) 对命中模块调用 <量化类>.from_float(float_module)

QuantEmbeddingBagCollection.from_float(module)               # quant/embedding_modules.py:590
  ├─ assert hasattr(module, "qconfig")                       # :596-598
  ├─ _update_embedding_configs(deepcopy(configs), module.qconfig, pruning_dict)  # :602-608
  │    └─ 逐表写 config.data_type / config.num_embeddings_post_pruning  # :316-326
  ├─ device = quantize_state_dict(module, table_name_to_quantized_weights,
  │                               {name: data_type}, pruning_dict)       # :611-616
  └─ cls(configs, module.is_weighted(), device=device,
         output_dtype=module.qconfig.activation().dtype, ...)             # :617-635
```

【源码确认】`use_precomputed_fake_quant` 参数在两个 `from_float` 中都被声明但**从未使用**（`quant/embedding_modules.py:594`、`:1052`），属于遗留接口。

#### 3.2.2 权重如何量化

`quantize_state_dict`（`quant/embedding_modules.py:217-294`）是唯一的量化内核调用点：

1. **键解析**：遍历 `module.state_dict()`，用 `key.split(".")` 取 `splits[-2]` 为表名，并 `assert splits[-1] == "weight"`（`:227-232`）。这意味着**只有以 `.weight` 结尾的 state_dict 项会被量化**，其余键（例如 `weight_qscale`）会触发断言。
2. **meta 设备快路径**：若 `tensor.is_meta`，直接 `torch.empty((num_rows, dim*num_bits//8), dtype=uint8, device="meta")`，INT8/INT4/INT2 再额外造一个 `(num_rows, 4)` 的 `scale_shift`（`:243-260`）。这条路径让"先在 meta 上搭图、再灌权重"成为可能。
3. **剪枝行数**：`table_name_to_num_embeddings_post_pruning` 存在时先 `tensor = tensor[:num_rows, :]`（`:262-263`）。
4. **实际量化**：
   - `DataType.FP16` → `tensor.half().view(torch.uint8)`（`:265-268`）；
   - `DataType.FP32` → `tensor.float().view(torch.uint8)`（`:269-272`）；
   - 其余（INT8/INT4/INT2）→ `torch.ops.fbgemm.FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf(tensor, num_bits)`（`:274-278`）。
   - 非 float/float16 输入直接 `raise Exception(f"Unsupported dtype: {tensor.dtype}")`（`:279-280`）。
5. **拆分**：INT8/INT4/INT2 时 `quant_weight = quant_res[:, :-4]`、`scale_shift = quant_res[:, -4:]`（每行 4 字节 = 2×fp16 的 scale/shift），FP16/FP32 时 `scale_shift = None`（`:281-291`）。
6. 返回值是**最后一个被处理张量的 device**（`:240`、`:294`），即整个模块的 `device` 推断依赖 state_dict 遍历顺序。

【设计推断】`quantize_state_dict` 以 `module.state_dict()` 为输入，因此它对"未分片 EBC"和"分片后 EBC"都能工作——只要键以 `.weight` 结尾。但分片模块的 state_dict 值是 `ShardedTensor`（见 §4.2），`tensor.shape[0]` / `tensor.is_meta` / `torch.ops.fbgemm...` 都不适用于 `ShardedTensor`，所以实际上不可用。这一点在仓库中**没有显式断言**，标记为【待验证】。

#### 3.2.3 权重 / optimizer state 如何处理

| 对象 | 训练态 | 量化后 | 证据 |
| --- | --- | --- | --- |
| embedding 权重 | `nn.Parameter`（fp32/fp16），`embedding_bags.<table>.weight` | `uint8` **buffer**（不是 Parameter），`embedding_bags.<table>.weight` | `quant/embedding_modules.py:489-502`，注释明确"register as buffer ... cannot expose uint8 weights as parameters due to autograd restrictions"（`:490-493`） |
| INT4 / INT2 权重 | — | 包成 `UInt4Tensor` / `UInt2Tensor` 子类 | `quant/embedding_modules.py:495-498` |
| scale / bias | — | 合并在 weight 尾部 4 字节，或拆成 `weight_qscale` / `weight_qbias` 两个 buffer | `quant/embedding_modules.py:503-509`；由 `quant_state_dict_split_scale_bias` 决定 |
| optimizer state | `fused_optimizer.state_dict()` 中的 `momentum1` 等 | **丢弃** | `torchrec/quant/` 无 optimizer 引用 |
| 稠密部分 | fp32 | 可选 `quantize_dense` 转 fp16 + 前向 pre-hook | `inference/modules.py:325-351` |

【源码确认】`quantize_dense` 只支持 fp16：非 embedding 子模块统一 `mod.half()` 并注册 `quantize_feature` 作为 forward pre-hook；其他 dtype 直接 `raise NotImplementedError("only fp16 is supported for non-embedding module lowering")`（`inference/modules.py:341-348`）。`quantize_feature` 把 fp32/fp64 输入 `.half()`（`inference/modules.py:122-135`）。

#### 3.2.4 量化模块的构造与 TBE

`QuantEmbeddingBagCollection.__init__`（`quant/embedding_modules.py:357-520`）：

- 按 `(pooling, use_virtual_table)` 分组建 TBE（`:402-406`、`:412`），因此**同一 TBE 内的表共享 pooling 模式**。
- `EmbeddingLocation`：CPU → `HOST`，否则 → `DEVICE`（`:408-410`）。
- TBE 类选择：虚拟表 → `KVEmbeddingInference`，否则 → `IntNBitTableBatchedEmbeddingBagsCodegen`（`:441-445`）。
- `weight_lists` 为 `None`（未传 `table_name_to_quantized_weights`）时调用 `emb_module.initialize_weights()`（`:457-458`）。
- TBE **不注册**为子模块（放在普通 list `self._emb_modules` 中），除非 `register_tbes=True` 时额外挂到 `self.tbes`（`:381-383`、`:516-519`）。
- 为保持与 `nn.EmbeddingBag` 一致的 `state_dict`/`named_modules` 视图，用 `emb_module.split_embedding_weights_with_scale_bias(split_scale_bias_mode=2 if split else 0)` 把每张表注册成 `self.embedding_bags[name].weight` buffer（`:475-509`）。

【源码确认】`register_tbes` 直接决定 FX 图的形态：注册时 `forward` 调 `emb_op(...)` 生成 `call_module` 节点（可把 TBE 原样复制进 `fx.GraphModule`），未注册时调 `emb_op.forward(...)` 生成 `call_function` 节点（`quant/embedding_modules.py:566-579`，注释在 `:567`）。这是 §3.4 中 trace/script 能保住 TBE 的前提。

`QuantEmbeddingCollection.from_float` 结构相同（`quant/embedding_modules.py:1048-1087`），但**不支持** `pruning_dict`（签名里没有该参数，`:1057-1068`）。

#### 3.2.5 量化前后的 state_dict 形态

| 场景 | `state_dict()` 内容 |
| --- | --- |
| 训练态 `EmbeddingBagCollection` | `embedding_bags.<table>.weight` → `nn.Parameter` |
| 量化态 `QuantEmbeddingBagCollection`（`split_scale_bias=False`） | `embedding_bags.<table>.weight` → uint8 buffer，尾部 4 字节含 scale/shift |
| 量化态（`split_scale_bias=True`） | 额外 `embedding_bags.<table>.weight_qscale`、`...weight_qbias` |
| 量化态分片后（`split_scale_bias=True`） | 上述键的值变成 `ShardedTensor` 或 `List[Tensor]`（CW 的 qscale/qbias） |

【源码确认】分片侧由 `torchrec/distributed/quant_state.py` 接管：`post_state_dict_hook`（`:57-98`）把 `_table_name_to_sharded_tensor` 中的 `ShardedTensor` 写回 `destination[f"{prefix}{tables_weights_prefix}.{table_name}.weight"]`，并对 qscale/qbias 分别处理 `ShardedTensor`（RW）与 `List[Tensor]`（CW）两种形态（`:72-97`）。

### 3.3 阶段 2：推理分片与 kernel 选择

#### 3.3.1 `shard_quant_model`

```
shard_quant_model(model, world_size=1, compute_device="cuda", sharding_device="meta",
                  sharders=None, device_memory_size=None, constraints=None, ddr_cap=None,
                  sharding_plan=None, partitioner=None)          # inference/modules.py:491
  ├─ 若给定 sharding_plan：直接 _shard_modules(...) 并返回        # :540-552
  ├─ 若 constraints is None：收集表名后生成默认 constraints
  │      = ParameterConstraints(sharding_types=[TABLE_WISE],
  │                            compute_kernels=[EmbeddingComputeKernel.QUANT])  # :554-573
  ├─ hbm_cap = device_memory_size 或 torch.cuda 设备总显存或 None  # :575-582
  ├─ Topology(world_size, compute_device, local_world_size=world_size,
  │           hbm_cap, ddr_cap)                                  # :585-591
  ├─ EmbeddingShardingPlanner(topology, batch_size=1, constraints,
  │      enumerator=EmbeddingEnumerator(estimator=[EmbeddingPerfEstimator(is_inference=True),
  │                                             EmbeddingStorageEstimator]),
  │      storage_reservation=FixedPercentageStorageReservation(0.0),
  │      partitioner=partitioner).plan(model, sharders)          # :594-619
  └─ _shard_modules(module=model, device=sharding_device, plan=model_plan,
                    env=ShardingEnv.from_local(world_size, 0),
                    sharders=sharders or DEFAULT_SHARDERS)       # :621-630
```

关键结论：

- 【源码确认】**默认约束把每张表钉死在 `TABLE_WISE` + `QUANT`**（`inference/modules.py:567-573`），所以默认不会选到 `quant_uvm` / `quant_uvm_caching`；要 UVM 必须显式传 `constraints`。
- 【源码确认】`batch_size` 硬编码为 `1`（`inference/modules.py:592`），`storage_reservation` 百分比为 `0.0`（`:609-611`）——推理规划的显存预留全部交给 `EmbeddingStorageEstimator`。
- 【源码确认】`_shard_modules` 对非顶层可分片模块是**原地替换**（`distributed/shard.py:290-313` 的 `_replace` + `register_module`），只有当根模块本身可分片时才返回新对象（`shard.py:277-288`）。因此 `shard_quant_model` 返回的 `model` 与传入的 `model` 通常是同一个对象。

#### 3.3.2 推理 kernel 选择：`quant` / `quant_uvm` / `quant_uvm_caching`

| kernel | 枚举值 | `EmbeddingLocation` | 何时可选 | 证据 |
| --- | --- | --- | --- | --- |
| `QUANT` | `"quant"` | `DEVICE`（HBM） | 始终 | `embedding_types.py:96`、`:180-188` |
| `QUANT_UVM` | `"quant_uvm"` | `MANAGED`（UVM） | 仅 `compute_device_type == "cuda"` | `embedding_types.py:97`、`:189-194`、`:791-795` |
| `QUANT_UVM_CACHING` | `"quant_uvm_caching"` | `MANAGED_CACHING`（HBM cache + UVM） | 仅 `compute_device_type == "cuda"` | `embedding_types.py:98`、`:195-199`、`:791-795` |

调用链：`BaseQuantEmbeddingSharder.compute_kernels`（`embedding_types.py:785`）返回 `[QUANT]`（cuda 时追加 `QUANT_UVM` / `QUANT_UVM_CACHING`）→ 规划器枚举或用户 `constraints` 选定 `ParameterSharding.compute_kernel` → `sharder.shard()` → `QuantBatchedEmbeddingBag.__init__`（`quant_embedding_kernel.py:338`）中：`managed.append(compute_kernel_to_embedding_location(table.compute_kernel))`（device 非 cuda 时一律 `EmbeddingLocation.HOST`，`:350-357`）→ `_get_runtime_device(device, config, shard_index)`（`:375`）→ `_tbe_row_alignment = 16 if cuda else 1`（`:378-379`）→ `embedding_specs` 列宽（`split_scale_bias` 时用 `local_cols`，否则用 `table.embedding_dim`，`:387-399`）→ TBE 类选择（`lengths_to_tbe` → `IntNBitTableBatchedEmbeddingBagsCodegenWithLength`；`kv_zch_gpu_bucket_wise` → `KVZCHGPUBucketWiseEmbeddingInference`；虚拟表 → `KVEmbeddingInference`；否则 `IntNBitTableBatchedEmbeddingBagsCodegen`，`:409-418`）。

【源码确认】`_get_runtime_device`（`quant_embedding_kernel.py:167-198`）在 `device` 为 `meta` 或 `None` 时，会**从 `local_metadata.placement` / `global_metadata.shards_metadata[index].placement` 反推**运行设备：所有分片 placement 都是 CPU 才返回 `cpu`，否则返回 `cuda`。这是"meta 设备上分片、运行时再决定设备"的关键。

【源码确认】当 `device` 不是 cuda 时（CPU / MTIA），`managed` 一律为 `EmbeddingLocation.HOST`，即**即使 plan 里写了 `QUANT_UVM` 也会被降级成 host 放置**（`quant_embedding_kernel.py:351-357`）。CPU 场景下 `row_alignment` 为 1 而非 16（`:378-379`）。

【源码确认】规划器侧的带宽代价常量：`("cuda", QUANT) = 1 × hbm_mem_bw`、`("cuda", QUANT_UVM) = hbm_to_ddr_mem_bw / 10`、`("cuda", QUANT_UVM_CACHING) = (caching_ratio × hbm + (1-caching_ratio) × ddr) / 10`（`planner/constants.py:104-109`）。`QUANT_UVM` / `QUANT_UVM_CACHING` 在分组时被归一为 `QUANT`（`embedding_sharding.py:526-531`）。

#### 3.3.3 分片后 state_dict 与权重重装

【源码确认】分片会**重建 TBE 并重新初始化权重**，因此必须把量化权重搬回去。测试中的标准三步（`torchrec/inference/tests/test_inference.py:183-202`）：

```python
quantized_model = quantize_inference_model(model)
table_to_weight = get_table_to_weights_from_tbe(quantized_model)   # modules.py:635
sharded_quant_model, _ = shard_quant_model(quantized_model, ...)   # modules.py:491
assign_weights_to_tbe(quantized_model, table_to_weight)            # modules.py:650
```

- `get_table_to_weights_from_tbe` 遍历 `IntNBitTableBatchedEmbeddingBagsCodegen`，用 `module.split_embedding_weights()` + `module.embedding_specs` 建立 `{表名: (weight, qscale, qbias)}`（`inference/modules.py:640-647`）。
- `assign_weights_to_tbe` 反向对每个 TBE 调 `module.assign_embedding_weights(q_weights)`，并 `assert spec[0] in table_to_weight`（`inference/modules.py:654-662`）。
- 【源码确认】测试第 195 行传的是 `quantized_model` 而非 `sharded_quant_model`——这与 §3.3.1 的"原地替换"结论一致（两者是同一对象）。

【源码确认】分片后 state_dict 的两种形态由 `quant_state_dict_split_scale_bias` 决定（`quant_embeddingbag.py:258-293`）：

- `True` → 调 `_initialize_torch_state(tbes, table_name_to_parameter_sharding, tables_weights_prefix="embedding_bags")`（`:262-267`），走 `ShardedTensor` / `List[Tensor]` 路线；
- `False` → 断言**只允许 TABLE_WISE**（`:269-278`，错误信息要求设置 `FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS=True`），并把 lookup 的 `.weight` 逐个 `register_buffer` 到 `self.embedding_bags[table_name]`（`:280-293`）。

`ShardedQuantEmbeddingCollection` 侧逻辑相同但更严格：`quant_state_dict_split_scale_bias=False` 时额外断言 `not isinstance(env, Dict)`（"CPU sharding currently only support RW sharding where split scale and bias is required"，`quant_embedding.py:738-740`）。

【源码确认】`_initialize_torch_state`（`quant_state.py:103-299`）的要点：

- 逐 TBE 调 `tbe.split_embedding_weights_with_scale_bias(split_scale_bias_mode=2)`（`:146-149`）；
- INT4/INT2 权重包成 `UInt4Tensor` / `UInt2Tensor`（`:150-153`）；
- 单分片（TW）直接存 `local_shards[0].tensor`（`:268-271`），多分片则用 `ShardedTensorBase._init_from_local_shards_and_global_metadata`（`:286-295`）；
- qscale/qbias 必须同时存在或同时为 `None`，否则 `RuntimeError("Quantized table must provide both qscale and qbias: ...")`（`:179-185`）；
- CW 分片的 qscale/qbias 存成 `List[Tensor]`（每个 rank 都持有完整列表），RW 存 `ShardedTensor`（`:189-253`）；
- 最后注册 `post_state_dict_hook`（`:297-299`）。

### 3.4 阶段 3：打包

#### 3.4.1 路线一：TorchScript（当前 README 推荐）

入口 `torchrec/inference/dlrm_packager.py:74-107`：

```
main(argv)
  ├─ batch = create_training_batch(args)                # dlrm_predict.py:42
  ├─ model_config = DLRMModelConfig(..., sample_input=batch)   # dlrm_packager.py:91-102
  ├─ script_module = DLRMPredictFactory(model_config).create_predict_module(world_size=1)
  │                                                        # dlrm_packager.py:104
  └─ script_module.save(args.output_path)                  # dlrm_packager.py:106
```

`DLRMPredictFactory.create_predict_module`（`torchrec/inference/dlrm_predict.py:162-233`）：

```
create_predict_module(world_size, device)                            # dlrm_predict.py:162
  ├─ set_propogate_device(True)                                       # :164
  ├─ ebc = EmbeddingBagCollection(tables, device=meta)                # :181
  ├─ module = DLRMPredictModule(ebc, ..., dense_device=device)        # :183-191
  ├─ quant_model = quantize_inference_model(module)                   # :193
  ├─ sharder = QuantEmbeddingBagCollectionSharder(fused_params={
  │      **DEFAULT_FUSED_PARAMS, FUSED_PARAM_BOUNDS_CHECK_MODE: BoundsCheckMode.WARNING})  # :196-204
  ├─ sharded_model, _ = shard_quant_model(quant_model, compute_device=device,
  │        sharding_device=device, sharders=[sharder])                # :205-210
  ├─ sharded_model(batch)   # 首次前向，触发 input_dist / output_dist 惰性构建   # :223
  ├─ tracer = Tracer(leaf_modules=["IntNBitTableBatchedEmbeddingBagsCodegen"])  # :225
  ├─ gm = torch.fx.GraphModule(sharded_model, tracer.trace(sharded_model))      # :227-228
  └─ gm(batch); scripted_gm = torch.jit.script(gm); scripted_gm(batch)         # :230-232
```

【源码确认】**产物是 TorchScript 归档**（`scripted_gm.save(...)`），不是 `torch.package`。`torchrec/inference/README.md:4-6` 明确说明旧路线（torch.package + torch.deploy）已废弃并移入 `inference_legacy/`。

【源码确认】**调用签名不匹配**：`dlrm_packager.py:104` 调 `create_predict_module(world_size=1)`（只传 `world_size`），而 `dlrm_predict.py:162` 的签名是 `create_predict_module(self, world_size: int, device: str)`——`device` 是必需位置参数。照 README（`torchrec/inference/README.md:46`）执行会抛 `TypeError`。标记为【待验证】（需要实际运行确认是否被其他 import 覆盖），但从源码看这是确定的签名不一致。

#### 3.4.2 路线二：torch.package（legacy）

`PredictFactoryPackager`（`torchrec/inference/model_packager.py:49-123`）：

```
PredictFactoryPackager.save_predict_factory(predict_factory, configs, output,
                                            extra_files, loader_code=LOADER_CODE,
                                            package_importer=torch.package.sys_importer)
  └─ with PackageExporter(output, importer=package_importer) as pe:
       ├─ cls.set_extern_modules(pe)     # 子类实现，examples/inference_legacy/dlrm_packager.py:22-35
       ├─ cls.set_mocked_modules(pe)     # 子类实现，:38-43
       ├─ pe.extern(["sys"]); pe.intern("**")     # :81-82
       ├─ extra_files → save_text / save_binary；其他类型 raise ValueError   # :83-89
       └─ _save_predict_factory(pe, predict_factory, configs, loader_code)
            ├─ 去掉 <torch_package_x> 前缀             # :106-108
            ├─ pe.save_source_string("__module_loader", code)   # :110-113
            ├─ configs：str → save_text，否则 save_pickle 到 "__configs"   # :116-120
            └─ pe.save_module(predict_factory.__module__)     # :123
```

【源码确认】产物是 **zip 包**（`torch.package`），C++ 侧由 `torch.deploy` 起多 Python 解释器加载（`torchrec/inference/inference_legacy/README.md:4`）。`load_pickle_config` / `load_config_text` 依赖内部模块 `torch_package_importer`，其 import 被 `try/except ImportError` 吞掉（`model_packager.py:30-34`），所以在 OSS 环境调用会 `NameError`。

【源码确认】`examples/inference_legacy/dlrm_predict.py:126-193` 是 legacy 的 `DLRMPredictFactory`：它从包内 `load_pickle_config("config.pkl", DLRMModelConfig)` 读配置（`:128-130`），自己构造 `ParameterConstraints(TABLE_WISE, QUANT)`（`:168-173`），调 `quantize_embeddings(module, dtype=torch.qint8, inplace=True)`（`:175`），再用 `EmbeddingShardingPlanner` + `DistributedModelParallel(init_data_parallel=False)` 完成分片（`:177-193`）——**不经过 `quantize_inference_model` / `shard_quant_model`**。

#### 3.4.3 script / trace 各自的角色

| 步骤 | 作用 | 关键点 | 证据 |
| --- | --- | --- | --- |
| `torchrec.fx.Tracer.trace` | 把带 Python 动态类型（`NoWait`/`LazyAwaitable`）的模块转成 FX `Graph` | DMP 根节点时改用 `dmp_fx_trace_forward` 并给每个模块写 `_fx_path` | `fx/tracer.py:50-93` |
| `Tracer.is_leaf_module` | 让 TBE 成为叶子节点，避免 trace 钻进 FBGEMM 内部 | 按 `type(m).__name__ in self._leaf_modules` 判定 | `fx/tracer.py:42-48` |
| `Tracer.path_of_module` | 让**未注册**的 TBE 也能被 trace | 读 `mod._fx_path`，由 `quant/utils.py:23-59` 的 `populate_fx_names` 预先写入 | `fx/tracer.py:130-140`；`quant/utils.py:30-59` |
| `Tracer.create_arg` | 支持 `NoWait`（生成 `call_function` 节点）与 `LazyAwaitable`（提前 `wait()`） | — | `fx/tracer.py:95-128` |
| `torch.fx.GraphModule` | 把 Graph 与原模块组合成可执行模块 | TBE 因 `register_tbes=True` 以 `call_module` 形式被**原样复制**进 GraphModule | `quant/embedding_modules.py:566-579` |
| `torch.jit.script` | 生成可在 C++ 加载的 TorchScript | 依赖上一步已经是纯 FX 图（无 Python 动态语义） | `dlrm_predict.py:231` |

【源码确认】`register_tbes` 与 `_fx_path` 是这条链路能保住 TBE 的两个开关：`DEFAULT_FUSED_PARAMS` 默认打开 `FUSED_PARAM_REGISTER_TBE_BOOL=True` 与 `FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS=True`（`inference/modules.py:82-87`），`quantize_inference_model` 通过 `quant_prep_enable_register_tbes` 把属性写进量化前的模块（`inference/modules.py:470`），`from_float` 再读出来（`quant/embedding_modules.py:625-628`）。

### 3.5 阶段 4：C++ server 与 client

**协议**（`torchrec/inference/protos/predictor.proto:13-50`）：

- `SparseFeatures{num_features, lengths(bytes), values(bytes), weights(bytes)}`
- `FloatFeatures{num_features, values(bytes)}`
- `PredictionRequest{batch_size, float_features, id_list_features, id_score_list_features, embedding_features, unary_features}`
- `PredictionResponse{map<string, FloatVec> predictions}`
- `service Predictor { rpc Predict(PredictionRequest) returns (PredictionResponse) }`（同步）

**server**（`torchrec/inference/server.cpp`）：

```
main(argc, argv)                                   # server.cpp:133
  ├─ argc != 2 → usage: ts-infer <path-to-exported-model>   # :136-139
  ├─ module = torch::jit::load(argv[1])（失败返回 -1）        # :146-150
  ├─ torch::NoGradGuard; module.eval()                      # :152-153
  ├─ 构造 dummy 输入 dict（float_features 1×13 fp32；lengths/values 各 26 个，**kLong**）并前向一次  # :156-174
  └─ RunServer(FLAGS_port, module) → PredictorServiceHandler::Predict   # :176 / :50
       ├─ batchSize = blob.size() / (4 * numFloatFeatures)  # :60-61
       ├─ torch::from_blob 造 float_features(FP32)、lengths(INT32)、values(INT32)  # :65-88
       ├─ 三个张量 .to(torch::kCUDA) 塞进 c10::Dict        # :90-92
       ├─ output = module.forward({dict}).toGenericDict().at("default").toTensor()  # :97-98
       └─ predictions["default"] = FloatVec(data_ptr, +numel)   # :100-104
```

【源码确认】server 有两处需要注意的不一致：

1. sanity check 用 `torch::kLong` 造 lengths/values（`server.cpp:161-166`），而 `Predict` 里用 `torch::kInt32`（`:81-88`）。若模型对 dtype 敏感，sanity check 与真实请求走的不是同一条路。
2. `Predict` 内 `assert(batchSize == lengthsBlob.size() / (4 * numIdListFeatures))`（`:77-79`）——batch size 不匹配时在 release 构建（`NDEBUG`）下不会中止。

【源码确认】`torchrec/inference/CMakeLists.txt` 中 proto 路径与 `common.cmake` 路径被**硬编码为个人目录**：`/home/paulzhan/torchrec/torchrec/inference/protos/predictor.proto`（`:15`）与 `/home/paulzhan/grpc/examples/cpp/cmake/common.cmake`（`:11`）。README 的构建步骤（`torchrec/inference/README.md:62`）要求外部传 `-DCMAKE_PREFIX_PATH` / `-DFBGEMM_LIB`，但没有覆盖这两处硬编码。

**client**（`torchrec/inference/client.py`）：`create_training_batch`（`:20`）用 `RandomRecDataset` 造 batch；`create_request`（`:34`）用 `tensor.cpu().numpy().tobytes()`（`:37-38`）填 `FloatFeatures`（`:40-43`）与 `SparseFeatures`（`:45-49`），其余三类特征 `num_features=0` 占位（`:51-53`）；最后 `grpc.insecure_channel(...).PredictorStub(channel).Predict(request)`（`:115-118`）。

【源码确认】`client.py` 末尾有**两个** `if __name__ == "__main__":` 块（`:65` 与 `:120`），第二个只调 `logging.basicConfig()`，是冗余代码。

【源码确认】`dlrm_predict.py` 的 `DLRMPredictModule.predict_forward` 把稠密/稀疏输入组装成 `KeyedJaggedTensor`，输出 `{"default": predictions.to(cpu, non_blocking=True).float()}`（`:122-146`）；`PredictModule.forward` 统一包在 `torch.inference_mode()` 里（`inference/modules.py:308-312`），`PredictModule.state_dict` 直接透传内部模块的 state_dict（`:314-322`）。

### 3.6 `state_dict_transform.py` 的用途

三个函数，处理"含 `ShardedTensor` 的 state_dict"的跨 rank 汇聚与搬运（`torchrec/inference/state_dict_transform.py`）：

| 函数 | 作用 | 关键行为 | 证据 |
| --- | --- | --- | --- |
| `state_dict_gather(src, dst)` | 把 `src`（可能含 `ShardedTensor`）汇聚进 `dst`（普通张量） | `ShardedTensor.gather(out=dst_tensor if rank==0 else None, dtype=dst_tensor.dtype)`；普通张量直接 `copy_`；其他类型 `raise ValueError` | `:18-39` |
| `state_dict_all_gather_keys(state_dict, pg)` | 收集所有 rank 的键并去重排序 | `dist.all_gather_object` | `:42-61` |
| `state_dict_to_device(state_dict, pg, device)` | 把 state_dict 整体搬到指定 device | `Shard.from_tensor_and_offsets(...)` 重建分片；本 rank 不存在的键补一个空 `ShardedTensor._init_from_local_shards([], [], process_group=pg)` 以保持全 rank 同步 | `:64-108` |

【源码确认】仓库内**唯一的实际调用方**是 `examples/retrieval/two_tower_train.py`（`:27-30` import，`:177-182` 调 `state_dict_to_device`，`:195` 调 `state_dict_gather`），用于"把 DMP 的分片 state_dict 搬到 CPU → gather 进一个未分片的 CPU 模型 → 建 FAISS 索引"。`torchrec/inference/inference_legacy/state_dict_transform.py` 是同一组函数的旧副本（`state_dict_gather` 少了 `dtype=` 参数，`:30`）。

【源码确认】`examples/retrieval/two_tower_train.py:228-231` 之后调 `quantize_embeddings(model, dtype=torch.qint8, inplace=True)` 再 `torch.save(quant_model.state_dict(), ...)`。但此处的 `model` 是 `DistributedModelParallel`（`:144-147`），其 EBC 已被替换为 `ShardedEmbeddingBagCollection`，而 `quantize_embeddings` 的 `qconfig_spec` / `mapping` 只登记了 `trec.EmbeddingBagCollection`（`inference/modules.py:152-157`）——因此这段量化对分片模型很可能**不生效**。标记为【设计推断】+【待验证】。

### 3.7 完整调用链（端到端，TorchScript 路线）

```
[训练]  训练脚本 → DistributedModelParallel → ShardedEmbeddingBagCollection
        → DMP.state_dict() / fused_optimizer.state_dict() → 落盘            （见 §4）
[量化]  读回权重 → 未分片 EmbeddingBagCollection
        → quantize_inference_model                    inference/modules.py:373
        → quantize_embeddings → <量化类>.from_float   modules.py:138 / quant/embedding_modules.py:590
        → quantize_state_dict → IntNBitTableBatchedEmbeddingBagsCodegen     quant/embedding_modules.py:217 / :446
[分片]  shard_quant_model → EmbeddingShardingPlanner.plan → _shard_modules
                inference/modules.py:491 / :594 / distributed/shard.py:216
        → QuantEmbeddingBagCollectionSharder.shard    distributed/quant_embeddingbag.py:406
        → ShardedQuantEmbeddingBagCollection.__init__ → create_infer_embedding_bag_sharding
                quant_embeddingbag.py:184 / :137
        → _create_lookups → QuantBatchedEmbeddingBag → _initialize_torch_state
                quant_embedding_kernel.py:332 / quant_state.py:103
        → get_table_to_weights_from_tbe / assign_weights_to_tbe  inference/modules.py:635 / :650
[打包]  Tracer(leaf_modules=[TBE]).trace → fx.GraphModule → torch.jit.script → .save()
                fx/tracer.py:51 / inference/dlrm_predict.py:227-233
[服务]  torch::jit::load → PredictorServiceHandler::Predict → gRPC
                inference/server.cpp:146 / :50 ；client.py:115
```

### 3.8 失败与边界条件（工作流 A）

| 条件 | 行为 | 证据 |
| --- | --- | --- |
| float 模块没有 `qconfig` | `AssertionError: EmbeddingBagCollection input float module must have qconfig defined` | `quant/embedding_modules.py:596-598`、`:1054-1056` |
| 量化 state_dict 键不以 `.weight` 结尾 | `assert splits[-1] == "weight"` 失败 | `quant/embedding_modules.py:231` |
| 权重 dtype 不是 float/float16 | `Exception(f"Unsupported dtype: {tensor.dtype}")` | `quant/embedding_modules.py:279-280`；kernel 侧同 `quant_embedding_kernel.py:115-116` |
| 量化 EBC 中表名重复 | `ValueError(f"Duplicate table name {table.name}")` | `quant/embedding_modules.py:394-396` |
| pooled 表带 `grouped_int4_group_size` | `ValueError("grouped_int4_group_size is only supported for EmbeddingCollection virtual tables, ...")` | `quant/embedding_modules.py:397-401`；kernel 侧 `quant_embedding_kernel.py:403-407`、`:740-744` |
| 非 embedding 模块 lowering 到非 fp16 | `NotImplementedError("only fp16 is supported for non-embedding module lowering")` | `inference/modules.py:346-348` |
| `split_scale_bias=False` 且用了 RW/CW | `AssertionError`，错误信息提示设置 `FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS=True` | `quant_embeddingbag.py:276-278`；`quant_embedding.py:749-751` |
| qscale 与 qbias 只有一方为 `None` | `RuntimeError("Quantized table must provide both qscale and qbias: ...")` | `quant_state.py:179-185` |
| `assign_weights_to_tbe` 缺表 | `AssertionError: {spec[0]} not in table_to_weight` | `inference/modules.py:658` |
| 推理分片类型不是 TW/RW/CW | `ValueError(f"Sharding type not supported {sharding_type}")` | `quant_embeddingbag.py:167-168`；`quant_embedding.py:239-242`、`:263-266` |
| EC 侧 CPU 混合分片且 `split_scale_bias=False` | `AssertionError: CPU sharding currently only support RW sharding where split scale and bias is required` | `quant_embedding.py:738-740` |
| 虚拟表（KV ZCH）缺少 `shard_index` | `AssertionError: valid shard_index must be provided for kv zch batch embedding to compute shard offsets` | `quant_embedding_kernel.py:420-423`、`:688-691` |
| `KV_ZCH_GPU_BUCKET_WISE` 未在所有虚拟表上声明 | `ValueError("KV_ZCH_GPU_BUCKET_WISE must be declared on every virtual table in a TBE")` | `quant_embedding_kernel.py:871-880` |
| `KV_ZCH_GPU_BUCKET_WISE` + `lengths_to_tbe` | `ValueError("KV_ZCH_GPU_BUCKET_WISE requires offsets-based lookup")` | `quant_embedding_kernel.py:409-410` |
| 同 TBE 内表 `grouped_int4_group_size` 不一致 | `ValueError("Tables batched into one TBE must share grouped_int4_group_size, got ...")` | `quant_embedding_kernel.py:149-164` |
| `_shard_modules` 找不到 sharder | `AssertionError: Could not find a valid sharder type for {type(module)}` | `distributed/shard.py:108-110` |
| `dlrm_packager.py` 调 `create_predict_module(world_size=1)` | 缺 `device` 位置参数 → `TypeError`（签名不一致） | `dlrm_packager.py:104` vs `dlrm_predict.py:162` |

---

## 4. 工作流 B：checkpoint 保存与加载

### 4.1 保存：`DMP.state_dict` 的生成链

```
DistributedModelParallel.state_dict(destination=None, prefix="", keep_vars=False)
                                                        # model_parallel.py:830
  ├─ state_dict = get_module(self).state_dict(...)       # :837（get_module 只剥 DMP，见 :370）
  ├─ consume_prefix_in_state_dict_if_present(state_dict, prefix + "module.")  # :841-843
  │      _DDP_STATE_DICT_PREFIX = "module."              # model_parallel.py:93
  └─ add_prefix_to_state_dict(state_dict, prefix)        # :844（utils.py:418-438，含 _metadata）
```

`get_module` 只剥掉 DMP 自身、**不剥 DDP**（`model_parallel.py:370`），所以稠密部分由 DDP 产生的 `module.` 前缀必须显式 `consume_prefix_in_state_dict_if_present` 去掉。

稀疏部分走 `ShardedEmbeddingBagCollection` 的 hooks：

```
ShardedEmbeddingBagCollection.state_dict()
  ├─ _pre_state_dict_hook(self, prefix, keep_vars)   # embeddingbag.py:1193
  │    └─ for lookup in self._lookups:（剥 DDP）lookup.flush()   # :1198-1202
  ├─ nn.Module.state_dict 递归 → GroupedPooledEmbeddingsLookup.state_dict  # embedding_lookup.py:1219
  │    └─ 每个 emb_module.state_dict(destination, prefix, keep_vars)        # :1230-1232
  │         └─ BaseBatchedEmbeddingBag.state_dict → self.flush()           # batched_embedding_kernel.py:2564-2570
  │              └─ get_state_dict(self._config.embedding_tables, self.split_embedding_weights(),
  │                     self._pg, destination, prefix,
  │                     realign_shard_devices=_weights_may_be_off_plan_device(self))  # :2571-2579
  └─ post_state_dict_hook(module, destination, prefix, _local_metadata)    # embeddingbag.py:1653
       ├─ destination[f"{prefix}embedding_bags.{table}.weight"] = ShardedTensor / DTensor  # :1660-1671
       └─ KV 后端表：deepcopy 后用 get_named_split_embedding_weights_snapshot() 填有效快照，
            虚拟表额外写 weight_id / bucket / metadata     # :1673-1763
```

【源码确认】`flush()` 的语义是"让 KV/RocksDB 后端在 checkpoint 前落盘"，SSD kernel 的 `state_dict` 注释明确依赖 `ShardedEmbeddingBagCollection._pre_state_dict_hook()` 中的 flush（`batched_embedding_kernel.py:2728-2729`）。`purge()` 在加载前对称调用（`embeddingbag.py:1344-1348`）。

### 4.2 `ShardedTensor` / `DTensor` 形态

`get_state_dict`（`torchrec/distributed/embedding_kernel.py:417-627`）是"张量 → 分布式视图"的唯一转换点：

| 分支 | 条件 | 产物 | 证据 |
| --- | --- | --- | --- |
| DTensor | `embedding_table.dtensor_metadata is not None and pg is not None` | `DTensor.from_local(LocalShardsWrapper(...), device_mesh, placements, shape, stride, run_check=False)` | `:495-521`、`:603-626` |
| ShardedTensor | `embedding_table.global_metadata is not None and pg is not None` | `ShardedTensor._init_from_local_shards_and_global_metadata(local_shards, sharded_tensor_metadata, process_group=pg)` | `:522-583`、`:592-602` |
| 普通张量 | 以上都不满足（例如 `pg is None`） | 直接 `destination[weights_key] = param`，量化时额外写 `_qscale` / `_qbias` | `:585-590` |

关键细节：

- 【源码确认】量化 kernel 的 `param` 是三元组 `(weight, qscale, qbias)`，`is_quant` 判定为 `compute_kernel in [QUANT, QUANT_UVM, QUANT_UVM_CACHING]`（`:468-482`）；无 `pg` 时 qscale/qbias 以独立键落进 destination（`:587-590`）。
- 【源码确认】`global_metadata.tensor_properties` 会被就地改写为本地 `param.dtype` / `requires_grad`（`:525-529`）——即 **state_dict 的 dtype 反映本地分片而非配置**。
- 【源码确认】虚拟表（`use_virtual_size`）走特殊路径：把非本 rank 的 `shards_metadata` 的 offsets/sizes 置零，本 rank 用 `local_metadata`，后续 rank 用 `[local_sizes[0], 0]`（`:532-563`）。
- 【源码确认】`realign_shard_devices` 仅在 `weight_init_on_cpu` 构建的 kernel 上为 `True`（`:385-399`、`:570-575`）；其余情况保持 `ShardedTensor` 的 device 断言"武装"状态，用注释原话：*"a shard whose device disagrees with the plan is a genuine bug and `ShardedTensor`'s device assertion is what surfaces it"*（`:389-392`）。
- 【源码确认】`_initialize_torch_state`（`embeddingbag.py:1350-1783`）在**构造期**就把 `ShardedTensor` 建好并缓存到 `_model_parallel_name_to_sharded_tensor`，`post_state_dict_hook` 只是复用（`:1512-1514` 注释："created ShardedTensors once in init, use in post_state_dict_hook"）。构造时用 `sharding_spec.build_metadata(...)` + `_init_from_local_shards_and_global_metadata` 以**避免 all_gather 集合通信**（`:1549-1552`）。
- 【源码确认】本 rank 没有分片的表会注册一个 `nn.Parameter(torch.empty(0))`，并挂上 `EmptyFusedOptimizer()`（`embeddingbag.py:1451-1464`）。
- 【源码确认】`EmbeddingComputeKernel.CUSTOMIZED_KERNEL` 的表完全跳过 state_dict 处理，由子类自行实现（`embeddingbag.py:1380-1386`、`:1408-1412`）。

### 4.3 fused optimizer state 的保存

`EmbeddingFusedOptimizer`（`torchrec/distributed/batched_embedding_kernel.py:1888-2328`）把 TBE 的 optimizer state 包装成与权重同构的分布式视图：

```
EmbeddingFusedOptimizer.__init__(config, emb_module, pg, create_for_table=None, ...)
  ├─ 逐表收集 optimizer_states / local_metadata / embedding_weights / dtensor_metadata  # :2100-2127
  ├─ weight = ShardedTensor._init_from_local_shards_and_global_metadata(...)            # :2164-2168
  ├─ params[table_config.name + ".weight"] = weight;  state[weight] = {}                 # :2169-2179
  ├─ sharding_dim = 1 if local_cols != embedding_dim else 0                              # :2181-2183
  ├─ is_grid_sharded = (local_cols != embedding_dim and local_rows != num_embeddings)    # :2185-2190
  ├─ get_sharded_optim_state(momentum_idx, state_key)  # :2196；三种形态见下表；组装 ShardedTensor/DTensor  # :2240-2292
  ├─ state[weight][f"{table}.{cur_state_key}"] = get_sharded_optim_state(...)            # :2303-2312
  └─ super().__init__(params, state, [param_group])   # KeyedOptimizer                   # :2314
```

三种 optimizer state 形态的元数据构造函数：

| 形态（判定条件） | 构造函数 | shard_sizes / offsets | 证据 |
| --- | --- | --- | --- |
| 单值（`nelement()==1` 且 `state_key != "momentum1"`） | `get_optimizer_single_value_shard_metadata_and_global_metadata` | `shard_sizes=[1]`、`shard_offsets=[offset]`（按分片序号递增）；全局 size = 分片数 | `:2205-2216`、`:1917-1951` |
| rowwise（`dim()==1`） | `get_optimizer_rowwise_shard_metadata_and_global_metadata` | `shard_sizes=[table_shard.shard_sizes[0]]`；CW 时按列 offset 排序并手工造 rowwise offset；grid sharding 用 rolling offset | `:2217-2228`、`:1953-2017` |
| pointwise（其余） | `get_optimizer_pointwise_shard_metadata_and_global_metadata` | 与 weight 分片元数据同形 | `:2229-2238` |

【源码确认】向后兼容：第 0 个 state 一律命名为 `"momentum1"`，其余用 TBE 报告的 key（`batched_embedding_kernel.py:2303-2309`）；`momentum1` 是 `rowwise_adagrad` 的 rowwise state，注释明确写了这一特例（`:2206-2207`）。

【源码确认】`KeyedOptimizer.state_dict()`（`torchrec/optim/keyed.py:168-201`）：

- `ret_state` 的键是 **参数键**（不是 `torch.Optimizer` 的参数下标），通过 `param_to_key` 反查（`:180-185`）；
- 嵌套 dict 中有 `state_dict()` 方法的对象会被递归展开（`_extract_state_dict_content`，`:80-104`）；
- `param_groups` 默认**不保存**，需 `save_param_groups(True)` 才写入（`:199-200`、`:314-315`）；注释解释原因：分布式下并非所有 rank 都持有所有参数，且 param_groups 通常在训练初始化时重设（`:42-47`）。

### 4.4 加载：`load_state_dict` 链

```
DistributedModelParallel.load_state_dict(state_dict, prefix="", strict=True)   # :849
  └─ _load_state_dict(self, state_dict, prefix, strict)                        # :869
       ├─ module = get_module(module)                                          # :878
       ├─ 若是 DDP：consume_prefix_in_state_dict_if_present(state_dict, prefix)
       │          add_prefix_to_state_dict(state_dict, prefix + "module.")      # :879-883
       ├─ 若 getattr(module, "_FORCE_STATE_DICT_LOAD", False):                 # :884
       │    return module.load_state_dict(state_dict, strict=strict)           # :885
       │      （ShardedModule._FORCE_STATE_DICT_LOAD = True，types.py:1313）
       └─ 否则 module._load_from_state_dict(state_dict, prefix, {}, strict,
              missing_keys, unexpected_keys, [])                                # :887-889
            并对每个 child 递归 self._load_state_dict(
                child, filter_state_dict(state_dict, prefix + name), "", strict)  # :890-898
```

【源码确认】`_FORCE_STATE_DICT_LOAD` 是稀疏模块必须走自定义加载的原因：稀疏权重是 `ShardedTensor`/`DTensor`，`nn.Module._load_from_state_dict` 的普通张量 `copy_` 路径无法处理。

`ShardedEmbeddingBagCollection` 侧的三个 hook（`embeddingbag.py:1775-1781` 注册）：

```
nn.Module.load_state_dict
  ├─ _pre_load_state_dict_hook(self, state_dict, prefix, *args)   # embeddingbag.py:1205
  │    for table_name in self._model_parallel_name_to_local_shards:
  │      ├─ 虚拟表：删掉 weight_id / bucket / metadata / weight 键，
  │      │           并把 weight 键记入 self._skip_missing_weight_key  # :1216-1238
  │      ├─ key 不在 state_dict → continue                          # :1242-1244
  │      ├─ src 是 ShardedTensor → 取 local_shards()；CW 多分片合并（cat/view）  # :1254-1278
  │      ├─ src 是 DTensor       → to_local() 后同上               # :1279-1300
  │      ├─ src 是普通 Tensor    → 按 model 的 shard metadata 切片后 cat  # :1301-1338
  │      └─ 其他类型 → RuntimeError(f"Unexpected state_dict key type {type(...)} found for {key}")  # :1339-1342
  │    最后对每个 lookup 调 lookup.purge()                          # :1344-1348
  ├─ 递归 _load_from_state_dict → lookup.load_state_dict            # embedding_lookup.py:1238
  └─ _post_load_state_dict_hook：把 _skip_missing_weight_key 从 missing_keys 移除  # :1765-1773
```

【源码确认】`_checkpoint_load_concat_on_cpu`（由 fused param `FUSED_PARAM_CHECKPOINT_LOAD_CONCAT_ON_CPU = "checkpoint_load_concat_on_cpu"` 控制，`distributed/fused_params.py:40`）让 CW 多分片合并走 `_concatenate_tensors_on_cpu` 而非 `torch.cat`（`embeddingbag.py:1272-1276`、`:1294-1298`、`:1334-1336`）；开启时打印日志（`:757-761`）。

【源码确认】`merging_cw_local_shards_by_view()` 开启时，CW 多分片优先用 `view_cw_local_shards` 做零拷贝合并（`embeddingbag.py:1260-1266`、`:1286-1290`；开关定义在 `distributed/shards_wrapper.py:68`）。

### 4.5 跨分片方案变化（reshard）时的兼容性

【源码确认】`_pre_load_state_dict_hook` 只处理"**源状态 → 本地分片**"的三种形态，**不做跨方案重切**：

- 源是 `ShardedTensor`：直接用 `state_dict[key].local_shards()`（`embeddingbag.py:1254-1278`），随后被 `lookup.load_state_dict` 拷进本地 TBE slice。若 checkpoint 中该 rank 的分片形状与当前 plan 不一致，`copy_` 会因形状不匹配失败。
- 源是普通（全量）`Tensor`：**会按当前 plan 的 shard offsets/sizes 切片**（`embeddingbag.py:1301-1338`），这才是真正的"未分片 → 分片"路径。
- 源是 `DTensor`：`to_local()` 后按本地分片处理（`:1279-1300`）。

因此，**"换分片方案后仍能加载"这一能力依赖外部 checkpoint 读取器**（DCP 的 reshard-on-load），而不是 TorchRec 的 hook。标记为【设计推断】+【待验证】。

TorchRec 侧与 reshard 相关的两个入口：

| 入口 | 作用 | 证据 |
| --- | --- | --- |
| `DistributedModelParallel.reshard(changed_shard_to_params, sharded_module_fqn=None)` | 训练期**动态**改分片方案：找到 sharder → `sharder.reshard(sharded_module, delta_plan, env, device)` → 重建 `self._optim` → 更新 `self._plan.plan[fqn]`；返回搬运的数据量 | `model_parallel.py:1011-1123`（注释说明"After resharding, the optimizer state is maintained for the module"，`:1064`） |
| `ShardedQuantEmbeddingModuleState._load_from_state_dict` | 量化分片模块的加载：支持 sharded→sharded（**仅"identically sharded"**）、non-sharded→sharded（按 offsets/sizes 切片，支持 ndim 1/2）、`List[Tensor]`↔`Tensor`/`List[Tensor]`（CW 的 qscale/qbias） | `quant_state.py:301-383`；`assert copied, "Incompatible state_dict"`（`:338`）；ndim>2 → `RuntimeError("Tensors with ndim > 2 are not supported")`（`:361-362`）；list 长度不一致 → `AssertionError`（`:370-373`） |

【源码确认】`sharded → sharded` 路径要求 `dst_local_shard.metadata.shard_offsets/shard_sizes` 与 `src_local_shard` **完全相等**，否则 `assert copied, "Incompatible state_dict"`（`quant_state.py:326-338`）。这是量化侧对 reshard 的显式限制。

【源码确认】`KeyedOptimizer.load_state_dict` 对 optimizer state 的分片数与形状有硬校验：

- 参数个数不一致 → `ValueError(f"Different parameter count: {len(state)} vs {len(new_state)}")`（`optim/keyed.py:226-229`）；
- 单参数 state 项数不一致 → `ValueError(f"Different state size: ...")`（`:235-238`）；
- `ShardedTensor` 分片数不一致 → `ValueError(f"Different number of shards {num_shards} vs {num_new_shards} for the path of {json.dumps(parent_keys)}")`（`:127-134`）；
- **CW 分片允许形状不同**：`shard.tensor.resize_(new_shard.tensor.shape)` 后再 `copy_`（`:136-140`）。

### 4.6 `DMP.state_dict` 与 `optim.state_dict` 的对应关系

| 维度 | `DMP.state_dict()` | `DMP.fused_optimizer.state_dict()` |
| --- | --- | --- |
| 顶层结构 | `OrderedDict[str, Tensor \| ShardedTensor \| DTensor]` | `{"state": {...}}`（默认不含 `param_groups`） |
| 稀疏键 | `<path>.embedding_bags.<table>.weight` | `<path>.<table>.weight` → `{"<table>.momentum1": ShardedTensor, ...}` |
| 键来源 | `post_state_dict_hook` 写 `f"{prefix}embedding_bags.{table_name}.weight"`（`embeddingbag.py:1664`） | `EmbeddingFusedOptimizer` 写 `params[table + ".weight"]`（`batched_embedding_kernel.py:2169`、`:2179`），`CombinedOptimizer` 再前置模块路径（`optim/keyed.py:381-401`） |
| 路径前缀 | 模块 FQN（`named_children` 递归） | `_fused_optim_impl` 用同一套 `path + "." + name` 递归（`model_parallel.py:696-702`） |
| 值形态 | `ShardedTensor` / `DTensor` | 同样 `ShardedTensor` / `DTensor`（optimizer 侧构造见 `batched_embedding_kernel.py:2196-2292`） |
| 稠密部分 | DDP 的 `module.` 前缀被剥掉（`model_parallel.py:841-843`） | 稠密参数由 `KeyedOptimizerWrapper` 之类的外部优化器持有，不在 `fused_optimizer` 里 |

【源码确认】两者**键名不同构**：模型侧多一层 `embedding_bags.`（pooled）或 `embeddings.`（sequence，见 `quant_state.py:430-441` 的 `get_param_id_from_type`），优化器侧没有这一层。保存/加载时不能直接互相套用键。

【源码确认】`_fused_optim_impl` 用 `module_id_cache` 去重：同一模块在多个 FQN 下只收集一次 optimizer，否则会造成 `CombinedOptimizer` 里 state 重复、"save/load 不对称"（`model_parallel.py:680-694`，注释在 `:684-686`）。`_shard_modules_impl` 侧有对称的 `module_id_cache`（`:716-731`）。

【源码确认】`sharded_parameter_names` 的用途是**把稀疏参数排除在 DDP 梯度同步之外**：`DefaultDataParallelWrapper.wrap` 用 `DistributedModelParallel._sharded_parameter_names(dmp._dmp_wrapped_module)` 构造 `params_to_ignore`，再交给 `_ddp_wrap`（`model_parallel.py:343-349`、`:307-313`）。默认实现只是 `named_parameters` 的键（`distributed/types.py:1422-1424`）；`ShardedEmbeddingBag` 覆盖为"DP 分片时产出空"（`embeddingbag.py:2829-2834`）。

### 4.7 端到端示例：把分片 checkpoint 汇聚回未分片模型

【源码确认】`examples/retrieval/two_tower_train.py:175-196` 是仓库内唯一完整演示：

```python
checkpoint_pg = dist.new_group(backend="gloo")
cpu_state_dict = state_dict_to_device(model.state_dict(), pg=checkpoint_pg, device=torch.device("cpu"))
# 在 rank 0 上构造一个 meta 设备的未分片模型并 to_empty(device="cpu")
ebc_cpu = EmbeddingBagCollection(tables=eb_configs, device=torch.device("meta"))
two_tower_train_cpu = TwoTowerTrainTask(TwoTower(ebc_cpu, layer_sizes))
if rank == 0:
    two_tower_train_cpu = two_tower_train_cpu.to_empty(device="cpu")
state_dict_gather(cpu_state_dict, two_tower_train_cpu.state_dict())
dist.barrier()
```

要点：`state_dict_to_device` 保证**所有 rank 都参与**（本 rank 不存在的键补空 `ShardedTensor`，`state_dict_transform.py:100-107`），`state_dict_gather` 内部 `ShardedTensor.gather(out=... if rank==0 else None)` 同样是集合操作（`:32-35`）。用 `gloo` 而非 `nccl` 是因为目标在 CPU。

### 4.8 失败与边界条件（工作流 B）

| 条件 | 行为 | 证据 |
| --- | --- | --- |
| `ShardedTensor` 初始化失败 | 包装成 `RuntimeError(f"Failed to initialize sharded tensor for table '{table_name}': {e}")` | `embeddingbag.py:1619-1634` |
| `_pre_load_state_dict_hook` 遇到未知类型 | `RuntimeError(f"Unexpected state_dict key type {type(state_dict[key])} found for {key}")` | `embeddingbag.py:1339-1342` |
| 虚拟表在单 rank 上有多个分片 | `AssertionError: currently only support 1 shard per rank` | `embeddingbag.py:1230-1232` |
| 虚拟表缺 `weight` 键 | `assert weight_key in state_dict` 失败 | `embeddingbag.py:1229` |
| 量化侧 sharded→sharded 但分片元数据不同 | `AssertionError: Incompatible state_dict` | `quant_state.py:338` |
| 量化侧 ndim > 2 | `RuntimeError("Tensors with ndim > 2 are not supported")` | `quant_state.py:361-362` |
| `KeyedOptimizer` state 键不是 param | `ValueError("All state keys must be params. The following keys are not: {}.")` | `optim/keyed.py:71-78` |
| `KeyedOptimizer.add_param_group` | `NotImplementedError()` | `optim/keyed.py:287-288` |
| 加载空 state / 已初始化 state 互转 | 语义上禁止（docstring），通过 `len(state) != len(new_state)` 报错 | `optim/keyed.py:38-41`、`:226-229` |
| `CombinedOptimizer` 出现重复 param key | `ValueError(f"Duplicate param key {new_param}")` | `optim/keyed.py:351-355` |
| `CombinedOptimizer` 各子优化器 `_save_param_groups` 不一致 | `assert` 失败 | `optim/keyed.py:345-349` |
| DMP 构造时 process group 未初始化 | `AssertionError: Process group is not initialized` | `model_parallel.py:484-486` |
| `skip_data_parallel_grad_sync=True` 但 wrapper 不支持 forward-only | `ValueError` | `model_parallel.py:466-479` |

---

## 5. IR 序列化：把模块变成可重建的 IR

### 5.1 定位

`torchrec/ir` 解决的是"**把 embedding 模块从 `torch.export` 的图里摘出来，只留一份可 JSON 化的元数据**"的问题：

- `torch.export` 无法直接处理 `EmbeddingBagCollection` 这类带 `KeyedJaggedTensor` 输入、内部有 Python 动态逻辑的模块；
- 做法是先把模块替换成一个**纯 meta 前向**（只调用自定义算子，输出 shape 由 `batch_size` 与 `dims` 决定），把真实配置写进一个 `ir_metadata` buffer，再交给 `torch.export`；
- 导出 + `unflatten` 之后，再用 `ir_metadata` 重建出真正的 `EmbeddingBagCollection`。

### 5.2 `schema.py` / `types.py` 的作用

| 文件 | 内容 | 作用 |
| --- | --- | --- |
| `ir/schema.py` | 6 个 dataclass：`EmbeddingBagConfigMetadata`、`EBCMetadata`、`FPEBCMetadata`、`PositionWeightedModuleMetadata`、`PositionWeightedModuleCollectionMetadata`、`KTRegroupAsDictMetadata`（`:17-57`） | 定义"可 JSON 化"的元数据形状；注释明确 `EmbeddingBagConfigMetadata` 是 "Same as EmbeddingBagConfig but serializable"（`:16`） |
| `ir/types.py` | `SerializerInterface` 抽象基类，两个抽象方法 `encapsulate_module` / `decapsulate_module`（`:19-42`） | 定义序列化器契约；`module_to_serializer_cls` 是 `classmethod + property` 的抽象属性（`:24-27`） |
| `ir/serializer.py` | `JsonSerializer` 基类 + 5 个具体 serializer（`:161-464`） | JSON 实现 |
| `ir/utils.py` | 4 个自定义算子 + 遍历封装 + 图修复（`:54-132`、`:135-201`、`:1078-1124`） | 运行时支撑 |

### 5.3 serializer 如何把模块转为 IR 并重建

**封装（eager → IR）**：`encapsulate_ir_modules`（`ir/utils.py:135-164`）按 `qualname(module)`（`:37-41`）查 `serializer.module_to_serializer_cls`；命中则调 `serializer.encapsulate_module(module)` 并把 `fqn` 记入 `preserve_fqns`（`:151-153`），否则把 `named_children()` 全部当作待递归子模块（`:156`），最后递归拼接 `child_fqn`（`:159-163`）。

`JsonSerializer.encapsulate_module`（`ir/serializer.py:191-213`）按顺序：查 serializer（未登记 → `ValueError`，`:194-198`）→ `assert isinstance(module, serializer._module_cls)`（`:200-205`）→ `metadata_dict = serialize_to_dict(module)`（`:206`）→ `torch.frombuffer(json.dumps({"typename", "metadata_dict"}).encode(), dtype=torch.uint8)`（`:208-210`）→ `register_buffer("ir_metadata", ..., persistent=False)`（`:211`）→ `swap_meta_forward(module)`（`:212`）→ 返回 `serializer.children(module)`（`:213`）。

`swap_meta_forward` 把 `module.forward` 换成 meta 版本（`ir/serializer.py:245-249`）：`ebc_meta_forward` / `fpebc_meta_forward` 调 `torch.ops.torchrec.ir_emb_lookup(arg_list, batch_size, dims)`（`:94-132`），`kt_regroup_meta_forward` 调 `torch.ops.torchrec.ir_kt_regroup(..., dtype=...)`（`:135-158`）。这些算子在 `ir/utils.py` 以 `torch.library.custom_op` + `register_fake` 注册（`ir_emb_lookup` `:54-69`、`ir_kt_regroup` `:72-93`、`ir_dynamic_batch_emb_lookup` `:96-114`、`ir_tbe_lookup` `:117-132`），实现只 `torch.empty(batch_size, dim, device=device)`，**不读权重**。

**重建（IR → eager）**：`decapsulate_ir_modules`（`ir/utils.py:167-201`）先递归处理 children 并 `setattr` 回去（`:178-185`），再对含 `ir_metadata` buffer 的模块调 `serializer.decapsulate_module(module, device)`（`:189-190`），可选 `_short_circuit_pytree_ebc_regroup`（`:192-194`）与 `InterpreterModule.finalize()`（`:196-199`）。`JsonSerializer.decapsulate_module`（`ir/serializer.py:215-239`）读 buffer → `json.loads` → 按 `typename` 找 serializer → `deserialize_from_dict(metadata_dict, device, module)` → 校验类型。`EBCJsonSerializer.deserialize_from_dict`（`:272-291`）用 `EmbeddingBagConfigMetadata(**table_config)` 重建 config，再经 `get_deserialized_device`（`:80-91`，设备类型不一致只 warning）构造新的 `EmbeddingBagCollection`。

**推荐的完整修复入口** `decapsulate_and_fixup_ir_modules`（`ir/utils.py:1078-1124`）按固定 9 步执行：① `_capture_tbe_arg_mappings` / `_capture_kt_regroup_dims`（`:1097-1098`）② `trim_call_module_args`（`:1100`）③ `decapsulate_ir_modules`（`:1102-1108`）④ `_short_circuit_pytree_ebc_regroup`（`:1110`）⑤ 对所有 `InterpreterModule` 调 `finalize()`（`:1112-1114`）⑥ `_reorder_tbe_args`（`:1116`）⑦ `_replace_kt_regroup_modules`（`:1117`）⑧ 再次 `trim_call_module_args`（`:1118`）⑨ `remove_metadata_assertions`（`:1119`）——删除 export 期插入的 `_assert_tensor_metadata` 节点，因为 fake impl 与真实 TBE 的 dtype 可能不同（`:1054-1075`）。

### 5.4 完整往返（测试实证）

【源码确认】`torchrec/ir/tests/test_serializer.py:429-458`：

```python
model, sparse_fqns = encapsulate_ir_modules(model, JsonSerializer)
ep = torch.export.export(model, (id_list_features,), {}, strict=False,
                         preserve_module_call_signature=tuple(sparse_fqns))
ep_output = ep.module()(id_list_features)                  # 形状与 eager 一致
unflatten_ep = torch.export.unflatten(ep)
deserialized_model = decapsulate_ir_modules(unflatten_ep, JsonSerializer)
```

`preserve_module_call_signature=tuple(sparse_fqns)` 是让 KJT 不被 unflatten 展开的关键（注释在 `:446`）。

### 5.5 失败与边界条件

| 条件 | 行为 | 证据 |
| --- | --- | --- |
| 模块类型未登记 serializer | `ValueError(f"Expected typename to be one of {...}, got {typename}")` | `ir/serializer.py:194-198`、`:223-226` |
| 模块实例类型与 `_module_cls` 不符 | `ValueError(f"Expected module to be of type {...}, got {...}")` | `ir/serializer.py:201-205`、`:235-238` |
| `_module_cls` 未赋值 | `ValueError("Must assign a nn.Module to class static variable _module_cls")` | `ir/serializer.py:231-234` |
| `FPEBCJsonSerializer.deserialize_from_dict` 没有 `unflatten_ep` | `assert unflatten_ep is not None` | `ir/serializer.py:391` |
| `short_circuit_pytree_ebc_regroup=True` 但 `finalize_interpreter_modules=False` | `assert finalize_interpreter_modules, "need finalize_interpreter_modules=True"` | `ir/utils.py:194` |
| 反序列化设备类型与原始不同 | 仅 `logger.warning`，以传入 device 为准 | `ir/serializer.py:87-90` |

---

## 6. 关键源码索引表

### 6.1 量化与推理分片

| 关注点 | 位置 |
| --- | --- |
| 量化入口 / `quantize_embeddings` / `quantize_dense` / `set_pruning_data` | `torchrec/inference/modules.py:373-488`、`:138-168`、`:325-351`、`:354-370` |
| 默认 fused params / sharders / 量化映射 / 量化 dtype | `torchrec/inference/modules.py:82-87`、`:89-104`、`:106-113`、`:115` |
| 权重量化内核 / 配置 dtype 改写 / meta 快路径 | `torchrec/quant/embedding_modules.py:217-294`、`:306-326`、`:243-260` |
| `QuantEmbeddingBagCollection` 构造 / forward / `from_float` | `torchrec/quant/embedding_modules.py:357-520`、`:522-585`、`:590-635` |
| `QuantEmbeddingCollection.from_float`；FP-EBC / MC-EC / MC-EBC 变体 | `torchrec/quant/embedding_modules.py:1048-1087`；`:653-750`、`:1112-1263`、`:1265-1420` |
| meta → CPU 迁移、fx 路径填充 | `torchrec/quant/utils.py:72-116`、`:23-69` |
| 训练核权重就地精度转换 | `torchrec/distributed/utils.py:1122-1156`、`:1171-1273` |
| `shard_quant_model`；量化权重提取 / 回填 | `torchrec/inference/modules.py:491-632`；`:635-647`、`:650-664` |
| kernel 枚举 / location 映射 / 量化 sharder 基类 | `torchrec/distributed/embedding_types.py:90-114`、`:174-201`、`:738-796` |
| `ShardedQuantEmbeddingBagCollection` / sharder / 输入分发 | `torchrec/distributed/quant_embeddingbag.py:171-399`、`:402-435`、`:591-739` |
| `ShardedQuantEmbeddingCollection` / sharder | `torchrec/distributed/quant_embedding.py:598-766`、`:1101-1141` |
| 推理分片类型选择（TW/RW/CW） | `torchrec/distributed/quant_embeddingbag.py:137-168`；`quant_embedding.py:204-270` |
| `QuantBatchedEmbeddingBag` / `QuantBatchedEmbedding` | `torchrec/distributed/quant_embedding_kernel.py:332-626`、`:629-868` |
| 运行设备推断 / TBE 类选择 / 列宽换算 / KJT 解包 | `torchrec/distributed/quant_embedding_kernel.py:167-198`、`:409-418`、`:60-100`、`:235-309` |
| 量化分片 state 构造 / 加载 / 后处理 / 权重规格导出 | `torchrec/distributed/quant_state.py:103-299`、`:301-383`、`:57-98`、`:444-654` |
| 规划器带宽常量；kernel 类型归一化 | `torchrec/distributed/planner/constants.py:104-109`；`torchrec/distributed/embedding_sharding.py:515-531` |

### 6.2 打包与服务

| 关注点 | 位置 |
| --- | --- |
| `PredictFactory` / `PredictModule` / `BatchingMetadata` / `QualNameMetadata` | `torchrec/inference/modules.py:190-265`、`:267-322`、`:176-188`、`:171-174` |
| DLRM 打包（TorchScript） / 预测工厂（量化+分片+trace+script） | `torchrec/inference/dlrm_packager.py:74-107`；`torchrec/inference/dlrm_predict.py:149-256`（核心 `:162-233`） |
| torch.package 打包器 / legacy 打包示例 / legacy 预测工厂 | `torchrec/inference/model_packager.py:49-123`；`examples/inference_legacy/dlrm_packager.py:20-43`、`:126-129`；`examples/inference_legacy/dlrm_predict.py:126-193` |
| C++ server（handler / `RunServer` / `main`） | `torchrec/inference/server.cpp:45-110`、`:112-131`、`:133-179` |
| 协议 / 客户端 / 构建脚本 | `torchrec/inference/protos/predictor.proto:13-50`；`torchrec/inference/client.py:20-62`、`:65-118`；`torchrec/inference/CMakeLists.txt:11`、`:15`、`:55-63` |
| 使用说明（新 / legacy） | `torchrec/inference/README.md:38-47`、`:50-66`、`:69-103`；`torchrec/inference/inference_legacy/README.md:67-82`、`:86-125` |
| state_dict 跨 rank 汇聚 / 唯一实际调用方 | `torchrec/inference/state_dict_transform.py:18-108`；`examples/retrieval/two_tower_train.py:175-196`、`:226-232` |
| 自定义 FX Tracer | `torchrec/fx/tracer.py:27-141`、`:143-168` |

### 6.3 IR

| 关注点 | 位置 |
| --- | --- |
| 元数据 schema / 序列化器契约 | `torchrec/ir/schema.py:17-57`；`torchrec/ir/types.py:19-42` |
| `JsonSerializer` 基类（封装 / 解封装） | `torchrec/ir/serializer.py:161-239` |
| EBC / PWM / PWMC / FPEBC / KTRegroup serializer | `torchrec/ir/serializer.py:242-296`、`:299-323`、`:326-357`、`:360-412`、`:415-464` |
| meta forward / 自定义算子与 fake impl | `torchrec/ir/serializer.py:94-158`；`torchrec/ir/utils.py:54-132` |
| 遍历封装 / 解封装 / 完整修复入口 / 往返测试 | `torchrec/ir/utils.py:135-164`、`:167-201`、`:1078-1124`；`torchrec/ir/tests/test_serializer.py:429-458` |

### 6.4 checkpoint

| 关注点 | 位置 |
| --- | --- |
| `DMP.state_dict` / `load_state_dict` / `_load_state_dict` | `torchrec/distributed/model_parallel.py:830-845`、`:849-855`、`:869-901` |
| `named_parameters` / `bare_named_parameters` / `_sharded_parameter_names` / `named_buffers` | `torchrec/distributed/model_parallel.py:903-941`、`:943-958`、`:960-969`、`:971-994` |
| fused optimizer 收集（去重）/ 动态 reshard / DDP 忽略稀疏参数 | `torchrec/distributed/model_parallel.py:666-703`、`:1011-1123`、`:343-349` |
| `_FORCE_STATE_DICT_LOAD` / `sharded_parameter_names` 默认实现 | `torchrec/distributed/types.py:1313`、`:1422-1424` |
| EBC 保存前 / 加载前 hook / hook 注册 | `torchrec/distributed/embeddingbag.py:1192-1202`、`:1204-1348`、`:1775-1781` |
| `_initialize_torch_state` / `post_state_dict_hook` / `_post_load_state_dict_hook` | `torchrec/distributed/embeddingbag.py:1350-1783`、`:1653-1763`、`:1765-1773` |
| CW 合并开关 / `ShardedEmbeddingBag` 的 state_dict 与 load_state_dict | `torchrec/distributed/embeddingbag.py:754-761`、`:1260-1266`；`:2794-2810`、`:2845-2866` |
| `get_state_dict`（张量 → ShardedTensor/DTensor）/ 元数据重对齐 | `torchrec/distributed/embedding_kernel.py:417-627`；`:385-414`、`:570-575`；`torchrec/distributed/utils.py:1053-1100` |
| lookup 层 state_dict / load_state_dict / flush / purge | `torchrec/distributed/embedding_lookup.py:1219-1234`、`:1238-1244`、`:1304-1317` |
| kernel 层 `state_dict`（base / SSD）/ `EmbeddingFusedOptimizer` | `torchrec/distributed/batched_embedding_kernel.py:2564-2579`、`:2713-2743`、`:1888-2328` |
| `KeyedOptimizer` 的 `state_dict` / `load_state_dict` / `init_state`；`CombinedOptimizer` | `torchrec/optim/keyed.py:168-201`、`:206-285`、`:290-312`；`:321-428` |
| `filter_state_dict` / `add_prefix_to_state_dict` / `append_prefix` | `torchrec/distributed/utils.py:395-415`、`:418-438`、`:384-392` |
| 端到端汇聚示例 / 非量化路径示例 | `examples/retrieval/two_tower_train.py:175-196`；`examples/prediction/predict_using_torchrec.py:505-522` |

---

## 7. 待验证问题

1. 【待验证】`torchrec/inference/dlrm_packager.py:104` 调用 `create_predict_module(world_size=1)`，而 `torchrec/inference/dlrm_predict.py:162` 的签名要求 `device` 位置参数；README（`torchrec/inference/README.md:46`）照此执行应会 `TypeError`。需要实际运行确认是否真的报错（也可能 README 已过期、脚本未被维护）。
2. 【待验证】`quantize_state_dict`（`quant/embedding_modules.py:217-294`）在输入为已分片模块（state_dict 值为 `ShardedTensor`）时的行为：`.shape[0]` / `.is_meta` / `torch.ops.fbgemm.*` 对 `ShardedTensor` 均不适用，源码中没有显式拦截。
3. 【待验证】`examples/retrieval/two_tower_train.py:228` 对 `DistributedModelParallel` 调 `quantize_embeddings` 是否生效——`qconfig_spec`/`mapping` 只登记未分片 `EmbeddingBagCollection`（`inference/modules.py:152-157`），而 DMP 内该模块已被替换为 `ShardedEmbeddingBagCollection`。
4. 【待验证】跨分片方案变化（reshard）后加载旧 checkpoint 的完整可行路径：`_pre_load_state_dict_hook`（`embeddingbag.py:1254-1278`）对 `ShardedTensor` 源只取 `local_shards()`，不做重切；是否必须依赖 `torch.distributed.checkpoint` 的 reshard-on-load 未在 TorchRec 侧找到显式说明。
5. 【待验证】`torchrec/inference/CMakeLists.txt:11`、`:15` 的个人目录硬编码是否导致 README 的构建流程在 OSS 环境必然失败；仓库内没有 CI 覆盖 `torchrec/inference` 的 C++ 构建。
6. 【待验证】`server.cpp` 中 sanity check 用 `kLong`（`:161-166`）而 `Predict` 用 `kInt32`（`:81-88`）是否会在真实模型上触发 dtype 断言。
7. 【待验证】`EmbeddingQuantizationUtils.quantize_embedding_modules`（`distributed/utils.py:1177-1220`）只转换 `weights_dev/host/uvm`，不动 optimizer state；训练态"权重量化但 optimizer 保持原精度"的数值正确性没有在本文覆盖的测试中验证。
8. 【待验证】`torchrec/inference/state_dict_transform.py` 与 `inference_legacy/state_dict_transform.py` 内容近乎重复（差异仅在 `state_dict_gather` 是否传 `dtype=`），是否有计划合并；当前两份都在被 import。
9. 【待验证】`use_precomputed_fake_quant` 参数在 `quant/embedding_modules.py:594` 与 `:1052` 声明但从未使用，是否为待删除的遗留接口。
10. 【待验证】`torchrec/inference/client.py` 存在两个 `if __name__ == "__main__":` 块（`:65`、`:120`），第二个是否有意为之。
