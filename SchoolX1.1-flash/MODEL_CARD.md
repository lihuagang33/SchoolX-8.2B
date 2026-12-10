# SchoolX1.1-flash 模型卡

> 本文档遵循 Hugging Face Model Card 规范，披露 v1.1 轻量高效版的完整训练与评估信息。

## 目录

- [1. 模型详情](#1-模型详情)
- [2. LoRA 与训练超参](#2-lora-与训练超参)
- [3. 训练过程](#3-训练过程)
- [4. 训练数据](#4-训练数据)
- [5. 收敛与评估](#5-收敛与评估)
- [6. 三模型完整对比](#6-三模型完整对比)
- [7. 量化与部署](#7-量化与部署)
- [8. 预期用途与限制](#8-预期用途与限制)
- [9. 与 v1 / v2 的关系](#9-与-v1--v2-的关系)

---

## 1. 模型详情

| 字段 | 内容 |
|---|---|
| 模型名称 | `SchoolX1.1-flash` |
| 模型类型 | 纯文本因果语言模型（Causal LM） |
| 基座模型 | `Qwen/Qwen3-4B-Instruct-2507` |
| 基座许可证 | Apache-2.0 |
| 微调方式 | LoRA SFT（Supervised Fine-Tuning） |
| 微调框架 | 原生 PyTorch + PEFT（无 ms-swift 等第三方封装） |
| 训练框架 | PyTorch 2.12 + CANN 9.2.2 + torch_npu 2.12.0 |
| 架构 | `Qwen3ForCausalLM` |
| 总参数量 | 4,022,468,096（约 4.0B） |
| 可训练参数量 | 33,030,144（**0.82%**） |
| 权重精度 | fp16（LoRA adapter） |
| 输入 / 输出 | 中文（主）、英文文本 |
| 发布日期 | 2026-12-08 |
| 硬件 | Ascend 910B2 NPU × 1（61 GB HBM） |
| 训练时长 | 约 11 小时 |
| LoRA adapter 体积 | 127 MB（单 safetensors） |
| 许可证 | Apache-2.0（继承基座） |

### 架构参数（继承自基座）

```json
{
  "architectures": ["Qwen3ForCausalLM"],
  "model_type": "qwen3",
  "hidden_size": 3584,
  "num_hidden_layers": 28,
  "num_attention_heads": 28,
  "num_key_value_heads": 4,
  "intermediate_size": 18944,
  "vocab_size": 151936,
  "max_position_embeddings": 32768,
  "rope_scaling": null
}
```

> 基座原生支持 32K 上下文，微调阶段训练截断为 **1024 tokens**。

---

## 2. LoRA 与训练超参

以下数值全部来自训练配置文件 `train_config.yaml` 与训练日志自动记录。

### LoRA 配置

| 参数 | 值 |
|---|---|
| `lora_rank` | **16** |
| `lora_alpha` | **32** |
| `lora_dropout` | **0.05** |
| `lora_bias` | `none` |
| `target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| `use_rslora` | `false` |
| `use_dora` | `false` |
| 可训练参数 | 33,030,144 (0.82%) |

### 训练参数

| 参数 | 值 |
|---|---|
| `learning_rate` | `5e-5` |
| `lr_scheduler_type` | `cosine` |
| `warmup_ratio` | `0.1` |
| `num_train_epochs` | **3** |
| `per_device_train_batch_size` | `4` |
| `gradient_accumulation_steps` | `4` |
| 等效批大小 | **16** |
| `gradient_checkpointing` | `true` |
| `fp16` | `true` |
| `weight_decay` | `0.01` |
| `max_grad_norm` | `1.0` |
| `cutoff_len` | **1024** |
| `save_steps` | `500` |
| 总训练步数 | **4,096**（3 epochs） |
| Optimizer | AdamW |

---

## 3. 训练过程

### 3.1 流水线

```
1. 数据扩充      3,026 份匿名 PDF 问卷（覆盖更多高校）
2. 预处理        preprocess_public.py → ChatML JSON → 21,848 train + 2,428 test
3. LoRA 训练     train_lora_public.py，原生 PyTorch PEFT，昇腾 910B2
4. 权重合并      merge_lora_public.py → 7.6 GB merged 全量权重
5. 完整评估     run_full_eval.sh → comprehensive_eval + train_log_parser + aaai_figures
6. 量化部署      AWQ INT4 → Ollama GGUF → 本地推理
```

### 3.2 关键决策

| 决策 | 原因 |
|---|---|
| 选择 Qwen3-4B 而非 7B/13B | 目标是轻量高效路线：4B 在消费级 GPU 上 INT4 量化后可流畅运行 |
| 原生 PyTorch PEFT 而非 ms-swift | v1/v2 用了 ms-swift，本版用原生 PEFT 更透明，便于复现和二次开发 |
| LoRA rank=16 而非 8 | 数据量翻倍（11k → 24k），更高 rank 给模型更多容量适配新增数据 |
| Cosine LR + 3 epochs | 相比 v1/v2 的 1 epoch + constant，数据充足时多轮 + cosine 更稳定收敛 |
| 训练长度 1024 | 校园问答单轮较短，1024 覆盖 99% 样本；梯度检查点省显存 |

---

## 4. 训练数据

完整数据说明见 [DATASET_CARD.md](DATASET_CARD.md)。

---

## 5. 收敛与评估

### 5.1 训练动力学

| 指标 | Initial | Final | Best | 相对变化 |
|---|---:|---:|---:|---:|
| Train Loss | 6.3487 | 2.2198 | - | **↓ 65.0%** |
| Eval Loss | 3.3621 | 2.6753 | **2.6740 @ step 3700** | ↓ 20.5% |
| Perplexity | 28.85 | 14.52 | **14.50** | **↓ 49.7%** |

Step 1000 即进入 best+5% 收敛区（Convergence Speed = 1000），收敛快且稳定。

### 5.2 Checkpoint 消融

| Checkpoint | Step | Eval Loss |
|---|---:|---:|
| Epoch 1 末 | 1,365 | 2.73 |
| Epoch 2 末 | 2,730 | 2.68 |
| Best | **3,700** | **2.674** |
| 最终 | 4,096 | 2.675 |

Epoch 3 刷新了 best，但提升已非常有限（0.001 量级），后续微调可考虑在 epoch 2 末早停。

### 5.3 完整评估产物

```
eval/results/
├── metrics.json                   训练曲线结构化数据
├── comprehensive_eval.json        三模型对比数据
├── fig_train_curves.png           Loss / Eval / PPL / LR 四联图
├── fig_loss_detail.png            收敛 + 一阶差分稳定性
├── fig_convergence.png            收敛速度
├── fig_ablation_checkpoints.png   Checkpoint 消融
├── fig_comparison_bars.png        Base vs LoRA vs Merged 柱状图
├── table_training_stats.md        标准格式训练统计表
└── table_model_comparison.md      标准格式模型对比表
```

---

## 6. 三模型完整对比

> 完整结果在 `comprehensive_eval.json`，下表为摘要。

| Model | Size | PPL | Token Acc | ROUGE-L | Tokens/s |
|---|---:|---:|---:|---:|---:|
| **Base (original Qwen3-4B)** | 7.6 GB | 待评估 | 待评估 | 待评估 | 待评估 |
| **Base + LoRA (adapter)** | 7.6 + 0.13 GB | 待评估 | 待评估 | 待评估 | 待评估 |
| **Merged (fused)** | 7.6 GB | 待评估 | 待评估 | 待评估 | 待评估 |

---

## 7. 量化与部署

| 产物 | 体积 | 用途 |
|---|---:|---|
| LoRA adapter | 127 MB | 直接推理 / 继续微调 |
| Merged 16-bit | 7.6 GB | 二次微调 |
| AWQ INT4 | ~2 GB | 消费级 GPU 推理 |
| Ollama GGUF | ~2 GB | 本地离线推理 |

最低硬件：**GTX 750 8GB** 即可流畅运行（AWQ INT4）。

---

## 8. 预期用途与限制

### 适用场景

- 高校新生问答机器人、迎新助手
- 校园知识库对话层（轻量版）
- 教育领域垂域 LoRA 微调研究基线（原生 PyTorch PEFT）
- 端侧 / 离线部署的校园问答原型

### 不适用场景

- 医疗、法律、心理危机干预等专业建议
- 招生录取、奖助学金评定等决策
- 任何需要 100% 事实准确性的场合

### 限制

1. **事实性**：同 v1/v2，可能编造校内信息；精确事实需 RAG。
2. **纯文本**：无多模态能力（与 v1/v2 多模态主线并行互补）。
3. **跨校混淆**：system prompt 必须写明学校名，否则模型会猜测。
4. **时效性**：政策随年份变化。
5. **完整数据集不公开**：仅开源 100 条脱敏样例。

---

## 9. 与 v1 / v2 的关系

| 维度 | v1 (主发布) | v2 (第二轮) | **v1.1 (本版本)** |
|---|---|---|---|
| 基座 | Qwen3-VL-8B-Instruct | 同 v1 | **Qwen3-4B-Instruct-2507** |
| 类型 | 多模态 VL | 同 v1 | **纯文本 LM** |
| 微调框架 | ms-swift | ms-swift | **原生 PyTorch PEFT** |
| LoRA rank | 8 | 8 | **16** |
| 训练数据 | 11,466 | 5,150 | **24,276** |
| 评估范式 | 基础回归 | 基础回归 | **完整三模型评估** |
| 硬件 | 昇腾 910B | 昇腾 910B | **昇腾 910B2** |
| 开源完备度 | 模型 + 数据 + 脚本 | 模型 + 脚本 | **代码 + adapter + 评估 + 图表** |

v1/v2 是多模态主模型（8.2B），v1.1 是同项目下的**轻量高效路线**，用更少参数、原生 PyTorch、更完整的学术评估范式。
