# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [1.1.0] - 2026-12-10

### 新增 — SchoolX1.1-flash 轻量高效版（4B LoRA）

**独立子目录**：[`SchoolX1.1-flash/`](./SchoolX1.1-flash/README.md)

| 项目 | 详情 |
|------|------|
| 基座模型 | `Qwen3-4B-Instruct-2507`（区别于 v1/v2 的 Qwen3-VL-8B-Instruct） |
| 微调方式 | 原生 PyTorch PEFT LoRA r=16 / α=32（区别于 v1/v2 的 ms-swift LoRA r=8） |
| 可训练参数 | 33M（0.82% of 4.02B） |
| 训练数据 | 3,026 份 PDF → **24,276 条 SFT**（训练 21,848 + 测试 2,428） |
| 硬件 | 昇腾 Ascend 910B2 NPU（区别于 v1/v2 的 910B） |
| 训练步数 | 3 epochs × 4096 steps，约 11 小时 |
| Best checkpoint | step 3700，Eval Loss = 2.674 |

### 评估结果（昇腾 910B2 NPU, 2428 campus QA samples）

| Model | PPL | Token Acc | Speed |
|-------|-----|-----------|-------|
| Base (Qwen3-4B) | 115.62 | 28.85% | 5.3 tok/s |
| **Base + LoRA** | **30.06 (↓74.0%)** | **40.29% (+11.4pp)** | 2.9 tok/s |
| Merged (fused) | 30.65 | 38.81% | 5.0 tok/s |

- 训练动力学：Train Loss 6.35→2.22（↓65.0%），Perplexity 28.85→14.52（↓49.7%）
- LoRA ≈ Merged：PPL 差异仅 0.59（<2%），merge 无精度损失

### 开源交付物

| 交付物 | 路径 |
|--------|------|
| LoRA adapter (127MB, git LFS) | `adapters/schoolx-4b-flash-v1.1/adapter_model.safetensors` |
| adapter_config.json (base_model = Qwen/Qwen3-4B-Instruct-2507) | `adapters/schoolx-4b-flash-v1.1/adapter_config.json` |
| 训练脚本（argparse CLI，零硬编码） | `train_lora_public.py`, `merge_lora_public.py`, `preprocess_public.py` |
| 评估脚本 | `eval/comprehensive_eval.py`, `eval/train_log_parser.py`, `eval/aaai_figures.py` |
| 一键评估 | `run_full_eval.sh` |
| AWQ INT4 量化 + Ollama 部署 | `deploy/quantize_awq.py` |
| 训练指标 JSON | `eval/results/metrics.json` |
| 完整三模型评估 JSON | `eval/results/comprehensive_eval.json` |
| 5 张出版级评估图表 | `eval/results/fig_*.png` |
| 完整评估报告 (113 行) | `eval/results/table_model_comparison.md` |
| 训练统计表 | `eval/results/table_training_stats.md` |
| 100 条脱敏 SFT 样例 | `data/examples/sft_examples_100.json` |

### 修复

- `.gitignore` 原 `*.safetensors` 规则挡了 LoRA adapter → 加精确 negation `!SchoolX1.1-flash/adapters/**/*.safetensors`
- `eval/comprehensive_eval.py` 原硬编码 `device_map="cpu"` + `device="cpu"` → 修复为动态 `device_map` + `device=args.device`
- `eval/comprehensive_eval.py` 原 PeftModel.load 后留在 CPU → 加 `model.to(device)` 确保 LoRA adapter 也迁移到 NPU

### 已知问题

- ROUGE-L 未计算：10 条生成样本太短（平均 77 token）且参考答案格式不匹配
- 完整原始数据（3,026 份 PDF）**不公开**，学术用途请联系项目负责人
- v1.1 是纯文本路线，无多模态能力（区别于 v1/v2 的 Qwen3-VL 基座）

## [1.0.0] - 2026-11-30

### 新增
- 首次开源发布
- 模型权重：16-bit 合并权重（Release 9 分卷）、GGUF f16 / Q4_K_M / mmproj
- 模型卡 `MODEL_CARD.md`、数据卡 `DATASET_CARD.md`
- 技术文档 6 篇：数据、训练、量化、部署、评测、复现
- 脚本：数据转换、环境自检、LoRA 训练、权重合并、GGUF 量化、Ollama 起服、API 客户端
- 示例数据：中山大学、西安交通大学、西北政法大学（435 条）
- Ollama Registry 分发：`15594690433/schoolx-8.2b`

### 已知问题
- 训练时无验证集（`split_dataset_ratio=0`），缺乏自动早停依据
- 视觉编码器在训练中冻结，图像能力等同基座
- 完整训练集（11,466 条）未开源，仅提供 3 所示例
