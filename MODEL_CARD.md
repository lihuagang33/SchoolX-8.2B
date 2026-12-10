# SchoolX-8.2B 模型卡

> 本文档遵循 Hugging Face Model Card 规范，完整披露模型的来源、训练过程、评测与风险。

## 目录

- [1. 模型详情](#1-模型详情)
- [2. 训练超参](#训练超参)
- [3. 训练过程](#3-训练过程)
- [4. 训练数据](#4-训练数据)
- [5. 量化与部署产物](#5-量化与部署产物)
- [6. 评测](#6-评测)
- [7. 预期用途与限制](#7-预期用途与限制)
- [8. 偏见、风险与伦理](#8-偏见风险与伦理)
- [9. 环境影响](#9-环境影响)
- [10. 版本与维护](#10-版本与维护)

---

## 1. 模型详情

| 字段 | 内容 |
|---|---|
| 模型名称 | `SchoolX-8.2B` |
| 模型类型 | 多模态因果语言模型（Vision-Language） |
| 基座模型 | `Qwen/Qwen3-VL-8B-Instruct` |
| 基座许可证 | Apache-2.0 |
| 微调方式 | LoRA 指令微调（Instruction Tuning） |
| 微调框架 | [ms-swift](https://github.com/modelscope/ms-swift) `4.7.0.dev0` |
| 训练框架版本 | PyTorch 2.7.1 + CANN 8.5.2 |
| 架构 | `Qwen3VLForConditionalGeneration` |
| 参数量 | ≈ 8.2B |
| 权重精度 | fp16（合并后） |
| 输入 | 文本 / 文本+图像 / 文本+视频帧 |
| 输出 | 中文（主）、英文 |
| 发布日期 | 2026-11-27 |
| 训练输出目录 | `/mnt/obs_data/ckpt/qwen3vl-8b-lora/v3-20261127-151756` |
| 许可证 | Apache-2.0 |

### 架构参数（继承自基座）

```json
{
  "architectures": ["Qwen3VLForConditionalGeneration"],
  "model_type": "qwen3_vl",
  "hidden_size": 4096,
  "num_hidden_layers": 36,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 12288,
  "vocab_size": 151936,
  "max_position_embeddings": 262144,
  "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20]},
  "vision_config": {
    "depth": 27,
    "hidden_size": 1152,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "out_hidden_size": 4096
  }
}
```

> 注：`max_position_embeddings` 为基座原生能力。微调阶段训练序列长度截断为 **1024**，
> 超长上下文的实际效果未经训练验证。

---

## 训练超参

以下数值全部来自训练结束时自动保存的 `args.json`（`v3-20261127-151756`），非事后回忆值。

### LoRA 配置

| 参数 | 值 |
|---|---|
| `tuner_type` | `lora` |
| `lora_rank` | **8** |
| `lora_alpha` | **32.0** |
| `lora_dropout` | **0.05** |
| `lora_bias` | `none` |
| `target_modules` | `all-linear` |
| `use_rslora` | `false` |
| `use_dora` | `false` |
| `freeze_vit` | `true` |
| `freeze_aligner` | `false` |

### 训练参数

| 参数 | 值 |
|---|---|
| `learning_rate` | `1e-4` |
| `lr_scheduler_type` | `cosine` |
| `warmup_ratio` | `0.05` |
| `num_train_epochs` | `1` |
| `per_device_train_batch_size` | `4` |
| `gradient_accumulation_steps` | `2` |
| 等效批大小 | 8 |
| `gradient_checkpointing` | `true` |
| `fp16` / `bf16` | `true` / `false` |
| `weight_decay` | `0.1` |
| `max_grad_norm` | `1.0` |
| `adam_beta1` / `adam_beta2` | `0.9` / `0.95` |
| `max_length` | **1024** |
| `truncation_strategy` | `delete` |
| `seed` / `data_seed` | `42` / `42` |
| `attn_impl` | `flash_attn` |
| `template` | `qwen3_vl` |
| `split_dataset_ratio` | `0.0`（无验证集） |
| `save_steps` / `save_total_limit` | `100` / `1` |
| GPU/NPU 数 | 1（`world_size=1`） |

---

## 3. 训练过程

### 3.1 流水线

```
1. 数据采集    多校新生问答 docx（见 DATASET_CARD）
2. 清洗转换    docx → messages JSONL，11,466 条
3. 上传云端    train_dataset_final.jsonl → ModelArts /home/ma-user/work/
4. LoRA 训练   ms-swift sft，昇腾 910B ×1，1 epoch
5. 权重合并    swift export --merge_lora true → 16-bit 全量权重
6. 量化导出    llama.cpp convert → f16 GGUF → Q4_K_M
7. 端侧部署    Ollama / llama-server，8GB 显存可运行
```

### 3.2 关键决策记录

| 决策 | 原因 |
|---|---|
| 选择 LoRA 而非全参微调 | 昇腾单卡显存有限，LoRA 可在 8B 模型上稳定训练 |
| `freeze_vit=true` | 校园任务以文本问答为主，冻结视觉塔可显著降低显存与训练时间 |
| `target_modules=all-linear` | 相比仅 q/v，覆盖更多线性层，实测收敛更快 |
| `max_length=1024` | 校园问答单轮较短，1024 已覆盖 99% 样本；`delete` 策略避免截断产生半句 |
| `num_train_epochs=1` | 小数据集多轮易过拟合，1 epoch 后 loss 已趋稳 |
| fp16 而非 bf16 | 昇腾 CANN 8.5.2 环境下 fp16 更稳定 |

### 3.3 训练曲线

训练日志（loss 曲线、吞吐、显存占用）见 [`docs/02-training.md`](docs/02-training.md)。
本项目未保留完整的 TensorBoard 事件文件；如需完整曲线请重新训练复现。

---

## 4. 训练数据

| 项目 | 内容 |
|---|---|
| 数据形态 | 中文多轮问答（system + user + assistant） |
| 样本数 | 11,466 |
| 覆盖范围 | 广东、陕西等地高校的新生问答合集 |
| 单样本长度 | 平均约 300 中文字符，最长截断至 1024 tokens |
| 开源部分 | 3 所高校示例（中山大学、西安交通大学、西北政法大学） |
| 数据来源 | 各高校公开的迎新资料、新生手册、官方问答，经人工整理为问答对 |

完整说明见 [`DATASET_CARD.md`](DATASET_CARD.md)。

---

## 5. 量化与部署产物

| 产物 | 文件 | 体积 | 用途 | 分发渠道 |
|---|---|---|---|---|
| 16-bit 合并权重 | `schoolx-8.2b-merged-16bit.tar.part-01..09` | 16.35 GB | 二次微调 / 精度基线 | GitHub Release（9 卷） |
| GGUF f16 | `schoolx-8.2b-f16.gguf` | 15.26 GB | 无损推理 | Ollama Registry（tag `f16`） |
| GGUF Q4_K_M | `schoolx-8.2b-Q4_K_M.gguf` | 4.68 GB | 8GB 显卡主力推理 | Ollama Registry（tag `q4_K_M`） |
| GGUF mmproj | `schoolx-8.2b-mmproj.gguf` | 1.08 GB | 视觉能力必需 | Ollama Registry（随主模型） |

> 所有分卷均提供 SHA256 校验值，见 Release 页面的 `SHA256SUMS`。

---

## 6. 评测

评测为**业务场景回归**性质，非标准化榜单。

### 6.1 方法

| 层级 | 方法 | 样本量 |
|---|---|---|
| L1 自动指标 | 关键词命中率、长度分布、拒答率 | 60 题 |
| L2 模型对比 | 基座 vs SchoolX（fp16）vs SchoolX（Q4_K_M）同题生成 | 60 题 |
| L3 人工盲评 | 5 维度 1–5 分（准确性/完整性/有用性/语气/安全性） | 30 题 × 3 人 |

### 6.2 结论摘要

- **领域贴合度**：在校园问答场景下，微调模型相比基座更倾向给出**具体、可执行**的答复，
  减少"请咨询学校相关部门"一类泛化回答。
- **量化损失**：Q4_K_M 与 f16 在人工盲评中差异不显著（< 0.2 分），8GB 显存场景推荐 Q4_K_M。
- **保持能力**：通用知识问答能力基本保持，但长文推理与数学能力略弱于基座。

> 具体分数、评测集与逐题结果见 [`eval/`](eval/) 与 [`docs/05-evaluation.md`](docs/05-evaluation.md)。

---

## 7. 预期用途与限制

### 适用场景

- 高校新生问答机器人、迎新助手
- 校园知识库的对话层
- 教育领域垂域微调的研究基线
- 端侧/离线部署的多模态助手原型

### 不适用场景

- 医疗、法律、心理危机干预等专业建议
- 招生录取、奖助学金评定等决策
- 作为学校官方信息发布渠道
- 任何需要 100% 事实准确性的场合

### 限制

1. **事实性**：可能编造校内信息（楼栋、电话、时间），需人工兜底。
2. **时效性**：政策随年份变化，模型不感知更新。
3. **地域覆盖**：以广东、陕西为主，其它省份效果下降。
4. **多模态**：视觉塔在微调中冻结，图像能力等同基座，无校园专项优化。
5. **长上下文**：训练长度 1024，长文档场景需 RAG 配合。

---

## 8. 偏见、风险与伦理

| 风险 | 说明 | 缓解建议 |
|---|---|---|
| 事实幻觉 | 生成不存在的校内规定 | 接入 RAG + 引用来源；关键信息提示用户核实 |
| 地域偏见 | 训练数据分布不均 | 扩展数据时注意省份平衡 |
| 隐私 | 原文档可能含联系电话等 | 已做脱敏，见数据卡；上线前再次审计 |
| 滥用 | 冒充学校官方发布通知 | 显著标注"AI 生成"，禁止用于官方渠道 |
| 版权 | 校方文档版权 | 仅开源 3 所示例并注明来源，商业使用需获授权 |

---

## 9. 环境影响

| 项目 | 估算 |
|---|---|
| 训练硬件 | Ascend 910B ×1 |
| 训练时长 | 约 1–2 小时（1 epoch，11,466 样本） |
| 能耗估算 | 约 0.4–0.8 kWh（按 400–800W 估算） |
| 推理能耗 | Q4_K_M 在 8GB 消费级显卡上约 40–60 W |

> 数值为估算区间，实际取决于集群 PUE 与调度效率。

---

## 10. 版本与维护

| 版本 | 日期 | 基座 | 微调方式 | 训练数据 | PPL 提升 | 状态 |
|------|------|------|----------|---------|---------|------|
| v1.0.0 | 2026-11-30 | Qwen3-VL-8B-Instruct | ms-swift LoRA r=8 | 11,466 SFT | — | ✅ |
| v1.1.0 | 2026-12-10 | **Qwen3-4B-Instruct-2507** | **原生 PyTorch PEFT LoRA r=16** | **24,276 SFT** | **Base 115.62 → LoRA 30.06 (↓74%)** | ✅ **SchoolX1.1-flash/** |

维护者：SchoolX Project
问题反馈：[GitHub Issues](https://github.com/lihuagang33/SchoolX-8.2B/issues)

---

## 11. SchoolX1.1-flash（v1.1 轻量高效版）

> 完整独立文档见 [`SchoolX1.1-flash/README.md`](SchoolX1.1-flash/README.md)，本章节为摘要。

### 11.1 模型详情

| 字段 | 内容 |
|---|---|
| 模型名称 | SchoolX1.1-flash |
| 模型类型 | 纯文本因果语言模型 |
| 基座模型 | `Qwen/Qwen3-4B-Instruct-2507` |
| 微调方式 | 原生 PyTorch PEFT LoRA（rank=16, alpha=32, dropout=0.05, target_modules=q/k/v/o/gate/up/down_proj） |
| 可训练参数 | 33,030,144（占基座 0.82%） |
| 训练框架 | PyTorch 2.12.0 + PEFT 0.18.1 + Transformers 4.51.3 |
| 训练硬件 | 昇腾 Ascend 910B2 NPU（61GB HBM） |
| 训练步数 | 3 epochs × 4096 steps |
| Best checkpoint | step 3700, Eval Loss = 2.674 |
| 训练数据 | 3,026 份 PDF → 21,848 训练 + 2,428 测试 = **24,276 SFT** |
| LoRA adapter | `SchoolX1.1-flash/adapters/schoolx-4b-flash-v1.1/adapter_model.safetensors` (127MB, git LFS) |
| adapter_config base_model | `Qwen/Qwen3-4B-Instruct-2507`（HF 可下载） |

### 11.2 三模型完整评估

| Model | Size | PPL | Token Acc | Speed tok/s |
|-------|------|-----|-----------|------------|
| Base (Qwen3-4B-Instruct) | 7.51 GB | 115.62 | 28.85% | 5.3 |
| **Base + LoRA (r=16)** | 6.07 GB | **30.06** | **40.29%** | 2.9 |
| Merged (fused) | 7.51 GB | 30.65 | 38.81% | 5.0 |

评估方法与结果详见 [`SchoolX1.1-flash/eval/results/table_model_comparison.md`](SchoolX1.1-flash/eval/results/table_model_comparison.md)。

### 11.3 训练动力学

| 指标 | 起点 | 终点 | 最佳值 | 降幅 |
|------|------|------|--------|------|
| Train Loss | 6.349 | 2.220 | 1.332 | ↓ 65.0% |
| Eval Loss | 3.362 | 2.675 | **2.674** | ↓ 20.5% |
| Perplexity | 28.85 | 14.52 | **14.50** | ↓ 49.7% |
| 收敛速度 | — | step 1000 达 best+5% | step 3700 best | 早停安全边界 |

完整曲线与图表见 [`SchoolX1.1-flash/eval/results/`](SchoolX1.1-flash/eval/results/)。

### 11.4 快速开始

```bash
# 克隆 + 安装依赖
cd SchoolX1.1-flash
pip install peft==0.18.1 transformers==4.51.3 accelerate==1.11.0

# 加载 LoRA adapter
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
model = PeftModel.from_pretrained(base, "./adapters/schoolx-4b-flash-v1.1")

# 合并后 Ollama 部署
python merge_lora_public.py \
    --base_model Qwen/Qwen3-4B-Instruct-2507 \
    --lora_adapter ./adapters/schoolx-4b-flash-v1.1 \
    --output_dir ./output/qwen3-4b-merged
```

### 11.5 开源交付物清单

| 交付物 | 路径 |
|--------|------|
| README（完整技术文档） | `SchoolX1.1-flash/README.md` |
| LoRA adapter (127MB, git LFS) | `SchoolX1.1-flash/adapters/schoolx-4b-flash-v1.1/` |
| 训练 / 预处理 / 合并脚本 | `SchoolX1.1-flash/train_lora_public.py` 等 7 个 |
| 评估脚本 + 完整三模型评估 JSON | `SchoolX1.1-flash/eval/` |
| 5 张出版级图表 | `SchoolX1.1-flash/eval/results/fig_*.png` |
| AWQ 量化脚本 | `SchoolX1.1-flash/deploy/quantize_awq.py` |
| 100 条脱敏 SFT 样例 | `SchoolX1.1-flash/data/examples/sft_examples_100.json` |
