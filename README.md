# SchoolX-8.2B

> 面向校园场景的中文多模态垂域大模型 —— 基于 **Qwen3-VL-8B-Instruct** 的 LoRA 微调权重

<p align="left">
  <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="base" src="https://img.shields.io/badge/base-Qwen3--VL--8B--Instruct-purple">
  <img alt="params" src="https://img.shields.io/badge/params-8.2B-orange">
  <img alt="format" src="https://img.shields.io/badge/format-GGUF%20%7C%20safetensors-green">
  <img alt="lang" src="https://img.shields.io/badge/language-zh--CN-red">
</p>

**中文** | [English](#english)

---

## 评测表现

评测集构建与全部原始输出均可复现，完整报告见 [`docs/05-evaluation.md`](docs/05-evaluation.md)。

### 评测集怎么来的

微调项目最容易把分数做漂亮的方式，是拿训练过的题去测。本项目做了两层隔离：

- **学校隔离**：只测 **深圳大学**、**西安工业大学**——不在第一轮微调的 99 份训练文档里；
- **题目隔离**：与训练集 3,045 个问题指纹逐条比对，命中即剔除。

实测污染率：

| 候选来源 | 题数 | 与训练集重合 | 可用 |
|---|---:|---:|---:|
| 3 所开源学校 | 435 | 435 | 0 |
| round2 验证集 | 208 | 197 | 11 |
| 新采集 37 份文档 | 6,311 | 5,960 | 351 |

> 用仓库自带的那 3 所学校自测，**100% 命中训练集**，没有参考价值。

<!-- BENCHMARK_PLACEHOLDER -->

### 与原始基座的对比

评测集取两所学校的 30 题，两个模型使用**完全相同**的参数（`temperature=0.3`、`num_ctx=1024`、`num_predict=96`、同为 Q4_K_M 量化）：

| 指标 | 基座 Qwen3-VL-8B | SchoolX-8.2B | 变化 |
|---|---:|---:|---:|
| ROUGE-L | 0.1328 | **0.1625** | **+22.4%** |
| Token-F1 | 0.0751 | **0.0985** | **+31.2%** |
| BLEU-4 | **0.0311** | 0.0109 | −65.0% |
| 平均延迟 | 83.6 s | **11.3 s** | **7.4× 更快** |
| 答案长度 / 参考长度 | 0.83 | 0.30 | 更简洁 |

![基座 vs SchoolX](docs/assets/benchmark-comparison.png)

**怎么读这张表（不含滤镜）：**

- **赢在相关性与效率**：ROUGE-L 与 Token-F1 分别提升 22.4% 与 31.2%，说明微调模型的答案与参考答案的信息重合度更高；延迟只有基座的 1/7.4。原因是基座模型 5.77 GB（含视觉塔）在 8 GB 显卡上被挤到 CPU，而 SchoolX 仅 4.68 GB，可完整驻留显存。
- **输在长答覆盖**：BLEU-4 下降 65%。BLEU 是精度型指标，对短答案惩罚极重；SchoolX 的答案长度只有参考答案的 30%，4-gram 重合自然少。这是「更简洁」的代价，不是错误率上升。
- **事实细节都不行**：两模型对电话、日期、金额的实体命中率分别只有 **2.5%** 与 **5.0%**。对训练没覆盖的学校，两者都没记住具体数字——这是垂域模型泛化到新院校时的真实边界。

> 完整逐题输出在 `eval/results/`，可用 `eval/make_report.py` 重新生成表格与图表。

### 评测结论一句话

**在训练未覆盖的学校上，微调版比基座更「切题」、快 7 倍，但并没有真的记住新学校的事实细节；它更像一个懂校园问答套路、回答克制的助手，而不是一本新学校的校情手册。** 需要精确事实时请配合 RAG。

### 训练过程是否健康

第二轮微调（v6，826 步）的真实日志：

| 指标 | 起始（前 10 步） | 结束（后 10 步） | 变化 |
|---|---:|---:|---:|
| train loss | 2.4540 | 2.0414 | **−16.8%** |
| token accuracy | 0.5013 | 0.5480 | +4.7 个点 |
| grad norm | 2.73 | 2.92（峰值 5.88） | 无发散 |
| 学习率 | 1.68e-06（warmup） | 0（余弦归零） | 调度正常 |
| 显存 | 20.60 GiB | 20.59 GiB | 稳定 |
| 单步耗时 | 5.39 s | 5.16 s | 共约 74 分钟 |

![训练曲线](docs/assets/training-curves.png)

数据漏斗：30 份文档 → 5,348 条原始问答 → 5,150 条过滤 → 4,148 条去重 →
训练 4,528 条（含 591 条回放）+ 验证 208 条。逐步数值见 [`docs/data/training-metrics.json`](docs/data/training-metrics.json)。

---

## 快速开始

### Ollama（推荐）

```bash
# 第一轮微调（主发布）
ollama run 15594690433/schoolx-8.2b

# 第二轮微调（增量微调后的版本）
ollama run 15594690433/schoolx-8.2b-v2
```

> 注意：**Ollama 版本为纯文本模型**。Ollama 不支持「主模型 GGUF + 独立 mmproj」的写法
> （双 `FROM` 会让 `ollama create` 无限挂起，见 [ollama#17491](https://github.com/ollama/ollama/issues/17491)），
> 视觉能力请用下面的 llama.cpp 方式。

### llama.cpp（含视觉）

```bash
llama-server -m schoolx-8.2b-Q4_K_M.gguf \
             --mmproj schoolx-8.2b-mmproj.gguf \
             --host 0.0.0.0 --port 8080 -c 2048 -ngl 99 --jinja
```

### Transformers（16-bit 原模）

```bash
# 从 Release 下载 9 个分卷后重组
./tools/reassemble.sh ./downloads
```

```python
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
import torch

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "./qwen3vl-8b-merged-16bit", torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained("./qwen3vl-8b-merged-16bit")
```

---

## 版本与权重

| 版本 | 内容 | 状态 |
|---|---|---|
| **v1（主发布）** | LoRA 微调后合并的完整 16-bit 权重 + GGUF（Q4_K_M / mmproj） | 已发布：Ollama `schoolx-8.2b`、Release v1.0.0（16-bit 9 分卷 + mmproj） |
| **v2（第二轮微调）** | LoRA adapter（85.5 MB）→ 与 v1 合并后的 Q4_K_M | 已发布：Ollama `schoolx-8.2b-v2`、Release v2.0.0（adapter） |

> v1 的 f16 GGUF（15.26 GB）**不对外发布**——8 GB 显卡跑不动，且体积会显著拖慢分发。
> v2 的 16-bit 合并权重同样不随仓库分发，可用下面的脚本自行生成（实测 18 分钟）。

v2 合并方式（两种任选）：

```bash
# 低内存流式合并（峰值约 10 GB，推荐）
python scripts/merge_adapter_streaming.py \
  --base /path/to/qwen3vl-8b-merged-16bit \
  --adapter adapters/schoolx-8.2b-v2 \
  --output /path/to/schoolx-8.2b-v2-merged

# 常规合并（需约 32 GB 内存）
python scripts/merge_adapter.py \
  --base /path/to/qwen3vl-8b-merged-16bit \
  --adapter adapters/schoolx-8.2b-v2 \
  --output /path/to/schoolx-8.2b-v2-merged
```

---

## 模型概览

| 项目 | 取值 |
|---|---|
| 模型名称 | SchoolX-8.2B |
| 基座模型 | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| 架构 | `Qwen3VLForConditionalGeneration`（`qwen3_vl`） |
| 参数量 | 约 8.2B（16-bit 权重合计 16.35 GB） |
| 层数 / 隐藏维度 | 36 层 / 4096 |
| 词表大小 | 151,936 |
| 视觉编码器 | 27 层 ViT，hidden 1152，patch 16 |
| 位置编码 | M-RoPE，原生 `max_position_embeddings=262144` |
| 微调方式 | LoRA（r=8, α=32, dropout=0.05, `all-linear`, `freeze_vit=true`） |
| 训练精度 | fp16 |
| 训练框架 | ms-swift 4.7.0.dev0 |
| 训练硬件 | 华为 ModelArts Ascend-snt9b1（Ascend 910B）×1 |
| 序列长度 | 1024（`truncation_strategy=delete`） |
| 训练数据 | 11,466 条中文校园问答 SFT 样本 |
| 输出语言 | 中文（主）、英文 |
| 许可证 | Apache-2.0 |

完整超参见 [`MODEL_CARD.md`](MODEL_CARD.md#训练超参)。

---

## 数据集

本次开源 **3 所高校**的示例数据：

| 学校 | 省份 | 原始文件 | 转换后 |
|---|---|---|---|
| 中山大学 | 广东 | `data/raw/G1_中山大学_新生问答合集.docx` | 183 条 |
| 西安交通大学 | 陕西 | `data/raw/2702西安交通大学新生问答合集.docx` | 181 条 |
| 西北政法大学 | 陕西 | `data/raw/2722西北政法大学问答合集.docx` | 71 条 |

格式为 ms-swift 兼容的 `messages` 多轮结构：

```json
{"messages": [
  {"role": "system", "content": "你是一名专业、热情的校园迎新智能助手..."},
  {"role": "user", "content": "学校有几个食堂？在哪里？"},
  {"role": "assistant", "content": "..."}
]}
```

完整训练集为 11,466 条（覆盖更多高校），**不随仓库分发**。
扩展数据请按 [`docs/01-dataset.md`](docs/01-dataset.md) 的流程自行采集。
详见 [`DATASET_CARD.md`](DATASET_CARD.md)。

---

## 仓库结构

```
SchoolX-8.2B/
├── README.md
├── MODEL_CARD.md              # 模型卡（来源、超参、评测、伦理）
├── DATASET_CARD.md            # 数据卡（构成、清洗、隐私）
├── CHANGELOG.md / CONTRIBUTING.md / SECURITY.md
├── CITATION.cff / LICENSE / NOTICE
├── docs/
│   ├── 01-dataset.md          # 数据工程
│   ├── 02-training.md         # NPU + ms-swift LoRA 训练
│   ├── 03-quantization.md     # 合并、GGUF 量化
│   ├── 04-deployment.md       # Ollama / llama.cpp / API 部署
│   ├── 05-evaluation.md       # 评测报告（方法与结果）
│   └── 06-reproduction.md     # 端到端复现
├── eval/
│   ├── benchmark/             # 零污染评测集构建
│   ├── run_benchmark.py       # 批量推理与指标计算
│   ├── analyze_entities.py    # 关键实体命中率
│   ├── make_report.py         # 结果表与图表
│   └── results/               # 原始输出
├── adapters/schoolx-8.2b-v2/  # 第二轮 LoRA adapter 配置
├── scripts/                   # 数据、训练、合并、量化、部署
├── examples/                  # 最小可运行示例
├── data/                      # 3 所示例学校数据
├── model/                     # Ollama Modelfile
└── tools/                     # 分卷重组（sh / ps1）
```

---

## 已知限制

- **必须指定学校**：训练数据的 system prompt 带学校名；推理时不指定，模型可能「猜一个」而答错。
- **知识截止**：数据来自各校公开资料，时效性以采集时间为准；政策类问题请以官方发布为准。
- **幻觉风险**：可能生成看似合理但并不存在的校内信息，关键信息需二次核实。
- **泛化边界**：评测显示模型对训练未覆盖的学校，事实细节召回有限，详见评测报告。
- **章节标题泄漏**：偶发在回答末尾输出「六、学习与学业 6.1」这类文档序号标题（已知数据清洗缺陷）。
- **地域偏向**：训练数据以广东、陕西高校为主。
- **序列长度**：训练截断至 1024 tokens，超长文档问答未验证。
- **视觉能力**：微调阶段冻结视觉编码器；Ollama 分发版无视觉，需 llama.cpp + mmproj。
- **不可用于**：医疗、法律、招生录取决策等高风险场景；不得作为学校官方答复渠道。

---

## 引用

```bibtex
@misc{schoolx-8.2b,
  title  = {SchoolX-8.2B: A Chinese Campus-Domain Multimodal LLM},
  author = {SchoolX Project},
  year   = {2026},
  note   = {Fine-tuned from Qwen3-VL-8B-Instruct},
  url    = {https://github.com/lihuagang33/SchoolX-8.2B}
}
```

---

## 许可证

- **代码**：Apache License 2.0，见 [`LICENSE`](LICENSE)。
- **模型权重**：Apache License 2.0（继承自 Qwen3-VL-8B-Instruct）。
- **示例数据**：由 SchoolX 团队整理并人工校准，随仓库以 Apache-2.0 发布；
  事实信息来自各校公开渠道，引用请注明来源。详见 [`DATASET_CARD.md`](DATASET_CARD.md#7-版权与使用限制)。

---

## English

**SchoolX-8.2B** is a Chinese campus-domain multimodal LLM fine-tuned from **Qwen3-VL-8B-Instruct**
with LoRA (r=8, α=32) using **ms-swift** on Huawei Ascend NPU, then merged to 16-bit and quantized
to GGUF (f16 / Q4_K_M) for offline inference on 8 GB consumer GPUs.

- **Run with Ollama**: `ollama run 15594690433/schoolx-8.2b` (v1) /
  `ollama run 15594690433/schoolx-8.2b-v2` (v2, second-round fine-tune)
- **Vision**: use llama.cpp with `--mmproj` (Ollama does not support separate projectors)
- **16-bit weights**: 9-part split archive on Releases, reassemble with `tools/reassemble.sh`
- **Data**: 3 sample universities are released for demonstration; the full 11,466-sample
  training set is **not** distributed.
- **Evaluation**: held-out benchmark on two unseen universities, zero overlap with training
  questions — see `docs/05-evaluation.md`.
- **License**: Apache-2.0 (code & weights).

**Intended use**: campus Q&A assistants, new-student onboarding, educational research.
**Out of scope**: medical/legal advice, admission decisions, official school communications.

---

<p align="center">
  <sub>Built with ms-swift · Quantized with llama.cpp · Served with Ollama</sub>
</p>
