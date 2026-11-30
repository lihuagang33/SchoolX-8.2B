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

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 模型概览](#2-模型概览)
- [3. 快速开始](#3-快速开始)
- [4. 仓库结构](#4-仓库结构)
- [5. 数据集](#5-数据集)
- [6. 评测](#6-评测)
- [7. 已知限制](#7-已知限制)
- [8. 引用](#8-引用)
- [9. 许可证](#9-许可证)

---

## 1. 项目简介

**SchoolX-8.2B** 是一个面向高校新生问答场景的垂域大模型。它以通义千问 **Qwen3-VL-8B-Instruct** 为基座，
使用 **ms-swift** 框架在 **华为昇腾 NPU** 上完成 **LoRA 指令微调**，再合并为 16-bit 全量权重，
并经 **llama.cpp** 量化为多种 GGUF 格式，可直接在单张 8GB 显卡的消费级台式机上离线运行。

模型擅长回答：新生报到、宿舍管理、选课教务、奖助学金、校园生活、院系专业等高校常见问题，
支持 **纯文本问答**；配合 mmproj 视觉投影文件（llama.cpp 路径）还可进行**图片理解**。

本仓库是模型的**完整开源发布件**，包含：

| 交付物 | 说明 |
|---|---|
| 模型权重 | 16-bit 合并权重（safetensors，Release 分卷）+ GGUF（f16 / Q4_K_M / mmproj） |
| 模型卡 | [`MODEL_CARD.md`](MODEL_CARD.md)，含完整训练超参与来源 |
| 数据卡 | [`DATASET_CARD.md`](DATASET_CARD.md)，含数据格式、清洗规则与 3 所示例数据 |
| 训练/部署脚本 | [`scripts/`](scripts/)，从数据处理到量化部署的全链路 |
| 技术文档 | [`docs/`](docs/)，6 篇，覆盖数据、训练、量化、部署、评测、复现 |
| 示例数据 | [`data/`](data/)，3 所高校的原始 docx 与转换后 JSONL |

> 权重托管：**Ollama 官方 Registry**（`15594690433/schoolx-8.2b`）+ **GitHub Release 分卷**（16-bit 原模）。

---

## 2. 模型概览

| 项目 | 取值 |
|---|---|
| 模型名称 | SchoolX-8.2B |
| 基座模型 | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| 架构 | `Qwen3VLForConditionalGeneration`（`qwen3_vl`） |
| 参数量 | 约 8.2B（16-bit 权重合计 16.35 GB） |
| 层数 / 隐藏维度 | 36 层 / 4096 |
| 词表大小 | 151,936 |
| 视觉编码器 | 27 层 ViT，hidden 1152，patch 16 |
| 位置编码 | M-RoPE（`mrope_section=[24,20,20]`），原生 `max_position_embeddings=262144` |
| 微调方式 | LoRA（r=8, α=32, dropout=0.05, `all-linear`, `freeze_vit=true`） |
| 训练精度 | fp16 |
| 训练框架 | ms-swift 4.7.0.dev0 |
| 训练硬件 | 华为 ModelArts Ascend-snt9b1（Ascend 910B）×1 |
| 序列长度 | 1024（`truncation_strategy=delete`） |
| 训练数据 | 11,466 条中文校园问答 SFT 样本 |
| 输出语言 | 中文（主）、英文 |
| 发布日期 | 2026-11-27 |
| 许可证 | Apache-2.0 |

完整超参见 [`MODEL_CARD.md`](MODEL_CARD.md#训练超参)。

---

## 3. 快速开始

### 3.1 Ollama（推荐，最简单）

```bash
# 拉取并运行 Q4_K_M 量化版（约 5.0 GB）
ollama run 15594690433/schoolx-8.2b

>>> 新生报到需要带哪些材料？
```

> 注意：**Ollama 版本为纯文本模型**。Ollama 目前不支持「主模型 + 独立 mmproj」的形式
> （双 `FROM` 会让 `ollama create` 无限挂起，见 [ollama#17491](https://github.com/ollama/ollama/issues/17491)），
> 因此视觉投影无法随 Ollama 模型分发。**需要图片理解请用下面的 llama.cpp 方式。**

通过 HTTP API 调用：

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "15594690433/schoolx-8.2b",
  "messages": [{"role": "user", "content": "宿舍晚上几点断网？"}],
  "stream": false
}'
```

### 3.2 llama.cpp（无 Ollama 时）

```bash
# 1. 下载 GGUF（见 Release 页面或 docs/03-quantization.md）
#    schoolx-8.2b-Q4_K_M.gguf
#    schoolx-8.2b-mmproj.gguf

# 2. 启动 OpenAI 兼容服务
llama-server -m schoolx-8.2b-Q4_K_M.gguf \
             --mmproj schoolx-8.2b-mmproj.gguf \
             --host 0.0.0.0 --port 8080 -c 2048 -ngl 99
```

然后访问 `http://localhost:8080` 或使用任意 OpenAI SDK（`base_url=http://localhost:8080/v1`）。

### 3.3 Transformers（16-bit 原模）

```bash
# 1. 从 Release 下载 9 个分卷，然后重组
cd downloads
cat schoolx-8.2b-merged-16bit.tar.part-* > schoolx-8.2b-merged-16bit.tar
# 或使用 ./tools/reassemble.sh / reassemble.ps1（含 SHA256 校验）
tar -xf schoolx-8.2b-merged-16bit.tar
```

```python
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
import torch

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "./qwen3vl-8b-merged-16bit",
    torch_dtype=torch.float16,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained("./qwen3vl-8b-merged-16bit")
```

完整调用示例见 [`examples/`](examples/)。

---

## 4. 仓库结构

```
SchoolX-8.2B/
├── README.md                  # 本文件
├── MODEL_CARD.md              # 模型卡（来源、超参、评测、伦理）
├── DATASET_CARD.md            # 数据卡（构成、清洗、隐私）
├── CHANGELOG.md               # 版本记录
├── CONTRIBUTING.md            # 贡献指南
├── SECURITY.md                # 安全策略
├── CITATION.cff               # 引用信息
├── LICENSE                    # Apache-2.0
├── NOTICE                     # 第三方组件许可声明
├── requirements.txt
├── .env.example
├── docs/                      # 技术文档（6 篇）
│   ├── 01-dataset.md          # 数据工程
│   ├── 02-training.md         # NPU + ms-swift LoRA 训练
│   ├── 03-quantization.md     # 合并、GGUF 量化
│   ├── 04-deployment.md       # Ollama / llama.cpp / API 部署
│   ├── 05-evaluation.md       # 评测方法与结果
│   └── 06-reproduction.md     # 端到端复现手册
├── scripts/                   # 可执行脚本
│   ├── prepare_data.py        # docx → JSONL
│   ├── env_check.py           # 昇腾环境自检
│   ├── lora_sft.py            # LoRA 微调
│   ├── merge_lora.py          # LoRA 合并导出
│   ├── quantize.ps1           # GGUF 量化流水线
│   ├── serve_ollama.bat       # Ollama 本地起服
│   └── api_client.py          # OpenAI 兼容客户端
├── examples/                  # 最小可运行示例
├── eval/                      # 评测脚本与结果
├── data/                      # 3 所示例学校数据
│   ├── raw/                   # 原始 docx
│   ├── processed/             # 转换后 JSONL
│   └── README.md
├── model/
│   ├── Modelfile              # Ollama 模型定义
│   └── gguf/README.md         # 权重下载与校验说明
└── tools/
    ├── reassemble.sh          # Linux/macOS 分卷重组
    └── reassemble.ps1         # Windows 分卷重组
```

---

## 5. 数据集

本次开源 **3 所高校**的示例数据，用于展示数据格式与清洗流程：

| 学校 | 省份 | 原始文件 | 转换后样本 |
|---|---|---|---|
| 中山大学 | 广东 | `data/raw/G1_中山大学_新生问答合集.docx` | `data/processed/中山大学.jsonl`（183 条） |
| 西安交通大学 | 陕西 | `data/raw/2702西安交通大学新生问答合集.docx` | `data/processed/西安交通大学.jsonl`（181 条） |
| 西北政法大学 | 陕西 | `data/raw/2722西北政法大学问答合集.docx` | `data/processed/西北政法大学.jsonl`（71 条） |

数据格式为 ms-swift 兼容的 `messages` 多轮格式：

```json
{"messages": [
  {"role": "system", "content": "你是一名专业、热情的校园迎新智能助手..."},
  {"role": "user", "content": "学校有几个食堂？在哪里？"},
  {"role": "assistant", "content": "..."}
]}
```

完整训练使用的是 11,466 条样本（覆盖更多高校）。**未开源的学校数据不随本仓库分发**，
如需扩展，请按 [`docs/01-dataset.md`](docs/01-dataset.md) 的流程自行采集与清洗。

详见 [`DATASET_CARD.md`](DATASET_CARD.md)。

---

## 6. 评测

本项目采用 **三层评测**（详见 [`docs/05-evaluation.md`](docs/05-evaluation.md)）：

1. **自动指标**：关键词命中率、拒答率、答案长度分布；
2. **模型对比**：基座 vs 微调模型 vs 量化模型的同题对答；
3. **人工盲评**：校园场景 5 维度打分（准确性、完整性、有用性、语气、安全性）。

> 说明：本项目未构建标准化 benchmark 榜单，评测结果为**业务场景回归**性质，
> 不构成与其它公开模型的可比性排名。请结合自身场景重新评估。

---

## 7. 已知限制

- **必须指定学校**：训练数据的 system prompt 带学校名；推理时不指定学校，模型可能「猜一个」而答错。
  正确用法：`你是一名专业、热情的西安交通大学迎新智能助手……`
- **知识截止**：训练数据来自各校公开迎新资料，时效性以采集时间为准；政策类问题请以学校官方发布为准。
- **幻觉风险**：模型可能生成看似合理但并不存在的校内信息（如虚构的楼栋、电话），关键信息需二次核实。
- **章节标题泄漏**：偶发在回答末尾输出「六、学习与学业 6.1」这类文档序号标题（已知数据清洗缺陷）。
- **地域偏向**：训练数据以广东、陕西高校为主，其它省份的校园语境覆盖有限。
- **序列长度**：训练时截断至 1024 tokens，超长文档问答效果未经验证。
- **视觉能力**：微调阶段冻结了视觉编码器，图像理解等同基座；且 **Ollama 分发版无视觉**，
  需用 llama.cpp + mmproj。
- **不可用于**：医疗、法律、招生录取决策等高风险场景；不得作为学校官方答复渠道。

详见 [`docs/05-evaluation.md`](docs/05-evaluation.md) 的实测问题记录。

---

## 8. 引用

```bibtex
@misc{schoolx-8.2b,
  title  = {SchoolX-8.2B: A Chinese Campus-Domain Multimodal LLM},
  author = {SchoolX Project},
  year   = {2026},
  note   = {Fine-tuned from Qwen3-VL-8B-Instruct},
  url    = {https://github.com/lihuagang33/SchoolX-8.2B}
}
```

也可使用 [`CITATION.cff`](CITATION.cff)。

---

## 9. 许可证

- **代码**：Apache License 2.0，见 [`LICENSE`](LICENSE)。
- **模型权重**：Apache License 2.0（继承自 Qwen3-VL-8B-Instruct）。
- **示例数据**：由 SchoolX 团队整理并人工校准，随仓库以 Apache-2.0 发布；
  事实信息来自各校公开渠道，引用请注明来源。详见 [`DATASET_CARD.md`](DATASET_CARD.md#7-版权与使用限制)。

使用本模型即表示你同意遵守上述许可证及 [`NOTICE`](NOTICE) 中的第三方声明。

---

## English

**SchoolX-8.2B** is a Chinese campus-domain multimodal LLM fine-tuned from **Qwen3-VL-8B-Instruct**
with LoRA (r=8, α=32) using **ms-swift** on Huawei Ascend NPU, then merged to 16-bit and quantized
to GGUF (f16 / Q4_K_M) for offline inference on 8 GB consumer GPUs.

- **Run with Ollama**: `ollama run 15594690433/schoolx-8.2b`
- **Run with llama.cpp**: see [Quick Start](#32-llamacpp无-ollama-时)
- **16-bit weights**: 9-part split archive on the Releases page, reassemble with `tools/reassemble.sh`
- **Data**: 3 sample universities (Sun Yat-sen University, Xi'an Jiaotong University,
  Northwest University of Political Science and Law) are released for demonstration;
  the full 11,466-sample training set is **not** distributed.
- **License**: Apache-2.0 (code & weights) — sample data remains copyright of respective universities.

**Intended use**: campus Q&A assistants, new-student onboarding, educational research.
**Out of scope**: medical/legal advice, admission decisions, official school communications.

---

<p align="center">
  <sub>Built with ms-swift · Quantized with llama.cpp · Served with Ollama</sub>
</p>
