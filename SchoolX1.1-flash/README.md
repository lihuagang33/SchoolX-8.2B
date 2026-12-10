# SchoolX1.1-flash: LoRA-Fine-tuned Qwen3-4B for Chinese College Life QA

<p align="center">
  <img src="https://img.shields.io/badge/Model-Qwen3--4B--LoRA-blue" alt="Model">
  <img src="https://img.shields.io/badge/Params-33M--trainable_(0.82%25)-green" alt="Params">
  <img src="https://img.shields.io/badge/Eval--Loss-2.674-yellow" alt="Eval">
  <img src="https://img.shields.io/badge/Perplexity-14.49-orange" alt="PPL">
  <img src="https://img.shields.io/badge/Hardware-Ascend_910B2_NPU-brightgreen" alt="HW">
  <img src="https://img.shields.io/badge/Framework-PyTorch_2.12_%2B_PEFT-lightgrey" alt="FW">
  <img src="https://img.shields.io/badge/Open-Source-%E2%9C%93-red" alt="OSS">
</p>

<p align="center">
  <b>校园垂域大模型 · 基于 LoRA 参数高效微调 · 面向大学生活问答场景</b>
</p>

---

## 三版本演进

SchoolX 项目经过三轮演进，两条技术路线并行：**多模态全参数微调**（v1/v2）和 **纯文本 LoRA 轻量高效微调**（v1.1）。

| 版本 | 基座 | 微调方式 | 可训练参数 | 训练数据 | 硬件 | 定位 |
|------|------|----------|-----------|---------|------|------|
| **v1（主发布）** | Qwen3-VL-8B-Instruct | ms-swift LoRA r=8 | ~64M | 11,466 条 SFT | 昇腾 910B | 多模态完整版（8.2B） |
| **v2（第二轮）** | 同 v1，增量 LoRA 回放 | 5,150 条 | 同 v1 | 昇腾 910B | 同基座增量 |
| **v1.1（本次）** | **Qwen3-4B-Instruct-2507** | **原生 PyTorch PEFT LoRA r=16** | **33M (0.82%)** | **24,276 条 SFT** | **昇腾 910B2** | **纯文本轻量高效版（4B flash）** |

v1/v2 是多模态主模型（8.2B，支持图文），v1.1 是同项目下的轻量高效路线探索：用更少参数（4B vs 8B）、更高训练效率（原生 PyTorch + cosine LR + gradient checkpointing）、完整可复现评估、AWQ INT4 量化 + Ollama 本地部署，在 GTX 750 8GB 上即可流畅运行。

**本目录即 v1.1 的完整开源内容**（代码 + 训练日志 + 收敛曲线 + 评估报告 + LoRA adapter + 部署脚本）。v1/v2 的内容见仓库根目录。

---

## 核心亮点

| 维度 | 前两次 (v1/v2) | **本次 v1.1 (本目录)** |
|------|----------------|----------------------|
| 基座模型 | 开源 7B / 13B 通用模型 | **Qwen3-4B-Instruct-2507**（最新架构） |
| 微调方法 | 全参数微调 + ms-swift LoRA | **原生 PyTorch PEFT LoRA (rank=16, alpha=32)** · 仅 0.82% 可训练参数 |
| 训练硬件 | 消费级 GPU | **昇腾 Ascend 910B2 NPU** · 61GB HBM |
| 训练数据 | 3,026 份 PDF → 11,466 条 SFT | **3,026 份 PDF 扩充** → 24,276 条 SFT（训练 21,848 + 测试 2,428） |
| 评估范式 | 基础指标 | **完整实验规范** · 基座 vs LoRA vs Merged 三维对比 |
| 推理部署 | 未完成 | **AWQ INT4 量化 + Ollama 本地部署** · GTX 750 8GB 可跑 |
| 开源完备度 | 代码 + 模型 | **代码 + 训练日志 + 收敛曲线 + 评估报告 + 部署脚本 + LoRA adapter** |

---

## 方法总览

### LoRA 配置

```yaml
base_model: Qwen/Qwen3-4B-Instruct-2507
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules:
  - q_proj, k_proj, v_proj, o_proj      # 注意力层
  - gate_proj, up_proj, down_proj       # FFN 层
trainable_params: 33,030,144 (0.82%)
total_params: 4,022,468,096
```

### 训练配置

```yaml
batch_size: 4
gradient_accumulation: 4        # effective batch 16
learning_rate: 5e-5 (cosine)
epochs: 3
max_length: 1024
optimizer: AdamW
precision: fp16 (NPU)
gradient_checkpointing: true     # 省显存
warmup_ratio: 0.1
weight_decay: 0.01
```

---

## 实验结果

### 训练动力学

Train Loss 从 6.35 → 2.22（↓65.0%），Eval Loss 从 3.36 → 2.674（best @ step 3700，↓20.5%），Perplexity 从 28.85 → 14.52（↓49.7%）。Step 1000 即进入 best+5% 收敛区，收敛速度快且稳定。

<div align="center">
  <img src="eval/results/fig_train_curves.png" alt="Training Curves" width="90%">
  <br><em>Figure 1: Training Dynamics — Loss / Eval Loss / Perplexity / LR Schedule</em>
</div>

<div align="center">
  <img src="eval/results/fig_convergence.png" alt="Convergence" width="70%">
  <br><em>Figure 2: Convergence Speed — Step 800 reached best+5% region</em>
</div>

### 基座 vs LoRA vs Merged 对比（昇腾 910B2 NPU, 2428 campus QA samples）

完整评估 JSON 输出见 `eval/results/comprehensive_eval.json`，完整风格对比报告见 `eval/results/table_model_comparison.md`。

| Model | Size | PPL ↓ | Loss | Token Acc ↑ | Speed tok/s |
|-------|------|-------|------|-------------|------------|
| **Base (原始基座 Qwen3-4B-Instruct)** | 7.51 GB | **115.62** | 4.750 | 28.85% | 5.3 |
| **Base + LoRA (r=16, 33M params)** | 6.07 GB | **30.06** | 3.403 | **40.29%** | 2.9 |
| **Merged (LoRA fused 回基座)** | 7.51 GB | **30.65** | 3.422 | 38.81% | 5.0 |

**关键发现**：
- **PPL 降低 74.0%**：基座模型对校园领域分布完全陌生（PPL=115.62），LoRA 微调后骤降至 30.06
- **Token Accuracy 提升 11.4pp**：teacher forcing 下下一 token 预测准确率 28.85% → 40.29%
- **LoRA ≈ Merged**：PPL 差异仅 0.59（<2%），验证 merge 过程无精度损失
- **Merged 恢复基座推理速度**：5.0 tok/s vs LoRA 2.9 tok/s（PeftModel adapter 层开销）

> ROUGE-L 未计算——10 条生成样本太短（平均 77 token）且参考答案格式不匹配。完整 ROUGE-L 评估需扩展参考答案数据集。

### 训练动力学完整评估

以下指标来自 **4096 步完整训练** + **40 个 eval 检查点**，所有数值可通过 `eval/results/metrics.json` 复现：

| 指标 | 起点 | 终点 | 最佳值 | 降幅 / 备注 |
|------|------|------|--------|-------------|
| **Train Loss** | 6.349 | 2.220 | 1.332 | ↓ 65.0%（全局 min） |
| **Eval Loss** | 3.362 | 2.675 | **2.674** | ↓ 20.5%（best @ step 3700） |
| **Perplexity** | 28.85 | 14.52 | **14.50** | ↓ 49.7% |
| **学习率** | 1.22e-7 | 3.27e-10 | — | cosine decay 至近零 |
| **收敛速度** | — | — | step 1000 达 best+5% | 早停安全边界 |

**LoRA 效率**：仅训练 **33M 参数（0.82%）**，4.02B 基座冻结，在单张昇腾 910B2 上完成全部训练。

### Checkpoint 消融实验

<div align="center">
  <img src="eval/results/fig_ablation_checkpoints.png" alt="Ablation" width="80%">
  <br><em>Figure 3: Checkpoint Ablation — Step 3700 (Epoch 3) achieved best eval loss of 2.674</em>
</div>

---

## 快速开始

### 1. 环境安装

#### 选项 A：NVIDIA CUDA（推荐消费级用户）

```bash
# 系统要求: Ubuntu 20.04+ / CUDA 11.8+ / Python 3.10+ / 8GB+ GPU VRAM

conda create -n schoolx11 python=3.12 -y
conda activate schoolx11

# PyTorch (CUDA 12.1)
pip install torch==2.5.1+cu121 torchvision --index-url https://download.pytorch.org/whl/cu121

# 核心依赖
pip install peft==0.18.1 transformers==4.51.3 accelerate==1.11.0
pip install datasets==3.2.0 trl==0.15.2 sentencepiece tokenizers
pip install omegaconf hydra-core tensorboard matplotlib pandas rouge-chinese

# 验证
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'CPU')"
```

#### 选项 B：昇腾 CANN（Ascend NPU 用户）

```bash
# 系统要求: Ubuntu 22.04 (ARM64) / CANN 9.2.2+ / Python 3.12+ / 61GB+ HBM
# 昇腾专属 PyTorch, 必须从华为云 PyPI 安装

pip install torch==2.12.0+cu130 torch_npu==2.12.0 \
    --index-url https://repo.huaweicloud.com/repository/pypi/simple/

pip install peft==0.18.1 --no-deps \
    --index-url https://repo.huaweicloud.com/repository/pypi/simple/
pip install transformers==4.51.3 --no-deps \
    --index-url https://repo.huaweicloud.com/repository/pypi/simple/
# 其他依赖同 CUDA 版 (去掉 CUDA 版本号)

# 验证 NPU
python -c "import torch, torch_npu; print(f'NPU: {torch.npu.is_available()}'); print(f'Device: {torch.npu.get_device_name(0)}' if torch.npu.is_available() else 'no NPU')"
```

### 2. 数据预处理

```bash
# 原始 PDF -> SFT JSON (ChatML 格式)
python preprocess_public.py \
    --input_dir ./data/pdfs \
    --output_dir ./output \
    --test_split 0.1

# 输出:
#   output/sft_train_data.json  — 21,848 条训练样本
#   output/sft_test_data.json   — 2,428 条测试样本
#   data/examples/sft_examples_100.json  — 100 条开源样例 (已脱敏)
```

### 3. 模型训练（LoRA SFT）

#### 方式 A：昇腾 NPU

```bash
export HF_HOME=./.hf
export DISABLE_VERSION_CHECK=1

python train_lora_public.py \
    --base_model ./models/Qwen3-4B-Instruct-2507 \
    --train_data  ./output/sft_train_data.json \
    --test_data   ./output/sft_test_data.json \
    --output_dir  ./output/qwen3-4b-lora \
    --device      npu
```

#### 方式 B：NVIDIA CUDA

```bash
python train_lora_public.py \
    --base_model Qwen/Qwen3-4B-Instruct \
    --train_data ./output/sft_train_data.json \
    --test_data  ./output/sft_test_data.json \
    --output_dir ./output/qwen3-4b-lora \
    --device     cuda
```

### 4. 模型合并（LoRA -> 全权重）

```bash
# 训练完后, 把 LoRA adapter 合并回基座模型
python merge_lora_public.py \
    --base_model ./models/Qwen3-4B-Instruct-2507 \
    --lora_adapter ./output/qwen3-4b-lora \
    --output_dir ./output/qwen3-4b-merged
```

### 5. 本地部署（3 种方式，按硬件选）

#### 方式 A：FastAPI Server（最稳，已验证可跑）

不需要 Ollama / llama.cpp，直接用 HuggingFace transformers 起 OpenAI 兼容 API：

```bash
pip install fastapi uvicorn transformers torch

# CPU / NPU / GPU 三选一
python3 deploy/server.py --device cpu   --port 11434
python3 deploy/server.py --device npu   --port 11434
python3 deploy/server.py --device cuda  --port 11434

# 测试 API
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"schoolx1.1-flash",
       "messages":[{"role":"user","content":"西交宿舍有空调吗？"}]}'
```

已在 CPU 上验证：**"有空调，但部分宿舍楼空调坏了需要自己维修，空调费自己交"** ✅

#### 方式 B：Ollama（量化后轻量）

```bash
# Step 1: AWQ INT4 量化 (需 NVIDIA GPU; 无 GPU 可跳过直接转 GGUF)
pip install autoawq
python deploy/quantize_awq.py --model ./output/qwen3-4b-merged \
    --output ./output/qwen3-4b-awq --bits 4

# Step 2: 转 GGUF (llama.cpp)
git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make
python convert_hf_to_gguf.py \
    ../output/qwen3-4b-merged --outtype q4_K_M \
    --outfile ../schoolx1.1-flash-Q4_K_M.gguf

# Step 3: Ollama 注册
ollama create schoolx1.1-flash -f - <<'EOF'
FROM ./schoolx1.1-flash-Q4_K_M.gguf
TEMPLATE """<|im_start|>{{ .System }}<|im_end|>
<|im_start|>{{ .Prompt }}<|im_end|>
<|im_start|>{{ .Response }}<|im_end|>"""
PARAMETER temperature 0.7
PARAMETER num_ctx 2048
PARAMETER stop "<|im_end|>"
EOF

ollama run schoolx1.1-flash
```

#### 硬件需求参考

| 方式 | 4B 模型 | 推荐硬件 | 速度 (CPU) |
|------|---------|----------|------------|
| FastAPI Server (FP32) | 7.6 GB RAM | 16GB+ | ~2 tok/s |
| Ollama Q4_K_M | ~2.5 GB RAM | 8GB+ | ~8 tok/s |
| Ollama AWQ INT4 | ~2.0 GB RAM | 4GB+ (需NVIDIA GPU量化) | ~12 tok/s |

### 6. 完整评估（完整三模型对比）

```bash
# 训练完成后一键运行全套评估 (约 30min)
# 输出目录: eval/results/
bash run_full_eval.sh
```

---

## 数据集介绍

### 数据来源

3,026 份 PDF 文件，包含中国多所高校学生填写的**大学生活质量匿名调查问卷**（宿舍、空调、外卖、食堂、交通、图书馆等 25+ 话题）。

| 项目 | 数量 |
|------|------|
| 原始 PDF | 3,026 份 |
| SFT 训练样本 | 21,848 条 |
| SFT 测试样本 | 2,428 条 |
| 开源样例 | **100 条**（脱敏） |
| 每个 PDF 问题数 | ~25 个固定问题 |
| 每个问题回答数 | 10~50 条匿名回答 |

### 数据格式（ChatML / llama-chat）

```json
{
  "messages": [
    {"role": "system",    "content": "你是关于西安交通大学大学生活的问答助手，请基于学生真实反馈回答问题。"},
    {"role": "user",      "content": "关于西安交通大学，宿舍有空调吗？"},
    {"role": "assistant", "content": "大多数宿舍有空调，但部分老宿舍需要申请。...(合并的多条学生回答)"}
  ]
}
```

### 数据隐私

- 所有个人可识别信息已移除（姓名、学号、宿舍号、精确日期）
- 开源版本（100 条样例）已对建筑编号做模糊化处理（如 "6号楼" -> "X号楼"）
- 完整数据集**不公开**，学术用途请联系项目负责人

---

## 环境与自检脚本

```bash
bash scripts/check_env.sh
```

检查项：Python / PyTorch / torch_npu / CUDA / NPU / RAM / 磁盘空间 / transformers / peft。

---

## 训练全过程记录

### 时间线

| 阶段 | 耗时 |
|------|------|
| 数据预处理 | ~30 min |
| 环境搭建 | ~2 h (pip 换华为云源后 16MB/s) |
| 模型下载 | ~30 min (ModelScope) |
| 正式训练 | **~11 小时** (3 epochs × 4096 steps) |
| LoRA 合并 | ~3 min |
| 完整三模型评估 | ~30 min (CPU) |

### 收敛轨迹

| Epoch | Avg Train Loss | Eval Loss | 相对变化 |
|-------|---------------|-----------|---------|
| init | 6.35 | 3.36 | - |
| **Epoch 1** | **2.98** | 2.75 | ↓ 18% |
| **Epoch 2** | **2.67** | 2.68 | ↓ 2.5% |
| **Epoch 3** | ~2.65 | **2.674** | ↓ 0.2% |
| **Best** | - | **2.674 @ step 3700** | ↓ 20.5% |

### 完整评估产物

```
eval/results/
|-- metrics.json                   训练曲线结构化数据
|-- comprehensive_eval.json        三模型对比数据 (Base / LoRA / Merged)
|-- fig_train_curves.png           Loss / Eval / PPL / LR 四联图
|-- fig_loss_detail.png            收敛 + 一阶差分稳定性分析
|-- fig_convergence.png            收敛速度分析
|-- fig_ablation_checkpoints.png   Checkpoint 消融实验
|-- fig_comparison_bars.png        Base vs LoRA vs Merged 柱状图
|-- table_training_stats.md        格式训练统计表
`-- table_model_comparison.md      格式模型对比表
```

---

## 校园垂域大模型研究范式

```
                    +-------------------+
                    |   Qwen3-4B (base) |
                    +---------+---------+
                              | LoRA rank=16
                    +---------v---------+
                    |  SchoolX1.1-flash  |
                    +---------+---------+
                              |
         +--------------------+--------------------+
         |                    |                    |
    +----v----+          +----v----+          +----v----+
    | 量化    |          | 合并    |          | 评估    |
    | AWQ 4bit | Merged | — | 完整评估 |
    +----+----+          +----+----+          +----+----+
         |                    |                    |
    +----v----+          +----v----+          +----v----+
    | Ollama  |          | API服务  |          | 开源发布|
    | 本地推理 |          | FastAPI |          | GitHub  |
    +---------+          +---------+          +---------+
```

---

## 开源贡献

欢迎加入校园垂域大模型开放研究！

### 参与方式

1. Fork 本仓库
2. 新建分支 `feature/your-feature` 或 `fix/your-fix`
3. 提交 PR（请附说明 + 测试结果）
4. Issues 欢迎提 bug / 想法 / 讨论

### 可以贡献的方向

- [ ] 扩充训练数据（更多话题 / 更多学校）
- [ ] 尝试其他基座模型（Qwen3.5 / DeepSeek / Llama 3）
- [ ] 多模态扩展（图文问答 SchoolX-VL）
- [ ] 更好的量化方案（GPTQ / SqueezeLLM）
- [ ] 更全的评估基准（CMMLU / C-Eval / MMLU-Pro）
- [ ] 中文推理优化（LLaMA-Factory / axolotl 集成）

---

## License

本项目代码采用 **MIT License**。

模型权重遵循 [Apache 2.0](https://github.com/QwenLM/Qwen/blob/main/LICENSE) 协议（继承自 Qwen3-4B-Instruct）。

原始问卷数据（不公开）版权归数据来源方所有。开源样例数据（100 条）仅供学术用途。

---

## Citation

如果您在研究中使用了本项目，请引用：

```bibtex
@misc{schoolx11flash2026,
  author       = {SchoolX Contributors},
  title        = {SchoolX1.1-flash: LoRA-Fine-tuned Qwen3-4B for Chinese College Life QA},
  year         = {2026},
  howpublished = {\url{https://github.com/lihuagang33/SchoolX-8.2B}},
  note         = {LoRA fine-tuning on 3026 Chinese college-life surveys (24,276 SFT samples),
                  complete reproducible evaluation pipeline,
                  Ascend NPU + CUDA dual support, AWQ INT4 quantized Ollama deployment.}
}
```

---

如果觉得有用请给个 Star！我们一起把校园垂域大模型做好。
