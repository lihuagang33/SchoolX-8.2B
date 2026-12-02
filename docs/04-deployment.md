# 04 · 部署指南

> 三种部署方式：Ollama（最简）、llama.cpp（可控）、Transformers（二次开发）。

## 1. Ollama（推荐）

### 1.1 安装

```bash
# Linux / macOS
curl -fsSL https://ollama.com/install.sh | sh

# Windows：从 https://ollama.com/download 下载安装包
```

### 1.2 拉取并运行

```bash
ollama run 15594690433/schoolx-8.2b            # v1，Q4_K_M（默认 tag）
ollama run 15594690433/schoolx-8.2b:q4_k_m     # v1，显式指定量化档
ollama run 15594690433/schoolx-8.2b-v2         # v2，第二轮微调（Q4_K_M）
```

> f16 版本（15.26 GB）本项目不发布：8 GB 显卡无法完整加载，需要时请按
> [`03-quantization.md`](03-quantization.md) 自行转换。

> 注意：**Ollama 版本仅支持文本。** Ollama 不接受「主模型 GGUF + 独立 mmproj」的写法：
> 双 `FROM` 会让 `ollama create` 无限挂起（[ollama#17491](https://github.com/ollama/ollama/issues/17491)），
> 且即使导入成功也不会获得 `vision` 能力。需要识图请走 [第 2 节 llama.cpp](#2-llamacpp完全可控)。

### 1.3 自定义模型（本地 GGUF）

若不从 Registry 拉取，可自己构建：

```bash
# model/Modelfile 内容见仓库
ollama create schoolx-8.2b -f model/Modelfile
ollama run schoolx-8.2b
```

### 1.4 参数调优

| 参数 | 默认 | 建议 |
|---|---|---|
| `num_ctx` | 2048 | 校园问答 2048 足够；长文档调至 4096（显存翻倍） |
| `num_gpu` | 99 | 全部层卸载到 GPU；显存不足时调小 |
| `temperature` | 0.7 | 事实类问答建议 0.2–0.3，创意类 0.7–0.9 |
| `num_batch` | 256 | 显存紧张时降到 128 |

## 2. llama.cpp（完全可控）

### 2.1 启动 OpenAI 兼容服务

```bash
llama-server \
  -m schoolx-8.2b-Q4_K_M.gguf \
  --mmproj schoolx-8.2b-mmproj.gguf \
  --host 0.0.0.0 --port 8080 \
  -c 2048 -ngl 99 --jinja
```

| 参数 | 含义 |
|---|---|
| `-m` | 主模型 GGUF |
| `--mmproj` | 视觉投影（多模态必需） |
| `-c` | 上下文长度 |
| `-ngl` | 卸载到 GPU 的层数，99 = 全部 |
| `--jinja` | 启用 chat template（Qwen 系列必需） |

### 2.2 验证

```bash
curl http://localhost:8080/v1/models
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"schoolx-8.2b","messages":[{"role":"user","content":"你好"}]}'
```

### 2.3 Windows 启动脚本

见 `scripts/serve_ollama.bat`（Ollama 版）与下方一键启动：

```bat
@echo off
set MODEL=E:\models\schoolx-8.2b-Q4_K_M.gguf
set MMPROJ=E:\models\schoolx-8.2b-mmproj.gguf
llama-server -m "%MODEL%" --mmproj "%MMPROJ%" -c 2048 -ngl 99 --port 8080 --jinja
```

## 3. Transformers

适合需要改注意力实现、加约束解码、或做批量推理的场景。

```python
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

path = "./qwen3vl-8b-merged-16bit"
model = Qwen3VLForConditionalGeneration.from_pretrained(
    path, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(path)

messages = [
    {"role": "system", "content": "你是一名专业、热情的校园迎新智能助手。"},
    {"role": "user", "content": "宿舍晚上几点断电？"},
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256, temperature=0.3, do_sample=True)

print(processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

完整示例见 `examples/transformers_demo.py`。

## 4. 显存占用参考

| 部署方式 | 权重 | 上下文 2048 时的显存 |
|---|---|---|
| Ollama + Q4_K_M | 4.68 GB | ≈ 5.5–6.0 GB |
| llama.cpp + Q4_K_M | 4.68 GB | ≈ 5.5–6.0 GB |
| llama.cpp + f16 | 15.26 GB | ≈ 17–18 GB（需 CPU 卸载） |
| Transformers fp16 | 16.35 GB | ≈ 18 GB |

> 实测环境：NVIDIA 8GB 显卡 + 驱动 582.78，Q4_K_M 可完整放入显存。

## 5. 常见问题

**Q：Ollama 拉取很慢 / 超时？**
A：Registry 在国内可能较慢，可先 `ollama pull` 多次重试，或改用 llama.cpp + 手动下载 GGUF。

**Q：模型回复「我是通义千问」？**
A：system prompt 未生效。检查 chat template 是否启用（llama.cpp 需 `--jinja`）。

**Q：中文输出夹杂英文？**
A：temperature 过低或 prompt 未限定语言；在 system 中明确「请用中文回答」。

**Q：并发请求时显存爆掉？**
A：Ollama 默认单并发；llama.cpp 需设置 `--parallel 1` 或增大 `--ctx-size` 预算。

**Q：能否部署为 Windows 服务？**
A：可用 `nssm` 把 `ollama serve` 或 `llama-server` 注册为服务，注意设置 `OLLAMA_MODELS` 到非系统盘。