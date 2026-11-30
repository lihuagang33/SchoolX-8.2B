# 03 · 权重合并与 GGUF 量化

> 从 LoRA adapter 到可在 8GB 显卡运行的 GGUF，全流程记录。

## 1. 合并 LoRA

LoRA 训练产物是 adapter（几十 MB），需与基座合并为完整 16-bit 权重：

```bash
swift export \
    --adapters /mnt/obs_data/ckpt/qwen3vl-8b-lora/v3-20261127-151756/checkpoint-1433 \
    --merge_lora true \
    --output_dir /mnt/obs_data/qwen3vl-8b-merged-16bit
```

或使用脚本：

```bash
python scripts/merge_lora.py \
  --adapters /path/to/checkpoint \
  --output /path/to/merged
```

合并后目录约 **16.35 GB**，包含：

```
qwen3vl-8b-merged-16bit/
├── config.json
├── model.safetensors.index.json
├── model-00001-of-00004.safetensors   4.65 GB
├── model-00002-of-00004.safetensors   4.58 GB
├── model-00003-of-00004.safetensors   4.58 GB
├── model-00004-of-00004.safetensors   2.52 GB
├── tokenizer.json / tokenizer_config.json / vocab.json / merges.txt
├── preprocessor_config.json / video_preprocessor_config.json
├── chat_template.jinja / generation_config.json / special_tokens_map.json
└── args.json                          ← 训练超参快照
```

### 合并校验

```bash
# 检查分片是否齐全（应为 4 个）
ls model-*-of-00004.safetensors | wc -l

# 检查 index 中是否声明了全部张量
python -c "import json;d=json.load(open('model.safetensors.index.json'));print(len(d['weight_map']))"
```

> ⚠️ 我们踩过的坑：某次复制中断，分片 3 只有 2.87 GB（应为 4.58 GB）、分片 4 缺失。
> **合并后务必核对文件大小**，否则转 GGUF 时会报 tensor 缺失。

## 2. 转 GGUF

```bash
# 克隆 llama.cpp（本仓库不内置，避免体积膨胀）
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp

# 依赖
pip install -r requirements.txt

# 转换为 f16 GGUF
python convert_hf_to_gguf.py /path/to/qwen3vl-8b-merged-16bit \
    --outtype f16 \
    --outfile schoolx-8.2b-f16.gguf

# 单独导出视觉投影（多模态必需）
python convert_hf_to_gguf.py /path/to/qwen3vl-8b-merged-16bit \
    --mmproj \
    --outfile schoolx-8.2b-mmproj.gguf
```

产出：

| 文件 | 体积 | 说明 |
|---|---|---|
| `schoolx-8.2b-f16.gguf` | 15.26 GB | 无损，需 ≥16GB 显存或内存映射 |
| `schoolx-8.2b-mmproj.gguf` | 1.08 GB | 视觉投影，缺了就不能识图 |

## 3. 量化

```bash
# Q4_K_M：8GB 显卡的主流选择
./llama-quantize schoolx-8.2b-f16.gguf schoolx-8.2b-Q4_K_M.gguf Q4_K_M
```

或使用脚本（自动完成 f16 + 多档量化 + 校验）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/quantize.ps1 `
  -ModelDir "E:\path\to\qwen3vl-8b-merged-16bit" `
  -LlamaCppDir "E:\path\to\llama.cpp" `
  -OutDir "E:\path\to\gguf"
```

| 量化档 | 体积 | 显存需求 | 质量损失 | 适用 |
|---|---|---|---|---|
| f16 | 15.26 GB | ≥16 GB | 无 | 精度基线 / 服务器 |
| Q8_0 | 8.1 GB | ≥10 GB | 极小 | 12GB 显卡 |
| **Q4_K_M** | **4.68 GB** | **≈5.5 GB** | **很小** | **8GB 显卡（推荐）** |
| Q3_K_M | 3.8 GB | ≈4.5 GB | 明显 | 6GB 显卡 |

## 4. 量化前后一致性抽检

```bash
# 用同一批问题分别跑 f16 与 Q4_K_M，对比输出
llama-cli -m schoolx-8.2b-f16.gguf -p "新生报到需要带哪些材料？" -n 256 --temp 0
llama-cli -m schoolx-8.2b-Q4_K_M.gguf -p "新生报到需要带哪些材料？" -n 256 --temp 0
```

判据：

- 关键实体（材料清单、地点、时间）是否一致；
- 是否出现复读、断句、乱码；
- 多模态场景需额外验证 mmproj 能否正确加载。

## 5. 常见问题

**Q：`convert_hf_to_gguf.py` 报 unknown model type？**
A：llama.cpp 版本过旧，需 ≥ b7589。Qwen3-VL 支持在 2026 年后才加入。

**Q：转换后加载报 tensor 尺寸不匹配？**
A：合并时用了错误的基座（例如把 LoRA 合到了另一个尺寸的模型上）。重新合并。

**Q：Q4_K_M 识别图片失败？**
A：启动时必须同时传 `--mmproj schoolx-8.2b-mmproj.gguf`，且 llama.cpp 需支持视觉。

**Q：能否量化到 Q2 以塞进 4GB 显卡？**
A：可以但不建议，校园问答的事实准确率会明显下降。