# 06 · 端到端复现手册

> 从零复现 SchoolX-8.2B：环境准备 → 数据转换 → NPU 训练 → 合并量化 → 部署验证。

## 0. 前置条件

| 资源 | 要求 |
|---|---|
| 训练 | 华为 ModelArts Ascend-snt9b1（或任意 ≥24GB 显存的 GPU） |
| 推理 | 8GB 显存消费级显卡 / Apple Silicon 16GB |
| 存储 | E 盘 ≥ 60GB（模型 16GB + GGUF 21GB + 余量） |
| 网络 | 能访问 HuggingFace / ModelScope |

## 1. 获取代码

```bash
git clone https://github.com/lihuagang33/SchoolX-8.2B.git
cd SchoolX-8.2B
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 数据准备

### 2.1 使用仓库内置的 3 所示例

```bash
python scripts/prepare_data.py \
  --data-dir data/raw \
  --output data/processed \
  --split-per-school --stats
```

预期输出：

```
documents: 3
unique_pairs: 435
per_school: {中山大学: 183, 西北政法大学: 71, 西安交通大学: 181}
```

### 2.2 使用自有数据

1. 把 docx 放入 `data/raw/`，**文件名包含学校全称**；
2. 重复上面的命令；
3. 合并为单个训练文件：

```bash
python - <<'PY'
from pathlib import Path
import json
out = Path("data/processed/train_all.jsonl")
with out.open("w", encoding="utf-8") as f:
    for p in Path("data/processed").glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            f.write(line + "\n")
print("total:", sum(1 for _ in out.open(encoding="utf-8")))
PY
```

## 3. 云端训练

```bash
# 3.1 上传数据
scp data/processed/train_all.jsonl user@cloud:/home/ma-user/work/

# 3.2 环境自检
bash scripts/env_check.sh

# 3.3 训练（约 1–2 小时）
python -m swift.cli.sft \
    --model /mnt/obs_data/Qwen3-VL-8B-Instruct \
    --tuner_type lora \
    --dataset /home/ma-user/work/train_all.jsonl \
    --output_dir /mnt/obs_data/ckpt/schoolx-lora \
    --lora_rank 8 --lora_alpha 32 --lora_dropout 0.05 \
    --target_modules all-linear --freeze_vit true \
    --max_length 1024 --truncation_strategy delete \
    --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
    --gradient_checkpointing true \
    --learning_rate 1e-4 --num_train_epochs 1 \
    --lr_scheduler_type cosine --warmup_ratio 0.05 \
    --torch_dtype float16 --attn_impl flash_attn --seed 42
```

> 若只用 3 所示例（435 条），建议把 `num_train_epochs` 提高到 3，否则欠拟合。

## 4. 合并与量化

```bash
# 4.1 合并
swift export --adapters <最后一个 checkpoint> --merge_lora true \
             --output_dir /mnt/obs_data/schoolx-merged-16bit

# 4.2 下载到本地（约 16GB）
# 4.3 转 GGUF
python llama.cpp/convert_hf_to_gguf.py ./schoolx-merged-16bit \
    --outtype f16 --outfile schoolx-8.2b-f16.gguf
python llama.cpp/convert_hf_to_gguf.py ./schoolx-merged-16bit \
    --mmproj --outfile schoolx-8.2b-mmproj.gguf

# 4.4 量化
./llama.cpp/llama-quantize schoolx-8.2b-f16.gguf schoolx-8.2b-Q4_K_M.gguf Q4_K_M
```

## 5. 部署验证

```bash
# Ollama
ollama create schoolx-8.2b -f model/Modelfile
ollama run schoolx-8.2b "新生报到需要带哪些材料？"

# 或 llama.cpp
llama-server -m schoolx-8.2b-Q4_K_M.gguf --mmproj schoolx-8.2b-mmproj.gguf \
             --port 8080 --jinja -c 2048 -ngl 99

# API 自测
python scripts/api_client.py --text "宿舍晚上几点断电？"
```

## 6. 复现检查清单

- [ ] `data/processed/*.jsonl` 条数与 `stats.json` 一致
- [ ] 训练日志中 `loss` 从 ~1.8 降至 ~1.2 以下
- [ ] 合并后 4 个分片齐全，大小分别为 4.65 / 4.58 / 4.58 / 2.52 GB
- [ ] `f16.gguf` ≈ 15.26 GB、`Q4_K_M.gguf` ≈ 4.68 GB、`mmproj.gguf` ≈ 1.08 GB
- [ ] Q4_K_M 在 8GB 显卡上能加载并响应
- [ ] 识图请求能返回与图片内容相关的回答

## 7. 时间与成本估算

| 阶段 | 耗时 | 成本 |
|---|---|---|
| 数据整理（3 校） | 2–4 小时（人工） | — |
| 数据转换 | < 1 分钟 | — |
| NPU 训练（11k 样本） | 1–2 小时 | 约 40–80 元（38–41 元/小时） |
| 合并 + 量化 | 30–60 分钟 | — |
| 总计 | 约半天 | < 100 元 |

## 8. 常见失败点

| 现象 | 原因 | 解决 |
|---|---|---|
| 训练 OOM | batch 太大 / 未开 gradient_checkpointing | 降 batch，开 checkpointing |
| 合并后模型输出乱码 | 合并时基座与 adapter 不匹配 | 确认 `--model` 与训练时一致 |
| GGUF 转出后不能识图 | 漏了 `--mmproj` | 补导 mmproj |
| Ollama 拉取 404 | 仓库私有或名字拼错 | 确认 `15594690433/schoolx-8.2b` |
| 量化后复读 | 学习率过高导致过拟合 | 降 lr 或减 epoch |