# 02 · 昇腾 NPU 上的 LoRA 训练

> 本文档记录 SchoolX-8.2B 的完整训练配置与踩坑点。所有超参取自训练结束后自动保存的 `args.json`。

## 1. 环境要求

| 组件 | 版本 |
|---|---|
| 硬件 | 华为 ModelArts Ascend-snt9b1（Ascend 910B）×1 |
| 镜像 | `pytorch_2.7.1-cann_8.5.2` |
| Python | 3.12 |
| ms-swift | 4.7.0.dev0 |
| CANN | 8.5.2 |
| 外部存储 | `/mnt/obs_data`（系统盘仅约 5GB，必须重定向） |

## 2. 目录规划

```bash
/home/ma-user/work/            # 持久化工作区
├── train_dataset_final.jsonl  # 训练数据
└── data/                      # 解压后的原始文档

/mnt/obs_data/                 # 外部存储（大文件都放这里）
├── Qwen3-VL-8B-Instruct/      # 基座
├── ckpt/qwen3vl-8b-lora/      # LoRA 输出
├── qwen3vl-8b-merged-16bit/   # 合并后 16-bit 权重
└── tmp/                       # TMPDIR
```

## 3. 环境自检

```bash
bash scripts/env_check.sh   # 或 python scripts/env_check.py
```

检查项：

- `npu-smi info` 能否识别 NPU；
- CANN 环境变量是否 source；
- 磁盘剩余空间（系统盘 < 5GB 会训练失败）；
- torch_npu 版本与 CANN 匹配；
- ms-swift 是否可导入。

## 4. 训练命令

```bash
python -m swift.cli.sft \
    --model /mnt/obs_data/Qwen3-VL-8B-Instruct \
    --tuner_type lora \
    --dataset /home/ma-user/work/train_dataset_final.jsonl \
    --dataset_num_proc 8 \
    --output_dir /mnt/obs_data/ckpt/qwen3vl-8b-lora \
    --attn_impl flash_attn \
    --torch_dtype float16 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --max_length 1024 \
    --truncation_strategy delete \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --gradient_checkpointing true \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --logging_steps 10 \
    --save_steps 100 \
    --save_total_limit 1 \
    --seed 42
```

## 5. 关键取舍

### 5.1 为什么 `max_length=1024` 而不是 2048

- 校园问答的**答案平均 101 字**，加上 system prompt 后绝大多数样本 < 500 tokens；
- 2048 会让显存占用上升约 40%，单卡 batch 被迫降到 1，训练时间翻倍；
- `truncation_strategy=delete` 而非 `truncate`：宁可丢弃超长样本，也不训练半句话。

### 5.2 为什么冻结 ViT

- 校园任务 95% 是文本问答；
- ViT 参数量约 0.5B，冻结后可节省约 8GB 显存；
- 代价：图像理解能力退化为基座水平（已在模型卡中声明）。

### 5.3 为什么 1 epoch

- 11,466 条样本，batch 8，单 epoch 约 1,433 步；
- 实测第 1 个 epoch 末 loss 已趋稳，第 2 个 epoch 开始出现复读与过拟合；
- 若扩展数据集至 10 万条以上，建议改为 2–3 epoch。

## 6. 训练过程监控

训练日志关键行：

```
[INFO:swift] output_dir: /mnt/obs_data/ckpt/qwen3vl-8b-lora/v3-20261127-151756
[INFO:swift] Setting args.lazy_tokenize: True
{'loss': 1.82, 'learning_rate': 9.5e-05, 'epoch': 0.1}
{'loss': 1.47, 'learning_rate': 8.1e-05, 'epoch': 0.3}
...
```

| 现象 | 原因 | 处理 |
|---|---|---|
| loss 长时间不降 | 学习率过低或数据格式错 | 检查 JSONL 是否含 `messages` 字段 |
| loss 突然 NaN | fp16 溢出 | 降低学习率或改 bf16（视 CANN 支持） |
| 训练中断后无法续训 | 未保存 checkpoint | `--save_steps 100` + 自动检测最新 checkpoint |
| 系统盘写满 | 未重定向 TMPDIR | export TMPDIR=/mnt/obs_data/tmp |

## 7. 版本管理

ms-swift 会在 `output_dir` 下自动创建版本子目录：

```
ckpt/qwen3vl-8b-lora/
├── v1-20261127-101530/
├── v2-20261127-151114/
└── v3-20261127-151756/   ← 本模型
```

> 本模型的 `args.json` 位于合并后权重目录，可据此复核全部超参。