# SchoolX-8.2B-v2 LoRA Adapter

第二轮微调的 LoRA 适配器权重。**这是增量权重，不是完整模型**，必须与原始基座合并后才能使用。

## 发布状态

| 产物 | 状态 |
|---|---|
| adapter 权重（85.5 MB） | 已发布：[Release v2.0.0](https://github.com/lihuagang33/SchoolX-8.2B/releases/tag/v2.0.0) |
| Q4_K_M GGUF | 已发布：`ollama run 15594690433/schoolx-8.2b-v2` |
| 16-bit 合并权重（16.34 GB） | **不随仓库分发**，用 `scripts/merge_adapter_streaming.py` 本地生成（实测 18 分钟） |

## 内容

| 文件 | 说明 | 位置 |
|---|---|---|
| `adapter_model.safetensors` | 85.5 MB，LoRA 增量权重 | [Release v2.0.0](https://github.com/lihuagang33/SchoolX-8.2B/releases/tag/v2.0.0)（不入 git） |
| `adapter_config.json` | LoRA 结构（r=8, α=32, dropout=0.05, all-linear） | 本目录 |
| `args.json` | 训练超参快照（ms-swift / Transformers Trainer 自动生成） | 本目录 |
| `trainer_state.json` | 训练曲线原始记录（loss、lr、grad_norm 逐步） | 本目录 |

> 权重文件 85.5 MB，为保证 clone 轻量，放在 Release 资产中分发。
> 下载后放入本目录即可，SHA256 见 Release 说明。

## 基座

```
Qwen/Qwen3-VL-8B-Instruct
```

注意：训练时基座路径记录为 `/home/ma-user/work/models_16bit/Qwen3-VL-8B-Instruct`，
指的就是**原始 Qwen3-VL-8B-Instruct**，不是第一轮的合并模型。
用错基座合并会得到错误权重。

## 合并

```bash
python scripts/merge_adapter.py \
  --base /path/to/Qwen3-VL-8B-Instruct \
  --adapter adapters/schoolx-8.2b-v2 \
  --output /path/to/schoolx-8.2b-v2-merged
```

CPU 合并需约 32 GB 内存；有 GPU 时加 `--device cuda`。

合并完成后可按下述流程转 GGUF：

```bash
python llama.cpp/convert_hf_to_gguf.py ./schoolx-8.2b-v2-merged \
    --outtype f16 --outfile schoolx-8.2b-v2-f16.gguf
python llama.cpp/convert_hf_to_gguf.py ./schoolx-8.2b-v2-merged \
    --mmproj --outfile schoolx-8.2b-v2-mmproj.gguf
llama-quantize schoolx-8.2b-v2-f16.gguf schoolx-8.2b-v2-Q4_K_M.gguf Q4_K_M
```

## 训练记录

| 项目 | 取值 |
|---|---|
| 训练步数 | 826 |
| 训练数据 | 4528 条（含 591 条回放）+ 验证 208 条 |
| 训练损失 | 2.4540（前 10 步均值）→ 2.0414（后 10 步均值），下降 16.8% |
| Token 准确率 | 0.5013 → 0.5480 |
| 显存占用 | 20.6 GiB |
| 单步耗时 | 5.36 s/it，总计约 74 分钟 |
| 输出目录 | `v6-20261201-095037/checkpoint-836` |

逐步曲线数据见 [`docs/data/training-metrics.json`](../docs/data/training-metrics.json)，
可视化为 [`docs/assets/training-curves.png`](../docs/assets/training-curves.png)。
