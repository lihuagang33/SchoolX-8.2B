#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""merge_adapter_streaming.py — 低内存流式合并 LoRA adapter 到基座。

为什么需要它：
    常规做法（把基座整体加载进内存再 merge）需要约 2×16 GB 内存：
    一份基座 + 一份合并结果。32 GB 机器上极易 OOM 或卡死。
    本脚本按 **分片流式** 处理：
        一次只持有一个基座分片的张量 + 一个输出分片的累积张量，
        峰值内存约为 2 个分片（≈10 GB），处理完即落盘释放。

用法：
    python scripts/merge_adapter_streaming.py \
        --base  E:/SchoolX1/qwen3vl-8b-merged-16bit \
        --adapter E:/SchoolX1/.../checkpoint-836 \
        --output E:/SchoolX1/qwen3vl-8b-merged-final \
        --max-shard-gb 4.5

输出：
    与基座同构的 safetensors 分片 + model.safetensors.index.json +
    config/tokenizer/preprocessor 等配套文件。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ADAPTER_PREFIX = "base_model.model."

# 需要随权重一起复制过去的配套文件
COPY_FILES = (
    "config.json", "generation_config.json", "args.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json",
    "preprocessor_config.json", "video_preprocessor_config.json",
    "chat_template.jinja",
)


def load_adapter(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    """读取 adapter，返回 {基座权重名: (A, B)} 与缩放系数。"""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        sys.exit(f"[ERROR] 缺少 adapter_config.json: {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank = cfg.get("r")
    alpha = cfg.get("lora_alpha") or rank
    scale = float(alpha) / float(rank)
    print(f"[INFO] LoRA r={rank} alpha={alpha} -> scale={scale}")

    weights = adapter_dir / "adapter_model.safetensors"
    if not weights.exists():
        sys.exit(f"[ERROR] 缺少 adapter_model.safetensors: {adapter_dir}")

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    with safe_open(str(weights), framework="pt") as f:
        for key in f.keys():
            base_name = key.replace(ADAPTER_PREFIX, "", 1)
            if ".lora_A" in base_name:
                name = base_name.split(".lora_A")[0] + ".weight"
                a_map[name] = f.get_tensor(key)
            elif ".lora_B" in base_name:
                name = base_name.split(".lora_B")[0] + ".weight"
                b_map[name] = f.get_tensor(key)

    pairs = {n: (a_map[n], b_map[n]) for n in a_map if n in b_map}
    print(f"[INFO] 可合并模块: {len(pairs)}（A={len(a_map)} B={len(b_map)}）")
    return pairs, scale


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True, help="含 adapter_model.safetensors 的目录")
    p.add_argument("--output", required=True)
    p.add_argument("--max-shard-gb", type=float, default=4.5)
    args = p.parse_args()

    base_dir, adapter_dir, out_dir = Path(args.base), Path(args.adapter), Path(args.output)
    index_path = base_dir / "model.safetensors.index.json"
    if not index_path.exists():
        sys.exit(f"[ERROR] 基座缺少 index: {index_path}")

    pairs, scale = load_adapter(adapter_dir)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]

    shards = sorted(set(weight_map.values()))
    print(f"[INFO] 基座 {len(weight_map)} 个张量，{len(shards)} 个分片")

    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(args.max_shard_gb * 1024**3)

    new_map: dict[str, str] = {}
    buffer: dict[str, torch.Tensor] = {}
    buffer_bytes = 0
    shard_idx = 0
    applied = 0
    t0 = time.time()

    def flush() -> None:
        nonlocal buffer, buffer_bytes, shard_idx
        if not buffer:
            return
        shard_idx += 1
        name = f"model-{shard_idx:05d}.safetensors"
        save_file(buffer, str(out_dir / name), metadata={"format": "pt"})
        for k in buffer:
            new_map[k] = name
        print(f"  [shard {shard_idx}] {name}  张量={len(buffer)}  "
              f"{buffer_bytes / 1024**3:.2f} GB  累计 {time.time() - t0:.0f}s", flush=True)
        buffer = {}
        buffer_bytes = 0

    for shard in shards:
        shard_path = base_dir / shard
        with safe_open(str(shard_path), framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key in pairs:
                    a, b = pairs[key]
                    # delta = B @ A * scale，在 fp32 下累加后回写原精度
                    delta = (b.float() @ a.float()) * scale
                    base_f = tensor.float()
                    if delta.shape != base_f.shape:
                        print(f"  [WARN] 形状不匹配，跳过 {key}: {tuple(delta.shape)} vs {tuple(base_f.shape)}")
                    else:
                        tensor = (base_f + delta).to(tensor.dtype)
                        applied += 1
                buffer[key] = tensor.contiguous()
                buffer_bytes += tensor.numel() * tensor.element_size()
                if buffer_bytes >= max_bytes:
                    flush()
    flush()

    index_out = {"metadata": {"total_size": sum(
        t.numel() * t.element_size() for t in buffer.values()) or None},
        "weight_map": new_map}
    # 用实际文件大小重算 total_size
    total = sum(f.stat().st_size for f in out_dir.glob("model-*.safetensors"))
    index_out["metadata"]["total_size"] = total
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_out, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in COPY_FILES:
        src = base_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)

    print(f"\n[DONE] 应用 LoRA 增量: {applied} 个张量")
    print(f"[DONE] 分片: {shard_idx} 个，合计 {total / 1024**3:.2f} GB")
    print(f"[DONE] 输出: {out_dir}")


if __name__ == "__main__":
    main()
