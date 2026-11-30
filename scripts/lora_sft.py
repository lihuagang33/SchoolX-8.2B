#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lora_sft.py — 使用 ms-swift 进行 LoRA 微调（封装官方 CLI）。

用法:
    # 本地干跑（只打印命令）
    python scripts/lora_sft.py --dry-run

    # 云端实际训练
    python scripts/lora_sft.py \
        --model /mnt/obs_data/Qwen3-VL-8B-Instruct \
        --dataset /home/ma-user/work/train_dataset_final.jsonl \
        --output-dir /mnt/obs_data/ckpt/qwen3vl-8b-lora

超参与 SchoolX-8.2B 正式训练保持一致，改动请同步更新 MODEL_CARD.md。
"""
from __future__ import annotations

import argparse
import glob
import os
import shlex
import shutil
import subprocess
import sys


def build_command(args) -> list[str]:
    """组装 swift sft 命令。"""
    swift_bin = shutil.which("swift")
    base = [swift_bin, "sft"] if swift_bin else [sys.executable, "-m", "swift.cli.sft"]

    cmd = base + [
        "--model", args.model,
        "--tuner_type", "lora",
        "--dataset", args.dataset,
        "--dataset_num_proc", str(args.dataset_num_proc),
        "--output_dir", args.output_dir,
        "--attn_impl", args.attn_impl,
        "--torch_dtype", "float16",
        "--lora_rank", str(args.lora_rank),
        "--lora_alpha", str(args.lora_alpha),
        "--lora_dropout", str(args.lora_dropout),
        "--target_modules", "all-linear",
        "--freeze_vit", "true",
        "--freeze_aligner", "false",
        "--max_length", str(args.max_length),
        "--truncation_strategy", "delete",
        "--per_device_train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(args.grad_accum),
        "--gradient_checkpointing", "true",
        "--learning_rate", str(args.lr),
        "--num_train_epochs", str(args.epochs),
        "--lr_scheduler_type", "cosine",
        "--warmup_ratio", "0.05",
        "--logging_steps", "10",
        "--save_steps", "100",
        "--save_total_limit", "1",
        "--seed", "42",
    ]

    if args.resume:
        checkpoints = sorted(
            glob.glob(os.path.join(args.output_dir, "**", "checkpoint-*"), recursive=True),
            key=lambda p: int(p.rsplit("-", 1)[-1]) if p.rsplit("-", 1)[-1].isdigit() else 0,
        )
        if checkpoints:
            print(f"[INFO] 从断点续训: {checkpoints[-1]}")
            cmd += ["--resume_from_checkpoint", checkpoints[-1]]
    return cmd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/mnt/obs_data/Qwen3-VL-8B-Instruct")
    p.add_argument("--dataset", default="/home/ma-user/work/train_dataset_final.jsonl")
    p.add_argument("--output-dir", default="/mnt/obs_data/ckpt/qwen3vl-8b-lora")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--dataset-num-proc", type=int, default=8)
    p.add_argument("--attn-impl", default="flash_attn")
    p.add_argument("--resume", action="store_true", help="自动从最新 checkpoint 续训")
    p.add_argument("--dry-run", action="store_true", help="只打印命令")
    args = p.parse_args()

    # 防止系统盘写满
    os.environ.setdefault("TMPDIR", "/mnt/obs_data/tmp")
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    print(f"[INFO] TMPDIR = {os.environ['TMPDIR']}")

    cmd = build_command(args)
    print("[CMD]", " ".join(shlex.quote(c) for c in cmd))

    if args.dry_run:
        print("[INFO] dry-run 模式，未实际执行")
        return

    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()