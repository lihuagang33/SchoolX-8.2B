#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""merge_lora.py — 将 LoRA adapter 合并进基座，导出 16-bit 全量权重。

用法:
    python scripts/merge_lora.py --adapters /path/checkpoint-1433 --output /path/merged-16bit
"""
from __future__ import annotations

import argparse
import glob
import os
import shlex
import shutil
import subprocess
import sys


def latest_checkpoint(output_dir: str) -> str | None:
    """返回 output_dir 下编号最大的 checkpoint 目录。"""
    ckpts = sorted(
        glob.glob(os.path.join(output_dir, "**", "checkpoint-*"), recursive=True),
        key=lambda p: int(p.rsplit("-", 1)[-1]) if p.rsplit("-", 1)[-1].isdigit() else 0,
    )
    return ckpts[-1] if ckpts else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapters", required=True, help="adapter 或 checkpoint 目录")
    p.add_argument("--output", required=True, help="合并后输出目录")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    adapters = args.adapters
    if not os.path.isdir(adapters):
        sys.exit(f"[ERROR] adapter 目录不存在: {adapters}")

    # 若传入的是训练输出根目录，自动取最新 checkpoint
    if not os.path.basename(adapters.rstrip("/\\")).startswith("checkpoint-"):
        ckpt = latest_checkpoint(adapters)
        if not ckpt:
            sys.exit(f"[ERROR] 在 {adapters} 下未找到 checkpoint-*")
        print(f"[INFO] 自动选用最新 checkpoint: {ckpt}")
        adapters = ckpt

    swift_bin = shutil.which("swift")
    base = [swift_bin] if swift_bin else [sys.executable, "-m", "swift.cli"]
    cmd = base + [
        "export",
        "--adapters", adapters,
        "--merge_lora", "true",
        "--output_dir", args.output,
    ]

    print("[CMD]", " ".join(shlex.quote(c) for c in cmd))
    if args.dry_run:
        return
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()