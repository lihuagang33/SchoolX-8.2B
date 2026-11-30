#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""env_check.py — 训练/推理环境自检。

用法:
    python scripts/env_check.py            # 本地推理环境
    python scripts/env_check.py --train    # 云端训练环境（含 NPU / ms-swift 检查）

退出码: 0 全部通过；1 存在阻断性问题。
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
issues: list[str] = []


def check(name: str, fn) -> None:
    """执行单项检查并打印结果。"""
    try:
        ok, detail = fn()
    except Exception as exc:  # noqa: BLE001
        ok, detail = False, str(exc)
    tag = OK if ok else FAIL
    print(f"{tag} {name:<28} {detail}")
    if not ok:
        issues.append(name)


def python_version() -> tuple[bool, str]:
    v = sys.version_info
    return v >= (3, 10), f"{v.major}.{v.minor}.{v.micro}"


def module_version(mod: str) -> tuple[bool, str]:
    def _inner():
        m = __import__(mod)
        return True, getattr(m, "__version__", "installed")
    return _inner


def disk_space(path: str = ".") -> tuple[bool, str]:
    total, used, free = shutil.disk_usage(path)
    free_gb = free / 1024**3
    return free_gb > 20, f"free {free_gb:.1f} GB"


def has_command(cmd: str) -> tuple[bool, str]:
    path = shutil.which(cmd)
    return bool(path), path or "not found"


def npu_info() -> tuple[bool, str]:
    if not shutil.which("npu-smi"):
        return False, "npu-smi not found (非昇腾环境可忽略)"
    out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=30)
    lines = [l for l in out.stdout.splitlines() if "910" in l or "NPU" in l]
    return bool(lines), (lines[0].strip()[:80] if lines else "no NPU device")


def env_vars_train() -> tuple[bool, str]:
    import os
    missing = [k for k in ("ASCEND_RT_VISIBLE_DEVICES",) if not os.getenv(k)]
    return not missing, "ASCEND_RT_VISIBLE_DEVICES=" + os.getenv("ASCEND_RT_VISIBLE_DEVICES", "unset")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="检查训练环境")
    args = parser.parse_args()

    print("=" * 62)
    print("SchoolX-8.2B 环境自检")
    print("=" * 62)

    check("Python >= 3.10", python_version)
    check("磁盘剩余空间", disk_space)
    check("python-docx", module_version("docx"))
    check("torch", module_version("torch"))
    check("transformers", module_version("transformers"))
    check("ollama", has_command("ollama"))
    check("llama-server", has_command("llama-server"))

    if args.train:
        print("-" * 62)
        check("npu-smi", npu_info)
        check("ascend 环境变量", env_vars_train)
        check("ms-swift", module_version("swift"))
        check("torch_npu", module_version("torch_npu"))
        check("flash_attn", module_version("flash_attn"))

    print("-" * 62)
    if issues:
        print(f"{FAIL} {len(issues)} 项未通过: {', '.join(issues)}")
        sys.exit(1)
    print(f"{OK} 全部检查通过")


if __name__ == "__main__":
    main()