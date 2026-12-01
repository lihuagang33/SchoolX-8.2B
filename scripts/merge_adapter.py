#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""merge_adapter.py — 把 LoRA adapter 合并进基座，导出完整权重。

适用：SchoolX-8.2B 系列（Qwen3-VL-8B-Instruct 基座 + LoRA）

用法：
    # 合并 v2 adapter（需要先准备原始基座）
    python scripts/merge_adapter.py \
        --base /path/to/Qwen3-VL-8B-Instruct \
        --adapter adapters/schoolx-8.2b-v2 \
        --output /path/to/schoolx-8.2b-v2-merged

说明：
    1. 基座必须是训练时使用的那一个：Qwen3-VL-8B-Instruct。
       用错基座（例如拿第一轮合并模型当基座）会得到错误的权重。
    2. 默认按 CPU 合并，需要约 32 GB 内存；有 GPU 时加 --device cuda 会快很多。
    3. 合并后目录可直接用于 llama.cpp 转 GGUF（见 docs/03-quantization.md）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def load_base(base_path: str, dtype: str, device: str):
    """按 Qwen3-VL 架构加载基座，失败时回退到 AutoModelForCausalLM。"""
    import torch

    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]

    try:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
    except ImportError:  # 旧版 transformers
        from transformers import AutoModelForCausalLM as ModelCls

    print(f"[INFO] 加载基座: {base_path}  dtype={dtype}  device={device}")
    return ModelCls.from_pretrained(
        base_path,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="合并 LoRA adapter 与基座")
    parser.add_argument("--base", required=True, help="原始基座目录（Qwen3-VL-8B-Instruct）")
    parser.add_argument("--adapter", required=True, help="包含 adapter_config.json 的目录")
    parser.add_argument("--output", required=True, help="合并后输出目录")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
    parser.add_argument("--max-shard-size", default="5GB", help="单分片大小上限")
    parser.add_argument("--dry-run", action="store_true", help="只检查路径，不加载模型")
    args = parser.parse_args()

    base_dir, adapter_dir, out_dir = Path(args.base), Path(args.adapter), Path(args.output)

    if not (base_dir / "config.json").exists():
        sys.exit(f"[ERROR] 基座目录不合法（缺 config.json）: {base_dir}")
    if not (adapter_dir / "adapter_config.json").exists():
        sys.exit(f"[ERROR] adapter 目录不合法（缺 adapter_config.json）: {adapter_dir}")

    import json
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    print(f"[INFO] adapter: r={cfg.get('r')} alpha={cfg.get('lora_alpha')} "
          f"dropout={cfg.get('lora_dropout')} task={cfg.get('task_type')}")
    print(f"[INFO] 训练时记录的基座: {cfg.get('base_model_name_or_path')}")

    if args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        print("[INFO] dry-run 完成，路径检查通过")
        return

    try:
        from peft import PeftModel
    except ImportError:
        sys.exit("[ERROR] 缺少 peft，请执行: pip install peft")

    model = load_base(str(base_dir), args.dtype, args.device)

    print(f"[INFO] 挂载 adapter: {adapter_dir}")
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)

    print("[INFO] 合并权重 ...")
    merged = model.merge_and_unload()

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] 保存到: {out_dir}")
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size=args.max_shard_size)

    # 同步 tokenizer / preprocessor（直接从基座目录复制，避免重新推导）
    import shutil
    for name in (
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
        "preprocessor_config.json", "video_preprocessor_config.json",
        "chat_template.jinja", "generation_config.json",
        "special_tokens_map.json", "added_tokens.json",
    ):
        src = base_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)

    total = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file())
    print(f"[DONE] 合并完成，共 {len(list(out_dir.iterdir()))} 个文件，{total / 1024**3:.2f} GB")
    print("[NEXT] 转 GGUF: docs/03-quantization.md")


if __name__ == "__main__":
    main()
