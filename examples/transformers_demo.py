#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""使用 Transformers 直接加载 16-bit 合并权重进行推理。

前置：已从 Release 下载 9 个分卷并用 tools/reassemble.* 重组。
用法：
    python examples/transformers_demo.py --model ./qwen3vl-8b-merged-16bit \
        --text "新生报到需要带哪些材料？"
    python examples/transformers_demo.py --model ./qwen3vl-8b-merged-16bit \
        --text "这张图里是什么？" --image ./campus.jpg
"""
from __future__ import annotations

import argparse

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

DEFAULT_SYSTEM = "你是一名专业、热情的校园迎新智能助手，请用简体中文回答。"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="合并后权重目录")
    p.add_argument("--text", required=True)
    p.add_argument("--image", help="可选图片路径")
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.3)
    args = p.parse_args()

    print(f"[INFO] 加载模型: {args.model}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(args.model)

    user_content = [{"type": "text", "text": args.text}]
    images = None
    if args.image:
        user_content.append({"type": "image", "image": Image.open(args.image).convert("RGB")})

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": user_content if args.image else args.text},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=args.temperature > 0,
        )

    answer = processor.batch_decode(
        output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]
    print("-" * 62)
    print(answer.strip())
    print("-" * 62)


if __name__ == "__main__":
    main()