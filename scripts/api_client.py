#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""api_client.py — 调用本地 OpenAI 兼容服务（Ollama / llama-server / vLLM）。

用法:
    python scripts/api_client.py --text "新生报到需要带哪些材料？"
    python scripts/api_client.py --text "描述这张图" --image ./campus.jpg
    python scripts/api_client.py --text "你好" --base-url http://127.0.0.1:11434/v1
"""
from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path


def encode_image(path: str) -> str:
    """将本地图片编码为 data-URI。"""
    data = Path(path).read_bytes()
    suffix = Path(path).suffix.lower().lstrip(".") or "png"
    mime = {"jpg": "jpeg"}.get(suffix, suffix)
    return f"data:image/{mime};base64,{base64.b64encode(data).decode()}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True, help="用户问题")
    p.add_argument("--image", help="可选，图片路径")
    p.add_argument("--system", default="你是一名专业、热情的校园迎新智能助手。")
    p.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"))
    p.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "ollama"))
    p.add_argument("--model", default=os.getenv("SCHOOLX_MODEL", "15594690433/schoolx-8.2b"))
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max-tokens", type=int, default=512)
    args = p.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("[ERROR] 缺少 openai 依赖，请执行: pip install openai")

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    content: str | list = args.text
    if args.image:
        content = [
            {"type": "text", "text": args.text},
            {"type": "image_url", "image_url": {"url": encode_image(args.image)}},
        ]

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": content},
    ]

    print(f"[INFO] {args.base_url}  model={args.model}")
    resp = client.chat.completions.create(
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    print("-" * 62)
    print(resp.choices[0].message.content)
    print("-" * 62)
    if resp.usage:
        print(f"tokens: prompt={resp.usage.prompt_tokens} completion={resp.usage.completion_tokens}")


if __name__ == "__main__":
    main()