#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通过 Ollama 原生 API 进行多轮对话。

前置：ollama serve 已运行，且已 pull 15594690433/schoolx-8.2b
用法：python examples/ollama_chat.py
"""
from __future__ import annotations

import json
import os
import sys

import requests

BASE = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.getenv("SCHOOLX_MODEL", "15594690433/schoolx-8.2b")


def chat(history: list[dict], stream: bool = True) -> str:
    """发送对话并返回完整回复文本。"""
    resp = requests.post(
        f"{BASE}/api/chat",
        json={"model": MODEL, "messages": history, "stream": stream},
        stream=stream,
        timeout=300,
    )
    resp.raise_for_status()

    if not stream:
        return resp.json()["message"]["content"]

    chunks: list[str] = []
    for line in resp.iter_lines():
        if not line:
            continue
        obj = json.loads(line)
        piece = obj.get("message", {}).get("content", "")
        if piece:
            print(piece, end="", flush=True)
            chunks.append(piece)
        if obj.get("done"):
            break
    print()
    return "".join(chunks)


def main() -> None:
    print(f"[INFO] {BASE}  model={MODEL}")
    print("输入 /bye 退出\n")

    history = [
        {
            "role": "system",
            "content": "你是一名专业、热情的校园迎新智能助手，请用简体中文回答。",
        }
    ]
    while True:
        try:
            text = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text in {"/bye", "/exit", "/quit"}:
            break
        history.append({"role": "user", "content": text})
        print("AI > ", end="", flush=True)
        answer = chat(history)
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    sys.exit(main())