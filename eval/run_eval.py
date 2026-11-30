#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量推理评测集，输出逐题结果与汇总。

用法：
    python eval/run_eval.py --eval-set eval/eval_set.jsonl \
        --out eval/results/ollama_q4_k_m.json --model 15594690433/schoolx-8.2b
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import requests


def ask(base: str, model: str, question: str, timeout: int = 300) -> tuple[str, float]:
    """调用 Ollama /api/chat，返回 (回答, 耗时秒)。"""
    start = time.time()
    resp = requests.post(
        f"{base}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": "你是一名专业、热情的校园迎新智能助手，请用简体中文回答。"},
                {"role": "user", "content": question},
            ],
            "stream": False,
            "options": {"temperature": 0.3},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"], time.time() - start


def keyword_recall(answer: str, reference: str) -> float:
    """简易指标：参考答中的关键词有多少出现在模型回答里。"""
    if not reference:
        return float("nan")
    # 以中文标点切分参考答，取长度>=2 的片段作为"关键词"
    import re
    tokens = [t for t in re.split(r"[，。；：、！？\s]+", reference) if len(t) >= 4]
    if not tokens:
        return float("nan")
    hit = sum(1 for t in tokens if t in answer)
    return hit / len(tokens)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-set", default="eval/eval_set.jsonl")
    p.add_argument("--out", default="eval/results/ollama.json")
    p.add_argument("--base", default="http://127.0.0.1:11434")
    p.add_argument("--model", default="15594690433/schoolx-8.2b")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    cases = [json.loads(l) for l in Path(args.eval_set).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        cases = cases[: args.limit]

    results = []
    for i, c in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {c['question'][:40]} ...", flush=True)
        try:
            answer, elapsed = ask(args.base, args.model, c["question"])
            rec = {**c, "answer": answer, "latency_s": round(elapsed, 2)}
            if not c.get("is_edge"):
                rec["keyword_recall"] = round(keyword_recall(answer, c.get("reference", "")), 3)
        except Exception as exc:  # noqa: BLE001
            rec = {**c, "answer": "", "error": str(exc)}
        results.append(rec)

    metrics = {
        "model": args.model,
        "total": len(results),
        "errors": sum(1 for r in results if r.get("error")),
        "latency_avg_s": round(statistics.mean(r["latency_s"] for r in results if "latency_s" in r), 2),
        "latency_p90_s": round(
            statistics.quantiles([r["latency_s"] for r in results if "latency_s" in r], n=10)[-1], 2
        ) if len(results) >= 10 else None,
        "keyword_recall_avg": round(
            statistics.mean(
                r["keyword_recall"] for r in results
                if isinstance(r.get("keyword_recall"), float) and r["keyword_recall"] == r["keyword_recall"]
            ), 3
        ) if any(isinstance(r.get("keyword_recall"), float) and r["keyword_recall"] == r["keyword_recall"] for r in results) else None,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"metrics": metrics, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n[DONE] " + json.dumps(metrics, ensure_ascii=False))
    print(f"[DONE] 结果: {out}")


if __name__ == "__main__":
    main()