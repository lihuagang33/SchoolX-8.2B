#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_benchmark.py — 在留出集上评测 Ollama 模型，输出 ROUGE-L / BLEU-4 / Token-F1。

设计要点：
    1. 评测集为「训练时未出现过的学校」的问答，题目与 v1 训练集零重合（已校验）；
    2. 中文按**字符级**计算，避免分词器差异带来的不可比；
    3. 同一套 prompt、同一 temperature，仅模型不同；
    4. 输出逐题结果与聚合指标，便于复算与人工抽检。

用法：
    python eval/run_benchmark.py --model qwen3-vl:8b  --out eval/results/base.json
    python eval/run_benchmark.py --model 15594690433/schoolx-8.2b --out eval/results/schoolx.json
    python eval/run_benchmark.py --compare eval/results/base.json eval/results/schoolx.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import requests

DEFAULT_BASE = "http://127.0.0.1:11434"
DEFAULT_SET = "eval/benchmark/eval_set.jsonl"


# ---------------------------------------------------------------- 指标实现
def lcs_len(a: str, b: str) -> int:
    """最长公共子序列长度（字符级）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L：基于 LCS 的 F 值。"""
    if not pred or not ref:
        return 0.0
    lcs = lcs_len(pred, ref)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(pred), lcs / len(ref)
    return 2 * p * r / (p + r)


def ngram_counts(text: str, n: int) -> Counter:
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def bleu_n(pred: str, ref: str, n: int) -> float:
    """字符级 BLEU-n（含 brevity penalty）。"""
    if len(pred) < n or len(ref) < n:
        return 0.0
    pc, rc = ngram_counts(pred, n), ngram_counts(ref, n)
    overlap = sum(min(c, rc[g]) for g, c in pc.items())
    if overlap == 0:
        return 0.0
    precision = overlap / (len(pred) - n + 1)
    bp = 1.0 if len(pred) >= len(ref) else pow(2.718281828, 1 - len(ref) / max(len(pred), 1))
    return bp * precision


def bleu4(pred: str, ref: str) -> float:
    """BLEU-4：四个阶的几何平均（含 BP）。"""
    if not pred or not ref:
        return 0.0
    ps = [bleu_n(pred, ref, n) for n in (1, 2, 3, 4)]
    if 0.0 in ps:
        return 0.0
    import math
    return math.exp(sum(math.log(p) for p in ps) / 4)


def token_f1(pred: str, ref: str, n: int = 2) -> float:
    """字符 n-gram 的 token 级 F1。"""
    if not pred or not ref:
        return 0.0
    pc, rc = ngram_counts(pred, n), ngram_counts(ref, n)
    overlap = sum(min(c, rc[g]) for g, c in pc.items())
    if overlap == 0:
        return 0.0
    precision = overlap / max(sum(pc.values()), 1)
    recall = overlap / max(sum(rc.values()), 1)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- 推理
def ask(base: str, model: str, system: str, question: str, timeout: int = 600,
        num_ctx: int = 0, num_predict: int = 256, temperature: float = 0.3) -> tuple[str, float]:
    options = {"temperature": temperature, "num_predict": num_predict}
    if num_ctx:
        options["num_ctx"] = num_ctx
    start = time.time()
    resp = requests.post(
        f"{base}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            "stream": False,
            "options": options,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip(), time.time() - start


# ---------------------------------------------------------------- 主流程
def run(args) -> None:
    items = [json.loads(l) for l in Path(args.eval_set).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        items = items[: args.limit]

    results = []
    for i, it in enumerate(items, 1):
        try:
            answer, elapsed = ask(args.base, args.model, it["system"], it["question"],
                                  num_ctx=args.num_ctx, num_predict=args.num_predict,
                                  temperature=args.temperature)
            ref = it["reference"]
            results.append({
                **it,
                "answer": answer,
                "latency_s": round(elapsed, 2),
                "rouge_l": round(rouge_l(answer, ref), 4),
                "bleu4": round(bleu4(answer, ref), 4),
                "token_f1": round(token_f1(answer, ref), 4),
                "len_ratio": round(len(answer) / max(len(ref), 1), 3),
            })
        except Exception as exc:  # noqa: BLE001
            results.append({**it, "answer": "", "error": str(exc)})
        if i % 10 == 0 or i == len(items):
            print(f"  [{i}/{len(items)}] {it['school']} {it['question'][:24]}...", flush=True)

    ok = [r for r in results if "error" not in r]
    def mean(key: str) -> float:
        return round(statistics.mean(r[key] for r in ok), 4) if ok else 0.0

    by_school: dict[str, dict] = {}
    for school in sorted({r["school"] for r in ok}):
        sub = [r for r in ok if r["school"] == school]
        by_school[school] = {
            "n": len(sub),
            "rouge_l": round(statistics.mean(r["rouge_l"] for r in sub), 4),
            "bleu4": round(statistics.mean(r["bleu4"] for r in sub), 4),
            "token_f1": round(statistics.mean(r["token_f1"] for r in sub), 4),
            "latency_s": round(statistics.mean(r["latency_s"] for r in sub), 2),
        }

    summary = {
        "model": args.model,
        "n": len(ok),
        "errors": len(results) - len(ok),
        "rouge_l": mean("rouge_l"),
        "bleu4": mean("bleu4"),
        "token_f1": mean("token_f1"),
        "latency_avg_s": mean("latency_s"),
        "len_ratio": mean("len_ratio"),
        "by_school": by_school,
        "config": {"temperature": args.temperature, "num_ctx": args.num_ctx,
                   "num_predict": args.num_predict, "eval_set": args.eval_set},
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("\n[DONE]", json.dumps(summary, ensure_ascii=False, indent=1))
    print("[FILE]", out)


def compare(path_a: str, path_b: str) -> None:
    a = json.loads(Path(path_a).read_text(encoding="utf-8"))["summary"]
    b = json.loads(Path(path_b).read_text(encoding="utf-8"))["summary"]
    print(f"{'指标':<14}{a['model']:<28}{b['model']:<28}{'差值':>10}")
    print("-" * 82)
    for key, label in (("rouge_l", "ROUGE-L"), ("bleu4", "BLEU-4"), ("token_f1", "Token-F1"), ("latency_avg_s", "延迟(s)")):
        va, vb = a[key], b[key]
        diff = vb - va
        tag = f"{diff:+.4f}" if isinstance(diff, float) else str(diff)
        print(f"{label:<14}{va:<28}{vb:<28}{tag:>10}")
    print("\n按学校：")
    for school in a.get("by_school", {}):
        if school in b.get("by_school", {}):
            ba, bb = a["by_school"][school], b["by_school"][school]
            print(f"  {school}: ROUGE-L {ba['rouge_l']} -> {bb['rouge_l']}  "
                  f"BLEU-4 {ba['bleu4']} -> {bb['bleu4']}  F1 {ba['token_f1']} -> {bb['token_f1']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--base", default=DEFAULT_BASE)
    p.add_argument("--eval-set", default=DEFAULT_SET)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--num-ctx", type=int, default=2048, help="上下文长度，两个模型必须一致")
    p.add_argument("--num-predict", type=int, default=256, help="最大生成 token 数，两个模型必须一致")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = p.parse_args()

    if args.compare:
        compare(*args.compare)
        return
    if not args.model or not args.out:
        sys.exit("需要 --model 与 --out，或使用 --compare A B")
    run(args)


if __name__ == "__main__":
    main()
