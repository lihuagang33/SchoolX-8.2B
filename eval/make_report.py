#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_report.py — 由两份评测结果生成对比表与柱状图。

用法：
    python eval/make_report.py \
        --base eval/results/base.json \
        --ours eval/results/schoolx_v1.json \
        --png docs/assets/benchmark-comparison.png \
        --md docs/benchmark-results.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = [("rouge_l", "ROUGE-L"), ("bleu4", "BLEU-4"), ("token_f1", "Token-F1")]


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["summary"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--ours", required=True)
    p.add_argument("--png", default="docs/assets/benchmark-comparison.png")
    p.add_argument("--md", default="docs/benchmark-results.md")
    args = p.parse_args()

    base, ours = load(args.base), load(args.ours)
    n = min(base["n"], ours["n"])

    rows = []
    for key, label in METRICS:
        b, o = base[key], ours[key]
        delta = o - b
        rel = (delta / b * 100) if b else 0.0
        rows.append((label, b, o, delta, rel))

    # ---- Markdown ----
    lines = [
        "| 指标 | 基座 Qwen3-VL-8B | SchoolX-8.2B | 差值 | 相对提升 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, b, o, delta, rel in rows:
        lines.append(f"| {label} | {b:.4f} | {o:.4f} | {delta:+.4f} | {rel:+.1f}% |")
    lines.append(f"| 延迟（秒/题） | {base['latency_avg_s']:.2f} | {ours['latency_avg_s']:.2f} | "
                 f"{ours['latency_avg_s'] - base['latency_avg_s']:+.2f} | — |")

    table = "\n".join(lines)

    school_lines = ["| 学校 | 题数 | 指标 | 基座 | SchoolX | 差值 |", "|---|---:|---|---:|---:|---:|"]
    for school in sorted(set(base.get("by_school", {})) & set(ours.get("by_school", {}))):
        for key, label in METRICS:
            b = base["by_school"][school][key]
            o = ours["by_school"][school][key]
            school_lines.append(f"| {school} | {base['by_school'][school]['n']} | {label} | "
                                f"{b:.4f} | {o:.4f} | {o - b:+.4f} |")
    school_table = "\n".join(school_lines)

    md = f"""# 基准评测结果

评测集：{n} 题，来自 **训练时未见过的两所学校**（深圳大学、西安工业大学），
题目文本与训练集零重合（已逐题比对校验）。

两模型使用完全相同的 prompt、temperature=0.3、num_predict=256，仅模型不同。

## 总体

{table}

## 分校

{school_table}

## 复现

```bash
python eval/run_benchmark.py --model qwen3-vl:8b --out eval/results/base.json
python eval/run_benchmark.py --model 15594690433/schoolx-8.2b --out eval/results/schoolx_v1.json
python eval/make_report.py --base eval/results/base.json --ours eval/results/schoolx_v1.json
```
"""
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text(md, encoding="utf-8")
    print("[MD]", args.md)
    print(table)

    # ---- 图表 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        labels = [r[0] for r in rows]
        bvals = [r[1] * 100 for r in rows]
        ovals = [r[2] * 100 for r in rows]
        x = np.arange(len(labels))
        width = 0.34

        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
        b1 = ax.bar(x - width / 2, bvals, width, label="基座 Qwen3-VL-8B", color="#8fb3d9")
        b2 = ax.bar(x + width / 2, ovals, width, label="SchoolX-8.2B", color="#e8836f")
        for bars in (b1, b2):
            for bar in bars:
                ax.annotate(f"{bar.get_height():.1f}",
                            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("分数（%）")
        ax.set_title(f"基座 vs SchoolX-8.2B（{n} 题，未见过的学校）", fontsize=12, pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend(frameon=False, ncol=2, loc="upper left")
        ax.set_ylim(0, max(bvals + ovals) * 1.22)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()

        Path(args.png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png)
        print("[PNG]", args.png)
    except Exception as exc:  # noqa: BLE001
        print("[WARN] 图表生成失败:", exc)


if __name__ == "__main__":
    main()
