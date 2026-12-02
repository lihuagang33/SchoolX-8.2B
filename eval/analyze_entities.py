#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_entities.py — 关键实体命中率（补充指标）。

ROUGE/BLEU 衡量文本重合，天然偏袒长回答；本脚本改为检查参考答案中的
**可核验实体**（电话、门牌号、金额、日期、百分比）是否出现在模型回答中，
更接近「有没有答对事实」。

用法：
    python eval/analyze_entities.py eval/results/base_qwen3vl.json eval/results/schoolx_v1.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# 可核验实体：6 位以上数字串（电话/邮编/门牌）、带单位的金额与比例、日期
PATTERNS = [
    ("phone", re.compile(r"\d{6,}")),
    ("percent", re.compile(r"\d+(?:\.\d+)?%")),
    ("money", re.compile(r"\d+(?:\.\d+)?\s*(?:元|块)")),
    ("date", re.compile(r"\d{1,2}\s*月\s*\d{1,2}\s*日")),
    ("number_unit", re.compile(r"\d+(?:\.\d+)?\s*(?:个|人|栋|层|平|㎡|千米|公里|分钟|小时|天|学分)")),
]


def entities(text: str) -> set[str]:
    """抽取文本中的可核验实体（去空格后统一比较）。"""
    found: set[str] = set()
    for _, pat in PATTERNS:
        for m in pat.findall(text):
            found.add(re.sub(r"\s+", "", m))
    return found


def score(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    results = [r for r in data["results"] if "error" not in r]

    total_ref = total_hit = 0
    per_type: dict[str, list[int]] = {name: [0, 0] for name, _ in PATTERNS}
    covered_items = 0

    for r in results:
        ref_ents = entities(r.get("reference", ""))
        if not ref_ents:
            continue
        ans_norm = re.sub(r"\s+", "", r.get("answer", ""))
        hits = {e for e in ref_ents if e in ans_norm}
        total_ref += len(ref_ents)
        total_hit += len(hits)
        if hits:
            covered_items += 1
        for name, pat in PATTERNS:
            for e in {re.sub(r"\s+", "", m) for m in pat.findall(r.get("reference", ""))}:
                per_type[name][1] += 1
                if e in ans_norm:
                    per_type[name][0] += 1

    n_items = len(results)
    return {
        "model": data["summary"]["model"],
        "n": n_items,
        "entity_recall": round(total_hit / total_ref, 4) if total_ref else 0.0,
        "entity_total": total_ref,
        "entity_hit": total_hit,
        "items_with_any_hit": covered_items,
        "by_type": {k: {"hit": v[0], "total": v[1],
                        "recall": round(v[0] / v[1], 4) if v[1] else 0.0}
                    for k, v in per_type.items() if v[1]},
    }


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("用法: python eval/analyze_entities.py <result1.json> [result2.json ...]")

    reports = [score(Path(p)) for p in sys.argv[1:]]
    for rep in reports:
        print(f"\n{rep['model']}  n={rep['n']}")
        print(f"  实体命中率: {rep['entity_recall']:.4f}  ({rep['entity_hit']}/{rep['entity_total']})")
        print(f"  至少命中一个实体的题目: {rep['items_with_any_hit']}/{rep['n']}")
        for k, v in rep["by_type"].items():
            print(f"    {k:<12} {v['hit']}/{v['total']}  recall={v['recall']:.3f}")

    if len(reports) == 2:
        a, b = reports
        print("\n对比:")
        print(f"  实体命中率 {a['entity_recall']:.4f} -> {b['entity_recall']:.4f} "
              f"({(b['entity_recall'] - a['entity_recall']):+.4f})")


if __name__ == "__main__":
    main()
