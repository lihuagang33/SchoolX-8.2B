#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_eval_set.py — 构建「零训练污染」的留出评测集。

背景：
    直接用训练过的学校做评测等于自己考自己。本脚本从候选学校里剔除
    **题目文本出现在训练集中**的样本，只保留真正留出的题目，从而保证
    评测反映的是对新学校/新问法的泛化能力。

流程：
    1. 读取训练集，抽取全部 user 问题，构成指纹集合；
    2. 读取每个学校已转换好的 JSONL（由 scripts/prepare_data.py 产出）；
    3. 逐题比对，丢弃与训练集重复的题目；
    4. 每个学校按固定种子抽样 N 题，输出评测集并打印污染率。

用法：
    python eval/benchmark/build_eval_set.py \
        --processed-dir E:/SchoolX1/_evalset/processed \
        --train-file    E:/SchoolX1/train_dataset_final.jsonl \
        --schools 深圳大学 西安工业大学 \
        --per-school 60 \
        --out eval/benchmark/eval_set.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_questions(path: Path) -> set[str]:
    """抽取 JSONL 中所有 user 问题文本。"""
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        for m in rec.get("messages") or []:
            if m.get("role") == "user" and m.get("content"):
                out.add(m["content"].strip())
                break
    return out


def normalize_school(name: str) -> str:
    """去掉文件名里的模板噪声词。"""
    for token in ("模版", "模板", "问答合集", "新生问答", "问答", "新生", "合集", "文档"):
        name = name.replace(token, "")
    return name.strip()


def load_school(processed_dir: Path, school: str, train_q: set[str]) -> list[dict]:
    """读取某校 JSONL，返回未污染样本。"""
    candidates = [p for p in processed_dir.glob("*.jsonl") if normalize_school(p.stem) == school]
    if not candidates:
        raise SystemExit(f"[ERROR] 在 {processed_dir} 找不到学校 {school} 的 JSONL")

    rows: list[dict] = []
    total = 0
    for path in candidates:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            msgs = rec.get("messages") or []
            if len(msgs) < 3:
                continue
            total += 1
            question = msgs[1]["content"].strip()
            if question in train_q:      # 训练集出现过 -> 丢弃
                continue
            rows.append({
                "school": school,
                "system": f"你是一名专业、热情的{school}迎新智能助手，请依据{school}的真实情况为新生解答疑惑。",
                "question": question,
                "reference": msgs[2]["content"].strip(),
            })
    print(f"  {school}: 共 {total} 题，留出 {len(rows)} 题（污染率 {100 * (total - len(rows)) / max(total, 1):.1f}%）")
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", required=True, help="prepare_data.py 产出的按校 JSONL 目录")
    p.add_argument("--train-file", required=True, help="训练集 JSONL，用于污染比对")
    p.add_argument("--schools", nargs="+", required=True, help="候选学校名（与 JSONL 文件名对应）")
    p.add_argument("--per-school", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="eval/benchmark/eval_set.jsonl")
    args = p.parse_args()

    train_q = load_questions(Path(args.train_file))
    print(f"训练集问题指纹: {len(train_q)}")

    rng = random.Random(args.seed)
    picked: list[dict] = []
    for school in args.schools:
        rows = load_school(Path(args.processed_dir), school, train_q)
        rng.shuffle(rows)
        picked.extend(rows[: args.per_school])

    rng.shuffle(picked)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for i, row in enumerate(picked, 1):
            row["id"] = f"q{i:03d}"
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[DONE] {len(picked)} 题 -> {out}")


if __name__ == "__main__":
    main()
