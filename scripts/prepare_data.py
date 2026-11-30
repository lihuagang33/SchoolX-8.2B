#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_data.py — 将高校迎新问答 docx 转换为 ms-swift 兼容的 messages JSONL。

用法:
    python scripts/prepare_data.py --data-dir data/raw --output data/processed/train.jsonl
    python scripts/prepare_data.py --data-dir data/raw --output data/processed --split-per-school --stats

说明:
    1. 递归扫描目录下所有 .docx（跳过 ~$ 临时文件）；
    2. 从文件名推断学校名，用于生成 system prompt；
    3. 按「问 / 答」标题切分问答对，清洗 Markdown 标记；
    4. 过滤空答案、过短答案与兜底话术；
    5. 按 (system, user) 去重，固定种子打乱；
    6. 输出 messages 三元素 JSONL。

License: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

# 答案中出现即视为无效样本的兜底表述
INVALID_PHRASES = (
    "暂无公开信息",
    "建议咨询辅导员",
    "建议关注学校官网",
    "暂缺",
    "未知",
    "无法提供",
    "抱歉",
    "不清楚",
)

# 文件名中需要剥离的模板词（按长度降序，避免短词先行误删）
NAME_NOISE = (
    "新生问答合集",
    "新生问答",
    "问答模板",
    "问答合集",
    "问答",
    "新生",
    "模板",
    "合集",
    "文档",
)

QUESTION_HEADER = re.compile(
    r"(?:#+\s*|\*\*\s*)*(?:问|Q|问题)\s*[0-9.]*\s*[：:]\s*(?:\*\*)?",
    re.IGNORECASE,
)
ANSWER_HEADER = re.compile(
    r"(?:#+\s*|\*\*\s*)*(?:答|A)\s*[0-9.]*\s*[：:]\s*(?:\*\*)?",
    re.IGNORECASE,
)


def extract_school_name(filename: str) -> str:
    """从文件名中还原学校名称，如 `G1_中山大学_新生问答合集.docx` -> `中山大学`。"""
    name = Path(filename).stem
    name = re.sub(r"^[A-Za-z0-9_]+\s*", "", name)  # 去掉 G1_ / 2702 前缀
    for token in NAME_NOISE:
        name = name.replace(token, "")
    return re.sub(r"[_\-\s]", "", name)


def clean_text(text: str) -> str:
    """去除 Markdown 标题符、加粗星号与多余空白。"""
    text = re.sub(r"^#+\s*", "", text)
    text = text.replace("*", "")
    return re.sub(r"\s+", " ", text).strip()


def is_invalid_answer(answer: str) -> bool:
    """答案过短或命中兜底话术时判定为无效。"""
    if len(answer) < 5:
        return True
    return any(phrase in answer for phrase in INVALID_PHRASES)


def extract_qa(file_path: Path, school: str) -> list[dict]:
    """解析单份 docx，返回 messages 样本列表。"""
    try:
        from docx import Document
    except ImportError:
        sys.exit("[ERROR] 缺少依赖 python-docx，请先执行: pip install python-docx")

    samples: list[dict] = []
    try:
        doc = Document(str(file_path))
        full_text = "\n".join(
            p.text.strip() for p in doc.paragraphs if p.text.strip()
        )
    except Exception as exc:  # 损坏文件不应中断整体流程
        print(f"[WARN] 跳过无法解析的文件 {file_path.name}: {exc}")
        return samples

    if not full_text:
        return samples

    system_prompt = (
        f"你是一名专业、热情的{school}迎新智能助手，"
        f"请依据{school}的真实情况为新生解答疑惑。"
    )

    for chunk in QUESTION_HEADER.split(full_text)[1:]:
        chunk = chunk.strip()
        if not chunk:
            continue

        parts = ANSWER_HEADER.split(chunk, maxsplit=1)
        if len(parts) == 2:
            question, answer = parts
        else:  # 无显式「答：」时退化为「首行=问，其余=答」
            lines = chunk.split("\n", 1)
            if len(lines) != 2:
                continue
            question, answer = lines

        question, answer = clean_text(question), clean_text(answer)
        if not question or is_invalid_answer(answer):
            continue

        samples.append(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
        )
    return samples


def dedupe(samples: list[dict]) -> list[dict]:
    """按 (system, user) 去重，保留首次出现。"""
    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for s in samples:
        fingerprint = (s["messages"][0]["content"], s["messages"][1]["content"])
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(s)
    return unique


def write_jsonl(path: Path, samples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="docx -> messages JSONL")
    parser.add_argument("--data-dir", default="data/raw", help="docx 所在目录（递归）")
    parser.add_argument("--output", default="data/processed/train.jsonl", help="输出 JSONL 路径")
    parser.add_argument("--split-per-school", action="store_true", help="按学校分别输出")
    parser.add_argument("--stats", action="store_true", help="输出统计信息")
    parser.add_argument("--seed", type=int, default=42, help="打乱种子")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        sys.exit(f"[ERROR] 目录不存在: {data_dir}")

    docx_files = sorted(
        p for p in data_dir.rglob("*.docx")
        if not p.name.startswith("~$")
    )
    if not docx_files:
        sys.exit(f"[ERROR] 在 {data_dir} 下未找到 .docx 文件")

    print(f"[INFO] 发现 {len(docx_files)} 份文档，开始处理 ...")

    all_samples: list[dict] = []
    per_school: dict[str, list[dict]] = {}

    for path in docx_files:
        school = extract_school_name(path.name)
        if not school:
            print(f"[WARN] 无法从文件名推断学校名，已跳过: {path.name}")
            continue
        samples = extract_qa(path, school)
        per_school.setdefault(school, []).extend(samples)
        all_samples.extend(samples)
        print(f"  - {path.name:<50} -> {len(samples):>5} 条  ({school})")

    unique = dedupe(all_samples)
    random.Random(args.seed).shuffle(unique)

    output = Path(args.output)
    if args.split_per_school:
        safe = lambda s: re.sub(r"[^\w\u4e00-\u9fa5-]", "_", s)
        for school, samples in per_school.items():
            write_jsonl(output / f"{safe(school)}.jsonl", dedupe(samples))
        print(f"[DONE] 已按学校输出到 {output}/")
    else:
        write_jsonl(output, unique)
        print(f"[DONE] 输出 {len(unique)} 条 -> {output}")

    if args.stats:
        stats = {
            "documents": len(docx_files),
            "raw_pairs": len(all_samples),
            "unique_pairs": len(unique),
            "seed": args.seed,
            "per_school": {k: len(v) for k, v in sorted(per_school.items())},
            "answer_len_avg": round(
                sum(len(s["messages"][2]["content"]) for s in unique) / max(len(unique), 1), 1
            ),
        }
        stats_path = Path(args.output)
        stats_path = (stats_path / "stats.json") if args.split_per_school else stats_path.with_suffix(".stats.json")
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
