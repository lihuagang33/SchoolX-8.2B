#!/usr/bin/env python3
"""
preprocess_public.py — PDF 问卷 → SFT ChatML JSON
(简化版，仅处理我们数据格式；完整原始版见 preprocess_pdfs.py)

Input:  目录下 1992 份 PDF，每份含 ~25 个固定问题 + N 条匿名回答
Output: sft_train_data.json + sft_test_data.json + sft_examples.json

用法:
    python preprocess_public.py \
        --input_dir ./data/pdfs \
        --output_dir ./output \
        --test_split 0.1
"""
import argparse, json, os, glob, random, re
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    print(" 需要 PyMuPDF: pip install pymupdf")
    exit(1)

def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text

def parse_pdf_to_qa(text, pdf_name):
    """把一个 PDF 的内容拆成问题+多回答。"""
    # 简化逻辑: 匹配 "Q数字" 或 "关于..." 开头的问题
    qa_pairs = []

    # 尝试识别问题和回答块
    # 我们实际的数据格式是每个 PDF 里固定问题 + 每个问题下 A数字: 回答
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    current_q = None
    current_answers = []

    for line in lines:
        # 跳过文件名/页眉页脚
        if line.startswith(("关于", "问卷", "请填写", "----", "====")):
            continue
        # 问题开头 (数字. 或 Q: 或 直接是问句)
        if re.match(r"^[\d一二三四五六七八九十]+[.、:)]", line) or line.endswith("？") or line.endswith("?"):
            if current_q and current_answers:
                qa_pairs.append((current_q, current_answers[:15]))
            current_q = re.sub(r"^[\d一二三四五六七八九十]+[.、:)]\s*", "", line)
            current_answers = []
        elif re.match(r"^[Aa]\d*[:：.]?", line) and current_q:
            ans = re.sub(r"^[Aa]\d*[:：.]?\s*", "", line)
            if ans and len(ans) > 2:
                current_answers.append(ans)

    if current_q and current_answers:
        qa_pairs.append((current_q, current_answers[:15]))

    return qa_pairs

def build_sft_sample(university, question, answers):
    """把 QA 拼成 ChatML 格式。"""
    merged = " / ".join(answers[:8])  # 合并多条回答
    return {
        "messages": [
            {"role": "system", "content": f"你是关于{university}大学生活的问答助手。请基于学生真实反馈回答问题。"},
            {"role": "user",   "content": f"关于{university}，{question}？"},
            {"role": "assistant", "content": merged},
        ]
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True, help="PDF 所在目录")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--test_split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    pdfs = sorted(glob.glob(os.path.join(args.input_dir, "*.pdf")))
    print(f" 发现 {len(pdfs)} 份 PDF")

    samples = []
    for pdf in pdfs:
        name = Path(pdf).stem
        # 从文件名提取大学名 (如 "西安交大学生问卷" → "西安交通大学")
        university = name.replace("问卷", "").replace("学生", "").replace("调查", "")
        text = extract_text(pdf)
        qas = parse_pdf_to_qa(text, name)
        for q, ans in qas:
            if ans and len(ans) >= 2:
                samples.append(build_sft_sample(university, q, ans))

    print(f" 提取 {len(samples)} 条 SFT 样本")

    random.shuffle(samples)
    split = int(len(samples) * (1 - args.test_split))
    train = samples[:split]
    test = samples[split:]
    examples = random.sample(train, min(100, len(train)))

    json.dump(train,   open(os.path.join(args.output_dir, "sft_train_data.json"),  "w"), ensure_ascii=False, indent=2)
    json.dump(test,    open(os.path.join(args.output_dir, "sft_test_data.json"),   "w"), ensure_ascii=False, indent=2)
    json.dump(examples,open(os.path.join(args.output_dir, "sft_examples.json"),   "w"), ensure_ascii=False, indent=2)

    print(f" 输出:")
    print(f"   sft_train_data.json: {len(train)}")
    print(f"   sft_test_data.json:  {len(test)}")
    print(f"   sft_examples.json:   {len(examples)}")

if __name__ == "__main__":
    main()
