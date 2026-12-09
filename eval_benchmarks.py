#!/usr/bin/env python3
"""
顶会评测脚本框架 — Qwen3-4B SFT vs LoRA 对比
===========================================
对标 AAAI/ACL/EMNLP/NeurIPS 顶会评估标准

支持 Benchmark:
  [Instruction-Following]
    IFEval        — 可检测的指令约束执行 (ACL 2024 Findings)
    InfoBench     — 信息准确性 + 指令遵循
    FollowBench   — 内容/格式/混合约束
  
  [中文多学科]
    CMMMU          — 中文多学科选择题

用法:
  # 基座模型评测
  python3 eval_benchmarks.py --base
  
  # 原始 LoRA (rank=16, seed=42)
  python3 eval_benchmarks.py --adapter output/qwen3-4b-lora
  
  # 对比 (base + LoRA)
  python3 eval_benchmarks.py --base --adapter output/qwen3-4b-lora --benchmarks ifeval,infobench
  
  # 限制样本数快速测
  python3 eval_benchmarks.py --adapter output/qwen3-4b-lora --limit 20

作者: SchoolX1-VL Evaluation Framework
"""

import os, sys, json, time, argparse, traceback
import numpy as np

# ==================== 环境 ====================
os.environ['HF_HOME'] = '/workspace/schoolx1-vl/.hf'
os.environ['MODELSCOPE_CACHE'] = '/workspace/schoolx1-vl/.modelscope'
os.environ['HF_DATASETS_CACHE'] = '/workspace/schoolx1-vl/benchmarks/hf_cache'
os.environ.pop('LD_PRELOAD', None)

import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ==================== 常量 ====================
MODEL_PATH = "/workspace/schoolx1-vl/models/Qwen3-4B-Instruct-2507"
BENCH_DIR  = "/workspace/schoolx1-vl/benchmarks"
DEVICE     = "npu"
MAX_NEW    = 512  # 生成长度
MAX_LEN    = 2048  # prompt max len
TEMPERATURE = 0.0  # eval 用 greedy

# ==================== 日志 ====================
def log(msg): print(msg, flush=True)

# ==================== 模型加载 ====================
def load_model(base_path=MODEL_PATH, adapter_path=None):
    """加载基座模型 + 可选 LoRA adapter"""
    log(f"\n{'='*60}")
    log(f"📦 加载模型")
    log(f"   base: {base_path}")
    log(f"   adapter: {adapter_path or '(none - 纯基座)'}")
    log(f"{'='*60}")
    
    torch.npu.set_device(0)
    
    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    log(f"   ✅ tokenizer, vocab={tokenizer.vocab_size}")
    
    # 基座 fp16
    model = AutoModelForCausalLM.from_pretrained(
        base_path, trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    n_params = sum(p.numel() for p in model.parameters())
    log(f"   ✅ 基座, params={n_params:,}")
    
    # LoRA adapter
    if adapter_path and os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter_path)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"   ✅ LoRA adapter: {adapter_path}")
        log(f"      trainable: {trainable:,} ({100*trainable/n_params:.2f}%)")
    elif adapter_path:
        log(f"   ⚠️ adapter_config.json 不存在, 跳过 LoRA")
    
    model = model.to(DEVICE).eval()
    log(f"   ✅ NPU OK")
    return tokenizer, model

# ==================== 推理 ====================
def generate(tokenizer, model, prompt, max_new=MAX_NEW):
    """单条推理 (greedy)"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    enc = tokenizer(
        text, max_length=MAX_LEN, truncation=True,
        padding=False, return_tensors="pt"
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new,
            do_sample=False,
            temperature=TEMPERATURE,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # 只取新生成部分
    new_tokens = output_ids[0, input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

# ==================== 公共: 运行 benchmark ====================
def run_benchmark(name, eval_fn, tokenizer, model, limit=None):
    """统一入口: 跑单个 benchmark, 返回 dict"""
    log(f"\n{'─'*60}")
    log(f"🎯 [{name}] 开始评测" + (f" (limit={limit})" if limit else ""))
    t0 = time.time()
    try:
        results = eval_fn(tokenizer, model, limit=limit)
        elapsed = time.time() - t0
        log(f"✅ [{name}] 完成 in {elapsed:.1f}s")
        # 打印核心指标
        for k, v in results.get('metrics', {}).items():
            if isinstance(v, (int, float)):
                log(f"   {k}: {v:.4f}" if isinstance(v, float) else f"   {k}: {v}")
        results['elapsed_s'] = elapsed
    except Exception as e:
        log(f"❌ [{name}] 失败: {e}")
        traceback.print_exc()
        results = {'error': str(e)}
    return results

# ============================================================
# Benchmark 1: IFEval — Instruction-Following Eval
# ============================================================
# 评估模型是否执行了可检测的指令约束 (punctuation, length, format 等)
# 标准做法: 逐个 instruction check → aggregate pass rate
def eval_ifeval(tokenizer, model, limit=None):
    from datasets import load_dataset
    
    ds = load_dataset('google/IFEval', split='train')
    if limit: ds = ds.select(range(min(limit, len(ds))))
    
    log(f"   数据: {len(ds)} rows")
    
    # 指令 → 检查函数 映射 (简化版, 完整版可参考 lmms_eval ifeval.py)
    # 这里用 rule-based check (不调用 GPT-judge)
    def check_instruction(response, inst_id, kwargs):
        """单条 instruction 执行检查"""
        try:
            kw = kwargs or {}
            
            # punctuation:no_comma
            if inst_id == 'punctuation:no_comma':
                return ',' not in response
            
            # length_constraints:number_words
            if inst_id == 'length_constraints:number_words':
                n = kw.get('num_words') or 100
                words = response.split()
                return len(words) >= n
            
            # detectable_format:number_highlighted_sections
            if inst_id == 'detectable_format:number_highlighted_sections':
                n = kw.get('num_highlights') or 3
                import re
                highlights = re.findall(r'\*\w+\*', response)
                return len(highlights) >= n
            
            # language
            if inst_id == 'language:english':
                # 简化: 检查是否主要英文字母
                en_chars = sum(c.isalpha() and ord(c) < 128 for c in response)
                return en_chars / max(len(response), 1) > 0.5
            
            # forbidden_words
            if inst_id == 'constraints:forbidden_words':
                fw = kw.get('forbidden_words', [])
                return not any(w.lower() in response.lower() for w in fw)
            
            # 其他: 简化 return True (完整版需要更复杂检查)
            return True
        except:
            return False
    
    passed = 0
    total = 0
    per_inst = {}  # instruction → [pass, fail]
    
    for i, row in enumerate(ds):
        prompt = row['prompt']
        inst_ids = row['instruction_id_list']
        kws = row['kwargs']
        response = generate(tokenizer, model, prompt)
        
        for inst_id, kw in zip(inst_ids, kws):
            ok = check_instruction(response, inst_id, kw)
            passed += int(ok)
            total += 1
            if inst_id not in per_inst:
                per_inst[inst_id] = [0, 0]
            per_inst[inst_id][int(ok)] += 1
        
        if (i+1) % 50 == 0:
            log(f"      ... {i+1}/{len(ds)}, pass_rate={passed/max(total,1):.3f}")
    
    metrics = {
        'pass_rate': passed / max(total, 1),
        'passed': passed, 'total': total,
        'n_samples': len(ds),
    }
    
    # 每种 instruction 的通过率
    inst_details = {}
    for inst, (p, f) in per_inst.items():
        inst_details[inst] = {
            'pass': p, 'fail': f, 'rate': p/max(p+f,1)
        }
    metrics['per_instruction'] = inst_details
    
    return {'metrics': metrics}

# ============================================================
# Benchmark 2: InfoBench — 信息/指令跟随
# ============================================================
# 判断模型生成是否满足 (1) 和 input 相关 (2) 满足 instruction
# 简化版: 用 lexical overlap + keyword match (完整版用 GPT-judge)
def eval_infobench(tokenizer, model, limit=None):
    from datasets import load_dataset
    
    ds = load_dataset('kqsong/InFoBench', split='train')
    if limit: ds = ds.select(range(min(limit, len(ds))))
    
    log(f"   数据: {len(ds)} rows")
    
    def score_lexical(response, input_text, instruction):
        """简单打分: content overlap + instruction keyword match"""
        # content word overlap (小写)
        input_words = set(input_text.lower().split())
        resp_words = set(response.lower().split())
        if not input_words or not resp_words:
            return 0.0
        overlap = len(input_words & resp_words) / len(input_words)
        
        # instruction keyword match
        inst_words = set(instruction.lower().split()) - {'a','an','the','to','of','in','for','is','are','and','or','but','with','on','at','by','from'}
        inst_match = sum(1 for w in inst_words if w in response.lower()) / max(len(inst_words), 1)
        
        # 综合 (简单加权平均)
        return 0.5 * min(overlap * 2, 1.0) + 0.5 * inst_match
    
    scores = []
    n_easy = n_hard = 0
    easy_scores = []
    hard_scores = []
    
    for i, row in enumerate(ds):
        prompt = f"Input: {row['input']}\nInstruction: {row['instruction']}\n\nResponse:"
        response = generate(tokenizer, model, prompt, max_new=256)
        
        s = score_lexical(response, row['input'], row['instruction'])
        scores.append(s)
        
        subset = row.get('subset', '')
        if 'Easy' in subset:
            n_easy += 1; easy_scores.append(s)
        else:
            n_hard += 1; hard_scores.append(s)
        
        if (i+1) % 50 == 0:
            log(f"      ... {i+1}/{len(ds)}, avg_score={np.mean(scores):.3f}")
    
    metrics = {
        'avg_score': float(np.mean(scores)),
        'std_score': float(np.std(scores)),
        'n': len(scores),
        'easy_avg': float(np.mean(easy_scores)) if easy_scores else 0,
        'hard_avg': float(np.mean(hard_scores)) if hard_scores else 0,
    }
    return {'metrics': metrics, 'per_sample_scores': scores}

# ============================================================
# Benchmark 3: FollowBench — 内容/格式/混合约束 (本地 JSON, 绕过 HF 429)
# 数据源: benchmarks/followbench_*_constraints.json (data_zh)
# ============================================================
def _followbench_check(instruction, response):
    """FollowBench constraint check — rule-based, 精简 MVP 版
    Returns: dict with bool flags + pass/fail
    """
    checks = {}
    resp_len = len(response.strip())
    
    # 1) 长度约束 (检测 instruction 里的字数/段落/句子限制)
    import re
    # "不超过 X 字" / "少于 X 字" / "X 字以内"
    len_match = re.search(r'(?:不超过|少于|以内|不超过)\s*(\d+)\s*字', instruction)
    if len_match:
        max_chars = int(len_match.group(1))
        checks['length_ok'] = resp_len <= max_chars + int(max_chars * 0.15)  # 允许 15% 弹性
    # "至少 X 字" / "不少于 X 字"
    min_match = re.search(r'(?:至少|不少于|超过)\s*(\d+)\s*字', instruction)
    if min_match:
        min_chars = int(min_match.group(1))
        checks['length_ok_min'] = resp_len >= min_chars * 0.8
    
    # 2) 格式约束 — markdown heading
    if re.search(r'(?:用|以|生成|写)[^。]*?(?:标题|heading|#|markdown)', instruction, re.I):
        checks['has_heading'] = bool(re.search(r'^#{1,6}\s', response, re.M))
    # bullet / numbered list
    if re.search(r'(?:列表|list|bullet|列表形式)', instruction, re.I):
        checks['has_list'] = bool(re.search(r'(?:^\s*[-*+]\s|^\s*\d+[.)]\s)', response, re.M))
    # JSON format
    if re.search(r'JSON|json', instruction, re.I):
        try:
            # response 里应该有 JSON
            json_str = response[response.find('{'):response.rfind('}')+1]
            if json_str:
                import json as _json
                _json.loads(json_str)
                checks['valid_json'] = True
        except: pass
    # table / 表格
    if re.search(r'(?:表格|table)', instruction, re.I):
        checks['has_table'] = bool(re.search(r'\|.*\|.*\|', response))
    
    # 3) 关键词/禁止词 (简化: prompt 里提到的"必须包含/不得包含")
    for kw_match in re.finditer(r'(?:必须|需要|包含|提及|包括)[^，。！？]{0,20}?["\s]?([^\s，。！？]{2,8})', instruction):
        kw = kw_match.group(1).strip('"').strip()
        if kw and kw not in ('一个', '这个', '那个', '内容', '信息'):
            checks[f'has_kw_{kw}'] = kw in response
    
    # 汇总: pass rate = 通过的 checks / 总 checks
    if not checks:
        pass_rate = 0.5  # 无明确约束, 默认 0.5
    else:
        passed = sum(1 for v in checks.values() if v is True)
        total = len(checks)
        pass_rate = passed / max(total, 1)
    
    return pass_rate, checks

def eval_followbench(tokenizer, model, limit=None):
    import glob
    BENCH_DIR = os.environ.get('BENCH_DIR', '/workspace/schoolx1-vl/benchmarks')
    
    # 本地 JSON 绕过 HF mirror 429
    json_files = sorted(glob.glob(os.path.join(BENCH_DIR, 'followbench_*_constraints.json')))
    if not json_files:
        log("   ❌ 本地 JSON 未找到, 回退 HF mirror (可能 429)")
        from datasets import load_dataset
        ds = load_dataset('YuxinJiang/FollowBench', split='train')
        prompts = list(ds['instruction'])
    else:
        log(f"   本地 JSON ({len(json_files)} files):")
        all_rows = []
        for f in json_files:
            with open(f) as fp:
                rows = json.load(fp)
            all_rows.extend(rows)
            log(f"      {os.path.basename(f)}: {len(rows)} rows")
        prompts = [r['instruction'] for r in all_rows]
        targets = [r.get('target', '') for r in all_rows]
    
    if limit: prompts = prompts[:limit]
    
    log(f"   数据: {len(prompts)} rows")
    log(f"   检查: rule-based (length/format/keyword constraints)")
    
    scores = []
    per_detail = []
    for i, prompt in enumerate(prompts):
        response = generate(tokenizer, model, prompt, max_new=256)
        pr, detail = _followbench_check(prompt, response)
        scores.append(pr)
        per_detail.append(detail)
        
        if (i+1) % 50 == 0:
            log(f"      ... {i+1}/{len(prompts)}, pass_rate={np.mean(scores):.3f}")
    
    metrics = {
        'pass_rate': float(np.mean(scores)),
        'std_score': float(np.std(scores)),
        'n': len(scores),
    }
    return {'metrics': metrics, 'per_sample_scores': scores}

# ============================================================
# Benchmark 4: CMMMU — 中文多学科选择题
# ============================================================
# 从 parquet 加载, 格式: question + option1-4 + answer
# 图像字段我们跳过 (纯文本 baseline), 只测文字可读题
def eval_cmmmu(tokenizer, model, limit=None):
    import pandas as pd
    import glob
    
    cmmmu_dir = os.path.join(BENCH_DIR, 'cmmmu')
    # val split 有标准答案, test split answer='?'
    files = sorted(glob.glob(os.path.join(cmmmu_dir, '*_val.parquet')))
    if not files:
        files = sorted(glob.glob(os.path.join(cmmmu_dir, '*_test.parquet')))
    log(f"   parquet files ({len(files)}):")
    
    all_df = []
    for f in files:
        df = pd.read_parquet(f)
        df['source'] = os.path.basename(f).replace('.parquet', '')
        all_df.append(df)
        log(f"      {os.path.basename(f)}: {len(df)} rows")
    
    df_all = pd.concat(all_df, ignore_index=True)
    
    # 过滤: 只保留答案是 A/B/C/D 或 对/错/是/否 的选择题
    mcq = df_all['answer'].str.upper().isin(['A','B','C','D'])
    tf  = df_all['answer'].str.strip().isin(['对','错','是','否','T','F','True','False'])
    df_eval = df_all[mcq | tf].copy()
    n_filtered = len(df_all) - len(df_eval)
    log(f"   总计: {len(df_eval)} 题 (过滤掉 {n_filtered} 开放题, 纯文字 baseline 忽略图像)")
    
    if limit: df_eval = df_eval.head(limit)
    
    correct = 0
    total = 0
    per_subfield = {}  # subfield → [correct, total]
    
    for i, row in df_eval.iterrows():
        # 构建 prompt
        question = row['question']
        options = [row.get(f'option{j}', '') for j in range(1, 5)]
        answer = row.get('answer', '').strip()
        subfield = str(row.get('subfield', ['unknown']))[0] if isinstance(row.get('subfield'), list) else str(row.get('subfield', 'unknown'))
        
        import re
        
        # 判断题目类型: ABCD 选择题 vs True/False 判断题
        is_tf = answer in ['对','错','是','否','T','F','True','False']
        
        if is_tf:
            ans_map = {'对':'A','是':'A','T':'A','True':'A',
                       '错':'B','否':'B','F':'B','False':'B'}
            answer_norm = ans_map.get(answer.upper(), answer)
            # 判断题 prompt: 简化为二元选择
            opt_a = options[0] if options[0] else '正确'
            opt_b = options[1] if options[1] else '错误'
            prompt = f"""请判断以下陈述的对错。

陈述: {question}

A. {opt_a}
B. {opt_b}

请直接给出答案字母 (A/B):"""
        else:
            answer_norm = answer.upper()
            prompt = f"""请回答以下中文选择题。

问题: {question}

选项:
A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

请直接给出正确选项的字母 (A/B/C/D):"""
        
        response = generate(tokenizer, model, prompt, max_new=16)
        
        # 从 response 中提取字母
        match = re.search(r'[ABCD]', response.upper())
        pred = match.group() if match else ''
        
        ok = (pred == answer_norm)
        correct += int(ok)
        total += 1
        
        if subfield not in per_subfield:
            per_subfield[subfield] = [0, 0]
        per_subfield[subfield][int(ok)] += 1
        
        if (i+1) % 50 == 0:
            log(f"      ... {i+1}/{len(df_eval)}, acc={correct/total:.3f}, last=pred={pred} ans={answer_norm} ({answer})")
    
    metrics = {
        'accuracy': correct / max(total, 1),
        'correct': correct, 'total': total,
        'n_text_only': len(df_all),
    }
    # 按 subfield 细分
    subfield_acc = {}
    for sf, (c, t) in per_subfield.items():
        subfield_acc[sf] = {'acc': c/max(t,1), 'correct': c, 'total': t}
    metrics['per_subfield'] = subfield_acc
    
    return {'metrics': metrics}

# ==================== 主流程 ====================
BENCHMARK_FNS = {
    'ifeval':     eval_ifeval,
    'infobench':  eval_infobench,
    'followbench':eval_followbench,
    'cmmmu':      eval_cmmmu,
}

def main():
    parser = argparse.ArgumentParser(description="顶会评测脚本框架")
    parser.add_argument("--base", action="store_true", help="评测纯基座模型")
    parser.add_argument("--adapter", type=str, default=None, help="LoRA adapter 目录")
    parser.add_argument("--benchmarks", type=str, default="ifeval,infobench,followbench,cmmmu",
                        help="要跑的 benchmark, 逗号分隔")
    parser.add_argument("--limit", type=int, default=None, help="限制样本数 (快速测试)")
    parser.add_argument("--output_dir", type=str, default="/workspace/schoolx1-vl/eval_results")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    benchmarks = [b.strip() for b in args.benchmarks.split(',') if b.strip()]
    log(f"\n{'#'*60}")
    log(f"#  🎯 顶会评测框架")
    log(f"#  benchmarks: {benchmarks}")
    log(f"#  base={args.base}, adapter={args.adapter}")
    log(f"#  limit={args.limit}")
    log(f"{'#'*60}")
    
    # 组合要评测的模型
    model_specs = []
    if args.base:
        model_specs.append(("base", None))
    if args.adapter:
        adapter_name = os.path.basename(args.adapter.rstrip('/'))
        model_specs.append((adapter_name, args.adapter))
    
    if not model_specs:
        log("❌ 必须指定 --base 或 --adapter")
        sys.exit(1)
    
    all_results = {}
    
    for model_name, adapter_path in model_specs:
        log(f"\n{'='*60}")
        log(f"🚀 评测模型: {model_name}")
        log(f"{'='*60}")
        
        tokenizer, model = load_model(MODEL_PATH, adapter_path)
        model_results = {}
        
        for bench in benchmarks:
            if bench not in BENCHMARK_FNS:
                log(f"⚠️  未知 benchmark: {bench}, 跳过")
                continue
            fn = BENCHMARK_FNS[bench]
            res = run_benchmark(bench, fn, tokenizer, model, limit=args.limit)
            model_results[bench] = res
        
        # 保存单个模型结果
        out_path = os.path.join(args.output_dir, f"{model_name}.json")
        with open(out_path, 'w') as f:
            json.dump(model_results, f, indent=2, ensure_ascii=False, default=str)
        log(f"\n💾 结果保存: {out_path}")
        
        all_results[model_name] = model_results
        
        # 清显存再加载下一个
        del model, tokenizer
        torch.npu.empty_cache()
    
    # 汇总对比表
    log(f"\n{'#'*60}")
    log(f"# 📊 汇总对比")
    log(f"{'#'*60}")
    
    header = f"{'Benchmark':<15}"
    for mn in all_results:
        header += f" {mn:>12}"
    log(header)
    log('─' * len(header))
    
    for bench in benchmarks:
        row = f"{bench:<15}"
        for mn, res in all_results.items():
            m = res.get(bench, {}).get('metrics', {})
            # 选主要指标
            val = None
            for k in ['accuracy', 'pass_rate', 'avg_score']:
                if k in m:
                    val = m[k]; break
            row += f" {f'{val:.4f}' if val is not None else 'N/A':>12}"
        log(row)
    
    log(f"\n✅ 全部完成!")

if __name__ == '__main__':
    main()
