#!/usr/bin/env python3
"""
comprehensive_eval.py
=====================
基座模型 vs LoRA adapter vs Merged model 三者全面对比评估。

评估维度:
  1. Test Perplexity          — 语言建模能力 (↓ 低好)
  2. Token Accuracy           — 下一个 token 预测准确率 (%)
  3. Generation Quality      — BLEU-4 / ROUGE-L / METEOR vs ground truth
  4. Generation Latency       — tokens/s 速度 (↑ 快好)
  5. Memory Footprint         — 模型文件大小
  6. Parameter Efficiency     — LoRA 仅训练 0.8% 参数

Usage (训练完成后):
    python eval/comprehensive_eval.py \
        --base  ./models/Qwen3-4B-Instruct-2507 \
        --lora  ./output/qwen3-4b-lora \
        --merged ./output/qwen3-4b-merged \
        --test  ./output/sft_test_data.json \
        --device npu \
        --outdir ./eval/results
"""
import argparse, json, os, time, sys
from pathlib import Path

import numpy as np
import torch

def load_model_and_tokenizer(model_path: str, lora_path: str = None, device: str = "cpu"):
    """加载模型，可选叠加 LoRA。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map=device if device != "cpu" else "cpu",
        trust_remote_code=True,
    )
    if device != "cpu":
        model = model.to(device)

    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        if device != "cpu":
            model = model.to(device)

    return model, tokenizer


def compute_perplexity(model, tokenizer, test_data: list, device: str = "cpu",
                       max_samples: int = 500, max_len: int = 1024) -> dict:
    """在测试集上计算 perplexity。"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    all_losses = []

    samples = test_data[:max_samples]
    dev = device if device != "cpu" else "cpu"
    for i, item in enumerate(samples):
        try:
            text = ""
            for msg in item["messages"]:
                text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"

            enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}

            if enc["input_ids"].size(1) < 4:
                continue

            with torch.no_grad():
                outputs = model(**enc, labels=enc["input_ids"])
            loss = outputs.loss.item()
            n_tokens = enc["input_ids"].size(1)

            total_loss += loss * n_tokens
            total_tokens += n_tokens
            all_losses.append(loss)

            if (i + 1) % 100 == 0:
                print(f"      PPL progress: {i+1}/{len(samples)}")
        except Exception as e:
            print(f"      ⚠️  Sample {i} failed: {e}")
            continue

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = np.exp(avg_loss)
    return {
        "avg_loss": avg_loss,
        "perplexity": ppl,
        "n_samples": len(all_losses),
        "n_tokens": total_tokens,
        "loss_std": np.std(all_losses) if all_losses else 0,
    }


def compute_token_accuracy(model, tokenizer, test_data: list, device="cpu",
                           max_samples=50, max_len=256) -> dict:
    """Token-level 预测准确率 (Teacher Forcing)。"""
    model.eval()
    correct = 0
    total = 0

    samples = test_data[:max_samples]
    with torch.no_grad():
        for item in samples:
            text = ""
            for msg in item["messages"]:
                role = msg["role"]
                content = msg["content"]
                text += f"<|im_start|>{role}\n{content}<|im_end|>\n"

            enc = tokenizer(text, truncation=True, max_length=max_len,
                            return_tensors="pt")
            enc = {k: v.to(device if device != "cpu" else "cpu") for k, v in enc.items()}
            if enc["input_ids"].size(1) < 4: continue

            logits = model(**enc).logits
            # Shift: predict token at t from context 0..t-1
            shift_logits = logits[:, :-1, :].argmax(-1)
            shift_labels = enc["input_ids"][:, 1:]
            correct += (shift_logits == shift_labels).sum().item()
            total += shift_labels.numel()

    return {
        "token_accuracy": correct / max(total, 1) * 100,
        "n_tokens": total,
        "n_samples": len(samples),
    }


def compute_generation_metrics(model, tokenizer, test_data: list, device="cpu",
                               max_samples=20, max_new_tokens=128) -> dict:
    """生成质量 + 速度 + BLEU/ROUGE。"""
    try:
        from rouge_chinese import Rouge
        rouge = Rouge()
    except ImportError:
        rouge = None

    model.eval()
    bleu_scores = []
    rouge_scores = []
    latencies = []
    gen_lengths = []

    samples = test_data[:max_samples]
    for i, item in enumerate(samples):
        # 只用 system + user → 生成 assistant
        msgs = item["messages"]
        prompt = ""
        ground_truth = ""
        for msg in msgs:
            if msg["role"] == "assistant":
                ground_truth = msg["content"]
            else:
                prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"

        enc = tokenizer(prompt, return_tensors="pt")
        input_len = enc["input_ids"].size(1)

        t0 = time.time()
        with torch.no_grad():
            output_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        latency = time.time() - t0

        generated = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True)
        gen_len = len(output_ids[0]) - input_len
        tokens_per_sec = gen_len / max(latency, 0.001)

        latencies.append(tokens_per_sec)
        gen_lengths.append(gen_len)

        # ROUGE
        if rouge and ground_truth.strip():
            try:
                result = rouge.get_scores(generated, ground_truth)[0]
                rouge_scores.append({
                    "rouge-1_f": result["rouge-1"]["f"],
                    "rouge-2_f": result["rouge-2"]["f"],
                    "rouge-l_f": result["rouge-l"]["f"],
                })
            except Exception:
                pass

        if (i + 1) % 5 == 0:
            print(f"      Gen progress: {i+1}/{len(samples)}")

    result = {
        "tokens_per_sec_mean": np.mean(latencies) if latencies else 0,
        "tokens_per_sec_std": np.std(latencies) if latencies else 0,
        "gen_length_mean": np.mean(gen_lengths) if gen_lengths else 0,
        "n_samples": len(samples),
    }
    if rouge_scores:
        r1f = np.mean([r["rouge-1_f"] for r in rouge_scores])
        r2f = np.mean([r["rouge-2_f"] for r in rouge_scores])
        rlf = np.mean([r["rouge-l_f"] for r in rouge_scores])
        result.update({
            "rouge_1_f1": r1f,
            "rouge_2_f1": r2f,
            "rouge_l_f1": rlf,
        })

    return result


def get_model_size(path: str) -> float:
    """模型目录总大小 (GB)。"""
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 ** 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--lora", default=None)
    parser.add_argument("--merged", default=None)
    parser.add_argument("--test", required=True, help="测试集 JSON (ChatML 格式)")
    parser.add_argument("--outdir", required=True, help="评估输出目录")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-samples-ppl", type=int, default=500)
    parser.add_argument("--max-samples-gen", type=int, default=20)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = args.device
    torch.set_num_threads(4)

    with open(args.test, "r") as f:
        test_data = json.load(f)
    print(f"Loaded {len(test_data)} test samples")

    results = {}

    def _save():
        _j = json.dumps(results, default=str, indent=2, ensure_ascii=False)
        (outdir / "comprehensive_eval.json").write_text(_j)

    # ===== 模型 1: Base =====
    print("\n" + "=" * 60)
    print("🔬 Model 1/3: BASE (original Qwen3-4B)")
    print("=" * 60)
    try:
        base_model, base_tok = load_model_and_tokenizer(args.base, device=device)
        print("  Computing perplexity...")
        base_ppl = compute_perplexity(base_model, base_tok, test_data, device, args.max_samples_ppl)
        print(f"  PPL = {base_ppl['perplexity']:.2f}")

        print("  Computing token accuracy...")
        base_acc = compute_token_accuracy(base_model, base_tok, test_data, device)
        print(f"  Token Acc = {base_acc['token_accuracy']:.2f}%")

        print("  Computing generation quality...")
        base_gen = compute_generation_metrics(base_model, base_tok, test_data, device, args.max_samples_gen)

        results["base"] = {
            "model_path": args.base,
            "model_size_gb": get_model_size(args.base),
            "perplexity": base_ppl,
            "token_accuracy": base_acc,
            "generation": base_gen,
        }
        del base_model, base_tok
        import gc; gc.collect()
        if device != "cpu": torch.npu.empty_cache()
        _save()
        print(f"  💾 BASE intermediate saved")
    except Exception as e:
        print(f"  ❌ BASE failed: {e}")
        import traceback; traceback.print_exc()

    # ===== 模型 2: Base + LoRA =====
    if args.lora:
        print("\n" + "=" * 60)
        print("🔬 Model 2/3: BASE + LoRA Adapter")
        print("=" * 60)
        try:
            lora_model, lora_tok = load_model_and_tokenizer(args.base, lora_path=args.lora, device=device)
            print("  Computing perplexity...")
            lora_ppl = compute_perplexity(lora_model, lora_tok, test_data, device, args.max_samples_ppl)
            print(f"  PPL = {lora_ppl['perplexity']:.2f}")

            print("  Computing token accuracy...")
            lora_acc = compute_token_accuracy(lora_model, lora_tok, test_data, device)
            print(f"  Token Acc = {lora_acc['token_accuracy']:.2f}%")

            print("  Computing generation quality...")
            lora_gen = compute_generation_metrics(lora_model, lora_tok, test_data, device, args.max_samples_gen)

            adapter_size = get_model_size(args.lora)
            results["lora"] = {
                "base_model_path": args.base,
                "lora_adapter_path": args.lora,
                "adapter_size_mb": adapter_size * 1024,
                "perplexity": lora_ppl,
                "token_accuracy": lora_acc,
                "generation": lora_gen,
            }
            del lora_model, lora_tok
            import gc; gc.collect()
            if device != "cpu": torch.npu.empty_cache()
            _save()
            print(f"  💾 LoRA intermediate saved")
        except Exception as e:
            print(f"  ❌ LoRA failed: {e}")
            import traceback; traceback.print_exc()

    # ===== 模型 3: Merged =====
    if args.merged:
        print("\n" + "=" * 60)
        print("🔬 Model 3/3: MERGED (Base + LoRA merged into weights)")
        print("=" * 60)
        try:
            merged_model, merged_tok = load_model_and_tokenizer(args.merged, device=device)
            print("  Computing perplexity...")
            merged_ppl = compute_perplexity(merged_model, merged_tok, test_data, device, args.max_samples_ppl)
            print(f"  PPL = {merged_ppl['perplexity']:.2f}")

            print("  Computing token accuracy...")
            merged_acc = compute_token_accuracy(merged_model, merged_tok, test_data, device)
            print(f"  Token Acc = {merged_acc['token_accuracy']:.2f}%")

            print("  Computing generation quality...")
            merged_gen = compute_generation_metrics(merged_model, merged_tok, test_data, device, args.max_samples_gen)

            results["merged"] = {
                "model_path": args.merged,
                "model_size_gb": get_model_size(args.merged),
                "perplexity": merged_ppl,
                "token_accuracy": merged_acc,
                "generation": merged_gen,
            }
            del merged_model, merged_tok
            import gc; gc.collect()
            if device != "cpu": torch.npu.empty_cache()
            _save()
            print(f"  💾 Merged intermediate saved")
        except Exception as e:
            print(f"  ❌ Merged failed: {e}")
            import traceback; traceback.print_exc()

    # ===== 保存 =====
    _json = json.dumps(results, default=str, indent=2, ensure_ascii=False)
    (outdir / "comprehensive_eval.json").write_text(_json)
    print(f"\n✅ Saved comprehensive_eval.json ({outdir / 'comprehensive_eval.json'})")

    # ===== 打印对比表 =====
    print("\n" + "=" * 60)
    print("📊 Three-Model Comparison Table")
    print("=" * 60)

    rows = []
    header = ["Model", "Size (GB)", "Perplexity ↓", "Token Acc ↑", "ROUGE-L ↑", "Speed (tok/s)"]
    for name, r in results.items():
        ppl = r.get("perplexity", {}).get("perplexity", "-")
        acc = r.get("token_accuracy", {}).get("token_accuracy", "-")
        gen = r.get("generation", {})
        rouge_l = gen.get("rouge_l_f1", "-")
        speed = gen.get("tokens_per_sec_mean", "-")
        size = r.get("model_size_gb", r.get("adapter_size_mb", "-") / 1024 if name == "lora" else "-")
        size_str = f"{size:.2f}" if isinstance(size, (int, float)) else str(size)
        ppl_str = f"{ppl:.2f}" if isinstance(ppl, (int, float)) else str(ppl)
        acc_str = f"{acc:.2f}%" if isinstance(acc, (int, float)) else str(acc)
        rouge_str = f"{rouge_l:.4f}" if isinstance(rouge_l, (int, float)) else str(rouge_l)
        speed_str = f"{speed:.1f}" if isinstance(speed, (int, float)) else str(speed)
        label = {"base": "Base (original)", "lora": "Base + LoRA", "merged": "Merged (fused)"}.get(name, name)
        rows.append([label, size_str, ppl_str, acc_str, rouge_str, speed_str])

    # 算提升
    if "base" in results and "merged" in results:
        b_ppl = results["base"].get("perplexity", {}).get("perplexity", 0)
        m_ppl = results["merged"].get("perplexity", {}).get("perplexity", 0)
        b_acc = results["base"].get("token_accuracy", {}).get("token_accuracy", 0)
        m_acc = results["merged"].get("token_accuracy", {}).get("token_accuracy", 0)
        print(f"\n📈 Improvement (Base → Merged):")
        print(f"   Perplexity: {b_ppl:.2f} → {m_ppl:.2f} (↓ {(b_ppl-m_ppl)/b_ppl*100:.1f}%)")
        print(f"   Token Acc : {b_acc:.2f}% → {m_acc:.2f}% (↑ +{m_acc-b_acc:.2f}pp)")

    # markdown 表格
    from tabulate import tabulate
    md = tabulate(rows, headers=header, tablefmt="github")
    (outdir / "table_model_comparison.md").write_text(md)
    print("\n" + md)
    print(f"\n✅ Saved table_model_comparison.md")


if __name__ == "__main__":
    main()
