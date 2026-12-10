#!/usr/bin/env python3
"""
merge_lora_public.py — LoRA adapter 合并回基座模型
用法:
    python merge_lora_public.py \
        --base_model ./models/Qwen3-4B-Instruct-2507 \
        --lora_adapter ./output/schoolx11-lora \
        --output_dir ./output/schoolx11-merged
"""
import argparse, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", required=True)
    p.add_argument("--lora_adapter", required=True)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[1/4] Loading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, trust_remote_code=True
    )

    print(f"[2/4] Loading LoRA adapter: {args.lora_adapter}")
    model = PeftModel.from_pretrained(base, args.lora_adapter)

    print("[3/4] Merging... (CPU safe, takes ~2-3 min)")
    t0 = time.time()
    merged = model.merge_and_unload()
    print(f"    Merged in {time.time()-t0:.1f}s")

    print(f"[4/4] Saving to: {args.output_dir}")
    merged.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)

    size_gb = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, dn, fns in os.walk(args.output_dir) for f in fns
    ) / 1024**3
    print(f"\n Done! Merged model size: {size_gb:.1f} GB")
    print(f"   Next: AWQ quantize → Ollama GGUF → Deploy")

if __name__ == "__main__":
    main()
