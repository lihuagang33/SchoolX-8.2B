#!/usr/bin/env python3
"""
quantize_awq.py — GPU AWQ INT4 量化 (给本地 GTX 750 用)
=========================================================
 需要 NVIDIA GPU + CUDA, 不能在昇腾 NPU 上跑!

安装:
    pip install autoawq

用法:
    python quantize_awq.py \
        --model   ./output/schoolx11-merged \
        --output  ./output/schoolx11-awq \
        --bits    4 \
        --group_size 128

输出: ~2.5GB INT4 AWQ 模型, 可直接给 Ollama / llama.cpp 转 GGUF
"""
import argparse, time, os

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="FP16 merged 模型路径")
    p.add_argument("--output", required=True, help="AWQ 量化输出目录")
    p.add_argument("--bits", type=int, default=4, choices=[4, 8])
    p.add_argument("--group_size", type=int, default=128)
    p.add_argument("--dataset", default="wikitext2", help="AWQ 校准数据集")
    args = p.parse_args()

    # 检查 CUDA
    import torch
    if not torch.cuda.is_available():
        print(" 需要 NVIDIA GPU + CUDA (torch.cuda.is_available()=False)")
        print("   请在本地 GPU 机器上运行此脚本")
        return

    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

    print(f"\n 加载模型: {args.model}")
    from autoawq.model import AutoAWQForCausalLM
    from autoawq.kernel import QuantConfig

    model, tokenizer = AutoAWQForCausalLM.from_pretrained(args.model)

    print(f" AWQ 量化: bits={args.bits}, group_size={args.group_size}")
    quant_config = QuantConfig(
        bits=args.bits,
        group_size=args.group_size,
        zero_point=True,
    )

    t0 = time.time()
    model.quantize(tokenizer, quant_config=quant_config, calibration_data=args.dataset)
    print(f"    量化完成 ({time.time()-t0:.0f}s)")

    print(f" 保存到: {args.output}")
    model.save_quantized(args.output)
    tokenizer.save_pretrained(args.output)

    size = sum(os.path.getsize(os.path.join(dp, f))
               for dp, dn, fns in os.walk(args.output) for f in f) / 1024**3
    print(f"\n AWQ INT{args.bits} 模型: {size:.2f} GB")
    print(f"\n下一步: 转 GGUF")
    print(f"   python llama.cpp/convert_hf_to_gguf.py {args.output} \\")
    print(f"       --outfile schoolx11-Q4_K_M.gguf --outtype q4_K_M")

if __name__ == "__main__":
    main()
