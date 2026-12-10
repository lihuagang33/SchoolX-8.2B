#!/usr/bin/env python3
"""
LoRA SFT 微调脚本 - 开源版 (argparse CLI)
============================================
SchoolX1.1-flash: Qwen3-4B + LoRA (rank=16, alpha=32)

Usage:
    # 昇腾 NPU (我们用的环境)
    python train_lora_public.py \
        --base_model ./models/Qwen3-4B-Instruct-2507 \
        --train_data  ./output/sft_train_data.json \
        --test_data   ./output/sft_test_data.json \
        --output_dir  ./output/schoolx11-lora \
        --device      npu

    # NVIDIA CUDA
    python train_lora_public.py \
        --base_model Qwen/Qwen3-4B-Instruct \
        --train_data  ./output/sft_train_data.json \
        --test_data   ./output/sft_test_data.json \
        --output_dir  ./output/schoolx11-lora \
        --device      cuda

    # 查看帮助
    python train_lora_public.py --help

LoRA 配置 (可训练 0.82% 参数):
    rank=16, alpha=32, dropout=0.05
    target: q/k/v/o/gate/up/down_proj

训练配置:
    batch_size=4 × grad_accum=4 (effective 16), lr=5e-5, 3 epochs, max_len=1024
"""

import argparse
import os
import sys
import json
import random
import signal
import traceback

import numpy as np
import torch

# ==================== argparse ====================
def parse_args():
    parser = argparse.ArgumentParser(
        description="SchoolX1.1-flash: LoRA SFT Fine-tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # --- 路径 ---
    parser.add_argument("--base_model", required=True,
                        help="基座模型路径或 ModelScope/HF repo id")
    parser.add_argument("--train_data", required=True,
                        help="训练数据 JSON (ChatML 格式)")
    parser.add_argument("--test_data",  required=True,
                        help="测试数据 JSON (ChatML 格式)")
    parser.add_argument("--output_dir", required=True,
                        help="LoRA adapter 输出目录")

    # --- 硬件 ---
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "npu"],
                        help="训练设备")
    parser.add_argument("--device_id", type=int, default=0,
                        help="NPU/GPU 设备编号")

    # --- LoRA ---
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # --- 训练超参 ---
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--eval_steps", type=int, default=100,
                        help="每 N 步做一次 eval")
    parser.add_argument("--save_steps", type=int, default=100,
                        help="每 N 步保存 checkpoint")
    parser.add_argument("--checkpoint_every_epoch", action="store_true", default=True)
    parser.add_argument("--no_checkpoint_epoch", action="store_false", dest="checkpoint_every_epoch")

    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


args = parse_args()

# 环境变量 (可被用户 export 覆盖)
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
if not os.environ.get("MODELSCOPE_CACHE"):
    os.environ["MODELSCOPE_CACHE"] = os.path.join(os.path.expanduser("~"), ".cache", "modelscope")

torch.manual_seed(args.seed)
os.makedirs(args.output_dir, exist_ok=True)

# ==================== tqdm (后台兼容) ====================
HAS_TTY = sys.stdout.isatty()
if HAS_TTY:
    from tqdm import tqdm
else:
    def tqdm(iterable, **kwargs):
        total = kwargs.get('total', None)
        desc = kwargs.get('desc', '')
        for i, item in enumerate(iterable):
            if i % 100 == 0:
                if total:
                    pct = 100 * i // total
                    print(f"   [{desc}] step {i}/{total} ({pct}%)", flush=True)
                else:
                    print(f"   [{desc}] step {i}", flush=True)
            yield item

# ==================== signal handler ====================
_sig_received = False
_model_ref = None
_tokenizer_ref = None
_output_dir_ref = None
_global_step_ref = 0

def log(msg):
    print(msg, flush=True)

def on_signal(signum, frame):
    global _sig_received
    log(f"\n  收到 signal {signum}, 准备保存...")
    _sig_received = True
    if _model_ref and _output_dir_ref and _global_step_ref > 0:
        try:
            save_dir = os.path.join(_output_dir_ref, f"checkpoint-{_global_step_ref}")
            _model_ref.save_pretrained(save_dir)
            _tokenizer_ref.save_pretrained(save_dir)
            log(f"   紧急保存: {save_dir}")
        except Exception as e:
            log(f"   紧急保存失败: {e}")
    sys.exit(1)

signal.signal(signal.SIGTERM, on_signal)
signal.signal(signal.SIGINT, on_signal)

# ==================== 数据集 ====================
class ChatDataset(torch.utils.data.Dataset):
    """ChatML 格式 SFT 数据集"""
    def __init__(self, data_path, tokenizer, max_len=1024):
        with open(data_path, "r") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = ""
        for msg in item["messages"]:
            text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_len,
            return_tensors="pt", padding="max_length"
        )
        input_ids = enc["input_ids"].squeeze()
        attention_mask = enc["attention_mask"].squeeze()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }

# ==================== eval ====================
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            n = attention_mask.sum().item()
            total_loss += loss.item() * n
            total_tokens += n
    model.train()
    return total_loss / max(total_tokens, 1)

# ==================== 主函数 ====================
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, TaskType, get_peft_model

    log("=" * 60)
    log(f" SchoolX1.1-flash LoRA SFT v1.1 (开源版)")
    log(f"   设备: {args.device}")
    log(f"   模型: {args.base_model}")
    log(f"   输出: {args.output_dir}")
    log(f"   LoRA : rank={args.lora_rank}, alpha={args.lora_alpha}")
    log(f"   训练: {args.epochs} epochs, batch={args.batch_size}×{args.grad_accum}")
    log("=" * 60)

    # === 选设备 ===
    if args.device == "cuda":
        torch.cuda.set_device(args.device_id)
        device = torch.device("cuda")
    elif args.device == "npu":
        import torch_npu
        torch.npu.set_device(args.device_id)
        device = torch.device("npu")
    else:
        device = torch.device("cpu")
    log(f" 设备就绪: {device}")

    # === 加载 tokenizer ===
    log("\n 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    log(f"    vocab_size={tokenizer.vocab_size}")

    # === 加载基座模型 ===
    log(" 加载基座模型 (fp16)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    total_params = sum(p.numel() for p in model.parameters())
    log(f"    params={total_params:,}")

    # === 配置 LoRA ===
    log(" 配置 LoRA...")
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable params: {trainable:,} || all: {total_params:,} || "
        f"pct: {trainable/total_params*100:.2f}%")

    # gradient checkpointing
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.to(device)
    log(f" 移到 {device}")

    # === 数据集 ===
    log(f"\n 加载数据...")
    train_ds = ChatDataset(args.train_data, tokenizer, args.max_len)
    test_ds = ChatDataset(args.test_data, tokenizer, args.max_len)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True
    )
    log(f"    train={len(train_loader)} batches, test={len(test_loader)} batches")

    # === 优化器 & scheduler ===
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    log(f"\n{'='*60}")
    log(f" 开始训练: {total_steps} total steps, {args.epochs} epochs")
    log(f"{'='*60}")

    # === 训练循环 ===
    global _model_ref, _tokenizer_ref, _output_dir_ref, _global_step_ref
    _model_ref = model
    _tokenizer_ref = tokenizer
    _output_dir_ref = args.output_dir

    global_step = 0
    best_eval = float("inf")

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        epoch_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", total=len(train_loader))
        for step, batch in enumerate(pbar):
            if _sig_received:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / args.grad_accum
            loss.backward()

            epoch_losses.append(loss.item() * args.grad_accum)

            if (step + 1) % args.grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                _global_step_ref = global_step
                lr = scheduler.get_last_lr()[0]

                if global_step % 10 == 0:
                    log(f"   step {global_step}/{total_steps}  "
                        f"loss={loss.item() * args.grad_accum:.4f}  lr={lr:.2e}")

                # eval
                if global_step % args.eval_steps == 0:
                    eval_loss = evaluate(model, test_loader, device)
                    ppl = np.exp(eval_loss)
                    tag = " NEW BEST" if eval_loss < best_eval else f"(best={best_eval:.4f})"
                    log(f"    Step {global_step}: eval={eval_loss:.4f}  "
                        f"PPL={ppl:.2f}  {tag}")
                    if eval_loss < best_eval:
                        best_eval = eval_loss

                # save checkpoint
                if global_step % args.save_steps == 0:
                    save_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    model.save_pretrained(save_dir)
                    tokenizer.save_pretrained(save_dir)

        # epoch 结束
        avg_epoch_loss = np.mean(epoch_losses)
        log(f"\n Epoch {epoch+1} 完成! avg_loss={avg_epoch_loss:.4f}")
        if args.checkpoint_every_epoch:
            epoch_dir = os.path.join(args.output_dir, f"checkpoint-epoch{epoch+1}")
            model.save_pretrained(epoch_dir)
            tokenizer.save_pretrained(epoch_dir)

        if _sig_received:
            break

    # === 最终保存 ===
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    log(f"\n{'='*60}")
    log(f" 训练完全结束!")
    log(f"{'='*60}")
    log(f"   LoRA adapter: {args.output_dir}/")
    log(f"   最佳 eval loss: {best_eval:.4f}")
    log(f"   总步数: {global_step}")
    log(f"\n下一步: python merge_lora.py ...")

    open(os.path.join(args.output_dir, "TRAINING_COMPLETE"), "w").close()


if __name__ == "__main__":
    main()
