#!/usr/bin/env python3
"""
LoRA SFT 微调脚本 v3 - 后台安全版
- 所有 print 加 flush=True
- tqdm 在非 TTY 环境自动降级
- 每 100 步强制保存 checkpoint
- 异常捕获 + signal handler 自动保存
"""

import os
import sys
import json
import random
import signal
import traceback
import argparse
import numpy as np
import torch
import torch_npu
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model

# tqdm 在后台 (nohup) 环境下有问题，检测 TTY
import sys
HAS_TTY = sys.stdout.isatty()
if HAS_TTY:
    from tqdm import tqdm
else:
    def tqdm(iterable, **kwargs):
        """非 TTY 环境下的 tqdm 替代品 - 每 100 步 print 一下"""
        total = kwargs.get('total', len(iterable)) if hasattr(iterable, '__len__') else None
        desc = kwargs.get('desc', '')
        for i, item in enumerate(iterable):
            if i % 100 == 0:
                if total:
                    pct = 100 * i // total
                    print(f"   [{desc}] step {i}/{total} ({pct}%)", flush=True)
                else:
                    print(f"   [{desc}] step {i}", flush=True)
            yield item

# ==================== 全局 (signal handler 用) ====================
_sig_received = False
_model_ref = None
_tokenizer_ref = None
_output_dir_ref = None
_global_step_ref = 0

def log(msg):
    """安全打印 - 强制 flush"""
    print(msg, flush=True)

def save_checkpoint(reason="manual"):
    """保存 checkpoint (供 signal handler / 异常恢复调用)"""
    global _model_ref, _tokenizer_ref, _output_dir_ref, _global_step_ref
    if _model_ref is None or _tokenizer_ref is None:
        return
    log(f"\n🛑 [{reason}] 正在保存 checkpoint (step={_global_step_ref})...")
    try:
        save_dir = os.path.join(_output_dir_ref, f"checkpoint-step{_global_step_ref}-{reason}")
        _model_ref.save_pretrained(save_dir)
        _tokenizer_ref.save_pretrained(save_dir)
        _model_ref.save_pretrained(_output_dir_ref)
        _tokenizer_ref.save_pretrained(_output_dir_ref)
        log(f"✅ checkpoint 已保存: {save_dir}")
    except Exception as e:
        log(f"❌ 保存失败: {e}")
        traceback.print_exc()

def on_signal(sig, frame):
    global _sig_received
    log(f"\n⚠️  收到信号 {sig}，准备保存并退出...")
    _sig_received = True
    save_checkpoint(f"signal{sig}")
    sys.exit(1)

# ==================== 命令行参数 ====================
parser = argparse.ArgumentParser(description="Qwen3-4B LoRA SFT 微调 (可参数化版, 顶会评估用)")
parser.add_argument("--rank", type=int, default=16, help="LoRA rank (8/16/32/64 消融)")
parser.add_argument("--seed", type=int, default=42, help="随机种子 (多 seed 显著性检验: 42/123/456)")
parser.add_argument("--output_dir", type=str, default=None,
                    help="输出目录, 默认自动生成 output/qwen3-4b-lora-r{rank}-s{seed}")
args = parser.parse_args()

# ==================== 配置 ====================
MODEL_PATH = "/workspace/schoolx1-vl/models/Qwen3-4B-Instruct-2507"
TRAIN_DATA = "/workspace/schoolx1-vl/output/sft_train_data.json"
TEST_DATA = "/workspace/schoolx1-vl/output/sft_test_data.json"

# 参数化项: rank, seed, output_dir
LORA_RANK = args.rank
SEED = args.seed
if args.output_dir is None:
    OUTPUT_DIR = f"/workspace/schoolx1-vl/output/qwen3-4b-lora-r{LORA_RANK}-s{SEED}"
else:
    OUTPUT_DIR = args.output_dir

# 保持常量项 (消融实验只改 rank/seed)
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
BATCH_SIZE = 4
GRAD_ACCUM = 4
LEARNING_RATE = 5e-5
EPOCHS = 3
MAX_LEN = 1024
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
DEVICE = "npu"

# 环境变量 + 随机种子 (在 argparse 之后)
os.environ['HF_HOME'] = '/workspace/schoolx1-vl/.hf'
os.environ['MODELSCOPE_CACHE'] = '/workspace/schoolx1-vl/.modelscope'

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.npu.set_device(0)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 注册 signal handler
signal.signal(signal.SIGTERM, on_signal)
signal.signal(signal.SIGINT, on_signal)

log("=" * 60)
log("🚀 Qwen3-4B LoRA SFT v3 (后台安全版)")
log(f"   TTY mode: {HAS_TTY}")
log(f"   模型: {MODEL_PATH}")
log(f"   NPU : Ascend 910B2")
log(f"   LoRA rank={LORA_RANK}, seed={SEED}, output={OUTPUT_DIR}")
log("=" * 60)

# ==================== 数据 ====================
class SFTDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len=1024):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        messages = item["messages"]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        
        enc = self.tokenizer(
            text, max_length=self.max_len, truncation=True,
            padding="max_length", return_tensors="pt"
        )
        
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        
        # 在 user prompt 部分 mask 掉 (只算 assistant loss)
        prompt_end = text.find("<|im_start|>assistant")
        if prompt_end != -1:
            prompt_ids = self.tokenizer(text[:prompt_end + len("<|im_start|>assistant")], add_special_tokens=False)["input_ids"]
            prompt_len = len(prompt_ids)
            if prompt_len < self.max_len:
                labels[:prompt_len] = -100
        
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

# ==================== 主流程 ====================
try:
    # 1. tokenizer
    log("\n📦 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    log(f"   ✅ tokenizer 加载完成, vocab_size={tokenizer.vocab_size}")
    
    # 2. 模型
    log("📦 加载基座模型 (fp16)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.float16,
    )
    log(f"   ✅ 模型加载完成, params={sum(p.numel() for p in model.parameters()):,}")
    
    # 3. LoRA
    log("🔧 配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK, lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT, target_modules=LORA_TARGET, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 4. 梯度检查点
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    
    # 5. 移到 NPU
    log("🖥️  移到 NPU...")
    model = model.to(DEVICE)
    log("   ✅ NPU OK")
    
    # 注册给 signal handler
    _model_ref = model
    _tokenizer_ref = tokenizer
    _output_dir_ref = OUTPUT_DIR
    
    # 6. 数据
    log("\n📚 加载数据...")
    train_ds = SFTDataset(TRAIN_DATA, tokenizer, MAX_LEN)
    test_ds = SFTDataset(TEST_DATA, tokenizer, MAX_LEN)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    log(f"   ✅ train={len(train_loader)} batches, test={len(test_loader)} batches")
    
    # 7. 优化器
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    total_steps = len(train_loader) * EPOCHS // GRAD_ACCUM
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    
    log(f"\n{'='*60}")
    log(f"🎯 开始训练: {total_steps} total steps, {EPOCHS} epochs")
    log(f"   checkpoint 每 100 步保存")
    log(f"{'='*60}\n")
    
    best_loss = float('inf')
    SAVE_FREQ = 100
    
    for epoch in range(EPOCHS):
        if _sig_received:
            break
        model.train()
        epoch_loss = 0.0
        
        for step, batch in enumerate(train_loader):
            if _sig_received:
                break
            
            try:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / GRAD_ACCUM
                loss.backward()
                epoch_loss += loss.item() * GRAD_ACCUM
                
                if (step + 1) % GRAD_ACCUM == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    _global_step_ref += 1
                    
                    # 打印进度
                    if _global_step_ref % 10 == 0 or _global_step_ref == 1:
                        cur_lr = scheduler.get_last_lr()[0]
                        log(f"   step {_global_step_ref}/{total_steps}  loss={loss.item()*GRAD_ACCUM:.4f}  lr={cur_lr:.2e}")
                    
                    # 保存 checkpoint
                    if _global_step_ref % SAVE_FREQ == 0:
                        model.eval()
                        eval_losses = []
                        with torch.no_grad():
                            for eb in test_loader:
                                outputs = model(
                                    input_ids=eb['input_ids'].to(DEVICE),
                                    attention_mask=eb['attention_mask'].to(DEVICE),
                                    labels=eb['labels'].to(DEVICE)
                                )
                                eval_losses.append(outputs.loss.item())
                        avg_eval = np.mean(eval_losses)
                        
                        # 保存
                        save_dir = os.path.join(OUTPUT_DIR, f"checkpoint-{_global_step_ref}")
                        model.save_pretrained(save_dir)
                        tokenizer.save_pretrained(save_dir)
                        
                        if avg_eval < best_loss:
                            best_loss = avg_eval
                            model.save_pretrained(OUTPUT_DIR)
                            tokenizer.save_pretrained(OUTPUT_DIR)
                            log(f"   💾 Step {_global_step_ref}: eval={avg_eval:.4f} ✅ NEW BEST")
                        else:
                            log(f"   💾 Step {_global_step_ref}: eval={avg_eval:.4f} (best={best_loss:.4f})")
                        
                        model.train()
            
            except Exception as e:
                log(f"⚠️  Step {_global_step_ref} 报错: {e}")
                traceback.print_exc()
                continue
        
        avg_epoch_loss = epoch_loss / len(train_loader)
        epoch_dir = os.path.join(OUTPUT_DIR, f"checkpoint-epoch{epoch+1}")
        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)
        log(f"\n📈 Epoch {epoch+1} 完成! avg_loss={avg_epoch_loss:.4f}  💾 {epoch_dir}")
    
    # 最终保存
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    log(f"\n🎉🎉🎉 训练完全结束!")
    log(f"   最佳 eval_loss: {best_loss:.4f}")
    log(f"   LoRA adapter: {OUTPUT_DIR}/")
    
except Exception as e:
    log(f"\n❌ 训练异常: {e}")
    traceback.print_exc()
    save_checkpoint("fatal-error")

except KeyboardInterrupt:
    log("\n⌨️  Ctrl+C")
    save_checkpoint("keyboard-int")

# 收尾：如果有产物，生成一个标记文件
if os.path.exists(os.path.join(OUTPUT_DIR, "adapter_config.json")):
    with open(os.path.join(OUTPUT_DIR, "TRAINING_COMPLETE"), "w") as f:
        f.write("done")
    log(f"\n✅ 确认: LoRA adapter 已生成于 {OUTPUT_DIR}/")
