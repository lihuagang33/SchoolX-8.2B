#!/usr/bin/env python3
"""
SchoolX 1.1 Flash — OpenAI 兼容 API Server
(等价 ollama API，用 HuggingFace transformers 跑 merged 模型)

用法:
    python3 deploy/server.py
    curl http://localhost:11434/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"model":"schoolx1.1-flash","messages":[{"role":"user","content":"你好"}]}'
"""
import argparse, time, uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

app = FastAPI(title="SchoolX 1.1 Flash API")

# --- 全局模型 ---
MODEL = None
TOKENIZER = None
DEVICE = None

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512
    stream: Optional[bool] = False

@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [{"id": "schoolx1.1-flash", "object": "model"}]}

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    if MODEL is None:
        raise HTTPException(503, "Model not loaded yet")
    
    # 构造 prompt（qwen2 chat template）
    prompt = TOKENIZER.apply_chat_template(
        [{"role": m.role, "content": m.content} for m in req.messages],
        tokenize=False, add_generation_prompt=True
    )
    
    inputs = TOKENIZER(prompt, return_tensors="pt").to(DEVICE)
    t0 = time.time()
    
    with torch.no_grad():
        out = MODEL.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            do_sample=req.temperature > 0,
            eos_token_id=TOKENIZER.convert_tokens_to_ids("<|im_end|>"),
        )
    
    gen = out[0][inputs['input_ids'].shape[1]:]
    text = TOKENIZER.decode(gen, skip_special_tokens=True).strip()
    
    t1 = time.time()
    n_tokens = len(gen)
    
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(t0),
        "model": "schoolx1.1-flash",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": inputs['input_ids'].shape[1], "completion_tokens": n_tokens, "total_tokens": n_tokens + inputs['input_ids'].shape[1]},
        "time": {"total_seconds": round(t1 - t0, 2)},
    }

def main():
    global MODEL, TOKENIZER, DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="output/qwen3-4b-merged")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    
    DEVICE = args.device
    print(f"⏳ 加载模型 {args.model} → {DEVICE}")
    TOKENIZER = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    MODEL = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True,
        torch_dtype=torch.float32 if DEVICE == "cpu" else torch.bfloat16,
        device_map="cpu" if DEVICE == "cpu" else DEVICE,
        low_cpu_mem_usage=True,
    )
    MODEL.eval()
    print(f"✅ 模型就绪！API 监听 http://{args.host}:{args.port}")
    
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
