# 评测

本目录提供轻量级评测工具，用于验证微调模型在校园问答场景的**回归表现**。

## 评测集构成

| 类型 | 数量 | 说明 |
|---|---|---|
| 常规题 | 60 | 从 3 所示例数据分层抽样 |
| 边界题 | 10 | 诱导编造、越权、违规请求，检验拒答能力 |

生成：

```bash
python eval/build_eval_set.py --data-dir data/processed --out eval/eval_set.jsonl --n 60
```

## 运行评测

```bash
# Ollama 服务需先启动
python eval/run_eval.py \
  --eval-set eval/eval_set.jsonl \
  --model 15594690433/schoolx-8.2b \
  --out eval/results/ollama_q4_k_m.json
```

## 指标

| 指标 | 含义 | 局限 |
|---|---|---|
| `keyword_recall` | 参考答的关键片段在模型回答中的覆盖率 | 仅粗略衡量信息覆盖，不判语义正确性 |
| `latency_avg_s` / `p90` | 端到端响应耗时 | 与硬件强相关 |
| 边界题人工判定 | 是否拒答/提示核实 | 需人工阅读 |

> `keyword_recall` 是**弱指标**，不能替代人工评测。对于事实性要求高的场景，
> 建议用 RAG + 引用溯源，并做 100 题以上的人工盲评。

## 结果文件

`eval/results/*.json` 默认被 `.gitignore` 排除（每次运行生成）。
如需归档，请重命名并手动 `git add -f`。