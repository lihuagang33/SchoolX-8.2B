# 示例数据

本目录包含 **3 所高校**的问答示例，用于演示数据格式与清洗流程。
完整训练集（11,466 条，90 余所高校）**不随仓库分发**。

## 目录

```
data/
├── raw/                          # 原始 docx（著作权归各高校）
│   ├── G1_中山大学_新生问答合集.docx        66.2 KB
│   ├── 2702西安交通大学新生问答合集.docx     68.2 KB
│   └── 2722西北政法大学问答合集.docx       298.8 KB
└── processed/                    # 转换后 JSONL
    ├── 中山大学.jsonl          183 条
    ├── 西安交通大学.jsonl      181 条
    ├── 西北政法大学.jsonl       71 条
    └── stats.json             统计摘要
```

## 重新生成

```bash
python scripts/prepare_data.py \
  --data-dir data/raw \
  --output data/processed \
  --split-per-school --stats --seed 42
```

## 格式

```json
{"messages": [
  {"role": "system",    "content": "你是一名专业、热情的中山大学迎新智能助手..."},
  {"role": "user",      "content": "学校有几个校区？"},
  {"role": "assistant", "content": "中山大学实行三校区五校园办学..."}
]}
```

## 使用限制

- ✅ 学术研究、课程作业、技术验证
- ❌ 商业再分发、冒充官方发布、去除版权声明后二次发布

原始文档著作权归各高校所有，**不适用**本仓库的 Apache-2.0 许可。
详见根目录 [`DATASET_CARD.md`](../DATASET_CARD.md)。