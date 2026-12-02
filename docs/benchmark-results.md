# 基准评测结果

评测集：30 题，来自 **训练时未见过的两所学校**（深圳大学、西安工业大学），
题目文本与训练集零重合（已逐题比对校验）。

两模型使用完全相同的 prompt、temperature=0.3、num_predict=256，仅模型不同。

## 总体

| 指标 | 基座 Qwen3-VL-8B | SchoolX-8.2B | 差值 | 相对提升 |
|---|---:|---:|---:|---:|
| ROUGE-L | 0.1328 | 0.1625 | +0.0297 | +22.4% |
| BLEU-4 | 0.0311 | 0.0109 | -0.0202 | -65.0% |
| Token-F1 | 0.0751 | 0.0985 | +0.0234 | +31.2% |
| 延迟（秒/题） | 83.58 | 11.31 | -72.27 | — |

## 分校

| 学校 | 题数 | 指标 | 基座 | SchoolX | 差值 |
|---|---:|---|---:|---:|---:|
| 深圳大学 | 18 | ROUGE-L | 0.1293 | 0.1934 | +0.0641 |
| 深圳大学 | 18 | BLEU-4 | 0.0234 | 0.0173 | -0.0061 |
| 深圳大学 | 18 | Token-F1 | 0.0685 | 0.1245 | +0.0560 |
| 西安工业大学 | 12 | ROUGE-L | 0.1380 | 0.1161 | -0.0219 |
| 西安工业大学 | 12 | BLEU-4 | 0.0427 | 0.0013 | -0.0414 |
| 西安工业大学 | 12 | Token-F1 | 0.0851 | 0.0596 | -0.0255 |

## 复现

```bash
python eval/run_benchmark.py --model qwen3-vl:8b --out eval/results/base.json
python eval/run_benchmark.py --model 15594690433/schoolx-8.2b --out eval/results/schoolx_v1.json
python eval/make_report.py --base eval/results/base.json --ours eval/results/schoolx_v1.json
```
