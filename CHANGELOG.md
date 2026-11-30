# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [1.0.0] - 2026-11-30

### 新增
- 首次开源发布
- 模型权重：16-bit 合并权重（Release 9 分卷）、GGUF f16 / Q4_K_M / mmproj
- 模型卡 `MODEL_CARD.md`、数据卡 `DATASET_CARD.md`
- 技术文档 6 篇：数据、训练、量化、部署、评测、复现
- 脚本：数据转换、环境自检、LoRA 训练、权重合并、GGUF 量化、Ollama 起服、API 客户端
- 示例数据：中山大学、西安交通大学、西北政法大学（435 条）
- Ollama Registry 分发：`15594690433/schoolx-8.2b`

### 已知问题
- 训练时无验证集（`split_dataset_ratio=0`），缺乏自动早停依据
- 视觉编码器在训练中冻结，图像能力等同基座
- 完整训练集（11,466 条）未开源，仅提供 3 所示例