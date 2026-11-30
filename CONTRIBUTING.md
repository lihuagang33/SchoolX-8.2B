# 贡献指南

感谢你对 SchoolX-8.2B 的关注！本文说明如何参与贡献。

## 可以贡献什么

- 🐛 Bug 修复（数据转换、脚本兼容性）
- 📖 文档改进（错别字、表述不清、补充示例）
- 🌍 新增学校的示例数据（须确保你有权使用）
- ⚡ 推理性能优化（量化、批处理、显存占用）
- 🧪 评测用例扩充

## 开发流程

```bash
# 1. Fork 并克隆
git clone https://github.com/<your-name>/SchoolX-8.2B.git
cd SchoolX-8.2B

# 2. 创建分支
git checkout -b feat/your-feature

# 3. 安装依赖
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 4. 开发并自测
python scripts/prepare_data.py --data-dir data/raw --output /tmp/test.jsonl

# 5. 提交（遵循 Conventional Commits）
git commit -m "feat(scripts): 支持多轮对话切分"

# 6. 推送并发起 PR
git push origin feat/your-feature
```

## 提交规范

| 类型 | 说明 |
|---|---|
| `feat` | 新功能 |
| `fix` | 修复 |
| `docs` | 文档 |
| `refactor` | 重构 |
| `test` | 测试 |
| `chore` | 构建/工具 |

## 代码规范

- Python 遵循 **PEP 8**，行宽 100；
- 函数与类必须写 docstring（中文即可）；
- 禁止硬编码绝对路径，使用 `pathlib` 与相对路径；
- 禁止提交任何密钥、Token、模型权重。

## 数据贡献

新增学校数据时，请在 PR 中附带：

1. 数据来源说明（公开渠道链接）
2. 版权合规声明
3. 脱敏检查结果

## 行为准则

参与本项目即表示同意遵守 [Contributor Covenant 2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/)。

## 问题咨询

- 使用问题 → [Discussions](https://github.com/lihuagang33/SchoolX-8.2B/discussions)
- Bug → [Issues](https://github.com/lihuagang33/SchoolX-8.2B/issues)