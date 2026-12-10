# 贡献指南

感谢你对 SchoolX-8.2B 的关注！本文说明如何参与贡献。

---

## ⚠️ 目录稳定性红线（所有贡献者必须遵守）

本仓库部分子目录被公开引用，**一旦创建永不删除、永不重命名、永不覆盖**：

| 锁定目录 | 被引用位置 | 原因 |
|----------|------------|------|
| `SchoolX1.1-flash/` | 答辩 PPT + 公开演讲 | 点击跳转：<https://github.com/lihuagang33/SchoolX-8.2B/tree/main/SchoolX1.1-flash> |

### 禁止操作清单

```bash
# ❌ 禁止：删除或移动
rm -rf SchoolX1.1-flash/
git mv SchoolX1.1-flash/ SchoolX1.2/
git mv SchoolX1.1-flash/ ./new-name/

# ❌ 禁止：force push 到 main（会改变 git 历史哈希）
git push --force origin main

# ❌ 禁止：覆盖已有文件结构
#    SchoolX1.1-flash/ 下已有文件的路径不能改（只能追加新文件）

# ✅ 正确：新增文件
touch SchoolX1.1-flash/补充说明.md

# ✅ 正确：未来新版本创建新目录
mkdir SchoolX4-35B-v1/   # Qwen4 第四次微调
```

### 保护机制

- **Git 层**：main 分支禁止 force push（GitHub Branch Protection）
- **文档层**：`SchoolX1.1-flash/STABILITY.md` 内部声明
- **README 层**：首页永久置顶"稳定目录链接"表格
- **Commit 层**：删除/重命名锁定目录的 PR **直接 reject**

---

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