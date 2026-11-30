# 安全策略

## 支持范围

| 版本 | 支持状态 |
|---|---|
| 1.0.x | ✅ 维护中 |

## 报告漏洞

如发现安全问题（提示词注入、越权、数据泄露、有害输出绕过等），请**不要**公开提 Issue，
发送邮件至维护者，或在 GitHub 使用 [Private vulnerability reporting](https://github.com/lihuagang33/SchoolX-8.2B/security/advisories/new)。

请在报告中包含：

1. 复现步骤与环境（Ollama / llama.cpp / transformers 版本）
2. 期望结果与实际结果
3. 影响评估

我们会在 7 个工作日内响应。

## 模型使用风险

- 本模型可能产生**事实性错误**，不得作为学校官方信息渠道；
- 不得用于医疗、法律、招生录取等高风险决策；
- 部署时建议增加输出审核与人工兜底。

## 依赖安全

建议定期执行：

```bash
pip install --upgrade -r requirements.txt
pip-audit
```