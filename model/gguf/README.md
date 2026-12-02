# GGUF 权重放置目录

本目录**不包含**模型权重（`.gguf` 已在 `.gitignore` 中排除），请从以下渠道获取：

## 方式一：Ollama Registry（推荐）

```bash
ollama pull 15594690433/schoolx-8.2b
```

无需手动放置文件，Ollama 会自行管理。

## 方式二：手动下载

| 文件 | 体积 | 下载地址 |
|---|---|---|
| `schoolx-8.2b-Q4_K_M.gguf` | 4.68 GB | Ollama Registry（`schoolx-8.2b`） |
| `schoolx-8.2b-v2-Q4_K_M.gguf` | 4.7 GB | Ollama Registry（`schoolx-8.2b-v2`） |
| `schoolx-8.2b-mmproj.gguf` | 1.08 GB | GitHub Release |

> f16 GGUF（15.26 GB）本项目**不发布**，需要时可用 `docs/03-quantization.md` 的流程自行转换。

下载后放至本目录，目录结构应为：

```
model/gguf/
├── schoolx-8.2b-Q4_K_M.gguf
└── schoolx-8.2b-mmproj.gguf
```

然后构建：

```bash
ollama create schoolx-8.2b -f model/Modelfile
```

## 校验

每个文件都提供 SHA256，见 Release 页面的 `SHA256SUMS`：

```bash
sha256sum -c SHA256SUMS
```

Windows：

```powershell
Get-FileHash .\schoolx-8.2b-Q4_K_M.gguf -Algorithm SHA256
```