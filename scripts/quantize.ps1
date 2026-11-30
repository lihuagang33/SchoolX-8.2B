<#
.SYNOPSIS
    将合并后的 HF 权重转换为 GGUF 并量化。
.DESCRIPTION
    依赖 llama.cpp 源码目录（需含 convert_hf_to_gguf.py 与编译好的 llama-quantize）。
    输出 f16 GGUF、mmproj 视觉投影、以及 Q4_K_M 量化版。
.EXAMPLE
    .\quantize.ps1 -ModelDir E:\models\qwen3vl-8b-merged-16bit -LlamaCppDir E:\llama.cpp -OutDir E:\models\gguf
#>
param(
    [Parameter(Mandatory = $true)][string]$ModelDir,
    [Parameter(Mandatory = $true)][string]$LlamaCppDir,
    [string]$OutDir = "./gguf",
    [string[]]$Quants = @("Q4_K_M"),
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ModelDir)) { throw "模型目录不存在: $ModelDir" }
$convert = Join-Path $LlamaCppDir "convert_hf_to_gguf.py"
if (-not (Test-Path -LiteralPath $convert)) { throw "缺少转换脚本: $convert" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$f16 = Join-Path $OutDir "schoolx-8.2b-f16.gguf"
$mmproj = Join-Path $OutDir "schoolx-8.2b-mmproj.gguf"

Write-Host "[1/3] 转换 f16 GGUF ..." -ForegroundColor Cyan
& $Python $convert $ModelDir --outtype f16 --outfile $f16
if ($LASTEXITCODE -ne 0) { throw "f16 转换失败" }

Write-Host "[2/3] 导出 mmproj 视觉投影 ..." -ForegroundColor Cyan
& $Python $convert $ModelDir --mmproj --outfile $mmproj
if ($LASTEXITCODE -ne 0) { throw "mmproj 导出失败（若为纯文本模型可忽略）" }

Write-Host "[3/3] 量化 ..." -ForegroundColor Cyan
$quantize = Get-ChildItem -LiteralPath $LlamaCppDir -Recurse -Filter "llama-quantize*.exe" -ErrorAction SilentlyContinue |
            Select-Object -First 1
if (-not $quantize) { throw "未找到 llama-quantize，可先用 cmake 编译 llama.cpp" }

foreach ($q in $Quants) {
    $dst = Join-Path $OutDir ("schoolx-8.2b-" + $q + ".gguf")
    Write-Host "  -> $q" -ForegroundColor Yellow
    & $quantize.FullName $f16 $dst $q
    if ($LASTEXITCODE -ne 0) { throw "量化失败: $q" }
}

Write-Host "`n[DONE] 产物：" -ForegroundColor Green
Get-ChildItem -LiteralPath $OutDir -Filter *.gguf |
    ForEach-Object { "  {0,-40} {1,8:N2} GB" -f $_.Name, ($_.Length / 1GB) }