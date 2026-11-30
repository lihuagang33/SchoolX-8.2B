<#
.SYNOPSIS
    校验并重组 16-bit 权重分卷（Windows）。
.EXAMPLE
    .\reassemble.ps1 -Dir "E:\downloads"
#>
param(
    [string]$Dir = "."
)

$ErrorActionPreference = "Stop"
Push-Location $Dir
try {
    $sums = "SHA256SUMS"
    $tar = "schoolx-8.2b-merged-16bit.tar"
    if (-not (Test-Path $sums)) { throw "未找到 $sums，请与分卷一起下载" }

    Write-Host "[1/3] 校验分卷 ..." -ForegroundColor Cyan
    $expected = @{}
    Get-Content $sums | ForEach-Object {
        if ($_ -match '^([0-9a-fA-F]{64})\s+(.+)$') { $expected[$matches[2].Trim()] = $matches[1].ToLower() }
    }
    $parts = Get-ChildItem -Filter "schoolx-8.2b-merged-16bit.tar.part-*" | Sort-Object Name
    if (-not $parts) { throw "未找到任何分卷文件" }
    foreach ($p in $parts) {
        $h = (Get-FileHash $p.FullName -Algorithm SHA256).Hash.ToLower()
        if ($expected.ContainsKey($p.Name) -and $expected[$p.Name] -ne $h) {
            throw "校验失败: $($p.Name)"
        }
        Write-Host ("  OK {0}  {1:N1} GB" -f $p.Name, ($p.Length / 1GB)) -ForegroundColor Green
    }

    Write-Host "[2/3] 合并分卷 ..." -ForegroundColor Cyan
    if (Test-Path $tar) { Remove-Item $tar -Force }
    $out = [System.IO.File]::Create((Resolve-Path -LiteralPath ".").Path + "\" + $tar)
    try {
        foreach ($p in $parts) {
            $in = [System.IO.File]::OpenRead($p.FullName)
            try { $in.CopyTo($out) } finally { $in.Dispose() }
        }
    } finally { $out.Dispose() }

    Write-Host "[3/3] 解包 ..." -ForegroundColor Cyan
    tar.exe -xf $tar
    Write-Host "[DONE] 已解出到: qwen3vl-8b-merged-16bit/" -ForegroundColor Green
}
finally {
    Pop-Location
}