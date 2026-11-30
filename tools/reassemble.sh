#!/usr/bin/env bash
# ============================================================
# reassemble.sh — 校验并重组 16-bit 权重分卷
#
# 用法:
#   ./reassemble.sh <分卷所在目录>
#   ./reassemble.sh                       # 默认当前目录
# ============================================================
set -euo pipefail

DIR="${1:-.}"
cd "$DIR"

SUMS="SHA256SUMS"
TAR="schoolx-8.2b-merged-16bit.tar"

if [[ ! -f "$SUMS" ]]; then
  echo "[ERROR] 未找到 $SUMS，请与分卷一起下载" >&2
  exit 1
fi

echo "[1/3] 校验分卷 ..."
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c "$SUMS" --ignore-missing
else
  shasum -a 256 -c "$SUMS"
fi

echo "[2/3] 合并分卷 ..."
cat schoolx-8.2b-merged-16bit.tar.part-* > "$TAR"

echo "[3/3] 解包 ..."
tar -xf "$TAR"

echo "[DONE] 已解出到: qwen3vl-8b-merged-16bit/"
du -sh qwen3vl-8b-merged-16bit 2>/dev/null || true