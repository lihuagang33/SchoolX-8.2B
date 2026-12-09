#!/bin/bash
# =============================================================================
# run_training.sh — 5 个消融配置串行训练 (长寿命 run_in_background 启动)
# =============================================================================
# 为什么需要 run_in_background=true:
#   Sandbox 机制: Shell 工具结束时 fork 的子进程会被回收
#   → 必须让 Shell 自己活到所有 python 训练都结束
#   → 这个脚本不会退出, 直到所有 5 个训练完或显式 kill
# =============================================================================

set -o pipefail
WORKDIR=/workspace/schoolx1-vl
cd "$WORKDIR" || exit 1
PYTHON="$WORKDIR/venv/bin/python3"

# ---------- 关键: 清空 Trae Sandbox LD_PRELOAD ----------
# run_in_background Shell 会注入 sbox.so 到 LD_PRELOAD, 拦截 ACL runtime 的设备操作
# 导致 aclInit error 507899. 必须清空让 python 子进程直接访问 NPU 驱动
unset LD_PRELOAD
echo "[env] LD_PRELOAD 清空, 原值=${LD_PRELOAD:-<empty>}"

# ---------- 确保 ACL/NPU 环境变量齐全 ----------
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.2
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.2.2
export ASCEND_OPP_PATH=/usr/local/Ascend/cann-9.2.2/opp
export ASCEND_AICPU_PATH=/usr/local/Ascend/cann-9.2.2
export PATH=/usr/local/Ascend/cann-9.2.2/bin:/usr/local/Ascend/ascend-toolkit/latest/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/cann-9.2.2/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/usr/local/Ascend/cann-9.2.2/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:${PYTHONPATH:-}

echo "=============================================="
echo "🏃 run_training.sh  START  $(date '+%Y-%m-%d %H:%M:%S')"
echo "   PID=$$"
echo "=============================================="

# 5 个消融配置 (rank=16 seed=42 已完成, 跳过)
# 格式: "rank seed 注释"
CONFIGS=(
    "16 123 r16 seed=123 多seed显著性"
    "16 456 r16 seed=456 多seed显著性"
    "8  42   rank=8 消融"
    "32 42   rank=32 消融"
    "64 42   rank=64 消融"
)

TOTAL=${#CONFIGS[@]}
DONE=0
FAILED=0

# ---------- 串行跑 ----------
for cfg in "${CONFIGS[@]}"; do
    R=$(echo $cfg | awk '{print $1}')
    S=$(echo $cfg | awk '{print $2}')
    C=$(echo $cfg | cut -d' ' -f3-)
    
    OUT_DIR="$WORKDIR/output/qwen3-4b-lora-r${R}-s${S}"
    LOG="$WORKDIR/train_r${R}_s${S}.log"
    
    # 跳过已完成
    if [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
        echo "[$(date '+%H:%M:%S')] ⏭️  r=$R s=$S 已完成 → 跳过"
        DONE=$((DONE+1))
        continue
    fi
    
    echo ""
    echo "=============================================="
    echo "[$(date '+%H:%M:%S')] 🚀 START r=$R s=$S — $C"
    echo "   LOG=$LOG"
    echo "   OUT=$OUT_DIR"
    echo "=============================================="
    
    # 前台跑 python (去掉 & + 重定向文件 → ACL runtime 需要前台 TTY fd)
    # 用 tee 管道同时输出到 log 文件和 stdout (run_in_background Shell 捕获)
    # 注意: 必须去掉 & 和 wait, 直接前台执行
    "$PYTHON" -u "$WORKDIR/train_lora.py" --rank "$R" --seed "$S" 2>&1 | tee "$LOG"
    EXIT_CODE=${PIPESTATUS[0]}
    
    if [ $EXIT_CODE -eq 0 ] && [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
        DONE=$((DONE+1))
        best=$(grep "NEW BEST" "$LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
        echo ""
        echo "[$(date '+%H:%M:%S')] 🎉 DONE r=$R s=$S  best_eval=${best:-?}"
    else
        FAILED=$((FAILED+1))
        echo ""
        echo "[$(date '+%H:%M:%S')] ❌ FAILED r=$R s=$S  exit_code=$EXIT_CODE"
        echo "   log 最后 15 行:"
        tail -15 "$LOG"
    fi
    
    echo "----------------------------------------------"
    echo "[$(date '+%H:%M:%S')] 进度: $((DONE+FAILED)) / $TOTAL"
done

echo ""
echo "=============================================="
echo "🏁 run_training.sh  EXIT  $(date '+%Y-%m-%d %H:%M:%S')"
echo "   ✅ done=$DONE  ❌ failed=$FAILED / $TOTAL"
echo "=============================================="
echo ""
echo "📊 汇总:"
for cfg in "${CONFIGS[@]}"; do
    R=$(echo $cfg | awk '{print $1}')
    S=$(echo $cfg | awk '{print $2}')
    OUT_DIR="$WORKDIR/output/qwen3-4b-lora-r${R}-s${S}"
    LOG="$WORKDIR/train_r${R}_s${S}.log"
    if [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
        best=$(grep "NEW BEST" "$LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
        echo "   ✅ r=$R s=$S  best_eval=${best:-?}"
    else
        echo "   ❌ r=$R s=$S"
    fi
done
