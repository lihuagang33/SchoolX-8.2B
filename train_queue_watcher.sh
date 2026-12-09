#!/bin/bash
# =============================================================================
# train_queue_watcher.sh — 动态 NPU 调度器 (AAAI/ACL 消融训练)
# =============================================================================
# 长寿命 Shell: poll NPU → claim pending 配置 → fork python → 监控完成 → 自退出
# 启动: 必须用 run_in_background=true (父 Shell 活, 子 python 活)
# =============================================================================

set -o pipefail
WORKDIR=/workspace/schoolx1-vl
cd "$WORKDIR" || exit 1

PYTHON="$WORKDIR/venv/bin/python3"
TRAIN_SCRIPT="$WORKDIR/train_lora.py"
QUEUE_DIR="$WORKDIR/output/train_queue"
POLL_INTERVAL=60

# 初始化队列目录
mkdir -p "$QUEUE_DIR"/{pending,running,done}

# 5 个消融配置 (rank=16 seed=42 已完成)
declare -a CONFIGS=(
    "8  42 rank=8 消融"
    "32 42 rank=32 消融"
    "64 42 rank=64 消融"
    "16 123 rank=16 seed=123 多seed显著性"
    "16 456 rank=16 seed=456 多seed显著性"
)

# 写入/恢复 pending
for cfg in "${CONFIGS[@]}"; do
    R=$(echo $cfg | awk '{print $1}')
    S=$(echo $cfg | awk '{print $2}')
    C=$(echo $cfg | cut -d' ' -f3-)
    OUT_DIR="$WORKDIR/output/qwen3-4b-lora-r${R}-s${S}"
    KEY="r${R}_s${S}"
    if [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
        [ ! -f "$QUEUE_DIR/done/$KEY" ] && echo "$R|$S|$C" > "$QUEUE_DIR/done/$KEY"
    elif [ ! -f "$QUEUE_DIR/running/$KEY" ] && [ ! -f "$QUEUE_DIR/done/$KEY" ]; then
        [ ! -f "$QUEUE_DIR/pending/$KEY" ] && echo "$R|$S|$C" > "$QUEUE_DIR/pending/$KEY"
    fi
done

# 打印启动信息
echo "=============================================="
echo "🐕 Train Queue Watcher  START  $(date '+%Y-%m-%d %H:%M:%S')"
echo "   PID=$$"
echo "=============================================="
echo "   pending=$(ls $QUEUE_DIR/pending/ 2>/dev/null | wc -l)"
echo "   running=$(ls $QUEUE_DIR/running/ 2>/dev/null | wc -l)"
echo "   done   =$(ls $QUEUE_DIR/done/    2>/dev/null | wc -l)"
echo "=============================================="

# ---------- 判断 NPU 是否空闲 ----------
# 方法: npu-smi info → 解析 HBM-Usage
# 阈值: HBM used < 10GB 视为空闲 (4B LoRA 训练峰值 ~22GB, 系统残留 ~3.5GB)
is_npu_idle() {
    local used_mb
    used_mb=$("$PYTHON" -c "
import subprocess, re
out = subprocess.check_output(['npu-smi','info'],stderr=subprocess.STDOUT).decode()
lines = out.split('\n')
for i,l in enumerate(lines):
    if 'HBM-Usage' in l and i+2 < len(lines):
        for p in lines[i+2].split():
            if '/' in p:
                try:
                    print(int(p.split('/')[0])); break
                except: pass
" 2>/dev/null)
    [ -z "$used_mb" ] && return 0  # 解析失败保守认为空闲
    [ "$used_mb" -lt 10000 ] && return 0 || return 1
}

# ---------- claim 下一个 pending ----------
claim_next() {
    local file
    file=$(ls $QUEUE_DIR/pending/ | head -1)
    [ -z "$file" ] && return 1
    
    local config="$QUEUE_DIR/pending/$file"
    local running="$QUEUE_DIR/running/$file"
    
    R=$(cat "$config" | cut -d'|' -f1)
    S=$(cat "$config" | cut -d'|' -f2)
    C=$(cat "$config" | cut -d'|' -f3)
    
    mv "$config" "$running"
    
    local LOG="$WORKDIR/train_r${R}_s${S}.log"
    local PID_FILE="$WORKDIR/train_r${R}_s${S}.pid"
    local OUT_DIR="$WORKDIR/output/qwen3-4b-lora-r${R}-s${S}"
    
    echo "[$(date '+%H:%M:%S')] 🚀 CLAIM r=$R s=$S — $C"
    echo "[$(date '+%H:%M:%S')]    log=$LOG  out=$OUT_DIR"
    
    # 在 watcher 进程组内 fork (父进程活着, 子 python 就不会被回收)
    "$PYTHON" "$TRAIN_SCRIPT" --rank "$R" --seed "$S" > "$LOG" 2>&1 &
    local pid=$!
    echo $pid > "$PID_FILE"
    echo "$pid" > "$running.pid"
    
    echo "[$(date '+%H:%M:%S')]    PID=$pid"
    
    # 5s 内必须存活, 否则视为启动失败
    sleep 5
    if ! kill -0 $pid 2>/dev/null; then
        echo "[$(date '+%H:%M:%S')] ❌ 启动失败! log 最后 8 行:"
        tail -8 "$LOG"
        mv "$running" "$config" 2>/dev/null
        rm -f "$running.pid" 2>/dev/null
        return 1
    fi
    
    echo "[$(date '+%H:%M:%S')]    ✅ 已在 NPU 上跑起来"
    return 0
}

# ---------- 监控 running ----------
monitor_running() {
    for file in $QUEUE_DIR/running/*; do
        [ -f "$file" ] || continue
        R=$(cat "$file" | cut -d'|' -f1)
        S=$(cat "$file" | cut -d'|' -f2)
        PID_FILE="$WORKDIR/train_r${R}_s${S}.pid"
        OUT_DIR="$WORKDIR/output/qwen3-4b-lora-r${R}-s${S}"
        
        if [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
            echo "[$(date '+%H:%M:%S')] 🎉 DONE r=$R s=$S"
            best=$(grep "NEW BEST" "$WORKDIR/train_r${R}_s${S}.log" 2>/dev/null | tail -1 | awk '{print $NF}')
            [ -n "$best" ] && echo "[$(date '+%H:%M:%S')]    📊 best_eval=$best"
            mv "$file" "$QUEUE_DIR/done/"
            rm -f "$PID_FILE" "$file.pid" 2>/dev/null
        elif [ -f "$PID_FILE" ] && ! kill -0 $(cat "$PID_FILE") 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] ⚠️  r=$R s=$S 已死但未完成! 查 log:"
            tail -5 "$WORKDIR/train_r${R}_s${S}.log"
        fi
    done
}

# ---------- 主循环 ----------
while true; do
    sleep $POLL_INTERVAL
    
    P=$(ls $QUEUE_DIR/pending/ 2>/dev/null | wc -l)
    R=$(ls $QUEUE_DIR/running/  2>/dev/null | wc -l)
    D=$(ls $QUEUE_DIR/done/     2>/dev/null | wc -l)
    
    [ "$R" -gt 0 ] && monitor_running
    
    if [ "$P" -gt 0 ] && [ "$R" -eq 0 ]; then
        if is_npu_idle; then
            echo "[$(date '+%H:%M:%S')] 📡 NPU 空闲 → claim"
            claim_next
        else
            echo "[$(date '+%H:%M:%S')] 📡 NPU 被占 → 等下轮"
        fi
    fi
    
    # 全完成 → 退出
    if [ "$P" -eq 0 ] && [ "$R" -eq 0 ]; then
        echo ""
        echo "=============================================="
        echo "🏁 WATCHER EXIT  $(date '+%H:%M:%S')"
        echo "   全部 ${D} 个配置完成 ✅"
        echo "=============================================="
        for f in $QUEUE_DIR/done/*; do
            [ -f "$f" ] || continue
            RK=$(cat "$f" | cut -d'|' -f1)
            SK=$(cat "$f" | cut -d'|' -f2)
            best=$(grep "NEW BEST" "$WORKDIR/train_r${RK}_s${SK}.log" 2>/dev/null | tail -1 | awk '{print $NF}')
            echo "   r=$RK s=$SK  best_eval=${best:-?}"
        done
        exit 0
    fi
    
    echo "[$(date '+%H:%M:%S')] pending=$P running=$R done=$D"
done
