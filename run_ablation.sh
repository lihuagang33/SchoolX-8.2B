#!/bin/bash
# =============================================================================
# run_ablation.sh — LoRA rank 消融 + 多 seed 显著性检验 批量训练
# =============================================================================
# 用法:  bash run_ablation.sh          # 启动全部 (后台)
#       bash run_ablation.sh status    # 查看运行状态
#       bash run_ablation.sh stop      # 停止所有训练
#
# 并行策略: 同时跑 2 路, 一个结束自动补下一个
# 日志位置: /workspace/schoolx1-vl/train_r{RANK}_s{SEED}.log
# PID 文件: /workspace/schoolx1-vl/train_r{RANK}_s{SEED}.pid
# =============================================================================

set -o pipefail
WORKDIR=/workspace/schoolx1-vl
cd "$WORKDIR"

# ---------- 配置 ----------
MAX_PARALLEL=2       # 并行路数 (65GB HBM 可支持 2 个 4B 模型)
TRAIN_SCRIPT="train_lora.py"
PYTHON_BIN="$WORKDIR/venv/bin/python3"  # 绝对路径, 避开 source venv 在 eval+nohup 下的坑

# 训练清单: RANK, SEED (rank=16 seed=42 已完成, 跳过)
declare -a CONFIGS=(
    "8  42"    # 消融: rank=8
    "32 42"    # 消融: rank=32
    "64 42"    # 消融: rank=64
    "16 123"   # 多 seed: rank=16 seed=123
    "16 456"   # 多 seed: rank=16 seed=456
)

# ---------- 子命令 ----------
if [ "$1" = "status" ]; then
    echo "============================================"
    echo "📊 Ablation Training Status ($(date '+%H:%M:%S'))"
    echo "============================================"
    for cfg in "${CONFIGS[@]}"; do
        R=$(echo $cfg | awk '{print $1}')
        S=$(echo $cfg | awk '{print $2}')
        PID_FILE="train_r${R}_s${S}.pid"
        LOG_FILE="train_r${R}_s${S}.log"
        OUT_DIR="output/qwen3-4b-lora-r${R}-s${S}"
        
        if [ -f "$PID_FILE" ]; then
            PID=$(cat "$PID_FILE")
            if kill -0 "$PID" 2>/dev/null; then
                CUR_STEP=$(grep "^   step " "$LOG_FILE" 2>/dev/null | tail -1 | awk '{print $2}' | cut -d/ -f1)
                echo "  🔄 r=$R s=$S  PID=$PID  step=${CUR_STEP:-?}/4096  $(tail -1 "$LOG_FILE" 2>/dev/null | cut -c1-60)"
            else
                if [ -d "$OUT_DIR" ] && [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
                    echo "  ✅ r=$R s=$S  DONE ($(date -r "$OUT_DIR/TRAINING_COMPLETE" '+%m-%d %H:%M' 2>/dev/null || echo 'done'))"
                else
                    echo "  ⚠️  r=$R s=$S  PID=$PID 已退出 (查 $LOG_FILE)"
                fi
            fi
        else
            if [ -d "$OUT_DIR" ] && [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
                echo "  ✅ r=$R s=$S  DONE"
            else
                echo "  ⏳ r=$R s=$S  待启动"
            fi
        fi
    done
    echo "============================================"
    echo "NPU 状态:"
    npu-smi info 2>/dev/null | tail -6 || true
    exit 0
fi

if [ "$1" = "stop" ]; then
    echo "🛑 停止所有 ablation 训练..."
    for cfg in "${CONFIGS[@]}"; do
        R=$(echo $cfg | awk '{print $1}')
        S=$(echo $cfg | awk '{print $2}')
        PID_FILE="train_r${R}_s${S}.pid"
        if [ -f "$PID_FILE" ]; then
            PID=$(cat "$PID_FILE")
            if kill -0 "$PID" 2>/dev/null; then
                kill -TERM "$PID" 2>/dev/null && echo "  已发送 SIGTERM → r=$R s=$S PID=$PID"
            fi
        fi
    done
    sleep 5
    # 强制 kill
    for cfg in "${CONFIGS[@]}"; do
        R=$(echo $cfg | awk '{print $1}')
        S=$(echo $cfg | awk '{print $2}')
        PID_FILE="train_r${R}_s${S}.pid"
        if [ -f "$PID_FILE" ]; then
            PID=$(cat "$PID_FILE")
            if kill -0 "$PID" 2>/dev/null; then
                kill -9 "$PID" 2>/dev/null && echo "  已 kill -9 → r=$R s=$S PID=$PID"
            fi
        fi
    done
    echo "✅ 停止完成"
    exit 0
fi

# ---------- 前置检查 ----------
echo "============================================"
echo "🚀 Ablation Batch Training (AAAI/ACL Eval)"
echo "   Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "   Parallel: $MAX_PARALLEL"
echo "============================================"

if [ ! -f "$TRAIN_SCRIPT" ]; then echo "❌ 找不到 $TRAIN_SCRIPT"; exit 1; fi
if [ ! -d "venv" ]; then echo "❌ 找不到 venv"; exit 1; fi

# 检查 NPU 空闲
NPU_PROCS=$(npu-smi info 2>/dev/null | grep "Process id" -A 10 | grep -c "^[0-9]")
if [ "$NPU_PROCS" -gt 0 ]; then
    echo "⚠️  NPU 已有进程: $NPU_PROCS 个"
    npu-smi info 2>/dev/null | tail -15
    read -p "继续启动? [y/N] " CONFIRM
    [ "$CONFIRM" != "y" ] && echo "已取消" && exit 0
fi

# ---------- 启动函数 ----------
launch_one() {
    local RANK=$1
    local SEED=$2
    local LOG_FILE="train_r${RANK}_s${SEED}.log"
    local PID_FILE="train_r${RANK}_s${SEED}.pid"
    local OUT_DIR="output/qwen3-4b-lora-r${RANK}-s${SEED}"

    # 跳过已完成
    if [ -d "$OUT_DIR" ] && [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
        echo "  ⏭️  r=$RANK s=$SEED 已完成, 跳过"
        return 0
    fi
    # 跳过正在跑
    if [ -f "$PID_FILE" ]; then
        local PID=$(cat "$PID_FILE")
        if kill -0 "$PID" 2>/dev/null; then
            echo "  🔄 r=$RANK s=$SEED 正在跑 PID=$PID, 跳过"
            return 0
        fi
    fi

    echo "  🚀 启动 r=$RANK s=$SEED  (log: $LOG_FILE)"
    # 用 setsid 让 python 成为独立 session leader, 完全脱离父 shell (解决双层 nohup 秒退问题)
    setsid $PYTHON_BIN $TRAIN_SCRIPT --rank $RANK --seed $SEED > $LOG_FILE 2>&1 < /dev/null &
    local PID=$!
    echo $PID > "$PID_FILE"
    echo "     PID=$PID"
    sleep 2
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "     ❌ 启动失败! 查 $LOG_FILE"
        tail -10 "$LOG_FILE"
        return 1
    fi
    return 0
}

# ---------- 主循环: 并行池 ----------
echo ""
echo "📋 待执行配置 (共 ${#CONFIGS[@]}):"
for cfg in "${CONFIGS[@]}"; do
    R=$(echo $cfg | awk '{print $1}')
    S=$(echo $cfg | awk '{print $2}')
    echo "   - rank=$R  seed=$S"
done
echo ""

# 启动第一批 MAX_PARALLEL 个
LAUNCHED=0
for cfg in "${CONFIGS[@]}"; do
    [ $LAUNCHED -ge $MAX_PARALLEL ] && break
    R=$(echo $cfg | awk '{print $1}')
    S=$(echo $cfg | awk '{print $2}')
    launch_one $R $S && LAUNCHED=$((LAUNCHED + 1))
done

# 轮询: 谁先结束补谁
echo ""
echo "🔁 进入调度循环 (每 60s 检查一次)..."
COMPLETED=0
TOTAL=${#CONFIGS[@]}

while [ $COMPLETED -lt $TOTAL ]; do
    sleep 60
    COMPLETED=0
    RUNNING=0
    PENDING=0
    
    for cfg in "${CONFIGS[@]}"; do
        R=$(echo $cfg | awk '{print $1}')
        S=$(echo $cfg | awk '{print $2}')
        PID_FILE="train_r${R}_s${S}.pid"
        OUT_DIR="output/qwen3-4b-lora-r${R}-s${S}"
        
        if [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then
            COMPLETED=$((COMPLETED + 1))
        elif [ -f "$PID_FILE" ]; then
            PID=$(cat "$PID_FILE")
            if kill -0 "$PID" 2>/dev/null; then
                RUNNING=$((RUNNING + 1))
            else
                PENDING=$((PENDING + 1))  # 已退出待重启/跳过
            fi
        else
            PENDING=$((PENDING + 1))
        fi
    done
    
    echo "[$(date '+%H:%M:%S')] ✅=$COMPLETED  🔄=$RUNNING  ⏳=$PENDING"
    
    # 补启动
    if [ $RUNNING -lt $MAX_PARALLEL ] && [ $COMPLETED -lt $TOTAL ]; then
        for cfg in "${CONFIGS[@]}"; do
            R=$(echo $cfg | awk '{print $1}')
            S=$(echo $cfg | awk '{print $2}')
            OUT_DIR="output/qwen3-4b-lora-r${R}-s${S}"
            PID_FILE="train_r${R}_s${S}.pid"
            
            if [ -f "$OUT_DIR/TRAINING_COMPLETE" ]; then continue; fi
            if [ -f "$PID_FILE" ]; then
                PID=$(cat "$PID_FILE")
                if kill -0 "$PID" 2>/dev/null; then continue; fi
            fi
            
            CUR_RUNNING=0
            for c2 in "${CONFIGS[@]}"; do
                R2=$(echo $c2 | awk '{print $1}')
                S2=$(echo $c2 | awk '{print $2}')
                PF2="train_r${R2}_s${S2}.pid"
                if [ -f "$PF2" ]; then
                    P2=$(cat "$PF2")
                    kill -0 "$P2" 2>/dev/null && CUR_RUNNING=$((CUR_RUNNING + 1))
                fi
            done
            [ $CUR_RUNNING -ge $MAX_PARALLEL ] && break
            
            launch_one $R $S
            break
        done
    fi
done

echo ""
echo "============================================"
echo "🎉 全部 ${TOTAL} 个训练已完成! ($(date '+%Y-%m-%d %H:%M:%S'))"
echo "============================================"
echo ""
echo "📊 结果清单:"
for cfg in "${CONFIGS[@]}"; do
    R=$(echo $cfg | awk '{print $1}')
    S=$(echo $cfg | awk '{print $2}')
    OUT_DIR="output/qwen3-4b-lora-r${R}-s${S}"
    BEST=$(grep "NEW BEST" "train_r${R}_s${S}.log" 2>/dev/null | tail -1 | awk '{print $NF}')
    if [ -n "$BEST" ]; then
        echo "  r=$R s=$S  best_eval=$BEST  ✅"
    else
        echo "  r=$R s=$S  (check $OUT_DIR)"
    fi
done
echo ""
echo "✅ 下一步: 运行 bash run_ablation.sh status 查看, 然后进入评测阶段"
echo "============================================"
