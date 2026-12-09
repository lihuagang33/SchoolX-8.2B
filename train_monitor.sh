#!/bin/bash
# ============================================
# train_monitor.sh - 后台监控训练，跑完自动收尾
# ============================================
# 启动方式:
#   nohup bash train_monitor.sh > /workspace/schoolx1-vl/monitor.log 2>&1 &
# 查看:
#   tail -f /workspace/schoolx1-vl/monitor.log
# ============================================

TRAIN_PID=$(cat /workspace/schoolx1-vl/train.pid)
LOG_FILE="/workspace/schoolx1-vl/train.log"
OUTPUT_DIR="/workspace/schoolx1-vl/output/qwen3-4b-lora"
MERGED_DIR="/workspace/schoolx1-vl/output/qwen3-4b-merged"

echo "============================================" | tee -a "$LOG_FILE"
echo "👀 train_monitor.sh 启动" | tee -a "$LOG_FILE"
echo "   监控 PID=$TRAIN_PID" | tee -a "$LOG_FILE"
echo "   日志: $LOG_FILE" | tee -a "$LOG_FILE"
echo "   $(date)" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"

PREV_STEP=0
CHECK_INTERVAL=120  # 每 2 分钟检查一次

while true; do
    # 1. 训练还活着吗？
    if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
        echo "" | tee -a "$LOG_FILE"
        echo "============================================" | tee -a "$LOG_FILE"
        echo "⏰ $(date '+%Y-%m-%d %H:%M:%S') 训练进程已退出!" | tee -a "$LOG_FILE"
        
        # 看日志最后有没有 "🎉 训练完全结束"
        if grep -q "训练完全结束\|训练完成\|TRAINING_COMPLETE" "$LOG_FILE" 2>/dev/null; then
            echo "✅ 训练正常完成!" | tee -a "$LOG_FILE"
            TRAIN_OK=true
        else
            echo "⚠️  训练可能异常退出，检查最后日志:" | tee -a "$LOG_FILE"
            tail -20 "$LOG_FILE" | tee -a "$LOG_FILE"
            TRAIN_OK=false
        fi
        break
    fi
    
    # 2. 当前 step
    CUR_STEP=$(grep "^   step " "$LOG_FILE" 2>/dev/null | tail -1 | awk '{print $2}' | cut -d/ -f1)
    if [ -n "$CUR_STEP" ] && [ "$CUR_STEP" != "$PREV_STEP" ]; then
        PREV_STEP=$CUR_STEP
        P=$(( CUR_STEP * 100 / 4096 ))
        ELAPSED=$(ps -p "$TRAIN_PID" -o etime= | xargs)
        # 估算剩余
        REMAIN=$(( 4096 - CUR_STEP ))
        ETA_MIN=$(( REMAIN * 8 / 60 ))
        ETA_H=$(( ETA_MIN / 60 ))
        ETA_M=$(( ETA_MIN % 60 ))
        
        echo "[$(date '+%H:%M:%S')] step $CUR_STEP/4096 ($P%)  已跑 ${ELAPSED:-?}  预计剩余 ~${ETA_H}h${ETA_M}m" | tee -a "$LOG_FILE"
    fi
    
    sleep $CHECK_INTERVAL
done

# ============================================
# 收尾阶段
# ============================================

echo "" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"
echo "📦 开始收尾..." | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"

# 3. 检查 LoRA adapter
echo "" | tee -a "$LOG_FILE"
echo "[1/3] 检查 LoRA adapter..." | tee -a "$LOG_FILE"
if [ -f "$OUTPUT_DIR/adapter_config.json" ] && [ -f "$OUTPUT_DIR/adapter_model.safetensors" ]; then
    echo "   ✅ adapter_config.json + adapter_model.safetensors 齐全" | tee -a "$LOG_FILE"
    ls -lh "$OUTPUT_DIR/adapter_model.safetensors" | tee -a "$LOG_FILE"
else
    echo "   ❌ LoRA adapter 不完整!" | tee -a "$LOG_FILE"
fi

# 4. Checkpoints
echo "" | tee -a "$LOG_FILE"
echo "[2/3] Checkpoints 清单:" | tee -a "$LOG_FILE"
find "$OUTPUT_DIR" -maxdepth 1 -type d -name "checkpoint-*" | sort | tee -a "$LOG_FILE"

# 5. Merged model
echo "" | tee -a "$LOG_FILE"
echo "[3/3] Merged model:" | tee -a "$LOG_FILE"
if [ -d "$MERGED_DIR" ] && [ -f "$MERGED_DIR/model.safetensors.index.json" ]; then
    echo "   ✅ merged model 已存在 ($(du -sh "$MERGED_DIR" | cut -f1))" | tee -a "$LOG_FILE"
else
    echo "   ⚠️  merged model 不存在，建议跑: python merge_lora.py" | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"
echo "🎉 全部完成！服务器可以关了" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "--- 带回家的东西 ---" | tee -a "$LOG_FILE"
echo "  ① scp -r server:$MERGED_DIR ~/schoolx1-vl/" | tee -a "$LOG_FILE"
echo "  ② scp -r server:/workspace/schoolx1-vl/deploy ~/schoolx1-vl/" | tee -a "$LOG_FILE"
echo "  ③ (可选) scp -r server:$OUTPUT_DIR ~/schoolx1-vl/" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "--- 本地 GTX 750 ---" | tee -a "$LOG_FILE"
echo "  python deploy/setup_local.py" | tee -a "$LOG_FILE"
echo "  python deploy/autoawq_quantize.py --model qwen3-4b-merged --output qwen3-4b-awq" | tee -a "$LOG_FILE"
echo "  python deploy/server.py --model qwen3-4b-awq --port 8000" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"
