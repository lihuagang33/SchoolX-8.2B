#!/bin/bash
# watch_training.sh v2 — 夜间守护, NPU 空闲才评测
WORKDIR=/workspace/schoolx1-vl
cd "$WORKDIR"
unset LD_PRELOAD
LOG_FILE="$WORKDIR/watch.log"
EVAL_LOG="$WORKDIR/watch_eval.log"
STATE_FILE="$WORKDIR/.watcher_state"
touch "$LOG_FILE" "$EVAL_LOG" "$STATE_FILE"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_FILE"; }
trap 'log "👁️ SIGTERM/SIGINT → exit"; exit 0' SIGTERM SIGINT

# 训练 PID: 1430929 (r16/s456). 如果死了说明 run_training.sh 接下一个配置了
TRAIN_PID=1430929

is_npu_free() {
    if kill -0 "$TRAIN_PID" 2>/dev/null; then
        return 1  # 训练占着
    fi
    local cnt=$(npu-smi info 2>&1 | grep -c "python3" || echo 0)
    [ "$cnt" -eq 0 ]
}
mark_done() { echo "$1" >> "$STATE_FILE"; }
is_done()  { grep -qxF "$1" "$STATE_FILE" 2>/dev/null; }

declare -A CONFIGS=(
    ["output/qwen3-4b-lora"]="qwen3-4b-lora"
    ["output/qwen3-4b-lora-r16-s123"]="qwen3-4b-lora-r16-s123"
    ["output/qwen3-4b-lora-r16-s456"]="qwen3-4b-lora-r16-s456"
    ["output/qwen3-4b-lora-r8-s42"]="qwen3-4b-lora-r8-s42"
    ["output/qwen3-4b-lora-r32-s42"]="qwen3-4b-lora-r32-s42"
    ["output/qwen3-4b-lora-r64-s42"]="qwen3-4b-lora-r64-s42"
)

do_eval_and_refresh() {
    local model="$1" label="$2"
    log "🧪 [$label] eval start"
    unset LD_PRELOAD
    /bin/bash "$WORKDIR/run_eval_after_training.sh" "$model" --limit 50 >> "$EVAL_LOG" 2>&1
    local rc=$?
    [ $rc -ne 0 ] && { log "❌ [$label] eval fail rc=$rc"; return 1; }
    log "✅ [$label] eval done"
    "$WORKDIR/venv/bin/python3" "$WORKDIR/plot_results.py" >> "$EVAL_LOG" 2>&1 && log "🎨 plots"
    "$WORKDIR/venv/bin/python3" "$WORKDIR/gen_eval_html.py" "$WORKDIR/eval_results" "$WORKDIR/evaluation" >> "$EVAL_LOG" 2>&1 && log "🌐 html"
    cd "$WORKDIR"
    git add eval_results/*.json plots/*.pdf plots/*.png plots/*.csv evaluation/index.html .gitignore watch_training.sh run_eval_after_training.sh plot_results.py gen_eval_html.py eval_benchmarks.py train_lora.py run_training.sh 2>/dev/null
    local nc=$(git diff --cached --name-only 2>/dev/null | wc -l)
    if [ "$nc" -gt 0 ]; then
        git commit -m "nightly: $label" 2>&1 | tail -1 >> "$LOG_FILE"
        log "📝 git commit ($nc files)"
    fi
}

log "👁️ watcher v2 START PID=$$ TRAIN_PID=$TRAIN_PID"
CYCLE=0
while true; do
    CYCLE=$((CYCLE+1))
    if [ $((CYCLE % 20)) -eq 0 ]; then
        if kill -0 "$TRAIN_PID" 2>/dev/null; then
            local s=$(grep "^   step " "$WORKDIR/train_r16_s456.log" 2>/dev/null | tail -1 | awk '{print $2}')
            local hbm=$(npu-smi info 2>&1 | grep python3 | awk '{print $5}' | head -1)
            log "💓 #$CYCLE train alive step=${s:-?}/4096 HBM=${hbm:-?}MB"
        else
            log "💓 #$CYCLE train PID=$TRAIN_PID DEAD — checking next config..."
            # 训练 PID 死了, 可能 run_training.sh 接了下一个配置
            # 我们不知道新的 PID, 但等一下让 run_training.sh 启动新 python
            # 下次循环 is_npu_free 会自动检测
        fi
    fi
    # base 补齐 (如果 NPU 空闲)
    local bc=$("$WORKDIR/venv/bin/python3" -c "
import json, os
p='$WORKDIR/eval_results/base.json'
if os.path.exists(p):
    d=json.load(open(p))
    print(len([b for b,v in d.items() if 'error' not in v]))
else: print(0)
" 2>/dev/null)
    if [ "${bc:-0}" -lt 4 ] && ! is_done "base_full" && is_npu_free; then
        log "📊 NPU free, base ${bc}/4 → eval"
        do_eval_and_refresh "base" "base_full" && mark_done "base_full"
    fi
    # LoRA 各配置
    for out_dir in "${!CONFIGS[@]}"; do
        model="${CONFIGS[$out_dir]}"
        if [ -f "$WORKDIR/$out_dir/TRAINING_COMPLETE" ] && ! is_done "$model"; then
            if is_npu_free; then
                log "🎉 $model COMPLETE + NPU free → eval"
                do_eval_and_refresh "$model" "$model" && mark_done "$model"
            elif [ $((CYCLE % 10)) -eq 0 ]; then
                log "⏳ $model COMPLETE but NPU busy, wait..."
            fi
        fi
    done
    sleep 30
done
