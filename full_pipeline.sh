#!/bin/bash
# =============================================================================
# full_pipeline.sh — 训练+评测+图表+评估页+git 全自动编排
# 用法: bash full_pipeline.sh
# =============================================================================
# 设计思路:
#   1. run_training.sh 已经在后台独占 NPU 跑 5 配置
#   2. 这个脚本等 run_training.sh 的每一个 TRAINING_COMPLETE 出现
#      → 立刻抢占 NPU 评测该配置
#      → 评测完重绘 plot_results.py + gen_eval_html.py
#      → commit 到本地 git
#   3. 训练评测循环直到所有配置完成
# =============================================================================

set -o pipefail
WORKDIR=/workspace/schoolx1-vl
cd "$WORKDIR" || exit 1
PYTHON="$WORKDIR/venv/bin/python3"
EVAL_DIR="$WORKDIR/eval_results"
PLOTS_DIR="$WORKDIR/plots"
EVAL_HTML_DIR="$WORKDIR/evaluation"

# ---------- 配置列表 (和 run_training.sh 对齐) ----------
declare -A OUTPUT_MAP=(
    ["16_42"]="output/qwen3-4b-lora"
    ["16_123"]="output/qwen3-4b-lora-r16-s123"
    ["16_456"]="output/qwen3-4b-lora-r16-s456"
    ["8_42"]="output/qwen3-4b-lora-r8-s42"
    ["32_42"]="output/qwen3-4b-lora-r32-s42"
    ["64_42"]="output/qwen3-4b-lora-r64-s42"
)

# 已完成标记跟踪
declare -A DONE_EVAL
touch "$WORKDIR/.pipeline_eval_done" 2>/dev/null || :

# ---------- 等 TRAINING_COMPLETE ----------
wait_for_complete() {
    local out_dir="$1"
    local label="$2"
    local timeout_sec="${3:-7200}"  # 默认 2h
    local waited=0
    
    echo "⏳ 等待 $label 训练完成 (timeout=${timeout_sec}s)..."
    while [ $waited -lt $timeout_sec ]; do
        if [ -f "$out_dir/TRAINING_COMPLETE" ]; then
            echo "✅ $label TRAINING_COMPLETE 已落盘"
            return 0
        fi
        sleep 30
        waited=$((waited + 30))
        
        # 每 5min 打印状态
        if [ $((waited % 300)) -eq 0 ]; then
            local step=$(grep "^   step " "$WORKDIR/train_${label}.log" 2>/dev/null | tail -1 | awk '{print $2}')
            echo "   [$((waited/60))min] $label 当前 step: ${step:-?}"
        fi
    done
    echo "⏰ $label 等待超时, 放弃"
    return 1
}

# ---------- 评测一个配置 ----------
eval_one_model() {
    local rank="$1"
    local seed="$2"
    local label="${rank}_${seed}"
    local out_dir="${OUTPUT_MAP[$label]}"
    local model_name
    local extra_flag=""
    
    if [ "$rank" = "16" ] && [ "$seed" = "42" ]; then
        model_name="qwen3-4b-lora"
    else
        model_name="qwen3-4b-lora-r${rank}-s${seed}"
    fi
    
    echo ""
    echo "🔬 评测 $model_name ..."
    
    # 如果有 eval_results 了就跳过
    if [ -f "$EVAL_DIR/${model_name}.json" ]; then
        # 检查是不是已经有完整 4 benchmark
        local bench_count=$("$PYTHON" -c "
import json, os
p='$EVAL_DIR/${model_name}.json'
if os.path.exists(p):
    d=json.load(open(p))
    print(len([b for b,v in d.items() if 'error' not in v]))
else: print(0)
")
        if [ "$bench_count" -ge 3 ]; then
            echo "   📄 $model_name.json 已存在 ($bench_count benchmarks), 跳过评测"
            return 0
        fi
    fi
    
    unset LD_PRELOAD
    
    if [ "$rank" = "16" ] && [ "$seed" = "42" ]; then
        # 第一次: base + r16s42 一起评
        echo "   [special] 同时评 base (如果还没评完整)"
        "$WORKDIR/run_eval_after_training.sh" base --limit 50
    fi
    
    # 评测 adapter
    "$WORKDIR/run_eval_after_training.sh" "$model_name" --limit 50
    local rc=$?
    
    if [ $rc -eq 0 ]; then
        echo "✅ $model_name 评测完成"
        echo "$label" >> "$WORKDIR/.pipeline_eval_done"
    else
        echo "❌ $model_name 评测失败 rc=$rc"
    fi
    return $rc
}

# ---------- 刷新图表 + 评估页 + commit ----------
refresh_and_commit() {
    local msg="$1"
    
    echo ""
    echo "🎨 刷新图表 + 评估页 + git commit..."
    
    # Stage 4 图表
    "$PYTHON" "$WORKDIR/plot_results.py" 2>&1 | tail -5
    
    # 评估页
    "$PYTHON" "$WORKDIR/gen_eval_html.py" "$EVAL_DIR" "$EVAL_HTML_DIR" 2>&1 | tail -3
    
    # Git (只 commit 新增的 eval JSON)
    cd "$WORKDIR"
    git add "$EVAL_DIR/"*.json "$PLOTS_DIR/"*.pdf "$PLOTS_DIR/"*.png "$EVAL_HTML_DIR/index.html" 2>/dev/null
    local new_count=$(git diff --cached --name-only 2>/dev/null | wc -l)
    if [ "$new_count" -gt 0 ]; then
        git commit -m "$(cat <<EOF
eval: $msg

- plots/ 重新生成
- evaluation/index.html 刷新
- eval_results/*.json 新增
EOF
)" 2>&1 | tail -3
        echo "   📝 git commit OK ($new_count files)"
    else
        echo "   (没有新文件需要 commit)"
    fi
}

# ---------- 主循环 ----------
main_loop() {
    echo "=============================================="
    echo "🏁 full_pipeline  START  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=============================================="
    
    # 先评 base (如果还没完整)
    local base_count=$("$PYTHON" -c "
import json, os
p='$EVAL_DIR/base.json'
if os.path.exists(p):
    d=json.load(open(p))
    print(len([b for b,v in d.items() if 'error' not in v]))
else: print(0)
")
    if [ "$base_count" -lt 4 ]; then
        echo ""
        echo "📊 先补齐 base 评测..."
        eval_one_model "0" "0"  # base 用 rank=0 seed=0 占位
    fi
    
    # 对每个配置, 等 TRAINING_COMPLETE → 评测 → 刷新
    local configs=("16_123" "16_456" "8_42" "32_42" "64_42")
    
    for cfg in "${configs[@]}"; do
        local rank="${cfg%%_*}"
        local seed="${cfg##*_}"
        local out_dir="${OUTPUT_MAP[$cfg]}"
        
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "🎯 处理 r=$rank s=$seed"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        
        if wait_for_complete "$out_dir" "r${rank}s${seed}" 10800; then
            eval_one_model "$rank" "$seed"
            refresh_and_commit "complete r${rank} s${seed}"
        else
            echo "⚠️ 跳过 r${rank}s${seed} (训练未完成或超时)"
        fi
    done
    
    echo ""
    echo "=============================================="
    echo "🏁 full_pipeline  DONE  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=============================================="
}

# 支持 --now 参数: 立刻评当前已完成的所有模型, 不等训练
if [ "$1" = "--now" ]; then
    echo "⚡ --now 模式: 立刻评所有已完成的模型"
    
    # base
    local base_count=$("$PYTHON" -c "
import json, os
p='$EVAL_DIR/base.json'
if os.path.exists(p):
    d=json.load(open(p))
    print(len([b for b,v in d.items() if 'error' not in v]))
else: print(0)
")
    if [ "$base_count" -lt 4 ]; then
        "$WORKDIR/run_eval_after_training.sh" base --limit 50
    fi
    
    # 所有已完成的 LoRA
    for cfg in "16_42" "16_123" "16_456" "8_42" "32_42" "64_42"; do
        local rank="${cfg%%_*}"
        local seed="${cfg##*_}"
        local out_dir="${OUTPUT_MAP[$cfg]}"
        if [ -f "$out_dir/TRAINING_COMPLETE" ]; then
            echo "✅ r${rank}s${seed} 已完成, 评测中..."
            eval_one_model "$rank" "$seed"
        else
            echo "⏳ r${rank}s${seed} 训练未完成, 跳过"
        fi
    done
    
    refresh_and_commit "manual --now refresh"
    exit 0
fi

main_loop
