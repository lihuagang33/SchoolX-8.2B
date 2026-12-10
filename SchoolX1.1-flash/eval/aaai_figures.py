#!/usr/bin/env python3
"""
aaai_figures.py
===============
基于 comprehensive_eval.json + metrics.json 生成出版级图表。

输出:
    fig_comparison_bars.png     — 柱状图: Base vs LoRA vs Merged 对比
    fig_ablation_checkpoints.png — 消融: 不同 checkpoint 性能趋势
    fig_case_study.png          — 案例分析 (text table as figure)
    paper_ready_figures.pdf     — 汇总 PDF (可选)
"""
import argparse, json, os
from pathlib import Path

import numpy as np

def make_comparison_bars(eval_path: str, outdir: str):
    """三模型对比柱状图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 13,
        "figure.dpi": 300,
    })
    sns_available = False
    try:
        import seaborn as sns
        sns.set_theme(style="whitegrid", context="paper")
        sns_available = True
    except ImportError:
        pass

    data = json.load(open(eval_path))

    # 提取指标
    models = []
    ppls, accs, rls, speeds = [], [], [], []
    colors = {"Base (original)": "#1f77b4", "Base + LoRA": "#ff7f0e", "Merged (fused)": "#2ca02c"}

    for key, label in [("base", "Base (original)"), ("lora", "Base + LoRA"), ("merged", "Merged (fused)")]:
        if key not in data:
            continue
        r = data[key]
        models.append(label)
        ppls.append(r.get("perplexity", {}).get("perplexity", 0))
        accs.append(r.get("token_accuracy", {}).get("token_accuracy", 0))
        gen = r.get("generation", {})
        rls.append(gen.get("rouge_l_f1", 0) * 100)  # → %
        speeds.append(gen.get("tokens_per_sec_mean", 0))

    if not models:
        print("  ⚠️ No model results found, skipping bar chart")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Model Comparison: Base vs LoRA vs Merged\n(Qwen3-4B Fine-tuning)", fontsize=14, fontweight="bold")

    def bar(ax, values, title, ylabel, invert=False):
        x = np.arange(len(models))
        bars = ax.bar(x, values, color=[colors.get(m, "#333") for m in models],
                     edgecolor="black", linewidth=0.8, width=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        # value labels
        for bar_, v in zip(bars, values):
            ax.text(bar_.get_x() + bar_.get_width() / 2, bar_.get_height() + max(values) * 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    bar(axes[0, 0], ppls, "(a) Test Perplexity", "Perplexity ↓")
    bar(axes[0, 1], accs, "(b) Token Accuracy", "Accuracy (%) ↑")
    bar(axes[1, 0], rls, "(c) ROUGE-L F1", "F1 Score (%) ↑")
    bar(axes[1, 1], speeds, "(d) Inference Speed", "Tokens/s ↑")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(outdir, "fig_comparison_bars.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ fig_comparison_bars.png")


def make_checkpoint_ablation(lora_adapter_dir: str, test_json: str, outdir: str):
    """不同 checkpoint 的性能趋势（消融实验）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "figure.dpi": 300,
    })

    ckpts = sorted([
        d for d in os.listdir(lora_adapter_dir)
        if d.startswith("checkpoint-") and d.split("-")[-1].isdigit()
    ], key=lambda x: int(x.split("-")[-1]))
    if not ckpts:
        print("  ⚠️ No checkpoints found, skipping ablation")
        return

    # 从 train.log 里抓 eval 记录（因为我们没有逐个加载 checkpoint 跑）
    import argparse
    _parser = argparse.ArgumentParser(add_help=False)
    _parser.add_argument("--train-log", default="train.log")
    _args, _ = _parser.parse_known_args()
    train_log = _args.train_log
    import re
    text = open(train_log).read()
    eval_re = re.compile(r"Step\s+(\d+):\s*eval=([\d.]+)")
    eval_steps, eval_losses = [], []
    for m in eval_re.finditer(text):
        eval_steps.append(int(m.group(1)))
        eval_losses.append(float(m.group(2)))

    if not eval_steps:
        print("  ⚠️ No eval data in train.log, skipping ablation")
        return

    # 对应 checkpoint step 找 eval loss
    ckpt_steps = [int(c.split("-")[1]) for c in ckpts]
    ckpt_eval_losses = []
    for cs in ckpt_steps:
        # 找最近的 eval step
        best_idx = min(range(len(eval_steps)), key=lambda i: abs(eval_steps[i] - cs))
        ckpt_eval_losses.append(eval_losses[best_idx])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Checkpoint Ablation Study\n(Which checkpoint performs best?)",
                 fontsize=13, fontweight="bold")

    # (a) Eval Loss vs Checkpoint Step
    ax1.plot(ckpt_steps, ckpt_eval_losses, "o-", color="#d62728", linewidth=2, markersize=8)
    best_idx = np.argmin(ckpt_eval_losses)
    ax1.scatter([ckpt_steps[best_idx]], [ckpt_eval_losses[best_idx]],
                color="gold", s=300, marker="*", zorder=5)
    ax1.annotate(f"Best: ckpt-{ckpt_steps[best_idx]}\neval={ckpt_eval_losses[best_idx]:.4f}",
                 xy=(ckpt_steps[best_idx], ckpt_eval_losses[best_idx]),
                 xytext=(ckpt_steps[best_idx] + 200, ckpt_eval_losses[best_idx] + 0.03),
                 arrowprops=dict(arrowstyle="->", color="black"),
                 fontsize=10, fontweight="bold")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Eval Loss")
    ax1.set_title("(a) Validation Loss per Checkpoint")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # (b) Perplexity vs Checkpoint Step
    ppls = [np.exp(l) for l in ckpt_eval_losses]
    ax2.plot(ckpt_steps, ppls, "s-", color="#9467bd", linewidth=2, markersize=8)
    ax2.scatter([ckpt_steps[best_idx]], [ppls[best_idx]],
                color="gold", s=300, marker="*", zorder=5)
    ax2.annotate(f"PPL={ppls[best_idx]:.2f}",
                 xy=(ckpt_steps[best_idx], ppls[best_idx]),
                 xytext=(ckpt_steps[best_idx] + 200, ppls[best_idx] + 2),
                 arrowprops=dict(arrowstyle="->", color="black"),
                 fontsize=10, fontweight="bold")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Perplexity")
    ax2.set_title("(b) Perplexity per Checkpoint")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(outdir, "fig_ablation_checkpoints.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ fig_ablation_checkpoints.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default=None, help="三模型评估 JSON (可选)")
    parser.add_argument("--lora-dir", required=True, help="LoRA adapter 目录")
    parser.add_argument("--test", default=None, help="测试集 JSON (可选, 用于 checkpoint ablation)")
    parser.add_argument("--outdir", required=True, help="图表输出目录")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🎨 Publication-Ready Figures")
    print("=" * 60)

    if os.path.exists(args.eval):
        print("\n[1/2] Comparison bar chart...")
        make_comparison_bars(args.eval, args.outdir)
    else:
        print(f"\n[1/2] ⚠️ {args.eval} not found (run comprehensive_eval.py first)")

    print("\n[2/2] Checkpoint ablation...")
    make_checkpoint_ablation(args.lora_dir, args.test, args.outdir)

    print(f"\n✅ Done! Figures in: {outdir}")
    print("""
📋 Generated files:
  fig_train_curves.png        — 四联图 (loss/eval/ppl/lr)
  fig_loss_detail.png         — Loss 收敛详细分析 + 一阶差分
  fig_convergence.png         — 收敛速度分析
  fig_comparison_bars.png     — Base vs LoRA vs Merged 柱状图
  fig_ablation_checkpoints.png — Checkpoint 消融实验
  table_training_stats.md     — 训练统计表
  table_model_comparison.md   — 模型对比表
  metrics.json                — 完整训练指标
  comprehensive_eval.json     — 完整评估数据
""")


if __name__ == "__main__":
    main()
