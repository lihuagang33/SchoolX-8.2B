#!/usr/bin/env python3
"""
train_log_parser.py
===================
从 train.log 解析结构化训练指标 → metrics.json + 完整风格训练曲线。

Usage:
    python eval/train_log_parser.py --log train.log --outdir eval/results

输出 (完整评估标准):
    metrics.json         — 完整结构化数据
    fig_train_curves.png — Loss/Eval/LR/Perplexity 四联图 (2x2)
    fig_loss_detail.png  — 训练 Loss 收敛曲线 + EMA + 一阶差分
    fig_perplexity.png   — Test Perplexity 收敛曲线
    table_training_stats.md — 训练统计表 (A会格式)
"""
import argparse, json, os, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

def parse_train_log(log_path: str) -> dict:
    """解析 train.log，返回结构化指标字典。"""
    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    # --- 基础配置 ---
    cfg = {}
    m = re.search(r"模型:\s*(\S+)", text)
    if m: cfg["base_model"] = os.path.basename(m.group(1))
    m = re.search(r"params=([\d,]+)", text)
    if m: cfg["total_params"] = int(m.group(1).replace(",", ""))
    m = re.search(r"trainable params:\s*([\d,]+)\s*\|\|\s*all params:\s*([\d,]+)", text)
    if m:
        cfg["trainable_params"] = int(m.group(1).replace(",", ""))
        cfg["trainable_pct"] = round(cfg["trainable_params"] / cfg["total_params"] * 100, 4)
    m = re.search(r"train=(\d+)\s+batches", text)
    if m: cfg["train_batches"] = int(m.group(1))
    m = re.search(r"test=(\d+)\s+batches", text)
    if m: cfg["test_batches"] = int(m.group(1))

    # --- step-level loss & lr ---
    step_re = re.compile(r"^\s+step\s+(\d+)/(\d+)\s+loss=([\d.]+)\s+lr=([\d.eE+-]+)", re.MULTILINE)
    steps, losses, lrs = [], [], []
    for m in step_re.finditer(text):
        steps.append(int(m.group(1)))
        losses.append(float(m.group(3)))
        lrs.append(float(m.group(4)))
    cfg["total_steps"] = int(step_re.search(text).group(2)) if step_re.search(text) else 4096

    # --- eval ---
    eval_re = re.compile(r"Step\s+(\d+):\s*eval=([\d.]+)")
    eval_steps, eval_losses = [], []
    for m in eval_re.finditer(text):
        eval_steps.append(int(m.group(1)))
        eval_losses.append(float(m.group(2)))

    return {
        "config": cfg,
        "train": {"steps": steps, "losses": losses, "lrs": lrs},
        "eval": {"steps": eval_steps, "losses": eval_losses},
    }


def compute_convergence_stats(train_steps, train_losses, eval_steps, eval_losses) -> dict:
    """A会标准收敛性指标。"""
    stats = {}

    # Train loss 统计
    tl = np.array(train_losses)
    stats["train_loss"] = {
        "initial": float(tl[0]),
        "final": float(tl[-1]),
        "min": float(tl.min()),
        "max": float(tl.max()),
        "mean": float(tl.mean()),
        "std": float(tl.std()),
        "relative_drop_pct": float((tl[0] - tl[-1]) / tl[0] * 100),
        "convergence_ratio": float(tl[-1] / tl[0]),  # < 1 = 收敛
    }

    # 评估 loss 统计 (最关键!)
    el = np.array(eval_losses)
    if len(el) > 0:
        stats["eval_loss"] = {
            "initial": float(el[0]),
            "final": float(el[-1]),
            "best": float(el.min()),
            "best_step": int(eval_steps[int(el.argmax() == False if False else el.argmin())]),
            "mean": float(el.mean()),
            "std": float(el.std()),
            "relative_drop_pct": float((el[0] - el.min()) / el[0] * 100),
            "improvement_per_100_steps": float(
                (el[0] - el[-1]) / max(len(el) - 1, 1) * 100
            ),
        }
        # Perplexity = exp(loss)
        stats["perplexity"] = {
            "initial": float(np.exp(el[0])),
            "final": float(np.exp(el[-1])),
            "best": float(np.exp(el.min())),
            "best_step": int(eval_steps[el.argmin()]),
            "relative_drop_pct": float((np.exp(el[0]) - np.exp(el.min())) / np.exp(el[0]) * 100),
        }

        # 收敛速度: 达到 best+5% 需要多少 step
        threshold = el.min() * 1.05
        reach_idx = np.where(el <= threshold)[0]
        stats["convergence_speed"] = {
            "step_to_best_plus_5pct": int(eval_steps[reach_idx[0]]) if len(reach_idx) > 0 else None,
            "step_to_best": int(eval_steps[el.argmin()]),
            "total_eval_points": len(el),
        }
    else:
        stats["eval_loss"] = {}
        stats["perplexity"] = {}
        stats["convergence_speed"] = {}

    return stats


def ema(data, alpha=0.1):
    """指数移动平均 (EMA)。"""
    data = np.array(data, dtype=float)
    result = np.zeros_like(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
    return result


def make_figures(data: dict, outdir: str):
    """生成完整风格图表。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 标准配色
    COLORS = {
        "train": "#1f77b4",     # 蓝
        "train_ema": "#ff7f0e", # 橙
        "eval": "#d62728",      # 红
        "lr": "#2ca02c",        # 绿
        "grid": "#cccccc",
    }
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "legend.fontsize": 10,
        "figure.dpi": 150,
    })

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tr = data["train"]
    ev = data["eval"]
    cfg = data["config"]

    # --- 图1: 四联图 (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Training Dynamics — {cfg.get('base_model', 'Qwen3-4B')} LoRA Fine-tuning",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # (a) Train Loss
    ax = axes[0, 0]
    ax.plot(tr["steps"], tr["losses"], color=COLORS["train"], alpha=0.3, label="Raw")
    ax.plot(tr["steps"], ema(tr["losses"], 0.05), color=COLORS["train_ema"], linewidth=2, label="EMA")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Train Loss")
    ax.set_title("(a) Training Loss")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    # (b) Eval Loss + 最小值标注
    ax = axes[0, 1]
    ax.plot(ev["steps"], ev["losses"], color=COLORS["eval"], marker="o", markersize=4, linewidth=2, label="Eval")
    if len(ev["losses"]) > 0:
        best_idx = np.argmin(ev["losses"])
        ax.scatter([ev["steps"][best_idx]], [ev["losses"][best_idx]], color="gold", s=200, zorder=5, marker="*")
        ax.annotate(
            f"Best: {ev['losses'][best_idx]:.4f}",
            xy=(ev["steps"][best_idx], ev["losses"][best_idx]),
            xytext=(ev["steps"][best_idx] + 200, ev["losses"][best_idx] + 0.05),
            arrowprops=dict(arrowstyle="->", color="black"),
            fontsize=10, fontweight="bold",
        )
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Eval Loss")
    ax.set_title("(b) Validation Loss")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    # (c) Perplexity
    ax = axes[1, 0]
    ppl = np.exp(ev["losses"])
    ax.plot(ev["steps"], ppl, color="#9467bd", marker="o", markersize=4, linewidth=2)
    if len(ppl) > 0:
        best_idx = np.argmin(ppl)
        ax.scatter([ev["steps"][best_idx]], [ppl[best_idx]], color="gold", s=200, zorder=5, marker="*")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Perplexity (↓ lower is better)")
    ax.set_title("(c) Validation Perplexity")
    ax.grid(True, linestyle="--", alpha=0.5)

    # (d) Learning Rate Schedule
    ax = axes[1, 1]
    ax.plot(tr["steps"], tr["lrs"], color=COLORS["lr"], linewidth=2)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Learning Rate")
    ax.set_title("(d) Learning Rate Schedule")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outdir / "fig_train_curves.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ fig_train_curves.png")

    # --- 图2: Loss 收敛详细分析 (一阶差分) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("Loss Convergence Analysis", fontsize=14, fontweight="bold")

    ax1.plot(tr["steps"], tr["losses"], color=COLORS["train"], alpha=0.25, label="Train Loss (raw)")
    ax1.plot(tr["steps"], ema(tr["losses"], 0.05), color=COLORS["train_ema"], linewidth=2, label="Train Loss (EMA)")
    ax1.plot(ev["steps"], ev["losses"], color=COLORS["eval"], marker="s", markersize=5, linewidth=2, label="Eval Loss")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # 一阶差分: 看训练稳定性
    diff = np.diff(tr["losses"])
    ax2.bar(tr["steps"][1:], diff, color=np.where(diff < 0, "#2ca02c", "#d62728"), width=10, alpha=0.7)
    ax2.axhline(y=0, color="black", linewidth=0.5)
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Δ Loss")
    ax2.set_title("Training Stability (Loss First Difference)")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outdir / "fig_loss_detail.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ fig_loss_detail.png")

    # --- 图3: 收敛速度分析 ---
    if len(ev["losses"]) > 2:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(ev["steps"], ev["losses"], "o-", color=COLORS["eval"], linewidth=2, markersize=6)

        best = min(ev["losses"])
        ax.axhline(y=best, color="gold", linestyle="--", alpha=0.7, label=f"Best eval: {best:.4f}")
        ax.axhline(y=best * 1.05, color="orange", linestyle=":", alpha=0.7, label=f"Best +5%: {best * 1.05:.4f}")
        ax.fill_between(ev["steps"], 0, best * 1.05, alpha=0.15, color="green", label="Converged region")

        ax.set_xlabel("Training Step")
        ax.set_ylabel("Eval Loss")
        ax.set_title("Convergence Speed Analysis")
        ax.legend(frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        fig.savefig(outdir / "fig_convergence.png", bbox_inches="tight")
        plt.close(fig)
        print(f"  ✅ fig_convergence.png")


def make_table(stats: dict, cfg: dict, outdir: str):
    """输出完整风格训练统计表。"""
    lines = []
    lines.append("# Training Statistics\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| **Base Model** | {cfg.get('base_model', '-')} |")
    lines.append(f"| **Total Parameters** | {cfg.get('total_params', 0):,} |")
    lines.append(f"| **Trainable Parameters** | {cfg.get('trainable_params', 0):,} ({cfg.get('trainable_pct', 0):.2f}%) |")
    lines.append(f"| **LoRA Rank** | 16 |")
    lines.append(f"| **LoRA Alpha** | 32 |")
    lines.append(f"| **Total Training Steps** | {cfg.get('total_steps', 4096):,} |")
    lines.append(f"| **Train Batches** | {cfg.get('train_batches', 0):,} |")
    lines.append(f"| **Test Batches** | {cfg.get('test_batches', 0):,} |")
    lines.append("")

    if "train_loss" in stats:
        t = stats["train_loss"]
        lines.append("### Training Loss\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Initial | {t['initial']:.4f} |")
        lines.append(f"| Final | {t['final']:.4f} |")
        lines.append(f"| Minimum | {t['min']:.4f} |")
        lines.append(f"| Mean ± Std | {t['mean']:.4f} ± {t['std']:.4f} |")
        lines.append(f"| Relative Drop | {t['relative_drop_pct']:.1f}% |")
        lines.append("")

    if "eval_loss" in stats and stats["eval_loss"]:
        e = stats["eval_loss"]
        lines.append("### Validation Loss\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Initial | {e['initial']:.4f} |")
        lines.append(f"| Final | {e['final']:.4f} |")
        lines.append(f"| **Best** | **{e['best']:.4f}** |")
        lines.append(f"| Best At Step | {e.get('best_step', '?')} |")
        lines.append(f"| Relative Drop | {e['relative_drop_pct']:.1f}% |")
        lines.append("")

    if "perplexity" in stats and stats["perplexity"]:
        p = stats["perplexity"]
        lines.append("### Perplexity (↓ lower is better)\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Initial | {p['initial']:.2f} |")
        lines.append(f"| Final | {p['final']:.2f} |")
        lines.append(f"| **Best** | **{p['best']:.2f}** |")
        lines.append(f"| Relative Drop | {p['relative_drop_pct']:.1f}% |")
        lines.append("")

    if "convergence_speed" in stats and stats["convergence_speed"]:
        c = stats["convergence_speed"]
        lines.append("### Convergence Speed\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Step to Best | {c.get('step_to_best', '?')} |")
        lines.append(f"| Step to Best+5% | {c.get('step_to_best_plus_5pct', '?')} |")
        lines.append(f"| Total Eval Points | {c.get('total_eval_points', 0)} |")
        lines.append("")

    out_path = Path(outdir) / "table_training_stats.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✅ table_training_stats.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="训练日志路径 (train.log)")
    parser.add_argument("--outdir", required=True, help="评估输出目录")
    args = parser.parse_args()

    print("=" * 60)
    print("📊 Train Log Analyzer")
    print("=" * 60)

    # 1. 解析
    print("\n[1/4] Parsing train.log...")
    data = parse_train_log(args.log)
    print(f"  Train steps: {len(data['train']['steps'])}")
    print(f"  Eval points: {len(data['eval']['steps'])}")

    # 2. 收敛统计
    print("\n[2/4] Computing convergence statistics...")
    stats = compute_convergence_stats(
        data["train"]["steps"], data["train"]["losses"],
        data["eval"]["steps"], data["eval"]["losses"],
    )
    data["stats"] = stats

    # 3. 存 JSON
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # numpy → python native
    def clean(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj
    import json as _json
    _json.dump(data, open(outdir / "metrics.json", "w"), default=clean, indent=2)
    print(f"\n[3/4] Saved metrics.json")

    # 4. 图表 + 表格
    print("\n[4/4] Generating figures & tables...")
    make_figures(data, args.outdir)
    make_table(stats, data["config"], args.outdir)

    print("\n" + "=" * 60)
    print(f"✅ Done! All outputs in: {outdir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
