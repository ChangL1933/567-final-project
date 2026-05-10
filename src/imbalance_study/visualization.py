from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _prepare_labels(summary: pd.DataFrame) -> list[str]:
    return [str(name).replace("_", "\n") for name in summary["experiment"].tolist()]


def _save_metric_barplot(
    summary: pd.DataFrame,
    metric: str,
    output_dir: Path,
) -> Path:
    plot_df = summary.sort_values(by=metric, ascending=False).reset_index(drop=True)
    labels = _prepare_labels(plot_df)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(plot_df)), plot_df[metric], color="#2f6c8f")
    ax.set_xticks(range(len(plot_df)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} by experiment")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, value in zip(bars, plot_df[metric]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(value + 0.015, 0.98),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    output_path = output_dir / f"{metric}_bar.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_precision_recall_scatter(summary: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"logreg": "#d97706", "mlp": "#2563eb"}

    for _, row in summary.iterrows():
        ax.scatter(
            row["recall"],
            row["precision"],
            s=90,
            color=colors.get(str(row["model"]), "#4b5563"),
            alpha=0.85,
        )
        ax.text(
            row["recall"] + 0.008,
            row["precision"] + 0.008,
            str(row["experiment"]),
            fontsize=8,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall tradeoff by experiment")
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    output_path = output_dir / "precision_recall_scatter.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_summary_plots(summary: pd.DataFrame, plot_dir: str | Path) -> list[Path]:
    output_dir = Path(plot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = [
        _save_metric_barplot(summary, "f1", output_dir),
        _save_metric_barplot(summary, "pr_auc", output_dir),
        _save_precision_recall_scatter(summary, output_dir),
    ]
    return saved
