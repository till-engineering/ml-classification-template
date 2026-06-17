"""
Plot generator for the README.

Reads training history Excel files from results/ and evaluation file names,
then produces comparison plots saved to assets/plots/.

Run once after training is complete:
    python generate_plots.py
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
OUTPUT_DIR  = Path("assets/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour palette (one colour per model) ─────────────────────────────────────
PALETTE = {
    "EfficientNetB0": "#55A868",
    "ShuffleNetV2":   "#C44E52",
    "SqueezeNet_v1_1":"#8172B2",
}

# ── Known best results (extracted from evaluation Excel file names) ────────────
# Format: (AUC, F1, dataset_note)
BEST_RESULTS = {
    "EfficientNetB0":  (0.998, 0.987, "validation_simplified"),
    "ShuffleNetV2":    (1.000, 0.997, "validation_simplified"),
    "SqueezeNet_v1_1": (0.999, 0.991, "validation"),
}

# ── Training history file locations ───────────────────────────────────────────
# Map model key → relative path of the training history Excel file
HISTORY_FILES = {
    "EfficientNetB0":  RESULTS_DIR / "EfficientNet_B0" / "V01_simp" / "EfficientNetB0_training_history.xlsx",
    "ShuffleNetV2":    RESULTS_DIR / "ShuffleNetV2"   / "V01"      / "ShuffleNetV2_training_history.xlsx",
    "SqueezeNet_v1_1": RESULTS_DIR / "SqueezenetV1_1" / "V01"      / "SqueezeNet_v1_1_training_history.xlsx",
}


# ══════════════════════════════════════════════════════════════════════════════
# Helper
# ══════════════════════════════════════════════════════════════════════════════

def load_history(path: Path) -> pd.DataFrame | None:
    """Load the Training_History sheet from an Excel file. Returns None on error."""
    if not path.exists():
        print(f"  [SKIP] Not found: {path}")
        return None
    try:
        return pd.read_excel(path, sheet_name="Training_History")
    except Exception as e:
        print(f"  [WARN] Could not read {path}: {e}")
        return None


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure to assets/plots/ as a PNG."""
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  [OK] Saved → {path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 1 & 2 — Training curves (Accuracy + Loss)
# ══════════════════════════════════════════════════════════════════════════════

def plot_training_curves() -> None:
    print("\n[Training curves]")

    fig_acc, axes_acc = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig_loss, axes_loss = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for ax in axes_acc:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.grid(True, alpha=0.3)

    for ax in axes_loss:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)

    axes_acc[0].set_title("Training Accuracy")
    axes_acc[1].set_title("Validation Accuracy")
    axes_loss[0].set_title("Training Loss")
    axes_loss[1].set_title("Validation Loss")

    for model_name, history_path in HISTORY_FILES.items():
        df = load_history(history_path)
        if df is None:
            continue

        color = PALETTE.get(model_name, "gray")
        label = model_name.replace("_", " ")

        axes_acc[0].plot(df["epoch"], df["train_acc"], color=color, label=label)
        axes_acc[1].plot(df["epoch"], df["val_acc"],   color=color, label=label)
        axes_loss[0].plot(df["epoch"], df["train_loss"], color=color, label=label)
        axes_loss[1].plot(df["epoch"], df["val_loss"],   color=color, label=label)

    for ax in list(axes_acc) + list(axes_loss):
        ax.legend(fontsize=8)

    fig_acc.suptitle("Training & Validation Accuracy — Model Comparison", fontsize=13, fontweight="bold")
    fig_loss.suptitle("Training & Validation Loss — Model Comparison",     fontsize=13, fontweight="bold")

    fig_acc.tight_layout()
    fig_loss.tight_layout()

    save(fig_acc,  "training_accuracy.png")
    save(fig_loss, "training_loss.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 3 — Model comparison bar chart (AUC & F1)
# ══════════════════════════════════════════════════════════════════════════════

def plot_model_comparison() -> None:
    print("\n[Model comparison]")

    models  = list(BEST_RESULTS.keys())
    aucs    = [BEST_RESULTS[m][0] for m in models]
    f1s     = [BEST_RESULTS[m][1] for m in models]
    colors  = [PALETTE.get(m, "gray") for m in models]
    labels  = [m.replace("_", "\n") for m in models]

    x      = np.arange(len(models))
    width  = 0.35

    fig, (ax_auc, ax_f1) = plt.subplots(1, 2, figsize=(14, 5))

    # ---- AUC ----
    bars = ax_auc.bar(x, aucs, width=0.6, color=colors, edgecolor="white", linewidth=0.5)
    ax_auc.set_xticks(x)
    ax_auc.set_xticklabels(labels, fontsize=9)
    ax_auc.set_ylim(0.99, 1.001)
    ax_auc.set_ylabel("ROC-AUC")
    ax_auc.set_title("ROC-AUC by Model", fontweight="bold")
    ax_auc.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax_auc.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, aucs):
        ax_auc.text(bar.get_x() + bar.get_width() / 2, v + 0.0001,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # ---- F1 ----
    bars = ax_f1.bar(x, f1s, width=0.6, color=colors, edgecolor="white", linewidth=0.5)
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(labels, fontsize=9)
    ax_f1.set_ylim(0.97, 1.002)
    ax_f1.set_ylabel("F1 Score")
    ax_f1.set_title("F1 Score by Model", fontweight="bold")
    ax_f1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax_f1.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, f1s):
        ax_f1.text(bar.get_x() + bar.get_width() / 2, v + 0.0002,
                   f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Model Comparison — Best Checkpoint Results", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "model_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 4 — Accuracy progression (val acc vs epoch for all models with history)
# ══════════════════════════════════════════════════════════════════════════════

def plot_val_accuracy_progression() -> None:
    print("\n[Validation accuracy progression]")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.grid(True, alpha=0.3)

    for model_name, history_path in HISTORY_FILES.items():
        df = load_history(history_path)
        if df is None:
            continue
        color = PALETTE.get(model_name, "gray")
        label = model_name.replace("_", " ")
        ax.plot(df["epoch"], df["val_acc"], color=color, label=label, linewidth=2)

    ax.legend()
    ax.set_title("Validation Accuracy over Training Epochs", fontweight="bold")
    fig.tight_layout()
    save(fig, "val_accuracy_progression.png")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating README plots...")
    plot_training_curves()
    plot_model_comparison()
    plot_val_accuracy_progression()
    print(f"\nAll plots saved to: {OUTPUT_DIR.resolve()}")
