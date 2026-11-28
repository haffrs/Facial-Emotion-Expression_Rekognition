"""Visualisasi hasil. Semua fungsi menyimpan PNG dan mengembalikan path."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from .metrics import roc_curves_ovr  # noqa: E402
from .utils import resolve_path  # noqa: E402


def _save(fig, path) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_confusion_matrix(cm: Sequence[Sequence[int]], class_names: List[str], path, normalize: bool = True,
                          title: str = "Confusion Matrix") -> Path:
    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(shown, annot=True, fmt=".2f" if normalize else ".0f", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax, cbar=True)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title + (" (dinormalisasi per baris)" if normalize else ""))
    return _save(fig, path)


def plot_roc_curves(y_true: np.ndarray, scores: np.ndarray, class_names: List[str], path,
                    title: str = "ROC One-vs-Rest") -> Path:
    curves = roc_curves_ovr(y_true, scores, len(class_names))
    fig, ax = plt.subplots(figsize=(7, 6))
    for c, d in curves.items():
        ax.plot(d["fpr"], d["tpr"], label=f"{class_names[c]} (AUC={d['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def plot_rfo_convergence(history: List[Dict[str, Any]], path, title: str = "Konvergensi RFO") -> Path:
    it = [h["iteration"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(it, [h["best_fitness"] for h in history], "o-", label="Terbaik")
    if all(h.get("mean_fitness") is not None for h in history):
        ax.plot(it, [h["mean_fitness"] for h in history], "s--", label="Rata-rata populasi")
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Macro-F1 (validation)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)


def plot_baseline_comparison(rows: List[Dict[str, Any]], path, metric: str = "f1_macro",
                             title: str = "Perbandingan Metode (test)") -> Path:
    names = [r["name"] for r in rows]
    vals = [r.get(metric) or 0.0 for r in rows]
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(rows)), 4.5))
    bars = ax.bar(names, vals, color=sns.color_palette("deep", len(rows)))
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(metric)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    return _save(fig, path)


def plot_class_distribution(counts_by_split: Dict[str, Sequence[int]], class_names: List[str], path,
                            title: str = "Distribusi Kelas FER2013") -> Path:
    splits = list(counts_by_split)
    x = np.arange(len(class_names))
    w = 0.8 / max(1, len(splits))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, s in enumerate(splits):
        ax.bar(x + i * w, counts_by_split[s], w, label=s)
    ax.set_xticks(x + w * (len(splits) - 1) / 2)
    ax.set_xticklabels(class_names, rotation=20)
    ax.set_ylabel("Jumlah gambar")
    ax.set_title(title)
    ax.legend()
    return _save(fig, path)


def plot_robustness(rows: List[Dict[str, Any]], path, metric: str = "f1_macro") -> Path:
    kinds = sorted({r["perturbation"] for r in rows if r["perturbation"] != "clean"})
    base = next((r[metric] for r in rows if r["perturbation"] == "clean"), None)
    fig, axes = plt.subplots(1, max(1, len(kinds)), figsize=(3.4 * max(1, len(kinds)), 3.8), squeeze=False)
    for ax, k in zip(axes[0], kinds):
        sub = [r for r in rows if r["perturbation"] == k]
        ax.plot([str(r["level"]) for r in sub], [r[metric] for r in sub], "o-")
        if base is not None:
            ax.axhline(base, color="gray", ls="--", lw=1, label="clean")
        ax.set_title(k)
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
    return _save(fig, path)
