"""Gambar evaluasi tambahan (setara Gambar 6-17 paper): kurva Precision-Recall + AP, metrik per kelas,
perbandingan latih vs uji (Tabel 3 paper), dan confusion matrix. Semua fungsi menyimpan PNG."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from .visualization import _save  # noqa: E402


def average_precision_per_class(y_true: np.ndarray, scores: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    """AP one-vs-rest per kelas (None bila kelas tidak punya contoh positif/negatif)."""
    out: Dict[str, Any] = {}
    for c, name in enumerate(class_names):
        yb = (np.asarray(y_true) == c).astype(int)
        out[name] = None if yb.sum() in (0, len(yb)) else float(average_precision_score(yb, scores[:, c]))
    valid = [v for v in out.values() if v is not None]
    out["_macro"] = float(np.mean(valid)) if valid else None
    return out


def plot_pr_curves(y_true: np.ndarray, scores: np.ndarray, class_names: List[str], path,
                   title: str = "Kurva Precision-Recall (one-vs-rest)") -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    for c, name in enumerate(class_names):
        yb = (np.asarray(y_true) == c).astype(int)
        if yb.sum() in (0, len(yb)):
            continue
        p, r, _ = precision_recall_curve(yb, scores[:, c])
        ap = average_precision_score(yb, scores[:, c])
        ax.plot(r, p, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, path)


def plot_per_class_metrics(per_class: Dict[str, Dict[str, float]], path,
                           title: str = "Precision / Recall / F1 per kelas (test)") -> Path:
    names = list(per_class)
    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(names)), 4.8))
    for i, (key, lab) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]):
        vals = [per_class[n][key] for n in names]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(n={per_class[n]['support']})" for n in names], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Skor")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_train_vs_test(train_m: Dict[str, Any], test_m: Dict[str, Any], path,
                       title: str = "Latih vs Uji (setara Tabel 3 paper)") -> Path:
    keys = [("accuracy", "Akurasi"), ("precision_macro", "Precision\n(macro)"), ("recall_macro", "Recall\n(macro)"),
            ("f1_macro", "F1\n(macro)"), ("roc_auc_ovr_macro", "ROC-AUC")]
    x = np.arange(len(keys))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (m, lab) in enumerate([(train_m, "Latih"), (test_m, "Uji")]):
        vals = [(m.get(k) or 0.0) for k, _ in keys]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in keys])
    ax.set_ylim(0, 1.1)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)

def plot_class_counts(rows: List[Dict[str, Any]], class_names: List[str], path,
                      title: str = "Jumlah data per kelas yang digunakan") -> Path:
    """rows: dict per (split, kelas) berisi 'split','kelas','diambil','dicoba','terdeteksi' (terdeteksi=None bila tanpa deteksi)."""
    splits = []
    for r in rows:
        if r["split"] not in splits:
            splits.append(r["split"])
    x = np.arange(len(class_names))
    w = 0.8 / max(1, len(splits))
    has_det = any(r.get("terdeteksi") is not None for r in rows)
    fig, axes = plt.subplots(1, 2 if has_det else 1, figsize=(13 if has_det else 7.5, 4.8), squeeze=False)
    ax = axes[0, 0]
    for i, sp in enumerate(splits):
        vals = [next(r["diambil"] for r in rows if r["split"] == sp and r["kelas"] == n) for n in class_names]
        bars = ax.bar(x + (i - (len(splits) - 1) / 2) * w, vals, w, label=sp)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=8)
    ax.set_ylabel("Jumlah gambar")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    if has_det:
        ax2 = axes[0, 1]
        for i, sp in enumerate(splits):
            vals = []
            for n in class_names:
                r = next(r for r in rows if r["split"] == sp and r["kelas"] == n)
                vals.append(100.0 * r["terdeteksi"] / r["dicoba"] if r.get("terdeteksi") is not None and r["dicoba"] else 0.0)
            ax2.bar(x + (i - (len(splits) - 1) / 2) * w, vals, w, label=sp)
        ax2.set_xticks(x)
        ax2.set_xticklabels(class_names, fontsize=8)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Wajah terdeteksi (%)")
        ax2.set_title("Tingkat keberhasilan deteksi wajah per kelas")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.3)
    return _save(fig, path)