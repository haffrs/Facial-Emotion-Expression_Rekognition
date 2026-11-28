"""Metrik evaluasi: Accuracy, Precision, Recall, Macro/Weighted F1, ROC-AUC (OvR), Confusion Matrix."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve)

from .utils import CANONICAL_CLASSES


def fast_confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    idx = np.asarray(y_true, dtype=np.int64) * n_classes + np.asarray(y_pred, dtype=np.int64)
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 7) -> float:
    """Macro F1 cepat (numpy). Hanya kelas yang muncul di y_true yang dirata-ratakan (sama dengan sklearn labels=unique(y_true))."""
    cm = fast_confusion(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    denom = support + pred
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = support > 0
    return float(f1[present].mean()) if present.any() else 0.0


def roc_auc_ovr(y_true: np.ndarray, scores: np.ndarray, n_classes: int = 7) -> Dict[str, Any]:
    """ROC-AUC one-vs-rest per kelas memakai skor mentah (berbasis peringkat). Kelas yang tidak memiliki
    positif/negatif dilewati (AUC tidak terdefinisi)."""
    per_class: Dict[int, Optional[float]] = {}
    for c in range(n_classes):
        yb = (np.asarray(y_true) == c).astype(int)
        if yb.sum() == 0 or yb.sum() == len(yb):
            per_class[c] = None
        else:
            per_class[c] = float(roc_auc_score(yb, scores[:, c]))
    valid = [v for v in per_class.values() if v is not None]
    return {"per_class": per_class, "macro": float(np.mean(valid)) if valid else None,
            "n_valid_classes": len(valid)}


def roc_curves_ovr(y_true: np.ndarray, scores: np.ndarray, n_classes: int = 7) -> Dict[int, Dict[str, np.ndarray]]:
    out = {}
    for c in range(n_classes):
        yb = (np.asarray(y_true) == c).astype(int)
        if yb.sum() in (0, len(yb)):
            continue
        fpr, tpr, _ = roc_curve(yb, scores[:, c])
        out[c] = {"fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(yb, scores[:, c]))}
    return out


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int], scores: Optional[np.ndarray] = None,
                    n_classes: int = 7, class_names: Optional[List[str]] = None) -> Dict[str, Any]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    names = class_names or CANONICAL_CLASSES[:n_classes]
    labels = list(range(n_classes))
    res: Dict[str, Any] = {"n_samples": int(len(y_true)), "accuracy": float((y_true == y_pred).mean())}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        res[f"precision_{avg}"], res[f"recall_{avg}"], res[f"f1_{avg}"] = float(p), float(r), float(f)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    res["per_class"] = {names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                   "support": int(s[i])} for i in labels}
    res["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    if scores is not None:
        auc = roc_auc_ovr(y_true, scores, n_classes)
        res["roc_auc_ovr_macro"] = auc["macro"]
        res["roc_auc_per_class"] = {names[c]: v for c, v in auc["per_class"].items()}
        res["roc_auc_note"] = ("One-vs-rest per kelas dari skor keputusan mentah; "
                               f"{auc['n_valid_classes']}/{n_classes} kelas valid.")
    else:
        res["roc_auc_ovr_macro"] = None
        res["roc_auc_note"] = "Model tidak menyediakan skor kontinu."
    return res


def flat_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    """Ringkasan datar (untuk tabel CSV)."""
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted",
            "recall_weighted", "f1_weighted", "roc_auc_ovr_macro"]
    return {k: m.get(k) for k in keys}
