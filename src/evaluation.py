"""Evaluasi model dan uji ketahanan (robustness). Evaluasi TEST hanya dipanggil setelah parameter final ditetapkan."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from .metrics import compute_metrics, flat_metrics
from .utils import get_logger, resolve_path, save_json

log = get_logger("fer.evaluation")


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    pred = np.argmax(scores, axis=1)
    return compute_metrics(y_true, pred, scores=scores, n_classes=len(class_names), class_names=class_names)


def evaluate_wkelm(model, X: np.ndarray, y: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    scores = model.decision_function(X)
    m = evaluate_scores(y, scores, class_names)
    if getattr(model, "supports_proba", False):
        proba = model.predict_proba(X)
        m["mean_confidence"] = float(proba.max(1).mean())
        m["probability_note"] = "Pseudo-probabilitas: softmax(skor/T) dengan T dari validation (temperature scaling)."
    return m


def evaluate_adapter(adapter, X: np.ndarray, y: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    return evaluate_scores(y, adapter.scores(X), class_names)


def save_metrics(metrics: Dict[str, Any], out_dir: str | Path, name: str) -> Path:
    """Simpan metrik penuh (JSON)."""
    return save_json(metrics, resolve_path(out_dir) / f"{name}.json")


def save_table(rows: List[Dict[str, Any]], out_path: str | Path) -> Path:
    import pandas as pd

    p = resolve_path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def results_subdir(cfg: Dict[str, Any], mode: str) -> Path:
    name = {"full": "replikasi_penuh", "subsample": "replikasi_subsampel"}[mode]
    p = resolve_path(cfg["paths"]["results_dir"]) / name
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- perturbasi (robustness)
def perturb_brightness(img: np.ndarray, offset: float, rng=None) -> np.ndarray:
    return np.clip(img.astype(np.float32) + offset, 0, 255).astype(np.uint8)


def perturb_contrast(img: np.ndarray, factor: float, rng=None) -> np.ndarray:
    mean = img.astype(np.float32).mean()
    return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)


def perturb_occlusion(img: np.ndarray, frac: float, rng: np.random.RandomState) -> np.ndarray:
    """Kotak hitam (sisi = frac * sisi gambar) pada posisi acak (seeded)."""
    out = img.copy()
    H, W = out.shape[:2]
    s = max(1, int(round(frac * min(H, W))))
    y0 = rng.randint(0, max(1, H - s + 1))
    x0 = rng.randint(0, max(1, W - s + 1))
    out[y0:y0 + s, x0:x0 + s] = 0
    return out


def perturb_noise(img: np.ndarray, sigma: float, rng: np.random.RandomState) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def perturb_blur(img: np.ndarray, ksize: int, rng=None) -> np.ndarray:
    k = int(ksize) | 1
    return cv2.GaussianBlur(img, (k, k), 0)


PERTURBATIONS: Dict[str, Callable] = {
    "brightness": perturb_brightness, "contrast": perturb_contrast, "occlusion": perturb_occlusion,
    "gaussian_noise": perturb_noise, "blur": perturb_blur,
}


def iter_perturbation_conditions(cfg: Dict[str, Any]) -> Iterable[Tuple[str, Any]]:
    """Hasilkan (jenis, level) dari konfigurasi `robustness.perturbations` (yang enabled)."""
    for kind, spec in cfg["robustness"]["perturbations"].items():
        if kind not in PERTURBATIONS:
            log.warning("Jenis gangguan tidak dikenal di konfigurasi: %s (dilewati)", kind)
            continue
        if spec.get("enabled", True):
            for lv in spec["levels"]:
                yield kind, lv


def apply_perturbation(img: np.ndarray, kind: str, level: Any, rng: np.random.RandomState) -> np.ndarray:
    return PERTURBATIONS[kind](img, level, rng)
