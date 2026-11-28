"""Utilitas umum: konfigurasi, seed, logging, I/O JSON, timer."""
from __future__ import annotations

import copy
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
CANONICAL_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def get_logger(name: str = "fer", level: str = "INFO") -> logging.Logger:
    """Logger berformat konsisten (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    return logger


def load_config(path: Optional[str | Path] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Muat YAML. `overrides` memakai kunci bertitik, mis. {"rfo.iterations": 3}."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for key, value in (overrides or {}).items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg


def resolve_path(p: str | Path, root: Optional[Path] = None) -> Path:
    """Path relatif -> absolut terhadap root proyek."""
    p = Path(p)
    return p if p.is_absolute() else (root or PROJECT_ROOT) / p


def ensure_dir(p: str | Path) -> Path:
    p = resolve_path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    """Terapkan seed ke random, numpy, dan Keras/TensorFlow (jika terpasang)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # TensorFlow/Keras bersifat opsional untuk modul non-fitur
        import keras  # noqa: WPS433

        keras.utils.set_random_seed(seed)   # python + numpy + backend; membuat inisialisasi bobot acak reproducible
    except Exception:
        try:
            import tensorflow as tf  # noqa: WPS433

            tf.random.set_seed(seed)
        except Exception:  # pragma: no cover
            pass


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):  # noqa: D401
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj: Any, path: str | Path) -> Path:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, cls=_NumpyEncoder)
    return path


def load_json(path: str | Path) -> Any:
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Timer:
    """Context manager pengukur durasi (detik)."""

    def __enter__(self):
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False


def stratified_subsample(labels: np.ndarray, n: Optional[int], seed: int) -> np.ndarray:
    """Indeks subsampel stratified (proporsi kelas dipertahankan), terurut. n=None/>=N -> semua."""
    labels = np.asarray(labels)
    N = len(labels)
    if n is None or n >= N:
        return np.arange(N)
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(labels, return_counts=True)
    quota = np.maximum(1, np.floor(counts / N * n).astype(int))
    # distribusikan sisa kuota ke kelas terbesar agar total == n
    while quota.sum() < n:
        quota[np.argmax(counts - quota)] += 1
    while quota.sum() > n:
        quota[np.argmax(quota)] -= 1
    picked = []
    for c, q in zip(classes, quota):
        idx = np.where(labels == c)[0]
        picked.append(rng.choice(idx, size=min(q, len(idx)), replace=False))
    return np.sort(np.concatenate(picked))


def get_split_path(cfg: Dict[str, Any]) -> Path:
    seed = cfg["project"]["seed"]
    name = cfg["split"]["split_file"].format(seed=seed)
    return resolve_path(cfg["paths"]["splits_dir"]) / name


def human_bytes(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"
