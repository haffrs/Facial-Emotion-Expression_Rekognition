"""Ekstraksi fitur EfficientNetB0 (pretrained ImageNet, tanpa classification head, Global Average Pooling -> 1280-d).

Tidak ada fine-tuning (config `features.fine_tune` sengaja belum diimplementasikan). Inferensi dilakukan
dalam mode inference (training=False) dengan batch kecil agar hemat RAM.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

import numpy as np

from .data import FERSource
from .preprocessing import Preprocessor
from .utils import get_logger, resolve_path

log = get_logger("fer.features")

FEATURE_DIM = 1280


class FeatureExtractor(Protocol):
    feature_dim: int

    def extract(self, batch: np.ndarray) -> np.ndarray:  # (B, S, S, 3) float 0-255 -> (B, D)
        ...


def configure_device(device: str = "auto") -> str:
    """Pilih CPU/GPU. Harus dipanggil sebelum model dibuat."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        return "cpu"
    if device == "gpu" and not gpus:
        log.warning("device=gpu diminta tetapi GPU tidak ditemukan; memakai CPU.")
        return "cpu"
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:  # pragma: no cover
            pass
    return "gpu" if gpus else "cpu"


def build_efficientnet_b0(weights: Optional[str] = "imagenet", pooling: str = "avg", input_size: int = 224):
    """Bangun EfficientNetB0 tanpa head. weights=None -> bobot acak (hanya untuk uji, tanpa unduhan)."""
    import tensorflow as tf

    try:
        return tf.keras.applications.EfficientNetB0(
            include_top=False, weights=weights, pooling=pooling, input_shape=(input_size, input_size, 3))
    except Exception as e:
        if weights == "imagenet":
            raise RuntimeError(
                "Gagal memuat bobot ImageNet EfficientNetB0 (butuh internet untuk unduhan pertama, "
                "~16 MB, di-cache di ~/.keras/models). Periksa koneksi, atau letakkan file bobot "
                "'efficientnetb0_notop.h5' di ~/.keras/models/.\nDetail: " + repr(e)) from e
        raise


class EfficientNetExtractor:
    """Pembungkus Keras EfficientNetB0 -> vektor fitur 1280-d."""

    def __init__(self, weights: Optional[str] = "imagenet", pooling: str = "avg", input_size: int = 224,
                 device: str = "auto"):
        configure_device(device)
        self.model = build_efficientnet_b0(weights, pooling, input_size)
        self.feature_dim = int(self.model.output_shape[-1])
        self.weights = weights
        self.input_size = input_size

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "EfficientNetExtractor":
        f = cfg["features"]
        if f.get("fine_tune", False):
            raise NotImplementedError("Fine-tuning belum diimplementasikan (eksperimen tambahan). Set features.fine_tune: false.")
        if f["backbone"] != "EfficientNetB0":
            raise ValueError("Hanya EfficientNetB0 yang didukung.")
        return cls(f.get("weights", "imagenet"), f.get("pooling", "avg"), cfg["preprocessing"]["input_size"],
                   f.get("device", "auto"))

    def extract(self, batch: np.ndarray) -> np.ndarray:
        import tensorflow as tf

        x = tf.keras.applications.efficientnet.preprocess_input(batch.astype(np.float32))  # identitas (lihat preprocessing.py)
        out = self.model(x, training=False)  # mode inferensi
        return np.asarray(out, dtype=np.float32)


def extract_features(source: FERSource, indices: Sequence[int], preprocessor: Preprocessor,
                     extractor: FeatureExtractor, batch_size: int = 32,
                     progress: bool = True, return_flags: bool = False):
    """Ekstraksi berbatch. Mengembalikan (X float32 [N, D], y int64 [N]). RAM = O(batch)."""
    indices = np.asarray(indices, dtype=np.int64)
    N = len(indices)
    X = np.empty((N, extractor.feature_dim), dtype=np.float32)
    y = source.labels[indices].copy()
    flags = np.ones(N, dtype=bool)   # True = wajah terdeteksi (atau deteksi tidak dipakai)
    iterator = range(0, N, batch_size)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc=f"fitur[{source.name}]", unit="batch")
        except ImportError:  # pragma: no cover
            pass
    for s in iterator:
        e = min(N, s + batch_size)
        imgs = [source.get_image(int(i)) for i in indices[s:e]]
        batch = preprocessor.process_batch(imgs, already_cropped=preprocessor.detector is None)
        X[s:e] = extractor.extract(batch)
        flags[s:e] = preprocessor.last_batch_detected
    if not np.isfinite(X).all():
        raise FloatingPointError("Fitur mengandung NaN/Inf.")
    return (X, y, flags) if return_flags else (X, y)


def save_features(out_dir: str | Path, split: str, X: np.ndarray, y: np.ndarray) -> None:
    out = resolve_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{split}_X.npy", X.astype(np.float32))
    np.save(out / f"{split}_y.npy", y.astype(np.int64))


def load_features(features_dir: str | Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
    d = resolve_path(features_dir)
    fx, fy = d / f"{split}_X.npy", d / f"{split}_y.npy"
    if not fx.exists() or not fy.exists():
        raise FileNotFoundError(
            f"Fitur '{split}' tidak ditemukan di {d}. Jalankan: python scripts/02_extract_features.py")
    X, y = np.load(fx), np.load(fy)
    if len(X) != len(y):
        raise ValueError(f"Jumlah fitur/label tidak sama untuk split '{split}'.")
    return X, y