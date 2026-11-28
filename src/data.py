"""Pemuatan dataset FER2013 (struktur folder atau CSV), pembuatan split, dan metadata.

Prinsip:
* Test resmi dipertahankan; validation diambil dari TRAIN resmi (stratified, seed dapat diatur).
* Label dipetakan lewat NAMA kelas ke skema kanonik 0..6 (Angry..Neutral), bukan lewat urutan alfabet.
* Format dataset dideteksi dan divalidasi; bila tidak cocok, pesan error memberi petunjuk konfigurasi.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .utils import CANONICAL_CLASSES, get_logger, resolve_path

log = get_logger("fer.data")


class DatasetFormatError(RuntimeError):
    """Format dataset tidak dikenali / tidak sesuai konfigurasi."""


class FERSource:
    """Sumber gambar abstrak: daftar path file ATAU array piksel (CSV). Gambar dikembalikan grayscale uint8 (H, W)."""

    def __init__(self, labels: np.ndarray, paths: Optional[List[Path]] = None,
                 arrays: Optional[np.ndarray] = None, name: str = "source"):
        if (paths is None) == (arrays is None):
            raise ValueError("Berikan tepat satu dari `paths` atau `arrays`.")
        self.labels = np.asarray(labels, dtype=np.int64)
        self.paths = paths
        self.arrays = arrays
        self.name = name
        n = len(paths) if paths is not None else len(arrays)
        if n != len(self.labels):
            raise ValueError("Jumlah gambar dan label tidak sama.")

    def __len__(self) -> int:
        return len(self.labels)

    def get_image(self, i: int) -> np.ndarray:
        if self.arrays is not None:
            return self.arrays[i]
        img = cv2.imread(str(self.paths[i]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Gagal membaca gambar: {self.paths[i]}")
        return img

    def fingerprint(self) -> str:
        """Hash ringkas identitas dataset (urutan + label) untuk memvalidasi file split."""
        h = hashlib.sha1()
        if self.paths is not None:
            for p in self.paths:
                h.update(p.name.encode())
        else:
            h.update(np.ascontiguousarray(self.arrays[:: max(1, len(self) // 512)]).tobytes())
        h.update(self.labels.tobytes())
        return h.hexdigest()[:16]


def class_mapping(cfg: Dict[str, Any]) -> Dict[int, str]:
    names = cfg["dataset"].get("class_names", CANONICAL_CLASSES)
    return {i: n for i, n in enumerate(names)}


def _name_to_label(cfg: Dict[str, Any]) -> Dict[str, int]:
    names = cfg["dataset"].get("class_names", CANONICAL_CLASSES)
    canon = {n.lower(): i for i, n in enumerate(names)}
    mapping = dict(canon)
    for alias, target in cfg["dataset"].get("folder_aliases", {}).items():
        if target.lower() in canon:
            mapping[alias.lower()] = canon[target.lower()]
    return mapping


# --------------------------------------------------------------------------- deteksi format
def detect_format(raw_dir: Path, cfg: Dict[str, Any]) -> str:
    ds = cfg["dataset"]
    fmt = ds.get("format", "auto")
    if fmt in ("folder", "csv"):
        return fmt
    if fmt != "auto":
        raise DatasetFormatError(f"dataset.format='{fmt}' tidak dikenal. Gunakan auto | folder | csv.")
    if (raw_dir / ds["train_dir"]).is_dir() and (raw_dir / ds["test_dir"]).is_dir():
        return "folder"
    if (raw_dir / ds["csv_file"]).is_file():
        return "csv"
    csvs = sorted(raw_dir.glob("*.csv"))
    if csvs:
        raise DatasetFormatError(
            f"Ditemukan CSV {[c.name for c in csvs]} tetapi bukan '{ds['csv_file']}'. "
            f"Ubah dataset.csv_file di configs/default.yaml.")
    raise DatasetFormatError(
        f"Dataset tidak ditemukan/tidak dikenali di: {raw_dir}\n"
        f"Format yang didukung:\n"
        f"  (1) Folder : {raw_dir}/{ds['train_dir']}/<kelas>/*.png dan {raw_dir}/{ds['test_dir']}/<kelas>/*.png\n"
        f"  (2) CSV    : {raw_dir}/{ds['csv_file']} (kolom: emotion, pixels, Usage)\n"
        f"Sesuaikan paths.raw_dataset, dataset.train_dir/test_dir atau dataset.csv_file di configs/default.yaml.")


# --------------------------------------------------------------------------- loader folder
def _load_folder_split(split_dir: Path, cfg: Dict[str, Any], name: str) -> FERSource:
    ds = cfg["dataset"]
    exts = {e.lower() for e in ds["image_extensions"]}
    name2label = _name_to_label(cfg)
    if not split_dir.is_dir():
        raise DatasetFormatError(f"Folder split tidak ada: {split_dir}")
    paths: List[Path] = []
    labels: List[int] = []
    subdirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    if not subdirs:
        raise DatasetFormatError(f"{split_dir} tidak memiliki subfolder kelas. Struktur yang diharapkan: {split_dir}/<kelas>/*.png")
    unknown = [d.name for d in subdirs if d.name.lower() not in name2label]
    if unknown:
        raise DatasetFormatError(
            f"Nama folder kelas tidak dikenali di {split_dir}: {unknown}. "
            f"Tambahkan ke dataset.folder_aliases di configs/default.yaml (nama yang dikenali: {sorted(name2label)}).")
    for d in subdirs:
        lab = name2label[d.name.lower()]
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in exts)
        paths.extend(files)
        labels.extend([lab] * len(files))
    if not paths:
        raise DatasetFormatError(f"Tidak ada gambar ({sorted(exts)}) di {split_dir}.")
    return FERSource(np.array(labels), paths=paths, name=name)


def _load_csv(csv_path: Path, cfg: Dict[str, Any]) -> Tuple[FERSource, FERSource]:
    import pandas as pd

    ds = cfg["dataset"]
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    for need in ("emotion", "pixels", "usage"):
        if need not in cols:
            raise DatasetFormatError(f"Kolom '{need}' tidak ada di {csv_path.name}. Kolom ditemukan: {list(df.columns)}.")
    emo, pix, use = cols["emotion"], cols["pixels"], cols["usage"]
    size = int(ds.get("expected_image_size", 48))

    def build(usages: List[str], name: str) -> FERSource:
        sub = df[df[use].isin(usages)]
        if sub.empty:
            raise DatasetFormatError(f"Tidak ada baris dengan Usage {usages} di CSV. Nilai Usage: {sorted(df[use].unique())}")
        arr = np.empty((len(sub), size, size), dtype=np.uint8)
        for k, s in enumerate(sub[pix].values):
            v = np.array(str(s).split(), dtype=np.uint8)
            if v.size != size * size:
                raise DatasetFormatError(f"Baris piksel ke-{k} berukuran {v.size}, diharapkan {size * size}.")
            arr[k] = v.reshape(size, size)
        lab = sub[emo].values.astype(np.int64)
        if lab.min() < 0 or lab.max() > 6:
            raise DatasetFormatError("Label CSV di luar 0..6.")
        return FERSource(lab, arrays=arr, name=name)

    return build(ds["csv_train_usages"], "train"), build(ds["csv_test_usages"], "test")


def load_fer2013(cfg: Dict[str, Any]) -> Tuple[FERSource, FERSource, str]:
    """Muat (train_pool, test_resmi, format). Tidak mengunduh apa pun."""
    raw = resolve_path(cfg["paths"]["raw_dataset"])
    if not raw.exists():
        raise DatasetFormatError(
            f"Direktori dataset tidak ada: {raw}\nTempatkan FER2013 di sana atau ubah paths.raw_dataset di configs/default.yaml.")
    fmt = detect_format(raw, cfg)
    log.info("Format dataset terdeteksi: %s (%s)", fmt, raw)
    if fmt == "folder":
        train = _load_folder_split(raw / cfg["dataset"]["train_dir"], cfg, "train")
        test = _load_folder_split(raw / cfg["dataset"]["test_dir"], cfg, "test")
    else:
        train, test = _load_csv(raw / cfg["dataset"]["csv_file"], cfg)
    if len(train) and len(test):
        # peringatan ukuran gambar
        h, w = train.get_image(0).shape[:2]
        exp = cfg["dataset"].get("expected_image_size", 48)
        if (h, w) != (exp, exp):
            log.warning("Resolusi gambar %dx%d berbeda dari FER2013 asli (%dx%d).", h, w, exp, exp)
    return train, test, fmt


# --------------------------------------------------------------------------- split
def make_split(labels: np.ndarray, val_fraction: float, seed: int) -> Dict[str, np.ndarray]:
    """Split stratified train/val dari pool TRAIN resmi. Mengembalikan indeks ke pool."""
    from sklearn.model_selection import train_test_split

    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction harus di (0, 0.5).")
    idx = np.arange(len(labels))
    tr, va = train_test_split(idx, test_size=val_fraction, random_state=seed, stratify=labels)
    return {"train": np.sort(tr), "val": np.sort(va)}


def build_split_record(train_pool: FERSource, test: FERSource, cfg: Dict[str, Any], fmt: str) -> Dict[str, Any]:
    seed = cfg["project"]["seed"]
    sp = make_split(train_pool.labels, cfg["split"]["val_fraction"], seed)
    rec = {
        "seed": seed,
        "val_fraction": cfg["split"]["val_fraction"],
        "dataset_format": fmt,
        "fingerprint": {"train_pool": train_pool.fingerprint(), "test": test.fingerprint()},
        "n_train_pool": len(train_pool),
        "train_indices": sp["train"].tolist(),   # indeks ke train_pool
        "val_indices": sp["val"].tolist(),       # indeks ke train_pool
        "test_indices": list(range(len(test))),  # test resmi: seluruhnya, tidak disentuh
        "note": "Test resmi dipertahankan. Validation diambil dari train resmi. Test tidak dipakai untuk optimasi.",
    }
    validate_split(rec, train_pool, test)
    return rec


def validate_split(rec: Dict[str, Any], train_pool: FERSource, test: FERSource) -> None:
    """Pastikan tidak ada kebocoran dan split cocok dengan dataset saat ini."""
    tr, va = set(rec["train_indices"]), set(rec["val_indices"])
    if tr & va:
        raise ValueError("Kebocoran data: indeks train dan val beririsan.")
    if tr | va != set(range(len(train_pool))):
        raise ValueError("Split tidak mencakup seluruh train pool.")
    if rec["n_train_pool"] != len(train_pool):
        raise ValueError("Ukuran train pool berbeda dari saat split dibuat. Jalankan ulang scripts/01_make_splits.py.")
    if rec["fingerprint"]["train_pool"] != train_pool.fingerprint() or rec["fingerprint"]["test"] != test.fingerprint():
        raise ValueError("Dataset berubah sejak split dibuat (fingerprint beda). Jalankan ulang scripts/01_make_splits.py.")
    if len(rec["test_indices"]) != len(test):
        raise ValueError("Test split tidak mencakup test resmi.")


def get_split_arrays(rec: Dict[str, Any]) -> Dict[str, np.ndarray]:
    return {k: np.asarray(rec[f"{k}_indices"], dtype=np.int64) for k in ("train", "val", "test")}


# --------------------------------------------------------------------------- metadata
def class_counts(labels: np.ndarray, n_classes: int = 7) -> List[int]:
    c = Counter(np.asarray(labels).tolist())
    return [int(c.get(i, 0)) for i in range(n_classes)]


def build_dataset_info(train_pool: FERSource, test: FERSource, rec: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    names = class_mapping(cfg)
    sp = get_split_arrays(rec)
    info = {
        "dataset": "FER2013",
        "format": rec["dataset_format"],
        "image_shape": list(train_pool.get_image(0).shape),
        "n_classes": len(names),
        "class_names": [names[i] for i in range(len(names))],
        "splits": {
            "train": {"n": int(len(sp["train"])), "per_class": class_counts(train_pool.labels[sp["train"]], len(names))},
            "val": {"n": int(len(sp["val"])), "per_class": class_counts(train_pool.labels[sp["val"]], len(names))},
            "test": {"n": int(len(test)), "per_class": class_counts(test.labels, len(names))},
        },
        "seed": rec["seed"],
    }
    return info
