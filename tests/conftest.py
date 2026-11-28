"""Fixture bersama: dataset FER mini SINTETIS (tidak butuh FER2013 asli)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Urutan alfabet folder Kaggle (sengaja BERBEDA dari urutan kanonik) -> uji pemetaan berdasar nama
KAGGLE_FOLDERS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CANON = {"angry": 0, "disgust": 1, "fear": 2, "happy": 3, "sad": 4, "surprise": 5, "neutral": 6}


def synth_image(label: int, rng: np.random.RandomState, size: int = 48) -> np.ndarray:
    """Gambar gray 48x48 dengan pola yang bergantung kelas (agar fitur sederhana dapat memisahkan kelas)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    ang = label * np.pi / 7
    base = 120 + 80 * np.sin(2 * np.pi * (2 + label % 3) * (xx * np.cos(ang) + yy * np.sin(ang)))
    base += label * 6
    base += rng.normal(0, 8, base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


def write_folder_dataset(root: Path, n_per_class_train=(30, 12, 12, 40, 30, 30, 20), n_test=8, seed=0):
    rng = np.random.RandomState(seed)
    for split, counts in (("train", n_per_class_train), ("test", [n_test] * 7)):
        for name in KAGGLE_FOLDERS:
            d = root / split / name
            d.mkdir(parents=True, exist_ok=True)
            lab = CANON[name]
            for i in range(counts[lab]):
                cv2.imwrite(str(d / f"{split}_{name}_{i:03d}.png"), synth_image(lab, rng))
    return root


def write_csv_dataset(path: Path, n_train=10, n_pub=3, n_priv=3, seed=1):
    import pandas as pd
    rng = np.random.RandomState(seed)
    rows = []
    for usage, n in (("Training", n_train), ("PublicTest", n_pub), ("PrivateTest", n_priv)):
        for lab in range(7):
            for _ in range(n):
                img = synth_image(lab, rng)
                rows.append({"emotion": lab, "pixels": " ".join(map(str, img.flatten())), "Usage": usage})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def folder_root(tmp_path_factory):
    return write_folder_dataset(tmp_path_factory.mktemp("fer_folder"))


@pytest.fixture()
def cfg(tmp_path, folder_root):
    from src.utils import load_config
    c = load_config()
    c["paths"].update({
        "raw_dataset": str(folder_root), "features_dir": str(tmp_path / "features"),
        "splits_dir": str(tmp_path / "splits"), "metadata_dir": str(tmp_path / "meta"),
        "models_dir": str(tmp_path / "models"), "results_dir": str(tmp_path / "results"),
        "figures_dir": str(tmp_path / "results" / "figures"), "processed_dir": str(tmp_path / "processed")})
    c["rfo"].update({"population_size": 6, "iterations": 3})
    c["wkelm"]["max_train_samples"] = None
    return c


@pytest.fixture()
def cfg_file(cfg, tmp_path):
    p = tmp_path / "test_config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


class DummyExtractor:
    """Ekstraktor fitur ringan (tanpa TensorFlow): rata-rata blok 8x8 dari citra 224x224 -> 64 dimensi."""
    feature_dim = 64

    def extract(self, batch):
        b = np.asarray(batch, dtype=np.float32)[..., 0]
        B, H, W = b.shape
        return b.reshape(B, 8, H // 8, 8, W // 8).mean(axis=(2, 4)).reshape(B, -1) / 255.0
