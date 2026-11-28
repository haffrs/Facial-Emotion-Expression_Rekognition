"""Helper bersama untuk script: path proyek, argumen umum, pemuatan fitur & subsampling."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.features import load_features  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, get_logger, stratified_subsample  # noqa: E402


def base_parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default="configs/default.yaml", help="Path konfigurasi YAML")
    ap.add_argument("--mode", choices=["subsample", "full"], default="subsample",
                    help="subsample: batasi jumlah data (laptop 8 GB); full: pakai semua data")
    ap.add_argument("--seed", type=int, default=None, help="Override project.seed")
    return ap


def setup(args, name: str):
    overrides = {"project.seed": args.seed} if getattr(args, "seed", None) is not None else None
    cfg = load_config(args.config, overrides)
    log = get_logger(name, cfg["project"]["log_level"])
    set_seed(cfg["project"]["seed"])
    return cfg, log


def load_split_features(cfg, mode: str, features_dir=None, splits=("train", "val", "test")):
    """Muat fitur; pada mode subsample, kurangi data train/val secara stratified (seed tetap)."""
    d = features_dir or cfg["paths"]["features_dir"]
    out = {}
    for s in splits:
        X, y = load_features(d, s)
        if mode == "subsample" and s in ("train", "val"):
            lim = cfg["split"]["subsample"].get(s)
            idx = stratified_subsample(y, lim, cfg["project"]["seed"])
            X, y = X[idx], y[idx]
        out[s] = (X, y)
    return out


def apply_train_cap(cfg, X, y, mode=None):
    """Batas memori KELM O(N^2): wkelm.max_train_samples (berlaku di SEMUA mode; null = tanpa batas).
    Subsampel stratified dengan seed tetap. Parameter `mode` dipertahankan demi kompatibilitas."""
    cap = cfg["wkelm"].get("max_train_samples")
    if cap and len(X) > cap:
        log = get_logger("train_cap")
        log.warning("KELM dilatih pada %d dari %d sampel train (wkelm.max_train_samples). "
                    "Set null untuk memakai semua (butuh RAM besar: ~3*N^2*8 byte).", cap, len(X))
        idx = stratified_subsample(y, cap, cfg["project"]["seed"])
        return X[idx], y[idx]
    return X, y
