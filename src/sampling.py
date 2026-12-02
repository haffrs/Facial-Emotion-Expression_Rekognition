"""Pengambilan sampel yang 'terus mencari' sampai jumlah target wajah TERDETEKSI tercapai.

Masalah: bila MTCNN dipakai dan gambar yang gagal dibuang, jumlah data berkurang (mis. 7000 -> 5985).
Solusi: ambil kandidat tambahan dari kolam gambar split yang SAMA (train saja / val saja; tidak pernah
dari split lain, sehingga tidak ada kebocoran) per kelas, sampai kuota tiap kelas terpenuhi atau kolam habis.
Proporsi kelas hasil akhir sama dengan subsampel stratified awal.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from .features import extract_features
from .utils import get_logger

log = get_logger("fer.sampling")


def extract_until_target(source, init_indices: Sequence[int], pool_indices: Sequence[int], preprocessor, extractor,
                         batch_size: int, seed: int, n_classes: int = 7, max_rounds: int = 10,
                         extra_factor: float = 1.15) -> Dict[str, Any]:
    """Kembalikan dict: X, y, indices (hanya wajah terdeteksi) + statistik per kelas (diambil/terdeteksi/gagal)."""
    labels = source.labels
    init = np.asarray(init_indices, dtype=np.int64)
    target = np.bincount(labels[init], minlength=n_classes)
    rng = np.random.RandomState(seed)
    used = set(init.tolist())
    remaining = {}
    for c in range(n_classes):
        cand = np.array([i for i in np.asarray(pool_indices, dtype=np.int64) if labels[i] == c and i not in used])
        rng.shuffle(cand)
        remaining[c] = list(cand)

    keep_X, keep_y, keep_i = [], [], []
    attempted = np.zeros(n_classes, int)
    detected = np.zeros(n_classes, int)
    have = np.zeros(n_classes, int)
    batch = init
    for rnd in range(max_rounds):
        if len(batch) == 0:
            break
        X, y, flags = extract_features(source, batch, preprocessor, extractor, batch_size, return_flags=True)
        for c in range(n_classes):
            m = y == c
            attempted[c] += int(m.sum())
            detected[c] += int((m & flags).sum())
        ok = flags.copy()
        for c in range(n_classes):          # jangan melebihi kuota kelas
            idx_c = np.where(ok & (y == c))[0]
            room = max(0, target[c] - have[c])
            drop = idx_c[room:]
            ok[drop] = False
            have[c] += min(room, len(idx_c))
        keep_X.append(X[ok]); keep_y.append(y[ok]); keep_i.append(batch[ok])
        deficit = target - have
        if (deficit <= 0).all():
            break
        nxt = []
        for c in range(n_classes):
            if deficit[c] <= 0:
                continue
            rate = max(0.5, detected[c] / max(1, attempted[c]))
            take = int(np.ceil(deficit[c] / rate * extra_factor))
            got, remaining[c] = remaining[c][:take], remaining[c][take:]
            nxt.extend(got)
        if not nxt:
            log.warning("Kolam kandidat habis; kekurangan per kelas: %s", deficit.clip(min=0).tolist())
            break
        batch = np.asarray(nxt, dtype=np.int64)
        log.info("Putaran %d: kekurangan %d wajah -> menambah %d kandidat", rnd + 2, int(deficit.clip(min=0).sum()), len(batch))
    X = np.concatenate(keep_X) if keep_X else np.empty((0, extractor.feature_dim), np.float32)
    y = np.concatenate(keep_y) if keep_y else np.empty((0,), np.int64)
    idx = np.concatenate(keep_i) if keep_i else np.empty((0,), np.int64)
    return {"X": X, "y": y, "indices": idx, "target": target, "attempted": attempted, "detected": detected,
            "kept": np.bincount(y, minlength=n_classes), "shortfall": (target - np.bincount(y, minlength=n_classes)).clip(min=0)}