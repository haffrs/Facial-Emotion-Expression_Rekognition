"""Langkah 2: preprocessing + ekstraksi fitur EfficientNetB0 -> data/features/*.npy.

Tambahan:
  * Laporan jumlah data per kelas  -> data/features/class_counts.csv + results/figures/class_counts_<mode>.png
  * Statistik deteksi wajah MTCNN  -> log + extraction_info.json
  * preprocessing.face_detection.drop_undetected: true  -> gambar yang wajahnya GAGAL terdeteksi dibuang, lalu
    kandidat tambahan diambil dari split yang sama sampai jumlah target tercapai (mis. tetap 7000 wajah terdeteksi).
"""
import csv

import numpy as np
from _common import base_parser, setup

from src.data import get_split_arrays, load_fer2013, validate_split
from src.features import EfficientNetExtractor, extract_features, save_features
from src.preprocessing import Preprocessor
from src.sampling import extract_until_target
from src.utils import (Timer, get_split_path, load_json, resolve_path, save_json, stratified_subsample)
from src.visualization_extra import plot_class_counts


def main():
    ap = base_parser("Ekstraksi fitur EfficientNetB0")
    ap.add_argument("--no-clahe", action="store_true", help="Nonaktifkan CLAHE (varian ablasi)")
    ap.add_argument("--out-dir", default=None, help="Override direktori keluaran fitur")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()
    cfg, log = setup(args, "extract_features")

    train_pool, test, fmt = load_fer2013(cfg)
    rec = load_json(get_split_path(cfg))
    validate_split(rec, train_pool, test)
    sp = get_split_arrays(rec)

    pre = Preprocessor.from_config(cfg, clahe=False if args.no_clahe else None)
    log.info("Preprocessing: %s", pre.config_dict())
    extractor = EfficientNetExtractor.from_config(cfg)
    log.info("EfficientNetB0 siap: dimensi fitur = %d", extractor.feature_dim)
    bs = args.batch_size or cfg["features"]["batch_size"]
    out_dir = args.out_dir or cfg["paths"]["features_dir"]
    names = cfg["dataset"]["class_names"]
    K = len(names)

    fd = cfg["preprocessing"]["face_detection"]
    drop_splits = set(fd.get("drop_undetected_splits", ["train", "val"])) \
        if (fd.get("drop_undetected", False) and pre.detector is not None) else set()
    if drop_splits:
        log.info("Mode drop_undetected AKTIF untuk split: %s (gambar tanpa wajah dibuang, kandidat tambahan diambil)",
                 sorted(drop_splits))

    plan = {"train": (train_pool, sp["train"]), "val": (train_pool, sp["val"]), "test": (test, sp["test"])}
    seed = cfg["project"]["seed"]
    stats, rows = {}, []
    out_path = resolve_path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for split, (src, idx_all) in plan.items():
        idx = idx_all
        if args.mode == "subsample":
            lim = cfg["split"]["subsample"].get(split)
            idx = idx_all[stratified_subsample(src.labels[idx_all], lim, seed)]
        pre.reset_detection_stats()
        with Timer() as t:
            if split in drop_splits:
                res = extract_until_target(src, idx, idx_all, pre, extractor, bs, seed, K)
                X, y, used_idx = res["X"], res["y"], res["indices"]
                attempted, detected, kept = res["attempted"], res["detected"], res["kept"]
                if res["shortfall"].sum() > 0:
                    log.warning("[%s] target tidak tercapai (kolam habis). Kekurangan per kelas: %s", split,
                                dict(zip(names, res["shortfall"].tolist())))
            else:
                X, y, flags = extract_features(src, idx, pre, extractor, bs, return_flags=True)
                used_idx = idx
                kept = attempted = np.bincount(y, minlength=K)
                detected = np.bincount(y[flags], minlength=K)
        save_features(out_dir, split, X, y)
        np.save(out_path / f"{split}_indices.npy", np.asarray(used_idx, dtype=np.int64))
        stats[split] = {"n": int(len(y)), "seconds": t.elapsed}
        log.info("%s: X=%s, y=%s (%.1fs)", split, X.shape, y.shape, t.elapsed)
        has_det = pre.detector is not None
        if has_det:
            ds = {"total": int(attempted.sum()), "detected": int(detected.sum()),
                  "failed": int(attempted.sum() - detected.sum())}
            ds["rate"] = ds["detected"] / ds["total"] if ds["total"] else None
            stats[split]["face_detection"] = ds
            log.info("Deteksi wajah (%s) [%s]: %d/%d berhasil (%.1f%%); %d gagal -> %s", pre.detector.method, split,
                     ds["detected"], ds["total"], 100 * (ds["rate"] or 0), ds["failed"],
                     "DIBUANG (diganti kandidat lain)" if split in drop_splits else "memakai gambar utuh")
        log.info("Jumlah data [%s] per kelas: %s (total %d)", split, dict(zip(names, kept.tolist())), int(kept.sum()))
        for c, n in enumerate(names):
            rows.append({"split": split, "kelas": n, "diambil": int(kept[c]), "dicoba": int(attempted[c]),
                         "terdeteksi": int(detected[c]) if has_det else None,
                         "gagal_deteksi": int(attempted[c] - detected[c]) if has_det else None,
                         "persen_dari_split": round(100.0 * kept[c] / max(1, kept.sum()), 2)})

    with open(out_path / "class_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    fig = resolve_path(cfg["paths"]["figures_dir"]) / f"class_counts_{args.mode}.png"
    plot_class_counts(rows, names, fig)
    save_json({"mode": args.mode, "clahe": pre.clahe_enabled,
               "face_detection": None if pre.detector is None else pre.detector.method,
               "drop_undetected_splits": sorted(drop_splits), "stats": stats, "feature_dim": extractor.feature_dim,
               "weights": cfg["features"]["weights"]}, out_path / "extraction_info.json")
    save_json(pre.config_dict(), resolve_path(cfg["paths"]["models_dir"]) / "preprocessing_config.json")
    log.info("Jumlah data per kelas: %s | gambar: %s", out_path / "class_counts.csv", fig)
    log.info("Selesai. Fitur di %s", out_path)


if __name__ == "__main__":
    main()