"""Langkah 2: preprocessing + ekstraksi fitur EfficientNetB0 -> data/features/*.npy."""
from _common import base_parser, setup

from src.data import get_split_arrays, load_fer2013, validate_split
from src.features import EfficientNetExtractor, extract_features, save_features
from src.preprocessing import Preprocessor
from src.utils import (Timer, get_split_path, load_json, resolve_path, save_json, stratified_subsample)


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

    plan = {"train": (train_pool, sp["train"]), "val": (train_pool, sp["val"]), "test": (test, sp["test"])}
    seed = cfg["project"]["seed"]
    stats = {}
    for split, (src, idx) in plan.items():
        if args.mode == "subsample":
            lim = cfg["split"]["subsample"].get(split)
            idx = idx[stratified_subsample(src.labels[idx], lim, seed)]
        pre.reset_detection_stats()
        with Timer() as t:
            X, y = extract_features(src, idx, pre, extractor, bs)
        save_features(out_dir, split, X, y)
        stats[split] = {"n": int(len(y)), "seconds": t.elapsed}
        log.info("%s: X=%s, y=%s (%.1fs)", split, X.shape, y.shape, t.elapsed)
        if pre.detector is not None:
            ds = pre.detection_stats()
            stats[split]["face_detection"] = ds
            log.info("Deteksi wajah (%s) [%s]: %d/%d berhasil (%.1f%%); %d gagal -> memakai gambar utuh",
                     pre.detector.method, split, ds["detected"], ds["total"], 100 * (ds["rate"] or 0), ds["failed"])
    save_json({"mode": args.mode, "clahe": pre.clahe_enabled,
               "face_detection": None if pre.detector is None else pre.detector.method, "stats": stats, "feature_dim": extractor.feature_dim,
               "weights": cfg["features"]["weights"]}, resolve_path(out_dir) / "extraction_info.json")
    save_json(pre.config_dict(), resolve_path(cfg["paths"]["models_dir"]) / "preprocessing_config.json")
    log.info("Selesai. Fitur di %s", resolve_path(out_dir))


if __name__ == "__main__":
    main()