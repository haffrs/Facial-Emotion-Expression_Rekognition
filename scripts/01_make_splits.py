"""Langkah 1: buat split reproducible (train/val dari train resmi; test resmi dipertahankan) + metadata dataset."""
from _common import base_parser, setup

from src.data import build_dataset_info, build_split_record, class_mapping, load_fer2013
from src.utils import get_split_path, resolve_path, save_json
from src.visualization import plot_class_distribution


def main():
    ap = base_parser("Membuat split dan metadata FER2013")
    args = ap.parse_args()
    cfg, log = setup(args, "make_splits")
    train_pool, test, fmt = load_fer2013(cfg)
    log.info("Train pool: %d gambar | Test resmi: %d gambar", len(train_pool), len(test))
    rec = build_split_record(train_pool, test, cfg, fmt)
    p = save_json(rec, get_split_path(cfg))
    log.info("Split disimpan: %s (train=%d, val=%d, test=%d)", p, len(rec["train_indices"]), len(rec["val_indices"]), len(rec["test_indices"]))

    meta_dir = resolve_path(cfg["paths"]["metadata_dir"])
    info = build_dataset_info(train_pool, test, rec, cfg)
    save_json(info, meta_dir / "dataset_info.json")
    save_json({"index_to_name": {str(k): v for k, v in class_mapping(cfg).items()},
               "note": "Pemetaan lewat NAMA kelas; urutan alfabet folder Kaggle berbeda dari indeks ini."},
              meta_dir / "class_mapping.json")
    names = info["class_names"]
    plot_class_distribution({k: v["per_class"] for k, v in info["splits"].items()}, names,
                            resolve_path(cfg["paths"]["figures_dir"]) / "class_distribution.png")
    log.info("Metadata & distribusi kelas tersimpan.")


if __name__ == "__main__":
    main()
