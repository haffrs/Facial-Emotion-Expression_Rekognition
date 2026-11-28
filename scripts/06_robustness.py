"""Langkah 6: uji ketahanan model terhadap pencahayaan, kontras, oklusi, noise/blur (dan dataset eksternal opsional)."""
import numpy as np
from _common import base_parser, setup

from src.data import get_split_arrays, load_fer2013, validate_split
from src.evaluation import (apply_perturbation, evaluate_wkelm, iter_perturbation_conditions, save_metrics, save_table)
from src.features import EfficientNetExtractor, extract_features
from src.metrics import flat_metrics
from src.preprocessing import Preprocessor
from src.utils import (get_split_path, load_json, resolve_path, save_json, stratified_subsample)
from src.visualization import plot_robustness
from src.wkelm import WKELM


class PerturbedSource:
    """Pembungkus FERSource yang mengganggu gambar mentah (seeded, deterministik per indeks)."""

    def __init__(self, base, kind, level, seed):
        self.base, self.kind, self.level, self.seed = base, kind, level, seed
        self.labels, self.name = base.labels, f"{kind}={level}"

    def get_image(self, i):
        rng = np.random.RandomState(self.seed + int(i))
        return apply_perturbation(self.base.get_image(i), self.kind, self.level, rng)


def main():
    ap = base_parser("Robustness testing")
    args = ap.parse_args()
    cfg, log = setup(args, "robustness")
    seed = cfg["project"]["seed"]
    model = WKELM.load(resolve_path(cfg["paths"]["models_dir"]) / "wkelm_best.npz")
    names = cfg["dataset"]["class_names"]

    _, test, _ = load_fer2013(cfg)
    idx = stratified_subsample(test.labels, cfg["robustness"]["max_test_samples"], seed)
    pre = Preprocessor.from_config(cfg)           # SAMA dengan training
    ext = EfficientNetExtractor.from_config(cfg)
    bs = cfg["robustness"]["batch_size"]

    rows = []
    X, y = extract_features(test, idx, pre, ext, bs, progress=False)
    m = evaluate_wkelm(model, X, y, names)
    rows.append({"perturbation": "clean", "level": "-", **flat_metrics(m)})
    log.info("clean: acc=%.4f macroF1=%.4f", m["accuracy"], m["f1_macro"])
    for kind, level in iter_perturbation_conditions(cfg):
        src = PerturbedSource(test, kind, level, seed)
        X, y = extract_features(src, idx, pre, ext, bs, progress=False)
        m = evaluate_wkelm(model, X, y, names)
        rows.append({"perturbation": kind, "level": level, **flat_metrics(m)})
        log.info("%s=%s: acc=%.4f macroF1=%.4f", kind, level, m["accuracy"], m["f1_macro"])

    out = resolve_path(cfg["paths"]["results_dir"]) / "robustness"
    save_table(rows, out / "robustness_results.csv")
    save_json({"n_test_samples": int(len(idx)), "seed": seed, "results": rows,
               "note": "Gangguan sintetis pada test FER2013; bukan pengganti uji lapangan."}, out / "robustness_results.json")
    plot_robustness(rows, resolve_path(cfg["paths"]["figures_dir"]) / "robustness.png")

    ext_cfg = cfg["robustness"]["external"]
    if ext_cfg.get("enabled"):
        run_external(cfg, model, pre, ext, names, out, log)


def run_external(cfg, model, pre, ext, names, out, log):
    """Cross-dataset: pemetaan kelas HARUS eksplisit (label_map). Kelas tak terpetakan dilewati, bukan diasumsikan sama."""
    from src.data import FERSource
    import copy

    e = cfg["robustness"]["external"]
    root = resolve_path(e["path"])
    lm = {k.lower(): v for k, v in e["label_map"].items()}
    if not lm:
        raise ValueError("robustness.external.label_map kosong. Definisikan pemetaan kelas eksplisit dataset eksternal -> FER2013.")
    name2idx = {n.lower(): i for i, n in enumerate(names)}
    paths, labels, skipped = [], [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        tgt = lm.get(d.name.lower())
        if tgt is None:
            skipped.append(d.name)
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                paths.append(f)
                labels.append(name2idx[tgt.lower()])
    if skipped:
        log.warning("Kelas eksternal tidak terpetakan (dilewati): %s", skipped)
    src = FERSource(np.array(labels), paths=paths, name="external")
    pre_det = Preprocessor.from_config(cfg, use_detector=True)   # citra eksternal umumnya bukan crop 48x48
    X, y = extract_features(src, np.arange(len(src)), pre_det, ext, cfg["robustness"]["batch_size"], progress=False)
    m = evaluate_wkelm(model, X, y, names)
    m["external_note"] = ("Cross-dataset: distribusi, resolusi, pelabelan, dan definisi kelas berbeda dari FER2013; "
                          f"kelas yang dilewati: {skipped}. Skor tidak sebanding langsung dengan test FER2013.")
    save_metrics(m, out, "external_dataset_metrics")
    log.info("Eksternal: acc=%.4f macroF1=%.4f (n=%d)", m["accuracy"], m["f1_macro"], len(y))


if __name__ == "__main__":
    main()
