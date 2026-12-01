"""Langkah 4: evaluasi (hanya setelah model final ditetapkan). Menghasilkan metrik + gambar.

Keluaran
  results/<mode>/test_metrics_wkelm_rfo.{json,csv}   metrik uji lengkap
  results/<mode>/train_vs_test_metrics.csv           perbandingan latih vs uji
  results/<mode>/per_class_metrics.csv               precision/recall/F1/AP per kelas (uji)
  results/figures/<mode>_confusion_matrix.png            (uji, dinormalisasi)
  results/figures/<mode>_confusion_matrix_counts.png     (uji, jumlah)
  results/figures/<mode>_confusion_matrix_train.png      (latih, dinormalisasi)
  results/figures/<mode>_roc_curves.png
  results/figures/<mode>_pr_curves.png
  results/figures/<mode>_per_class_metrics.png
  results/figures/<mode>_train_vs_test.png
"""
from _common import apply_train_cap, base_parser, load_split_features, setup

from src.evaluation import evaluate_wkelm, results_subdir, save_metrics, save_table
from src.metrics import flat_metrics
from src.utils import resolve_path, save_json
from src.visualization import plot_confusion_matrix, plot_roc_curves
from src.visualization_extra import (average_precision_per_class, plot_pr_curves, plot_per_class_metrics,
                                     plot_train_vs_test)
from src.wkelm import WKELM


def main():
    args = base_parser("Evaluasi test + gambar").parse_args()
    cfg, log = setup(args, "evaluate")
    model = WKELM.load(resolve_path(cfg["paths"]["models_dir"]) / "wkelm_best.npz")
    data = load_split_features(cfg, args.mode, splits=("train", "test"))
    Xte, yte = data["test"]
    Xtr, ytr = apply_train_cap(cfg, *data["train"], args.mode)   # himpunan latih yang sama dengan saat training
    names = cfg["dataset"]["class_names"]
    out = results_subdir(cfg, args.mode)
    fig = resolve_path(cfg["paths"]["figures_dir"])
    p = args.mode

    m = evaluate_wkelm(model, Xte, yte, names)
    m_tr = evaluate_wkelm(model, Xtr, ytr, names)
    scores = model.decision_function(Xte)
    ap = average_precision_per_class(yte, scores, names)
    m["average_precision_per_class"] = ap

    save_metrics(m, out, "test_metrics_wkelm_rfo")
    save_table([{"model": "WKELM+RFO", **flat_metrics(m)}], out / "test_metrics_wkelm_rfo.csv")
    save_table([{"split": "latih", "n": len(ytr), **flat_metrics(m_tr)},
                {"split": "uji", "n": len(yte), **flat_metrics(m)}], out / "train_vs_test_metrics.csv")
    save_table([{"kelas": n, **m["per_class"][n], "AP": ap[n]} for n in names], out / "per_class_metrics.csv")
    save_json({"train": flat_metrics(m_tr), "test": flat_metrics(m)}, out / "train_vs_test_metrics.json")

    plot_confusion_matrix(m["confusion_matrix"], names, fig / f"{p}_confusion_matrix.png", title="Confusion Matrix (uji)")
    plot_confusion_matrix(m["confusion_matrix"], names, fig / f"{p}_confusion_matrix_counts.png", normalize=False,
                          title="Confusion Matrix (uji, jumlah)")
    plot_confusion_matrix(m_tr["confusion_matrix"], names, fig / f"{p}_confusion_matrix_train.png",
                          title="Confusion Matrix (latih)")
    plot_roc_curves(yte, scores, names, fig / f"{p}_roc_curves.png")
    plot_pr_curves(yte, scores, names, fig / f"{p}_pr_curves.png")
    plot_per_class_metrics(m["per_class"], fig / f"{p}_per_class_metrics.png")
    plot_train_vs_test(m_tr, m, fig / f"{p}_train_vs_test.png")

    log.info("Test : acc=%.4f macroF1=%.4f weightedF1=%.4f AUC=%s mAP=%s", m["accuracy"], m["f1_macro"],
             m["f1_weighted"], m["roc_auc_ovr_macro"], ap["_macro"])
    log.info("Latih: acc=%.4f macroF1=%.4f  (selisih latih-uji akurasi = %.4f)", m_tr["accuracy"], m_tr["f1_macro"],
             m_tr["accuracy"] - m["accuracy"])
    log.info("Gambar tersimpan di %s", fig)


if __name__ == "__main__":
    main()