"""Langkah 4: evaluasi pada TEST resmi (hanya setelah model final ditetapkan)."""
from _common import base_parser, load_split_features, setup

from src.evaluation import evaluate_wkelm, results_subdir, save_metrics, save_table
from src.metrics import flat_metrics
from src.utils import resolve_path
from src.visualization import plot_confusion_matrix, plot_roc_curves
from src.wkelm import WKELM


def main():
    args = base_parser("Evaluasi test").parse_args()
    cfg, log = setup(args, "evaluate")
    model = WKELM.load(resolve_path(cfg["paths"]["models_dir"]) / "wkelm_best.npz")
    Xte, yte = load_split_features(cfg, args.mode, splits=("test",))["test"]
    names = cfg["dataset"]["class_names"]
    m = evaluate_wkelm(model, Xte, yte, names)
    out = results_subdir(cfg, args.mode)
    save_metrics(m, out, "test_metrics_wkelm_rfo")
    save_table([{"model": "WKELM+RFO", **flat_metrics(m)}], out / "test_metrics_wkelm_rfo.csv")
    fig = resolve_path(cfg["paths"]["figures_dir"])
    plot_confusion_matrix(m["confusion_matrix"], names, fig / f"{args.mode}_confusion_matrix.png")
    plot_roc_curves(yte, model.decision_function(Xte), names, fig / f"{args.mode}_roc_curves.png")
    log.info("Test: acc=%.4f macroF1=%.4f weightedF1=%.4f AUC=%s", m["accuracy"], m["f1_macro"], m["f1_weighted"],
             m["roc_auc_ovr_macro"])


if __name__ == "__main__":
    main()
