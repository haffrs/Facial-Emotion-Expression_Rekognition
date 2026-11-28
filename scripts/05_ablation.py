"""Langkah 5: ablation & baseline. Semua metode: split sama, optimasi hanya di VALIDATION, TEST hanya untuk pelaporan akhir."""
import subprocess
import sys

from _common import ROOT, apply_train_cap, base_parser, load_split_features, setup

from src.baselines import (fit_wkelm, make_tuner, optimize_grid, optimize_optuna, optimize_rfo, train_softmax,
                           train_svm)
from src.evaluation import evaluate_adapter, evaluate_wkelm, results_subdir, save_metrics, save_table
from src.features import load_features
from src.metrics import flat_metrics
from src.utils import Timer, resolve_path, save_json
from src.visualization import plot_baseline_comparison


def run_wkelm_variant(cfg, data, optimizer, weighting, n_evals_budget=None, seed=None):
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    Xte, yte = data["test"]
    names = cfg["dataset"]["class_names"]
    tuner = make_tuner(cfg, Xtr, ytr, Xva, yva, weighting=weighting)
    seed = cfg["project"]["seed"] if seed is None else seed
    if optimizer == "RFO":
        res = optimize_rfo(tuner, cfg, seed=seed)
    elif optimizer == "Grid":
        res = optimize_grid(tuner, cfg, n_evals_budget)
    elif optimizer == "Optuna":
        res = optimize_optuna(tuner, cfg, n_evals_budget, seed)
    elif optimizer == "None":  # tanpa optimasi: parameter default
        from src.wkelm import apply_normalizer, fit_normalizer, resolve_gamma
        w = cfg["wkelm"]
        Xn = apply_normalizer(Xtr, w["feature_normalization"], fit_normalizer(Xtr.astype(float), w["feature_normalization"]))
        res = {"method": "Default", "C": float(w["default_C"]), "gamma": resolve_gamma(w["default_gamma"], Xn),
               "val_macro_f1": None, "n_evals": 0, "duration_s": 0.0}
    else:
        raise ValueError(optimizer)
    del tuner
    model, train_time = fit_wkelm(cfg, Xtr, ytr, Xva, yva, res["C"], res["gamma"], weighting=weighting)
    m = evaluate_wkelm(model, Xte, yte, names)
    row = {"optimizer": res["method"], "weighting": weighting, "C": res["C"], "gamma": res["gamma"],
           "val_macro_f1": res.get("val_macro_f1"), "n_evals": res["n_evals"],
           "opt_time_s": res["duration_s"], "train_time_s": train_time, **flat_metrics(m)}
    return row, m, res


def main():
    ap = base_parser("Ablation & baseline")
    ap.add_argument("--skip", nargs="*", default=[], choices=["optimizers", "classifiers", "clahe", "weighting", "rfo"],
                    help="Lewati bagian tertentu")
    args = ap.parse_args()
    cfg, log = setup(args, "ablation")
    out = results_subdir(cfg, args.mode).parent / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    fig = resolve_path(cfg["paths"]["figures_dir"])

    data = load_split_features(cfg, args.mode)
    data["train"] = apply_train_cap(cfg, *data["train"], args.mode)
    w_main = cfg["wkelm"]["weighting"]
    names = cfg["dataset"]["class_names"]
    summary = {}

    # ---- A. optimizer: RFO vs Grid vs Optuna (anggaran evaluasi = evaluasi yang dipakai RFO)
    rfo_row = None
    if "optimizers" not in args.skip or "rfo" not in args.skip or "weighting" not in args.skip:
        log.info("== RFO (acuan) ==")
        rfo_row, _, rfo_res = run_wkelm_variant(cfg, data, "RFO", w_main)
        budget = rfo_res["n_evals"]
    if "optimizers" not in args.skip:
        rows = [{"name": "WKELM+RFO", **rfo_row}]
        for opt in ("Grid", "Optuna"):
            log.info("== %s (anggaran %d evaluasi) ==", opt, budget)
            r, _, _ = run_wkelm_variant(cfg, data, opt, w_main, n_evals_budget=budget)
            rows.append({"name": f"WKELM+{opt}", **r})
        save_table(rows, out / "optimizers.csv")
        plot_baseline_comparison(rows, fig / "ablation_optimizers.png", title="Optimizer WKELM (test Macro-F1)")
        summary["optimizers"] = rows

    # ---- B. classifier: WKELM vs SVM vs Softmax
    if "classifiers" not in args.skip:
        Xtr, ytr = data["train"]
        Xva, yva = data["val"]
        Xte, yte = data["test"]
        rows = [{"name": "WKELM+RFO", "val_macro_f1": rfo_row["val_macro_f1"], "n_evals": rfo_row["n_evals"],
                 "opt_time_s": rfo_row["opt_time_s"], "train_time_s": rfo_row["train_time_s"],
                 **{k: rfo_row[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                                            "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc_ovr_macro")}}]
        for trainer in (train_svm, train_softmax):
            log.info("== %s ==", trainer.__name__)
            r = trainer(cfg, Xtr, ytr, Xva, yva, cfg["project"]["seed"])
            m = evaluate_adapter(r["model"], Xte, yte, names)
            rows.append({"name": r["name"], "val_macro_f1": r["val_macro_f1"], "n_evals": r["n_evals"],
                         "opt_time_s": r["opt_time_s"], "train_time_s": r["train_time_s"], **flat_metrics(m)})
        save_table(rows, out / "classifiers.csv")
        plot_baseline_comparison(rows, fig / "ablation_classifiers.png", title="Classifier (test Macro-F1)")
        summary["classifiers"] = rows

    # ---- C1. class weighting
    if "weighting" not in args.skip:
        rows = [{"name": f"weighting={w_main}", **rfo_row}]
        log.info("== tanpa class weighting (RFO ulang) ==")
        r, _, _ = run_wkelm_variant(cfg, data, "RFO", "none")
        rows.append({"name": "weighting=none", **r})
        save_table(rows, out / "class_weighting.csv")
        plot_baseline_comparison(rows, fig / "ablation_class_weighting.png", title="Class weighting (test Macro-F1)")
        summary["class_weighting"] = rows

    # ---- C2. RFO vs tanpa RFO
    if "rfo" not in args.skip:
        r, _, _ = run_wkelm_variant(cfg, data, "None", w_main)
        rows = [{"name": "WKELM+RFO", **rfo_row}, {"name": "WKELM default (tanpa RFO)", **r}]
        save_table(rows, out / "rfo_vs_default.csv")
        plot_baseline_comparison(rows, fig / "ablation_rfo.png", title="RFO vs default (test Macro-F1)")
        summary["rfo_vs_default"] = rows

    # ---- C3. CLAHE vs tanpa CLAHE (butuh fitur varian tanpa CLAHE)
    if "clahe" not in args.skip:
        var_dir = resolve_path(cfg["paths"]["features_dir"]) / cfg["ablation"]["clahe_variant_dir"]
        if not (var_dir / "train_X.npy").exists():
            log.info("Mengekstrak fitur varian tanpa CLAHE ke %s ...", var_dir)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "02_extract_features.py"), "--config", args.config,
                            "--mode", args.mode, "--no-clahe", "--out-dir", str(var_dir)], check=True)
        d2 = load_split_features(cfg, "full", features_dir=var_dir)   # fitur varian sudah sesuai mode ekstraksi
        d2["train"] = apply_train_cap(cfg, *d2["train"], args.mode)
        r, _, _ = run_wkelm_variant(cfg, d2, "RFO", w_main)
        rows = [{"name": "dengan CLAHE", **rfo_row}, {"name": "tanpa CLAHE", **r}]
        save_table(rows, out / "clahe.csv")
        plot_baseline_comparison(rows, fig / "ablation_clahe.png", title="CLAHE (test Macro-F1)")
        summary["clahe"] = rows

    save_json({"mode": args.mode, "note": "Hanya hasil nyata dari eksekusi ini. Interpretasi tidak dibuat otomatis.",
               **summary}, out / f"ablation_summary_{args.mode}.json")
    log.info("Ablation selesai -> %s", out)


if __name__ == "__main__":
    main()
