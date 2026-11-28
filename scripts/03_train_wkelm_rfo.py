"""Langkah 3: optimasi (C, gamma) dengan RFO (fitness = Macro-F1 validation) lalu latih ulang WKELM final. TEST tidak disentuh."""
from _common import apply_train_cap, base_parser, load_split_features, setup

from src.baselines import fit_wkelm, make_tuner, optimize_rfo
from src.utils import Timer, resolve_path, save_json
from src.visualization import plot_rfo_convergence
from src.evaluation import results_subdir


def main():
    ap = base_parser("Training WKELM + RFO")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--population", type=int, default=None)
    args = ap.parse_args()
    cfg, log = setup(args, "train")
    if args.iterations:
        cfg["rfo"]["iterations"] = args.iterations
    if args.population:
        cfg["rfo"]["population_size"] = args.population

    data = load_split_features(cfg, args.mode, splits=("train", "val"))   # test sengaja TIDAK dimuat
    Xtr, ytr = apply_train_cap(cfg, *data["train"], args.mode)
    Xva, yva = data["val"]
    log.info("Train=%s Val=%s (mode=%s)", Xtr.shape, Xva.shape, args.mode)

    tuner = make_tuner(cfg, Xtr, ytr, Xva, yva)
    with Timer() as t_opt:
        res = optimize_rfo(tuner, cfg, callback=lambda r: log.info(
            "RFO iter %d | best Macro-F1(val)=%.4f | evals=%d", r["iteration"], r["best_fitness"], r["n_evals"]))
    log.info("Terbaik: C=%.5g gamma=%.5g Macro-F1(val)=%.4f (%d evaluasi, %.1fs)",
             res["C"], res["gamma"], res["val_macro_f1"], res["n_evals"], t_opt.elapsed)

    del tuner  # bebaskan memori matriks jarak
    model, train_time = fit_wkelm(cfg, Xtr, ytr, Xva, yva, res["C"], res["gamma"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    model.save(models_dir / "wkelm_best.npz")
    save_json({"history": res["history"], "best": {k: res[k] for k in ("C", "gamma", "log10_C", "log10_gamma", "val_macro_f1")},
               "n_evals": res["n_evals"], "optimization_seconds": t_opt.elapsed}, models_dir / "rfo_history.json")
    save_json({"model": "WKELM", "kernel": "rbf", "C": res["C"], "gamma": model.gamma_, "weighting": model.weighting,
               "feature_normalization": model.normalization, "n_train": int(len(ytr)), "n_val": int(len(yva)),
               "temperature": model.temperature, "optimizer": "RFO (Polap & Wozniak, 2021)",
               "objective": "macro_f1 (validation)", "mode": args.mode, "seed": cfg["project"]["seed"],
               "optimization_seconds": t_opt.elapsed, "final_train_seconds": train_time,
               "experiment_config": {"rfo": cfg["rfo"], "wkelm": cfg["wkelm"]}}, models_dir / "model_config.json")
    out = results_subdir(cfg, args.mode)
    save_json({"rfo": res, "final_train_seconds": train_time}, out / "train_summary.json")
    plot_rfo_convergence(res["history"], resolve_path(cfg["paths"]["figures_dir"]) / f"{args.mode}_rfo_convergence.png")
    log.info("Model & riwayat disimpan di %s", models_dir)


if __name__ == "__main__":
    main()
