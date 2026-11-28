"""Baseline & pembanding: optimizer WKELM (RFO / Grid Search / Optuna) dan classifier (SVM RBF / Softmax).

Keadilan perbandingan:
  * semua metode memakai split train/val yang sama dan fitur yang sama; test TIDAK dipakai untuk memilih parameter;
  * antar-optimizer, anggaran evaluasi fitness disamakan dengan jumlah evaluasi yang benar-benar dipakai RFO;
  * antar-classifier, anggaran dikonfigurasi di `baselines.*` (berbeda per model; tercatat di keluaran).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .metrics import macro_f1
from .rfo import RedFoxOptimizer
from .utils import get_logger
from .wkelm import WKELM, WKELMTuner

log = get_logger("fer.baselines")


def _bounds(cfg: Dict[str, Any]) -> np.ndarray:
    return np.array([cfg["rfo"]["C_range"], cfg["rfo"]["gamma_range"]], dtype=float)


def make_tuner(cfg: Dict[str, Any], Xtr, ytr, Xva, yva, weighting: Optional[str] = None) -> WKELMTuner:
    w = cfg["wkelm"]
    return WKELMTuner(Xtr, ytr, Xva, yva, weighting=w["weighting"] if weighting is None else weighting,
                      golden_ratio=w["golden_ratio"], normalization=w["feature_normalization"],
                      n_classes=len(cfg["dataset"]["class_names"]), dtype=w["dtype"])


# --------------------------------------------------------------------------- optimizer WKELM
def _fit_fn(tuner: WKELMTuner) -> Callable[[np.ndarray], float]:
    return lambda x: tuner.evaluate(10.0 ** x[0], 10.0 ** x[1])


def optimize_rfo(tuner: WKELMTuner, cfg: Dict[str, Any], seed: Optional[int] = None, callback=None) -> Dict[str, Any]:
    opt = RedFoxOptimizer.from_config(cfg, seed=seed, callback=callback)
    res = opt.optimize(_fit_fn(tuner))
    return {"method": "RFO", "C": float(10 ** res.best_x[0]), "gamma": float(10 ** res.best_x[1]),
            "log10_C": float(res.best_x[0]), "log10_gamma": float(res.best_x[1]),
            "val_macro_f1": float(res.best_fitness), "n_evals": res.n_evals, "duration_s": res.duration_s,
            "history": res.history}


def optimize_grid(tuner: WKELMTuner, cfg: Dict[str, Any], n_evals: int) -> Dict[str, Any]:
    g = max(2, int(np.floor(np.sqrt(max(4, n_evals)))))
    b = _bounds(cfg)
    c_grid, g_grid = np.linspace(*b[0], g), np.linspace(*b[1], g)
    t0 = time.perf_counter()
    best = (-1.0, None, None)
    hist, cnt = [], 0
    for lc in c_grid:
        for lg in g_grid:
            f = tuner.evaluate(10 ** lc, 10 ** lg)
            cnt += 1
            if f > best[0]:
                best = (f, lc, lg)
            hist.append({"iteration": cnt, "best_fitness": best[0]})
    return {"method": "GridSearch", "C": float(10 ** best[1]), "gamma": float(10 ** best[2]), "log10_C": float(best[1]),
            "log10_gamma": float(best[2]), "val_macro_f1": float(best[0]), "n_evals": cnt,
            "duration_s": time.perf_counter() - t0, "history": hist, "grid_points_per_dim": g}


def optimize_optuna(tuner: WKELMTuner, cfg: Dict[str, Any], n_trials: int, seed: int) -> Dict[str, Any]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    b = _bounds(cfg)

    def objective(trial):
        lc = trial.suggest_float("log10_C", *b[0])
        lg = trial.suggest_float("log10_gamma", *b[1])
        return tuner.evaluate(10 ** lc, 10 ** lg)

    t0 = time.perf_counter()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    bp = study.best_params
    best_so_far, hist = -1.0, []
    for t in study.trials:
        best_so_far = max(best_so_far, t.value if t.value is not None else -1.0)
        hist.append({"iteration": t.number + 1, "best_fitness": best_so_far})
    return {"method": "Optuna-TPE", "C": float(10 ** bp["log10_C"]), "gamma": float(10 ** bp["log10_gamma"]),
            "log10_C": bp["log10_C"], "log10_gamma": bp["log10_gamma"], "val_macro_f1": float(study.best_value),
            "n_evals": n_trials, "duration_s": time.perf_counter() - t0, "history": hist}


def fit_wkelm(cfg: Dict[str, Any], Xtr, ytr, Xva, yva, C: float, gamma: float,
              weighting: Optional[str] = None, calibrate: Optional[bool] = None) -> Tuple[WKELM, float]:
    """Latih WKELM final pada TRAIN saja; kalibrasi temperature pada VALIDATION. Mengembalikan (model, durasi_latih)."""
    w = cfg["wkelm"]
    m = WKELM(C, gamma, w["weighting"] if weighting is None else weighting, w["golden_ratio"],
              w["feature_normalization"], len(cfg["dataset"]["class_names"]), w["dtype"])
    t0 = time.perf_counter()
    m.fit(Xtr, ytr)
    dur = time.perf_counter() - t0
    if (w.get("temperature_calibration", True) if calibrate is None else calibrate):
        m.fit_temperature(Xva, yva)
    return m, dur


# --------------------------------------------------------------------------- classifier pembanding
class SklearnClassifierAdapter:
    """Adaptor seragam: predict & decision scores setelah standardisasi fitur (fit pada train)."""

    def __init__(self, name: str, scaler, clf):
        self.name, self.scaler, self.clf = name, scaler, clf

    def scores(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X)
        if hasattr(self.clf, "decision_function"):
            return np.asarray(self.clf.decision_function(Z))
        return np.asarray(self.clf.predict_proba(Z))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(self.scaler.transform(X))


def _cw(cfg):
    v = cfg["baselines"].get("class_weight_for_baselines", "balanced")
    return None if v in (None, "null", "none") else v


def train_svm(cfg: Dict[str, Any], Xtr, ytr, Xva, yva, seed: int) -> Dict[str, Any]:
    import optuna
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    b = cfg["baselines"]
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zva = scaler.transform(Xtr), scaler.transform(Xva)
    n_cls = len(cfg["dataset"]["class_names"])

    def objective(trial):
        lc = trial.suggest_float("log10_C", *b["svm_C_range"])
        lg = trial.suggest_float("log10_gamma", *b["svm_gamma_range"])
        clf = SVC(C=10 ** lc, gamma=10 ** lg, kernel="rbf", class_weight=_cw(cfg), decision_function_shape="ovr")
        clf.fit(Ztr, ytr)
        return macro_f1(yva, clf.predict(Zva), n_cls)

    t0 = time.perf_counter()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=b["svm_trials"])
    opt_time = time.perf_counter() - t0
    bp = study.best_params
    clf = SVC(C=10 ** bp["log10_C"], gamma=10 ** bp["log10_gamma"], kernel="rbf", class_weight=_cw(cfg),
              decision_function_shape="ovr")
    t1 = time.perf_counter()
    clf.fit(Ztr, ytr)
    train_time = time.perf_counter() - t1
    return {"name": "SVM-RBF", "model": SklearnClassifierAdapter("SVM-RBF", scaler, clf),
            "params": {"C": 10 ** bp["log10_C"], "gamma": 10 ** bp["log10_gamma"]},
            "val_macro_f1": float(study.best_value), "n_evals": b["svm_trials"],
            "opt_time_s": opt_time, "train_time_s": train_time}


def train_softmax(cfg: Dict[str, Any], Xtr, ytr, Xva, yva, seed: int) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    b = cfg["baselines"]
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zva = scaler.transform(Xtr), scaler.transform(Xva)
    n_cls = len(cfg["dataset"]["class_names"])
    best = (-1.0, None)
    t0 = time.perf_counter()
    for C in b["softmax_C_grid"]:
        clf = LogisticRegression(C=C, max_iter=b["softmax_max_iter"], class_weight=_cw(cfg), random_state=seed)
        clf.fit(Ztr, ytr)
        f = macro_f1(yva, clf.predict(Zva), n_cls)
        if f > best[0]:
            best = (f, C)
    opt_time = time.perf_counter() - t0
    clf = LogisticRegression(C=best[1], max_iter=b["softmax_max_iter"], class_weight=_cw(cfg), random_state=seed)
    t1 = time.perf_counter()
    clf.fit(Ztr, ytr)
    return {"name": "Softmax", "model": SklearnClassifierAdapter("Softmax", scaler, clf), "params": {"C": best[1]},
            "val_macro_f1": float(best[0]), "n_evals": len(b["softmax_C_grid"]), "opt_time_s": opt_time,
            "train_time_s": time.perf_counter() - t1}
