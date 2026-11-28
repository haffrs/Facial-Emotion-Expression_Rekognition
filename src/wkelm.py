"""Weighted Kernel Extreme Learning Machine (WKELM) dengan kernel RBF.

Formulasi (VARIAN YANG DIPILIH): Weighted ELM (Zong, Huang & Chen, 2013), versi kernel.

Referensi:
  W. Zong, G.-B. Huang, Y. Chen, "Weighted extreme learning machine for imbalance learning",
  Neurocomputing 101 (2013) 229-242. DOI: 10.1016/j.neucom.2012.08.010
  G.-B. Huang, H. Zhou, X. Ding, R. Zhang, "Extreme learning machine for regression and multiclass
  classification", IEEE Trans. SMC-B 42(2), 2012 (KELM).

Masalah optimisasi (Zong et al.):
    min_{beta, xi}  1/2 ||beta||^2 + C * 1/2 * sum_i W_ii ||xi_i||^2
    s.t.            h(x_i) beta = t_i^T - xi_i^T,   i = 1..N

Kondisi KKT dengan beta = H^T alpha dan alpha_i = C W_ii xi_i memberikan
    (I/C + W Omega) alpha' = W T   <=>   (Omega + W^{-1}/C) alpha = T          (Omega = H H^T, Omega_ij = K(x_i, x_j))
Bentuk kedua simetrik positif-definit sehingga diselesaikan dengan faktorisasi Cholesky.
Fungsi keputusan:   f(x) = [K(x,x_1) ... K(x,x_N)] alpha,   kelas = argmax_k f_k(x).

Skema bobot W (diagonal), Zong et al. 2013:
    W1: W_ii = 1 / #(kelas dari x_i)
    W2: W_ii = 0.618 / #(kelas) bila #(kelas) > rata-rata #kelas, selain itu 1 / #(kelas)    (0.618 = rasio emas)
Pengodean target: t_ik = +1 bila x_i berkelas k, selain itu -1 (Zong et al.).

Catatan keterbatasan: persamaan di atas diverifikasi terhadap makalah sekunder yang mengutipnya
(bentuk bobot W1/W2 dan fungsi objektif); salinan makalah asli tidak diakses langsung saat implementasi.
Keluaran f(x) BUKAN probabilitas. `predict_proba` memakai temperature-scaled softmax yang dikalibrasi pada
validation set (pseudo-probabilitas terkalibrasi, tanpa jaminan teoretis).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from .metrics import macro_f1
from .utils import get_logger, human_bytes

log = get_logger("fer.wkelm")


# --------------------------------------------------------------------------- kernel
def sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """||a_i - b_j||^2 (BLAS, dengan clipping ke >= 0)."""
    a2 = np.einsum("ij,ij->i", A, A)[:, None]
    b2 = np.einsum("ij,ij->i", B, B)[None, :]
    D = a2 + b2 - 2.0 * (A @ B.T)
    np.maximum(D, 0.0, out=D)
    return D


def rbf_from_sqdist(D2: np.ndarray, gamma: float) -> np.ndarray:
    """K = exp(-gamma * D2)."""
    return np.exp(-gamma * D2)


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    return rbf_from_sqdist(sq_dists(A, B), gamma)


# --------------------------------------------------------------------------- bobot kelas
def class_weights(y: np.ndarray, n_classes: int, scheme: str = "w2", golden: float = 0.618) -> np.ndarray:
    """Bobot per KELAS (panjang n_classes). Skema: 'w1' | 'w2' | 'none'."""
    scheme = (scheme or "none").lower()
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).astype(float)
    if scheme == "none":
        return np.ones(n_classes)
    w = np.zeros(n_classes)
    present = counts > 0
    if scheme == "w1":
        w[present] = 1.0 / counts[present]
    elif scheme == "w2":
        avg = counts[present].mean()
        w[present] = np.where(counts[present] > avg, golden / counts[present], 1.0 / counts[present])
    else:
        raise ValueError("weighting harus 'w1', 'w2', atau 'none'.")
    return w


def sample_weights(y: np.ndarray, n_classes: int, scheme: str, golden: float = 0.618) -> np.ndarray:
    return class_weights(y, n_classes, scheme, golden)[np.asarray(y, dtype=np.int64)]


# --------------------------------------------------------------------------- normalisasi fitur
def fit_normalizer(X: np.ndarray, mode: str) -> Dict[str, np.ndarray]:
    if mode == "standardize":
        mean = X.mean(0)
        std = X.std(0)
        std[std < 1e-8] = 1.0
        return {"mean": mean.astype(np.float64), "std": std.astype(np.float64)}
    return {}


def apply_normalizer(X: np.ndarray, mode: str, stats: Dict[str, np.ndarray], dtype=np.float64) -> np.ndarray:
    X = np.asarray(X, dtype=dtype)
    if mode == "standardize":
        return (X - stats["mean"]) / stats["std"]
    if mode == "l2":
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(n, 1e-12)
    if mode == "none":
        return X
    raise ValueError("feature_normalization harus standardize | l2 | none.")


def resolve_gamma(gamma, Xn: np.ndarray) -> float:
    if isinstance(gamma, str):
        if gamma != "scale":
            raise ValueError("gamma string hanya mendukung 'scale'.")
        v = Xn.var()
        return float(1.0 / (Xn.shape[1] * (v if v > 0 else 1.0)))
    return float(gamma)


def solve_alpha(K: np.ndarray, T: np.ndarray, w: np.ndarray, C: float, overwrite: bool = False) -> np.ndarray:
    """Selesaikan (K + diag(1/(C w))) alpha = T dengan Cholesky (jitter bertahap bila perlu)."""
    N = K.shape[0]
    A = K if overwrite else K.copy()
    diag_add = 1.0 / (C * w)
    A[np.diag_indices(N)] += diag_add
    jitter = 0.0
    for attempt in range(5):
        try:
            c, low = cho_factor(A, lower=True, overwrite_a=False, check_finite=False)
            return cho_solve((c, low), T, check_finite=False)
        except LinAlgError:
            step = 1e-10 * (10 ** attempt) * max(1.0, float(np.mean(np.diag(A))))
            A[np.diag_indices(N)] += step - jitter
            jitter = step
    raise LinAlgError("Cholesky gagal bahkan dengan jitter; periksa C/gamma ekstrem.")


def encode_targets(y: np.ndarray, n_classes: int) -> np.ndarray:
    T = -np.ones((len(y), n_classes))
    T[np.arange(len(y)), np.asarray(y, dtype=np.int64)] = 1.0
    return T


# --------------------------------------------------------------------------- model
class WKELM:
    """WKELM multikelas (RBF)."""

    def __init__(self, C: float = 1.0, gamma: float | str = "scale", weighting: str = "w2", golden_ratio: float = 0.618,
                 normalization: str = "standardize", n_classes: int = 7, dtype: str = "float64"):
        self.C = float(C)
        self.gamma = gamma
        self.weighting = weighting
        self.golden_ratio = golden_ratio
        self.normalization = normalization
        self.n_classes = n_classes
        self.dtype = np.dtype(dtype)
        self.temperature: Optional[float] = None
        self.is_fitted = False

    # ---- training
    def fit(self, X: np.ndarray, y: np.ndarray) -> "WKELM":
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.int64)
        if len(X) != len(y):
            raise ValueError("X dan y berbeda panjang.")
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError("Label di luar rentang kelas.")
        N = len(X)
        est = 3 * N * N * self.dtype.itemsize
        if est > 4 * 1024 ** 3:
            log.warning("Estimasi memori kernel ~%s (N=%d). Pertimbangkan wkelm.max_train_samples.", human_bytes(est), N)
        self.norm_stats_ = fit_normalizer(X.astype(np.float64), self.normalization)
        Xn = apply_normalizer(X, self.normalization, self.norm_stats_, self.dtype)
        self.gamma_ = resolve_gamma(self.gamma, Xn)
        self.class_weights_ = class_weights(y, self.n_classes, self.weighting, self.golden_ratio)
        w = self.class_weights_[y].astype(self.dtype)
        K = rbf_kernel(Xn, Xn, self.gamma_)
        self.alpha_ = solve_alpha(K, encode_targets(y, self.n_classes).astype(self.dtype), w, self.C, overwrite=True)
        self.X_train_ = Xn.astype(np.float32 if self.dtype == np.float32 else np.float64)
        self.is_fitted = True
        return self

    # ---- inferensi
    def _check(self):
        if not self.is_fitted:
            raise RuntimeError("Model belum dilatih / dimuat.")

    def decision_function(self, X: np.ndarray, chunk: int = 2048) -> np.ndarray:
        self._check()
        Xn = apply_normalizer(X, self.normalization, self.norm_stats_, self.X_train_.dtype)
        out = np.empty((len(Xn), self.n_classes), dtype=np.float64)
        for s in range(0, len(Xn), chunk):
            out[s:s + chunk] = rbf_kernel(Xn[s:s + chunk], self.X_train_, self.gamma_) @ self.alpha_
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.decision_function(X), axis=1)

    # ---- probabilitas (pseudo, terkalibrasi)
    def fit_temperature(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Temperature scaling (Guo et al., 2017) pada VALIDATION: min_T NLL(softmax(f/T))."""
        scores = self.decision_function(X_val)
        y = np.asarray(y_val, dtype=np.int64)

        def nll(logT: float) -> float:
            ls = log_softmax(scores / np.exp(logT), axis=1)
            return float(-ls[np.arange(len(y)), y].mean())

        r = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(1e2)), method="bounded")
        self.temperature = float(np.exp(r.x))
        return self.temperature

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Pseudo-probabilitas = softmax(f(x)/T). Mengharuskan temperature terkalibrasi (fit_temperature)."""
        if self.temperature is None:
            raise RuntimeError("Temperature belum dikalibrasi; panggil fit_temperature(X_val, y_val). "
                               "Keluaran mentah WKELM bukan probabilitas.")
        return softmax(self.decision_function(X) / self.temperature, axis=1)

    @property
    def supports_proba(self) -> bool:
        return self.temperature is not None

    # ---- simpan / muat
    def save(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> Path:
        self._check()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            alpha=self.alpha_, X_train=self.X_train_, C=self.C, gamma=self.gamma_, weighting=self.weighting,
            golden_ratio=self.golden_ratio, normalization=self.normalization, n_classes=self.n_classes,
            dtype=str(self.dtype), class_weights=self.class_weights_,
            temperature=np.nan if self.temperature is None else self.temperature,
            norm_mean=self.norm_stats_.get("mean", np.zeros(0)), norm_std=self.norm_stats_.get("std", np.zeros(0)),
        )
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "WKELM":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model WKELM tidak ditemukan: {path}. Latih dulu: python scripts/03_train_wkelm_rfo.py")
        d = np.load(path, allow_pickle=False)
        m = cls(float(d["C"]), float(d["gamma"]), str(d["weighting"]), float(d["golden_ratio"]),
                str(d["normalization"]), int(d["n_classes"]), str(d["dtype"]))
        m.gamma_ = float(d["gamma"])
        m.alpha_, m.X_train_ = d["alpha"], d["X_train"]
        m.class_weights_ = d["class_weights"]
        stats = {}
        if m.normalization == "standardize":
            stats = {"mean": d["norm_mean"], "std": d["norm_std"]}
        m.norm_stats_ = stats
        t = float(d["temperature"])
        m.temperature = None if np.isnan(t) else t
        m.is_fitted = True
        return m


# --------------------------------------------------------------------------- tuning (fitness cepat)
class WKELMTuner:
    """Fitness RFO/baseline: Macro-F1 pada VALIDATION untuk (C, gamma) tertentu.

    Matriks jarak kuadrat train-train dan val-train dihitung SEKALI; tiap evaluasi hanya exp + Cholesky.
    Test set tidak pernah masuk ke kelas ini.
    """

    def __init__(self, X_train, y_train, X_val, y_val, weighting="w2", golden_ratio=0.618,
                 normalization="standardize", n_classes=7, dtype="float64"):
        self.dtype = np.dtype(dtype)
        self.weighting, self.golden, self.normalization, self.n_classes = weighting, golden_ratio, normalization, n_classes
        self.y_train = np.asarray(y_train, dtype=np.int64)
        self.y_val = np.asarray(y_val, dtype=np.int64)
        stats = fit_normalizer(np.asarray(X_train, dtype=np.float64), normalization)
        self.Xtr = apply_normalizer(X_train, normalization, stats, self.dtype)
        self.Xva = apply_normalizer(X_val, normalization, stats, self.dtype)
        N = len(self.Xtr)
        est = (2 * N * N + len(self.Xva) * N) * self.dtype.itemsize
        if est > 5 * 1024 ** 3:
            log.warning("Estimasi memori tuner ~%s. Kurangi wkelm.max_train_samples bila RAM terbatas.", human_bytes(est))
        self.D_tr = sq_dists(self.Xtr, self.Xtr)
        self.D_va = sq_dists(self.Xva, self.Xtr)
        self.T = encode_targets(self.y_train, n_classes).astype(self.dtype)
        self.w = sample_weights(self.y_train, n_classes, weighting, golden_ratio).astype(self.dtype)
        self.n_evals = 0

    def scores(self, C: float, gamma: float) -> np.ndarray:
        K = rbf_from_sqdist(self.D_tr, gamma)
        alpha = solve_alpha(K, self.T, self.w, C, overwrite=True)
        return rbf_from_sqdist(self.D_va, gamma) @ alpha

    def evaluate(self, C: float, gamma: float) -> float:
        """Macro-F1 validation (dimaksimalkan). Kegagalan numerik -> 0.0."""
        self.n_evals += 1
        try:
            s = self.scores(C, gamma)
            return macro_f1(self.y_val, np.argmax(s, axis=1), self.n_classes)
        except (LinAlgError, FloatingPointError, ValueError):
            return 0.0
