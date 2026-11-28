"""Red Fox Optimization (RFO).

Referensi (algoritma ASLI):
  D. Połap, M. Woźniak, "Red fox optimization algorithm", Expert Systems with Applications 166 (2021) 114107.
  DOI: 10.1016/j.eswa.2020.114107

PENTING -- ini BUKAN algoritma "FOX" (Mohammed & Rashid, 2023), yang berbeda. Versi yang dipakai di sini
adalah RFO Połap & Woźniak (2021).

Mekanisme yang diimplementasikan (nomor persamaan mengikuti uraian RFO pada Natarajan et al., Sensors 22(10):3761, 2022,
yang merangkum persamaan makalah asli; teks makalah Elsevier asli tidak diakses langsung saat implementasi):

 1. Fase GLOBAL (eksplorasi mencari makanan). Populasi diurutkan; setiap rubah bergerak ke arah rubah terbaik:
        x_i <- x_i + alpha * sign(x_best - x_i),   alpha ~ U(0, ||x_i - x_best||)            (Pers. 4-5)
 2. Fase LOKAL (mendekati mangsa, "menyamar"). Dengan mu ~ U(0,1): bila mu > 0.75 rubah bergerak, selain itu diam (Pers. 6).
    Radius pandang  r = a * sin(phi0)/phi0  (phi0 != 0),  a ~ U(0, 0.2), phi0 ~ U(0, 2*pi)             (Pers. 7)
    Langkah pada ruang n-dimensi (koordinat sferis, phi_k ~ U(0, 2*pi))                               (Pers. 8):
        x_0     = a*r*cos(phi_1) + x_0
        x_j     = a*r*(sum_{k=1..j} sin(phi_k) + cos(phi_{j+1})) + x_j      (0 < j < n-1)
        x_{n-1} = a*r*sum_{k=1..n-1} sin(phi_k) + x_{n-1}
 3. REPRODUKSI / meninggalkan kawanan. Dua rubah terbaik = pasangan alpha; pusat habitat dan diameter dihitung (Pers. 9-10).
    Sebagian kecil rubah TERBURUK (default 5%) diganti; dengan k ~ U(0,1) (Pers. 11-12):
        k >= 0.45  -> rubah nomad baru (posisi acak seragam di ruang pencarian)
        k <  0.45  -> keturunan alpha:  x_rep = k * (x_alpha1 + x_alpha2) / 2   (dihitung pada koordinat ruang pencarian)

Pilihan implementasi / asumsi (didokumentasikan, bukan klaim kesesuaian penuh dengan makalah):
  * Penerimaan posisi baru pada fase global & lokal bersifat greedy (hanya jika fitness membaik).
  * Pencarian dilakukan di ruang log10 yang dinormalisasi ke [0,1]^D agar langkah (a <= 0.2) tidak bergantung pada skala
    batas; reproduksi (Pers. 12) dihitung pada koordinat ruang pencarian asli seperti tertulis (menimbulkan bias ke titik asal
    koordinat, dicatat sebagai keterbatasan). Konstanta lain (0.75, 0.2, 0.45, 5%) dapat diubah lewat konfigurasi.
  * Habitat (center, diameter) dicatat pada riwayat tetapi tidak mengubah posisi nomad (acak seragam).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .utils import get_logger

log = get_logger("fer.rfo")


@dataclass
class RFOResult:
    best_x: np.ndarray
    best_fitness: float
    history: List[Dict[str, Any]]
    n_evals: int
    duration_s: float
    evaluations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"best_x": self.best_x.tolist(), "best_fitness": float(self.best_fitness), "n_evals": self.n_evals,
                "duration_s": self.duration_s, "history": self.history, "evaluations": self.evaluations}


class RedFoxOptimizer:
    def __init__(self, bounds: np.ndarray, population_size: int = 10, iterations: int = 12, seed: int = 42,
                 maximize: bool = True, mu_threshold: float = 0.75, a_max: float = 0.2,
                 local_step_scale: float = 1.0, reproduction_threshold: float = 0.45,
                 replace_fraction: float = 0.05, normalize_space: bool = True,
                 callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        bounds = np.asarray(bounds, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("bounds harus array (D, 2) dengan lower < upper.")
        if population_size < 3:
            raise ValueError("population_size minimal 3.")
        self.lo, self.hi = bounds[:, 0], bounds[:, 1]
        self.D = bounds.shape[0]
        self.n = int(population_size)
        self.iterations = int(iterations)
        self.rng = np.random.RandomState(seed)
        self.maximize = maximize
        self.mu_threshold, self.a_max = mu_threshold, a_max
        self.local_step_scale = local_step_scale
        self.repro_thr = reproduction_threshold
        self.n_replace = max(1, int(np.ceil(replace_fraction * self.n)))
        self.normalize = normalize_space
        self.callback = callback

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], seed: Optional[int] = None, callback=None) -> "RedFoxOptimizer":
        r = cfg["rfo"]
        bounds = np.array([r["C_range"], r["gamma_range"]], dtype=float)
        return cls(bounds, r["population_size"], r["iterations"], cfg["project"]["seed"] if seed is None else seed,
                   True, r["mu_threshold"], r["a_max"], r["local_step_scale"], r["reproduction_threshold"],
                   r["replace_fraction"], r["normalize_space"], callback)

    # ---- pemetaan ruang
    def _to_x(self, u: np.ndarray) -> np.ndarray:
        return self.lo + u * (self.hi - self.lo) if self.normalize else u

    def _to_u(self, x: np.ndarray) -> np.ndarray:
        return (x - self.lo) / (self.hi - self.lo) if self.normalize else x

    def _clip(self, u: np.ndarray) -> np.ndarray:
        return np.clip(u, 0.0, 1.0) if self.normalize else np.clip(u, self.lo, self.hi)

    def _random_u(self) -> np.ndarray:
        return self.rng.uniform(0, 1, self.D) if self.normalize else self.rng.uniform(self.lo, self.hi)

    # ---- operator
    def _global_move(self, u: np.ndarray, best: np.ndarray) -> np.ndarray:
        dis = np.linalg.norm(u - best)
        alpha = self.rng.uniform(0.0, dis) if dis > 0 else 0.0
        return self._clip(u + alpha * np.sign(best - u))

    def _local_move(self, u: np.ndarray) -> np.ndarray:
        a = self.rng.uniform(0.0, self.a_max)
        phi0 = self.rng.uniform(0.0, 2 * np.pi)
        r = a * np.sin(phi0) / phi0 if phi0 != 0 else self.rng.uniform(0, 1)
        ar = self.local_step_scale * a * r
        D = self.D
        if D == 1:
            step = np.array([ar * np.cos(self.rng.uniform(0, 2 * np.pi))])
        else:
            phi = self.rng.uniform(0.0, 2 * np.pi, D - 1)  # phi_1..phi_{D-1}
            sin_c = np.concatenate([[0.0], np.cumsum(np.sin(phi))])  # sin_c[j] = sum_{k<=j} sin(phi_k)
            step = np.empty(D)
            for j in range(D - 1):
                step[j] = ar * (sin_c[j] + np.cos(phi[j]))
            step[D - 1] = ar * sin_c[D - 1]
        return self._clip(u + step)

    def _reproduce(self, pop: np.ndarray, order: np.ndarray) -> Dict[str, Any]:
        """Kembalikan posisi pengganti untuk satu rubah terburuk + info habitat."""
        a1, a2 = pop[order[0]], pop[order[1]]
        x1, x2 = self._to_x(a1), self._to_x(a2)
        info = {"habitat_center": ((x1 + x2) / 2).tolist(), "habitat_diameter": float(np.linalg.norm(x1 - x2))}
        k = self.rng.uniform(0, 1)
        if k >= self.repro_thr:
            u_new, kind = self._random_u(), "nomad"
        else:
            x_rep = k * (x1 + x2) / 2.0
            u_new, kind = self._clip(self._to_u(np.clip(x_rep, self.lo, self.hi))), "reproduction"
        info.update(u=u_new, kind=kind)
        return info

    # ---- loop utama
    def optimize(self, fitness: Callable[[np.ndarray], float]) -> RFOResult:
        t0 = time.perf_counter()
        sgn = 1.0 if self.maximize else -1.0
        evals: List[Dict[str, Any]] = []
        counter = {"n": 0}

        def f(u: np.ndarray, it: int, phase: str) -> float:
            x = self._to_x(u)
            val = float(fitness(x))
            if not np.isfinite(val):
                val = -np.inf if self.maximize else np.inf
            counter["n"] += 1
            evals.append({"iter": it, "phase": phase, "x": x.tolist(), "fitness": val})
            return sgn * val  # internal: dimaksimalkan

        pop = np.stack([self._random_u() for _ in range(self.n)])
        fit = np.array([f(u, 0, "init") for u in pop])
        history: List[Dict[str, Any]] = []
        best_u, best_f = pop[np.argmax(fit)].copy(), float(fit.max())

        def record(it: int, extra: Optional[Dict[str, Any]] = None):
            rec = {"iteration": it, "best_fitness": sgn * best_f, "best_x": self._to_x(best_u).tolist(),
                   "mean_fitness": float(sgn * np.mean(fit[np.isfinite(fit)])) if np.isfinite(fit).any() else None,
                   "n_evals": counter["n"], "elapsed_s": time.perf_counter() - t0}
            if extra:
                rec.update(extra)
            history.append(rec)
            if self.callback:
                self.callback(rec)

        record(0)
        for it in range(1, self.iterations + 1):
            order = np.argsort(-fit)
            pop, fit = pop[order], fit[order]
            best = pop[0].copy()
            # (1) fase global
            for i in range(self.n):
                cand = self._global_move(pop[i], best)
                fc = f(cand, it, "global")
                if fc > fit[i]:
                    pop[i], fit[i] = cand, fc
            # (2) fase lokal
            for i in range(self.n):
                if self.rng.uniform(0, 1) > self.mu_threshold:
                    cand = self._local_move(pop[i])
                    fc = f(cand, it, "local")
                    if fc > fit[i]:
                        pop[i], fit[i] = cand, fc
            # (3) reproduksi / nomad: ganti rubah terburuk
            order = np.argsort(-fit)
            pop, fit = pop[order], fit[order]
            hab = {}
            for r in range(self.n_replace):
                info = self._reproduce(pop, np.arange(self.n))
                idx = self.n - 1 - r
                pop[idx] = info["u"]
                fit[idx] = f(pop[idx], it, info["kind"])
                hab = {"habitat_center": info["habitat_center"], "habitat_diameter": info["habitat_diameter"]}
            j = int(np.argmax(fit))
            if fit[j] > best_f:
                best_f, best_u = float(fit[j]), pop[j].copy()
            record(it, hab)
            log.debug("RFO iter %d/%d | best=%.5f | evals=%d", it, self.iterations, sgn * best_f, counter["n"])

        return RFOResult(self._to_x(best_u), sgn * best_f, history, counter["n"], time.perf_counter() - t0, evals)
