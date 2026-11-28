import numpy as np
import pytest

from src.rfo import RedFoxOptimizer


def shifted_sphere(x):
    return float(np.sum((np.asarray(x) - np.array([1.5, -2.0, 0.7])) ** 2))


def test_minimize_shifted_sphere():
    b = np.array([[-5, 5]] * 3, float)
    res = RedFoxOptimizer(b, 20, 50, seed=0, maximize=False).optimize(shifted_sphere)
    assert res.best_fitness < 1e-2
    assert np.allclose(res.best_x, [1.5, -2.0, 0.7], atol=0.15)


def test_maximize_2d_inside_bounds():
    b = np.array([[-2, 4], [-5, -1]], float)           # sama dengan rentang log10 (C, gamma) default
    f = lambda x: -((x[0] - 1.0) ** 2 + (x[1] + 3.0) ** 2)
    res = RedFoxOptimizer(b, 10, 25, seed=3, maximize=True).optimize(f)
    assert res.best_fitness > -0.05
    for e in res.evaluations:
        assert -2 <= e["x"][0] <= 4 and -5 <= e["x"][1] <= -1   # batas dihormati


def test_history_and_eval_counts():
    b = np.array([[0, 1], [0, 1]], float)
    res = RedFoxOptimizer(b, 5, 4, seed=1).optimize(lambda x: float(x.sum()))
    assert len(res.history) == 5                                 # iterasi 0..4
    assert res.history[-1]["n_evals"] == res.n_evals == len(res.evaluations)
    bests = [h["best_fitness"] for h in res.history]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(bests, bests[1:]))   # tidak menurun
    assert "habitat_diameter" in res.history[-1]
    res.to_dict()


def test_reproducible_with_seed():
    b = np.array([[-5, 5]] * 2, float)
    f = lambda x: -float(np.sum(x ** 2))
    r1 = RedFoxOptimizer(b, 8, 6, seed=11).optimize(f)
    r2 = RedFoxOptimizer(b, 8, 6, seed=11).optimize(f)
    r3 = RedFoxOptimizer(b, 8, 6, seed=12).optimize(f)
    assert np.allclose(r1.best_x, r2.best_x) and r1.n_evals == r2.n_evals
    assert not np.allclose(r1.best_x, r3.best_x)


def test_invalid_args():
    with pytest.raises(ValueError):
        RedFoxOptimizer(np.array([[1, 0]], float))
    with pytest.raises(ValueError):
        RedFoxOptimizer(np.array([[0, 1]], float), population_size=2)


def test_nonfinite_fitness_is_handled():
    b = np.array([[0, 1], [0, 1]], float)
    f = lambda x: float("nan") if x[0] < 0.2 else float(x[0])
    res = RedFoxOptimizer(b, 6, 5, seed=2).optimize(f)
    assert np.isfinite(res.best_fitness)


def test_from_config(cfg):
    opt = RedFoxOptimizer.from_config(cfg)
    assert opt.n == cfg["rfo"]["population_size"] and opt.iterations == cfg["rfo"]["iterations"]
    assert np.allclose(opt.lo, [-2.0, -5.0]) and np.allclose(opt.hi, [4.0, -1.0])
