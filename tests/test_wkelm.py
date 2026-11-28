import numpy as np
import pytest
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf

from src.metrics import macro_f1
from src.wkelm import (WKELM, WKELMTuner, class_weights, encode_targets, rbf_kernel, sample_weights, solve_alpha)


def blobs(n_per=(200, 20), d=5, sep=2.0, seed=0):
    rng = np.random.RandomState(seed)
    X = np.vstack([rng.normal(0, 1, (n_per[0], d)), rng.normal(sep, 1, (n_per[1], d))])
    y = np.array([0] * n_per[0] + [1] * n_per[1])
    return X, y


def multi(seed=0, n=40, k=7, d=10):
    rng = np.random.RandomState(seed)
    centers = rng.normal(0, 3, (k, d))
    y = np.repeat(np.arange(k), n)
    return centers[y] + rng.normal(0, 1, (len(y), d)), y


def test_rbf_matches_sklearn():
    A, B = np.random.RandomState(0).randn(6, 4), np.random.RandomState(1).randn(5, 4)
    assert np.allclose(rbf_kernel(A, B, 0.37), sk_rbf(A, B, gamma=0.37))


def test_class_weight_schemes_zong():
    y = np.array([0] * 10 + [1] * 2 + [2] * 3)
    assert np.allclose(class_weights(y, 3, "w1"), [1 / 10, 1 / 2, 1 / 3])
    w2 = class_weights(y, 3, "w2", 0.618)          # rata-rata = 5 -> hanya kelas 0 (10 > 5) memakai 0.618
    assert np.allclose(w2, [0.618 / 10, 1 / 2, 1 / 3])
    assert np.allclose(class_weights(y, 3, "none"), 1.0)
    with pytest.raises(ValueError):
        class_weights(y, 3, "w9")


def test_solution_matches_zong_closed_form():
    """alpha dari Cholesky == (I/C + W K)^{-1} W T (persamaan Zong et al. 2013, bentuk kernel)."""
    X, y = multi(n=8, k=3, d=4)
    C, gamma = 3.0, 0.2
    K = rbf_kernel(X, X, gamma)
    T = encode_targets(y, 3)
    w = sample_weights(y, 3, "w2")
    W = np.diag(w)
    expected = np.linalg.solve(np.eye(len(y)) / C + W @ K, W @ T)
    got = solve_alpha(K, T, w, C)
    assert np.allclose(got, expected, atol=1e-8)


def test_weighting_actually_changes_training():
    X, y = blobs(sep=1.5)
    m_w = WKELM(1.0, 0.1, "w1", normalization="none", n_classes=2).fit(X, y)
    m_n = WKELM(1.0, 0.1, "none", normalization="none", n_classes=2).fit(X, y)
    assert not np.allclose(m_w.alpha_, m_n.alpha_)
    rec_minor_w = (m_w.predict(X)[y == 1] == 1).mean()
    rec_minor_n = (m_n.predict(X)[y == 1] == 1).mean()
    assert rec_minor_w >= rec_minor_n            # bobot kelas memperkuat recall kelas minoritas


def test_multiclass_fit_predict():
    X, y = multi()
    m = WKELM(10.0, "scale", "w2").fit(X, y)
    assert (m.predict(X) == y).mean() > 0.95
    assert m.decision_function(X).shape == (len(y), 7)


def test_proba_requires_calibration_and_sums_to_one():
    X, y = multi()
    m = WKELM(10.0, "scale", "w2").fit(X[::2], y[::2])
    with pytest.raises(RuntimeError, match="bukan probabilitas"):
        m.predict_proba(X)
    T = m.fit_temperature(X[1::2], y[1::2])
    p = m.predict_proba(X)
    assert T > 0 and np.allclose(p.sum(1), 1.0) and m.supports_proba


def test_save_load_roundtrip(tmp_path):
    X, y = multi()
    m = WKELM(5.0, 0.01, "w2", normalization="standardize").fit(X, y)
    m.fit_temperature(X, y)
    path = m.save(tmp_path / "m.npz")
    m2 = WKELM.load(path)
    assert np.allclose(m.decision_function(X), m2.decision_function(X))
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X))
    with pytest.raises(FileNotFoundError, match="03_train"):
        WKELM.load(tmp_path / "tidak_ada.npz")


def test_unfitted_and_bad_labels_raise():
    m = WKELM()
    with pytest.raises(RuntimeError):
        m.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        m.fit(np.zeros((3, 2)), np.array([0, 1, 9]))


def test_tuner_matches_direct_model():
    X, y = multi(seed=3)
    Xtr, ytr, Xva, yva = X[::2], y[::2], X[1::2], y[1::2]
    t = WKELMTuner(Xtr, ytr, Xva, yva, "w2", normalization="standardize")
    C, g = 7.0, 0.01
    m = WKELM(C, g, "w2", normalization="standardize").fit(Xtr, ytr)
    assert np.allclose(t.evaluate(C, g), macro_f1(yva, m.predict(Xva), 7))
    assert t.n_evals == 1
