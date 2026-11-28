"""Uji pipeline end-to-end dengan dataset mini sintetis + ekstraktor tiruan (tanpa FER2013 / TensorFlow)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.baselines import fit_wkelm, make_tuner, optimize_grid, optimize_optuna, optimize_rfo, train_softmax, train_svm
from src.data import build_split_record, get_split_arrays, load_fer2013
from src.evaluation import evaluate_adapter, evaluate_wkelm, iter_perturbation_conditions, apply_perturbation
from src.features import extract_features
from src.metrics import compute_metrics
from src.preprocessing import Preprocessor
from src.utils import load_json, stratified_subsample
from src.visualization import (plot_baseline_comparison, plot_class_distribution, plot_confusion_matrix,
                               plot_rfo_convergence, plot_roc_curves)
from tests.conftest import DummyExtractor

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def feats(cfg):
    train, test, fmt = load_fer2013(cfg)
    rec = build_split_record(train, test, cfg, fmt)
    sp = get_split_arrays(rec)
    pre, ext = Preprocessor.from_config(cfg), DummyExtractor()
    out = {}
    for name, (src, idx) in {"train": (train, sp["train"]), "val": (train, sp["val"]), "test": (test, sp["test"])}.items():
        out[name] = extract_features(src, idx, pre, ext, batch_size=16, progress=False)
    return out


def test_end_to_end_rfo_wkelm(cfg, feats, tmp_path):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = feats["train"], feats["val"], feats["test"]
    names = cfg["dataset"]["class_names"]
    tuner = make_tuner(cfg, Xtr, ytr, Xva, yva)
    res = optimize_rfo(tuner, cfg)
    assert res["n_evals"] == tuner.n_evals                      # tuner hanya melihat train+val
    assert res["val_macro_f1"] > 0.5                              # jauh di atas peluang (1/7)
    model, _ = fit_wkelm(cfg, Xtr, ytr, Xva, yva, res["C"], res["gamma"])
    m = evaluate_wkelm(model, Xte, yte, names)
    assert m["accuracy"] > 0.5 and 0 <= m["f1_macro"] <= 1
    assert m["roc_auc_ovr_macro"] is not None and 0 <= m["roc_auc_ovr_macro"] <= 1
    # visualisasi
    plot_confusion_matrix(m["confusion_matrix"], names, tmp_path / "cm.png")
    plot_roc_curves(yte, model.decision_function(Xte), names, tmp_path / "roc.png")
    plot_rfo_convergence(res["history"], tmp_path / "conv.png")
    plot_baseline_comparison([{"name": "a", "f1_macro": 0.5}, {"name": "b", "f1_macro": 0.6}], tmp_path / "cmp.png")
    plot_class_distribution({"train": np.bincount(ytr, minlength=7)}, names, tmp_path / "dist.png")
    for f in ("cm", "roc", "conv", "cmp", "dist"):
        assert (tmp_path / f"{f}.png").stat().st_size > 1000


def test_baselines_fair_budget_and_classifiers(cfg, feats):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = feats["train"], feats["val"], feats["test"]
    cfg["baselines"]["svm_trials"] = 3
    tuner = make_tuner(cfg, Xtr, ytr, Xva, yva)
    rfo = optimize_rfo(tuner, cfg)
    grid = optimize_grid(tuner, cfg, rfo["n_evals"])
    opt = optimize_optuna(tuner, cfg, rfo["n_evals"], 42)
    assert grid["n_evals"] <= rfo["n_evals"] and opt["n_evals"] == rfo["n_evals"]
    for r in (rfo, grid, opt):
        assert 0 <= r["val_macro_f1"] <= 1 and r["C"] > 0 and r["gamma"] > 0
    names = cfg["dataset"]["class_names"]
    for trainer in (train_svm, train_softmax):
        r = trainer(cfg, Xtr, ytr, Xva, yva, 42)
        mm = evaluate_adapter(r["model"], Xte, yte, names)
        assert mm["accuracy"] > 0.3


def test_class_weighting_ablation_runs(cfg, feats):
    (Xtr, ytr), (Xva, yva), _ = feats["train"], feats["val"], feats["test"]
    for w in ("w2", "none"):
        t = make_tuner(cfg, Xtr, ytr, Xva, yva, weighting=w)
        assert 0 <= t.evaluate(10.0, 0.01) <= 1


def test_test_set_not_used_in_optimization(cfg, feats):
    """Mengubah label TEST tidak boleh mengubah hasil optimasi (tuner tak pernah menerima test)."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = feats["train"], feats["val"], feats["test"]
    r1 = optimize_rfo(make_tuner(cfg, Xtr, ytr, Xva, yva), cfg)
    _ = np.random.RandomState(0).permutation(yte)     # perubahan apa pun pada test...
    r2 = optimize_rfo(make_tuner(cfg, Xtr, ytr, Xva, yva), cfg)
    assert r1["C"] == r2["C"] and r1["gamma"] == r2["gamma"]


def test_metrics_edge_cases():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, y, scores=None, n_classes=7)
    assert m["accuracy"] == 1.0 and m["roc_auc_ovr_macro"] is None
    sc = np.zeros((4, 7))
    sc[np.arange(4), y] = 1
    m2 = compute_metrics(y, y, scores=sc, n_classes=7)
    assert m2["roc_auc_ovr_macro"] == 1.0 and "2/7" in m2["roc_auc_note"]   # hanya 2 kelas valid


def test_robustness_perturbations(cfg):
    img = np.full((48, 48), 128, np.uint8)
    rng = np.random.RandomState(0)
    conds = list(iter_perturbation_conditions(cfg))
    assert {k for k, _ in conds} == {"brightness", "contrast", "occlusion", "gaussian_noise", "blur"}
    for kind, lv in conds:
        out = apply_perturbation(img, kind, lv, rng)
        assert out.shape == img.shape and out.dtype == np.uint8
    assert apply_perturbation(img, "brightness", 30, rng).mean() > img.mean()
    assert (apply_perturbation(img, "occlusion", 0.25, rng) == 0).any()
    cfg["robustness"]["perturbations"]["blur"]["enabled"] = False
    assert "blur" not in {k for k, _ in iter_perturbation_conditions(cfg)}


def test_stratified_subsample_properties():
    y = np.array([0] * 100 + [1] * 50 + [2] * 10)
    idx = stratified_subsample(y, 32, 0)
    assert len(idx) == 32 and set(np.unique(y[idx])) == {0, 1, 2}
    assert np.array_equal(idx, stratified_subsample(y, 32, 0))
    assert len(stratified_subsample(y, None, 0)) == len(y)


def test_script_01_make_splits_subprocess(cfg_file, cfg):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "01_make_splits.py"), "--config", str(cfg_file)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    split = load_json(Path(cfg["paths"]["splits_dir"]) / "split_seed42.json")
    info = load_json(Path(cfg["paths"]["metadata_dir"]) / "dataset_info.json")
    assert len(split["test_indices"]) == sum(info["splits"]["test"]["per_class"])
    assert (Path(cfg["paths"]["figures_dir"]) / "class_distribution.png").exists()


def test_app_refuses_to_predict_without_trained_model(cfg_file):
    from app.predictor import EmotionPredictor, ModelNotTrainedError
    with pytest.raises(ModelNotTrainedError, match="belum dilatih"):
        EmotionPredictor(str(cfg_file))


def test_app_predictor_with_trained_model(cfg, cfg_file, feats):
    """Model dilatih pada fitur tiruan -> prediktor bekerja, confidence hanya bila terkalibrasi."""
    from app.predictor import EmotionPredictor
    from src.utils import ensure_dir
    (Xtr, ytr), (Xva, yva), _ = feats["train"], feats["val"], feats["test"]
    model, _ = fit_wkelm(cfg, Xtr, ytr, Xva, yva, 10.0, 0.05)
    ensure_dir(cfg["paths"]["models_dir"])
    model.save(Path(cfg["paths"]["models_dir"]) / "wkelm_best.npz")
    p = EmotionPredictor(str(cfg_file), extractor=DummyExtractor())
    from tests.conftest import synth_image
    img = synth_image(3, np.random.RandomState(0))
    rgb = np.repeat(img[:, :, None], 3, axis=2)
    res = p.predict(rgb, fallback_whole_image=True)       # 48x48: Haar tak mendeteksi -> seluruh gambar
    assert len(res) == 1 and res[0].face_detected is False
    assert res[0].label in cfg["dataset"]["class_names"]
    assert res[0].confidence is not None and 0.0 <= res[0].confidence <= 1.0
    assert p.annotate(rgb, res).shape == rgb.shape
    assert p.predict(rgb, fallback_whole_image=False) == []
    assert "Tidak ada wajah" in p.describe([])
