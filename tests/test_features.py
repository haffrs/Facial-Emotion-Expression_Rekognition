import numpy as np
import pytest

from src.data import load_fer2013
from src.features import extract_features, load_features, save_features
from src.preprocessing import Preprocessor

tf = pytest.importorskip("tensorflow")


@pytest.fixture(scope="module")
def extractor():
    from src.features import EfficientNetExtractor
    # weights=None: tanpa unduhan; menguji arsitektur & dimensi, bukan kualitas fitur
    return EfficientNetExtractor(weights=None, device="cpu")


def test_feature_dimension_is_1280(extractor):
    x = np.random.RandomState(0).uniform(0, 255, (2, 224, 224, 3)).astype(np.float32)
    f = extractor.extract(x)
    assert extractor.feature_dim == 1280 and f.shape == (2, 1280) and f.dtype == np.float32
    assert np.isfinite(f).all()


def test_inference_mode_deterministic(extractor):
    x = np.random.RandomState(1).uniform(0, 255, (2, 224, 224, 3)).astype(np.float32)
    assert np.allclose(extractor.extract(x), extractor.extract(x), atol=1e-5)


def test_batched_extraction_matches_single(cfg, extractor):
    train, _, _ = load_fer2013(cfg)
    pre = Preprocessor.from_config(cfg)
    idx = np.arange(5)
    Xb, yb = extract_features(train, idx, pre, extractor, batch_size=2, progress=False)
    X1, _ = extract_features(train, idx, pre, extractor, batch_size=5, progress=False)
    assert Xb.shape == (5, 1280) and np.array_equal(yb, train.labels[:5])
    assert np.allclose(Xb, X1, atol=1e-4)


def test_save_load_features(tmp_path):
    X = np.random.rand(4, 1280).astype(np.float32)
    y = np.arange(4)
    save_features(tmp_path, "train", X, y)
    X2, y2 = load_features(tmp_path, "train")
    assert np.array_equal(X, X2) and np.array_equal(y, y2)
    with pytest.raises(FileNotFoundError, match="02_extract_features"):
        load_features(tmp_path, "val")


def test_fine_tune_flag_not_silently_ignored(cfg):
    from src.features import EfficientNetExtractor
    cfg["features"]["fine_tune"] = True
    with pytest.raises(NotImplementedError):
        EfficientNetExtractor.from_config(cfg)
