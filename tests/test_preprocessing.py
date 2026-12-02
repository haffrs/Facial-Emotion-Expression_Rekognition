import numpy as np
import pytest

from src.preprocessing import FaceDetector, Preprocessor, to_gray


def _lowcontrast():
    rng = np.random.RandomState(0)
    return (120 + rng.randint(0, 12, (48, 48))).astype(np.uint8)


def test_output_shape_dtype_range():
    out = Preprocessor(224)(_lowcontrast())
    assert out.shape == (224, 224, 3) and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 255.0
    assert np.allclose(out[..., 0], out[..., 1]) and np.allclose(out[..., 1], out[..., 2])


def test_clahe_increases_contrast():
    img = _lowcontrast()
    with_c = Preprocessor(224, clahe_enabled=True)(img)
    without = Preprocessor(224, clahe_enabled=False)(img)
    assert with_c.std() > without.std() * 1.5
    assert not np.allclose(with_c, without)


def test_rgb_and_gray_input_equivalent():
    g = _lowcontrast()
    rgb = np.repeat(g[:, :, None], 3, axis=2)
    p = Preprocessor(224)
    assert np.allclose(p(g), p(rgb, rgb_input=True))
    assert to_gray(rgb).shape == (48, 48)
    with pytest.raises(ValueError):
        to_gray(np.zeros((2, 2, 2, 2)))


def test_face_detection_fallback_to_original():
    """Pada derau/gambar kecil tanpa wajah, detektor gagal -> gambar asli dipakai (tidak error)."""
    det = FaceDetector("haar", haar_min_size=30)
    p = Preprocessor(224, clahe_enabled=False, detector=det)
    img = _lowcontrast()
    cropped, found = p.crop_face(img)
    assert found is False and cropped is img
    assert p(img).shape == (224, 224, 3)


def test_same_pipeline_for_batch_and_single():
    imgs = [_lowcontrast(), _lowcontrast()[::-1].copy()]
    p = Preprocessor(224)
    b = p.process_batch(imgs)
    assert b.shape == (2, 224, 224, 3)
    assert np.allclose(b[0], p(imgs[0])) and np.allclose(b[1], p(imgs[1]))


def test_from_config_and_invalid_detector(cfg):
    p = Preprocessor.from_config(cfg)
    assert p.input_size == 224 and p.detector is not None and p.detector.method == "mtcnn"
    assert Preprocessor.from_config(cfg, use_detector=False).detector is None
    assert Preprocessor.from_config(cfg, clahe=False).clahe_enabled is False
    with pytest.raises(ValueError):
        FaceDetector("yolo")
