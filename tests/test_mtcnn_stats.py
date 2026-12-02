"""Uji statistik deteksi wajah (dilewati bila paket mtcnn/tensorflow tidak tersedia)."""
import numpy as np
import pytest

from src.preprocessing import FaceDetector, Preprocessor


class _FakeDetector(FaceDetector):
    """Detektor palsu: wajah 'ditemukan' hanya bila gambar cukup terang (tanpa model)."""

    def __init__(self):
        super().__init__("haar")

    def detect(self, gray_or_rgb, rgb_input=True):
        return [((2, 2, 40, 40), 1.0)] if gray_or_rgb.mean() > 100 else []


def test_detection_stats_counts_success_and_fallback():
    pre = Preprocessor(input_size=64, detector=_FakeDetector())
    bright, dark = np.full((48, 48), 200, np.uint8), np.zeros((48, 48), np.uint8)
    out = pre.process_batch([bright, dark, bright], already_cropped=False)
    assert out.shape == (3, 64, 64, 3)
    s = pre.detection_stats()
    assert (s["total"], s["detected"], s["failed"]) == (3, 2, 1)
    assert s["rate"] == pytest.approx(2 / 3)
    pre.reset_detection_stats()
    assert pre.detection_stats()["total"] == 0


def test_no_detector_means_no_stats():
    pre = Preprocessor(input_size=64, detector=None)
    pre.process_batch([np.zeros((48, 48), np.uint8)], already_cropped=False)
    assert pre.detection_stats()["total"] == 0


def test_real_mtcnn_detects_face_and_falls_back_on_blank():
    pytest.importorskip("mtcnn")
    pytest.importorskip("tensorflow")
    import cv2
    from skimage import data
    img = data.astronaut()
    face = img[64:171, 182:265]
    g = cv2.cvtColor(cv2.resize(face, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    pre = Preprocessor(input_size=64, detector=FaceDetector("mtcnn", min_confidence=0.9, mtcnn_pad=0.25))
    pre.process_batch([g, np.zeros((48, 48), np.uint8)], already_cropped=False)
    s = pre.detection_stats()
    assert s["total"] == 2 and s["detected"] == 1 and s["failed"] == 1
