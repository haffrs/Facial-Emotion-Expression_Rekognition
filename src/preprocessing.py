"""Pipeline preprocessing (SAMA untuk training dan inferensi webcam).

Urutan: (gray) -> [deteksi wajah + crop, opsional, fallback ke gambar asli] -> [CLAHE, opsional]
        -> resize 224x224 (cubic) -> replikasi ke 3 kanal -> float32 rentang [0, 255].

Normalisasi EfficientNetB0: model Keras `EfficientNetB0` sudah memuat lapisan Rescaling/Normalization
di dalamnya dan *mengharapkan input piksel 0-255*; `keras.applications.efficientnet.preprocess_input`
adalah fungsi identitas. Karena itu keluaran modul ini sengaja dibiarkan pada rentang [0, 255]
dan normalisasi dilakukan oleh backbone (lihat src/features.py).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .utils import get_logger

log = get_logger("fer.preprocessing")

Box = Tuple[int, int, int, int]  # (x, y, w, h)


def read_image_gray(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Gagal membaca gambar: {path}")
    return img


def to_gray(img: np.ndarray, rgb_input: bool = True) -> np.ndarray:
    """Konversi ke grayscale uint8 (H, W). `rgb_input=False` berarti 3 kanal berurutan BGR."""
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] == 1:
        gray = img[:, :, 0]
    elif img.ndim == 3 and img.shape[2] in (3, 4):
        if img.shape[2] == 4:
            img = img[:, :, :3]
        code = cv2.COLOR_RGB2GRAY if rgb_input else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(img, code)
    else:
        raise ValueError(f"Bentuk gambar tidak didukung: {img.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


class FaceDetector:
    """Detektor wajah: 'haar' (bawaan OpenCV, tanpa unduhan) atau 'mtcnn' (opsional, paket `mtcnn`)."""

    def __init__(self, method: str = "haar", min_confidence: float = 0.9, margin: float = 0.1,
                 haar_scale_factor: float = 1.1, haar_min_neighbors: int = 5, haar_min_size: int = 30,
                 haar_cascade_path: Optional[str] = None, mtcnn_pad: float = 0.0):
        self.haar_cascade_path = haar_cascade_path
        # Padding (rasio terhadap sisi pendek) yang ditambahkan SEBELUM MTCNN. Perlu untuk gambar yang sudah berupa
        # crop wajah (FER2013 48x48): tanpa ruang di sekeliling wajah, P-Net sering gagal. 0 = nonaktif.
        self.mtcnn_pad = float(mtcnn_pad)
        self.method = method.lower()
        self.min_confidence = min_confidence
        self.margin = margin
        self.haar_scale_factor = haar_scale_factor
        self.haar_min_neighbors = haar_min_neighbors
        self.haar_min_size = haar_min_size
        self._haar = None
        self._mtcnn = None
        if self.method not in ("haar", "mtcnn"):
            raise ValueError("face_detection.method harus 'haar' atau 'mtcnn'.")

    @classmethod
    def from_config(cls, section: Dict[str, Any]) -> "FaceDetector":
        return cls(section.get("method", "haar"), section.get("min_confidence", 0.9), section.get("margin", 0.1),
                   section.get("haar_scale_factor", 1.1), section.get("haar_min_neighbors", 5),
                   section.get("haar_min_size", 30), section.get("haar_cascade_path"), section.get("mtcnn_pad", 0.0))

    def _find_haar_file(self) -> str:
        """Cari file cascade: path kustom (konfigurasi) -> bawaan OpenCV 4.x -> models/. OpenCV 5.x pip TIDAK membawanya."""
        from .utils import PROJECT_ROOT
        name = "haarcascade_frontalface_default.xml"
        candidates = []
        if self.haar_cascade_path:
            candidates.append(Path(self.haar_cascade_path))
        data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if data_dir:
            candidates.append(Path(data_dir) / name)
        candidates.append(PROJECT_ROOT / "models" / name)
        for c in candidates:
            if c.is_file():
                return str(c)
        raise FileNotFoundError(
            "File Haar cascade tidak ditemukan. Dicari di: " + ", ".join(str(c) for c in candidates) + ".\n"
            "Solusi: (1) gunakan OpenCV 4.x (`pip install \"opencv-python>=4.8,<5\"`), atau (2) unduh "
            f"{name} dari https://github.com/opencv/opencv/tree/4.x/data/haarcascades lalu letakkan di models/ "
            "atau isi preprocessing.*.haar_cascade_path di configs/default.yaml, atau (3) pakai method: mtcnn.")

    def _get_haar(self):
        if self._haar is None:
            path = self._find_haar_file()
            self._haar = cv2.CascadeClassifier(path)
            if self._haar.empty():
                raise RuntimeError(f"Gagal memuat Haar cascade: {path}")
        return self._haar

    def _get_mtcnn(self):
        if self._mtcnn is None:
            try:
                from mtcnn import MTCNN  # type: ignore
            except ImportError as e:
                raise ImportError("MTCNN dipilih tetapi paket 'mtcnn' belum terpasang. "
                                  "Jalankan `pip install mtcnn` atau gunakan method: haar.") from e
            self._mtcnn = MTCNN()
        return self._mtcnn

    def detect(self, gray_or_rgb: np.ndarray, rgb_input: bool = True) -> List[Tuple[Box, float]]:
        """Kembalikan [((x, y, w, h), skor)], terurut dari wajah terbesar."""
        H, W = gray_or_rgb.shape[:2]
        out: List[Tuple[Box, float]] = []
        if self.method == "haar":
            gray = to_gray(gray_or_rgb, rgb_input)
            boxes = self._get_haar().detectMultiScale(
                gray, scaleFactor=self.haar_scale_factor, minNeighbors=self.haar_min_neighbors,
                minSize=(self.haar_min_size, self.haar_min_size))
            out = [((int(x), int(y), int(w), int(h)), 1.0) for (x, y, w, h) in boxes]
        else:
            rgb = gray_or_rgb
            if rgb.ndim == 2:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
            elif not rgb_input:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            pad = int(round(min(H, W) * self.mtcnn_pad)) if self.mtcnn_pad > 0 else 0
            if pad > 0:
                rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            for d in self._get_mtcnn().detect_faces(rgb):
                if d.get("confidence", 0) >= self.min_confidence:
                    x, y, w, h = d["box"]
                    x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)          # kembalikan ke koordinat asli
                    x1, y1 = min(W, int(x) - pad + int(w)), min(H, int(y) - pad + int(h))
                    if x1 - x0 >= 1 and y1 - y0 >= 1:
                        out.append(((x0, y0, x1 - x0, y1 - y0), float(d["confidence"])))
        out.sort(key=lambda t: t[0][2] * t[0][3], reverse=True)
        return [(self._expand(b, W, H), s) for b, s in out]

    def _expand(self, box: Box, W: int, H: int) -> Box:
        x, y, w, h = box
        mx, my = int(w * self.margin), int(h * self.margin)
        x0, y0 = max(0, x - mx), max(0, y - my)
        x1, y1 = min(W, x + w + mx), min(H, y + h + my)
        return (x0, y0, x1 - x0, y1 - y0)


class Preprocessor:
    """Preprocessing tunggal untuk training & inferensi."""

    def __init__(self, input_size: int = 224, clahe_enabled: bool = True, clahe_clip_limit: float = 2.0,
                 clahe_tile_grid: int = 8, detector: Optional[FaceDetector] = None):
        self.input_size = int(input_size)
        self.clahe_enabled = bool(clahe_enabled)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid = int(clahe_tile_grid)
        self.detector = detector
        self._clahe = None
        self.det_total = 0   # jumlah gambar yang diproses detektor
        self.det_ok = 0      # jumlah yang wajahnya berhasil terdeteksi
        self.last_detected = True            # status deteksi gambar terakhir (True bila tidak perlu deteksi)
        self.last_batch_detected: List[bool] = []   # status deteksi per gambar pada process_batch terakhir

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], clahe: Optional[bool] = None, use_detector: Optional[bool] = None) -> "Preprocessor":
        p = cfg["preprocessing"]
        det_cfg = p["face_detection"]
        enable_det = det_cfg["enabled"] if use_detector is None else use_detector
        return cls(
            input_size=p["input_size"],
            clahe_enabled=p["clahe"]["enabled"] if clahe is None else clahe,
            clahe_clip_limit=p["clahe"]["clip_limit"],
            clahe_tile_grid=p["clahe"]["tile_grid_size"],
            detector=FaceDetector.from_config(det_cfg) if enable_det else None,
        )

    def config_dict(self) -> Dict[str, Any]:
        return {
            "input_size": self.input_size,
            "clahe": {"enabled": self.clahe_enabled, "clip_limit": self.clahe_clip_limit,
                      "tile_grid_size": self.clahe_tile_grid},
            "face_detection": None if self.detector is None else {
                "method": self.detector.method, "margin": self.detector.margin},
            "output_range": "[0, 255] float32 RGB (normalisasi dilakukan oleh EfficientNetB0)",
        }

    # -- langkah-langkah
    def _get_clahe(self):
        if self._clahe is None:
            self._clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit,
                                          tileGridSize=(self.clahe_tile_grid, self.clahe_tile_grid))
        return self._clahe

    def crop_face(self, gray: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Crop wajah terbesar. Gagal deteksi -> gambar asli (fallback). Mengembalikan (gambar, terdeteksi)."""
        if self.detector is None:
            return gray, False
        self.det_total += 1
        dets = self.detector.detect(gray)
        if not dets:
            return gray, False
        x, y, w, h = dets[0][0]
        if w < 8 or h < 8:
            return gray, False
        self.det_ok += 1
        return gray[y:y + h, x:x + w], True

    def reset_detection_stats(self) -> None:
        self.det_total = 0
        self.det_ok = 0

    def detection_stats(self) -> Dict[str, Any]:
        """Statistik deteksi wajah sejak reset terakhir (untuk laporan: berapa persen wajah berhasil dideteksi)."""
        rate = (self.det_ok / self.det_total) if self.det_total else None
        return {"total": self.det_total, "detected": self.det_ok, "failed": self.det_total - self.det_ok,
                "rate": rate}

    def apply_clahe(self, gray: np.ndarray) -> np.ndarray:
        return self._get_clahe().apply(gray) if self.clahe_enabled else gray

    def __call__(self, img: np.ndarray, rgb_input: bool = True, already_cropped: bool = False) -> np.ndarray:
        """img: uint8 gray (H,W) atau 3 kanal. Keluaran: float32 (S, S, 3) rentang [0, 255]."""
        gray = to_gray(img, rgb_input)
        self.last_detected = True
        if not already_cropped:
            gray, det = self.crop_face(gray)
            self.last_detected = bool(det) if self.detector is not None else True
        gray = self.apply_clahe(gray)
        interp = cv2.INTER_CUBIC if gray.shape[0] < self.input_size else cv2.INTER_AREA
        gray = cv2.resize(gray, (self.input_size, self.input_size), interpolation=interp)
        rgb = np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32)
        return np.clip(rgb, 0.0, 255.0)

    def process_batch(self, images: List[np.ndarray], **kw) -> np.ndarray:
        outs, flags = [], []
        for im in images:
            outs.append(self(im, **kw))
            flags.append(self.last_detected)
        self.last_batch_detected = flags
        return np.stack(outs, axis=0)