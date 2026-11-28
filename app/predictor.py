"""Prediktor emosi: deteksi wajah -> preprocessing (SAMA dengan training) -> EfficientNetB0 -> WKELM.

Tidak ada prediksi palsu: bila model belum dilatih, `ModelNotTrainedError` dilempar.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.preprocessing import FaceDetector, Preprocessor  # noqa: E402
from src.utils import get_logger, load_config, load_json, resolve_path  # noqa: E402
from src.wkelm import WKELM  # noqa: E402

log = get_logger("fer.app")

COLORS = {"Angry": (220, 50, 50), "Disgust": (120, 160, 40), "Fear": (150, 80, 200), "Happy": (40, 180, 70),
          "Sad": (60, 100, 220), "Surprise": (240, 170, 30), "Neutral": (150, 150, 150)}


class ModelNotTrainedError(RuntimeError):
    """Model WKELM belum ada (belum dilatih)."""


@dataclass
class FaceResult:
    box: Tuple[int, int, int, int]
    label: str
    class_index: int
    confidence: Optional[float]                 # None bila model tidak punya probabilitas terkalibrasi
    scores: List[float] = field(default_factory=list)   # skor keputusan mentah WKELM
    face_detected: bool = True


class EmotionPredictor:
    def __init__(self, config_path: Optional[str] = None, extractor=None):
        self.cfg = load_config(config_path)
        models_dir = resolve_path(self.cfg["paths"]["models_dir"])
        model_path = models_dir / "wkelm_best.npz"
        if not model_path.exists():
            raise ModelNotTrainedError(
                "Model belum dilatih. Jalankan pipeline terlebih dahulu:\n"
                "  python scripts/01_make_splits.py\n  python scripts/02_extract_features.py\n"
                "  python scripts/03_train_wkelm_rfo.py")
        self.model = WKELM.load(model_path)
        self.class_names: List[str] = self.cfg["dataset"]["class_names"]
        self.preprocessor = self._load_training_preprocessor(models_dir)
        wc = self.cfg["preprocessing"]["webcam_face_detection"]
        self.detector = FaceDetector.from_config(wc)
        self._extractor = extractor
        self.max_faces = self.cfg["app"]["max_faces"]

    def _load_training_preprocessor(self, models_dir: Path) -> Preprocessor:
        """Gunakan pengaturan preprocessing yang TERSIMPAN saat ekstraksi fitur (konsistensi train/inferensi)."""
        pc = models_dir / "preprocessing_config.json"
        if pc.exists():
            d = load_json(pc)
            return Preprocessor(d["input_size"], d["clahe"]["enabled"], d["clahe"]["clip_limit"],
                                d["clahe"]["tile_grid_size"], detector=None)
        log.warning("preprocessing_config.json tidak ada; memakai pengaturan dari configs/default.yaml.")
        return Preprocessor.from_config(self.cfg, use_detector=False)

    @property
    def extractor(self):
        if self._extractor is None:
            from src.features import EfficientNetExtractor
            self._extractor = EfficientNetExtractor.from_config(self.cfg)
        return self._extractor

    # ------------------------------------------------------------------
    def _classify_faces(self, faces: List[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        batch = self.preprocessor.process_batch(faces, already_cropped=True)
        feats = self.extractor.extract(batch)
        scores = self.model.decision_function(feats)
        proba = self.model.predict_proba(feats) if self.model.supports_proba else None
        return scores, proba

    def predict(self, rgb: np.ndarray, fallback_whole_image: bool = False) -> List[FaceResult]:
        """rgb: uint8 (H, W, 3) RGB. Mengembalikan hasil per wajah (terbesar lebih dulu)."""
        dets = self.detector.detect(rgb, rgb_input=True)[: self.max_faces]
        boxes, crops, detected = [], [], True
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for (x, y, w, h), _ in dets:
            boxes.append((x, y, w, h))
            crops.append(gray[y:y + h, x:x + w])
        if not crops and fallback_whole_image:
            H, W = gray.shape
            boxes, crops, detected = [(0, 0, W, H)], [gray], False
        if not crops:
            return []
        scores, proba = self._classify_faces(crops)
        results = []
        for i, box in enumerate(boxes):
            k = int(np.argmax(scores[i]))
            results.append(FaceResult(box, self.class_names[k], k,
                                      None if proba is None else float(proba[i, k]), scores[i].tolist(), detected))
        return results

    def annotate(self, rgb: np.ndarray, results: List[FaceResult]) -> np.ndarray:
        out = rgb.copy()
        for r in results:
            x, y, w, h = r.box
            color = COLORS.get(r.label, (255, 255, 255))
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            text = r.label if r.confidence is None else f"{r.label} {r.confidence * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ytxt = max(y, th + 8)
            cv2.rectangle(out, (x, ytxt - th - 8), (x + tw + 6, ytxt), color, -1)
            cv2.putText(out, text, (x + 3, ytxt - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def describe(self, results: List[FaceResult]) -> str:
        if not results:
            return "Tidak ada wajah terdeteksi."
        lines = []
        for i, r in enumerate(results, 1):
            conf = ("confidence: n/a (model tanpa kalibrasi probabilitas)" if r.confidence is None
                    else f"confidence (pseudo-probabilitas terkalibrasi): {r.confidence * 100:.1f}%")
            note = "" if r.face_detected else " [wajah tidak terdeteksi; seluruh gambar dipakai]"
            lines.append(f"Wajah {i}: {r.label} | {conf}{note}")
        return "\n".join(lines)
