"""Akses webcam dengan OpenCV + loop jendela OpenCV (alternatif tanpa Gradio)."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class Webcam:
    """Context manager VideoCapture. read_rgb() mengembalikan frame RGB uint8."""

    def __init__(self, index: int = 0, width: Optional[int] = 640, height: Optional[int] = 480):
        self.index, self.width, self.height = index, width, height
        self.cap: Optional[cv2.VideoCapture] = None

    def open(self) -> "Webcam":
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            self.cap.release()
            raise CameraError(f"Webcam indeks {self.index} tidak dapat dibuka. Periksa izin kamera / ubah app.camera_index.")
        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return self

    def read_rgb(self) -> Optional[np.ndarray]:
        ok, frame = self.cap.read()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()


def run_opencv_window(predictor, camera_index: int = 0, every_n: int = 1) -> None:
    """Jendela real-time OpenCV. Tekan 'q' untuk keluar."""
    last = []
    with Webcam(camera_index) as cam:
        i = 0
        while True:
            rgb = cam.read_rgb()
            if rgb is None:
                break
            if i % max(1, every_n) == 0:
                last = predictor.predict(rgb)
            shown = predictor.annotate(rgb, last)
            cv2.imshow("FER-WKELM-RFO (tekan q untuk keluar)", cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            i += 1
    cv2.destroyAllWindows()
