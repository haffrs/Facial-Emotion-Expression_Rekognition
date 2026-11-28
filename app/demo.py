"""Titik masuk aplikasi.  Jalankan:  python -m app.demo   (dari root proyek)

Opsi:
  --mode gradio   (default) antarmuka web Gradio
  --mode opencv   jendela OpenCV langsung (tekan q untuk keluar)
"""
from __future__ import annotations

import argparse
import sys

from .predictor import EmotionPredictor, ModelNotTrainedError
from src.utils import get_logger

log = get_logger("fer.app.demo")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Demo real-time FER-WKELM-RFO")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["gradio", "opencv"], default="gradio")
    ap.add_argument("--share", action="store_true", help="Gradio share link publik (default: lokal saja)")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args(argv)

    predictor, error = None, None
    try:
        predictor = EmotionPredictor(args.config)
    except ModelNotTrainedError as e:
        error = str(e)
        log.error(error)

    if args.mode == "opencv":
        if predictor is None:
            return 1
        from .camera import CameraError, run_opencv_window
        try:
            run_opencv_window(predictor, predictor.cfg["app"]["camera_index"])
        except CameraError as e:
            log.error(str(e))
            return 1
        return 0

    from .ui import build_ui
    cfg_app = predictor.cfg["app"] if predictor else {"host": "127.0.0.1", "port": 7860}
    demo = build_ui(predictor, error)
    demo.queue().launch(server_name=cfg_app["host"], server_port=args.port or cfg_app["port"], share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
