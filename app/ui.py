"""Antarmuka Gradio: tab Webcam (streaming) dan Upload Gambar."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .predictor import EmotionPredictor

INTRO = """# FER-WKELM-RFO: Pengenalan Ekspresi Wajah
EfficientNetB0 (ekstraktor fitur) → WKELM (classifier) dengan hyperparameter dari Red Fox Optimizer.

**Catatan confidence:** WKELM tidak menghasilkan probabilitas. Angka persen yang ditampilkan adalah
*pseudo-probabilitas* `softmax(skor/T)` dengan temperatur T dikalibrasi pada validation set. Nilainya
mencerminkan keyakinan relatif model, bukan jaminan probabilistik, dan dapat tidak akurat pada wajah/kondisi
yang berbeda dari FER2013."""


def build_ui(predictor: Optional[EmotionPredictor], error_message: Optional[str] = None):
    import gradio as gr

    def _guard(img):
        if predictor is None:
            return None, error_message or "Model belum dilatih."
        if img is None:
            return None, "Menunggu gambar..."
        return None, None

    def run(img: Optional[np.ndarray], fallback: bool = False):
        pre, msg = _guard(img)
        if msg is not None:
            return img, msg
        results = predictor.predict(np.ascontiguousarray(img[..., :3]), fallback_whole_image=fallback)
        return predictor.annotate(img[..., :3], results), predictor.describe(results)

    with gr.Blocks(title="FER-WKELM-RFO") as demo:
        gr.Markdown(INTRO)
        if predictor is None:
            gr.Markdown(f"### ⚠️ Model belum tersedia\n```\n{error_message}\n```")
        with gr.Tab("Webcam"):
            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
            out_img = gr.Image(label="Hasil", type="numpy")
            out_txt = gr.Textbox(label="Prediksi", lines=4)
            every = predictor.cfg["app"].get("stream_every_n_frames", 1) if predictor else 1
            cam.stream(lambda im: run(im, False), cam, [out_img, out_txt], stream_every=max(0.2, 0.2 * every),
                       time_limit=None, concurrency_limit=1)
        with gr.Tab("Upload Gambar"):
            up = gr.Image(sources=["upload"], type="numpy", label="Unggah gambar")
            fb = gr.Checkbox(value=True, label="Jika wajah tidak terdeteksi, pakai seluruh gambar (mis. crop 48x48 FER2013)")
            btn = gr.Button("Prediksi")
            up_img = gr.Image(label="Hasil", type="numpy")
            up_txt = gr.Textbox(label="Prediksi", lines=4)
            btn.click(run, [up, fb], [up_img, up_txt])
    return demo
