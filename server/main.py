import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
# Model terbaik yang ada; bisa dioverride lewat env MODEL_PATH
MODEL_PATH = os.environ.get("MODEL_PATH") or next(
    p for p in (os.path.join(MODEL_DIR, f) for f in
                ("model_kulit_xception_v3_ft.keras", "model_kulit_xception_v3.keras"))
    if os.path.exists(p)
)
IMG_SIZE = (299, 299)
MAX_BYTES = 10 * 1024 * 1024  # 10 MB

with open(os.path.join(MODEL_DIR, "class_names.txt")) as f:
    CLASS_NAMES = f.read().splitlines()

# Model sudah berisi preprocess_input Xception, jadi input cukup RGB 0-255
model = tf.keras.models.load_model(MODEL_PATH)

app = FastAPI(title="Inference Server Deteksi Penyakit Kulit")


def preprocess(data: bytes) -> tf.Tensor:
    """Bytes gambar -> tensor (1, 299, 299, 3), sama seperti image_dataset_from_directory."""
    # Decoder TF (bukan PIL) agar piksel identik dengan pipeline training
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    x = tf.image.resize(img, IMG_SIZE)  # bilinear, hasil float32
    return x[tf.newaxis]


@app.get("/")
async def root():
    return {"status": "Server berjalan dengan baik", "model": os.path.basename(MODEL_PATH)}


# `def` (bukan async) agar inferensi jalan di threadpool, tidak memblokir event loop
@app.post("/predict")
def predict_image(file: UploadFile = File(...), top_k: int = 3):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ukuran file maksimal 10 MB")
    try:
        x = preprocess(data)
    except tf.errors.InvalidArgumentError:
        raise HTTPException(400, "File bukan gambar yang valid")

    probs = model(x, training=False).numpy()[0]
    top = np.argsort(probs)[::-1][:max(1, min(top_k, len(CLASS_NAMES)))]
    predictions = [{"kelas": CLASS_NAMES[i], "probabilitas": round(float(probs[i]), 4)} for i in top]
    return {"prediksi": predictions[0]["kelas"], "confidence": predictions[0]["probabilitas"],
            "top_k": predictions}
