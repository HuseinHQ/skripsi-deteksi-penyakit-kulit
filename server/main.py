import os
import secrets
import threading
import time
from collections import Counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Header, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader

# Rahasia bersama dengan Next.js. Wajib ada: server tidak boleh online tanpa pengaman.
API_KEY = os.environ.get("INFERENCE_API_KEY")
if not API_KEY:
    raise RuntimeError("INFERENCE_API_KEY belum diisi. Lokal: jalankan uvicorn dengan --env-file .env")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
# Model utama skripsi (Xception v4); bisa dioverride lewat env MODEL_PATH
MODEL_PATH = os.environ.get("MODEL_PATH") or os.path.join(MODEL_DIR, "model_kulit_xception_v4.keras")
IMG_SIZE = (299, 299)
MAX_BYTES = 10 * 1024 * 1024  # 10 MB
BATAS_TAMU = 10  # deteksi per IP dalam satu jendela waktu
JENDELA_DETIK = 60 * 60

with open(os.path.join(MODEL_DIR, "class_names.txt")) as f:
    CLASS_NAMES = f.read().splitlines()

# Model sudah berisi preprocess_input Xception, jadi input cukup RGB 0-255
model = tf.keras.models.load_model(MODEL_PATH)

app = FastAPI(title="Inference Server Deteksi Penyakit Kulit")


def cek_api_key(key: str | None = Security(APIKeyHeader(name="X-API-Key", auto_error=False))):
    # compare_digest: waktu banding tetap, jadi key tidak bisa ditebak dari lama respons
    if not secrets.compare_digest((key or "").encode(), API_KEY.encode()):
        raise HTTPException(401, "API key tidak valid")


# ponytail: hitungan di memori satu proses, hilang saat restart. Pindah ke Redis/DB jika worker > 1.
_hitungan: Counter[str] = Counter()
_awal_jendela = time.monotonic()
_lock = threading.Lock()  # /predict jalan di banyak thread


def pakai_kuota_tamu(ip: str) -> bool:
    """Fixed window counter: False jika IP ini sudah memakai BATAS_TAMU di jendela sekarang."""
    global _awal_jendela
    with _lock:
        if time.monotonic() - _awal_jendela >= JENDELA_DETIK:
            _hitungan.clear()
            _awal_jendela = time.monotonic()
        if _hitungan[ip] >= BATAS_TAMU:
            return False
        _hitungan[ip] += 1
        return True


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
@app.post("/predict", dependencies=[Security(cek_api_key)])
def predict_image(
    file: UploadFile = File(...),
    top_k: int = 3,
    x_guest_ip: str | None = Header(None),  # hanya dikirim Next.js jika pengunjung belum login
):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ukuran file maksimal 10 MB")
    try:
        x = preprocess(data)
    except tf.errors.InvalidArgumentError:
        raise HTTPException(400, "File bukan gambar yang valid")
    # Dicek setelah validasi: file rusak tidak mengurangi kuota, tapi sebelum inferensi yang mahal
    if x_guest_ip is not None and not pakai_kuota_tamu(x_guest_ip):
        raise HTTPException(429, "Kuota tamu habis")

    probs = model(x, training=False).numpy()[0]
    top = np.argsort(probs)[::-1][:max(1, min(top_k, len(CLASS_NAMES)))]
    predictions = [{"kelas": CLASS_NAMES[i], "probabilitas": round(float(probs[i]), 4)} for i in top]
    return {"prediksi": predictions[0]["kelas"], "confidence": predictions[0]["probabilitas"],
            "top_k": predictions, "model_version": os.path.basename(MODEL_PATH)}
