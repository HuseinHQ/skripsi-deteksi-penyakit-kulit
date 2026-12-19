"""Jalankan: CUDA_VISIBLE_DEVICES= python3 server/test_main.py"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi.testclient import TestClient
from main import CLASS_NAMES, app

client = TestClient(app)
img = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "dermnet", "*", "*.jpg")))[0]

with open(img, "rb") as f:
    r = client.post("/predict", files={"file": ("x.jpg", f, "image/jpeg")})
assert r.status_code == 200, r.text
body = r.json()
assert body["prediksi"] in CLASS_NAMES and len(body["top_k"]) == 3
assert body["model_version"].endswith(".keras")
assert 0 <= body["confidence"] <= 1
print("✓ gambar valid:", body["prediksi"], body["confidence"])

r = client.post("/predict", files={"file": ("x.jpg", b"bukan gambar", "image/jpeg")})
assert r.status_code == 400, r.text
print("✓ file bukan gambar -> 400")

assert client.get("/").status_code == 200
print("✓ semua tes lulus")
