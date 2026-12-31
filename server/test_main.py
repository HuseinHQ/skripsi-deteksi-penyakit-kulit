"""Jalankan: CUDA_VISIBLE_DEVICES= python3 server/test_main.py"""
import glob
import os
import sys

os.environ["INFERENCE_API_KEY"] = "kunci-tes"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main
from fastapi.testclient import TestClient

client = TestClient(main.app)
KEY = {"X-API-Key": "kunci-tes"}
img = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "dermnet", "*", "*.jpg")))[0]
with open(img, "rb") as f:
    GAMBAR = f.read()


def kirim(headers, data=GAMBAR):
    return client.post("/predict", files={"file": ("x.jpg", data, "image/jpeg")}, headers=headers)


r = kirim(KEY)
assert r.status_code == 200, r.text
body = r.json()
assert body["prediksi"] in main.CLASS_NAMES and len(body["top_k"]) == 3
assert body["model_version"].endswith(".keras")
assert 0 <= body["confidence"] <= 1
print("✓ gambar valid:", body["prediksi"], body["confidence"])

assert kirim(KEY, b"bukan gambar").status_code == 400
print("✓ file bukan gambar -> 400")

for salah in ({}, {"X-API-Key": ""}, {"X-API-Key": "salah"}, {"X-API-Key": "kunci-tés".encode()}):
    assert kirim(salah).status_code == 401, salah
print("✓ tanpa key / key salah -> 401")

tamu = {**KEY, "X-Guest-IP": "1.1.1.1"}
assert kirim(tamu, b"bukan gambar").status_code == 400  # tidak mengurangi kuota
for _ in range(main.BATAS_TAMU):
    assert kirim(tamu).status_code == 200
assert kirim(tamu).status_code == 429
print(f"✓ tamu: {main.BATAS_TAMU} kali boleh, berikutnya -> 429")

assert kirim({**KEY, "X-Guest-IP": "2.2.2.2"}).status_code == 200
assert kirim(KEY).status_code == 200
print("✓ IP lain dan pengguna login tidak ikut terblokir")

main._awal_jendela -= main.JENDELA_DETIK  # majukan waktu satu jendela
assert kirim(tamu).status_code == 200
print("✓ kuota kembali setelah satu jendela")

assert client.get("/").status_code == 200
print("✓ semua tes lulus")
