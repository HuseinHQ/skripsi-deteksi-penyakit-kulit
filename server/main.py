from fastapi import FastAPI
from fastapi.responses import JSONResponse

# Inisialisasi aplikasi (mirip const app = express())
app = FastAPI(title="Inference Server Deteksi Penyakit Kulit")

# Endpoint Health Check (Untuk memastikan server berjalan)
@app.get("/")
async def root():
    return {"status": "Server berjalan dengan baik", "model": "CNN Xception"}

# Endpoint untuk Prediksi
@app.post("/predict")
async def predict_image():
    # Nanti kita akan tambahkan logika penerimaan file gambar 
    # dan proses model Xception di sini
    return {"message": "Endpoint prediksi siap diimplementasikan"}