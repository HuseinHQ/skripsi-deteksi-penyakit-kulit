# Server inferensi FastAPI. Wajib set env INFERENCE_API_KEY saat menjalankan container.
FROM python:3.10-slim

# User non-root dengan UID 1000 (syarat Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# Dependency disalin lebih dulu: layer ini dipakai ulang selama requirements tidak berubah
COPY server/requirements.txt server/
RUN pip install --no-cache-dir -r server/requirements.txt

COPY --chown=user model/ model/
COPY --chown=user server/ server/

USER user
ENV PYTHONUNBUFFERED=1
EXPOSE 7860
# PORT diisi otomatis oleh Cloud Run; Hugging Face memakai 7860.
# Satu worker saja: kuota tamu dihitung di memori proses.
CMD ["sh", "-c", "exec python -m uvicorn --app-dir server main:app --host 0.0.0.0 --port ${PORT:-7860}"]
