#!/usr/bin/env bash
# Deploy server inferensi ke Google Cloud Run. Aman dijalankan berulang kali.
# Syarat: `gcloud auth login`, project dengan billing aktif, dan .env berisi INFERENCE_API_KEY.
# Pakai: server/deploy.sh PROJECT_ID
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT=${1:?Pakai: server/deploy.sh PROJECT_ID}
REGION=asia-southeast1 # Singapura
SERVICE=deteksi-kulit-api
SECRET=inference-api-key
gc() { gcloud --project "$PROJECT" --quiet "$@"; }

KEY=$(sed -n 's/^INFERENCE_API_KEY=//p' .env)
[ -n "$KEY" ] || { echo "INFERENCE_API_KEY belum ada di .env" >&2; exit 1; }

gc services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com compute.googleapis.com

# Service account bawaan: boleh mem-build image dan membaca secret
SA="$(gc projects describe "$PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
gc projects add-iam-policy-binding "$PROJECT" --condition=None \
  --member="serviceAccount:$SA" --role=roles/run.builder >/dev/null

# API key disimpan di Secret Manager; versi baru hanya dibuat jika nilainya berubah
gc secrets describe "$SECRET" >/dev/null 2>&1 || gc secrets create "$SECRET" --replication-policy=automatic
if [ "$(gc secrets versions access latest --secret="$SECRET" 2>/dev/null)" != "$KEY" ]; then
  printf %s "$KEY" | gc secrets versions add "$SECRET" --data-file=-
fi
gc secrets add-iam-policy-binding "$SECRET" \
  --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor >/dev/null

# allow-unauthenticated: aksesnya dijaga X-API-Key di FastAPI.
# max-instances 1: kuota tamu dihitung di memori proses, sekaligus membatasi biaya.
gc run deploy "$SERVICE" --source . --region "$REGION" \
  --cpu 1 --memory 2Gi --cpu-boost --concurrency 8 --timeout 60 \
  --min-instances 0 --max-instances 1 --allow-unauthenticated \
  --set-secrets "INFERENCE_API_KEY=$SECRET:latest"

URL=$(gc run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')
echo "INFERENCE_API_URL=$URL"
curl -sf --max-time 120 "$URL/" && echo
