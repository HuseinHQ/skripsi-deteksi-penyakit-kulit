#!/usr/bin/env python3
"""
Resume training — jalankan TAHAP 2 (Fine-tuning) saja.

Memuat model terbaik dari tahap 1 (yang sudah tersimpan oleh ModelCheckpoint),
lalu melanjutkan fine-tuning pada base model Xception tanpa mengulang tahap 1.

Cara pakai:
    cd /home/husein/coding/skripsi-deteksi-penyakit-kulit
    source .env.cuda
    python3 model/resume_finetune.py
"""

import os
import ssl

# ==========================================
# SETUP CUDA PATHS (sama seperti train.py)
# ==========================================  
cuda_path_variants = [
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/cuda_runtime/lib",
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/cudnn/lib",
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/cublas/lib",
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/cuda_cupti/lib",
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/cufft/lib",
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/curand/lib",
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/cusolver/lib",
    "/home/husein/.local/lib/python3.10/site-packages/nvidia/cusparse/lib",
]
existing_ld_lib_path = os.environ.get('LD_LIBRARY_PATH', '')
new_ld_lib_path = ':'.join([p for p in cuda_path_variants if os.path.exists(p)])
os.environ['LD_LIBRARY_PATH'] = f"{new_ld_lib_path}:{existing_ld_lib_path}" if new_ld_lib_path else existing_ld_lib_path
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

tf.get_logger().setLevel('ERROR')
ssl._create_default_https_context = ssl._create_unverified_context

# ==========================================
# GPU DETECTION
# ==========================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"✓ GPU Detected: {len(gpus)} GPU(s), memory growth ENABLED")
else:
    print("⚠️ NO GPU DETECTED - Training di CPU")

# ==========================================
# KONFIGURASI
# ==========================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_CHOICE = "dataset_80_10_10_clean"
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", DATASET_CHOICE)

IMG_SIZE = (299, 299)
BATCH_SIZE = 32
EPOCHS_FINETUNE = 20       # Lanjutan: v3 masih naik di epoch terakhir train.py
FINE_TUNE_LR = 1e-5        # Learning rate kecil untuk fine-tuning
FINE_TUNE_AT = 80          # Selaraskan dengan konfigurasi training utama

MODEL_STAGE1_PATH = os.path.join(PROJECT_ROOT, "model", "model_kulit_xception_v3.keras")
MODEL_FINAL_PATH = os.path.join(PROJECT_ROOT, "model", "model_kulit_xception_v3_ft.keras")
CLASS_NAMES_PATH = os.path.join(PROJECT_ROOT, "model", "class_names.txt")

print(f"\nResume fine-tuning dari model: {MODEL_STAGE1_PATH}")

# ==========================================
# MUAT DATA
# ==========================================
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATASET_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)
val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATASET_DIR}/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)
test_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATASET_DIR}/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.prefetch(buffer_size=AUTOTUNE)

# ==========================================
# MUAT MODEL TAHAP 1
# ==========================================
print(f"\n🔄 Memuat model tahap 1 dari: {MODEL_STAGE1_PATH}")
if not os.path.exists(MODEL_STAGE1_PATH):
    raise FileNotFoundError(
        f"Model tahap 1 tidak ditemukan di {MODEL_STAGE1_PATH}.\n"
        "Jalankan dulu: python3 model/train.py (tahap 1) sampai selesai."
    )

model = tf.keras.models.load_model(MODEL_STAGE1_PATH)

# Temukan base Xception di dalam model
base_model = None
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and "xception" in layer.name.lower():
        base_model = layer
        break

if base_model is None:
    raise ValueError("Base model Xception tidak ditemukan di dalam model yang dimuat!")

print(f"✓ Base model ditemukan: {base_model.name}")

# ==========================================
# FINE-TUNING: Buka base model
# ==========================================
print("\n🔓 Membuka base model untuk fine-tuning...")
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

# Jaga BatchNorm tetap dibekukan agar stabil
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"✓ {trainable_count} layer base model dibuka")

# Recompile dengan learning rate kecil
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Baseline = val_accuracy model awal, agar model final hanya disimpan jika lebih baik
_, base_val_acc = model.evaluate(val_dataset, verbose=0)
print(f"✓ val_accuracy awal: {base_val_acc:.4f}")

callbacks = [
    ModelCheckpoint(
        MODEL_FINAL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        initial_value_threshold=base_val_acc,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_accuracy', factor=0.3, patience=3, min_lr=1e-8, verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1
    ),
]

print("\n" + "=" * 60)
print("🏋️ TAHAP 2: FINE-TUNING (lanjutan)")
print("=" * 60)
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS_FINETUNE,
    callbacks=callbacks
)

# ==========================================
# EVALUASI AKHIR
# ==========================================
print("\n" + "=" * 60)
print("📊 EVALUASI AKHIR (Test Set)")
print("=" * 60)
test_loss, test_acc = model.evaluate(test_dataset, verbose=0)
print(f"✓ Test Accuracy : {test_acc:.4f}")
print(f"✓ Test Loss     : {test_loss:.4f}")

print("\n" + "=" * 60)
print(f"✅ Selesai! Model final disimpan di:")
print(f"   {MODEL_FINAL_PATH}")
print("=" * 60)
