import os
import sys
import ssl

# ==========================================
# SETUP CUDA PATHS (BEFORE importing TensorFlow)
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
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom, RandomBrightness, RandomContrast
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

tf.get_logger().setLevel('ERROR')
ssl._create_default_https_context = ssl._create_unverified_context

# ==========================================
# GPU/CUDA DETECTION
# ==========================================
print("=" * 60)
print("🔍 DETECTING GPU/CUDA SETUP")
print("=" * 60)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✓ GPU Detected: {len(gpus)} GPU(s) found")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("✓ GPU Memory Growth: ENABLED")
else:
    print("⚠️ NO GPU DETECTED - Training di CPU")

print("=" * 60 + "\n")

# ==========================================
# 1. KONFIGURASI AWAL
# ==========================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_CHOICE = "dataset_80_10_10_clean"  # split tanpa kebocoran (data/split_clean.py)
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", DATASET_CHOICE)

IMG_SIZE = (299, 299)
BATCH_SIZE = 32

# Dua tahap training (kunci agar akurasi naik jauh):
# Tahap 1: Latih "kepala" klasifikasi dengan base model dibekukan
# Tahap 2: Fine-tuning — buka base model, latih dengan learning rate kecil
# Pilih lewat argumen: python3 model/train_v4.py xception | efficientnetv2s
# Tambah --lanjut untuk melewati tahap 1 (memakai model tahap 1 yang sudah tersimpan)
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
BACKBONE = _args[0] if _args else "xception"
LANJUT = "--lanjut" in sys.argv

EPOCHS_HEAD = 15          # Tahap 1: cukup 15 epoch (kalau mentok, EarlyStopping berhenti)
EPOCHS_FINETUNE = 25      # Tahap 2: lebih panjang karena semua layer dibuka
HEAD_LR = 1e-3            # Learning rate tahap 1
FINE_TUNE_LR = 3e-5       # Tahap 2: puncak learning rate cosine
FINE_TUNE_AT = 0          # 0 = buka SEMUA layer base model
LABEL_SMOOTHING = 0.1     # Membantu kelas yang mirip (Eczema vs Atopic Dermatitis, dll.)

# Path absolut untuk menyimpan model & daftar kelas
# (v4 = fine-tuning penuh + label smoothing + cosine LR, split bersih)
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "model", f"model_kulit_{BACKBONE}_v4.keras")
CLASS_NAMES_PATH = os.path.join(PROJECT_ROOT, "model", "class_names.txt")

print(f"Mulai menyiapkan data dari folder: {DATASET_DIR}")

# ==========================================
# 2. MEMUAT DATASET & OPTIMASI PIPELINE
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
    shuffle=False  # Test tidak perlu diacak agar evaluasi konsisten
)

num_classes = len(train_dataset.class_names)
print(f"Ditemukan {num_classes} kelas penyakit: {train_dataset.class_names}")

# Simpan daftar kelas untuk dipakai server inference nanti
with open(CLASS_NAMES_PATH, "w") as f:
    f.write("\n".join(train_dataset.class_names))
print(f"✓ Daftar kelas disimpan ke: {CLASS_NAMES_PATH}")

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 3. MEMBANGUN ARSITEKTUR MODEL (Xception)
# ==========================================
# Blok Data Augmentation (ringan — sesuai domain dermatologi)
# Catatan: augmentasi geometri yang terlalu kuat (rotasi besar, flip vertikal)
# justru menghilangkan fitur halus seperti tekstur & warna lesi kulit.
# Dipakai augmentasi ringan + augmentasi warna yang justru membantu.
data_augmentation = tf.keras.Sequential([
    RandomFlip("horizontal"),       # Hanya flip horizontal (natural)
    RandomRotation(0.1),            # Rotasi ringan ±36°
    RandomZoom(0.1),                # Zoom ringan
    RandomBrightness(0.1),          # Variasi kecerahan (warna penting utk kulit)
    RandomContrast(0.1),            # Variasi kontras
], name="data_augmentation")

if BACKBONE == "xception":
    base_model = Xception(weights='imagenet', include_top=False, input_shape=(299, 299, 3))
    preprocess = preprocess_input  # Xception: ubah 0-255 menjadi -1 s/d 1
elif BACKBONE == "efficientnetv2s":
    base_model = tf.keras.applications.EfficientNetV2S(
        weights='imagenet', include_top=False, input_shape=(299, 299, 3))
    preprocess = lambda x: x  # EfficientNetV2 sudah punya preprocessing di dalam modelnya (input 0-255)
else:
    raise ValueError(f"BACKBONE tidak dikenal: {BACKBONE}")
print(f"✓ Backbone: {BACKBONE}")
base_model.trainable = False  # Freeze pretrained weights

inputs = Input(shape=(299, 299, 3))

# 1. Terapkan Augmentasi (hanya aktif saat training)
x = data_augmentation(inputs)

# 2. Preprocessing sesuai backbone
x = preprocess(x)

# 3. Masukkan ke dalam Base Model
#    (tanpa training=False, agar mode BatchNorm otomatis menyesuaikan
#     dengan flag base_model.trainable — penting saat fine-tuning)
x = base_model(x)

# 4. Kepala Klasifikasi Kustom
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
outputs = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=inputs, outputs=outputs)

# ==========================================
# 4. TAHAP 1 — LATIH KEPALA (Base Model Dibekukan)
# ==========================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=HEAD_LR),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
    metrics=['accuracy']
)

checkpoint = ModelCheckpoint(
    MODEL_SAVE_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# Kurangi learning rate otomatis saat val_accuracy mulai mentok
reduce_lr = ReduceLROnPlateau(
    monitor='val_accuracy',
    factor=0.3,       # Kalikan LR dengan 0.3 saat tidak ada perbaikan
    patience=3,       # Tunggu 3 epoch tanpa perbaikan
    min_lr=1e-7,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=6,
    restore_best_weights=True,
    verbose=1
)

if LANJUT:
    # Lewati tahap 1: muat model terbaik tahap 1 yang sudah tersimpan
    print("\n" + "=" * 60)
    print(f"⏩ --lanjut: TAHAP 1 dilewati, memuat {MODEL_SAVE_PATH}")
    print("=" * 60)
    model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    base_model = model.get_layer(base_model.name)
    _, stage1_best = model.evaluate(val_dataset, verbose=0)
    print(f"✓ val_accuracy model tahap 1: {stage1_best:.4f}")
else:
    print("\n" + "=" * 60)
    print("🏋️ TAHAP 1: Melatih Kepala Klasifikasi (base model dibekukan)")
    print("=" * 60)
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS_HEAD,
        callbacks=[checkpoint, early_stop, reduce_lr]
    )
    stage1_best = max(history.history['val_accuracy'])

# ==========================================
# 5. TAHAP 2 — FINE-TUNING (Buka Base Model)
# ==========================================
print("\n" + "=" * 60)
print("🔓 TAHAP 2: Fine-tuning (membuka base model)")
print("=" * 60)

# Buka base model mulai dari layer ke-FINE_TUNE_AT
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

# Jaga BatchNorm tetap dibekukan agar training stabil
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"✓ {trainable_count} layer base model dibuka untuk fine-tuning")

# Recompile dengan jadwal learning rate cosine (+ 1 epoch warmup)
steps = len(train_dataset)
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=1e-6,
    warmup_target=FINE_TUNE_LR,
    warmup_steps=steps,                          # 1 epoch pemanasan (LR naik pelan)
    decay_steps=(EPOCHS_FINETUNE - 1) * steps,   # lalu turun halus sampai ~0
)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
    metrics=['accuracy']
)

# Callback baru untuk tahap fine-tuning
checkpoint_ft = ModelCheckpoint(
    MODEL_SAVE_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    # Hanya timpa model tahap 1 jika fine-tuning benar-benar lebih baik
    initial_value_threshold=stage1_best,
    verbose=1
)

early_stop_ft = EarlyStopping(
    monitor='val_accuracy',
    patience=6,
    restore_best_weights=True,
    verbose=1
)

history_ft = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS_FINETUNE,
    callbacks=[checkpoint_ft, early_stop_ft]  # tanpa ReduceLROnPlateau: LR diatur cosine
)

# ==========================================
# 6. EVALUASI AKHIR PADA TEST SET
# ==========================================
print("\n" + "=" * 60)
print("📊 EVALUASI AKHIR (Test Set)")
print("=" * 60)
# Evaluasi model TERBAIK yang tersimpan (bisa dari tahap 1 atau 2)
model = tf.keras.models.load_model(MODEL_SAVE_PATH)
test_loss, test_acc = model.evaluate(test_dataset, verbose=0)
print(f"✓ Test Accuracy : {test_acc:.4f}")
print(f"✓ Test Loss     : {test_loss:.4f}")

print("\n" + "=" * 60)
print(f"✅ Training selesai! Model terbaik disimpan di:")
print(f"   {MODEL_SAVE_PATH}")
print("=" * 60)