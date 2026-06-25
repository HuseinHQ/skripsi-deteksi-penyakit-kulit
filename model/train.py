import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os
import ssl

# Tambahkan baris ini untuk mematikan wajib SSL di macOS
ssl._create_default_https_context = ssl._create_unverified_context

# ==========================================
# 1. KONFIGURASI AWAL (Environment Setup)
# ==========================================
# Ganti dengan skenario folder yang ingin kamu uji (misal: dataset_70_15_15)
DATASET_DIR = "../data/dataset_1_1_1" 
IMG_SIZE = (299, 299) # Standar baku untuk arsitektur Xception
BATCH_SIZE = 32       # RTX 3060 sangat kuat untuk memproses 32 gambar sekaligus
EPOCHS = 20           # Jumlah putaran maksimal belajar

print(f"Mulai menyiapkan data dari folder: {DATASET_DIR}")

# ==========================================
# 2. MEMUAT DATASET (Data Loading)
# ==========================================
# Memuat data latih (Train)
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATASET_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical' # Karena ada lebih dari 2 penyakit
)

# Memuat data validasi (Validation)
val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATASET_DIR}/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

# Mengambil jumlah penyakit kulit secara dinamis berdasarkan jumlah folder
num_classes = len(train_dataset.class_names)
print(f"Ditemukan {num_classes} kelas penyakit: {train_dataset.class_names}")

# ==========================================
# 3. MEMBANGUN ARSITEKTUR MODEL (Xception)
# ==========================================
# Panggil pondasi Xception (Pre-trained dari Google)
base_model = Xception(
    weights='imagenet', # Gunakan "otak" yang sudah belajar jutaan gambar
    include_top=False,  # Buang bagian penentu kelas aslinya
    input_shape=(299, 299, 3)
)

# Kunci pondasi agar tidak berubah saat awal belajar (Freeze)
base_model.trainable = False

# Tambahkan "Kepala" baru khusus untuk penyakit kulitmu
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x) # Mencegah over-fitting (model menghafal, bukan memahami)
predictions = Dense(num_classes, activation='softmax')(x)

# Satukan pondasi dan kepala baru
model = Model(inputs=base_model.input, outputs=predictions)

# ==========================================
# 4. KOMPILASI & PENYIMPANAN OTOMATIS
# ==========================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callback 1: Simpan model terbaik secara otomatis 
checkpoint = ModelCheckpoint(
    'model_kulit_xception.h5', 
    monitor='val_accuracy', # Pantau nilai ujiannya
    save_best_only=True,    # Hanya simpan kalau nilainya lebih baik dari putaran sebelumnya
    mode='max',
    verbose=1
)

# Callback 2: Berhenti belajar jika nilainya sudah tidak naik lagi selama 5 putaran
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=5, 
    restore_best_weights=True
)

# ==========================================
# 5. MULAI PROSES BELAJAR (Training)
# ==========================================
print("Memulai proses training...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

print("Training selesai! Model terbaik telah disimpan sebagai 'model_kulit_xception.h5'")