#!/usr/bin/env python3
"""
Evaluasi mendalam model deteksi penyakit kulit:
- Confusion Matrix (visualisasi)
- Classification Report (precision, recall, F1 per kelas)
- Per-class accuracy (bar chart)
- Ringkasan metrik (JSON)

Cara pakai:
    # Evaluasi model hasil Opsi B (v2) — setelah training selesai
    python3 model/evaluate_model.py --model model/model_kulit_xception_v2.keras

    # Evaluasi model fine-tuned lama
    python3 model/evaluate_model.py --model model/model_kulit_finetuned.keras

    # Pakai dataset split lain
    python3 model/evaluate_model.py --model model/model_kulit_xception_v2.keras --dataset dataset_70_15_15
"""

import os
import sys
import ssl
import json
import argparse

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

import numpy as np
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)

# Matplotlib non-interactive (tanpa window GUI)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

tf.get_logger().setLevel('ERROR')
ssl._create_default_https_context = ssl._create_unverified_context


def default_model_path():
    """Pilih model default: v2 (jika ada) atau finetuned."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(project_root, "model", "model_kulit_xception_v2.keras"),
        os.path.join(project_root, "model", "model_kulit_finetuned.keras"),
        os.path.join(project_root, "model", "model_kulit_xception.keras"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description="Evaluasi model deteksi penyakit kulit")
    parser.add_argument("--model", default=default_model_path(),
                        help="Path ke file model .keras")
    parser.add_argument("--dataset", default="dataset_80_10_10",
                        help="Nama folder split dataset (default: dataset_80_10_10)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size untuk prediksi")
    parser.add_argument("--outdir", default=None,
                        help="Folder output laporan (default: reports/)")
    args = parser.parse_args()

    # ==========================================
    # PATH & FOLDER OUTPUT
    # ==========================================
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = args.model if os.path.isabs(args.model) else os.path.join(project_root, args.model)
    dataset_dir = os.path.join(project_root, "data", args.dataset)
    outdir = args.outdir or os.path.join(project_root, "reports")
    os.makedirs(outdir, exist_ok=True)

    # Nama dasar file output berdasarkan nama model
    base_name = os.path.splitext(os.path.basename(model_path))[0]

    print("=" * 60)
    print("📊 EVALUASI MODEL DETEKSI PENYAKIT KULIT")
    print("=" * 60)

    # ==========================================
    # VALIDASI
    # ==========================================
    if not os.path.exists(model_path):
        print(f"❌ Model tidak ditemukan: {model_path}")
        print("   Pilih model dengan --model, misal:")
        print("   python3 model/evaluate_model.py --model model/model_kulit_finetuned.keras")
        sys.exit(1)
    if not os.path.exists(os.path.join(dataset_dir, "test")):
        print(f"❌ Folder test tidak ditemukan di: {dataset_dir}")
        sys.exit(1)

    print(f"📁 Model   : {model_path}")
    print(f"📁 Dataset : {dataset_dir}")
    print(f"📁 Output  : {outdir}\n")

    # ==========================================
    # MUAT MODEL & DATA TEST
    # ==========================================
    print("🔄 Memuat model...")
    model = tf.keras.models.load_model(model_path)
    print("✓ Model dimuat")

    print("\n🔄 Memuat data test...")
    test_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        os.path.join(dataset_dir, "test"),
        image_size=(299, 299),
        batch_size=args.batch_size,
        label_mode='categorical',
        shuffle=False
    )

    class_names = test_dataset.class_names
    num_classes = len(class_names)
    print(f"✓ {num_classes} kelas, {sum(1 for _ in test_dataset) * args.batch_size} gambar (approx)")

    # ==========================================
    # PREDIKSI
    # ==========================================
    print("\n🔄 Menjalankan prediksi pada test set...")
    y_true = []
    y_pred = []
    y_prob = []
    for images, labels in test_dataset:
        probs = model.predict(images, verbose=0)
        y_prob.extend(probs)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(probs, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    n = len(y_true)
    print(f"✓ Prediksi selesai untuk {n} gambar")

    # ==========================================
    # METRIK UTAMA
    # ==========================================
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print("\n" + "=" * 60)
    print("🎯 METRIK UTAMA (Test Set)")
    print("=" * 60)
    print(f"   Accuracy      : {acc:.4f}")
    print(f"   Precision (w) : {prec:.4f}")
    print(f"   Recall (w)    : {rec:.4f}")
    print(f"   F1-Score (w)  : {f1:.4f}")

    # Web menampilkan 3 kemungkinan teratas dan memberi peringatan jika keyakinan < 50%
    top3 = float(np.mean([t in p for t, p in zip(y_true, np.argsort(y_prob, axis=1)[:, -3:])]))
    yakin = y_prob.max(axis=1) >= 0.5
    benar = y_true == y_pred
    acc_yakin = float(benar[yakin].mean()) if yakin.any() else 0.0
    acc_ragu = float(benar[~yakin].mean()) if (~yakin).any() else 0.0
    print(f"   Top-3 Accuracy: {top3:.4f}")
    print(f"   Keyakinan >=50%: {yakin.sum()} gambar, akurasi {acc_yakin:.4f}")
    print(f"   Keyakinan < 50%: {(~yakin).sum()} gambar, akurasi {acc_ragu:.4f}")

    # ==========================================
    # CLASSIFICATION REPORT
    # ==========================================
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    print("\n📋 CLASSIFICATION REPORT (per kelas)")
    print(report)

    report_path = os.path.join(outdir, f"classification_report_{base_name}.txt")
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("LAPORAN KLASIFIKASI PER KELAS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Model    : {model_path}\n")
        f.write(f"Dataset  : {dataset_dir}\n")
        f.write(f"Jumlah   : {n} gambar\n\n")
        f.write(f"Accuracy      : {acc:.4f}\n")
        f.write(f"Precision (w) : {prec:.4f}\n")
        f.write(f"Recall (w)    : {rec:.4f}\n")
        f.write(f"F1-Score (w)  : {f1:.4f}\n\n")
        f.write(report)
    print(f"✓ Laporan disimpan: {report_path}")

    # ==========================================
    # CONFUSION MATRIX
    # ==========================================
    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(outdir, f"confusion_matrix_{base_name}.png")

    # Skala figsize berdasarkan jumlah kelas
    fig_size = max(10, num_classes * 0.8)
    plt.figure(figsize=(fig_size, fig_size * 0.9))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 8}
    )
    plt.title(f'Confusion Matrix\n{base_name} (Accuracy: {acc:.4f})', fontsize=14)
    plt.xlabel('Prediksi', fontsize=12)
    plt.ylabel('Aktual', fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"✓ Confusion matrix disimpan: {cm_path}")

    # ==========================================
    # PER-CLASS ACCURACY BAR CHART
    # ==========================================
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True).clip(min=1)
    per_class_acc = np.diag(cm_norm)

    bar_path = os.path.join(outdir, f"per_class_accuracy_{base_name}.png")
    plt.figure(figsize=(12, max(6, num_classes * 0.5)))
    colors = ['#2ecc71' if a >= 0.5 else '#e74c3c' for a in per_class_acc]
    bars = plt.barh(class_names, per_class_acc, color=colors)
    plt.axvline(x=acc, color='#3498db', linestyle='--', linewidth=2, label=f'Rata-rata: {acc:.4f}')
    plt.xlabel('Akurasi per kelas')
    plt.ylabel('Kelas')
    plt.title(f'Per-Class Accuracy\n{base_name}', fontsize=14)
    plt.xlim(0, 1)
    plt.legend()
    for bar, val in zip(bars, per_class_acc):
        plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                 f'{val:.3f}', va='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150)
    plt.close()
    print(f"✓ Per-class accuracy disimpan: {bar_path}")

    # ==========================================
    # SIMPAN RINGKASAN JSON
    # ==========================================
    summary = {
        "model": model_path,
        "dataset": dataset_dir,
        "n_samples": int(n),
        "accuracy": float(acc),
        "precision_weighted": float(prec),
        "recall_weighted": float(rec),
        "f1_weighted": float(f1),
        "top3_accuracy": top3,
        "confident": {"threshold": 0.5, "n": int(yakin.sum()), "accuracy": acc_yakin},
        "unsure": {"n": int((~yakin).sum()), "accuracy": acc_ragu},
        "per_class_accuracy": {cn: float(a) for cn, a in zip(class_names, per_class_acc)},
        "confusion_matrix": cm.tolist(),
    }
    summary_path = os.path.join(outdir, f"summary_{base_name}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Ringkasan JSON disimpan: {summary_path}")

    print("\n" + "=" * 60)
    print("✅ EVALUASI SELESAI!")
    print(f"   Output di folder: {outdir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
