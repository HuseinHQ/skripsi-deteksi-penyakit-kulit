#!/usr/bin/env python3
"""
Split dataset TANPA kebocoran data (data leakage).

Masalah di split lama (split_data.py / splitfolders):
  - Dataset Kaggle ini sudah ter-augmentasi: banyak file "<nama>_rotated_<deg>_<n>.jpg"
    yang merupakan rotasi dari gambar asli. splitfolders membagi per FILE, sehingga
    gambar asli bisa di train sementara versi rotasinya di test.
  - Ada file identik (md5 sama) yang tersebar ke train & test.
  - Ada gambar identik yang muncul di >1 kelas (label ambigu).

Solusi:
  1. Kelompokkan file per kelas: satu grup = gambar asli + semua rotasinya
     + semua file identik (union-find atas nama dasar & md5).
  2. Buang gambar yang muncul di >1 kelas (beserta grupnya).
  3. Bagi per GRUP (bukan per file), stratified per kelas, seed tetap.
  4. Train memakai semua file grup (augmentasi boleh). Val/test hanya gambar
     asli unik (tanpa rotasi, tanpa duplikat) agar evaluasi jujur.
  5. File di-hardlink (tidak memakan disk tambahan).

Cara pakai:
    python3 data/split_clean.py
"""
import hashlib
import os
import random
import re
import shutil
from collections import defaultdict

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DATA_DIR, "dermnet")
SEED = 42
SCENARIOS = {
    "dataset_80_10_10_clean": (0.8, 0.1, 0.1),
    "dataset_70_15_15_clean": (0.7, 0.15, 0.15),
    "dataset_60_20_20_clean": (0.6, 0.2, 0.2),
}
AUG = re.compile(r"_rotated_\d+_\d+(?=\.[^.]+$)")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def scan():
    """Return {class: [group, ...]} with group = [(filename, md5), ...], cross-class dups removed."""
    classes = sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))
    hashes = {c: {f: md5(os.path.join(SRC, c, f)) for f in sorted(os.listdir(os.path.join(SRC, c)))}
              for c in classes}

    classes_of = defaultdict(set)
    for c in classes:
        for h in hashes[c].values():
            classes_of[h].add(c)
    ambiguous = {h for h, cs in classes_of.items() if len(cs) > 1}

    result, dropped = {}, 0
    for c in classes:
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for f, h in hashes[c].items():
            parent[find(f)] = find("name:" + AUG.sub("", f))
            parent[find("md5:" + h)] = find(f)

        groups = defaultdict(list)
        for f, h in hashes[c].items():
            groups[find(f)].append((f, h))

        kept = []
        for g in groups.values():
            if any(h in ambiguous for _, h in g):
                dropped += len(g)
            else:
                kept.append(sorted(g))
        result[c] = sorted(kept)
    print(f"Dibuang (gambar identik di >1 kelas + grupnya): {dropped} file")
    return result


def eval_files(group):
    """Original (non-rotated) files, one per unique md5; falls back to first file."""
    seen, out = set(), []
    for f, h in group:
        if not AUG.search(f) and h not in seen:
            seen.add(h)
            out.append(f)
    return out or [group[0][0]]


def build(groups_by_class, name, ratio):
    out = os.path.join(DATA_DIR, name)
    shutil.rmtree(out, ignore_errors=True)
    split_hashes = {s: set() for s in ("train", "val", "test")}
    counts = {s: 0 for s in split_hashes}

    for c, groups in groups_by_class.items():
        groups = groups[:]
        random.Random(SEED).shuffle(groups)
        n_train = round(len(groups) * ratio[0])
        n_val = round(len(groups) * ratio[1])
        parts = {"train": groups[:n_train],
                 "val": groups[n_train:n_train + n_val],
                 "test": groups[n_train + n_val:]}
        for split, gs in parts.items():
            dst = os.path.join(out, split, c)
            os.makedirs(dst, exist_ok=True)
            for g in gs:
                h_of = dict(g)
                files = [f for f, _ in g] if split == "train" else eval_files(g)
                for f in files:
                    os.link(os.path.join(SRC, c, f), os.path.join(dst, f))
                    split_hashes[split].add(h_of[f])
                    counts[split] += 1

    # Self-check: tidak boleh ada gambar identik antar split
    assert not split_hashes["train"] & split_hashes["test"], "LEAK train/test"
    assert not split_hashes["train"] & split_hashes["val"], "LEAK train/val"
    assert not split_hashes["val"] & split_hashes["test"], "LEAK val/test"
    print(f"✓ {name}: train={counts['train']} val={counts['val']} test={counts['test']} (0 duplikat antar split)")


if __name__ == "__main__":
    groups = scan()
    print(f"{sum(len(g) for g in groups.values())} grup gambar dari {len(groups)} kelas")
    for name, ratio in SCENARIOS.items():
        build(groups, name, ratio)
