"""
BRISC preprocessing - Brain Tumor Detection project
Finds the BRISC MRI images, keeps a smaller sample (same mix of tumor types),
labels each one tumor (1) or no tumor (0), shrinks it to a small grayscale square,
and builds train/test sets.
Output: brisc_prepped.npz (what every model reads), brisc_images.csv

Run:    python "BRISC Data/brisc_prep.py"                       (1500 images, 80/20 split, 128x128)
        python "BRISC Data/brisc_prep.py" --keep 3000 --test-size 0.3
"""
import argparse
import os
import re
from glob import glob

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in

# File names look like brisc2025_train_00010_gl_ax_t1.jpg
#   gl = glioma, me = meningioma, pi = pituitary, no (or nt) = no tumor
#   ax = axial, co = coronal, sa = sagittal  (the direction the MRI slice was cut)
NAME = re.compile(r"brisc2025_(train|test)_\d+_(gl|me|pi|no|nt)_(ax|co|sa)", re.IGNORECASE)
TUMOR_TYPES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor", "nt": "no_tumor"}
PLANES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default=os.path.join(HERE, "..", "brisc"))
p.add_argument("--keep", type=int, default=1500, help="how many images to keep in total")
p.add_argument("--test-size", type=float, default=0.2)
p.add_argument("--size", type=int, default=128, help="images are shrunk to size x size pixels")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()


# FIND THE IMAGES
images = {}
for f in glob(os.path.join(args.data_dir, "**", "*.jpg"), recursive=True):
    stem = os.path.splitext(os.path.basename(f))[0]
    if NAME.search(stem):
        images.setdefault(stem, f)          # BRISC has 2 copies of tumor images; keep one
if not images:
    raise SystemExit(f"No BRISC images found in {os.path.abspath(args.data_dir)} (see README)")

rows = []
for stem, f in sorted(images.items()):
    _, code, plane = NAME.search(stem).groups()
    tumor_type = TUMOR_TYPES[code.lower()]
    rows.append({"file": stem, "tumor_type": tumor_type, "plane": PLANES[plane.lower()],
                 "label": int(tumor_type != "no_tumor"), "path": f})
df = pd.DataFrame(rows)
print(f"Found {len(df):,} images")


# KEEP A SMALLER SAMPLE (same mix of tumor types)
if args.keep < len(df):
    df = df.groupby("tumor_type", group_keys=False).sample(frac=args.keep / len(df), random_state=args.seed)
df = df.reset_index(drop=True)


# LOAD + SHRINK EVERY IMAGE (grayscale, values 0-255)
X = np.stack([np.asarray(Image.open(f).convert("L").resize((args.size, args.size), Image.BILINEAR))
              for f in df["path"]])
y = df["label"].to_numpy()
print(f"Kept {len(df):,} images, shrunk to {args.size}x{args.size}. Tumor: {y.sum():,} | No tumor: {(y == 0).sum():,}")


# TRAIN AND TEST (stratified: same tumor-type mix in both)
rng = np.random.default_rng(args.seed)
train_idx, test_idx = [], []
for t in sorted(df["tumor_type"].unique()):
    idx = rng.permutation(np.where(df["tumor_type"] == t)[0])
    n_test = max(1, int(round(len(idx) * args.test_size)))
    test_idx.extend(idx[:n_test]); train_idx.extend(idx[n_test:])
train_idx, test_idx = rng.permutation(train_idx), rng.permutation(test_idx)
df["split"] = "train"
df.loc[test_idx, "split"] = "test"

np.savez_compressed(os.path.join(HERE, "brisc_prepped.npz"),
                    X_train=X[train_idx], y_train=y[train_idx], X_test=X[test_idx], y_test=y[test_idx],
                    tumor_test=df["tumor_type"].to_numpy()[test_idx], files_test=df["file"].to_numpy()[test_idx])
df.drop(columns="path").to_csv(os.path.join(HERE, "brisc_images.csv"), index=False)

print("\nImages per split:")
print(pd.crosstab(df["tumor_type"], df["split"], margins=True, margins_name="total")[["train", "test", "total"]].to_string())
print(f"\nTrain: {X[train_idx].shape} | Test: {X[test_idx].shape}")
print("Saved -> brisc_prepped.npz and brisc_images.csv")
