"""
BRISC preprocessing - Brain Tumor Detection project
Finds the BRISC MRI images, keeps a smaller sample (same mix of tumor types),
merges glioma / meningioma / pituitary into one "tumor" label, shrinks every
image + its tumor mask to a small square, and builds train/test sets.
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


# FIND THE IMAGES AND MASKS
images, masks = {}, {}
for f in glob(os.path.join(args.data_dir, "**", "*.*"), recursive=True):
    stem, ext = os.path.splitext(os.path.basename(f))
    if not NAME.search(stem):
        continue
    if ext.lower() == ".jpg":
        images.setdefault(stem, f)          # BRISC has 2 copies of tumor images; keep one
    elif ext.lower() == ".png" and os.path.basename(os.path.dirname(f)).lower() == "masks":
        masks[stem] = f
if not images:
    raise SystemExit(f"No BRISC images found in {os.path.abspath(args.data_dir)} (see README: Getting the data)")

rows = []
for stem, f in sorted(images.items()):
    _, code, plane = NAME.search(stem).groups()
    rows.append({"file": stem, "tumor_type": TUMOR_TYPES[code.lower()], "plane": PLANES[plane.lower()],
                 "label": int(code.lower() not in ("no", "nt")), "image_path": f, "mask_path": masks.get(stem, "")})
df = pd.DataFrame(rows)
print(f"Found {len(df):,} images ({(df.mask_path != '').sum():,} with tumor masks)")


# KEEP A SMALLER SAMPLE (same mix of tumor types)
if args.keep < len(df):
    df = df.groupby("tumor_type", group_keys=False).sample(frac=args.keep / len(df), random_state=args.seed)
df = df.reset_index(drop=True)
print(f"Keeping {len(df):,} images")


# LOAD + SHRINK EVERY IMAGE AND MASK
s = args.size
X = np.zeros((len(df), s, s), dtype=np.uint8)       # grayscale MRI, 0-255
M = np.zeros((len(df), s, s), dtype=bool)           # tumor mask (all False for healthy scans)
for i, r in df.iterrows():
    X[i] = np.asarray(Image.open(r.image_path).convert("L").resize((s, s), Image.BILINEAR))
    if r.mask_path:
        M[i] = np.asarray(Image.open(r.mask_path).convert("L").resize((s, s), Image.NEAREST)) > 127
y = df["label"].to_numpy()
print(f"Images shrunk to {s}x{s}. Tumor: {y.sum():,} | No tumor: {(y == 0).sum():,}")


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

out = {}
for name, idx in (("train", train_idx), ("test", test_idx)):
    out[f"X_{name}"], out[f"M_{name}"], out[f"y_{name}"] = X[idx], M[idx], y[idx]
    out[f"tumor_{name}"] = df["tumor_type"].to_numpy()[idx]
    out[f"plane_{name}"] = df["plane"].to_numpy()[idx]
    out[f"files_{name}"] = df["file"].to_numpy()[idx]
npz_path = os.path.join(HERE, "brisc_prepped.npz")
np.savez_compressed(npz_path, **out)
df.drop(columns=["image_path", "mask_path"]).assign(has_mask=df.mask_path != "").to_csv(
    os.path.join(HERE, "brisc_images.csv"), index=False)

print("\nImages per split:")
print(pd.crosstab(df["tumor_type"], df["split"], margins=True, margins_name="total")[["train", "test", "total"]].to_string())
print(f"\nTrain: {out['X_train'].shape} | Test: {out['X_test'].shape}")
print(f"brisc_prepped.npz is {os.path.getsize(npz_path) / 1e6:.1f} MB")
print("Saved -> brisc_prepped.npz and brisc_images.csv")
