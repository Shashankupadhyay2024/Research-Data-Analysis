"""
Model 1: HOG + SVM - Brain Tumor Detection project
The classic (pre-deep-learning) way:
  1. HOG (Histogram of Oriented Gradients) turns each image into a list of numbers that
     describe which way the edges point in each small 8x8-pixel cell.
  2. An SVM (Support Vector Machine) draws the best boundary between tumor and no tumor.

Run:    python "HOG SVM/hog_svm.py"            (takes ~10 seconds)
        python "HOG SVM/hog_svm.py" --C 1
Output (in Results/): hog_svm_results.txt, hog_svm_confusion_matrix.png
"""
import argparse
import os
import time

import numpy as np
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
RESULTS = os.path.join(HERE, "..", "Results")     # every model saves its results here
os.makedirs(RESULTS, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--C", type=float, default=10.0, help="SVM strictness (bigger = fewer training mistakes allowed)")
p.add_argument("--data", default=os.path.join(HERE, "..", "BRISC Data", "brisc_prepped.npz"))
args = p.parse_args()


# LOAD THE PREPPED DATA
d = np.load(args.data, allow_pickle=True)
X_train, X_test, y_train, y_test = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
print(f"Train: {X_train.shape} | Test: {X_test.shape}")


# HOG FEATURES (edge directions in every 8x8 cell)
def hog_features(images):
    return np.stack([hog(img / 255.0, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
                     for img in images])


t0 = time.time()
F_train, F_test = hog_features(X_train), hog_features(X_test)
print(f"HOG: {F_train.shape[1]:,} numbers per image")


# TRAIN + PREDICT
scaler = StandardScaler().fit(F_train)              # put every feature on the same scale
svm = SVC(C=args.C, kernel="rbf", class_weight="balanced")  # balanced = count the smaller class more
svm.fit(scaler.transform(F_train), y_train)
y_pred = svm.predict(scaler.transform(F_test))
run_time = time.time() - t0
np.save(os.path.join(RESULTS, "hog_svm_predictions.npy"), y_pred)  # used by make_charts.py


# EVALUATION + REPORT
tp = int(((y_pred == 1) & (y_test == 1)).sum()); tn = int(((y_pred == 0) & (y_test == 0)).sum())
fp = int(((y_pred == 1) & (y_test == 0)).sum()); fn = int(((y_pred == 0) & (y_test == 1)).sum())
accuracy = (tp + tn) / len(y_test)
precision = tp / max(tp + fp, 1)        # of the scans we said "tumor", how many really had one
recall = tp / max(tp + fn, 1)           # of the real tumors, how many we caught
specificity = tn / max(tn + fp, 1)      # of the healthy scans, how many we cleared
f1 = 2 * precision * recall / max(precision + recall, 1e-12)

lines = [
    f"HOG + SVM results (C = {args.C}, RBF kernel)",
    f"Train images: {len(y_train)} | Test images: {len(y_test)} | Time: {run_time:.1f}s",
    "",
    f"Tumors found:      {y_pred.sum()} of {len(y_test)} test scans (really: {y_test.sum()})",
    "",
    f"Accuracy:          {accuracy:.4f}",
    f"Precision:         {precision:.4f}",
    f"Recall:            {recall:.4f}   (tumors caught)",
    f"Specificity:       {specificity:.4f}   (healthy scans cleared)",
    f"F1:                {f1:.4f}",
    "",
    f"Missed tumors: {fn} | False alarms: {fp}",
    "Tumors caught by type:",
]
for t in ("glioma", "meningioma", "pituitary"):
    m = d["tumor_test"] == t
    lines.append(f"  {t:<12}{(y_pred[m] == 1).sum()} / {m.sum()}")

report = "\n".join(lines)
print("\n" + report)
with open(os.path.join(RESULTS, "hog_svm_results.txt"), "w") as f:
    f.write(report + "\n")


# CONFUSION MATRIX PLOT
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

cm = np.array([[tp, fn], [fp, tn]])
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, v, ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["tumor", "no tumor"])
ax.set_yticks([0, 1], ["tumor", "no tumor"])
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"HOG + SVM (accuracy = {accuracy:.3f})")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "hog_svm_confusion_matrix.png"), dpi=150)
print("\nSaved -> Results/hog_svm_results.txt and Results/hog_svm_confusion_matrix.png")
