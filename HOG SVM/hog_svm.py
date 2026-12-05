"""
Baseline B1: HOG + SVM - Brain Tumor Detection project
The classic, pre-deep-learning approach:
  1. HOG (Histogram of Oriented Gradients) turns each image into a list of numbers that
     describe which way the edges point in each small 8x8-pixel cell.
  2. An SVM (Support Vector Machine) draws the best boundary between tumor and no-tumor
     in that space. The RBF kernel lets the boundary curve.

Run:    python "HOG SVM/hog_svm.py"
        python "HOG SVM/hog_svm.py" --C 1
Output: hog_svm_results.txt, hog_svm_confusion_matrix.png
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
sys.path.insert(0, os.path.join(HERE, ".."))
from common import DATA, evaluate, load_data, pick_threshold, split_validation  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--C", type=float, default=10.0, help="SVM strictness (bigger = fewer training mistakes allowed)")
p.add_argument("--data", default=DATA)
args = p.parse_args()

from skimage.feature import hog  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402


# LOAD + HOG FEATURES
d = load_data(args.data)


def hog_features(images):
    return np.stack([hog(img / 255.0, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
                     for img in images])


t0 = time.time()
F_train, F_test = hog_features(d["X_train"]), hog_features(d["X_test"])
print(f"HOG features: {F_train.shape[1]:,} numbers per image ({time.time() - t0:.1f}s)")


# TRAIN THE SVM (validation images are held out to pick the threshold, like the other models)
tr, va = split_validation(d["y_train"], d.get("group_train"))
scaler = StandardScaler().fit(F_train[tr])                  # same scale for every feature
svm = SVC(C=args.C, kernel="rbf", gamma="scale", class_weight="balanced")  # balanced = weight the smaller class up
t0 = time.time()
svm.fit(scaler.transform(F_train[tr]), d["y_train"][tr])
print(f"SVM trained in {time.time() - t0:.1f}s")


def score(F):  # distance from the boundary, squashed to 0-1 so it works like a probability
    return 1 / (1 + np.exp(-svm.decision_function(scaler.transform(F))))


threshold = pick_threshold(d["y_train"][va], score(F_train[va]))
run = {"seed": 0, "threshold": threshold, "test_scores": score(F_test), "n_train": len(tr), "n_val": len(va)}
evaluate("hog_svm", "HOG + SVM", HERE, d, [run], f"HOG 9 orientations / 8x8 cells, RBF SVM, C = {args.C}")
