"""
Charts - Brain Tumor Detection project
Puts the data and every model's results into pictures (saved here in Results/):
  1. dataset_counts.png       how many tumor / no-tumor scans are in train and test
  2. model_comparison.png     accuracy, recall, specificity, F1 for each model
  3. tumor_counts.png         how many tumors each model found vs. how many there really are
  4. sample_predictions.png   real test MRI scans with what each model said about them
  5. results_overview.png     all of the above on one page

Run the three models first, then:
Run:    python Results/make_charts.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))  # the Results folder (models save their predictions here too)
ROOT = os.path.join(HERE, "..")
MODELS = [("HOG + SVM", "hog_svm"), ("Small CNN", "small_cnn"), ("EfficientNet-B0", "efficientnet")]
COLORS = {"HOG + SVM": "#4C78A8", "Small CNN": "#F58518", "EfficientNet-B0": "#54A24B"}
TUMOR_COLORS = {"glioma": "#E45756", "meningioma": "#F58518", "pituitary": "#B279A2", "no_tumor": "#9D9D9D"}


# LOAD THE DATA AND EVERY MODEL'S PREDICTIONS
d = np.load(os.path.join(ROOT, "BRISC Data", "brisc_prepped.npz"), allow_pickle=True)
X_test, y_test, tumor_test = d["X_test"], d["y_test"], d["tumor_test"]
images = pd.read_csv(os.path.join(ROOT, "BRISC Data", "brisc_images.csv"))

preds = {}
for title, name in MODELS:
    f = os.path.join(HERE, f"{name}_predictions.npy")
    if os.path.exists(f):
        preds[title] = np.load(f)
if not preds:
    raise SystemExit("No predictions found. Run the models first (see README).")
print(f"Found results for: {', '.join(preds)}")


def scores(y_pred):
    tp = ((y_pred == 1) & (y_test == 1)).sum(); tn = ((y_pred == 0) & (y_test == 0)).sum()
    fp = ((y_pred == 1) & (y_test == 0)).sum(); fn = ((y_pred == 0) & (y_test == 1)).sum()
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"Accuracy": (tp + tn) / len(y_test), "Recall\n(tumors caught)": recall,
            "Specificity\n(healthy cleared)": tn / max(tn + fp, 1),
            "F1": 2 * precision * recall / max(precision + recall, 1e-12),
            "found": int(y_pred.sum()), "missed": int(fn), "false_alarms": int(fp)}


results = {m: scores(p) for m, p in preds.items()}


# CHART 1: WHAT'S IN THE DATASET
def plot_dataset(ax):
    table = pd.crosstab(images["split"], images["tumor_type"]).reindex(["train", "test"])
    bottom = np.zeros(len(table))
    for t in ("glioma", "meningioma", "pituitary", "no_tumor"):
        vals = table[t].to_numpy()
        ax.bar(["Train", "Test"], vals, bottom=bottom, color=TUMOR_COLORS[t], label=t.replace("_", " "))
        for i, v in enumerate(vals):
            ax.text(i, bottom[i] + v / 2, str(v), ha="center", va="center", fontsize=8, color="white")
        bottom += vals
    for i, total in enumerate(bottom):
        n_tumor = int(total - table["no_tumor"].iloc[i])
        ax.text(i, total + 15, f"{int(total)} scans\n{n_tumor} with a tumor", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.set_ylabel("Number of MRI scans")
    ax.set_title("The dataset (1,500 BRISC scans)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")


# CHART 2: HOW GOOD IS EACH MODEL
def plot_metrics(ax):
    metrics = ["Accuracy", "Recall\n(tumors caught)", "Specificity\n(healthy cleared)", "F1"]
    x, w = np.arange(len(metrics)), 0.8 / len(results)
    for i, (m, r) in enumerate(results.items()):
        vals = [r[k] for k in metrics]
        bars = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=m, color=COLORS[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.0%}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, metrics, fontsize=8)
    ax.set_ylim(max(0, min(r[k] for r in results.values() for k in metrics) - 0.1), 1.1)
    ax.set_yticks([t for t in ax.get_yticks() if t <= 1.0])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("How well each model did (300 test scans)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper center", ncol=3)


# CHART 3: HOW MANY TUMORS WERE FOUND
def plot_counts(ax):
    names = ["Really"] + list(results)
    vals = [int(y_test.sum())] + [r["found"] for r in results.values()]
    bars = ax.bar(names, vals, color=["#333333"] + [COLORS[m] for m in results])
    for b, name, v in zip(bars, names, vals):
        note = "" if name == "Really" else f"\n{results[name]['missed']} missed\n{results[name]['false_alarms']} false alarms"
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}{note}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(vals) * 1.4)
    ax.set_ylabel("Scans labeled 'tumor'")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title("How many tumors were found", fontsize=11, fontweight="bold")


# PICK SAMPLE TEST SCANS: a few of each type + any the models got wrong
def pick_samples(n=12, seed=0):
    rng = np.random.default_rng(seed)
    wrong = np.where(np.any([p != y_test for p in preds.values()], axis=0))[0]
    picked = list(rng.permutation(wrong)[:4])
    for t in ("glioma", "meningioma", "pituitary", "no_tumor"):
        pool = [i for i in rng.permutation(np.where(tumor_test == t)[0]) if i not in picked]
        picked += pool[:2]
    rest = [i for i in rng.permutation(len(y_test)) if i not in picked]
    return (picked + rest)[:n]


def plot_samples(axes):
    for ax, i in zip(axes, pick_samples(len(axes))):
        all_right = all(p[i] == y_test[i] for p in preds.values())
        ax.imshow(X_test[i], cmap="gray")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#2E7D32" if all_right else "#C62828")
            s.set_linewidth(3)
        truth = "No tumor" if y_test[i] == 0 else f"Tumor ({tumor_test[i]})"
        ax.set_title(f"Really: {truth}", fontsize=8, fontweight="bold")
        for k, (m, p) in enumerate(preds.items()):
            said = "tumor" if p[i] == 1 else "no tumor"
            ok = p[i] == y_test[i]
            ax.text(0.5, -0.08 - 0.11 * k, f"{m}: {said} {'✓' if ok else '✗'}", transform=ax.transAxes,
                    ha="center", va="top", fontsize=7, color="#2E7D32" if ok else "#C62828")


# SAVE EACH CHART ON ITS OWN (for slides) ...
for fname, fn, size in (("dataset_counts.png", plot_dataset, (5.5, 4.5)),
                        ("model_comparison.png", plot_metrics, (7.5, 4.5)),
                        ("tumor_counts.png", plot_counts, (6, 4.5))):
    fig, ax = plt.subplots(figsize=size)
    fn(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, fname), dpi=150)
    plt.close(fig)

fig, axes = plt.subplots(2, 6, figsize=(15, 7.2))
plot_samples(axes.ravel())
fig.suptitle("Sample test scans and what each model said (green border = all models right, red = at least one wrong)",
             fontsize=11, fontweight="bold")
fig.subplots_adjust(hspace=0.65, top=0.9, bottom=0.12, left=0.02, right=0.98)
fig.savefig(os.path.join(HERE, "sample_predictions.png"), dpi=150)
plt.close(fig)

# ... AND ALL TOGETHER ON ONE PAGE
fig = plt.figure(figsize=(18, 13))
grid = fig.add_gridspec(3, 6, height_ratios=[1.15, 1, 1], hspace=0.55, wspace=0.25)
plot_dataset(fig.add_subplot(grid[0, 0:2]))
plot_metrics(fig.add_subplot(grid[0, 2:4]))
plot_counts(fig.add_subplot(grid[0, 4:6]))
plot_samples([fig.add_subplot(grid[r, c]) for r in (1, 2) for c in range(6)])
fig.suptitle("Brain Tumor Detection on BRISC: data and results", fontsize=16, fontweight="bold")
fig.subplots_adjust(top=0.93, bottom=0.07, left=0.04, right=0.98)
fig.savefig(os.path.join(HERE, "results_overview.png"), dpi=150)
plt.close(fig)

for m, r in results.items():
    print(f"{m:<16} found {r['found']} tumors (really {int(y_test.sum())}) | accuracy {r['Accuracy']:.1%}")
print("\nSaved -> results_overview.png, dataset_counts.png, model_comparison.png, tumor_counts.png, "
      "sample_predictions.png")
