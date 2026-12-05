"""
Comparison of every model - Brain Tumor Detection project
Reads the *_results.json file each model script saved and puts them side by side.
Run it after training the models (it only includes models that have results).

Run:    python Comparison/compare.py
Output: comparison_results.txt, comparison_table.tex (paste into the paper),
        roc_curves.png, metric_bars.png
"""
import json
import os
from glob import glob

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
ROOT = os.path.join(HERE, "..")
ORDER = ["hog_svm", "small_cnn", "resnet50", "vit", "effnet", "effnet_mask", "resnet50_mask"]

results = [json.load(open(f, encoding="utf-8")) for f in glob(os.path.join(ROOT, "*", "*_results.json"))]
if not results:
    raise SystemExit("No *_results.json files yet. Train some models first (see README).")
results.sort(key=lambda r: (ORDER.index(r["name"]) if r["name"] in ORDER else len(ORDER), r["name"]))

COLS = [("sensitivity", "Sens"), ("specificity", "Spec"), ("precision", "Prec"), ("f1", "F1"),
        ("balanced_accuracy", "BalAcc"), ("accuracy", "Acc"), ("auroc", "AUROC")]


def cell(r, key):
    v = np.array([m[key] for m in r["metrics"]])
    return f"{v.mean():.3f}" + (f" +- {v.std(ddof=1):.3f}" if len(v) > 1 else "")


# TABLE
w = max(len(r["title"]) for r in results) + 2
lines = ["Model comparison on the test set (mean +- std over seeds)",
         "Threshold picked on validation to catch >= 98% of tumors; AUROC doesn't depend on the threshold.", "",
         f"{'Model':<{w}}{'Seeds':>6}" + "".join(f"{h:>16}" for _, h in COLS)]
for r in results:
    lines.append(f"{r['title']:<{w}}{len(r['seeds']):>6}" + "".join(f"{cell(r, k):>16}" for k, _ in COLS))

loc = [r for r in results if r.get("localization") and r["localization"][0]]
if loc:
    lines += ["", "Does the model look at the tumor? (Grad-CAM vs. expert mask)", "",
              f"{'Model':<{w}}{'IoU':>16}{'Pointing game':>16}{'Heat in tumor':>16}"]
    for r in loc:
        vals = []
        for key in ("iou", "pointing_game", "energy_in_mask"):
            v = np.array([x[key] for x in r["localization"]])
            vals.append(f"{v.mean():.3f}" + (f" +- {v.std(ddof=1):.3f}" if len(v) > 1 else ""))
        lines.append(f"{r['title']:<{w}}" + "".join(f"{v:>16}" for v in vals))

report = "\n".join(lines)
print(report)
with open(os.path.join(HERE, "comparison_results.txt"), "w", encoding="utf-8") as f:
    f.write(report + "\n")

# LATEX TABLE (needs \usepackage{booktabs}, already in the CVPR template)
tex = ["\\begin{table*}[t]", "\\centering", "\\small", "\\begin{tabular}{l" + "c" * len(COLS) + "}", "\\toprule",
       "Model & " + " & ".join(h for _, h in COLS) + " \\\\", "\\midrule"]
for r in results:
    tex.append(r["title"].replace("+", "$+$") + " & " +
               " & ".join(cell(r, k).replace(" +- ", " $\\pm$ ") for k, _ in COLS) + " \\\\")
tex += ["\\bottomrule", "\\end{tabular}",
        "\\caption{Tumor vs.\\ no tumor on our BRISC test set (mean $\\pm$ std over seeds).}",
        "\\label{tab:results}", "\\end{table*}"]
with open(os.path.join(HERE, "comparison_table.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(tex) + "\n")

# PLOTS
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(6.5, 5.5))
for r in results:
    y, s = np.array(r["y_test"]), np.array(r["test_scores"][0])
    ts = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
    tpr = [(s[y == 1] >= t).mean() for t in ts]
    fpr = [(s[y == 0] >= t).mean() for t in ts]
    ax.plot(fpr, tpr, lw=2.5 if r["name"] == "effnet_mask" else 1.3,
            label=f"{r['title']} (AUROC {np.mean([m['auroc'] for m in r['metrics']]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("False alarm rate (1 - specificity)")
ax.set_ylabel("Tumors caught (sensitivity)")
ax.set_title("ROC curves on the test set")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "roc_curves.png"), dpi=150)
plt.close(fig)

keys = [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("f1", "F1"), ("auroc", "AUROC")]
fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(results) + 2), 4.5))
x, bw = np.arange(len(results)), 0.8 / len(keys)
for i, (k, label) in enumerate(keys):
    vals = [np.array([m[k] for m in r["metrics"]]) for r in results]
    ax.bar(x + i * bw, [v.mean() for v in vals], bw, label=label, capsize=2,
           yerr=[v.std(ddof=1) if len(v) > 1 else 0 for v in vals])
ax.set_xticks(x + bw * (len(keys) - 1) / 2, [r["title"] for r in results], rotation=25, ha="right", fontsize=8)
ax.set_ylim(max(0, min(np.mean([m[k] for m in r["metrics"]]) for r in results for k, _ in keys) - 0.05), 1.0)
ax.legend(ncol=4, fontsize=8)
ax.set_title("Test metrics (mean +- std over seeds)")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "metric_bars.png"), dpi=150)
plt.close(fig)
print("\nSaved -> comparison_results.txt, comparison_table.tex, roc_curves.png, metric_bars.png")
