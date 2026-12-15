"""
Make-up project: where and why the vision LLM fails
Reads the saved LLM answers (Make-Up/Results/vlm_*_outputs.jsonl) and the final project's
predictions, and measures:
  1. self-contradictions inside one answer (tumor flag vs. tumor type vs. probability)
  2. how the score changes if the decision is read from a different field of the answer
  3. how repetitive the model's "reasons" are
  4. 95% confidence intervals (Wilson) for every model, because the sample is only 60 scans
and draws the most telling failures with the model's own explanation.

Run:    python Make-Up/failure_analysis.py
Output: Make-Up/Results/vlm_failure_analysis.txt, vlm_failure_analysis.json, vlm_failure_examples.png
"""
import json
import os
import textwrap
from collections import Counter
from glob import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(HERE, "Results")
NAMES = {"simple": "LLM: plain question", "guided": "LLM: guided prompt"}

d = np.load(os.path.join(ROOT, "BRISC Data", "brisc_prepped.npz"), allow_pickle=True)
files, y, ttype, X = d["files_test"].astype(str), d["y_test"], d["tumor_test"].astype(str), d["X_test"]
pos = {f: i for i, f in enumerate(files)}

runs = {}
for prompt in NAMES:
    path = os.path.join(RESULTS, f"vlm_{prompt}_outputs.jsonl")
    if os.path.exists(path):
        rows = {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rows[r["file"]] = r
        runs[prompt] = rows
if not runs:
    raise SystemExit("No LLM answers yet. Run vlm_label.py first.")
sample = sorted(set.intersection(*[set(r) for r in runs.values()]), key=lambda f: pos[f])
idx = np.array([pos[f] for f in sample])
ys = y[idx]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))


def scores(pred):
    tp = int(((pred == 1) & (ys == 1)).sum()); tn = int(((pred == 0) & (ys == 0)).sum())
    fp = int(((pred == 1) & (ys == 0)).sum()); fn = int(((pred == 0) & (ys == 1)).sum())
    return {"accuracy": (tp + tn) / len(ys), "accuracy_ci": wilson(tp + tn, len(ys)),
            "recall": tp / max(tp + fn, 1), "recall_ci": wilson(tp, tp + fn),
            "specificity": tn / max(tn + fp, 1), "specificity_ci": wilson(tn, tn + fp),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


out = {"n": len(sample), "n_tumor": int(ys.sum()), "models": {}, "llm": {}}
for name, f in (("HOG + SVM", "hog_svm"), ("Small CNN", "small_cnn"), ("EfficientNet-B0", "efficientnet")):
    p = os.path.join(ROOT, "Results", f"{f}_predictions.npy")
    if os.path.exists(p):
        out["models"][name] = scores(np.load(p)[idx])

for prompt, rows in runs.items():
    R = [rows[f] for f in sample]
    flag = np.array([1 if r["tumor"] else 0 for r in R])
    by_type = np.array([1 if r["tumor_type"] not in (None, "none") else 0 for r in R])
    by_prob = np.array([1 if (r["tumor_probability"] or 0) >= 50 else 0 for r in R])
    contra_type = int(sum((r["tumor"] and r["tumor_type"] == "none") or (not r["tumor"] and r["tumor_type"] != "none")
                          for r in R))
    contra_prob = int(sum(bool(r["tumor"]) != ((r["tumor_probability"] or 0) >= 50) for r in R))
    reasons = Counter(r["reason"] for r in R)
    prompt_text = open(os.path.join(HERE, "prompts", f"{prompt}.txt"), encoding="utf-8").read().lower()
    echoes = sum(n for txt, n in reasons.items()
                 if "skull, scalp fat, blood vessels" in (txt or "").lower() and "skull, scalp fat, blood vessels" in prompt_text)
    out["models"][NAMES[prompt]] = scores(flag)
    out["llm"][NAMES[prompt]] = {
        "decision_from_tumor_flag": scores(flag), "decision_from_tumor_type": scores(by_type),
        "decision_from_probability_50": scores(by_prob),
        "contradictions_flag_vs_type": contra_type, "contradictions_flag_vs_probability": contra_prob,
        "probability_values": dict(Counter(int(r["tumor_probability"]) for r in R).most_common()),
        "distinct_reasons": len(reasons), "most_common_reason": reasons.most_common(1)[0][0],
        "most_common_reason_count": reasons.most_common(1)[0][1], "reasons_copied_from_prompt": int(echoes),
        "median_seconds": float(np.median([r["seconds"] for r in R])),
        "total_minutes": float(sum(r["seconds"] for r in R) / 60)}

if len(runs) == 2:
    a = np.array([1 if runs["simple"][f]["tumor"] else 0 for f in sample])
    b = np.array([1 if runs["guided"][f]["tumor"] else 0 for f in sample])
    out["prompts_agree"] = float((a == b).mean())


def ci(s, k):
    lo, hi = s[k + "_ci"]
    return f"{s[k]:.3f} [{lo:.2f}-{hi:.2f}]"


lines = [f"Failure analysis on {out['n']} test scans ({out['n_tumor']} tumor, {out['n'] - out['n_tumor']} no tumor)",
         "", "Scores with 95% Wilson confidence intervals:",
         f"{'Model':<24}{'Accuracy':>22}{'Recall':>22}{'Specificity':>22}"]
for name, s in out["models"].items():
    lines.append(f"{name:<24}{ci(s, 'accuracy'):>22}{ci(s, 'recall'):>22}{ci(s, 'specificity'):>22}")
for name, L in out["llm"].items():
    lines += ["", f"{name}:",
              f"  answers where the tumor flag contradicts the tumor type:        {L['contradictions_flag_vs_type']}",
              f"  answers where the tumor flag contradicts the probability (50%): {L['contradictions_flag_vs_probability']}",
              f"  tumor probabilities it used: {L['probability_values']}",
              f"  distinct reasons: {L['distinct_reasons']} for {out['n']} scans; most common ({L['most_common_reason_count']}x): "
              f"\"{L['most_common_reason']}\"",
              f"  reasons that copy the prompt's list of normal structures: {L['reasons_copied_from_prompt']}",
              "  accuracy if the decision is read from ...  tumor flag {:.3f} | tumor type {:.3f} | probability>=50 {:.3f}".format(
                  L["decision_from_tumor_flag"]["accuracy"], L["decision_from_tumor_type"]["accuracy"],
                  L["decision_from_probability_50"]["accuracy"]),
              f"  speed: {L['median_seconds']:.1f}s per scan (median), {L['total_minutes']:.1f} min total"]
if "prompts_agree" in out:
    lines += ["", f"Plain and guided prompts give the same tumor/no-tumor answer on {out['prompts_agree']:.1%} of scans"]
report = "\n".join(lines)
print(report)
open(os.path.join(RESULTS, "vlm_failure_analysis.txt"), "w", encoding="utf-8").write(report + "\n")
json.dump(out, open(os.path.join(RESULTS, "vlm_failure_analysis.json"), "w"), indent=2)

paths = {os.path.splitext(os.path.basename(f))[0]: f for f in glob(os.path.join(ROOT, "brisc", "**", "*.jpg"), recursive=True)}
rng = np.random.default_rng(0)
picks = []
if "simple" in runs:
    miss = [f for f in sample if y[pos[f]] == 1 and not runs["simple"][f]["tumor"]]
    picks += [("simple", f) for f in rng.permutation(miss)[:4]]
if "guided" in runs:
    alarm = [f for f in sample if y[pos[f]] == 0 and runs["guided"][f]["tumor"]]
    picks += [("guided", f) for f in rng.permutation(alarm)[:4]]
if picks:
    fig, axes = plt.subplots(2, 4, figsize=(12, 8), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    rows_used = {"simple": 0, "guided": 1}
    col = {"simple": 0, "guided": 0}
    for prompt, f in picks:
        a = axes[rows_used[prompt], col[prompt]]
        col[prompt] += 1
        r = runs[prompt][f]
        img = Image.open(paths[f]).convert("L") if f in paths else X[pos[f]]
        a.imshow(img, cmap="gray")
        kind = "MISSED TUMOR" if y[pos[f]] == 1 else "FALSE ALARM"
        a.set_title(f"{kind} ({NAMES[prompt].split(': ')[1]})\ntruth: {ttype[pos[f]].replace('_', ' ')}", fontsize=9,
                    fontweight="bold")
        said = f"said: tumor={str(r['tumor']).lower()}, type={r['tumor_type']}, p={r['tumor_probability']}%"
        a.text(0.5, -0.03, said + "\n" + textwrap.fill(f'"{r["reason"]}"', 44), transform=a.transAxes,
               ha="center", va="top", fontsize=7.5)
    fig.suptitle("Top: tumors the plain prompt missed. Bottom: healthy scans the guided prompt called tumors.",
                 fontsize=11)
    fig.tight_layout(h_pad=6, rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RESULTS, "vlm_failure_examples.png"), dpi=150)
    plt.close(fig)
print("\nSaved -> Make-Up/Results/vlm_failure_analysis.txt, vlm_failure_analysis.json, vlm_failure_examples.png")
