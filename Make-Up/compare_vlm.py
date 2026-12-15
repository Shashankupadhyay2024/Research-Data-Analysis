"""
Make-up project: compare the vision LLM with the final project's trained models
Reads the saved answers (Make-Up/Results/vlm_*_outputs.jsonl) and the final project's
predictions (Results/*_predictions.npy) and scores everything on the SAME test scans.

Run:    python Make-Up/compare_vlm.py
Output (in Make-Up/Results/): vlm_results.txt        every number, as a report card
                      vlm_summary.json       the same numbers, for the report
                      vlm_comparison.png     trained models vs. LLM prompts
                      vlm_type_confusion.png which tumor type the LLM said vs. the truth
                      vlm_failures.png       scans the LLM got wrong, with its own reason
"""
import json
import os
import textwrap
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(HERE, "Results")          # Make-Up/Results: LLM answers + everything this script makes
FINAL = os.path.join(ROOT, "Results")            # the final project's saved predictions (the baseline)
TYPES = ["glioma", "meningioma", "pituitary", "none"]
PROMPT_NAMES = {"simple": "LLM: plain question", "guided": "LLM: guided prompt", "fewshot": "LLM: 4 examples"}


# LOAD THE TEST SET, THE TRAINED MODELS' ANSWERS AND THE LLM'S ANSWERS
d = np.load(os.path.join(ROOT, "BRISC Data", "brisc_prepped.npz"), allow_pickle=True)
files, y, ttype, X = d["files_test"].astype(str), d["y_test"], d["tumor_test"].astype(str), d["X_test"]
true_type = np.where(ttype == "no_tumor", "none", ttype)
plane = pd.read_csv(os.path.join(ROOT, "BRISC Data", "brisc_images.csv")).set_index("file").loc[files, "plane"].to_numpy()

models = {}  # name -> dict(pred, prob or None, type or None, extra)
for name, f in (("HOG + SVM", "hog_svm"), ("Small CNN", "small_cnn"), ("EfficientNet-B0", "efficientnet")):
    path = os.path.join(FINAL, f"{f}_predictions.npy")
    if os.path.exists(path):
        models[name] = {"pred": np.load(path).astype(float), "kind": "trained"}

order = {"simple": 0, "guided": 1, "fewshot": 2}
for path in sorted(glob(os.path.join(RESULTS, "vlm_*_outputs.jsonl")),
                   key=lambda f: order.get(os.path.basename(f).split("_")[1], 9)):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    if not rows:
        continue
    df = pd.DataFrame(rows).drop_duplicates("file", keep="last").set_index("file")
    prompt = df["prompt"].iloc[0]
    have = np.isin(files, df.index)
    r = df.reindex(files)
    parsed = r["parsed"].fillna(False).astype(bool).to_numpy() & have
    # an unanswered scan counts as "no tumor" (the safe-for-us, bad-for-patients default)
    pred = np.where(parsed, r["tumor"].map({True: 1.0, False: 0.0}).fillna(0).to_numpy(), 0.0)
    pred[~have] = np.nan
    prob = r["tumor_probability"].astype(float).to_numpy() / 100
    models[PROMPT_NAMES.get(prompt, prompt)] = {
        "pred": pred, "prob": np.where(parsed, prob, np.nan), "type": r["tumor_type"].fillna("none").to_numpy(),
        "reason": r["reason"].fillna("").to_numpy(), "parsed": parsed, "have": have,
        "seconds": r["seconds"].to_numpy(dtype=float), "kind": "llm", "model": df["model"].iloc[0], "prompt": prompt}
llms = [m for m in models if models[m]["kind"] == "llm"]
if not llms:
    raise SystemExit("No LLM answers yet. Run vlm_label.py first (see README).")

# Score everything on the scans that EVERY LLM run has answered (all 300 after full runs)
S = np.all([models[m]["have"] for m in llms], axis=0)
print(f"Scoring on {S.sum()} test scans ({(y[S] == 1).sum()} tumor, {(y[S] == 0).sum()} no tumor)")


def auroc(yy, s):
    ok = ~np.isnan(s)
    yy, s = yy[ok], s[ok]
    pos, neg = s[yy == 1], s[yy == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def score(m):
    p, yy = m["pred"][S], y[S]
    tp = int(((p == 1) & (yy == 1)).sum()); tn = int(((p == 0) & (yy == 0)).sum())
    fp = int(((p == 1) & (yy == 0)).sum()); fn = int(((p == 0) & (yy == 1)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    out = {"accuracy": (tp + tn) / len(yy), "precision": pr, "recall": rc, "specificity": tn / max(tn + fp, 1),
           "f1": 2 * pr * rc / max(pr + rc, 1e-12), "tumors_found": tp + fp, "missed": fn, "false_alarms": fp,
           "n": int(len(yy)), "n_tumor": int(yy.sum())}
    out["caught_by_type"] = {t: int(((p == 1) & (ttype[S] == t)).sum()) for t in TYPES[:3]}
    out["false_alarms_by_plane"] = {pl: int(((p == 1) & (yy == 0) & (plane[S] == pl)).sum())
                                    for pl in ("axial", "coronal", "sagittal")}
    if m["kind"] == "llm":
        tt, pt = true_type[S], m["type"][S]
        out["unanswered"] = int((~m["parsed"][S]).sum())
        out["auroc"] = auroc(yy, m["prob"][S])
        out["type_accuracy_on_tumors"] = float((pt[yy == 1] == tt[yy == 1]).mean())
        out["four_class_accuracy"] = float((pt == tt).mean())
        out["type_confusion"] = [[int(((tt == a) & (pt == b)).sum()) for b in TYPES] for a in TYPES]
        out["median_seconds"] = float(np.nanmedian(m["seconds"][S]))
        out["total_minutes"] = float(np.nansum(m["seconds"][S]) / 60)
        out["model"], out["prompt"] = m["model"], m["prompt"]
        out["says_tumor_rate"] = float(m["pred"][S].mean())
    return out


R = {name: score(m) for name, m in models.items()}

# Agreement between the best LLM prompt and the best trained model
best_llm = max(llms, key=lambda m: R[m]["f1"])
agree = {}
if "EfficientNet-B0" in models:
    a, b = models[best_llm]["pred"][S], models["EfficientNet-B0"]["pred"][S]
    wa, wb = a != y[S], b != y[S]
    agree = {"llm": best_llm, "same_answer": float((a == b).mean()), "both_wrong": int((wa & wb).sum()),
             "only_llm_wrong": int((wa & ~wb).sum()), "only_effnet_wrong": int((~wa & wb).sum())}


# REPORT CARD
lines = [f"Vision LLM vs. trained models on {S.sum()} BRISC test scans "
         f"({(y[S] == 1).sum()} tumor, {(y[S] == 0).sum()} no tumor)",
         f"LLM: {models[llms[0]]['model']} via Ollama, temperature 0, no training", "",
         f"{'Model':<24}{'Acc':>7}{'Prec':>7}{'Recall':>8}{'Spec':>7}{'F1':>7}{'AUROC':>7}"
         f"{'Found':>7}{'Missed':>8}{'FalseAl':>8}"]
for name, r in R.items():
    au = f"{r['auroc']:.3f}" if "auroc" in r else "-"
    lines.append(f"{name:<24}{r['accuracy']:7.3f}{r['precision']:7.3f}{r['recall']:8.3f}{r['specificity']:7.3f}"
                 f"{r['f1']:7.3f}{au:>7}{r['tumors_found']:7d}{r['missed']:8d}{r['false_alarms']:8d}")
lines += ["", "LLM details:"]
for name in llms:
    r = R[name]
    lines += [f"  {name}: says 'tumor' on {r['says_tumor_rate']:.0%} of scans | unanswered {r['unanswered']} | "
              f"tumor type right on {r['type_accuracy_on_tumors']:.1%} of tumor scans | 4-class accuracy "
              f"{r['four_class_accuracy']:.1%} | {r['median_seconds']:.1f}s per scan ({r['total_minutes']:.0f} min total)",
              "     tumors caught by type: " + ", ".join(f"{t} {r['caught_by_type'][t]}/{(ttype[S] == t).sum()}"
                                                     for t in TYPES[:3]),
              "     false alarms by plane: " + ", ".join(f"{k} {v}" for k, v in r["false_alarms_by_plane"].items())]
for name in llms:
    lines += ["", f"Tumor type confusion, {name} (rows = truth, columns = LLM said):",
              f"  {'':<12}" + "".join(f"{t:>12}" for t in TYPES)]
    for t, row in zip(TYPES, R[name]["type_confusion"]):
        lines.append(f"  {t:<12}" + "".join(f"{v:>12}" for v in row))
if agree:
    lines += ["", f"{best_llm} vs. EfficientNet-B0: same answer on {agree['same_answer']:.1%} of scans | "
                  f"both wrong {agree['both_wrong']} | only LLM wrong {agree['only_llm_wrong']} | "
                  f"only EfficientNet wrong {agree['only_effnet_wrong']}"]
report = "\n".join(lines)
print("\n" + report)
open(os.path.join(RESULTS, "vlm_results.txt"), "w", encoding="utf-8").write(report + "\n")
json.dump({"n_scored": int(S.sum()), "results": R, "agreement": agree, "best_llm": best_llm},
          open(os.path.join(RESULTS, "vlm_summary.json"), "w"), indent=2)


# CHART 1: TRAINED MODELS VS. LLM PROMPTS
names = list(R)
keys = [("accuracy", "Accuracy"), ("recall", "Recall"), ("specificity", "Specificity"), ("f1", "F1")]
fig, ax = plt.subplots(figsize=(9, 4.2))
x, w = np.arange(len(keys)), 0.8 / len(names)
cols = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#9D755D"]
for k, n in enumerate(names):
    v = [R[n][q] for q, _ in keys]
    bars = ax.bar(x - 0.4 + w / 2 + k * w, v, w, label=n, color=cols[k % len(cols)],
                  hatch="//" if models[n]["kind"] == "llm" else None, edgecolor="white")
    for b, vv in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, vv + 0.01, f"{100 * vv:.0f}", ha="center", fontsize=6.5)
ax.set_xticks(x, [k for _, k in keys])
ax.set_ylim(0, 1.12)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.suptitle("Trained models (solid) vs. vision LLM with no training (striped)", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(RESULTS, "vlm_comparison.png"), dpi=150)
plt.close(fig)

# CHART 2: TUMOR TYPE CONFUSION (one panel per prompt)
fig, axes = plt.subplots(1, len(llms), figsize=(3.6 * len(llms), 3.4), squeeze=False)
for a, n in zip(axes[0], llms):
    cm = np.array(R[n]["type_confusion"])
    a.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, v, ha="center", va="center", fontsize=9, color="white" if v > cm.max() / 2 else "black")
    a.set_xticks(range(4), ["glioma", "mening.", "pituit.", "none"], fontsize=8)
    a.set_yticks(range(4), ["glioma", "mening.", "pituit.", "none"], fontsize=8)
    a.set_xlabel("LLM said")
    a.set_title(f"{n}\n4-class accuracy {R[n]['four_class_accuracy']:.0%}", fontsize=9)
axes[0, 0].set_ylabel("truth")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "vlm_type_confusion.png"), dpi=150)
plt.close(fig)

# CHART 3: FAILURES OF THE BEST PROMPT, WITH THE MODEL'S OWN REASON
m = models[best_llm]
idx = np.where(S)[0]
fn = [i for i in idx if y[i] == 1 and m["pred"][i] == 0]
fp = [i for i in idx if y[i] == 0 and m["pred"][i] == 1]
rng = np.random.default_rng(0)
pick = list(rng.permutation(fn)[:4]) + list(rng.permutation(fp)[:4])
if pick:
    paths = {os.path.splitext(os.path.basename(f))[0]: f for f in glob(os.path.join(ROOT, "brisc", "**", "*.jpg"),
                                                                     recursive=True)}
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.6), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    for a, i in zip([*axes[0][:min(4, len(fn))], *axes[1][:min(4, len(fp))]], pick):
        img = Image.open(paths[files[i]]).convert("L") if files[i] in paths else X[i]
        a.imshow(img, cmap="gray")
        kind = "MISSED TUMOR" if y[i] == 1 else "FALSE ALARM"
        a.set_title(f"{kind}\ntruth: {ttype[i].replace('_', ' ')} ({plane[i]})", fontsize=9, fontweight="bold")
        reason = m["reason"][i] if m["parsed"][i] else "(no answer)"
        a.text(0.5, -0.03, "LLM: " + textwrap.fill(f'"{reason}"', 42), transform=a.transAxes,
               ha="center", va="top", fontsize=7.5, style="italic")
    fig.suptitle(f"Where the LLM failed ({best_llm}): its own explanation under each scan", fontsize=11)
    fig.tight_layout(h_pad=5)
    fig.savefig(os.path.join(RESULTS, "vlm_failures.png"), dpi=150)
    plt.close(fig)

print("\nSaved -> Make-Up/Results/vlm_results.txt, vlm_summary.json, vlm_comparison.png, vlm_type_confusion.png, "
      "vlm_failures.png")
