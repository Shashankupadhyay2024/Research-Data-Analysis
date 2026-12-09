"""Collect every finished run and build the tables + figures for the final report.

    python evaluate.py

Reads runs/<exp>/seed*/ and writes to results/:
    REPORT.md                 all tables and figures in one page
    main_table.(csv|md|tex)   baselines vs. ours, mean +- std over seeds (test set)
    ablation_table.(md|tex)   effect of mask head, pretraining, loss weighting, augmentation, focal loss
    subgroups.(csv|md)        sensitivity by tumor type and imaging plane
    localization.(md|tex)     Grad-CAM IoU / pointing game (if gradcam_eval.py was run)
    figures/*.png             ROC curves, confusion matrices, metric bars, training curves, failure cases
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brisc.experiments import EXPERIMENTS, MAIN_EXPERIMENT  # noqa: E402
from brisc.paths import RESULTS_DIR, ROOT, RUNS_DIR  # noqa: E402
from brisc.utils import load_json  # noqa: E402

METRICS = [("sensitivity", "Sens."), ("specificity", "Spec."), ("precision", "Prec."), ("f1", "F1"),
           ("balanced_accuracy", "Bal. Acc."), ("accuracy", "Acc."), ("auroc", "AUROC")]


def collect() -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        for sd in sorted((RUNS_DIR / exp).glob("seed*")):
            mf = sd / "metrics.json"
            if not mf.exists():
                continue
            m = load_json(mf)
            rows.append({"exp": exp, "seed": int(sd.name[4:]), "dir": sd, **m["test"]})
    return pd.DataFrame(rows)


def fmt(mean, std, n, pct=True):
    if pd.isna(mean):
        return "–"
    k = 100 if pct else 1
    s = f"{mean * k:.1f}" if pct else f"{mean:.3f}"
    if n > 1 and not pd.isna(std):
        s += f" ± {std * k:.1f}" if pct else f" ± {std:.3f}"
    return s


def summary_table(runs: pd.DataFrame, exps: list[str]) -> pd.DataFrame:
    out = []
    for e in exps:
        r = runs[runs.exp == e]
        if r.empty:
            continue
        row = {"Model": EXPERIMENTS[e]["label"], "exp": e, "seeds": len(r)}
        for key, name in METRICS:
            row[name] = fmt(r[key].mean(), r[key].std(), len(r), pct=key != "auroc")
            row[key + "_mean"], row[key + "_std"] = r[key].mean(), r[key].std()
        out.append(row)
    return pd.DataFrame(out)


def to_markdown(df: pd.DataFrame, cols) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for _, r in df.iterrows())


def to_latex(df: pd.DataFrame, cols, caption, label) -> str:
    def esc(s):
        return str(s).replace("±", r"$\pm$").replace("%", r"\%").replace("_", r"\_").replace("+", "+")
    body = " \\\\\n".join(" & ".join(esc(r[c]) for c in cols) for _, r in df.iterrows())
    return (
        "\\begin{table*}[t]\n\\centering\n\\small\n"
        f"\\begin{{tabular}}{{l{'c' * (len(cols) - 1)}}}\n\\toprule\n"
        + " & ".join(esc(c) for c in cols) + " \\\\\n\\midrule\n" + body + " \\\\\n\\bottomrule\n\\end{tabular}\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table*}}\n"
    )


def subgroup_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for e, r in runs.groupby("exp", sort=False):
        acc = {}
        for _, run in r.iterrows():
            p = pd.read_csv(run["dir"] / "test_preds.csv")
            tum = p[p.label == 1]
            for t, g in tum.groupby("tumor_type"):
                acc.setdefault(f"sens_{t}", []).append(g.pred.mean())
            for pl, g in tum.groupby("plane"):
                acc.setdefault(f"sens_{pl}", []).append(g.pred.mean())
            for pl, g in p[p.label == 0].groupby("plane"):
                acc.setdefault(f"spec_{pl}", []).append(1 - g.pred.mean())
        rows.append({"Model": EXPERIMENTS[e]["label"], **{k: fmt(np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan, len(v))
                                                           for k, v in acc.items()}})
    df = pd.DataFrame(rows)
    order = ["Model"] + [f"sens_{t}" for t in ("glioma", "meningioma", "pituitary")] + \
        [f"{m}_{p}" for m in ("sens", "spec") for p in ("axial", "coronal", "sagittal", "unknown")]
    df = df[[c for c in order if c in df.columns]]
    nice = {"sens_glioma": "Sens. glioma", "sens_meningioma": "Sens. meningioma", "sens_pituitary": "Sens. pituitary"}
    return df.rename(columns=lambda c: nice.get(c, c.replace("sens_", "Sens. ").replace("spec_", "Spec. ")))


def figures(runs: pd.DataFrame, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from sklearn.metrics import roc_curve

    fig_dir.mkdir(parents=True, exist_ok=True)
    seed0 = runs.sort_values("seed").groupby("exp", sort=False).head(1)
    main_exps = [e for e in EXPERIMENTS if EXPERIMENTS[e]["group"] in ("baseline", "ours") and e in set(runs.exp)]

    # ROC curves
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(11, 4.8))
    for e in main_exps:
        p = pd.read_csv(seed0[seed0.exp == e].iloc[0]["dir"] / "test_preds.csv")
        fpr, tpr, _ = roc_curve(p.label, p.score)
        lw = 2.5 if e == MAIN_EXPERIMENT else 1.3
        for a in (ax, axz):
            a.plot(fpr, tpr, lw=lw, label=f"{EXPERIMENTS[e]['label']} ({runs[runs.exp == e].auroc.mean():.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    for a in (ax, axz):
        a.set_xlabel("False positive rate (1 - specificity)")
        a.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curves, test set")
    axz.set_xlim(0, 0.3), axz.set_ylim(0.85, 1.0), axz.set_title("Zoom: high-sensitivity region")
    axz.axhline(0.98, color="gray", ls=":", lw=1)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(), fig.savefig(fig_dir / "roc_curves.png", dpi=150), plt.close(fig)

    # Confusion matrices
    exps = list(seed0.exp)
    cols = min(4, len(exps))
    rows_ = int(np.ceil(len(exps) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.1 * cols, 3.0 * rows_), squeeze=False)
    for i, (_, r) in enumerate(seed0.iterrows()):
        a = axes[i // cols, i % cols]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        a.imshow(cm, cmap="Blues")
        for (y, x), v in np.ndenumerate(cm):
            a.text(x, y, int(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        a.set_xticks([0, 1], ["no tumor", "tumor"]), a.set_yticks([0, 1], ["no tumor", "tumor"])
        a.set_xlabel("predicted"), a.set_ylabel("true")
        a.set_title(EXPERIMENTS[r.exp]["label"], fontsize=8)
    for j in range(len(exps), rows_ * cols):
        axes[j // cols, j % cols].axis("off")
    fig.tight_layout(), fig.savefig(fig_dir / "confusion_matrices.png", dpi=150), plt.close(fig)

    # Metric bars with error bars
    tab = summary_table(runs, [e for e in EXPERIMENTS if e in set(runs.exp)])
    keys = [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("f1", "F1"), ("auroc", "AUROC")]
    fig, ax = plt.subplots(figsize=(max(8, 1.0 * len(tab) + 3), 4.2))
    w = 0.8 / len(keys)
    x = np.arange(len(tab))
    for i, (k, name) in enumerate(keys):
        ax.bar(x + i * w, tab[k + "_mean"], w, yerr=tab[k + "_std"].fillna(0), capsize=2, label=name)
    ax.set_xticks(x + w * (len(keys) - 1) / 2, tab["Model"], rotation=30, ha="right", fontsize=7)
    lo = max(0.0, np.nanmin(tab[[k + "_mean" for k, _ in keys]].values) - 0.05)
    ax.set_ylim(lo, 1.0), ax.legend(fontsize=8, ncol=4), ax.set_title("Test metrics (mean ± std over seeds)")
    fig.tight_layout(), fig.savefig(fig_dir / "metric_bars.png", dpi=150), plt.close(fig)

    # Training curves of the main model
    main_runs = runs[runs.exp == MAIN_EXPERIMENT]
    if not main_runs.empty:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
        for _, r in main_runs.iterrows():
            h = pd.read_csv(r["dir"] / "history.csv")
            a1.plot(h.epoch, h.train_cls, label=f"seed {r.seed} cls")
            if h.train_dice.abs().sum() > 0:
                a1.plot(h.epoch, h.train_dice, "--", label=f"seed {r.seed} dice")
            a2.plot(h.epoch, h.val_auroc, label=f"seed {r.seed}")
        a1.set_title("Training losses"), a1.set_xlabel("epoch"), a1.legend(fontsize=7)
        a2.set_title("Validation AUROC"), a2.set_xlabel("epoch"), a2.legend(fontsize=7)
        fig.suptitle(EXPERIMENTS[MAIN_EXPERIMENT]["label"]), fig.tight_layout()
        fig.savefig(fig_dir / "training_curves.png", dpi=150), plt.close(fig)

    # Failure cases of the main model (or the first available model)
    e = MAIN_EXPERIMENT if MAIN_EXPERIMENT in set(seed0.exp) else seed0.exp.iloc[0]
    p = pd.read_csv(seed0[seed0.exp == e].iloc[0]["dir"] / "test_preds.csv")
    idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False).set_index("image_id")
    fn = p[(p.label == 1) & (p.pred == 0)].sort_values("score").head(6)
    fp = p[(p.label == 0) & (p.pred == 1)].sort_values("score", ascending=False).head(6)
    n = max(len(fn), len(fp), 1)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8), squeeze=False)
    for r_, (sub, title) in enumerate(((fn, "Missed tumor (FN)"), (fp, "False alarm (FP)"))):
        for c in range(n):
            a = axes[r_, c]
            a.axis("off")
            if c < len(sub):
                row = sub.iloc[c]
                a.imshow(Image.open(ROOT / idx.loc[row.image_id, "path"]).convert("L"), cmap="gray")
                a.set_title(f"{title}\n{row.tumor_type}, {row.plane}\nscore {row.score:.2f}", fontsize=7)
    fig.suptitle(f"Failure cases: {EXPERIMENTS[e]['label']} (seed 0)", fontsize=10)
    fig.tight_layout(), fig.savefig(fig_dir / "failure_cases.png", dpi=150), plt.close(fig)


def main():
    runs = collect()
    if runs.empty:
        print(f"No finished runs in {RUNS_DIR}. Train something first, e.g. python train.py --exp ours_effb0_mask")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = RESULTS_DIR / "figures"
    runs.drop(columns="dir").to_csv(RESULTS_DIR / "all_runs.csv", index=False)
    cols = ["Model", "seeds"] + [n for _, n in METRICS]

    main_exps = [e for e, v in EXPERIMENTS.items() if v["group"] in ("baseline", "ours")]
    abl_exps = ["ours_effb0", MAIN_EXPERIMENT] + [e for e, v in EXPERIMENTS.items() if v["group"] == "ablation"]
    main_t, abl_t = summary_table(runs, main_exps), summary_table(runs, abl_exps)
    main_t.to_csv(RESULTS_DIR / "main_table.csv", index=False)
    (RESULTS_DIR / "main_table.md").write_text(to_markdown(main_t, cols), encoding="utf-8")
    (RESULTS_DIR / "main_table.tex").write_text(to_latex(
        main_t, cols, "Binary tumor detection on the BRISC test set (\\%, mean $\\pm$ std over seeds; "
        "threshold chosen on validation for $\\geq$98\\% sensitivity).", "tab:main"), encoding="utf-8")
    if not abl_t.empty:
        (RESULTS_DIR / "ablation_table.md").write_text(to_markdown(abl_t, cols), encoding="utf-8")
        (RESULTS_DIR / "ablation_table.tex").write_text(to_latex(
            abl_t, cols, "Ablations of the main model on the BRISC test set.", "tab:ablation"), encoding="utf-8")

    sub = subgroup_table(runs)
    sub.to_csv(RESULTS_DIR / "subgroups.csv", index=False)
    (RESULTS_DIR / "subgroups.md").write_text(to_markdown(sub, list(sub.columns)), encoding="utf-8")

    loc_md = ""
    if (RESULTS_DIR / "localization.csv").exists():
        loc = pd.read_csv(RESULTS_DIR / "localization.csv")
        loc["Model"] = loc["label"]
        loc["seeds"] = loc["n_seeds"]
        for k, name in (("iou", "CAM IoU"), ("pointing", "Pointing game"), ("energy", "Energy in mask")):
            loc[name] = [fmt(m, s, n) for m, s, n in zip(loc[k + "_mean"], loc[k + "_std"], loc["n_seeds"])]
        lcols = ["Model", "seeds", "CAM IoU", "Pointing game", "Energy in mask"]
        loc_md = to_markdown(loc, lcols)
        (RESULTS_DIR / "localization.md").write_text(loc_md, encoding="utf-8")
        (RESULTS_DIR / "localization.tex").write_text(to_latex(
            loc, lcols, "Does the model look at the tumor? Grad-CAM vs. expert masks on tumor-positive test "
            "images (\\%).", "tab:loc"), encoding="utf-8")

    figures(runs, fig_dir)

    report = ["# Results: binary brain tumor detection on BRISC\n",
              "Test set = official BRISC test split (1,000 images). Threshold chosen on the validation split "
              "to reach ≥98% sensitivity; AUROC is threshold-free. Numbers are % (AUROC as 0–1), mean ± std over seeds.\n",
              "## Main results\n", to_markdown(main_t, cols),
              "\n![Metric bars](figures/metric_bars.png)\n\n![ROC curves](figures/roc_curves.png)\n"]
    if not abl_t.empty:
        report += ["\n## Ablations\n", to_markdown(abl_t, cols)]
    report += ["\n## Sensitivity by tumor type / plane, specificity by plane\n", to_markdown(sub, list(sub.columns))]
    if loc_md:
        report += ["\n## Localization (Grad-CAM vs. tumor mask)\n", loc_md,
                   "\n![Grad-CAM examples](figures/gradcam_examples.png)\n"]
    report += ["\n## Confusion matrices (seed 0)\n![Confusion matrices](figures/confusion_matrices.png)\n",
               "\n## Training curves (main model)\n![Training curves](figures/training_curves.png)\n",
               "\n## Failure cases (main model)\n![Failure cases](figures/failure_cases.png)\n"]
    (RESULTS_DIR / "REPORT.md").write_text("\n".join(report), encoding="utf-8")

    print(to_markdown(main_t, cols))
    print(f"Saved tables and figures to {RESULTS_DIR}  (open REPORT.md)")


if __name__ == "__main__":
    main()
