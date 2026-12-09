"""Localization check: Grad-CAM on tumor-positive test images vs. the expert masks.

    python gradcam_eval.py                       # every trained deep experiment, all seeds
    python gradcam_eval.py --exps ours_effb0 ours_effb0_mask --seeds 0

Writes results/localization.csv (mean IoU, pointing-game hit rate, energy-in-mask)
and results/figures/gradcam_*.png example panels.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from torch.utils.data import DataLoader

    from brisc.data import IMAGENET_MEAN, IMAGENET_STD, BriscDataset, build_transforms, load_index
    from brisc.experiments import EXPERIMENTS
    from brisc.gradcam import gradcam, localization_scores
    from brisc.models import build_model
    from brisc.paths import RESULTS_DIR, RUNS_DIR
    from brisc.utils import get_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exps", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--limit", type=int, help="Max test tumor images (quick test)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device")
    args = ap.parse_args()

    dev = get_device(args.device)
    exps = args.exps or [e for e, v in EXPERIMENTS.items() if v.get("kind", "deep") != "hog_svm"]
    df = load_index()
    te = df[(df.split == "test") & (df.label == 1) & (df.mask_path != "")].reset_index(drop=True)
    if args.limit:
        te = te.sample(n=min(args.limit, len(te)), random_state=0).reset_index(drop=True)
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows, examples = [], {}
    for exp in exps:
        seed_dirs = sorted((RUNS_DIR / exp).glob("seed*")) if (RUNS_DIR / exp).exists() else []
        for sd in seed_dirs:
            seed = int(sd.name[4:])
            if args.seeds is not None and seed not in args.seeds:
                continue
            ckpt = sd / "best.pt"
            if not ckpt.exists():
                # Trained on a teammate's computer: reuse the Grad-CAM scores they committed
                if (sd / "gradcam_test.csv").exists():
                    out = pd.read_csv(sd / "gradcam_test.csv")
                    rows.append({"exp": exp, "seed": seed, "label": EXPERIMENTS[exp]["label"], "n": len(out),
                                 "iou": out.iou.mean(), "pointing_game": out.pointing_hit.mean(),
                                 "energy_in_mask": out.energy_in_mask.mean()})
                    print(f"[{exp} seed{seed}] no checkpoint here; using committed gradcam_test.csv")
                continue
            state = torch.load(ckpt, map_location=dev, weights_only=False)
            cfg = state["config"]
            model = build_model(cfg["model"], pretrained=False, aux_mask=cfg["aux_mask"]).to(dev)
            model.load_state_dict(state["state_dict"])
            dl = DataLoader(BriscDataset(te, build_transforms(cfg["img_size"], train=False), cfg["img_size"]),
                            batch_size=args.batch_size, shuffle=False, num_workers=0)
            per = {"iou": [], "pointing_hit": [], "energy_in_mask": [], "prob": []}
            first = None
            for b in dl:
                cam, prob = gradcam(model, b["image"].to(dev))
                sc = localization_scores(cam, b["mask"][:, 0].to(dev))
                for k, v in sc.items():
                    per[k].append(v)
                per["prob"].append(prob.cpu().numpy())
                if first is None:
                    first = (b["image"][:6], b["mask"][:6, 0], cam[:6].cpu())
            per = {k: np.concatenate(v) for k, v in per.items()}
            out = te[["image_id", "tumor_type", "plane"]].copy()
            for k, v in per.items():
                out[k] = v
            out.to_csv(sd / "gradcam_test.csv", index=False)
            rows.append({"exp": exp, "seed": seed, "label": EXPERIMENTS[exp]["label"], "n": len(out),
                         "iou": out.iou.mean(), "pointing_game": out.pointing_hit.mean(),
                         "energy_in_mask": out.energy_in_mask.mean()})
            print(f"[{exp} seed{seed}] IoU {rows[-1]['iou']:.3f}  pointing {rows[-1]['pointing_game']:.3f}  "
                  f"energy {rows[-1]['energy_in_mask']:.3f}  (n={len(out)})")
            if exp not in examples:
                examples[exp] = first

    if not rows:
        print("No trained checkpoints found. Train something first (python train.py).")
        return

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(RESULTS_DIR / "localization_per_seed.csv", index=False)
    agg = per_seed.groupby(["exp", "label"], sort=False).agg(
        n_seeds=("seed", "count"), iou_mean=("iou", "mean"), iou_std=("iou", "std"),
        pointing_mean=("pointing_game", "mean"), pointing_std=("pointing_game", "std"),
        energy_mean=("energy_in_mask", "mean"), energy_std=("energy_in_mask", "std")).reset_index()
    agg.to_csv(RESULTS_DIR / "localization.csv", index=False)
    print(f"\nSaved {RESULTS_DIR / 'localization.csv'}")

    if not examples:
        return
    # Example panels: rows = experiments, cols = 6 test images (MRI + mask outline + CAM)
    mean, std = torch.tensor(IMAGENET_MEAN)[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
    exps_fig = list(examples)
    n = min(len(v[0]) for v in examples.values())
    fig, axes = plt.subplots(len(exps_fig), n, figsize=(2.2 * n, 2.3 * len(exps_fig)), squeeze=False)
    for r, exp in enumerate(exps_fig):
        imgs, masks, cams = examples[exp]
        for c in range(n):
            ax = axes[r, c]
            img = (imgs[c] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
            ax.imshow(img, cmap="gray")
            ax.imshow(cams[c].numpy(), cmap="jet", alpha=0.4, vmin=0, vmax=1)
            ax.contour(masks[c].numpy(), levels=[0.5], colors="white", linewidths=1)
            ax.set_xticks([]), ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(EXPERIMENTS[exp]["label"], fontsize=7)
    fig.suptitle("Grad-CAM (color) vs. expert tumor mask (white outline), test set", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "gradcam_examples.png", dpi=150)
    print(f"Saved {fig_dir / 'gradcam_examples.png'}")


if __name__ == "__main__":
    main()
