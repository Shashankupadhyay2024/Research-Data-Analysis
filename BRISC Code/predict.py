"""Run a trained model on your own MRI image(s) and save a Grad-CAM overlay (handy for demos).

    python predict.py path/to/scan.jpg
    python predict.py data/raw/**/test/glioma/*.jpg --exp ours_effb0_mask --seed 0
"""

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image

    from brisc.data import build_transforms
    from brisc.experiments import MAIN_EXPERIMENT
    from brisc.gradcam import gradcam
    from brisc.models import build_model
    from brisc.paths import RESULTS_DIR, RUNS_DIR
    from brisc.utils import get_device, load_json

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--exp", default=MAIN_EXPERIMENT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "predictions")
    args = ap.parse_args()

    run = RUNS_DIR / args.exp / f"seed{args.seed}"
    if not (run / "best.pt").exists():
        raise SystemExit(f"No checkpoint at {run / 'best.pt'}. Train it first: python train.py --exp {args.exp}")
    dev = get_device()
    state = torch.load(run / "best.pt", map_location=dev, weights_only=False)
    cfg = state["config"]
    thr = load_json(run / "metrics.json")["test"]["threshold"]
    model = build_model(cfg["model"], pretrained=False, aux_mask=cfg["aux_mask"]).to(dev)
    model.load_state_dict(state["state_dict"])
    tf = build_transforms(cfg["img_size"], train=False)
    args.out.mkdir(parents=True, exist_ok=True)

    from torchvision import tv_tensors

    paths = [p for pat in args.images for p in (glob.glob(pat, recursive=True) or [pat])]
    for p in paths:
        img = Image.open(p).convert("RGB")
        x = tf(tv_tensors.Image(torch.from_numpy(np.array(img)).permute(2, 0, 1)))[None].to(dev)
        cam, prob = gradcam(model, x)
        prob = float(prob[0])
        verdict = "TUMOR" if prob >= thr else "no tumor"
        print(f"{p}: P(tumor) = {prob:.3f}  ->  {verdict}  (threshold {thr:.3f})")
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
        small = img.resize((cfg["img_size"], cfg["img_size"]))
        axes[0].imshow(small), axes[0].set_title("input")
        axes[1].imshow(small), axes[1].imshow(cam[0].cpu().numpy(), cmap="jet", alpha=0.45)
        axes[1].set_title(f"{verdict}  (P = {prob:.2f})")
        for a in axes:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(args.out / (Path(p).stem + "_gradcam.png"), dpi=130)
        plt.close(fig)
    print(f"Overlays saved to {args.out}")


if __name__ == "__main__":
    main()
