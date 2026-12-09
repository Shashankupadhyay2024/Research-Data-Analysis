"""Train one experiment (one or more seeds).

    python train.py --list                                 # show all experiments
    python train.py --exp ours_effb0_mask                  # main model, seeds 0 1 2
    python train.py --exp B3_resnet50 --seeds 0            # one seed
    python train.py --exp ours_effb0_mask --epochs 2 --limit 200   # quick smoke test

Results go to runs/<exp>/seed<k>/ (metrics.json, test_preds.csv, history.csv, best.pt).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from brisc.experiments import DEFAULTS, EXPERIMENTS, get_config  # noqa: E402


def run(exp: str, seeds, skip_done=False, **kw):
    from brisc.paths import RUNS_DIR

    overrides = {k: kw.pop(k) for k in list(kw) if k in DEFAULTS}
    cfg = get_config(exp, **overrides)
    if cfg["kind"] == "hog_svm":
        from brisc.hog_svm import run_hog_svm as fn
        seeds = seeds[:1]  # deterministic: one run is enough
    else:
        from brisc.trainer import train_one as fn
    for s in seeds:
        if skip_done and (RUNS_DIR / exp / f"seed{s}" / "metrics.json").exists():
            print(f"[{exp} seed{s}] already done, skipping")
            continue
        fn(cfg, seed=s, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="ours_effb0_mask")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int, dest="batch_size")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--mask-weight", type=float, dest="mask_weight")
    ap.add_argument("--limit", type=int, help="Use at most N images per split (quick tests)")
    ap.add_argument("--workers", type=int, help="DataLoader workers (use 0 if Windows gives trouble)")
    ap.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--skip-done", action="store_true", help="Skip seeds that already have metrics.json")
    args = ap.parse_args()

    if args.list:
        for k, v in EXPERIMENTS.items():
            print(f"  {k:<20} {v['label']}")
        return
    run(args.exp, args.seeds, skip_done=args.skip_done, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, mask_weight=args.mask_weight, limit=args.limit, workers=args.workers, device=args.device)


if __name__ == "__main__":  # required on Windows (DataLoader workers use 'spawn')
    main()
