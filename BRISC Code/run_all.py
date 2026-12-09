"""Run the full experiment table, then Grad-CAM and the evaluation report.

    python run_all.py                          # everything, 3 seeds (hours on a GPU)
    python run_all.py --quick                  # 2 epochs on 120 images/split: checks the pipeline in minutes
    python run_all.py --only B3_resnet50 B4_vit_b16     # split the work across teammates
    python run_all.py --group baseline         # just the baselines (or: ours, ablation)

Finished seeds are skipped, so you can stop and resume at any time.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from brisc.experiments import EXPERIMENTS  # noqa: E402


def sh(*args):
    cmd = [sys.executable, *map(str, args)]
    print("\n>>> " + " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print(f"!!! command failed (exit {r.returncode}); continuing with the next one")
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--group", choices=["baseline", "ours", "ablation"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true", help="Tiny smoke test of the whole pipeline")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    if not (HERE / "data" / "index.csv").exists():
        sh("download_data.py")
        sh("prepare_data.py")

    exps = args.only or [k for k, v in EXPERIMENTS.items() if not args.group or v["group"] == args.group]
    extra = ["--workers", args.workers] if args.workers is not None else []
    seeds = [0] if args.quick else args.seeds
    if args.quick:
        extra += ["--epochs", 2, "--limit", 120]
        os.environ["BRISC_RUNS_DIR"] = "runs_quick"       # never mix smoke tests with real runs
        os.environ["BRISC_RESULTS_DIR"] = "results_quick"
    for e in exps:
        sh("train.py", "--exp", e, "--seeds", *seeds, "--skip-done", *extra)

    if not args.skip_eval:
        sh("gradcam_eval.py", *(["--limit", 40] if args.quick else []))
        sh("evaluate.py")


if __name__ == "__main__":
    main()
