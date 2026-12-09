"""Index BRISC, merge the 3 tumor classes into one 'tumor' label, and make a
leakage-aware 85/15 train/val split (the official test set is never touched).

    python prepare_data.py
Writes data/index.csv and prints the class table for the report.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from brisc.data import build_index, make_splits  # noqa: E402
from brisc.paths import INDEX_CSV, RAW_DIR, RESULTS_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42, help="Split seed (keep fixed so the whole team shares one split)")
    ap.add_argument("--max-hamming", type=int, default=6,
                    help="Images whose 64-bit dHash differ by <= this many bits are kept in the same split")
    args = ap.parse_args()

    print(f"Indexing {RAW_DIR} ...")
    df = build_index()
    print(f"  {len(df)} images, {(df.mask_path != '').sum()} with masks")
    print("Grouping near-duplicate slices and splitting (this takes ~1 min)...")
    df = make_splits(df, args.val_frac, args.seed, args.max_hamming)
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(INDEX_CSV, index=False)

    tr = df[df.orig_split == "train"]
    n_groups = tr.group.nunique()
    print(f"  {len(tr) - n_groups} training images merged into near-duplicate groups ({n_groups} groups)")

    table = df.pivot_table(index="tumor_type", columns="split", values="image_id", aggfunc="count", fill_value=0)
    table = table.reindex(columns=[c for c in ("train", "val", "test") if c in table.columns])
    binary = df.assign(cls=df.label.map({1: "TUMOR (merged)", 0: "NO TUMOR"})).pivot_table(
        index="cls", columns="split", values="image_id", aggfunc="count", fill_value=0)[table.columns]
    out = __import__("pandas").concat([table, binary])
    out["total"] = out.sum(axis=1)
    print("\n" + out.to_string())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_DIR / "dataset_table.csv")
    print(f"\nSaved {INDEX_CSV} and {RESULTS_DIR / 'dataset_table.csv'}\nNext: python train.py --exp ours_effb0_mask")


if __name__ == "__main__":
    main()
