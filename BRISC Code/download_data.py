"""Download and extract the BRISC 2025 dataset into data/raw/.

    python download_data.py                    # Zenodo (no account needed), Kaggle as fallback
    python download_data.py --source kaggle    # force Kaggle (via kagglehub)
    python download_data.py --zip path/to/brisc2025.zip   # use a zip you downloaded yourself

Dataset: Fateh et al., "BRISC: Annotated Dataset for Brain Tumor Segmentation and
Classification", arXiv:2506.14318 (CC BY 4.0, research/education use).
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from brisc.paths import DATA_DIR, RAW_DIR  # noqa: E402

ZENODO_URL = "https://zenodo.org/records/17524350/files/brisc2025.zip?download=1"
ZENODO_MD5 = "800d8c2699c1538b2cf9c3e787a49852"
KAGGLE_ID = "briscdataset/brisc2025"


def already_done() -> bool:
    return any(d.is_dir() for d in RAW_DIR.rglob("classification_task")) if RAW_DIR.exists() else False


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_zenodo(dest: Path) -> Path:
    print(f"Downloading BRISC from Zenodo (~260 MB) ->\n  {dest}")

    def hook(blocks, bs, total):
        if total > 0:
            done = min(blocks * bs, total)
            print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({100 * done / total:5.1f}%)", end="", flush=True)

    urllib.request.urlretrieve(ZENODO_URL, dest, reporthook=hook)
    print()
    got = md5(dest)
    if got != ZENODO_MD5:
        raise RuntimeError(f"Checksum mismatch ({got}); the download may be incomplete. Delete it and retry.")
    print("  checksum OK")
    return dest


def download_kaggle() -> Path:
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("kagglehub is not installed: pip install kagglehub")
    print(f"Downloading {KAGGLE_ID} with kagglehub...")
    path = Path(kagglehub.dataset_download(KAGGLE_ID))
    print(f"  downloaded to {path}")
    return path


def extract(zip_path: Path) -> None:
    print(f"Extracting {zip_path.name} -> {RAW_DIR}")
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            if member.filename.startswith("__MACOSX") or member.filename.endswith(".DS_Store"):
                continue
            z.extract(member, RAW_DIR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["auto", "zenodo", "kaggle"], default="auto")
    ap.add_argument("--zip", type=Path, help="Use an already-downloaded brisc2025.zip")
    ap.add_argument("--force", action="store_true", help="Re-download even if data/raw exists")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if already_done() and not args.force:
        print(f"BRISC already present in {RAW_DIR}. Use --force to re-download.")
        return

    if args.zip:
        extract(args.zip)
    elif args.source in ("auto", "zenodo"):
        zip_path = DATA_DIR / "brisc2025.zip"
        try:
            if not (zip_path.exists() and md5(zip_path) == ZENODO_MD5):
                download_zenodo(zip_path)
            extract(zip_path)
        except Exception as e:  # noqa: BLE001
            if args.source == "zenodo":
                raise
            print(f"\nZenodo download failed ({e}). Trying Kaggle instead...")
            src = download_kaggle()
            shutil.copytree(src, RAW_DIR / "kaggle", dirs_exist_ok=True)
    else:
        src = download_kaggle()
        shutil.copytree(src, RAW_DIR / "kaggle", dirs_exist_ok=True)

    if not already_done():
        raise SystemExit("Extraction finished but no 'classification_task' folder was found in data/raw.")
    n = sum(1 for p in RAW_DIR.rglob("*.jpg"))
    print(f"Done. Found {n} .jpg files under {RAW_DIR}.\nNext: python prepare_data.py")


if __name__ == "__main__":
    main()
