"""Create a tiny fake BRISC-shaped dataset in data/raw/fake_brisc so the whole
pipeline can be tested without downloading anything.

    python tests/make_fake_data.py          (then: python prepare_data.py)

Tumor images get a bright blob, which is also written as the mask.
Delete data/raw/fake_brisc and data/index.csv before using the real dataset.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "fake_brisc" / "brisc2025"
CODES = {"glioma": "gl", "meningioma": "me", "pituitary": "pi", "no_tumor": "nt"}
PLANES = ["ax", "co", "sa"]


def brain(rng, size=256):
    yy, xx = np.mgrid[:size, :size]
    cy, cx = size / 2 + rng.normal(0, 12, 2)
    ry, rx = size * rng.uniform(0.35, 0.47), size * rng.uniform(0.3, 0.42)
    head = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1
    shade = 60 + 60 * np.sin(xx / rng.uniform(8, 40) + rng.uniform(0, 6)) * np.cos(yy / rng.uniform(8, 40))
    img = head * (90 + shade + 30 * rng.random((size, size)))
    return img, yy, xx


def main(n_train_per_class=(40, 40, 40, 30), n_test_per_class=(15, 15, 15, 10), seed=0):
    rng = np.random.default_rng(seed)
    idx = 0
    for split, counts in (("train", n_train_per_class), ("test", n_test_per_class)):
        for (cls, code), n in zip(CODES.items(), counts):
            d = OUT / "classification_task" / split / cls
            d.mkdir(parents=True, exist_ok=True)
            sd = OUT / "segmentation_task" / split
            (sd / "images").mkdir(parents=True, exist_ok=True)
            (sd / "masks").mkdir(parents=True, exist_ok=True)
            for _ in range(n):
                idx += 1
                name = f"brisc2025_{split}_{idx:05d}_{code}_{PLANES[idx % 3]}_t1"
                img, yy, xx = brain(rng)
                mask = np.zeros_like(img, dtype=bool)
                if code != "nt":
                    cy, cx, r = rng.integers(90, 170), rng.integers(90, 170), rng.integers(12, 30)
                    mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
                    img = np.where(mask, 230, img)
                im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
                im.save(d / f"{name}.jpg")
                im.save(sd / "images" / f"{name}.jpg")
                if code != "nt":
                    Image.fromarray((mask * 255).astype(np.uint8)).save(sd / "masks" / f"{name}.png")
    print(f"Fake dataset written to {OUT} ({idx} images)")


if __name__ == "__main__":
    sys.exit(main())
