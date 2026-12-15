# Brain Tumor Detection from MRI (BRISC)

**Data Mining Course Project**

We look at brain MRI scans and decide, for each one, whether it shows a **tumor** or **no tumor**, then count how many tumors were found. We compare three models, from classic to modern, on the **BRISC 2025** dataset:

1. **HOG + SVM**: classic machine learning (edge features + a boundary)
2. **Small CNN**: a neural network trained from scratch
3. **EfficientNet-B0**: a neural network pretrained on 1.2M photos, then fine-tuned on MRIs

---

## Results

Results on the 300 test scans (240 tumor, 60 no tumor). Every report card and chart is in the `Results/` folder (start with `results_overview.png`).

| | HOG + SVM | Small CNN | EfficientNet-B0 |
|---|---|---|---|
| **Accuracy** | 96.3% | 94.3% | **98.7%** |
| Precision | 96.4% | 94.1% | **100%** |
| Recall (tumors caught) | **99.2%** | **99.2%** | 98.3% |
| Specificity (healthy cleared) | 85.0% | 75.0% | **100%** |
| F1 | 97.7% | 96.6% | **99.2%** |
| Tumors found (really 240) | 247 | 253 | 236 |
| Time | 3.6s | 22s | 21s |

---

## What's in this repo

```
Research-Data-Analysis/
├── BRISC Data/
│   ├── brisc_prep.py           # cleans raw images -> train/test sets
│   ├── brisc_prepped.npz       # THE ready-to-use data (every model reads this)
│   └── brisc_images.csv        # which image went where (open in Excel)
├── HOG SVM/
│   └── hog_svm.py              # Model 1: HOG features + SVM
├── Small CNN/
│   └── small_cnn.py            # Model 2: CNN from scratch
├── EfficientNet/
│   └── efficientnet.py         # Model 3: pretrained EfficientNet-B0
├── Results/                    # EVERYTHING the models produce lands here
│   ├── make_charts.py          # builds the charts below from the models' predictions
│   ├── results_overview.png    # all charts + sample scans on one page
│   ├── dataset_counts.png      # tumor / no-tumor scans in train and test
│   ├── model_comparison.png    # accuracy, recall, specificity, F1 per model
│   ├── tumor_counts.png        # tumors found by each model vs. the real number
│   ├── sample_predictions.png  # test scans with what each model said
│   └── <model>_results.txt, <model>_confusion_matrix.png, <model>_predictions.npy
├── brisc/                      # raw images (not on GitHub)
├── requirements.txt
└── README.md
```

---

## Setup

You need **Python 3.9+** and **Git**.

### Mac

```bash
git clone https://github.com/Shashankupadhyay2024/Research-Data-Analysis.git && cd Research-Data-Analysis && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Every time you open a new terminal to work on the project:

```bash
cd Research-Data-Analysis && source .venv/bin/activate
```

### Windows (PowerShell)

```powershell
git clone https://github.com/Shashankupadhyay2024/Research-Data-Analysis.git; cd Research-Data-Analysis; py -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

If you get an error about running scripts being disabled, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Every time you open a new terminal to work on the project:

```powershell
cd Research-Data-Analysis; .venv\Scripts\Activate.ps1
```

You'll know it's active when you see `(.venv)` at the start of your terminal line.

---

## Running the models

From the project folder, with `.venv` active:

```bash
python "HOG SVM/hog_svm.py" && python "Small CNN/small_cnn.py" && python EfficientNet/efficientnet.py && python Results/make_charts.py
```

That runs all three models and draws the charts, in about 1–3 minutes total on a laptop. Each model prints its results; everything is saved in the `Results/` folder. Open `Results/results_overview.png` to see it all on one page.

Settings you can change:

```bash
python "HOG SVM/hog_svm.py" --C 1                  # SVM strictness (default 10)
python "Small CNN/small_cnn.py" --epochs 15        # passes over the training images (default 10)
python EfficientNet/efficientnet.py --epochs 8     # (default 5)
python "Small CNN/small_cnn.py" --lr 0.0005        # learning rate
```

---

## How the models work

**HOG + SVM (`HOG SVM/hog_svm.py`)**
1. HOG splits each 128×128 image into 8×8-pixel cells and records which way the edges point in each cell. That's 8,100 numbers per image.
2. The SVM finds the best boundary between "tumor" and "no tumor" in that space. Its RBF kernel lets the boundary curve.

**Small CNN (`Small CNN/small_cnn.py`)**
1. 4 blocks of small filters slide over the image. Each block finds bigger patterns than the last: edges, then blobs, then shapes.
2. Everything is averaged into one "tumor" score. Above 0.5 means tumor.
3. It learns only from our 1,200 training scans (no pretraining).

**EfficientNet-B0 (`EfficientNet/efficientnet.py`)**
1. It starts from a network that already learned edges, textures and shapes from 1.2 million everyday photos (ImageNet).
2. We swap its last layer for one "tumor" score and fine-tune it on our scans for a few epochs.
3. Borrowing that knowledge usually gives the best accuracy with the least training.

**What all three share**
- **Imbalance:** about 4 tumor scans for every healthy one. The models count healthy scans more (SVM `class_weight="balanced"`, CNNs `pos_weight`), so they don't just say "tumor" every time.
- **Report card:**
  - how many tumors it found
  - accuracy, precision, recall (tumors caught), specificity (healthy scans cleared) and F1
  - missed tumors and false alarms
  - tumors caught by type
  - a confusion matrix picture

---

## Using the prepped data in your own code

```python
import numpy as np

d = np.load("BRISC Data/brisc_prepped.npz", allow_pickle=True)
X_train, X_test = d["X_train"], d["X_test"]   # images: 128x128 grayscale, values 0-255
y_train, y_test = d["y_train"], d["y_test"]   # 1 = tumor, 0 = no tumor
tumor_test = d["tumor_test"]                  # glioma / meningioma / pituitary / no_tumor
files_test = d["files_test"]                  # original BRISC file names
```

- **Train:** 1,200 images
- **Test:** 300 images (240 tumor, 60 no tumor)

---

## What preprocessing did

1. **Found** the BRISC images. Each file name says the tumor type, e.g. `brisc2025_train_00010_gl_ax_t1.jpg` is a glioma.
2. **Kept a smaller sample:** 1,500 of the 6,000 images, with the same mix of tumor types. This keeps the data small (fits on GitHub) and training fast.
3. **Labeled** each image: glioma, meningioma or pituitary → **tumor (1)**; no tumor → **(0)**.
4. **Shrunk** every image to 128×128 grayscale.
5. **Train/test split:** 80/20 stratified, so both sides have the same tumor-type mix.

| | Train | Test | Total |
|---|---|---|---|
| glioma | 280 | 70 | 350 |
| meningioma | 327 | 82 | 409 |
| pituitary | 351 | 88 | 439 |
| no tumor | 242 | 60 | 302 |
| **total** | **1,200** | **300** | **1,500** |

**Things to keep in mind**
- **Classes are imbalanced (4 to 1).** Always guessing "tumor" would already get 80% accuracy, so look at recall, specificity and F1 too.
- BRISC has no patient IDs, so slices from the same patient can end up in both train and test. That can make results look a little better than on brand-new patients.

---

## Re-running preprocessing (optional)

Only needed if you want different settings (more images, a different split or image size). It downloads the full dataset (~260 MB).

### Mac

```bash
mkdir -p brisc && cd brisc && curl -L -o brisc2025.zip "https://zenodo.org/records/17524350/files/brisc2025.zip?download=1" && unzip -o -q brisc2025.zip && cd .. && python "BRISC Data/brisc_prep.py"
```

### Windows (PowerShell)

```powershell
mkdir -Force brisc; cd brisc; curl.exe -L -o brisc2025.zip "https://zenodo.org/records/17524350/files/brisc2025.zip?download=1"; tar -xf brisc2025.zip; cd ..; python "BRISC Data/brisc_prep.py"
```

Useful options:

```bash
python "BRISC Data/brisc_prep.py" --keep 3000          # keep 3,000 images instead of 1,500
python "BRISC Data/brisc_prep.py" --test-size 0.3      # 70/30 split instead of 80/20
```

---

## Before you push changes

```bash
git pull --no-rebase --no-edit origin main
git add -A
git commit -m "Describe what you did"
git push
```

Pull before you start working so you don't overwrite each other.

---

**Dataset:** A. Fateh et al., *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*, arXiv:2506.14318 (2025), CC BY 4.0.
