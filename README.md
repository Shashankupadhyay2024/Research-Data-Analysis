# Brain Tumor Detection from MRI (BRISC)

**Data Mining Course Project**

We check whether a single brain MRI slice shows a **tumor** or **no tumor**, using the
**BRISC 2025** dataset. Our model is a **mask-guided EfficientNet**: while training, it also
has to draw the tumor outline from the experts' masks, which teaches it to look at the tumor
itself. We compare it against four baselines: HOG + SVM, a small CNN trained from scratch,
ResNet-50 and a Vision Transformer.

---

## Results

Run the models (see below), then `python Comparison/compare.py`. The full table is saved in
`Comparison/comparison_results.txt`, and each model's report is in its own folder.

| Model | Sensitivity | Specificity | F1 | AUROC |
|---|---|---|---|---|
| HOG + SVM | | | | |
| Small CNN (from scratch) | | | | |
| ResNet-50 | | | | |
| ViT-B/16 | | | | |
| EfficientNet-B0 (no mask) | | | | |
| **EfficientNet-B0 + mask head (ours)** | | | | |

---

## Proposal checklist (what we promised → where it is)

| Proposal | Where |
|---|---|
| Binary task: glioma + meningioma + pituitary → tumor vs. no tumor | `BRISC Data/brisc_prep.py` |
| Resize to 224×224, 3 channels, ImageNet normalization | `common.py` (`make_batch`) |
| Augmentation: flips, ±15° rotation, brightness/contrast, random resized crops | `common.py` (`make_batch`) |
| Group near-duplicate slices when splitting (no leakage) | `brisc_prep.py` (train/test), `common.py` (validation) |
| Stratified 15% validation for model selection + threshold | `common.py` (`split_validation`) |
| Class-weighted BCE (and try focal loss) | `common.py` (`train_network`), `--focal` |
| AdamW + cosine learning-rate schedule | `common.py` (`train_network`) |
| **Ours:** EfficientNet-B0 + auxiliary mask head, L = BCE + λ·Dice, head dropped at test | `Mask Guided Model/mask_guided.py` |
| Ours with ResNet-50 | `mask_guided.py --backbone resnet50` |
| Threshold chosen on validation for ≥ 98% sensitivity | `common.py` (`pick_threshold`) |
| B1: HOG + SVM | `HOG SVM/hog_svm.py` |
| B2: small CNN, 4 conv blocks, no pretraining | `Small CNN/small_cnn.py` |
| B3: ResNet-50 fine-tuned | `ResNet50/resnet50.py` |
| B4: ViT-B/16 fine-tuned | `ViT/vit.py` |
| Sensitivity, specificity, precision, F1, balanced accuracy, AUROC + ROC curve, confusion matrices | each `*_results.txt`, `*_confusion_matrix.png`; `Comparison/roc_curves.png` |
| 3 random seeds, mean ± std | `--seeds 0 1 2` |
| Sensitivity by tumor type and by imaging plane | each `*_results.txt` |
| Ablations: mask head on/off, pretraining, weighted loss, augmentation | `mask_guided.py --no-mask / --no-pretrain / --unweighted / --no-aug` |
| Grad-CAM localization: IoU + pointing game vs. expert masks | each `*_results.txt`, `*_gradcam.png` |
| Failure cases: qualitative review of false negatives / false positives | each `*_failures.png` |

---

## What's in this repo

```
Research-Data-Analysis/
├── BRISC Data/
│   ├── brisc_prep.py           # cleans raw images -> train/test sets
│   ├── brisc_prepped.npz       # THE ready-to-use data (every model reads this)
│   └── brisc_images.csv        # which image went where (open in Excel)
├── HOG SVM/
│   └── hog_svm.py              # Baseline 1: classic HOG features + SVM
├── Small CNN/
│   └── small_cnn.py            # Baseline 2: small CNN, no pretraining
├── ResNet50/
│   └── resnet50.py             # Baseline 3: pretrained ResNet-50
├── ViT/
│   └── vit.py                  # Baseline 4: pretrained Vision Transformer
├── Mask Guided Model/
│   └── mask_guided.py          # OUR MODEL (+ all the ablations via flags)
├── Comparison/
│   └── compare.py              # puts every model side by side, ROC curves, LaTeX table
├── common.py                   # shared code: loading data, training loop, metrics, report
├── brisc/                      # raw images (not on GitHub, see "Re-running preprocessing")
├── requirements.txt
└── README.md
```

When you run a model, its results are saved next to its script:
- `<name>_results.txt`: the report card
- `<name>_confusion_matrix.png`
- `<name>_gradcam.png`: where the model looked
- `<name>_failures.png`: the missed tumors and false alarms
- `<name>_results.json`: read by `compare.py`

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

If your PC has an **NVIDIA GPU**, also run this once so training uses it (much faster):

```powershell
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Every time you open a new terminal to work on the project:

```powershell
cd Research-Data-Analysis; .venv\Scripts\Activate.ps1
```

You'll know it's active when you see `(.venv)` at the start of your terminal line.

---

## Running the models

From the project folder, with `.venv` active, run everything (one seed each):

```bash
python "HOG SVM/hog_svm.py" && python "Small CNN/small_cnn.py" && python ResNet50/resnet50.py && python ViT/vit.py && python "Mask Guided Model/mask_guided.py" --no-mask && python "Mask Guided Model/mask_guided.py" && python Comparison/compare.py
```

Each script prints its results and saves them in its own folder. The first run of each
pretrained model downloads its ImageNet weights once (20–330 MB).

**Rough time per seed on a MacBook (Apple chip):**

| Model | Time |
|---|---|
| HOG + SVM | ~10 s |
| Small CNN | ~4 min |
| EfficientNet | ~4 min |
| ResNet-50 | ~9 min |
| ViT | ~20 min |

A laptop without a GPU is a few times slower.

### Final results: everything in the proposal (3 seeds each)

This takes about 3.5 hours on one MacBook, so split it across the three of us. Each part takes
about 1 hour. Run your part, then push (see "Before you push changes"). Once all three parts
are pushed, anyone can `git pull` and run `python Comparison/compare.py`.

**Part 1: baselines B1, B2, B4**

```bash
python "HOG SVM/hog_svm.py" && python "Small CNN/small_cnn.py" --seeds 0 1 2 && python ViT/vit.py --seeds 0 1 2
```

**Part 2: B3 + our model**

```bash
python ResNet50/resnet50.py --seeds 0 1 2 && python "Mask Guided Model/mask_guided.py" --seeds 0 1 2 && python "Mask Guided Model/mask_guided.py" --seeds 0 1 2 --no-mask && python "Mask Guided Model/mask_guided.py" --seeds 0 1 2 --backbone resnet50
```

**Part 3: ablations**

```bash
python "Mask Guided Model/mask_guided.py" --seeds 0 1 2 --no-pretrain && python "Mask Guided Model/mask_guided.py" --seeds 0 1 2 --unweighted && python "Mask Guided Model/mask_guided.py" --seeds 0 1 2 --no-aug && python "Mask Guided Model/mask_guided.py" --seeds 0 1 2 --focal
```

### Settings you can change

These work on every neural network script:

```bash
--seeds 0 1 2      # train 3 times with different random starts, report mean +- std
--epochs 10        # max epochs (default 20; small CNN 30). Training stops early when validation stops improving
--lr 0.0001        # learning rate
--batch-size 16    # lower it if you run out of memory
--no-aug           # turn off data augmentation
--unweighted       # plain loss (no extra weight on the smaller "no tumor" class)
--focal            # focal loss instead of weighted cross-entropy
```

Only for `mask_guided.py`. These are the ablations, and each one saves its own results file:

```bash
python "Mask Guided Model/mask_guided.py" --no-mask              # without the mask decoder
python "Mask Guided Model/mask_guided.py" --backbone resnet50    # ResNet-50 + mask decoder
python "Mask Guided Model/mask_guided.py" --no-pretrain          # no ImageNet pretraining
python "Mask Guided Model/mask_guided.py" --mask-weight 1.0      # how much drawing the mask counts (default 0.5)
```

Only for `hog_svm.py`:

```bash
python "HOG SVM/hog_svm.py" --C 1    # SVM strictness (default 10)
```

---

## How the models work

**HOG + SVM (`HOG SVM/hog_svm.py`)**
1. HOG splits each image into 8×8-pixel cells and records which direction the edges point in each cell. That gives 8,100 numbers per image.
2. An SVM finds the best boundary between "tumor" and "no tumor" in that space. Its RBF kernel lets the boundary curve.

**Small CNN (`Small CNN/small_cnn.py`)**
1. 4 blocks of convolution layers. Each block finds bigger patterns than the last: edges, then blobs, then shapes.
2. It averages over the whole image and outputs one "tumor" score. It learns only from our scans (no pretraining).

**ResNet-50 and ViT (`ResNet50/resnet50.py`, `ViT/vit.py`)**
1. Both start from networks already trained on ImageNet (1.2M everyday photos), so they already "know" edges and textures.
2. We replace the last layer with one "tumor" score and fine-tune on our MRIs.
3. ResNet-50 uses convolutions. The ViT cuts the image into 16×16 patches and lets every patch "pay attention" to every other patch.

**Our model (`Mask Guided Model/mask_guided.py`)**
1. A pretrained EfficientNet-B0 gives one "tumor" score, just like the baselines.
2. During training only, a small decoder also has to **draw the tumor outline** from the network's features. The loss is: right answer (weighted cross-entropy) + 0.5 × how well the drawing matches the expert mask (Dice loss). Healthy scans get an empty mask.
3. To draw the tumor, the network has to find it, so its features focus on the tumor. The decoder is thrown away at test time, so the final model is as fast as a plain one.

**What every model shares (`common.py`)**
- **Validation:** 15% of the training images are held out (the same images for every model). They're used to pick the best epoch and the **decision threshold**: the highest threshold that still catches ≥ 98% of tumors, because missing a tumor is the worst mistake.
- **Imbalance:** the loss gives the smaller "no tumor" class the same total weight as "tumor".
- **Augmentation:** while training, images are randomly zoomed (80–100%), rotated (±15°) and flipped left-right, and their brightness and contrast are jittered.
- **Report card:**
  - sensitivity, specificity, precision, F1, balanced accuracy, accuracy, AUROC
  - the confusion matrix
  - sensitivity by tumor type and MRI plane
  - the missed tumors and false alarms by file name
- **Grad-CAM check:** for the neural networks, Grad-CAM shows which pixels pushed the "tumor" score up. We measure how much of that overlaps the expert's tumor mask.

---

## Using the prepped data in your own code

```python
import numpy as np

d = np.load("BRISC Data/brisc_prepped.npz", allow_pickle=True)
X_train, X_test = d["X_train"], d["X_test"]   # images: 128x128 grayscale, values 0-255
y_train, y_test = d["y_train"], d["y_test"]   # 1 = tumor, 0 = no tumor
M_train, M_test = d["M_train"], d["M_test"]   # expert tumor masks (True = tumor pixel)
tumor_test = d["tumor_test"]                  # glioma / meningioma / pituitary / no_tumor
plane_test = d["plane_test"]                  # axial / coronal / sagittal
files_test = d["files_test"]                  # original BRISC file names
```

- **Train:** 1,200 images (the scripts hold out 180 of these for validation)
- **Test:** 300 images (240 tumor, 60 no tumor)

---

## What preprocessing did

1. **Found** the BRISC images and their expert tumor masks. File names say the tumor type and the MRI plane, e.g. `brisc2025_train_00010_gl_ax_t1.jpg` is a glioma, axial slice.
2. **Kept a smaller sample:** 1,500 of the 6,000 images, with the same mix of tumor types (350 glioma, 409 meningioma, 439 pituitary, 302 no tumor). This keeps the data small enough for GitHub (15 MB) and training fast.
3. **Merged labels:** glioma, meningioma and pituitary all became **tumor (1)**; no tumor stayed **(0)**.
4. **Shrunk** every image to 128×128 grayscale, and every mask to the same size. Healthy scans get an empty mask.
5. **Grouped near-duplicates:** neighboring slices from the same patient can look almost identical. If one landed in train and its twin in test, the test would be too easy. Each image gets a small "fingerprint", and look-alikes are always kept on the same side of every split. 15 images had a look-alike.
6. **Train/test split:** 80/20 stratified, so both sides have the same tumor-type mix.

| | Train | Test | Total |
|---|---|---|---|
| glioma | 280 | 70 | 350 |
| meningioma | 327 | 82 | 409 |
| pituitary | 351 | 88 | 439 |
| no tumor | 242 | 60 | 302 |
| **total** | **1,200** | **300** | **1,500** |

**Things to keep in mind**
- **Classes are imbalanced:** 4 tumor scans for every healthy one. Always predicting "tumor" would already get 80% accuracy, so look at sensitivity, specificity, F1 and AUROC, not just accuracy.
- The pretrained models expect 224×224 images, so the scripts enlarge the 128×128 images on the fly.
- BRISC has no patient IDs, so near-duplicate grouping is the best we can do against leakage. Slices from the same patient that don't look alike can still be split up, so results on brand-new patients could be a little lower.

---

## Re-running preprocessing (optional)

Only needed if you want different settings (more images, a different split or image size).
It downloads the full dataset (~260 MB).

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
python "BRISC Data/brisc_prep.py" --size 224           # bigger images (bigger file)
```

If you re-run it, everyone on the team needs the new `brisc_prepped.npz` (commit and push it),
and old results should be re-run.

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
