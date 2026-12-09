# Brain Tumor Detection on BRISC (tumor vs. no tumor)

This is the code for our course project. It checks whether a single brain MRI slice
shows a tumor. It covers everything in our proposal: the **mask-guided EfficientNet**
(the main model) and the four baselines, the ablations, the metrics, the Grad-CAM
check of where each model looks, and every table and figure for the final report.

It runs on **Windows, macOS and Linux**, and on **Google Colab** if you want a free GPU.

| | |
|---|---|
| **Task** | Binary classification: glioma, meningioma and pituitary are merged into **tumor**; **no tumor** is the other class |
| **Dataset** | [BRISC 2025](https://arxiv.org/abs/2506.14318): 6,000 T1 contrast-enhanced MRI slices with expert tumor masks (5,000 train / 1,000 test) |
| **Main idea** | A small decoder learns to draw the tumor mask while the network learns to classify. This guides *where* the network looks. The decoder is dropped at test time. |
| **Metrics** | Sensitivity, specificity, precision, F1, balanced accuracy, accuracy, AUROC. Mean ± std over 3 seeds. Threshold chosen on validation for ≥ 98% sensitivity. |

---

## 1. Setup (one time)

You need **Python 3.9 – 3.12** and **git**. Every command below is meant to be run from
the repo folder.

### macOS / Linux

```bash
git clone https://github.com/Shashankupadhyay2024/Research-Data-Analysis.git
cd Research-Data-Analysis
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Apple Silicon Macs, the Apple GPU (`mps`) is used automatically.

### Windows (PowerShell)

```powershell
git clone https://github.com/Shashankupadhyay2024/Research-Data-Analysis.git
cd Research-Data-Analysis
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**If you have an NVIDIA GPU**, install the CUDA build of PyTorch *first* (otherwise training runs on the CPU):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Then install the rest:

```powershell
pip install -r requirements.txt
```

To check whether PyTorch can see your GPU:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
```

### Google Colab (no GPU at home? use this)

Open `notebooks/colab_train.ipynb` in Colab: **File → Upload notebook**, or open it from
GitHub. Set **Runtime → Change runtime type → T4 GPU**, then run the cells from top to bottom.
Results are saved to your Google Drive, so a disconnect doesn't lose finished work.

---

## 2. Run it

```bash
python download_data.py      # ~260 MB from Zenodo (no account needed), Kaggle as fallback
python prepare_data.py       # index, merge classes, leakage-aware train/val split -> data/index.csv
python run_all.py --quick    # 2-epoch smoke test on 120 images per split (a few minutes). Checks that everything works
python run_all.py            # the full project: all experiments x 3 seeds, Grad-CAM, tables, figures
```

The full run is long (see the time estimates below), so we split it across the team (§4).
Finished seeds are skipped, so you can stop with `Ctrl+C` and rerun the same command to
resume.

### Individual steps

```bash
python train.py --list                               # every experiment
python train.py --exp ours_effb0_mask                # main model, seeds 0 1 2
python train.py --exp B3_resnet50 --seeds 0          # one seed
python gradcam_eval.py                               # localization check (needs best.pt checkpoints)
python evaluate.py                                   # all tables + figures -> results/
python predict.py path/to/scan.jpg                   # classify any image + Grad-CAM overlay (demo)
```

Useful flags for `train.py` and `run_all.py`: `--workers 0` (use this if data loading hangs
on Windows), `--device cpu|cuda|mps`, `--epochs N`, `--batch-size N` (lower it if you run out
of GPU memory), `--limit N` (fewer images, for testing).

---

## 3. Experiments (what the proposal promised → what to run)

| Name | Proposal | What it is |
|---|---|---|
| `B1_hog_svm` | B1 | HOG features + RBF SVM. C is picked on validation. Class-balanced. |
| `B2_smallcnn` | B2 | 4-block CNN trained from scratch |
| `B3_resnet50` | B3 | ImageNet ResNet-50, fine-tuned (same backbone as the BRISC paper's benchmark) |
| `B4_vit_b16` | B4 | ImageNet ViT-B/16, fine-tuned |
| `ours_effb0` | Ours | EfficientNet-B0, no mask head (shows what the mask head adds) |
| **`ours_effb0_mask`** | **Ours (main)** | **EfficientNet-B0 + auxiliary mask decoder, loss = BCE + 0.5 · Dice** |
| `ours_resnet50_mask` | Ours | ResNet-50 + mask decoder |
| `abl_no_pretrain` | Ablation | Main model without ImageNet pretraining |
| `abl_unweighted` | Ablation | Main model with plain (unweighted) BCE |
| `abl_no_aug` | Ablation | Main model without augmentation |
| `abl_focal` | Ablation | Main model with focal loss instead of weighted BCE |

**Shared settings** (in `src/brisc/experiments.py`):
- 224×224 input, ImageNet normalization
- Augmentation: random resized crop (0.8–1.0), horizontal flip, ±15° rotation, brightness/contrast jitter
- AdamW with a 1-epoch warmup, then cosine decay
- 20 epochs, early stopping on validation AUROC (patience 6), batch size 32
- Class-weighted BCE (each class counts equally)
- Mixed precision on NVIDIA GPUs

**Data split.** The official BRISC test set (1,000 images) is used once, for the final
numbers only. A stratified 15% of the training set becomes validation. Near-duplicate slices
are found with a 256-bit perceptual hash and kept on the same side of the split, so that
neighboring slices of one patient can't leak from training into validation. The split seed
is fixed (42), so everyone on the team gets the identical split.

**Rough training time per seed** (NVIDIA T4, the free Colab GPU):

| Experiment | Time |
|---|---|
| HOG + SVM | ~3 min (one run only; it's deterministic) |
| Small CNN | ~10 min |
| EfficientNet-B0 (with or without the mask head) | ~12–15 min |
| ResNet-50 (with or without the mask head) | ~20 min |
| ViT-B/16 | ~50 min |

Everything × 3 seeds is about 10 GPU-hours. A laptop CPU is roughly 10–20× slower, so use a
GPU or Colab for the deep models.

---

## 4. Splitting the work across the team

Each person runs one chunk on their own machine or on Colab. The chunks are roughly equal:

| Chunk | Command | ≈ T4 time |
|---|---|---|
| Baselines | `python run_all.py --group baseline` | ~4 h |
| Our models | `python run_all.py --group ours` | ~2.5 h |
| Ablations | `python run_all.py --group ablation` | ~3 h |

You can also pick experiments by name: `python run_all.py --only B3_resnet50 B4_vit_b16`.

### Sharing results with the team

Commit your `runs/` folder when your chunk finishes. Only the small files are committed:
`metrics.json`, `*_preds.csv`, `history.csv` and `gradcam_test.csv`. The large `best.pt`
checkpoints are git-ignored.

```bash
git pull
git add runs results
git commit -m "Add results for <your chunk>"
git push
```

Once everyone has pushed, anyone can rebuild the full report:

```bash
git pull
python gradcam_eval.py
python evaluate.py
```

`gradcam_eval.py` reuses each teammate's committed `gradcam_test.csv`, so you don't need
their checkpoints. The Grad-CAM *example picture* only shows models whose checkpoints are on
your own machine.

If you ran on Colab, the notebook's last cell downloads `runs_for_github.zip`. Unzip it into
the repo folder, then use the commit commands above.

---

## 5. Outputs (what goes in the final report)

```
results/
  REPORT.md                 every table and figure on one page; start here
  dataset_table.csv         class counts per split (train / val / test)
  main_table.md / .tex      baselines vs. ours, mean ± std (test set). Paste the .tex into the CVPR paper
  ablation_table.md / .tex  mask head, pretraining, loss weighting, augmentation, focal loss
  subgroups.md / .csv       sensitivity by tumor type and plane; specificity by plane
  localization.md / .tex    Grad-CAM vs. mask: IoU, pointing game, energy inside the mask
  all_runs.csv              every run and every metric
  figures/
    roc_curves.png          ROC curves, plus a zoom on the high-sensitivity region
    metric_bars.png         sensitivity / specificity / F1 / AUROC with error bars
    confusion_matrices.png  one per model
    gradcam_examples.png    where each model looks vs. the expert tumor outline
    training_curves.png     losses and validation AUROC for the main model
    failure_cases.png       missed tumors and false alarms of the main model
runs/<experiment>/seed<k>/
  config.json  history.csv  metrics.json  val_preds.csv  test_preds.csv  gradcam_test.csv  best.pt
```

The `.tex` tables use `booktabs` (`\usepackage{booktabs}`), which the CVPR template already loads.

**How the numbers are computed.**
- **Threshold:** the operating threshold is chosen on the *validation* set as the most
  specific threshold that still reaches ≥ 98% sensitivity. Missing a tumor is the costliest
  error. `metrics.json` also reports the test metrics at a plain 0.5 threshold, for reference.
- **Localization:** computed on tumor-positive test images only.
  - *IoU* is between the Grad-CAM map (thresholded at 0.5) and the expert mask.
  - *Pointing game* counts a hit when the Grad-CAM peak falls inside the mask (±8 px).
  - *Energy in mask* is the fraction of Grad-CAM mass inside the mask.

---

## 6. Repo layout

```
download_data.py     get BRISC (Zenodo -> Kaggle fallback, or --zip your_download.zip)
prepare_data.py      index + near-duplicate grouping + train/val split
train.py             train one experiment (any seeds)
run_all.py           run many experiments, then Grad-CAM + evaluation
gradcam_eval.py      localization check
evaluate.py          tables + figures
predict.py           demo on any image
notebooks/colab_train.ipynb
src/brisc/
  data.py            indexing, splitting, Dataset (image + mask transformed together)
  models.py          SmallCNN, ResNet-50, EfficientNet-B0, ViT-B/16, mask decoder
  losses.py          weighted BCE, focal loss, Dice loss
  trainer.py         training loop, early stopping, threshold selection, saving predictions
  hog_svm.py         classical baseline
  gradcam.py         Grad-CAM + IoU / pointing game
  metrics.py         all metrics + threshold picking
  experiments.py     every experiment's settings (edit hyperparameters here)
tests/make_fake_data.py   tiny synthetic dataset for testing without downloading
```

---

## 7. Troubleshooting

- **Training hangs or crashes at the first batch on Windows** → add `--workers 0`.
- **`CUDA out of memory`** → add `--batch-size 16` (or 8). ViT-B/16 needs the most memory.
- **Training uses the CPU even though I have an NVIDIA GPU** → you installed the CPU build of PyTorch. Uninstall it and reinstall the CUDA build:
  ```bash
  pip uninstall -y torch torchvision
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```
- **The Zenodo download is slow or fails** → the script falls back to Kaggle automatically. You can also download `brisc2025.zip` in a browser, then:
  ```bash
  python download_data.py --zip path/to/brisc2025.zip
  ```
- **I changed the data or the split** → rerun `python prepare_data.py`, then delete `runs/` before retraining. Old runs used the old split.
- **Testing the pipeline without downloading anything** →
  ```bash
  python tests/make_fake_data.py
  python prepare_data.py
  python run_all.py --quick --only B1_hog_svm B2_smallcnn
  ```
  Afterwards, delete `data/raw/fake_brisc` and rerun `prepare_data.py` before using the real data.
- **A teammate's results don't show up in the tables** → `git pull`, then check that their `runs/<exp>/seed*/metrics.json` exists.

---

## Dataset and citation

BRISC is released under **CC BY 4.0** for research and educational use. If you use it, cite:

> A. Fateh, Y. Rezvani, S. Moayedi, S. Rezvani, F. Fateh, M. Fateh, V. Abolghasemi.
> *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification.* arXiv:2506.14318, 2025.

This is a course project. It is **not** a medical device and must not be used for clinical decisions.
