"""
Model 3: EfficientNet-B0 (pretrained) - Brain Tumor Detection project
EfficientNet-B0 already learned to see edges, textures and shapes from 1.2 million
everyday photos (ImageNet). We swap its last layer for one 'tumor' score and
fine-tune it on our MRI scans. Borrowing that knowledge = high accuracy, few epochs.

Run:    python EfficientNet/efficientnet.py        (takes ~1 minute; downloads 20 MB of weights once)
        python EfficientNet/efficientnet.py --epochs 8
Output (in Results/): efficientnet_results.txt, efficientnet_confusion_matrix.png
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
RESULTS = os.path.join(HERE, "..", "Results")     # every model saves its results here
os.makedirs(RESULTS, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=5, help="passes over the training images")
p.add_argument("--lr", type=float, default=3e-4, help="learning rate")
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default=os.path.join(HERE, "..", "BRISC Data", "brisc_prepped.npz"))
args = p.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# LOAD THE PREPPED DATA
d = np.load(args.data, allow_pickle=True)
X_train, X_test, y_train, y_test = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
print(f"Train: {X_train.shape} | Test: {X_test.shape} | device: {device}")


MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)  # ImageNet colors,
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)   # what the model expects


def to_tensor(images):  # uint8 grayscale -> 3 identical color channels, normalized like ImageNet
    x = torch.from_numpy(images).float().div(255).unsqueeze(1).to(device)
    return (x.repeat(1, 3, 1, 1) - MEAN) / STD


# THE MODEL
def make_model():
    """Pretrained EfficientNet-B0 with its 1000-class ImageNet layer replaced by 1 'tumor' score."""
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 1))
    return m


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = make_model()

    def forward(self, x):
        return self.net(x)[:, 0]


# TRAIN
model = Model().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
# about 4 tumor scans for every healthy one, so count each healthy scan more
pos_weight = torch.tensor((y_train == 0).sum() / y_train.sum(), dtype=torch.float32, device=device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

t0 = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    order, losses = np.random.permutation(len(X_train)), []
    for i in range(0, len(order), args.batch_size):
        j = order[i:i + args.batch_size]
        x, t = to_tensor(X_train[j]), torch.from_numpy(y_train[j]).float().to(device)
        if np.random.rand() < 0.5:
            x = x.flip(3)                    # random left-right flip (a brain scan mirrored is still a brain scan)
        loss = loss_fn(model(x), t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"  epoch {epoch:2d}  loss {np.mean(losses):.4f}")
train_time = time.time() - t0


# PREDICT (score > 0.5 means "tumor")
model.eval()
with torch.no_grad():
    scores = torch.cat([torch.sigmoid(model(to_tensor(X_test[i:i + 64]))) for i in range(0, len(X_test), 64)])
y_pred = (scores.cpu().numpy() > 0.5).astype(int)
np.save(os.path.join(RESULTS, "efficientnet_predictions.npy"), y_pred)  # used by make_charts.py


# EVALUATION + REPORT
tp = int(((y_pred == 1) & (y_test == 1)).sum()); tn = int(((y_pred == 0) & (y_test == 0)).sum())
fp = int(((y_pred == 1) & (y_test == 0)).sum()); fn = int(((y_pred == 0) & (y_test == 1)).sum())
accuracy = (tp + tn) / len(y_test)
precision = tp / max(tp + fp, 1)        # of the scans we said "tumor", how many really had one
recall = tp / max(tp + fn, 1)           # of the real tumors, how many we caught
specificity = tn / max(tn + fp, 1)      # of the healthy scans, how many we cleared
f1 = 2 * precision * recall / max(precision + recall, 1e-12)

lines = [
    f"EfficientNet-B0 results ({args.epochs} epochs, lr {args.lr}, pretrained on ImageNet)",
    f"Train images: {len(y_train)} | Test images: {len(y_test)} | Training time: {train_time:.0f}s",
    "",
    f"Tumors found:      {y_pred.sum()} of {len(y_test)} test scans (really: {y_test.sum()})",
    "",
    f"Accuracy:          {accuracy:.4f}",
    f"Precision:         {precision:.4f}",
    f"Recall:            {recall:.4f}   (tumors caught)",
    f"Specificity:       {specificity:.4f}   (healthy scans cleared)",
    f"F1:                {f1:.4f}",
    "",
    f"Missed tumors: {fn} | False alarms: {fp}",
    "Tumors caught by type:",
]
for t in ("glioma", "meningioma", "pituitary"):
    m = d["tumor_test"] == t
    lines.append(f"  {t:<12}{(y_pred[m] == 1).sum()} / {m.sum()}")

report = "\n".join(lines)
print("\n" + report)
with open(os.path.join(RESULTS, "efficientnet_results.txt"), "w") as f:
    f.write(report + "\n")


# CONFUSION MATRIX PLOT
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

cm = np.array([[tp, fn], [fp, tn]])
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, v, ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["tumor", "no tumor"])
ax.set_yticks([0, 1], ["tumor", "no tumor"])
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"EfficientNet-B0 (accuracy = {accuracy:.3f})")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "efficientnet_confusion_matrix.png"), dpi=150)
print("\nSaved -> Results/efficientnet_results.txt and Results/efficientnet_confusion_matrix.png")
