"""
Model 2: Small CNN (trained from scratch) - Brain Tumor Detection project
A small convolutional neural network that learns only from our MRI scans.
It slides small filters over the image to find edges, then blobs, then shapes,
and ends with one 'tumor' score.

Run:    python "Small CNN/small_cnn.py"            (takes ~1 minute)
        python "Small CNN/small_cnn.py" --epochs 15
Output (in Results/): small_cnn_results.txt, small_cnn_confusion_matrix.png
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
RESULTS = os.path.join(HERE, "..", "Results")     # every model saves its results here
os.makedirs(RESULTS, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=10, help="passes over the training images")
p.add_argument("--lr", type=float, default=1e-3, help="learning rate")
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


def to_tensor(images):  # uint8 0-255 -> float 0-1, shape (N, 1, H, W)
    return torch.from_numpy(images).float().div(255).unsqueeze(1).to(device)


# THE MODEL
class SmallCNN(nn.Module):
    """4 blocks of (conv -> batch norm -> ReLU -> max-pool). Each block halves the image
    and looks for bigger patterns. Then average everything into one 'tumor' score."""

    def __init__(self):
        super().__init__()
        layers, c_in = [], 1
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, 1)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))[:, 0]


# TRAIN
model = SmallCNN().to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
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
np.save(os.path.join(RESULTS, "small_cnn_predictions.npy"), y_pred)  # used by make_charts.py


# EVALUATION + REPORT
tp = int(((y_pred == 1) & (y_test == 1)).sum()); tn = int(((y_pred == 0) & (y_test == 0)).sum())
fp = int(((y_pred == 1) & (y_test == 0)).sum()); fn = int(((y_pred == 0) & (y_test == 1)).sum())
accuracy = (tp + tn) / len(y_test)
precision = tp / max(tp + fp, 1)        # of the scans we said "tumor", how many really had one
recall = tp / max(tp + fn, 1)           # of the real tumors, how many we caught
specificity = tn / max(tn + fp, 1)      # of the healthy scans, how many we cleared
f1 = 2 * precision * recall / max(precision + recall, 1e-12)

lines = [
    f"Small CNN results ({args.epochs} epochs, lr {args.lr}, trained from scratch)",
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
with open(os.path.join(RESULTS, "small_cnn_results.txt"), "w") as f:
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
ax.set_title(f"Small CNN (accuracy = {accuracy:.3f})")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "small_cnn_confusion_matrix.png"), dpi=150)
print("\nSaved -> Results/small_cnn_results.txt and Results/small_cnn_confusion_matrix.png")
