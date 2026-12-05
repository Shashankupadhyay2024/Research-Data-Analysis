"""
Baseline B3: ResNet-50 fine-tuned - Brain Tumor Detection project
A ResNet-50 that was pretrained on ImageNet (1.2M everyday photos), with its last
layer swapped for a single 'tumor' score, then fine-tuned on our MRI scans.
This is the standard transfer-learning approach (same backbone the BRISC paper used).

Run:    python ResNet50/resnet50.py
        python ResNet50/resnet50.py --seeds 0 1 2
Output: resnet50_results.txt, resnet50_confusion_matrix.png, resnet50_gradcam.png
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
sys.path.insert(0, os.path.join(HERE, ".."))
from common import add_training_args, evaluate, load_data, train_network  # noqa: E402

import torch.nn as nn  # noqa: E402
from torchvision import models  # noqa: E402

p = add_training_args(argparse.ArgumentParser(), lr=1e-4)
args = p.parse_args()


# THE MODEL
class ResNet50(nn.Module):
    """ImageNet ResNet-50 body (50 layers with 'skip connections') + a new 1-number head."""

    def __init__(self):
        super().__init__()
        r = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)  # downloads ~100 MB once
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1))

    def forward(self, x, with_seg=False):
        f = self.body(x)                             # 2048 feature maps, 7x7 (used by Grad-CAM)
        logit = self.head(f.mean(dim=(2, 3)))[:, 0]
        return logit, None, f


# TRAIN + EVALUATE
d = load_data(args.data)
runs = [train_network(ResNet50, d, args, seed) for seed in args.seeds]
evaluate("resnet50", "ResNet-50 (fine-tuned)", HERE, d, runs,
         f"{args.img_size}px, lr {args.lr}, up to {args.epochs} epochs, batch {args.batch_size}")
