"""
Baseline B2: Small CNN trained from scratch - Brain Tumor Detection project
A small convolutional network with no pretraining (it only ever sees our MRI
scans). Shows how far you get without borrowing knowledge from ImageNet.

Run:    python "Small CNN/small_cnn.py"
        python "Small CNN/small_cnn.py" --seeds 0 1 2 --epochs 30
Output: small_cnn_results.txt, small_cnn_confusion_matrix.png, small_cnn_gradcam.png
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
sys.path.insert(0, os.path.join(HERE, ".."))
from common import add_training_args, evaluate, load_data, train_network  # noqa: E402

import torch.nn as nn  # noqa: E402

p = add_training_args(argparse.ArgumentParser(), epochs=30, lr=1e-3, img_size=128)
args = p.parse_args()


# THE MODEL
class SmallCNN(nn.Module):
    """
    4 blocks of: conv -> batch norm -> ReLU (twice), then max-pool (halves the image).
    Each block looks for bigger patterns than the one before (edges -> blobs -> shapes).
    Then: average over the whole image -> one number (the 'tumor' score).
    """

    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_in, 1))

    def forward(self, x, with_seg=False):
        f = self.features(x)                         # feature maps (used by Grad-CAM)
        logit = self.head(f.mean(dim=(2, 3)))[:, 0]  # global average pool -> score
        return logit, None, f


# TRAIN + EVALUATE
d = load_data(args.data)
runs = [train_network(SmallCNN, d, args, seed) for seed in args.seeds]
evaluate("small_cnn", "Small CNN (from scratch)", HERE, d, runs,
         f"{args.img_size}px, lr {args.lr}, up to {args.epochs} epochs, batch {args.batch_size}")
