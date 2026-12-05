"""
Baseline B4: Vision Transformer (ViT-B/16) fine-tuned - Brain Tumor Detection project
Instead of convolutions, a ViT cuts the image into 16x16-pixel patches and lets every
patch 'pay attention' to every other patch. Pretrained on ImageNet, fine-tuned on MRIs.
It is the slowest model here (~86M parameters).

Run:    python ViT/vit.py
        python ViT/vit.py --seeds 0 1 2 --batch-size 16      (lower batch size if memory runs out)
Output: vit_results.txt, vit_confusion_matrix.png, vit_gradcam.png
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
sys.path.insert(0, os.path.join(HERE, ".."))
from common import add_training_args, evaluate, load_data, train_network  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torchvision import models  # noqa: E402

p = add_training_args(argparse.ArgumentParser(), lr=5e-5)
args = p.parse_args()
args.img_size = 224  # this ViT only accepts 224x224 images


# THE MODEL
class ViT(nn.Module):
    """ImageNet ViT-B/16 with a 1-number head. The patch tokens going into the last
    transformer block are reshaped to a 14x14 map so Grad-CAM works like for the CNNs."""

    def __init__(self):
        super().__init__()
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)  # ~330 MB once
        self.vit.heads = nn.Linear(self.vit.hidden_dim, 1)

    def forward(self, x, with_seg=False):
        v, enc = self.vit, self.vit.encoder
        x = v._process_input(x)                                   # image -> 196 patch tokens
        cls = v.class_token.expand(x.shape[0], -1, -1)            # + 1 'summary' token
        x = enc.dropout(torch.cat([cls, x], dim=1) + enc.pos_embedding)
        x = enc.layers[:-1](x)                                    # first 11 transformer blocks
        b, n, c = x.shape
        s = int((n - 1) ** 0.5)
        f = x[:, 1:].transpose(1, 2).reshape(b, c, s, s)          # patches as a 14x14 map
        x = torch.cat([x[:, :1], f.flatten(2).transpose(1, 2)], dim=1)
        x = enc.ln(enc.layers[-1](x))                             # last block
        return v.heads(x[:, 0])[:, 0], None, f


# TRAIN + EVALUATE
d = load_data(args.data)
runs = [train_network(ViT, d, args, seed) for seed in args.seeds]
evaluate("vit", "ViT-B/16 (fine-tuned)", HERE, d, runs,
         f"{args.img_size}px, lr {args.lr}, up to {args.epochs} epochs, batch {args.batch_size}")
