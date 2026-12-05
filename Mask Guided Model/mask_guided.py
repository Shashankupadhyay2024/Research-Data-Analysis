"""
OUR MODEL: mask-guided EfficientNet-B0 - Brain Tumor Detection project
An ImageNet-pretrained EfficientNet-B0 that gives one 'tumor' score, plus a small
extra decoder that, during training only, has to draw the tumor outline (BRISC's
expert masks). Drawing the tumor forces the network to look at the tumor itself.
The decoder is thrown away at test time, so the final model is as fast as a plain one.

Loss = weighted cross-entropy (tumor or not) + 0.5 x Dice loss (how well the drawn mask
matches the real one). Healthy scans get an empty mask, so 'draw nothing' is the answer.

Run:    python "Mask Guided Model/mask_guided.py"                       (main model)
        python "Mask Guided Model/mask_guided.py" --seeds 0 1 2
Same script for the ablations (each saves its own results file):
        --no-mask              plain EfficientNet-B0, no mask decoder
        --backbone resnet50    ResNet-50 + mask decoder
        --no-pretrain          start from random weights instead of ImageNet
        --unweighted / --focal / --no-aug    (loss and augmentation ablations)
Output: <name>_results.txt, <name>_confusion_matrix.png, <name>_gradcam.png
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
sys.path.insert(0, os.path.join(HERE, ".."))
from common import add_training_args, evaluate, load_data, train_network  # noqa: E402

import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision import models  # noqa: E402

p = add_training_args(argparse.ArgumentParser())
p.add_argument("--backbone", choices=["efficientnet_b0", "resnet50"], default="efficientnet_b0")
p.add_argument("--no-mask", action="store_true", help="train without the mask decoder")
p.add_argument("--mask-weight", type=float, default=0.5, help="how much the Dice loss counts")
p.add_argument("--no-pretrain", action="store_true", help="random starting weights instead of ImageNet")
args = p.parse_args()
if args.lr == 3e-4 and args.backbone == "resnet50":
    args.lr = 1e-4  # ResNet-50 prefers a smaller learning rate
if args.no_pretrain and args.lr in (3e-4, 1e-4):
    args.lr = 1e-3  # random weights need a bigger learning rate


# THE MODEL
class MaskDecoder(nn.Module):
    """Small decoder: blows the 7x7 feature maps back up (x2, x2, x2) and draws a tumor mask."""

    def __init__(self, in_ch):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        self.blocks = nn.ModuleList([block(in_ch, 256), block(256, 128), block(128, 64), block(64, 32)])
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, f, size):
        x = self.blocks[0](f)
        for blk in self.blocks[1:]:
            x = blk(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return F.interpolate(self.out(x), size=size, mode="bilinear", align_corners=False)


class MaskGuided(nn.Module):
    """Pretrained backbone -> average pool -> 1 'tumor' score, (+ mask decoder while training)."""

    def __init__(self):
        super().__init__()
        if args.backbone == "efficientnet_b0":
            w = None if args.no_pretrain else models.EfficientNet_B0_Weights.IMAGENET1K_V1
            self.body, ch = models.efficientnet_b0(weights=w).features, 1280
        else:
            w = None if args.no_pretrain else models.ResNet50_Weights.IMAGENET1K_V2
            r = models.resnet50(weights=w)
            self.body, ch = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                                          r.layer1, r.layer2, r.layer3, r.layer4), 2048
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(ch, 1))
        self.decoder = None if args.no_mask else MaskDecoder(ch)

    def forward(self, x, with_seg=False):
        f = self.body(x)                                     # feature maps (used by Grad-CAM)
        logit = self.head(f.mean(dim=(2, 3)))[:, 0]
        seg = self.decoder(f, x.shape[-2:]) if (with_seg and self.decoder is not None) else None
        return logit, seg, f


# NAME THIS RUN (so ablations don't overwrite the main results)
name = {"efficientnet_b0": "effnet", "resnet50": "resnet50"}[args.backbone] + ("" if args.no_mask else "_mask")
title = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50"}[args.backbone] + \
        ("" if args.no_mask else " + mask head")
for flag, tag, words in (("no_pretrain", "_nopretrain", "no pretraining"), ("unweighted", "_unweighted", "unweighted loss"),
                         ("focal", "_focal", "focal loss"), ("no_aug", "_noaug", "no augmentation")):
    if getattr(args, flag):
        name, title = name + tag, title + f", {words}"

# TRAIN + EVALUATE
d = load_data(args.data)
mask_weight = 0.0 if args.no_mask else args.mask_weight
runs = [train_network(MaskGuided, d, args, seed, mask_weight=mask_weight) for seed in args.seeds]
evaluate(name, title, HERE, d, runs,
         f"{args.img_size}px, lr {args.lr}, up to {args.epochs} epochs, batch {args.batch_size}, "
         f"mask weight {mask_weight}")
