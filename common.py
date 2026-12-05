"""
Shared code used by every model script, so each model file only has to describe its model.

    load_data()          read "BRISC Data/brisc_prepped.npz"
    split_validation()   hold out 15% of the training set (to pick the best epoch + threshold)
    add_training_args()  the settings every neural network script accepts
    train_network()      training loop for the neural networks (+ Grad-CAM check)
    evaluate()           metrics, report card (.txt), confusion matrix (.png), results (.json)
"""
import copy
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))  # the repo folder
DATA = os.path.join(ROOT, "BRISC Data", "brisc_prepped.npz")
TARGET_SENSITIVITY = 0.98  # we would rather raise a false alarm than miss a tumor


# --------------------------------------------------------------------------- #
# DATA
# --------------------------------------------------------------------------- #
def load_data(path=DATA):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Run: python \"BRISC Data/brisc_prep.py\" (see README)")
    d = dict(np.load(path, allow_pickle=True))
    print(f"Train: {d['X_train'].shape} | Test: {d['X_test'].shape} | "
          f"tumor / no tumor in test: {d['y_test'].sum()} / {(d['y_test'] == 0).sum()}")
    return d


def split_validation(y, groups=None, frac=0.15, seed=0):
    """Stratified split of the training indices into (train, validation), keeping
    near-duplicate groups together. Same seed for every model, so they are all tuned
    on the same validation images."""
    rng = np.random.default_rng(seed)
    groups = np.arange(len(y)) if groups is None else groups
    va = []
    for k in (0, 1):
        n_val = max(1, int(round((y == k).sum() * frac)))
        picked = []
        for g in rng.permutation(np.unique(groups[y == k])):
            if len(picked) >= n_val:
                break
            picked.extend(np.where(groups == g)[0])
        va.extend(picked)
    va = np.unique(va)
    return rng.permutation(np.setdiff1d(np.arange(len(y)), va)), va


# --------------------------------------------------------------------------- #
# METRICS
# --------------------------------------------------------------------------- #
def auroc(y, s):
    """Chance that a random tumor scan gets a higher score than a random healthy scan."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def pick_threshold(y, s, target=TARGET_SENSITIVITY):
    """Highest threshold that still catches >= target of the tumors (on validation)."""
    for t in np.sort(np.unique(s))[::-1]:
        if (s[y == 1] >= t).mean() >= target:
            return float(t)
    return float(s.min())


def binary_metrics(y, s, thr):
    p = (s >= thr).astype(int)
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)            # tumors we caught
    spec = tn / max(tn + fp, 1)            # healthy scans we correctly cleared
    prec = tp / max(tp + fp, 1)            # of the scans we flagged, how many really had a tumor
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    return {"sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1,
            "balanced_accuracy": (sens + spec) / 2, "accuracy": (tp + tn) / len(y),
            "auroc": auroc(y, s), "tp": tp, "tn": tn, "fp": fp, "fn": fn, "threshold": thr}


# --------------------------------------------------------------------------- #
# NEURAL NETWORK TRAINING
# --------------------------------------------------------------------------- #
def add_training_args(p, epochs=20, lr=3e-4, batch_size=32, img_size=224):
    p.add_argument("--epochs", type=int, default=epochs)
    p.add_argument("--lr", type=float, default=lr, help="learning rate")
    p.add_argument("--batch-size", type=int, default=batch_size)
    p.add_argument("--img-size", type=int, default=img_size, help="images are resized to this before the network")
    p.add_argument("--patience", type=int, default=6, help="stop after this many epochs without improvement")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="e.g. --seeds 0 1 2 for mean +- std")
    p.add_argument("--no-aug", action="store_true", help="turn off data augmentation")
    p.add_argument("--unweighted", action="store_true", help="plain loss (no extra weight on the smaller class)")
    p.add_argument("--focal", action="store_true", help="focal loss instead of weighted cross-entropy")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available)")
    p.add_argument("--data", default=DATA)
    return p


def get_device(name=None):
    import torch
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet colors (pretrained models expect these)


def make_batch(X, M, size, device, augment=False):
    """uint8 grayscale images (+ masks) -> normalized 3-channel tensors on the device.
    Augmentation = random zoom (80-100%), rotation (+-15 deg), left-right flip,
    brightness/contrast jitter. The mask gets the exact same zoom/rotation/flip."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(X).float().div(255)[:, None].to(device)
    m = torch.from_numpy(M.astype(np.float32))[:, None].to(device)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    m = F.interpolate(m, size=(size, size), mode="nearest")
    if augment:
        b = x.shape[0]
        zoom = torch.sqrt(torch.empty(b, device=device).uniform_(0.8, 1.0))
        ang = torch.empty(b, device=device).uniform_(-15, 15) * np.pi / 180
        flip = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
        shift = (1 - zoom)[:, None] * torch.empty(b, 2, device=device).uniform_(-1, 1)
        theta = torch.stack([
            torch.stack([zoom * torch.cos(ang) * flip, -zoom * torch.sin(ang), shift[:, 0]], 1),
            torch.stack([zoom * torch.sin(ang) * flip, zoom * torch.cos(ang), shift[:, 1]], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
        m = F.grid_sample(m, grid, mode="nearest", align_corners=False)
        bright = torch.empty(b, 1, 1, 1, device=device).uniform_(0.8, 1.2)
        contrast = torch.empty(b, 1, 1, 1, device=device).uniform_(0.8, 1.2)
        avg = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - avg) * contrast + avg * bright).clamp(0, 1)
    x = x.repeat(1, 3, 1, 1)
    mean = torch.tensor(MEAN, device=device)[None, :, None, None]
    std = torch.tensor(STD, device=device)[None, :, None, None]
    return (x - mean) / std, m


def predict(model, X, size, device, batch=64):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x, _ = make_batch(X[i:i + batch], np.zeros_like(X[i:i + batch], bool), size, device)
            logits, _, _ = model(x)
            out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out)


def gradcam(model, x):
    """Grad-CAM: which pixels pushed the 'tumor' score up? Returns maps in [0, 1]."""
    import torch
    import torch.nn.functional as F
    model.eval()
    with torch.enable_grad():
        logits, _, feats = model(x)
        grads = torch.autograd.grad(logits.sum(), feats)[0]
    cam = F.relu((grads.mean(dim=(2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    lo = cam.flatten(1).min(1)[0][:, None, None]
    hi = cam.flatten(1).max(1)[0][:, None, None]
    return ((cam - lo) / (hi - lo + 1e-8)).detach()


def localization(model, d, size, device, batch=16):
    """On test scans that have a tumor: does Grad-CAM land on the expert's tumor outline?
      IoU            overlap between the hot area (CAM >= 0.5) and the tumor mask
      pointing game  is the single hottest pixel inside the tumor (8 px tolerance)?
      energy         share of all the CAM heat that falls inside the tumor"""
    import torch
    import torch.nn.functional as F
    idx = np.where((d["y_test"] == 1) & (d["M_test"].reshape(len(d["y_test"]), -1).any(1)))[0]
    iou, hit, energy, examples = [], [], [], None
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        x, m = make_batch(d["X_test"][j], d["M_test"][j], size, device)
        cam, m = gradcam(model, x), m[:, 0]
        hot = (cam >= 0.5).float()
        iou.append(((hot * m).flatten(1).sum(1) / ((hot + m) > 0).float().flatten(1).sum(1).clamp(min=1)).cpu())
        near = F.max_pool2d(m[:, None], 17, stride=1, padding=8)[:, 0]
        hit.append(near.flatten(1).gather(1, cam.flatten(1).argmax(1, keepdim=True))[:, 0].cpu())
        energy.append(((cam * m).flatten(1).sum(1) / cam.flatten(1).sum(1).clamp(min=1e-8)).cpu())
        if examples is None:
            examples = (x[:6, 0].cpu().numpy(), m[:6].cpu().numpy(), cam[:6].cpu().numpy())
    cat = lambda v: float(torch.cat(v).mean()) if v else float("nan")  # noqa: E731
    return {"iou": cat(iou), "pointing_game": cat(hit), "energy_in_mask": cat(energy)}, examples


def train_network(make_model, d, args, seed, mask_weight=0.0):
    """Train one network with one random seed. mask_weight > 0 adds the Dice loss on the
    tumor mask (our main idea). Returns validation/test scores and the localization check."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device(args.device)
    tr, va = split_validation(d["y_train"], d.get("group_train"))
    X, M, y = d["X_train"], d["M_train"], d["y_train"]
    model = make_model().to(device)
    print(f"\n[seed {seed}] device={device} | train {len(tr)} | validation {len(va)} | test {len(d['y_test'])}")

    # loss: give the smaller class (no tumor) as much total weight as the bigger one
    n_pos, n_neg = y[tr].sum(), (y[tr] == 0).sum()
    w_pos, w_neg = (len(tr) / (2 * n_pos), len(tr) / (2 * n_neg)) if not args.unweighted else (1.0, 1.0)

    def cls_loss(logits, t):
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        if args.focal:  # focal loss: focus on the images the model still gets wrong
            bce = bce * (1 - torch.exp(-bce)) ** 2 * 4
        return (bce * torch.where(t > 0, w_pos, w_neg)).mean()

    def dice_loss(seg_logits, m):  # 1 - overlap between predicted and true tumor mask
        p, m = torch.sigmoid(seg_logits).flatten(1), m.flatten(1)
        return (1 - (2 * (p * m).sum(1) + 1) / (p.sum(1) + m.sum(1) + 1)).mean()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(tr) / args.batch_size))
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(  # 1 warm-up epoch, then cosine decay
        opt, lambda s: (s + 1) / steps_per_epoch if s < steps_per_epoch
        else 0.5 * (1 + np.cos(np.pi * (s - steps_per_epoch) / max(1, total - steps_per_epoch))))

    best, best_auc, bad, history = None, -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        order = np.random.permutation(tr)
        for i in range(0, len(order), args.batch_size):
            j = order[i:i + args.batch_size]
            if len(j) < 2:
                continue
            x, m = make_batch(X[j], M[j], args.img_size, device, augment=not args.no_aug)
            t = torch.from_numpy(y[j].astype(np.float32)).to(device)
            logits, seg, _ = model(x, with_seg=mask_weight > 0)
            loss = cls_loss(logits, t)
            if seg is not None:
                loss = loss + mask_weight * dice_loss(seg, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        val_auc = auroc(y[va], predict(model, X[va], args.img_size, device))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_auroc": val_auc})
        star = ""
        if val_auc > best_auc + 1e-5:
            best, best_auc, bad, star = copy.deepcopy(model.state_dict()), val_auc, 0, "  *best"
        else:
            bad += 1
        print(f"  epoch {epoch:2d}  loss {np.mean(losses):.4f}  validation AUROC {val_auc:.4f}  "
              f"({time.time() - t0:.0f}s){star}")
        if bad >= args.patience:
            print(f"  stopping early: no improvement for {args.patience} epochs")
            break

    model.load_state_dict(best)
    val_scores = predict(model, X[va], args.img_size, device)
    test_scores = predict(model, d["X_test"], args.img_size, device)
    thr = pick_threshold(y[va], val_scores)
    loc, examples = localization(model, d, args.img_size, device)
    return {"seed": seed, "threshold": thr, "test_scores": test_scores, "history": history,
            "n_train": len(tr), "n_val": len(va), "localization": loc, "cam_examples": examples}


# --------------------------------------------------------------------------- #
# REPORT CARD
# --------------------------------------------------------------------------- #
METRICS = [("sensitivity", "Sensitivity (tumors caught)"), ("specificity", "Specificity (healthy cleared)"),
           ("precision", "Precision"), ("f1", "F1"), ("balanced_accuracy", "Balanced accuracy"),
           ("accuracy", "Accuracy"), ("auroc", "AUROC")]


def evaluate(name, title, folder, d, runs, settings):
    """Write <name>_results.txt, <name>_results.json and <name>_confusion_matrix.png
    (plus <name>_gradcam.png for neural networks) into the model's folder."""
    y = d["y_test"]
    per_seed = [binary_metrics(y, r["test_scores"], r["threshold"]) for r in runs]
    seeds = [r["seed"] for r in runs]
    r0, m0 = runs[0], per_seed[0]
    pred0 = (r0["test_scores"] >= r0["threshold"]).astype(int)

    lines = [f"{title} results",
             f"Seeds: {' '.join(map(str, seeds))} | Train: {r0['n_train']} | Validation: {r0['n_val']} | Test: {len(y)}",
             f"Settings: {settings}",
             f"Threshold picked on the validation images to catch >= {TARGET_SENSITIVITY:.0%} of tumors",
             "",
             f"{'Metric':<32}{'Mean':>8}{'Std':>8}" + "".join(f"{'seed ' + str(s):>9}" for s in seeds)]
    for key, label in METRICS:
        v = np.array([m[key] for m in per_seed])
        std = f"{v.std(ddof=1):8.3f}" if len(v) > 1 else f"{'-':>8}"
        lines.append(f"{label:<32}{v.mean():8.3f}{std}" + "".join(f"{x:9.3f}" for x in v))

    lines += ["", f"Confusion matrix (seed {seeds[0]}):      predicted tumor   predicted no tumor",
              f"  true tumor              {m0['tp']:>15}   {m0['fn']:>18}",
              f"  true no tumor           {m0['fp']:>15}   {m0['tn']:>18}"]

    def rate(mask, want):
        n = mask.sum()
        return f"{(pred0[mask] == want).mean():.3f} ({(pred0[mask] == want).sum()}/{n})" if n else "-"

    lines += ["", f"Sensitivity by tumor type (seed {seeds[0]}):"]
    for t in ("glioma", "meningioma", "pituitary"):
        lines.append(f"  {t:<12}{rate(d['tumor_test'] == t, 1)}")
    lines += [f"Sensitivity by MRI plane (seed {seeds[0]}):"]
    for pl in ("axial", "coronal", "sagittal"):
        lines.append(f"  {pl:<12}{rate((d['plane_test'] == pl) & (y == 1), 1)}")
    lines += [f"Specificity by MRI plane (seed {seeds[0]}):"]
    for pl in ("axial", "coronal", "sagittal"):
        lines.append(f"  {pl:<12}{rate((d['plane_test'] == pl) & (y == 0), 0)}")

    if r0.get("localization"):
        lines += ["", "Does the model look at the tumor? (Grad-CAM vs. expert mask, test scans with a tumor)"]
        for key, label in (("iou", "Overlap (IoU)"), ("pointing_game", "Pointing game hit rate"),
                           ("energy_in_mask", "Share of heat inside tumor")):
            v = np.array([r["localization"][key] for r in runs])
            lines.append(f"  {label:<30}{v.mean():.3f}" + (f" +- {v.std(ddof=1):.3f}" if len(v) > 1 else ""))

    missed = d["files_test"][(y == 1) & (pred0 == 0)]
    alarms = d["files_test"][(y == 0) & (pred0 == 1)]
    lines += ["", f"Missed tumors (seed {seeds[0]}): {len(missed)}"] + [f"  {f}" for f in missed[:10]]
    lines += [f"False alarms (seed {seeds[0]}): {len(alarms)}"] + [f"  {f}" for f in alarms[:10]]

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(folder, f"{name}_results.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(folder, f"{name}_results.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "title": title, "settings": settings, "seeds": seeds,
                   "metrics": per_seed, "localization": [r.get("localization") for r in runs],
                   "test_scores": [r["test_scores"].round(5).tolist() for r in runs],
                   "y_test": y.tolist(), "history": [r.get("history") for r in runs]}, f)
    saved = [f"{name}_results.txt", f"{name}_results.json"]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cm = np.array([[m0["tp"], m0["fn"]], [m0["fp"], m0["tn"]]])
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=14,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["tumor", "no tumor"])
        ax.set_yticks([0, 1], ["tumor", "no tumor"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title}\nsens {m0['sensitivity']:.3f}  spec {m0['specificity']:.3f}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, f"{name}_confusion_matrix.png"), dpi=150)
        plt.close(fig)
        saved.append(f"{name}_confusion_matrix.png")

        if r0.get("cam_examples") is not None:
            img, msk, cam = r0["cam_examples"]
            n = len(img)
            fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.5), squeeze=False)
            for k in range(n):
                a = axes[0, k]
                a.imshow(img[k], cmap="gray")
                a.imshow(cam[k], cmap="jet", alpha=0.4, vmin=0, vmax=1)
                a.contour(msk[k], levels=[0.5], colors="white", linewidths=1)
                a.axis("off")
            fig.suptitle(f"{title}: Grad-CAM (color) vs. tumor outline (white)", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(folder, f"{name}_gradcam.png"), dpi=150)
            plt.close(fig)
            saved.append(f"{name}_gradcam.png")

        # FAILURE CASES: the most confident missed tumors and false alarms (seed 0)
        s0 = r0["test_scores"]
        fn = np.where((y == 1) & (pred0 == 0))[0]
        fp = np.where((y == 0) & (pred0 == 1))[0]
        fn, fp = fn[np.argsort(s0[fn])][:6], fp[np.argsort(-s0[fp])][:6]
        if len(fn) or len(fp):
            n = max(len(fn), len(fp))
            fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 6.2), squeeze=False)
            for row, (idx, what) in enumerate(((fn, "Missed tumor"), (fp, "False alarm"))):
                for k in range(n):
                    a = axes[row, k]
                    a.axis("off")
                    if k < len(idx):
                        i = idx[k]
                        a.imshow(d["X_test"][i], cmap="gray")
                        if d["M_test"][i].any():
                            a.contour(d["M_test"][i], levels=[0.5], colors="red", linewidths=1)
                        a.set_title(f"{what}\n{d['tumor_test'][i]}, {d['plane_test'][i]}\n"
                                    f"score {s0[i]:.2f}", fontsize=7)
            fig.suptitle(f"{title}: failure cases (red = expert tumor outline), "
                         f"threshold {r0['threshold']:.2f}", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(folder, f"{name}_failures.png"), dpi=150)
            plt.close(fig)
            saved.append(f"{name}_failures.png")
    except ImportError:
        pass
    print("\nSaved -> " + ", ".join(saved))
