"""Shared helpers for the revision runs: seeding, losses and run logs."""
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------- seeding
def seed_everything(seed, deterministic=False):
    """Seed Python, NumPy and PyTorch. deterministic=True also fixes cuDNN
    algorithms (reproducible, but slower)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """DataLoader worker_init_fn: the SAM2 datasets flip with Python's
    `random`, which is not seeded per worker by default."""
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def loader_generator(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ------------------------------------------------------------------ losses
def structure_loss(pred, mask):
    """Verbatim copy of the loss in SAM2-UNet / SAM2-UNeXT (pinned commits).

    Note: `reduce='none'` is a legacy argument that PyTorch interprets as
    mean reduction, so the BCE term is NOT edge-weighted; only the IoU term
    is. Kept unchanged so that new runs match the original ones.
    """
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def bce_dice_loss(logits, target, smooth=1.0):
    """BCE + Dice, identical to the original UNet loss (BCELoss on sigmoid +
    batch-level Dice) but computed from logits for numerical stability."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits).reshape(-1)
    t = target.reshape(-1)
    inter = (p * t).sum()
    dice = 1 - (2.0 * inter + smooth) / (p.sum() + t.sum() + smooth)
    return bce + dice


LOSSES = {"structure": structure_loss, "bcedice": bce_dice_loss}


# ---------------------------------------------------------------- run logs
def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def dir_with_sep(path):
    """The SAM2 datasets build paths as root + filename, so roots need a
    trailing separator."""
    return os.path.join(path, "")


def check_pairs(image_dir, mask_dir, exts=(".png", ".jpg")):
    """Images and masks are paired by sorted order; make sure names match."""
    imgs = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(exts))
    msks = sorted(f for f in os.listdir(mask_dir) if f.lower().endswith(".png"))
    stem = lambda f: os.path.splitext(f)[0]
    if [stem(f) for f in imgs] != [stem(f) for f in msks]:
        raise RuntimeError(f"Image and mask names differ between {image_dir} and {mask_dir}")
    return len(imgs)
