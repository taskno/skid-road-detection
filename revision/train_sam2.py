"""Train SAM2-UNet or SAM2-UNeXT with the developers' recipe (pinned commits
SAM2-UNet 5be42a1, SAM2-UNeXT 1a5e8ea), adding only:
  * --seed (seeds Python/NumPy/PyTorch and the data-loader workers),
  * --loss structure (original) | bcedice (shared-loss ablation),
  * a training log with per-epoch loss, runtime and parameter counts.
Everything else (dataset, resizing, flips, AdamW, cosine schedule, fixed
epochs, checkpoint every 5 epochs) is copied from the submodules' train.py.

Run one architecture per process: both submodules ship a package called
`sam2` and a module called `dataset`.
"""
import argparse
import os
import sys
import time

import torch
import torch.optim as opt
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from revision.common import (LOSSES, check_pairs, dir_with_sep, loader_generator,  # noqa: E402
                             seed_everything, seed_worker, write_json)

DEFAULTS = {  # from the pinned train.sh / train.py
    "sam2unet": dict(size=352, lr=1e-3, batch_size=12, prefix="SAM2-UNet"),
    "sam2unext": dict(size=1024, lr=2e-4, batch_size=1, prefix="SAM2-UNeXT"),
}


def build_model(arch, repo, hiera_path, dinov2_path=None):
    sys.path.insert(0, os.path.abspath(repo))
    if arch == "sam2unet":
        from SAM2UNet import SAM2UNet
        return SAM2UNet(hiera_path)
    from SAM2UNeXT import SAM2UNeXT
    return SAM2UNeXT(hiera_path, dinov2_path)


def main(a):
    d = DEFAULTS[a.arch]
    lr = a.lr if a.lr is not None else d["lr"]
    bs = a.batch_size if a.batch_size is not None else d["batch_size"]
    seed_everything(a.seed, a.deterministic)
    n = check_pairs(a.train_image_path, a.train_mask_path)

    model = build_model(a.arch, a.repo, a.hiera_path, a.dinov2_path)
    sys.path.insert(0, os.path.abspath(a.repo))
    from dataset import FullDataset  # identical in both submodules

    dataset = FullDataset(dir_with_sep(a.train_image_path), dir_with_sep(a.train_mask_path),
                          d["size"], mode="train")
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=a.num_workers,
                        worker_init_fn=seed_worker, generator=loader_generator(a.seed))
    device = torch.device("cuda")
    model.to(device)
    # NB: like the original scripts, model.train() is never called. build_sam2()
    # leaves the frozen Hiera trunk in eval mode; calling train() would change that.
    n_all = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{a.arch}: {n_trainable / 1e6:.2f} M trainable of {n_all / 1e6:.1f} M parameters; "
          f"lr {lr}, batch {bs}, {a.epoch} epochs, loss {a.loss}, seed {a.seed}, {n} tiles")

    optim = opt.AdamW([{"params": model.parameters(), "initia_lr": lr}], lr=lr,
                      weight_decay=a.weight_decay)
    scheduler = CosineAnnealingLR(optim, a.epoch, eta_min=1.0e-7)
    criterion = LOSSES[a.loss]
    os.makedirs(a.save_path, exist_ok=True)
    log = {"args": vars(a), "lr": lr, "batch_size": bs, "n_train": n,
           "params_total": n_all, "params_trainable": n_trainable, "epochs": []}
    t0 = time.time()
    for epoch in range(a.epoch):
        tot, steps = 0.0, 0
        for i, batch in enumerate(loader):
            x, target = batch["image"].to(device), batch["label"].to(device)
            optim.zero_grad()
            out = model(x)
            if a.arch == "sam2unet":   # deep supervision: three outputs, equal weights
                loss = sum(criterion(o, target) for o in out)
            else:
                loss = criterion(out, target)
            loss.backward()
            optim.step()
            tot, steps = tot + loss.item(), steps + 1
            if i % 50 == 0:
                print(f"epoch:{epoch + 1}-{i + 1}: loss:{loss.item():.4f}")
        scheduler.step()
        log["epochs"].append({"epoch": epoch + 1, "train_loss": tot / max(steps, 1),
                              "hours": (time.time() - t0) / 3600})
        if (epoch + 1) % a.save_every == 0 or (epoch + 1) == a.epoch:
            ck = os.path.join(a.save_path, f"{d['prefix']}-{epoch + 1}.pth")
            torch.save(model.state_dict(), ck)
            print("[Saving Snapshot:]", ck)
    log["final_checkpoint"] = f"{d['prefix']}-{a.epoch}.pth"
    log["train_hours"] = (time.time() - t0) / 3600
    write_json(os.path.join(a.save_path, "training_log.json"), log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(DEFAULTS), required=True)
    ap.add_argument("--repo", required=True, help="path to the pinned submodule (networks/sam2unet or networks/sam2unext)")
    ap.add_argument("--hiera_path", required=True, help="sam2_hiera_large.pt (SAM2, not SAM2.1)")
    ap.add_argument("--dinov2_path", default=None, help="DINOv2 ViT-L/14 weights (SAM2-UNeXT only)")
    ap.add_argument("--train_image_path", required=True)
    ap.add_argument("--train_mask_path", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--epoch", type=int, default=20)
    ap.add_argument("--lr", type=float, default=None, help="default: developers' value")
    ap.add_argument("--batch_size", type=int, default=None, help="default: developers' value")
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--loss", choices=list(LOSSES), default="structure")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--deterministic", action="store_true")
    main(ap.parse_args())
