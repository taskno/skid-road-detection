"""Generate and run every training, prediction and evaluation step of the
revision from plan.yaml. Finished steps are skipped, so the script can be
stopped and restarted at any time.

  python revision/run_plan.py --plan revision/plan.yaml --list          # table of runs + GPU hours
  python revision/run_plan.py --plan revision/plan.yaml --dry_run       # print commands only
  python revision/run_plan.py --plan revision/plan.yaml --groups reinfer unet_fix
  python revision/run_plan.py --plan revision/plan.yaml --groups loso --only sam2unext

Groups (in recommended order): reinfer, unet_fix, loso, ag_blocks, seeds,
loss, convergence, inputs, lr. Each run: train -> predict the test tiles ->
evaluate against the common reference (eval_common__<test split>.json) and
against the run's own training width (eval_own__<test split>.json).

Models trained on the original random splits (LA, AG) and the combined model
are evaluated on BOTH test sets, which also gives the cross-regional
transfer test. Leave-one-site-out, block and validation runs are evaluated
on their own test set only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# GPU hours per run on the RTX 3060, from Table 1 (20 epochs); scaled by epochs.
HOURS = {
    "unet": {"*": 0.1},
    "sam2unet": {"LA": 6.7, "AG": 3.6, "COMB": 10.3, "loso": 5.6, "AG_blocks": 3.6, "LA_val": 6.0},
    "sam2unext": {"LA": 13.6, "AG": 7.8, "COMB": 21.4, "loso": 11.3, "AG_blocks": 7.8, "LA_val": 12.2},
}
ORDER = ["reinfer", "unet_fix", "loso", "ag_blocks", "seeds", "loss", "convergence", "inputs", "lr"]


@dataclass
class Run:
    group: str
    arch: str
    split: str          # folder under data/
    split_kind: str     # key for HOURS
    width: str          # training mask width, e.g. "6m"
    images: str = "images"
    seed: int = 1
    loss: str = "structure"
    epoch: int = 20
    lr: float = None
    checkpoint: str = None   # set for re-inference of existing models
    test_on: list = None     # splits whose test_set is predicted; default [split]
    also: list = None        # further groups that asked for the same run
    id: str = ""

    def __post_init__(self):
        if self.arch == "unet" and self.loss == "structure" and self.group != "loss":
            self.loss = "bcedice"
        if self.test_on is None:
            self.test_on = [self.split]
        if not self.id:
            parts = [self.arch, self.split, self.images, self.width, self.loss]
            if self.epoch != 20:
                parts.append(f"e{self.epoch}")
            if self.lr is not None:
                parts.append(f"lr{self.lr:g}")
            parts.append(f"s{self.seed}")
            self.id = "__".join(parts)

    @property
    def hours(self):
        if self.checkpoint:
            return 0.1
        h = HOURS[self.arch]
        return h.get(self.split_kind, h.get("*", 0)) * self.epoch / 20


def is_abs(path):
    """Absolute path, including Windows drive paths such as D:/... on any OS."""
    return os.path.isabs(path) or re.match(r"^[A-Za-z]:[\\/]", path) is not None


def resolve_paths(p):
    """Relative paths in plan.yaml are relative to the repository root."""
    for k, v in p["paths"].items():
        if isinstance(v, str) and not is_abs(v):
            p["paths"][k] = os.path.normpath(os.path.join(ROOT, v))
    for e in p.get("existing") or []:
        if not is_abs(e["checkpoint"]):
            e["checkpoint"] = os.path.normpath(os.path.join(ROOT, e["checkpoint"]))
    return p


def missing_data(r, p):
    """Dataset folders a run needs that do not exist yet."""
    need = [] if r.checkpoint else [r.split]
    need = list(dict.fromkeys(need + list(r.test_on)))
    return [d for d in need if not os.path.isdir(os.path.join(p["paths"]["data"], d))]


def build_runs(p):
    s, sp = p["settings"], p["splits"]
    W, widths = s["width"], ["3m", "4m", "6m"]
    WI = s.get("inputs_width", W)                       # width of the input-raster comparison
    UE = s.get("unet_epochs", 20)                       # epochs for all regular UNet runs
    SE = {a: s.get(f"{a}_epochs", 20) for a in ("sam2unet", "sam2unext")}   # regular SAM2 runs
    SL = s.get("sam2_long_epochs", 40)                  # SAM2 convergence check
    loss_widths = s.get("loss_widths", sorted({"3m", W}))
    runs = []
    have = {(e["arch"], e["split"], e["train_width"], e.get("images", "images"))
            for e in p.get("existing") or []}
    for e in p.get("existing") or []:
        runs.append(Run("reinfer", e["arch"], e["split"], "", e["train_width"],
                        images=e.get("images", "images"), checkpoint=e["checkpoint"], id=e["id"],
                        test_on=e.get("test_on", [e["split"]])))
    for reg in ("LA", "AG"):
        for w in widths:
            for seed in range(1, 6):
                runs.append(Run("unet_fix", "unet", sp[reg], reg, w, seed=seed, epoch=UE))
    for site_split in sp["LA_loso"]:
        runs += [Run("loso", "unet", site_split, "loso", w, epoch=UE) for w in widths]
        runs += [Run("loso", a, site_split, "loso", W, epoch=SE[a]) for a in ("sam2unet", "sam2unext")]
    runs += [Run("ag_blocks", "unet", sp["AG_blocks"], "AG_blocks", w, epoch=UE) for w in widths]
    runs += [Run("ag_blocks", a, sp["AG_blocks"], "AG_blocks", W, epoch=SE[a]) for a in ("sam2unet", "sam2unext")]
    # three runs per configuration; an original model at width W counts as seed 1
    for arch, regions in (("sam2unet", ("LA", "AG")), ("sam2unext", ("LA", "AG", "COMB"))):
        for reg in regions:
            orig = (arch, sp[reg], W, "images") in have and SE[arch] == 20   # originals: 20 epochs
            seeds = (2, 3) if orig else (1, 2, 3)
            runs += [Run("seeds", arch, sp[reg], reg, W, seed=sd, epoch=SE[arch]) for sd in seeds]
    runs += [Run("loss", "unet", sp["LA"], "LA", w, loss="structure", epoch=UE) for w in widths]
    runs += [Run("loss", "sam2unet", sp["LA"], "LA", w, loss="bcedice", epoch=SE["sam2unet"]) for w in loss_widths]
    # SAM2 convergence check: both models, LA, width W, longer cosine schedule; every saved
    # checkpoint (5, 10, ... epochs) is also scored, giving the convergence curve for R1.4
    runs += [Run("convergence", a, sp["LA"], "LA", W, epoch=SL) for a in ("sam2unet", "sam2unext")]
    # UNet never stopped early in 20 epochs (best epoch 18-20): check longer training
    for reg in ("LA", "AG"):
        runs += [Run("convergence", "unet", sp[reg], reg, W, epoch=s.get("unet_long_epochs", 60), seed=sd)
                 for sd in range(1, 6)]
    for img in p["inputs"]:
        runs += [Run("inputs", a, sp["LA"], "LA", WI, images=img, epoch=UE if a == "unet" else SE[a])
                 for a in ("unet", "sam2unet")]
    for lr in p.get("lr_sweep", [1e-4, 3e-4, 1e-3]):
        runs.append(Run("lr", "sam2unet", sp["LA_val"], "LA_val", W, lr=lr, epoch=SE["sam2unet"]))
    # a run that two groups ask for (same id) is trained once but belongs to both groups
    seen, unique = {}, []
    for r in runs:
        if r.id in seen:
            first = seen[r.id]
            first.also = (first.also or []) + [r.group]
        else:
            seen[r.id] = r
            unique.append(r)
    runs = unique
    both = [sp["LA"], sp["AG"]]
    for r in runs:
        if r.split_kind in ("LA", "AG", "COMB") and r.group != "inputs":
            r.test_on = both
    return runs


def commands(r, p):
    s, P, py = p["settings"], p["paths"], p.get("python", sys.executable)
    data, out = os.path.join(P["data"], r.split), os.path.join(P["runs"], r.id)
    trp, tep = s.get("train_part", "train_set"), s.get("test_part", "test_set")
    cmds = []
    if r.checkpoint:
        ckpt = r.checkpoint
    elif r.arch == "unet":
        ckpt = os.path.join(out, "UNetModel.pth")
        cmds.append(("train", ckpt, [py, os.path.join(ROOT, "networks", "unet", "train.py"),
                     "--train_image_path", os.path.join(data, trp, r.images),
                     "--train_mask_path", os.path.join(data, trp, f"masks_{r.width}"),
                     "--save_path", out, "--epoch", str(r.epoch), "--seed", str(r.seed),
                     "--loss", r.loss, "--select", s.get("unet_select", "best")]))
    else:
        prefix = "SAM2-UNet" if r.arch == "sam2unet" else "SAM2-UNeXT"
        ckpt = os.path.join(out, f"{prefix}-{r.epoch}.pth")
        c = [py, os.path.join(HERE, "train_sam2.py"), "--arch", r.arch, "--repo", P[f"{r.arch}_repo"],
             "--hiera_path", P["hiera"], "--train_image_path", os.path.join(data, trp, r.images),
             "--train_mask_path", os.path.join(data, trp, f"masks_{r.width}"),
             "--save_path", out, "--epoch", str(r.epoch), "--seed", str(r.seed), "--loss", r.loss,
             "--num_workers", str(s.get("num_workers", 8))]
        if r.arch == "sam2unext":
            c += ["--dinov2_path", P["dinov2"]]
        if r.arch == "sam2unet":
            c += ["--batch_size", str(s["sam2unet_batch_size"])]
        if r.lr is not None:
            c += ["--lr", str(r.lr)]
        cmds.append(("train", ckpt, c))
    for t in r.test_on:
        pred = os.path.join(out, f"pred__{t}")
        test_dir = os.path.join(P["data"], t, tep)
        c = [py, os.path.join(HERE, "predict.py"), "--arch", r.arch, "--checkpoint", ckpt,
             "--images", os.path.join(test_dir, r.images), "--out", pred]
        if r.arch != "unet":
            c += ["--repo", P[f"{r.arch}_repo"]]
        cmds.append((f"predict__{t}", pred + ".done", c))
        for tag, ref in (("common", s["common_reference"]), ("own", f"masks_{r.width}")):
            res = os.path.join(out, f"eval_{tag}__{t}.json")
            c = [py, os.path.join(HERE, "evaluate.py"), "--pred", pred, "--ref", os.path.join(test_dir, ref),
                 "--out", res, "--per_tile", os.path.join(out, f"tiles_{tag}__{t}.csv")]
            if os.path.isdir(os.path.join(test_dir, "centerline")):
                c += ["--centerline", os.path.join(test_dir, "centerline")]
            if os.path.isfile(os.path.join(test_dir, "groups.csv")):
                c += ["--groups", os.path.join(test_dir, "groups.csv")]
            cmds.append((f"evaluate_{tag}__{t}", res, c))
    # convergence curve: score the intermediate SAM2 checkpoints on the run's own test set
    if r.arch != "unet" and not r.checkpoint and "convergence" in [r.group] + (r.also or []):
        prefix = "SAM2-UNet" if r.arch == "sam2unet" else "SAM2-UNeXT"
        test_dir = os.path.join(P["data"], r.split, tep)
        for e in range(5, r.epoch, 5):
            tag = f"{r.split}__e{e:02d}"
            pred = os.path.join(out, f"pred__{tag}")
            c = [py, os.path.join(HERE, "predict.py"), "--arch", r.arch,
                 "--checkpoint", os.path.join(out, f"{prefix}-{e}.pth"),
                 "--images", os.path.join(test_dir, r.images), "--out", pred, "--repo", P[f"{r.arch}_repo"]]
            cmds.append((f"predict__{tag}", pred + ".done", c))
            res = os.path.join(out, f"eval_common__{tag}.json")
            c = [py, os.path.join(HERE, "evaluate.py"), "--pred", pred,
                 "--ref", os.path.join(test_dir, s["common_reference"]), "--out", res, "--bootstrap", "0"]
            cmds.append((f"evaluate_common__{tag}", res, c))
    return out, cmds


def main(a):
    with open(a.plan, encoding="utf-8") as f:
        p = resolve_paths(yaml.safe_load(f))
    runs = [r for r in build_runs(p)
            if (not a.groups or r.group in a.groups or set(r.also or []) & set(a.groups))
            and (not a.only or r.arch in a.only)]
    runs.sort(key=lambda r: ORDER.index(r.group))
    if a.list:
        tot = {}
        for r in runs:
            miss = missing_data(r, p)
            note = f"   [missing data: {', '.join(miss)}]" if miss else ""
            if r.checkpoint and not os.path.isfile(r.checkpoint):
                note += "   [checkpoint not found]"
            print(f"{r.group:12s} {r.hours:6.1f} h  {r.id}{note}")
            tot.setdefault(r.arch, [0, 0.0])
            tot[r.arch][0] += 0 if r.checkpoint else 1
            tot[r.arch][1] += r.hours
        for k, (n, h) in tot.items():
            print(f"{k}: {n} training runs, {h:.0f} GPU h")
        print(f"total: {sum(v[1] for v in tot.values()):.0f} GPU h")
        return
    for r in runs:
        miss = missing_data(r, p)
        if miss:
            print(f"[{r.id}] skipped: missing data folder(s) {', '.join(miss)}")
            continue
        if r.checkpoint and not os.path.isfile(r.checkpoint):
            print(f"[{r.id}] skipped: checkpoint not found: {r.checkpoint}")
            continue
        out, cmds = commands(r, p)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "run.json"), "w") as f:
            json.dump(asdict(r), f, indent=2)
        for step, done_file, c in cmds:
            if os.path.exists(done_file):
                continue
            print(f"[{r.id}] {step}: {' '.join(c)}")
            if a.dry_run:
                continue
            with open(os.path.join(out, f"{step}.log"), "w") as log:
                rc = subprocess.call(c, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            if rc != 0:
                print(f"[{r.id}] {step} FAILED (see {out}/{step}.log)")
                break
            if step.startswith("predict"):
                open(done_file, "w").close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--groups", nargs="*", choices=ORDER)
    ap.add_argument("--only", nargs="*", choices=["unet", "sam2unet", "sam2unext"])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    main(ap.parse_args())
