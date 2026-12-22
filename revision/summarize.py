"""Collect results of all runs into two CSV files:
  runs_all.csv  one row per run and test set (common and own-width metrics, training log)
  summary.csv   one row per configuration and group: mean, SD and n over seeds
  summary_pooled.csv  the same, but runs pooled across groups, so an original
                model (group reinfer, seed 1) and its extra seeds (group seeds)
                form one row with n = 3; use this for the main tables

  python revision/summarize.py --runs D:/skid/runs --out D:/skid/results
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

TOLS = ["1.0", "1.5", "2.0", "3.0"]   # centreline tolerances in metres (all computed by evaluate.py)
KEYS = (["iou", "f1", "precision", "recall"]
        + [f"{m}@{t}" for t in TOLS for m in ("completeness", "correctness", "quality")]
        + ["fragments_per_km", "breaks_per_km", "road_share_ref", "road_share_pred"])
CONFIG = ["group", "arch", "split", "test_on", "ckpt_epoch", "images", "width", "loss", "epoch", "lr"]


def load(path):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return None


def main(a):
    rows = []
    for rid in sorted(os.listdir(a.runs)):
        d = os.path.join(a.runs, rid)
        meta = load(os.path.join(d, "run.json"))
        if not meta:
            continue
        log = load(os.path.join(d, "training_log.json"))
        for f in sorted(os.listdir(d)):
            if not (f.startswith("eval_common__") and f.endswith(".json")):
                continue
            tag = f[len("eval_common__"):-len(".json")]
            test_on, _, ck = tag.partition("__e")          # e.g. LA__e05 = checkpoint after 5 epochs
            row = {k: meta.get(k) for k in CONFIG + ["seed", "id"]}
            row["test_on"] = test_on
            row["ckpt_epoch"] = int(ck) if ck else meta.get("epoch")
            for kind in ("common", "own"):
                res = load(os.path.join(d, f"eval_{kind}__{tag}.json"))
                if res:
                    for k in KEYS:
                        row[f"{kind}_{k}"] = res["metrics"].get(k)
                    if kind == "common" and "ci95" in res:
                        row["common_iou_ci_low"], row["common_iou_ci_high"] = res["ci95"]["iou"]
            if log:
                row["train_hours"] = log.get("train_hours")
                row["last_epoch"] = log.get("last_epoch", len(log.get("epochs", [])))
                row["best_epoch"] = log.get("best_epoch")
                row["early_stopped"] = log.get("early_stopped")
                row["params_trainable"] = log.get("params_trainable")
            rows.append(row)
    os.makedirs(a.out, exist_ok=True)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in CONFIG + ["seed", "id"], k))
    with open(os.path.join(a.out, "runs_all.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    for name, keys in (("summary.csv", CONFIG), ("summary_pooled.csv", [k for k in CONFIG if k != "group"])):
        groups = defaultdict(list)
        for r in rows:
            groups[tuple(r.get(k) for k in keys)].append(r)
        out = []
        for key, rs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
            s = dict(zip(keys, key))
            s["n_seeds"] = len(rs)
            if "group" not in keys:
                s["groups"] = "+".join(sorted({str(r.get("group")) for r in rs}))
            for tag in ("common", "own"):
                for k in KEYS:
                    v = np.array([r[f"{tag}_{k}"] for r in rs if r.get(f"{tag}_{k}") is not None], float)
                    if len(v):
                        s[f"{tag}_{k}_mean"] = float(np.mean(v))
                        s[f"{tag}_{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            out.append(s)
        cols = list(dict.fromkeys(k for s in out for k in s))
        with open(os.path.join(a.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(out)
        print(f"{len(rows)} result rows (run x test set), {len(out)} configurations -> {os.path.join(a.out, name)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
