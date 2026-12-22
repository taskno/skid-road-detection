"""Evaluate predicted probabilities against ONE common reference.

Computes, with all pixels of all tiles pooled:
  * pixel metrics (IoU, F1, precision, recall) at --thr, against --ref
    (use the 3 m masks as the common reference for every model);
  * centreline metrics (completeness, correctness, quality; Wiedemann et al.
    1998) for each tolerance in --tol, from thinned predictions and the
    reference centrelines (--centerline, or the thinned --ref masks);
  * connectivity: predicted fragments and reference breaks per km;
  * a precision-recall curve over thresholds 0.01-0.99;
  * 95 % bootstrap intervals, resampling tiles or, with --groups, blocks;
  * optional per-class pixel metrics (--strata, e.g. slope classes) and
    colour error maps (--error_maps: TP green, FP red, FN blue).

Predictions: <name>.npy probabilities (revision/predict.py). PNGs are read as
value/255; old SAM2 PNGs were min-max rescaled per tile, so re-predict instead.
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

BINS = 100  # probability histogram bins for the PR curve


def stems(folder, exts):
    return {os.path.splitext(f)[0]: os.path.join(folder, f)
            for f in os.listdir(folder) if f.lower().endswith(exts)}


def load_prob(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    return np.asarray(Image.open(path).convert("L"), np.float32) / 255.0


def load_mask(path):
    return np.asarray(Image.open(path).convert("L")) >= 128


def dist_to(skel, pixel):
    if not skel.any():
        return np.full(skel.shape, np.inf)
    return ndimage.distance_transform_edt(~skel) * pixel


def tile_counts(prob, ref, cl, thr, pixel, tols, main_tol, min_frag):
    pred = prob >= thr
    rec = {
        "tp": int(np.sum(pred & ref)), "fp": int(np.sum(pred & ~ref)),
        "fn": int(np.sum(~pred & ref)), "tn": int(np.sum(~pred & ~ref)),
    }
    pskel = skeletonize(pred)
    d_pred, d_ref = dist_to(pskel, pixel), dist_to(cl, pixel)
    rec["ref_len"], rec["pred_len"] = int(cl.sum()), int(pskel.sum())
    for t in tols:
        rec[f"ref_match@{t}"] = int(np.sum(cl & (d_pred <= t)))
        rec[f"pred_match@{t}"] = int(np.sum(pskel & (d_ref <= t)))
    lab, n = ndimage.label(pskel, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    rec["fragments"] = int(np.sum(sizes >= min_frag))
    miss = cl & (d_pred > main_tol)
    lab, n = ndimage.label(miss, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    rec["breaks"] = int(np.sum(sizes >= max(2, int(np.ceil(2 * main_tol / pixel)))))
    return rec, pred, pskel


def pixel_metrics(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return {
        "iou": tp / max(tp + fp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "road_share_ref": (tp + fn) / max(tp + fp + fn + tn, 1),
        "road_share_pred": (tp + fp) / max(tp + fp + fn + tn, 1),
    }


def metrics(c, tols, pixel):
    """c: dict of summed counts -> metric dict."""
    m = pixel_metrics(c)
    for t in tols:
        rm, pm = c[f"ref_match@{t}"], c[f"pred_match@{t}"]
        m[f"completeness@{t}"] = rm / max(c["ref_len"], 1)
        m[f"correctness@{t}"] = pm / max(c["pred_len"], 1)
        m[f"quality@{t}"] = pm / max(c["pred_len"] + c["ref_len"] - rm, 1)
    km = c["ref_len"] * pixel / 1000.0
    m["ref_length_km"] = km
    m["fragments_per_km"] = c["fragments"] / km if km > 0 else float("nan")
    m["breaks_per_km"] = c["breaks"] / km if km > 0 else float("nan")
    return m


def bootstrap(keys, counts, groups, tols, pixel, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.array([[r[k] for k in keys] for r in counts], dtype=np.float64)
    if groups is not None:
        ug = sorted(set(groups))
        members = [np.flatnonzero(np.array(groups) == g) for g in ug]
    out = {}
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, len(arr), len(arr))
        else:
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[p] for p in pick])
        s = dict(zip(keys, arr[idx].sum(axis=0)))
        for k, v in metrics(s, tols, pixel).items():
            out.setdefault(k, []).append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in out.items()}


def main(a):
    preds = stems(a.pred, (".npy", ".png"))
    refs = stems(a.ref, (".png",))
    cls = stems(a.centerline, (".png",)) if a.centerline else {}
    strata = stems(a.strata, (".png",)) if a.strata else {}
    names = sorted(refs)
    missing = [n for n in names if n not in preds]
    if missing:
        raise SystemExit(f"{len(missing)} reference tiles have no prediction, e.g. {missing[:3]}")
    groups = None
    if a.groups:
        with open(a.groups, newline="") as f:
            gmap = {os.path.splitext(r["name"])[0]: r["group"] for r in csv.DictReader(f)}
        groups = [gmap.get(n, n) for n in names]   # tiles without a group count as their own block
    if a.error_maps:
        os.makedirs(a.error_maps, exist_ok=True)

    tols, edges = a.tol, np.linspace(0, 1, BINS + 1)
    hist_pos, hist_neg = np.zeros(BINS), np.zeros(BINS)
    per_tile, strata_counts = [], {}
    for n in names:
        prob, ref = load_prob(preds[n]), load_mask(refs[n])
        if prob.shape != ref.shape:
            raise SystemExit(f"{n}: prediction {prob.shape} vs reference {ref.shape}")
        cl = load_mask(cls[n]) if n in cls else skeletonize(ref)
        rec, pred, pskel = tile_counts(prob, ref, cl, a.thr, a.pixel, tols, a.main_tol, a.min_fragment_px)
        rec["name"] = n
        per_tile.append(rec)
        hist_pos += np.histogram(prob[ref], edges)[0]
        hist_neg += np.histogram(prob[~ref], edges)[0]
        if n in strata:
            cmap = np.asarray(Image.open(strata[n]))
            for c in np.unique(cmap):
                sel = cmap == c
                s = strata_counts.setdefault(int(c), {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
                s["tp"] += int(np.sum(pred & ref & sel)); s["fp"] += int(np.sum(pred & ~ref & sel))
                s["fn"] += int(np.sum(~pred & ref & sel)); s["tn"] += int(np.sum(~pred & ~ref & sel))
        if a.error_maps:
            img = np.full(ref.shape + (3,), 255, np.uint8)
            img[pred & ref] = (0, 160, 0)
            img[pred & ~ref] = (220, 30, 30)
            img[~pred & ref] = (30, 80, 220)
            Image.fromarray(img).save(os.path.join(a.error_maps, n + ".png"))

    keys = [k for k in per_tile[0] if k != "name"]
    total = {k: sum(r[k] for r in per_tile) for k in keys}
    res = {"n_tiles": len(names), "threshold": a.thr, "pixel_size_m": a.pixel,
           "tolerances_m": tols, "reference": os.path.abspath(a.ref),
           "metrics": metrics(total, tols, a.pixel)}
    # precision-recall curve (pixel level) from the pooled histograms
    tp_t = np.cumsum(hist_pos[::-1])[::-1]
    fp_t = np.cumsum(hist_neg[::-1])[::-1]
    pos = hist_pos.sum()
    res["pr_curve"] = [{"threshold": float(edges[i]), "precision": float(tp_t[i] / max(tp_t[i] + fp_t[i], 1)),
                        "recall": float(tp_t[i] / max(pos, 1))} for i in range(1, BINS)]
    # raw counts, so that curves of several sites can be pooled
    res["pr_counts"] = {"thresholds": [float(edges[i]) for i in range(1, BINS)],
                        "tp": [float(tp_t[i]) for i in range(1, BINS)],
                        "fp": [float(fp_t[i]) for i in range(1, BINS)], "positives": float(pos)}
    if a.bootstrap:
        res["ci95"] = bootstrap(keys, per_tile, groups, tols, a.pixel, a.bootstrap)
    if strata_counts:
        res["strata"] = {str(c): pixel_metrics(s) for c, s in sorted(strata_counts.items())}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    if a.per_tile:
        with open(a.per_tile, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name"] + keys)
            w.writeheader()
            w.writerows(per_tile)
    m = res["metrics"]
    t = a.main_tol
    print(f"{len(names)} tiles | IoU {m['iou']:.3f} F1 {m['f1']:.3f} P {m['precision']:.3f} R {m['recall']:.3f} | "
          f"completeness {m[f'completeness@{t}']:.3f} correctness {m[f'correctness@{t}']:.3f} "
          f"quality {m[f'quality@{t}']:.3f} (tol {t} m) -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="folder with <name>.npy probabilities")
    ap.add_argument("--ref", required=True, help="common reference masks, e.g. test/masks_3m")
    ap.add_argument("--centerline", default=None, help="optional 1-px reference centreline PNGs")
    ap.add_argument("--out", required=True, help="result JSON")
    ap.add_argument("--per_tile", default=None, help="optional per-tile CSV")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--pixel", type=float, default=0.5, help="pixel size in metres")
    ap.add_argument("--tol", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--main_tol", type=float, default=1.5)
    ap.add_argument("--min_fragment_px", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--groups", default=None, help="CSV name,group for block bootstrap")
    ap.add_argument("--strata", default=None, help="per-tile class PNGs (e.g. slope classes)")
    ap.add_argument("--error_maps", default=None, help="folder for TP/FP/FN colour maps")
    a = ap.parse_args()
    if a.main_tol not in a.tol:
        a.tol = sorted(set(a.tol + [a.main_tol]))
    main(a)
