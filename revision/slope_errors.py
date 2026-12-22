"""Errors by slope class (R2.7) and a slope summary per site (R2.5).

Uses the outputs of run_wall2wall.py; no GPU needed. For every model and
site, reads runs/wall2wall/<arch>__<site>/errors.tif (threshold 0.5),
<site>_mask_1px.tif and <site>_slope_deg.tif, and reports per slope class:
  pixel level     precision, recall, IoU (against the 3 m reference)
  centreline      completeness, correctness, quality (1.5 m tolerance)
  context         share of the forest in the class, road density
Writes to --results:
  slope_classes.csv   per model, site ("all" = sites pooled) and slope class
  site_slope.csv      per site: forest area, slope median and quartiles,
                      share of forest per class, road density

  python revision/slope_errors.py --raster_dir data/wall2wall
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from revision import raster_io  # noqa: E402

PIX = 0.5          # m
TILE, MARGIN = 1000, 10


def class_labels(edges):
    lab = [f"{lo:g}-{hi:g}" for lo, hi in zip([0] + edges[:-1], edges)]
    return lab + [f">={edges[-1]:g}"]


def counts_for_site(err, cl, slope, edges, tol):
    """Per-class sums: forest, ref, tp, fp, fn, ref_len, ref_match, pred_len, pred_match."""
    forest = err != 255
    valid = forest & np.isfinite(slope) & (slope >= 0) & (slope <= 90)
    cls = np.digitize(np.where(valid, slope, 0), edges)          # 0..len(edges)
    k = len(edges) + 1
    keys = ("forest", "ref", "tp", "fp", "fn", "ref_len", "ref_match", "pred_len", "pred_match")
    c = {key: np.zeros(k) for key in keys}

    def add(key, mask):
        c[key] += np.bincount(cls[mask & valid], minlength=k)

    add("forest", forest)
    add("ref", (err == 1) | (err == 3))
    add("tp", err == 1)
    add("fp", err == 2)
    add("fn", err == 3)
    H, W = err.shape
    for y in range(0, H, TILE):
        for x in range(0, W, TILE):
            y0, x0 = max(0, y - MARGIN), max(0, x - MARGIN)
            y1, x1 = min(H, y + TILE + MARGIN), min(W, x + TILE + MARGIN)
            e = err[y0:y1, x0:x1]
            if not (e != 255).any():
                continue
            pred = (e == 1) | (e == 2)
            pskel = skeletonize(pred) if pred.any() else np.zeros_like(pred)
            ref_cl = cl[y0:y1, x0:x1] & (e != 255)
            d_pred = ndimage.distance_transform_edt(~pskel) * PIX if pskel.any() else np.full(e.shape, np.inf)
            d_ref = ndimage.distance_transform_edt(~ref_cl) * PIX if ref_cl.any() else np.full(e.shape, np.inf)
            inner = (slice(y - y0, y - y0 + min(TILE, H - y)), slice(x - x0, x - x0 + min(TILE, W - x)))
            v = valid[y:y + TILE, x:x + TILE]
            cc = cls[y:y + TILE, x:x + TILE]
            for key, m in (("ref_len", ref_cl[inner]), ("ref_match", (ref_cl & (d_pred <= tol))[inner]),
                           ("pred_len", pskel[inner]), ("pred_match", (pskel & (d_ref <= tol))[inner])):
                c[key] += np.bincount(cc[m & v], minlength=k)
    return c


def metrics(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    def div(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)
    return {
        "forest_km2": c["forest"] * PIX * PIX / 1e6,
        "road_share": div(c["ref"], c["forest"]),
        "road_km_per_km2": div(c["ref_len"] * PIX / 1000, c["forest"] * PIX * PIX / 1e6),
        "precision": div(tp, tp + fp), "recall": div(tp, tp + fn), "iou": div(tp, tp + fp + fn),
        "completeness": div(c["ref_match"], c["ref_len"]), "correctness": div(c["pred_match"], c["pred_len"]),
        "quality": div(c["pred_match"], c["pred_len"] + c["ref_len"] - c["ref_match"]),
        "ref_km": c["ref_len"] * PIX / 1000,
    }


def main(a):
    edges = sorted(a.classes)
    labels = class_labels(edges)
    sites = a.sites or sorted({f[:-len("_slope_deg.tif")] for f in os.listdir(a.raster_dir)
                               if f.endswith("_slope_deg.tif")})
    if not sites:
        raise SystemExit(f"no *_slope_deg.tif in {a.raster_dir}")
    rows, site_rows, pooled = [], [], {}
    for site in sites:
        slope, gs_ = raster_io.read(os.path.join(a.raster_dir, f"{site}_slope_deg.tif"))
        cl, gc = raster_io.read(os.path.join(a.raster_dir, f"{site}_mask_1px.tif"))
        if not raster_io.same_grid(gs_, gc):
            raise SystemExit(f"{site}_slope_deg.tif is not on the grid of {site}_mask_1px.tif "
                             f"(shape {gs_['shape']} vs {gc['shape']})")
        slope = slope.astype(np.float32)
        if gs_.get("nodata") is not None:
            slope[slope == gs_["nodata"]] = np.nan
        cl = cl > 0
        site_done = False
        for arch in a.archs:
            p = os.path.join(a.w2w_dir, f"{arch}__{site}", "errors.tif")
            if not os.path.isfile(p):
                print(f"{arch} {site}: no errors.tif, skipped")
                continue
            err, ge = raster_io.read(p)
            if not raster_io.same_grid(ge, gc):
                raise SystemExit(f"{p} is not on the site grid")
            c = counts_for_site(err, cl, slope, edges, a.tol)
            m = metrics(c)
            for i, lab in enumerate(labels):
                rows.append({"arch": arch, "site": site, "slope_class": lab,
                             **{k: (v[i] if np.ndim(v) else v) for k, v in m.items()}})
            acc = pooled.setdefault(arch, {k: np.zeros_like(v) for k, v in c.items()})
            for k in acc:
                acc[k] += c[k]
            if not site_done:                 # site description, independent of the model
                f = (err != 255) & np.isfinite(slope)
                s = slope[f]
                q = np.percentile(s, [25, 50, 75]) if s.size else [np.nan] * 3
                site_rows.append({"site": site, "forest_km2": f.sum() * PIX * PIX / 1e6,
                                  "slope_p25": q[0], "slope_median": q[1], "slope_p75": q[2],
                                  "slope_on_roads_median": float(np.median(slope[cl & f])) if (cl & f).any() else np.nan,
                                  "road_km_per_km2": (cl & f).sum() * PIX / 1000 / (f.sum() * PIX * PIX / 1e6),
                                  **{f"forest_share_{lab}": float(c["forest"][i] / max(c["forest"].sum(), 1))
                                     for i, lab in enumerate(labels)}})
                site_done = True
            print(f"{arch} {site}: done")
    for arch, c in pooled.items():
        m = metrics(c)
        for i, lab in enumerate(labels):
            rows.append({"arch": arch, "site": "all", "slope_class": lab,
                         **{k: (v[i] if np.ndim(v) else v) for k, v in m.items()}})
    os.makedirs(a.results, exist_ok=True)
    for name, data in (("slope_classes.csv", rows), ("site_slope.csv", site_rows)):
        with open(os.path.join(a.results, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print("\nAll sites pooled (centreline quality / pixel precision / pixel recall per slope class):")
    for arch in pooled:
        line = "  ".join(f"{r['slope_class']}: {r['quality']:.3f}/{r['precision']:.2f}/{r['recall']:.2f}"
                         for r in rows if r["arch"] == arch and r["site"] == "all")
        print(f"  {arch:9s} {line}")
    print(f"-> {a.results}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raster_dir", required=True)
    ap.add_argument("--w2w_dir", default="runs/wall2wall")
    ap.add_argument("--results", default="results")
    ap.add_argument("--sites", nargs="*")
    ap.add_argument("--archs", nargs="+", default=["sam2unext", "sam2unet", "unet"])
    ap.add_argument("--classes", nargs="+", type=float, default=[10, 20, 30],
                    help="upper class limits in degrees; a last class above the highest is added")
    ap.add_argument("--tol", type=float, default=1.5)
    main(ap.parse_args())
