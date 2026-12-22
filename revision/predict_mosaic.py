"""Wall-to-wall prediction over a whole site, including terrain without skid
roads (HE.2). Overlapping 150-px windows (stride 75 px) are predicted and
blended with tent weights; windows without any forest (mask_area) are
skipped. Outputs, in --out:
  probability.tif   road probability x 255 (uint8), on the GS grid
  errors.tif        at threshold --thr inside the forest: 1 = correct road,
                    2 = false positive, 3 = missed road, 0 = correct
                    background, 255 = outside the forest (for QGIS maps)
  tiles/            evaluation tiles of --eval_tile px (default 1000 px =
                    500 m) for evaluate.py: pred/*.npy, ref/*.png,
                    centerline/*.png. Tiles with at least --min_area forest
                    are kept; pixels outside the forest are set to 0 in
                    prediction and reference, so they never count.

The 8-bit GS raster must be scaled exactly like the training tiles (check it
with check_rasters.py). Use a model that did not see this site in training
(leave-one-site-out); run_wall2wall.py does both for all sites and models.

  python revision/predict_mosaic.py --arch sam2unext --checkpoint runs/<loso run>/SAM2-UNeXT-20.pth \
      --gs8 data/wall2wall/site1_gs_gray8.tif --ref_raster data/wall2wall/site1_mask_3m.tif \
      --centerline_raster data/wall2wall/site1_mask_1px.tif --aoi_raster data/wall2wall/site1_mask_area.tif \
      --out runs/wall2wall/sam2unext__site1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from revision import raster_io  # noqa: E402

BATCH = {"unet": 32, "sam2unet": 8, "sam2unext": 2}


def tent(n, floor=0.1):
    t = 1.0 - np.abs(np.linspace(-1, 1, n))
    return np.maximum(t, floor)


def predict_array(gray, predict_fn, tile=150, stride=75, batch=8, aoi=None, log_every=500):
    """gray: uint8 (H, W). predict_fn: (N, tile, tile, 3) uint8 -> (N, tile, tile) float.
    Windows without any AOI pixel are skipped (probability 0 there).
    Returns blended probabilities (H, W) float32."""
    h, w = gray.shape
    hp = tile if h <= tile else int(np.ceil((h - tile) / stride)) * stride + tile
    wp = tile if w <= tile else int(np.ceil((w - tile) / stride)) * stride + tile
    padded = np.pad(gray, ((0, hp - h), (0, wp - w)), mode="reflect")
    wgt = np.outer(tent(tile), tent(tile)).astype(np.float32)
    acc = np.zeros((hp, wp), np.float32)
    wsum = np.zeros((hp, wp), np.float32)
    pos = [(y, x) for y in range(0, hp - tile + 1, stride) for x in range(0, wp - tile + 1, stride)]
    if aoi is not None:
        a = np.pad(aoi, ((0, hp - h), (0, wp - w)))
        sat = np.pad(a.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))   # summed-area table
        pos = [(y, x) for y, x in pos
               if sat[y + tile, x + tile] - sat[y, x + tile] - sat[y + tile, x] + sat[y, x] > 0]
    t0 = time.time()
    for i in range(0, len(pos), batch):
        chunk = pos[i:i + batch]
        win = np.stack([padded[y:y + tile, x:x + tile] for y, x in chunk])
        probs = predict_fn(np.repeat(win[..., None], 3, axis=3))   # tiles were grey PNGs read as RGB
        for (y, x), p in zip(chunk, probs):
            acc[y:y + tile, x:x + tile] += p * wgt
            wsum[y:y + tile, x:x + tile] += wgt
        done = i // batch + 1
        if log_every and done % log_every == 0:
            frac = min(1.0, (i + batch) / len(pos))
            eta = (time.time() - t0) / frac * (1 - frac) / 60
            print(f"  {i + len(chunk)}/{len(pos)} windows, about {eta:.0f} min left", flush=True)
    prob = np.divide(acc, wsum, out=np.zeros_like(acc), where=wsum > 0)
    return prob[:h, :w], len(pos)


def cut_tiles(out_dir, prob, ref, cl, aoi, tile=1000, min_area=0.25):
    """Regular grid of evaluation tiles; pixels outside the AOI are zeroed."""
    for d in ("pred", "ref", "centerline"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    n = 0
    H, W = prob.shape
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            sl = (slice(y, min(y + tile, H)), slice(x, min(x + tile, W)))
            a = aoi[sl]
            if a.sum() < min_area * tile * tile:      # share of a full tile, so edge slivers drop out
                continue
            name = f"r{y // tile:03d}_c{x // tile:03d}"
            p = np.where(a, prob[sl], 0).astype(np.float16)
            np.save(os.path.join(out_dir, "pred", name + ".npy"), p)
            Image.fromarray(((ref[sl] > 0) & a).astype(np.uint8) * 255).save(os.path.join(out_dir, "ref", name + ".png"))
            if cl is not None:
                Image.fromarray(((cl[sl] > 0) & a).astype(np.uint8) * 255).save(
                    os.path.join(out_dir, "centerline", name + ".png"))
            n += 1
    return n


def main(a):
    from revision.predictors import Predictor

    gs, grid = raster_io.read(a.gs8)
    if gs.dtype != np.uint8:
        gs = np.clip(gs, 0, 255).astype(np.uint8)
    aoi = None
    if a.aoi_raster:
        aoi_arr, g = raster_io.read(a.aoi_raster)
        if not raster_io.same_grid(g, grid):
            raise SystemExit("mask_area is not on the GS grid; run check_rasters.py first")
        aoi = aoi_arr > 0
    os.makedirs(a.out, exist_ok=True)

    predictor = Predictor(a.arch, a.checkpoint, a.repo)
    t0 = time.time()
    prob, n_win = predict_array(gs, predictor, a.tile, a.stride, a.batch or BATCH[a.arch], aoi)
    minutes = (time.time() - t0) / 60
    print(f"{n_win} windows predicted in {minutes:.1f} min")
    raster_io.write(os.path.join(a.out, "probability.tif"), np.round(prob * 255).astype(np.uint8), grid)

    if a.ref_raster:
        ref, g = raster_io.read(a.ref_raster)
        if not raster_io.same_grid(g, grid):
            raise SystemExit("mask_3m is not on the GS grid; run check_rasters.py first")
        cl = None
        if a.centerline_raster:
            cl, g = raster_io.read(a.centerline_raster)
            if not raster_io.same_grid(g, grid):
                raise SystemExit("mask_1px is not on the GS grid; run check_rasters.py first")
        a_mask = aoi if aoi is not None else np.ones(prob.shape, bool)
        pred, refb = prob >= a.thr, ref > 0
        err = np.zeros(prob.shape, np.uint8)
        err[pred & refb] = 1
        err[pred & ~refb] = 2
        err[~pred & refb] = 3
        err[~a_mask] = 255
        raster_io.write(os.path.join(a.out, "errors.tif"), err, grid)
        nf = int(a_mask.sum())
        stats = {"forest_km2": nf * 0.25 / 1e6, "road_share_in_forest": float(refb[a_mask].mean()),
                 "predicted_share_in_forest": float(pred[a_mask].mean()),
                 "false_positive_share_of_forest": float((pred & ~refb)[a_mask].mean())}
        with open(os.path.join(a.out, "site_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        n = cut_tiles(os.path.join(a.out, "tiles"), prob, ref, cl, a_mask, a.eval_tile, a.min_area)
        print(f"{n} evaluation tiles of {a.eval_tile} px written to {os.path.join(a.out, 'tiles')}")
    with open(os.path.join(a.out, "predict.done"), "w") as f:
        f.write(f"windows {n_win}\nminutes {minutes:.1f}\n")
    print("Done:", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["unet", "sam2unet", "sam2unext"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--gs8", required=True, help="8-bit GS GeoTIFF, scaled exactly like the training tiles")
    ap.add_argument("--ref_raster", help="3 m reference mask on the same grid (road > 0)")
    ap.add_argument("--centerline_raster", help="1-px reference centrelines on the same grid (> 0)")
    ap.add_argument("--aoi_raster", help="forest area in which every skid road was digitised (> 0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=150)
    ap.add_argument("--stride", type=int, default=75)
    ap.add_argument("--batch", type=int, default=None, help="default: 32 UNet, 8 SAM2-UNet, 2 SAM2-UNeXT")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--eval_tile", type=int, default=1000, help="evaluation tile size in px (1000 px = 500 m)")
    ap.add_argument("--min_area", type=float, default=0.25, help="minimum forest share of an evaluation tile")
    main(ap.parse_args())
