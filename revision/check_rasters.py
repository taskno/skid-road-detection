"""Check the whole-site rasters before the wall-to-wall run.

For every site, reads <site>_gs_gray8.tif, <site>_mask_3m.tif,
<site>_mask_1px.tif and <site>_mask_area.tif from --raster_dir and checks:
  1. all four rasters share one grid (size, pixel size, origin, CRS);
  2. the masks contain only 0 and one positive value;
  3. centrelines lie inside the 3 m mask, and roads inside the forest area;
  4. the 8-bit GS raster reproduces the training tiles: a few training tiles
     are searched for in the raster and compared pixel by pixel. This also
     finds which tile site (site1-3 in LA_tiles.csv, i.e. which
     leave-one-site-out model) belongs to which raster, and checks that the
     matched tiles keep their grid spacing.
Writes check_report.json next to the rasters; run_wall2wall.py reads it.

  python revision/check_rasters.py --raster_dir data/wall2wall
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from revision import raster_io  # noqa: E402

SUFFIX = {"gs": "_gs_gray8.tif", "ref": "_mask_3m.tif", "cl": "_mask_1px.tif", "area": "_mask_area.tif"}
TILE = 150


def find_tile(R, T, tol, hist, max_steps=400):
    """Positions (y, x) where R[y:y+150, x:x+150] equals T within tol.
    Returns list of (y, x, max_abs_diff, share_equal)."""
    H, W = R.shape
    th, tw = T.shape
    if H < th or W < tw:
        return []
    Ti = T.astype(np.int16)
    flat = np.argsort(hist[T.ravel()], kind="stable")          # rarest values first
    offs = [divmod(int(k), tw) for k in flat]
    dy, dx = offs[0]
    first = np.abs(R[dy:H - th + 1 + dy, dx:W - tw + 1 + dx].astype(np.int16) - Ti[dy, dx]) <= tol
    ys, xs = np.nonzero(first)
    del first
    for dy, dx in offs[1:max_steps]:
        if len(ys) == 0:
            return []
        keep = np.abs(R[ys + dy, xs + dx].astype(np.int16) - Ti[dy, dx]) <= tol
        ys, xs = ys[keep], xs[keep]
        if len(ys) <= 3:
            break
    out = []
    for y, x in zip(ys[:20], xs[:20]):
        d = np.abs(R[y:y + th, x:x + tw].astype(np.int16) - Ti)
        out.append((int(y), int(x), int(d.max()), float((d == 0).mean())))
    return out


def tile_path(root, name):
    for part in ("train_set", "test_set"):
        p = os.path.join(root, part, "images", name + ".png")
        if os.path.isfile(p):
            return p
    return None


def check_site(a, site, tiles_by_site):
    rep = {"site": site, "problems": []}
    arrs, grids = {}, {}
    for k, suf in SUFFIX.items():
        p = os.path.join(a.raster_dir, site + suf)
        if not os.path.isfile(p):
            rep["problems"].append(f"missing file {site + suf}")
            continue
        arrs[k], grids[k] = raster_io.read(p)
    if "gs" not in arrs:
        return rep
    g = grids["gs"]
    rep["shape"] = list(g["shape"])
    rep["crs"] = g["crs"]
    if g["transform"]:
        rep["pixel_size"] = [abs(g["transform"][0]), abs(g["transform"][4])]
        if any(abs(s - a.pixel) > 1e-6 for s in rep["pixel_size"]):
            rep["problems"].append(f"pixel size {rep['pixel_size']} m, expected {a.pixel} m")
    else:
        rep["problems"].append("GS raster has no geo-referencing; grids can only be compared by size")
    if arrs["gs"].dtype != np.uint8:
        rep["problems"].append(f"GS raster is {arrs['gs'].dtype}, expected uint8")
    for k in ("ref", "cl", "area"):
        if k not in arrs:
            continue
        if not raster_io.same_grid(grids[k], g):
            rep["problems"].append(f"{site + SUFFIX[k]} is not on the GS grid "
                                   f"(shape {grids[k]['shape']} vs {g['shape']})")
        vals = np.unique(arrs[k])
        rep[f"{k}_values"] = [int(v) for v in vals[:10]]
        if len(vals) > 2:
            rep["problems"].append(f"{site + SUFFIX[k]} has {len(vals)} distinct values, expected 0 and 255")
    if rep["problems"]:
        return rep

    ref, cl, area, gs = arrs["ref"] > 0, arrs["cl"] > 0, arrs["area"] > 0, arrs["gs"]
    px_area = (rep.get("pixel_size") or [a.pixel, a.pixel])
    km2 = area.sum() * px_area[0] * px_area[1] / 1e6
    rep["forest_area_km2"] = round(float(km2), 3)
    rep["road_share_in_forest_3m"] = round(float(ref[area].mean()), 4) if area.any() else None
    rep["centreline_km"] = round(float(cl.sum() * px_area[0] / 1000), 2)
    rep["centreline_inside_3m"] = round(float(ref[cl].mean()), 4) if cl.any() else None
    rep["roads_inside_forest"] = round(float(area[ref].mean()), 4) if ref.any() else None
    rep["gs_in_forest"] = {"mean": round(float(gs[area].mean()), 1), "sd": round(float(gs[area].std()), 1)}
    if rep["centreline_inside_3m"] is not None and rep["centreline_inside_3m"] < 0.98:
        rep["problems"].append(f"only {rep['centreline_inside_3m']:.1%} of centreline pixels lie in the 3 m mask")
    if rep["roads_inside_forest"] is not None and rep["roads_inside_forest"] < 0.98:
        rep["problems"].append(f"only {rep['roads_inside_forest']:.1%} of road pixels lie inside mask_area")

    # tile matching
    hist = np.bincount(gs.ravel(), minlength=256)
    rep["tile_match"] = {}
    best = None
    for tsite, tiles in sorted(tiles_by_site.items()):
        res = []
        for t in tiles:
            p = tile_path(a.tile_root, t["name"])
            if p is None:
                continue
            T = np.asarray(Image.open(p).convert("L"))
            hits = find_tile(gs, T, a.tol, hist)
            if not hits:
                res.append({"tile": t["name"], "found": False})
                if not res[0].get("found"):
                    break                       # first tile absent: not this site
                continue
            y, x, dmax, eq = min(hits, key=lambda h: (h[2], -h[3]))
            res.append({"tile": t["name"], "found": True, "y": y, "x": x, "max_diff": dmax,
                        "share_identical": round(eq, 4),
                        "origin": [y - int(t["row"]) * TILE, x - int(t["col"]) * TILE]})
        found = [r for r in res if r.get("found")]
        rep["tile_match"][tsite] = res
        if found and (best is None or len(found) > best[1]):
            best = (tsite, len(found), found)
    if best is None:
        rep["problems"].append(
            f"none of the training tiles was found in the GS raster (tolerance {a.tol}); the 8-bit scaling "
            "probably differs from the tiles - rerun with --tol 3 to see whether it is a small rounding difference")
        return rep
    tsite, n, found = best
    rep["tile_site"] = tsite
    origins = {tuple(r["origin"]) for r in found}
    rep["grid_consistent"] = len(origins) == 1
    rep["max_diff"] = max(r["max_diff"] for r in found)
    rep["share_identical"] = min(r["share_identical"] for r in found)
    if not rep["grid_consistent"]:
        rep["problems"].append(f"matched tiles do not share one grid origin: {sorted(origins)}")
    if rep["max_diff"] > 0:
        rep["problems"].append(f"tiles match only approximately (max difference {rep['max_diff']} grey values); "
                               "check the 8-bit scaling")
    return rep


def main(a):
    rows = list(csv.DictReader(open(a.tiles_csv)))
    rng = np.random.default_rng(0)
    tiles_by_site = {}
    for site in sorted({r["site"] for r in rows}):
        cand = [r for r in rows if r["site"] == site]
        rng.shuffle(cand)
        # prefer textured tiles: flat tiles match in many places
        scored = []
        for r in cand[:40]:
            p = tile_path(a.tile_root, r["name"])
            if p:
                scored.append((float(np.asarray(Image.open(p).convert("L")).std()), r))
        scored.sort(key=lambda s: -s[0])
        tiles_by_site[site] = [r for _, r in scored[:a.n_tiles]]

    sites = a.sites or sorted({f[:-len(SUFFIX["gs"])] for f in os.listdir(a.raster_dir) if f.endswith(SUFFIX["gs"])})
    report = {}
    for site in sites:
        print(f"\n=== {site}")
        rep = check_site(a, site, tiles_by_site)
        report[site] = rep
        for k in ("shape", "crs", "pixel_size", "forest_area_km2", "road_share_in_forest_3m", "centreline_km",
                  "centreline_inside_3m", "roads_inside_forest", "gs_in_forest", "tile_site", "grid_consistent",
                  "max_diff", "share_identical"):
            if k in rep:
                print(f"  {k}: {rep[k]}")
        print("  OK" if not rep["problems"] else "  PROBLEMS:\n    - " + "\n    - ".join(rep["problems"]))
    mapping = {s: r.get("tile_site") for s, r in report.items()}
    if len({v for v in mapping.values() if v}) < len([v for v in mapping.values() if v]):
        print("\nWARNING: two rasters matched the same tile site:", mapping)
    out = os.path.join(a.raster_dir, "check_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    ok = all(not r["problems"] for r in report.values())
    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'} -> {out}")
    print("raster -> leave-one-site-out model:", mapping)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raster_dir", required=True)
    ap.add_argument("--sites", nargs="*", help="default: every <site>_gs_gray8.tif in raster_dir")
    ap.add_argument("--tiles_csv", default="data/LA_tiles.csv")
    ap.add_argument("--tile_root", default="data/LA")
    ap.add_argument("--n_tiles", type=int, default=3)
    ap.add_argument("--tol", type=int, default=0, help="allowed grey-value difference when matching tiles")
    ap.add_argument("--pixel", type=float, default=0.5)
    main(ap.parse_args())
