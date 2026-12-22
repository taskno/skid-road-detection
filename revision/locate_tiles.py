"""Recover the site and grid position of every tile from its file number.

The Lower Austria tiles are numbered by a row-major grid per site (cell id =
row * n_columns + column, plus an offset per site); only cells with skid roads
were kept. Neighbouring cells share an edge, so in a smooth raster (the DTM
tiles) tile i continues seamlessly into tile i+1 (right) and i+n_columns (below).
This script:
  1. finds the grid widths: offsets k for which many tiles continue into tile
     i+k across their bottom edge;
  2. assigns id ranges to sites (one site per grid width, split at the largest
     gap in ids between them);
  3. finds each grid's column phase: the last column is the column across whose
     right edge no tile ever continues;
  4. writes name,site,x,y,row,col (x, y in metres: column/row * 75 m) and a
     check of how many detected neighbours land in the same row / column.

  python revision/locate_tiles.py --root data/LA --sub images_dtm --out data/LA_tiles.csv

Not suitable for the Aargau tiles: their numbering does not follow a grid.
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

EXTS = (".png", ".jpg", ".tif")


def load(root, sub, parts):
    tiles = {}
    for part in parts:
        d = os.path.join(root, part, sub)
        for f in os.listdir(d):
            stem, ext = os.path.splitext(f)
            if ext.lower() in EXTS and stem.isdigit():
                tiles[int(stem)] = np.asarray(Image.open(os.path.join(d, f)).convert("L"), np.float32)
    return tiles


def edge_ratio(a, b, kind):
    """Edge mismatch relative to the tile's own pixel-to-pixel variation."""
    if kind == "v":   # a above b
        return np.mean(np.abs(a[-1] - b[0])) / (np.mean(np.abs(np.diff(a, axis=0))) + 1e-6)
    return np.mean(np.abs(a[:, -1] - b[:, 0])) / (np.mean(np.abs(np.diff(a, axis=1))) + 1e-6)


def main(a):
    T = load(a.root, a.sub, a.parts)
    ids = np.array(sorted(T))
    S = set(ids.tolist())
    # 1) grid widths
    counts = {}
    for k in range(2, a.max_width + 1):
        n = sum(1 for i in ids if i + k in S and edge_ratio(T[i], T[i + k], "v") < a.thr)
        counts[k] = n
    widths = sorted(k for k, n in counts.items() if n >= a.min_matches)
    # keep local maxima only (k and 2k etc. can both show up weakly)
    widths = [k for k in widths if counts[k] >= max(counts.get(k - 1, 0), counts.get(k + 1, 0))]
    print("grid widths found:", {k: counts[k] for k in widths})

    # 2) id ranges per width
    vmatch = {k: [i for i in ids if i + k in S and edge_ratio(T[i], T[i + k], "v") < a.thr] for k in widths}
    order = sorted(widths, key=lambda k: np.median(vmatch[k]))
    bounds = []
    for k1, k2 in zip(order[:-1], order[1:]):
        lo, hi = max(vmatch[k1]), min(vmatch[k2])
        between = ids[(ids > lo) & (ids < hi)]
        cand = np.concatenate([[lo], between, [hi]])
        g = np.argmax(np.diff(cand))
        bounds.append(int(cand[g + 1]))            # first id of the next site
    edges = [int(ids.min())] + bounds + [int(ids.max()) + 1]

    hmatch = [i for i in ids if i + 1 in S and edge_ratio(T[i], T[i + 1], "h") < a.thr]
    names = a.site_names or [f"site{j + 1}" for j in range(len(order))]
    rows = []
    for j, ncol in enumerate(order):
        lo, hi = edges[j], edges[j + 1]
        mine = ids[(ids >= lo) & (ids < hi)]
        # 3) column phase: the longest run of residues without a right-hand neighbour
        res = np.bincount(np.array([i for i in hmatch if lo <= i < hi]) % ncol, minlength=ncol)
        zero = (res == 0)
        best_len, best_end, run = 0, ncol - 1, 0
        for r in list(range(ncol)) * 2:           # wrap around
            run = run + 1 if zero[r] else 0
            if run > best_len and run <= ncol:
                best_len, best_end = run, r
        start = (best_end + 1) % ncol               # id residue of column 0
        for i in mine:
            row, col = divmod(int(i) - start, ncol)
            rows.append({"name": str(int(i)), "site": names[j], "x": col * a.tile_m,
                         "y": row * a.tile_m, "row": row, "col": col})
        hm = [i for i in hmatch if lo <= i < hi]
        same_row = np.mean([(i - start) // ncol == (i + 1 - start) // ncol for i in hm]) if hm else float("nan")
        print(f"{names[j]}: ids {lo}-{hi - 1}, {ncol} columns, {len(mine)} tiles, "
              f"{len(hm)} right-neighbours of which {same_row:.1%} in the same row, "
              f"{len(vmatch[ncol])} below-neighbours")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "site", "x", "y", "row", "col"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} tiles -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root with train_set/ and test_set/")
    ap.add_argument("--sub", default="images_dtm", help="smooth raster used for edge matching")
    ap.add_argument("--parts", nargs="+", default=["train_set", "test_set"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--site_names", nargs="*", help="names in id order, e.g. Site_A Site_B Site_C")
    ap.add_argument("--tile_m", type=float, default=75.0, help="tile size in metres")
    ap.add_argument("--thr", type=float, default=1.3, help="edge-mismatch ratio counted as a neighbour")
    ap.add_argument("--max_width", type=int, default=300)
    ap.add_argument("--min_matches", type=int, default=50)
    main(ap.parse_args())
