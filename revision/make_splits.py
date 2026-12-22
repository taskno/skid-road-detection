"""Build new train/test splits from the existing dataset folders, without
changing them. Files are hard-linked (no extra disk space on the same drive),
or copied if linking is not possible.

Each dataset root holds train_set/ and test_set/, each with the same
sub-folders (images, masks_3m, masks_4m, masks_6m, and optionally
images_slope, ..., centerline). New splits get the same layout plus
test_set/groups.csv (tile -> spatial block) for the block bootstrap.

Modes
  union   combine several dataset roots part by part (train_set with
          train_set, test_set with test_set), e.g. LA + Aargau for the
          combined model. Only sub-folders present in every root are used
          (images and masks; the LA-only input rasters are left out), and
          each file gets its root's name as prefix (LA_10.png, AG_10.png),
          because both datasets number their tiles from 0. Needs no tile
          locations.
  loso    pool train_set and test_set of one root, then one split per site:
          train on the other sites, test on that site
  blocks  pool train_set and test_set, group tiles into square blocks
          (--block_size, same units as x/y), send whole blocks to test_set
          until --test_frac of the tiles is reached
  val     like blocks, but on the train_set of one root only: carves a
          validation set (written as test_set) for the learning-rate sweep
  groups  write only groups.csv (tile -> spatial block) into train_set and
          test_set of an existing root, so that evaluate.py can resample
          whole blocks on the original random split; nothing is copied

Tile locations (loso, blocks, val) come from a CSV (name,site,x,y; x/y = tile
origin in metres or grid units) or from a regex on the file names, e.g.
  --name_regex "(?P<site>[A-Za-z]+)_(?P<x>\\d+)_(?P<y>\\d+)"

Examples
  python revision/make_splits.py --mode union  --src data/LA data/AG --prefix COMB --out data
  python revision/locate_tiles.py --root data/LA --out data/LA_tiles.csv
  python revision/make_splits.py --mode loso   --src data/LA --tiles_csv data/LA_tiles.csv --prefix LA_loso --out data
  python revision/make_splits.py --mode blocks --src data/AG --tiles_csv data/AG_tiles.csv --prefix AG_blocks --out data   # needs Aargau coordinates
  python revision/make_splits.py --mode val    --src data/LA --tiles_csv data/LA_tiles.csv --test_frac 0.1 --prefix LA_val --out data
  python revision/make_splits.py --mode groups --src data/LA --tiles_csv data/LA_tiles.csv --prefix LA --out data
"""
import argparse
import csv
import os
import re
import shutil
from collections import defaultdict

import numpy as np


def place(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_locations(a, names):
    loc = {}
    if a.tiles_csv:
        with open(a.tiles_csv, newline="") as f:
            for r in csv.DictReader(f):
                loc[os.path.splitext(r["name"])[0]] = (r.get("site", "all"), float(r["x"]), float(r["y"]))
    else:
        rx = re.compile(a.name_regex)
        for n in names:
            m = rx.search(n)
            if not m:
                raise SystemExit(f"--name_regex does not match {n}")
            g = m.groupdict()
            loc[n] = (g.get("site", "all"), float(g["x"]), float(g["y"]))
    missing = [n for n in names if n not in loc]
    if missing:
        raise SystemExit(f"No location for {len(missing)} tiles, e.g. {missing[:3]}")
    return loc


def block_of(x, y, size):
    return f"{int(np.floor(x / size))}_{int(np.floor(y / size))}"


def pick_test_blocks(names, loc, size, frac, seed):
    blocks = defaultdict(list)
    for n in names:
        blocks[(loc[n][0], block_of(loc[n][1], loc[n][2], size))].append(n)
    keys = sorted(blocks)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    test, target = set(), frac * len(names)
    for k in keys:
        if len(test) >= target:
            break
        test.update(blocks[k])
    return test


EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")   # anything else (Thumbs.db, ...) is ignored


def subfolders_of(root, parts):
    subs_ref = None
    for part in parts:
        pdir = os.path.join(root, part)
        subs = sorted(d for d in os.listdir(pdir) if os.path.isdir(os.path.join(pdir, d)))
        subs_ref = subs if subs_ref is None else subs_ref
        if subs != subs_ref:
            raise SystemExit(f"{pdir} has sub-folders {subs}, expected {subs_ref}")
    return subs_ref


def list_parts(root, parts, subs=None):
    """{(part, subfolder, stem): path} for the given parts of one dataset root."""
    subs = subs or subfolders_of(root, parts)
    files = {}
    for part in parts:
        for d in subs:
            for f in os.listdir(os.path.join(root, part, d)):
                stem, ext = os.path.splitext(f)
                if ext.lower() in EXTS:
                    files[(part, d, stem)] = os.path.join(root, part, d, f)
    return files, subs


def union(a):
    parts = (a.train_name, a.test_name)
    common = set.intersection(*(set(subfolders_of(r, parts)) for r in a.src))
    if a.key_folder not in common:
        raise SystemExit(f"'{a.key_folder}' is not in every dataset root")
    tags = a.name_prefixes or [os.path.basename(os.path.normpath(r)) for r in a.src]
    if len(tags) != len(a.src) or len(set(tags)) != len(tags):
        raise SystemExit("give one distinct --name_prefixes entry per --src root")
    out = os.path.join(a.out, a.prefix)
    for root, tag in zip(a.src, tags):
        files, _ = list_parts(root, parts, sorted(common))
        for (part, d, stem), src in files.items():
            ext = os.path.splitext(src)[1]
            place(src, os.path.join(out, part, d, f"{tag}_{stem}{ext}"))
        skipped = sorted(set(subfolders_of(root, parts)) - common)
        if skipped:
            print(f"{root}: not in every root, left out of {a.prefix}: {', '.join(skipped)}")
    for part in parts:
        n = len([f for f in os.listdir(os.path.join(out, part, a.key_folder)) if f.lower().endswith(EXTS)])
        print(f"{a.prefix}/{part}: {n} tiles, sub-folders {', '.join(sorted(common))}")


def write_groups(a):
    root = a.src[0]
    files, _ = list_parts(root, (a.train_name, a.test_name))
    for part in (a.train_name, a.test_name):
        names = sorted({stem for (p, d, stem) in files if p == part and d == a.key_folder})
        loc = read_locations(a, names)
        with open(os.path.join(root, part, "groups.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name", "group"])
            w.writeheader()
            w.writerows({"name": n, "group": f"{loc[n][0]}:{block_of(loc[n][1], loc[n][2], a.block_size)}"}
                        for n in names)
        print(f"{root}/{part}/groups.csv: {len(names)} tiles")


def main(a):
    if a.mode == "union":
        return union(a)
    if a.mode == "groups":
        return write_groups(a)
    if len(a.src) != 1:
        raise SystemExit("loso, blocks and val take one dataset root in --src")
    parts = (a.train_name,) if a.mode == "val" else (a.train_name, a.test_name)
    pooled, subfolders = list_parts(a.src[0], parts)
    files = {(d, stem): p for (part, d, stem), p in pooled.items()}
    names = sorted({stem for (d, stem) in files if d == a.key_folder})
    loc = read_locations(a, names)

    if a.mode == "loso":
        sites = sorted({loc[n][0] for n in names})
        splits = {f"{a.prefix}_{s}": {n for n in names if loc[n][0] == s} for s in sites}
    else:
        splits = {a.prefix: pick_test_blocks(names, loc, a.block_size, a.test_frac, a.seed)}

    for split, test in splits.items():
        out = os.path.join(a.out, split)
        rows = []
        for n in names:
            part = a.test_name if n in test else a.train_name
            for d in subfolders:
                src = files.get((d, n))
                if src:
                    place(src, os.path.join(out, part, d, os.path.basename(src)))
            site, x, y = loc[n]
            rows.append({"name": n, "part": part, "group": f"{site}:{block_of(x, y, a.block_size)}"})
        for part in (a.train_name, a.test_name):
            with open(os.path.join(out, part, "groups.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["name", "group"])
                w.writeheader()
                w.writerows({"name": r["name"], "group": r["group"]} for r in rows if r["part"] == part)
        what = "validation" if a.mode == "val" else "test"
        print(f"{split}: {len(names) - len(test)} train / {len(test)} {what} tiles -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="dataset root(s) holding train_set/ and test_set/")
    ap.add_argument("--out", required=True, help="parent folder for the new splits")
    ap.add_argument("--prefix", required=True, help="split name (prefix for loso)")
    ap.add_argument("--mode", choices=["union", "loso", "blocks", "val", "groups"], required=True)
    ap.add_argument("--train_name", default="train_set")
    ap.add_argument("--test_name", default="test_set")
    ap.add_argument("--tiles_csv", default=None)
    ap.add_argument("--name_regex", default=None)
    ap.add_argument("--key_folder", default="images", help="folder that lists every tile")
    ap.add_argument("--name_prefixes", nargs="*", help="union: file-name prefix per root (default: root folder name)")
    ap.add_argument("--block_size", type=float, default=1000.0)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.mode != "union" and not (a.tiles_csv or a.name_regex):
        ap.error("give --tiles_csv or --name_regex")
    main(a)
