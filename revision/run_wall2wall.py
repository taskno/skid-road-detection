"""Wall-to-wall evaluation of the Lower Austria sites (HE.2, HE.7, R2.7, R2.9).

For every site raster set in --raster_dir and every architecture:
  1. take the leave-one-site-out model that did NOT see this site
     (mapping from check_report.json, written by check_rasters.py);
  2. predict the whole site (predict_mosaic.py);
  3. evaluate it against the 3 m reference inside the forest (evaluate.py).
Finished steps are skipped, so the script can be stopped and restarted.
Afterwards it writes to --results:
  wall2wall_sites.csv   one row per site and model, with the score of the
                        same model on that site's test tiles for comparison
  wall2wall_pooled.csv  one row per model, all sites pooled
  wall2wall_pr.csv      precision-recall curve per model, all sites pooled

  python revision/run_wall2wall.py --plan revision/plan.yaml --raster_dir data/wall2wall
  python revision/run_wall2wall.py --plan revision/plan.yaml --raster_dir data/wall2wall --list
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from revision import evaluate as ev  # noqa: E402
from revision import run_plan as rp  # noqa: E402

CKPT = {"unet": "UNetModel.pth", "sam2unet": "SAM2-UNet-{e}.pth", "sam2unext": "SAM2-UNeXT-{e}.pth"}
SUFFIX = {"gs": "_gs_gray8.tif", "ref": "_mask_3m.tif", "cl": "_mask_1px.tif", "area": "_mask_area.tif"}
TOLS = [1.0, 1.5, 2.0, 3.0]


def loso_runs(p):
    """{(arch, tile_site): Run} for the leave-one-site-out runs of the plan."""
    width = p["settings"]["width"]
    out = {}
    for r in rp.build_runs(p):
        if (r.group == "loso" or "loso" in (r.also or [])) and r.width == width and r.split.startswith("LA_loso_"):
            out[(r.arch, r.split[len("LA_loso_"):])] = r
    return out


def tile_score(run_dir, split):
    path = os.path.join(run_dir, f"eval_common__{split}.json")
    if not os.path.isfile(path):
        return {}
    m = json.load(open(path))["metrics"]
    return {f"tiles_{k}": m.get(k) for k in ("quality@1.5", "iou", "precision", "recall")}


def pooled(rows_by_site):
    """Sum the per-tile counts of several sites and compute the metrics again."""
    total = None
    for path in rows_by_site:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                vals = {k: float(v) for k, v in r.items() if k != "name"}
                total = vals if total is None else {k: total[k] + vals[k] for k in total}
    return ev.metrics(total, TOLS, 0.5) if total else {}


def main(a):
    with open(a.plan, encoding="utf-8") as f:
        p = rp.resolve_paths(yaml.safe_load(f))
    report_path = os.path.join(a.raster_dir, "check_report.json")
    if not os.path.isfile(report_path):
        raise SystemExit("Run revision/check_rasters.py first.")
    report = json.load(open(report_path))
    bad = {s: r["problems"] for s, r in report.items() if r.get("problems")}
    if bad and not a.force:
        raise SystemExit(f"check_rasters.py reported problems: {bad}\nFix them, or rerun with --force.")
    runs = loso_runs(p)
    out_root = os.path.join(p["paths"]["runs"], "wall2wall")
    py = p.get("python", sys.executable)
    jobs = []
    for site, rep in sorted(report.items()):
        tsite = rep.get("tile_site")
        if not tsite:
            print(f"{site}: no matching tile site in check_report.json, skipped")
            continue
        for arch in a.archs:
            r = runs.get((arch, tsite))
            if r is None:
                print(f"{site}/{arch}: no leave-one-site-out run for {tsite} in the plan, skipped")
                continue
            run_dir = os.path.join(p["paths"]["runs"], r.id)
            ckpt = os.path.join(run_dir, CKPT[arch].format(e=r.epoch))
            jobs.append((site, tsite, arch, r, run_dir, ckpt, os.path.join(out_root, f"{arch}__{site}")))

    if a.list:
        for site, tsite, arch, r, run_dir, ckpt, out in jobs:
            state = "done" if os.path.isfile(os.path.join(out, "eval.json")) else \
                    ("checkpoint missing" if not os.path.isfile(ckpt) else "to do")
            print(f"{site} (model held out {tsite})  {arch:9s}  {state:18s}  {ckpt}")
        return

    for site, tsite, arch, r, run_dir, ckpt, out in jobs:
        if not os.path.isfile(ckpt):
            print(f"[{arch} {site}] checkpoint not found: {ckpt}, skipped")
            continue
        os.makedirs(out, exist_ok=True)
        f = lambda k: os.path.join(a.raster_dir, site + SUFFIX[k])
        steps = []
        c = [py, os.path.join(HERE, "predict_mosaic.py"), "--arch", arch, "--checkpoint", ckpt,
             "--gs8", f("gs"), "--ref_raster", f("ref"), "--centerline_raster", f("cl"),
             "--aoi_raster", f("area"), "--out", out, "--eval_tile", str(a.eval_tile)]
        if arch != "unet":
            c += ["--repo", p["paths"][f"{arch}_repo"]]
        steps.append(("predict", os.path.join(out, "predict.done"), c))
        tiles = os.path.join(out, "tiles")
        steps.append(("evaluate", os.path.join(out, "eval.json"),
                      [py, os.path.join(HERE, "evaluate.py"), "--pred", os.path.join(tiles, "pred"),
                       "--ref", os.path.join(tiles, "ref"), "--centerline", os.path.join(tiles, "centerline"),
                       "--out", os.path.join(out, "eval.json"), "--per_tile", os.path.join(out, "tiles.csv")]))
        for step, done, cmd in steps:
            if os.path.exists(done):
                continue
            print(f"[{arch} {site}] {step} ...", flush=True)
            with open(os.path.join(out, f"{step}.log"), "w") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            if rc != 0:
                print(f"[{arch} {site}] {step} FAILED, see {os.path.join(out, step + '.log')}")
                break

    # ---------------------------------------------------------------- results
    os.makedirs(a.results, exist_ok=True)
    site_rows, by_arch = [], {}
    for site, tsite, arch, r, run_dir, ckpt, out in jobs:
        res_path = os.path.join(out, "eval.json")
        if not os.path.isfile(res_path):
            continue
        res = json.load(open(res_path))
        st = json.load(open(os.path.join(out, "site_stats.json")))
        m = res["metrics"]
        row = {"arch": arch, "site": site, "tile_site": tsite, "eval_tiles": res["n_tiles"],
               "forest_km2": st["forest_km2"], "road_share_in_forest": st["road_share_in_forest"],
               "predicted_share_in_forest": st["predicted_share_in_forest"],
               **{k: m.get(k) for k in ("quality@1.5", "completeness@1.5", "correctness@1.5", "iou", "f1",
                                         "precision", "recall", "breaks_per_km", "fragments_per_km",
                                         "ref_length_km")},
               "quality_ci95": res.get("ci95", {}).get("quality@1.5"),
               **tile_score(run_dir, r.split)}
        site_rows.append(row)
        by_arch.setdefault(arch, []).append((out, res, st))
    if not site_rows:
        print("No finished sites yet.")
        return
    with open(os.path.join(a.results, "wall2wall_sites.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(site_rows[0]))
        w.writeheader()
        w.writerows(site_rows)

    pooled_rows, pr_rows = [], []
    for arch, items in sorted(by_arch.items()):
        m = pooled([os.path.join(out, "tiles.csv") for out, _, _ in items])
        km2 = sum(st["forest_km2"] for _, _, st in items)
        share = lambda k: sum(st[k] * st["forest_km2"] for _, _, st in items) / km2
        pooled_rows.append({"arch": arch, "sites": len(items), "forest_km2": km2,
                            "road_share_in_forest": share("road_share_in_forest"),
                            "predicted_share_in_forest": share("predicted_share_in_forest"),
                            **{k: m.get(k) for k in (
            "quality@1.5", "completeness@1.5", "correctness@1.5", "iou", "f1", "precision", "recall",
            "breaks_per_km", "fragments_per_km", "ref_length_km")}})
        tp = np.sum([res["pr_counts"]["tp"] for _, res, _ in items], axis=0)
        fp = np.sum([res["pr_counts"]["fp"] for _, res, _ in items], axis=0)
        pos = sum(res["pr_counts"]["positives"] for _, res, _ in items)
        for t, a_tp, a_fp in zip(items[0][1]["pr_counts"]["thresholds"], tp, fp):
            pr_rows.append({"arch": arch, "threshold": round(t, 2), "precision": a_tp / max(a_tp + a_fp, 1),
                            "recall": a_tp / max(pos, 1)})
    for name, rows in (("wall2wall_pooled.csv", pooled_rows), ("wall2wall_pr.csv", pr_rows)):
        with open(os.path.join(a.results, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("\nWhole-site results (all sites pooled, threshold 0.5):")
    for r in pooled_rows:
        print(f"  {r['arch']:9s} quality {r['quality@1.5']:.3f}  precision {r['precision']:.3f}  "
              f"recall {r['recall']:.3f}  road share in forest {r['road_share_in_forest']:.2%}  "
              f"breaks/km {r['breaks_per_km']:.1f}")
    print(f"-> {a.results}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--raster_dir", required=True)
    ap.add_argument("--archs", nargs="+", default=["sam2unext", "sam2unet", "unet"],
                    choices=["unet", "sam2unet", "sam2unext"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--eval_tile", type=int, default=1000)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if check_rasters.py reported problems")
    main(ap.parse_args())
