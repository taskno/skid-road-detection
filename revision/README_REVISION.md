# Revision runs

## Setup

```
pip install -r networks/sam2unet/requirements.txt          # torch 2.4, hydra-core, timm, imageio
pip install timm albumentations scikit-learn scikit-image scipy pyyaml rasterio
```

## Data layout

Keep the two dataset folders exactly as they are. Nothing is merged or moved by hand:

```
data/LA/train_set/images, masks_3m, masks_4m, masks_6m   (+ images_slope, images_rough, images_dsm, images_dtm)
data/LA/test_set/ same sub-folders                       (+ optional centerline/ with 1-px reference lines)
data/AG/train_set/ ... data/AG/test_set/ ...
```

File names must be identical across the sub-folders of one part. The input-raster runs need the four
non-GS rasters as extra sub-folders of `data/LA/train_set` and `data/LA/test_set`. Without `centerline/`,
`evaluate.py` thins the 3 m masks to get the reference centrelines.

## Order of work

**1. Build the new splits next to the originals** `make_splits.py` reads `train_set/` and
`test_set/` and hard-links files into new dataset folders with the same layout, so no extra disk space is used.
Files other than images (e.g. `Thumbs.db`) are ignored.

```
python revision/make_splits.py --mode groups --src data/LA --tiles_csv data/LA_tiles.csv --prefix LA --out data   # block ids for the bootstrap
python revision/make_splits.py --mode union  --src data/LA data/AG --prefix COMB --out data     # combined set
python revision/make_splits.py --mode loso   --src data/LA --tiles_csv data/LA_tiles.csv --prefix LA_loso --out data
python revision/make_splits.py --mode val    --src data/LA --tiles_csv data/LA_tiles.csv --test_frac 0.1 --prefix LA_val --out data
```

- **Combined set.** Both datasets number their tiles from 0, so `union` prefixes every file with its dataset name
  (`LA_10.png`, `AG_10.png`). Only the sub-folders both datasets have are used (GS `images` and the masks); 
- **Aargau blocks.** The Aargau numbering does not follow a grid, so blocks need the tile coordinates from the
  original Aargau data (a CSV `name,site,x,y`). Until `data/AG_blocks` exists, `run_plan.py` skips those runs.

Models trained on `LA`, `AG` or `COMB` are evaluated on both test sets, which also gives the cross-regional transfer test.

**2. Fill in `plan.yaml`.** Paths (relative to the repository root), the original checkpoints under `existing:` and, from the original logs,
the SAM2-UNet batch size (12 or 20). Check the list: `python revision/run_plan.py --plan revision/plan.yaml --list`.

**3. Re-predict the original models and decide the mask width**:

```
python revision/run_plan.py --plan revision/plan.yaml --groups reinfer
python revision/run_plan.py --plan revision/plan.yaml --groups unet_fix
python revision/summarize.py --runs D:/skid/runs --out D:/skid/results
```

Compare `common_*` columns across widths. Set `settings.width` in `plan.yaml` to the winner.

**4. Queue the GPU runs** (about 240 h; restartable; one GPU, one process at a time):

```
python revision/run_plan.py --plan revision/plan.yaml --groups loso ag_blocks seeds
python revision/run_plan.py --plan revision/plan.yaml --groups loss convergence inputs lr
```

**5. Convergence curves.** Score every saved checkpoint (5, 10, 15, 20, … epochs) of the original SAM2 runs (if kept) and of the 40-epoch run:

```
for e in 5 10 15 20 25 30 35 40; do
  python revision/predict.py --arch sam2unext --checkpoint RUN/SAM2-UNeXT-$e.pth --images data/LA/test_set/images --out RUN/pred_e$e
  python revision/evaluate.py --pred RUN/pred_e$e --ref data/LA/test_set/masks_3m --out RUN/eval_e$e.json --bootstrap 0
done
```

**6. Wall-to-wall** with the leave-one-site-out models (each on the site it did not see). Rasterise the 3 m reference, the centrelines and the boundary of the exhaustively digitised area onto the GS grid first.

```
python revision/predict_mosaic.py --arch sam2unext --checkpoint RUNS/sam2unext__LA_loso_<site>__.../SAM2-UNeXT-20.pth \
    --gs8 rasters/<site>_GS_8bit.tif --ref_raster rasters/<site>_ref3m.tif \
    --centerline_raster rasters/<site>_centerline.tif --aoi_raster rasters/<site>_aoi.tif --out w2w/sam2unext_<site>
python revision/evaluate.py --pred w2w/sam2unext_<site>/tiles/pred --ref w2w/sam2unext_<site>/tiles/ref \
    --centerline w2w/sam2unext_<site>/tiles/centerline --out w2w/sam2unext_<site>/eval.json
```

The 8-bit GS raster must be scaled exactly like the training PNGs; otherwise pass `--gs` with the
`--vmin/--vmax` stretch that was used.

**7. Error analysis.** Add `--error_maps DIR` (TP green, FP red, FN blue) and `--strata DIR` (per-tile PNGs
with slope classes 1–4) to any `evaluate.py` call.

**8. Summarise:** `python revision/summarize.py --runs RUNS --out RESULTS` gives `runs_all.csv` and `summary.csv`.