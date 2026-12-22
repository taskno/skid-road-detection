"""Predict a folder of tiles with any of the three models and save raw
probabilities as <name>.npy (float16). --png also writes an 8-bit PNG of the
probability (value = round(255 * p), no rescaling) for viewing.

Example
  python revision/predict.py --arch sam2unext --checkpoint runs/X/SAM2-UNeXT-20.pth \
      --images data/LA_random/test/images --out runs/X/pred
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from revision.predictors import Predictor, load_rgb  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["unet", "sam2unet", "sam2unext"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--repo", default=None, help="submodule path (default networks/<arch>)")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    names = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".png", ".jpg")))
    predict = Predictor(a.arch, a.checkpoint, a.repo)
    for i in range(0, len(names), a.batch):
        chunk = names[i:i + a.batch]
        probs = predict(np.stack([load_rgb(os.path.join(a.images, n)) for n in chunk]))
        for n, p in zip(chunk, probs):
            stem = os.path.splitext(n)[0]
            np.save(os.path.join(a.out, stem + ".npy"), p.astype(np.float16))
            if a.png:
                Image.fromarray(np.round(p * 255).astype(np.uint8)).save(os.path.join(a.out, stem + ".png"))
    print(f"{len(names)} tiles predicted -> {a.out}")
