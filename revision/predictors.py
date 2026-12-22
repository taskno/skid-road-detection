"""One prediction path for all three architectures.

Returns raw road probabilities at the tile's native size (150 x 150 px):
  * UNet: corrected model, sigmoid applied once;
  * SAM2-UNet / SAM2-UNeXT: same preprocessing and upsampling as the pinned
    test.py, but WITHOUT the per-tile min-max rescaling, so that a threshold
    of 0.5 means a probability of 0.5 for every model.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIZES = {"sam2unet": 352, "sam2unext": 1024}


class Predictor:
    def __init__(self, arch, checkpoint, repo=None, device=None):
        self.arch = arch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if arch == "unet":
            sys.path.insert(0, os.path.join(ROOT, "networks", "unet"))
            from model import UNet
            self.model = UNet()
        else:
            if repo is None:
                repo = os.path.join(ROOT, "networks", arch)
            sys.path.insert(0, os.path.abspath(repo))
            from torchvision import transforms
            size = SIZES[arch]
            self.tf = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            if arch == "sam2unet":
                from SAM2UNet import SAM2UNet
                self.model = SAM2UNet()
            else:
                from SAM2UNeXT import SAM2UNeXT
                self.model = SAM2UNeXT()
        state = torch.load(checkpoint, map_location="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, rgb):
        """rgb: uint8 array (N, H, W, 3) or (H, W, 3). Returns float32 (N, H, W)."""
        single = rgb.ndim == 3
        if single:
            rgb = rgb[None]
        h, w = rgb.shape[1:3]
        if self.arch == "unet":
            x = torch.from_numpy(rgb).float().permute(0, 3, 1, 2) / 255.0
            x = (x - 0.5) / 0.5                     # same as the training normalisation
            logits = self.model(x.to(self.device))
        else:
            x = torch.stack([self.tf(Image.fromarray(t)) for t in rgb]).to(self.device)
            out = self.model(x)
            logits = out[0] if self.arch == "sam2unet" else out
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        prob = torch.sigmoid(logits)[:, 0].float().cpu().numpy()
        return prob[0] if single else prob


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))
