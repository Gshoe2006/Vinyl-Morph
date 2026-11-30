"""4x upscaling with Real-ESRGAN (RealESRGAN_x4plus).

The network (RRDBNet) is written out here rather than taken from the
`realesrgan`/`basicsr` packages, which pin old torchvision APIs. The weights
are downloaded once from the official Real-ESRGAN release and loaded with
`weights_only=True`, so the file can only supply tensors, never run code.
"""
import os
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

WEIGHTS_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
)
WEIGHTS_SHA256_PREFIX = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
CACHE_DIR = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "vinyl-morph", "models"
)
SCALE = 4


class _ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = _ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = _ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = _ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """The ESRGAN generator used by RealESRGAN_x4plus (4x, 23 blocks)."""

    def __init__(self, num_feat: int = 64, num_block: int = 23, num_grow_ch: int = 32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class Upscaler:
    def __init__(self, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.model: Optional[RRDBNet] = None

    def _weights_path(self, notify: Callable[[str], None]) -> str:
        path = os.path.join(CACHE_DIR, "RealESRGAN_x4plus.pth")
        if not os.path.isfile(path):
            os.makedirs(CACHE_DIR, exist_ok=True)
            notify("Downloading the Real-ESRGAN upscaler (64 MB, first use only)...")
            tmp = path + ".part"
            torch.hub.download_url_to_file(WEIGHTS_URL, tmp, hash_prefix=WEIGHTS_SHA256_PREFIX,
                                           progress=False)
            os.replace(tmp, path)
        return path

    def load(self, notify: Callable[[str], None]):
        if self.model is not None:
            return
        state = torch.load(self._weights_path(notify), map_location="cpu", weights_only=True)
        state = state.get("params_ema", state.get("params", state))
        model = RRDBNet()
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
        self.model = model.to(self.device, dtype=self.dtype)

    @torch.no_grad()
    def upscale(
        self,
        image: Image.Image,
        notify: Callable[[str], None] = lambda _m: None,
        tile: int = 256,
        pad: int = 12,
    ) -> Image.Image:
        """Returns `image` upscaled 4x. Works in overlapping tiles so memory
        stays small on integrated GPUs."""
        self.load(notify)
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        _, _, h, w = x.shape
        out = torch.zeros((1, 3, h * SCALE, w * SCALE), dtype=torch.float32)

        for top in range(0, h, tile):
            for left in range(0, w, tile):
                bottom, right = min(top + tile, h), min(left + tile, w)
                # Pad each tile with its neighbours' pixels to hide seams.
                t0, l0 = max(top - pad, 0), max(left - pad, 0)
                b0, r0 = min(bottom + pad, h), min(right + pad, w)
                piece = x[:, :, t0:b0, l0:r0].to(self.device, dtype=self.dtype)
                result = self.model(piece).float().cpu()
                oy, ox = (top - t0) * SCALE, (left - l0) * SCALE
                out[:, :, top * SCALE:bottom * SCALE, left * SCALE:right * SCALE] = result[
                    :, :, oy:oy + (bottom - top) * SCALE, ox:ox + (right - left) * SCALE
                ]

        arr = (out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round()
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")

    def unload(self):
        self.model = None
