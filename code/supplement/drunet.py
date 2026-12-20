"""Grayscale UNetRes adapted from cszn/DPIR (Kai Zhang, MIT, see LICENSE.dpir).

https://github.com/cszn/DPIR/tree/15bca3fcc1f3cc51a1f99ccf027691e278c19354/models
The external checkpoint is only used by the supervised DRUNet-HQS comparator.
"""

import hashlib
from pathlib import Path

import torch
from torch import nn


WEIGHT_SHA256 = "e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4"


def _conv(cin, cout):
    return nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False)


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.res = nn.Sequential(_conv(width, width), nn.ReLU(inplace=True), _conv(width, width))

    def forward(self, x):
        return x + self.res(x)


class UNetRes(nn.Module):
    """Preserve DPIR's module names for strict loading of drunet_gray.pth."""

    def __init__(self):
        super().__init__()

        def blocks(c):
            return [ResBlock(c) for _ in range(4)]

        def down(c):
            return nn.Sequential(*blocks(c), nn.Conv2d(c, 2 * c, 2, stride=2, bias=False))

        def up(c):
            return nn.Sequential(nn.ConvTranspose2d(2 * c, c, 2, stride=2, bias=False), *blocks(c))

        self.m_head = _conv(2, 64)
        self.m_down1, self.m_down2, self.m_down3 = down(64), down(128), down(256)
        self.m_body = nn.Sequential(*blocks(512))
        self.m_up3, self.m_up2, self.m_up1 = up(256), up(128), up(64)
        self.m_tail = _conv(64, 1)

    def forward(self, x):
        a = self.m_head(x)
        b = self.m_down1(a)
        c = self.m_down2(b)
        d = self.m_down3(c)
        v = self.m_up3(self.m_body(d) + d)
        v = self.m_up2(v + c)
        v = self.m_up1(v + b)
        return self.m_tail(v + a)


def load(weights, device):
    if weights is None:
        raise ValueError("DRUNet-HQS requires --weights pointing to DPIR's drunet_gray.pth.")
    with Path(weights).open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != WEIGHT_SHA256:
            raise ValueError("Expected the official DPIR grayscale checkpoint (SHA-256 mismatch).")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    model = UNetRes()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)
