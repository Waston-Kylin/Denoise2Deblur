"""Three-resolution residual U-Net, initialized at the linear reconstruction."""

import torch
from torch import nn

from . import camera


def conv(a, b, k=3, circular=False):
    return nn.Conv2d(a, b, k, padding=k // 2, padding_mode="circular" if circular else "zeros")


class Block(nn.Module):
    def __init__(self, w, circular=False):
        super().__init__()
        self.net = nn.Sequential(
            conv(w, w, 3, circular), nn.SiLU(inplace=True), conv(w, w, 3, circular)
        )

    def forward(self, x):
        return x + 0.25 * self.net(x)


class Restore(nn.Module):
    """Predict the correction in normalized residual units with additive skip connections."""

    def __init__(self, width=32, blocks=(1, 1, 1), circular=False):
        super().__init__()
        self.head = conv(8, width, 3, circular)
        enc = []
        dec = []

        def stack(w, k):
            return nn.Sequential(*(Block(w, circular) for _ in range(k)))

        w = width
        for count in blocks[:-1]:
            enc.append(nn.ModuleList([stack(w, count), nn.Conv2d(w, 2 * w, 2, stride=2)]))
            dec.insert(
                0, nn.ModuleList([nn.ConvTranspose2d(2 * w, w, 2, stride=2), stack(w, count)])
            )
            w *= 2
        self.enc = nn.ModuleList(enc)
        self.dec = nn.ModuleList(dec)
        self.body = stack(w, blocks[-1])
        self.tail = conv(width, 1, 3, circular)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, z):
        x = self.head(z)
        skips = []
        for block, down in self.enc:
            y = block(x)
            skips.append(y)
            x = down(y)
        x = self.body(x)
        for (up, block), skip in zip(self.dec, reversed(skips)):
            x = block(skip + up(x))
        return self.tail(x).squeeze(1)


def make_model(args):
    return Restore(args.width, args.blocks, args.circular).to(
        device=args.device, memory_format=torch.channels_last
    )


def infer(net, bank, y, index, symmetries=8, chunk=4):
    """Correct the original observation after undoing the eight geometric transforms."""
    base, features = bank.encode(camera.spectrum(y), index)
    n = len(y)
    views = torch.cat([camera.rotate(features, i) for i in range(symmetries)], 0)
    outs = torch.cat(
        [net(t.contiguous(memory_format=torch.channels_last)) for t in views.split(chunk)]
    )
    residual = torch.stack(
        [camera.undo_rotate(out, i) for i, out in enumerate(outs.split(n))]
    ).mean(0)
    return base + bank.scale * residual
