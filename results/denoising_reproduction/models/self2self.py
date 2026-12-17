"""PyTorch port of scut-mingqinchen/Self2Self, commit a512a2e.

Original authors Yuhui Quan, Mingqin Chen, Tongyao Pang and Hui Ji.
Source and original license are retained in references/self2self/.
Changes comprise a PyTorch implementation and a single-channel broadcast
representation of identical channel masks. Released padding and normalization
are preserved, including the original kernel-area/count normalization.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class PartialConv(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.conv = nn.Conv2d(input_channels, output_channels, 3, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_channels))
        self.register_buffer("mask_kernel", torch.ones(1, 1, 3, 3))
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(self, image, observed):
        # One-pixel SYMMETRIC padding in Punet.py, followed by the zero pad
        # inside the released Keras PConv2D. Output height/width grow by two.
        image = F.pad(F.pad(image, (1, 1, 1, 1), mode="replicate"), (1, 1, 1, 1))
        observed = F.pad(F.pad(observed, (1, 1, 1, 1), value=1), (1, 1, 1, 1))
        with torch.no_grad():
            counts = F.conv2d(observed, self.mask_kernel) * self.input_channels
            next_mask = counts.clamp(0, 1)
            ratio = 9.0 / (counts + 1e-8) * next_mask
        output = self.conv(image * observed) * ratio
        output = output + self.bias.view(1, -1, 1, 1)
        return F.leaky_relu(output, 0.1), next_mask


class DropoutConv(nn.Module):
    def __init__(self, input_channels, output_channels, final=False):
        super().__init__()
        self.final = final
        self.conv = nn.Conv2d(input_channels, output_channels, 3)
        gain = 1.0 if final else math.sqrt(2)
        nn.init.normal_(self.conv.weight, std=gain / math.sqrt(9 * input_channels))
        nn.init.zeros_(self.conv.bias)

    def forward(self, image):
        image = F.dropout(image, p=0.3, training=True)
        output = self.conv(F.pad(image, (1, 1, 1, 1), mode="replicate"))
        return torch.sigmoid(output) if self.final else F.leaky_relu(output, 0.1)


class Self2SelfUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList([PartialConv(1, 48)])
        self.encoders.extend(PartialConv(48, 48) for _ in range(6))
        self.decoders = nn.ModuleList([
            nn.Sequential(DropoutConv(96, 96), DropoutConv(96, 96)),
            nn.Sequential(DropoutConv(144, 96), DropoutConv(96, 96)),
            nn.Sequential(DropoutConv(144, 96), DropoutConv(96, 96)),
            nn.Sequential(DropoutConv(144, 96), DropoutConv(96, 96)),
            nn.Sequential(DropoutConv(97, 64), DropoutConv(64, 32)),
        ])
        self.output = DropoutConv(32, 1, final=True)

    def forward(self, image, observed):
        skips = [image]
        hidden, mask = self.encoders[0](image, observed)
        for encoder in self.encoders[1:6]:
            hidden, mask = encoder(hidden, mask)
            hidden = F.max_pool2d(hidden, 2, ceil_mode=True)
            mask = F.max_pool2d(mask, 2, ceil_mode=True)
            skips.append(hidden)
        skips.pop()
        hidden, mask = self.encoders[6](hidden, mask)
        for decoder in self.decoders:
            skip = skips.pop()
            hidden = F.interpolate(hidden, scale_factor=2, mode="nearest")
            height = min(hidden.shape[-2], skip.shape[-2])
            width = min(hidden.shape[-1], skip.shape[-1])
            hidden = torch.cat([hidden[..., :height, :width], skip[..., :height, :width]], dim=1)
            hidden = decoder(hidden)
        return self.output(hidden)


def stochastic_prediction(model, image, samples=100):
    result = torch.zeros_like(image)
    for index in range(samples):
        dimensions = [dimension for bit, dimension in enumerate([-2, -1]) if (index % 4) & (1 << bit)]
        transformed = torch.flip(image, dimensions)
        observed = (torch.rand_like(image) >= 0.3).float()
        prediction = model(transformed * observed, observed)
        result += torch.flip(prediction, dimensions)
    return result / samples
