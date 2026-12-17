"""Port the basic two-level n2v/CSBDeep U-Net to PyTorch.

Adapted from the source snapshots under references/noise2void/.
Copyright (c) 2018 Uwe Schmidt, Martin Weigert.
Copyright (c) 2019 Tim-Oliver Buchholz, Alexander Krull.
BSD-3-Clause terms are retained in references/noise2void/LICENSE.txt.
"""

from torch import cat, nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, input_channels, output_channels):
        convolution = nn.Conv2d(input_channels, output_channels, 5, padding=2)
        nn.init.xavier_uniform_(convolution.weight)
        nn.init.zeros_(convolution.bias)
        # Keras retains 0.99 of the old running statistic. PyTorch's momentum
        # is the contribution of the NEW batch, hence 0.01 here.
        super().__init__(
            convolution,
            nn.BatchNorm2d(output_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(),
        )


class Noise2VoidUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_first = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 32))
        self.encoder_second = nn.Sequential(ConvBlock(32, 64), ConvBlock(64, 64))
        self.middle = nn.Sequential(ConvBlock(64, 128), ConvBlock(128, 64))
        # These decoder widths follow the released unet_block implementation.
        self.decoder_second = nn.Sequential(ConvBlock(128, 32), ConvBlock(32, 32))
        self.decoder_first = nn.Sequential(ConvBlock(64, 32), ConvBlock(32, 32))
        self.output = nn.Conv2d(32, 1, 1)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, image):
        first = self.encoder_first(image)
        second = self.encoder_second(F.max_pool2d(first, 2))
        middle = self.middle(F.max_pool2d(second, 2))
        up_second = F.interpolate(middle, size=second.shape[-2:], mode="nearest")
        decoded = self.decoder_second(cat([up_second, second], dim=1))
        up_first = F.interpolate(decoded, size=first.shape[-2:], mode="nearest")
        return self.output(self.decoder_first(cat([up_first, first], dim=1)))
