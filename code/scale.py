"""Periodic resampling for the synthetic scale target."""
import torch
from torch.nn import functional as F


def downscale_target(image, generator):
    """Sample a randomly translated, periodic bicubic grid at its original shape."""
    height, width = image.shape[-2:]
    scale = (0.5, 0.75)[int(torch.randint(2, (), generator=generator).item())]
    row = int(torch.randint(height, (), generator=generator).item())
    col = int(torch.randint(width, (), generator=generator).item())
    yy = (torch.arange(height, device=image.device, dtype=image.dtype) / scale + row).remainder(height) + 2
    xx = (torch.arange(width, device=image.device, dtype=image.dtype) / scale + col).remainder(width) + 2
    gy, gx = torch.meshgrid(2 * yy / (height + 3) - 1, 2 * xx / (width + 3) - 1, indexing="ij")
    grid = torch.stack((gx, gy), -1)[None].expand(image.shape[0], -1, -1, -1)
    return F.grid_sample(F.pad(image, (2, 2, 2, 2), mode="circular"), grid,
                         mode="bicubic", padding_mode="border", align_corners=True)
