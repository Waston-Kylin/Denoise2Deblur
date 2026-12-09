"""Build the held-out validation set and the two training masks."""
from torch.nn import functional as F

from .operators import grid_mask


def expand_guard(mask, radius):
    if radius == 0:
        return mask.clone()
    return F.max_pool2d(F.pad(mask, (radius,) * 4, mode="circular"), 2 * radius + 1, stride=1)


def validation_sets(image, protocol):
    targets = grid_mask(image, protocol["validation_phase"], protocol["validation_stride"])
    protected = expand_guard(targets, protocol["validation_guard"])
    return targets, protected


def training_sets(image, phase, radius, protected, protocol):
    # Training labels must also be independent of validation-target noise.
    targets = grid_mask(image, phase, protocol["training_stride"]) * (1 - protected)
    hidden = (protected + expand_guard(targets, radius)).clamp(0, 1)
    return targets, hidden
