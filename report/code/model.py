"""Reconstruct a masked image with a direct, identity-residual or inverse-residual DnCNN."""
import torch
from torch import nn
from torch.nn import functional as F

from .operators import CircularBlur
from .dncnn import DnCNN


class KnownBlur(CircularBlur):
    def __init__(self, psf, shape, device="cpu", dtype=torch.float32):
        super().__init__(psf, shape, device, dtype)
        self.psf = torch.as_tensor(psf, dtype=dtype, device=device)


def visible_fill3(observation, hidden):
    """Fill from a periodic 3 x 3 visible mean, falling back to 0.5."""
    visible = 1 - hidden
    safe = observation * visible
    num = F.avg_pool2d(F.pad(safe, (1,) * 4, mode="circular"), 3, stride=1)
    den = F.avg_pool2d(F.pad(visible, (1,) * 4, mode="circular"), 3, stride=1)
    fill = torch.where(den > 1e-8, num / den.clamp_min(1e-8), 0.5)
    return safe + hidden * fill


class Reconstruction(nn.Module):
    """Apply the selected direct, identity-residual or inverse-residual map."""

    def __init__(self, operator, setting):
        super().__init__()
        self.net = DnCNN(1, num_of_layers=8)
        self.physical = setting.get("physical", False)
        self.residual = self.physical or setting.get("identity_residual", False)
        for module in self.net.modules():
            if isinstance(module, nn.Conv2d):
                module.padding_mode = "circular"
        if self.residual and setting.get("zero_init", True):
            nn.init.zeros_(self.net.dncnn[-1].weight)
        self.register_buffer("psf", operator.psf.clone())
        self.register_buffer("fixed_gamma", torch.tensor(
            setting.get("gamma_c", 20.0) * setting["sigma"]**2 + 1e-6,
            device=operator.psf.device))
        self._operators = {}

    def gamma(self):
        return self.fixed_gamma

    def operator_for(self, image):
        key = (tuple(image.shape[-2:]), str(image.device), image.dtype)
        if key not in self._operators:
            self._operators[key] = KnownBlur(self.psf, key[0], image.device, image.dtype)
        return self._operators[key]

    def forward(self, observation, hidden):
        safe = visible_fill3(observation, hidden)
        if not self.residual:
            return 0.5 + 0.25 * self.net((safe - 0.5) / 0.25)
        initial = self.operator_for(safe).inverse(safe, self.gamma()) if self.physical else safe
        return initial + 0.25 * self.net((initial - 0.5) / 0.25)
