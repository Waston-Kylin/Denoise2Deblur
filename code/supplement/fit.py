"""Change one component at a time, keeping the final solver and random draws."""

import torch

from deblur import camera
from deblur.solver import PatchSolver, Settings

ARMS = ("native", "raw-skip", "raw-template", "dual-noq")


class RawSkip(PatchSolver):
    """Change only the additive skip from Wz to z. Keep W in all features and u0."""

    def __init__(self, a, n):
        super().__init__(a, n)
        # Filter 0 is the anchor. Filters 1..6 and both descriptors are unchanged.
        # Write in place so the captured CUDA graph observes the new values too.
        self.bank.filters[:, 0].fill_(1)
        self.original = self.sensor.filters[:, 0].clone()

    def train(self, y, i):
        self.sensor.filters[:, 0].copy_(self.original)  # compute u0 = Wy
        yield from super().train(y, i)

    def reset(self, initial_image, i):
        super().reset(initial_image, i)
        self.sensor.filters[:, 0].fill_(1)  # infer from y, including refreshes


class RawTemplate(PatchSolver):
    """Use the observation itself for the first 500 steps. Keep all skips."""

    def train(self, y, i):
        self.first = y
        yield from super().train(y, i)

    def reset(self, initial_image, i):
        super().reset(self.first, i)


def settings(arm, device):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "native":
        return Settings(device=device, scales=(1.0,))
    if arm == "dual-noq":
        return Settings(device=device, probability=0.0)
    return Settings(device=device)


def restore(arm, y, psf, sigma, device):
    config = settings(arm, device)
    solver_type = {"raw-skip": RawSkip, "raw-template": RawTemplate}.get(arm, PatchSolver)
    solver = solver_type(config, len(y))
    src = torch.as_tensor(y, device=device)[None]
    step, prediction, _, _ = next(solver.train(src, camera.regime(psf, sigma)))
    if step != config.steps[-1]:
        raise RuntimeError(f"Unexpected checkpoint at step {step}")
    return prediction
