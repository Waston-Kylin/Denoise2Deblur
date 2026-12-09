"""Compute the masked observation, consistency, scale and optional TV losses."""
import torch

from .masking import training_sets
from .operators import total_variation
from .scale import downscale_target


def training_objective(model, operator, y, protected, setting, protocol, step, masks, pseudo_rng):
    """Compute the masked data, TV, consistency and scale terms for one Adam update."""
    model.train()
    phases = protocol["training_stride"] ** 2
    phase1 = (step - 1) % phases
    phase2 = int(torch.randint(phases, (), generator=masks).item())
    targets1, hidden1 = training_sets(y, phase1, 0, protected, protocol)
    targets2, hidden2 = training_sets(y, phase2, 0, protected, protocol)

    flip = int(torch.randint(4, (), generator=masks).item())
    dims = [axis for bit, axis in enumerate((-2, -1))
            if flip & (1 << bit) and axis in operator.reflection_axes]
    observation, targets1, hidden1, targets2, hidden2 = [
        torch.flip(tensor, dims) for tensor in (y, targets1, hidden1, targets2, hidden2)
    ]
    # The two real views each update the shared BatchNorm running statistics.
    u1 = model(observation, hidden1)
    u2 = model(observation, hidden2)
    fit = 0.5 * sum(
        ((operator.apply(u) - observation).square() * targets).sum() / targets.sum()
        for u, targets in ((u1, targets1), (u2, targets2))
    )
    tv = 0.5 * (total_variation(u1) + total_variation(u2)) if setting.get("tv", 0) else y.new_zeros(())
    consistency = 0.5 * (u1 - u2).square().mean()

    scale_loss = y.new_zeros(())
    ramp = min(1.0, max(0.0, (step - protocol["warmup"]) / protocol["ramp"]))
    if setting.get("scale", 0) and ramp:
        midpoint = 0.5 * (u1.detach() + u2.detach())
        target = downscale_target(midpoint, pseudo_rng)
        noise = setting["sigma"] * torch.randn(y.shape, device="cpu", generator=pseudo_rng).to(y.device)
        synthetic = operator.apply(target) + noise
        model.eval()  # Freeze BatchNorm statistics during the synthetic forward pass.
        reconstruction = model(synthetic, hidden2)
        model.train()
        scale_loss = (reconstruction - target).square().mean()

    loss = (fit + setting.get("tv", 0) * tv + setting.get("consistency", 0) * consistency
            + ramp * (setting.get("scale", 0) * scale_loss))
    return loss, fit, tv, consistency, scale_loss
