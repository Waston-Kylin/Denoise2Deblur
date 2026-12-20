"""DnCNN controls for the BSDS500 comparison.

The eight-layer backbone follows Noise2Self (Joshua Batson, MIT, see
LICENSE.noise2self). The three training objectives use only the observation.
"""

import torch
from torch import nn
from torch.nn import functional as F

from deblur import camera

STEPS = {"direct": 100, "tv": 50, "masked": 300}
FLIPS = ((), (-2,), (-1,), (-2, -1))


def network(masked):
    def conv(cin, cout):
        return nn.Conv2d(cin, cout, 3, padding=1, padding_mode="circular", bias=False)

    layers = [conv(1, 64), nn.ReLU(inplace=True)]
    # One unmasked pass has the same running-stat update as two identical
    # passes with momentum 0.1 when the momentum is 1 - (1 - 0.1)**2.
    for _ in range(6):
        layers += [conv(64, 64), nn.BatchNorm2d(64, momentum=0.1 if masked else 0.19),
                   nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, conv(64, 1))


def schedule(seed, steps):
    rng = torch.Generator().manual_seed(2000 + seed)
    for step in range(steps):
        second = int(torch.randint(64, (), generator=rng))
        flip = int(torch.randint(4, (), generator=rng))
        yield flip, step % 64 + flip * 64, second + flip * 64


def masked_views(y, views):
    """Exclude the fixed validation grid from all 64 training phases."""
    protected = torch.zeros_like(y)
    protected[..., 6::12, 6::12] = 1  # phase 78 of the 12 x 12 grid
    targets = y.new_zeros(64, 1, *y.shape[-2:])
    for i in range(64):
        targets[i, 0, i % 8::8, i // 8::8] = 1
    targets *= 1 - protected

    def mean(x):
        return F.avg_pool2d(F.pad(x, (1,) * 4, mode="circular"), 3, stride=1)

    filled = []
    for j, dims in enumerate(FLIPS):
        hidden = torch.flip(protected + targets, dims)
        visible = 1 - hidden
        safe = views[j:j+1] * visible
        den = mean(visible)
        fill = torch.where(den > 1e-8, mean(safe) / den.clamp_min(1e-8), 0.5)
        filled.append(safe + hidden * fill)
    return torch.cat([torch.flip(targets, d) for d in FLIPS]), torch.cat(filled)


def restore(method, y, psf, seed, device):
    steps = STEPS[method]
    masked = method == "masked"
    cuda = device == "cuda"
    amp = cuda and method != "direct"
    torch.manual_seed(1000 + seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = not amp
    torch.backends.cudnn.allow_tf32 = amp

    obs = torch.as_tensor(y, device=device)[None, None]
    h = camera.psf_response(torch.as_tensor(psf, device=device), len(y))
    model = network(masked).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, fused=cuda, capturable=cuda)
    views = torch.cat([torch.flip(obs, d) for d in FLIPS])
    if masked:
        targets, inputs = masked_views(obs, views)

    def predict(x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
            estimate = model((x - 0.5) / 0.25)
        return 0.5 + 0.25 * estimate.float()

    def blur(x):
        return torch.fft.ifft2(torch.fft.fft2(x) * h).real

    for flip, a, b in schedule(seed, steps):
        optimizer.zero_grad(set_to_none=True)
        z = views[flip:flip+1]
        if masked:
            loss = 0.0
            for i in (a, b):
                u = predict(inputs[i:i+1])
                mask = targets[i:i+1]
                loss = loss + 0.5 * ((blur(u) - z).square() * mask).sum() / mask.sum()
        else:
            u = predict(z)
            loss = (blur(u) - z).square().mean()
            if method == "tv":
                grad = torch.stack([torch.roll(u, -1, d) - u for d in (-2, -1)])
                loss = loss + 0.002 * grad.abs().sum(dim=0).mean()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        # All three use an unmasked, full-precision forward pass at evaluation.
        return (0.5 + 0.25 * model((obs - 0.5) / 0.25))[0, 0].cpu().numpy()
