"""Single-image PnP controls with the schedules used in the report."""

import numpy as np
import torch

from deblur import camera


def _numpy_response(h, n):
    kernel = np.zeros((n, n), dtype=np.float32)
    kernel[:h.shape[0], :h.shape[1]] = h
    return np.fft.fft2(np.roll(kernel, tuple(-(s // 2) for s in h.shape), (0, 1)))


def _hqs_response(h, n, device):
    # Preserve the original FFT backends for BSDS500 (256) and DIV2K (512).
    if n == 512:
        return torch.as_tensor(_numpy_response(h, n), device=device)
    return camera.psf_response(torch.as_tensor(h, device=device), n)


def _schedule(sigma, alpha, steps):
    levels = np.geomspace(49 / 255, sigma, steps).astype(np.float32)
    return zip(alpha * sigma**2 / levels**2, levels)


def _bm3d(y, h, sigma, admm):
    import bm3d

    profile = bm3d.BM3DProfile()
    profile.num_threads = 1

    def denoise(x, level):
        result = bm3d.bm3d(np.ascontiguousarray(x), float(level), profile=profile)
        return np.asarray(result, dtype=np.float32)

    if admm:
        H = _numpy_response(h, len(y)).astype(np.complex128)
    else:
        H = _hqs_response(h, len(y), "cpu").numpy()
    power, adj = np.abs(H)**2, H.conj() * np.fft.fft2(y)

    if admm:
        # The unscaled multiplier q stays valid as rho changes.
        z = y.astype(np.float64)
        q = np.zeros_like(z)
        for level in np.geomspace(49 / 255, sigma, 24):
            rho = 0.5 * sigma * sigma / (level * level)
            x = np.fft.ifft2((adj + np.fft.fft2(rho * z - q)) / (power + rho)).real
            z = denoise(x + q / rho, level)
            q += rho * (x - z)
    else:
        z = y.copy()
        for rho, level in _schedule(sigma, 0.32, 24):
            x = np.fft.ifft2((adj + rho * np.fft.fft2(z)) / (power + rho)).real
            z = denoise(x, level)
    return z


@torch.no_grad()
def _drunet(y, h, sigma, device, weights):
    from .drunet import load

    model = load(weights, device)
    z = torch.as_tensor(y, device=device)[None, None]
    H = _hqs_response(h, len(y), device)
    power, adj = H.abs().square(), H.conj() * torch.fft.fft2(z)
    for j, (rho, level) in enumerate(_schedule(sigma, 0.20, 16)):
        x = torch.fft.ifft2((adj + float(rho) * torch.fft.fft2(z)) / (power + float(rho))).real
        # One orientation per iteration, cycling through the eight symmetries.
        v = camera.rotate(x, j % 8)
        denoised = model(torch.cat([v, torch.full_like(v, float(level))], dim=1))
        z = camera.undo_rotate(denoised, j % 8)
    return z[0, 0].cpu().numpy()


def restore(method, y, h, sigma, device, weights=None):
    """Return the last denoised iterate. Both BM3D methods always use the CPU."""
    if method in ("hqs", "admm"):
        return _bm3d(y, h, sigma, admm=method == "admm")
    if method == "drunet":
        return _drunet(y, h, sigma, device, weights)
    raise ValueError(f"Unknown PnP method: {method}")
