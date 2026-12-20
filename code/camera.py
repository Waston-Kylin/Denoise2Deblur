"""The four measured Gaussian cameras, periodic filtering and training-patch grid."""

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

REGIMES = {
    "standard_low": (9, 1.6, 5 / 255),
    "standard_high": (9, 1.6, 25 / 255),
    "strong_low": (21, 3.2, 5 / 255),
    "strong_high": (21, 3.2, 25 / 255),
}


def get_kernel(side, blur):
    axis = np.arange(-(side // 2), side // 2 + 1)
    kernel = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / (2 * blur**2))
    return (kernel / kernel.sum()).astype(np.float32)


def fingerprint(observed, psf, sigma):
    h = hashlib.sha256(b"deblur-observation-v1\0")
    for values in (observed, psf):
        array = np.ascontiguousarray(values, dtype="<f4")
        h.update(np.asarray(array.shape, dtype="<u8").tobytes())
        h.update(array.tobytes())
    h.update(np.asarray(sigma, dtype="<f8").tobytes())
    return h.hexdigest()


def psf_response(psf, side):
    """Fourier response of a centred, odd, reflection-symmetric blur kernel."""
    ky, kx = psf.shape[-2:]
    if ky > side or kx > side or ky % 2 == 0 or kx % 2 == 0:
        raise ValueError("Kernel must have odd support and fit the output.")
    shifted = torch.nn.functional.pad(psf, (0, side - kx, 0, side - ky))
    return torch.fft.fft2(torch.roll(shifted, (-(ky // 2), -(kx // 2)), (-2, -1)))


def grid(side, device, dtype=torch.float32):
    freq = torch.fft.fftfreq(side, device=device, dtype=dtype)
    return torch.meshgrid(freq, freq, indexing="ij")


def spectrum(x):
    return torch.fft.fft2(x, norm="ortho")


def spatial(z):
    return torch.fft.ifft2(z, norm="ortho").real


def shrink_filter(h, power, sigma, density):
    """Inverse regularized by a first-derivative penalty, preserving the DC mode."""
    return h.conj() / (h.abs().square() + (sigma**2 / density) * power)


def rotate(tensor, k):
    y = torch.rot90(tensor, k % 4, (-2, -1))
    return y.flip(-1) if k >= 4 else y


def undo_rotate(tensor, k):
    y = tensor.flip(-1) if k >= 4 else tensor
    return torch.rot90(y, -k % 4, (-2, -1))


class Bank:
    """A regularized inverse, six image channels and two camera descriptors."""

    def __init__(self, kernels, sigmas, n, density=0.00065):
        self.n = n
        self.sig = sigmas[:, None, None]
        self.h = psf_response(kernels, n)
        self.grid = grid(n, kernels.device)
        fy, fx = self.grid
        rad2 = fy**2 + fx**2
        self.rad2 = rad2
        self.density = density
        # Scale and noise descriptors. The blur descriptor is a second moment,
        # evaluated on the PSF itself, so it can be interpolated across widths.
        coord = torch.arange(kernels.shape[-1], device=kernels.device) - kernels.shape[-1] // 2
        length = (kernels * coord.square()).sum((-2, -1)).sqrt()
        self.length = length
        self.channels = torch.stack([torch.log2(length / 2), torch.log2(sigmas / 0.04)], 1)

        def wiener(m):
            return shrink_filter(self.h, rad2, self.sig, density * m)

        low = torch.exp(-2 * math.pi**2 * 4**2 * rad2)
        low2 = torch.exp(-2 * math.pi**2 * 12**2 * rad2)
        self.scale = 0.05
        base = wiener(1.0)
        self.filters = torch.stack(
            [
                base,
                base * (1 - low),
                wiener(8) - base,
                wiener(0.125) - base,
                base - 1,
                (1 - low).expand_as(base),
                (0.5 * (low - low2)).expand_as(base),
            ],
            1,
        )
        self.inputs = 8

    def encode(self, yhat, index):
        """yhat is the unitary FFT of y of shape B,H,W."""
        fields = spatial(yhat[:, None] * self.filters[index])
        ch = self.channels[index][:, :, None, None].expand(-1, -1, self.n, self.n)
        return fields[:, 0], torch.cat([fields[:, 1:] / self.scale, ch], 1)

    def simulate(self, clean, index):
        """Blur one batch of training templates and add fresh independent noise."""
        noise = torch.randn_like(clean)
        return self.h[index] * spectrum(clean) + self.sig[index] * spectrum(noise)


def padded_kernel(h, size=21):
    s = (size - h.shape[-1]) // 2
    assert h.shape[-1] == h.shape[-2] and size >= h.shape[-1] and h.shape[-1] + 2 * s == size
    return F.pad(h, (s, s, s, s))


def bank_for(regimes, n, device, density=0.00065):
    cfg = [REGIMES[r] for r in regimes]
    kernels = torch.stack(
        [
            padded_kernel(torch.tensor(get_kernel(side, blur), device=device))
            for side, blur, _ in cfg
        ]
    )
    sigma = torch.tensor([s for _, _, s in cfg], device=device)
    return Bank(kernels, sigma, n, density)


def resample(x, origin, scale, m):
    """SEI-style periodic bicubic resampling. Only compute the requested crop."""
    n = x.shape[-1]
    t = torch.arange(m, device=x.device, dtype=x.dtype)
    loc = (t[None, None] / scale[:, None, None] + origin[:, :, None]).remainder(n) + 2
    grid = 2 * loc / (n + 3) - 1
    gy = grid[:, 0, :, None].expand(-1, -1, m)
    gx = grid[:, 1, None, :].expand(-1, m, -1)
    return F.grid_sample(
        F.pad(x[:, None], (2, 2, 2, 2), mode="circular"),
        torch.stack([gx, gy], -1),
        mode="bicubic",
        align_corners=True,
        padding_mode="border",
    )[:, 0]


def validate(y, h, sigma):
    if y.ndim != 2 or h.ndim != 2 or any(d <= 0 for d in h.shape):
        raise ValueError("Expected a grayscale image and one 2D PSF.")
    if any(p % 2 == 0 or p > n for p, n in zip(h.shape, y.shape)):
        raise ValueError("The centered PSF must have odd dimensions and fit the image.")
    if not np.isfinite(y).all() or not np.isfinite(h).all():
        raise ValueError("All pixels must be finite.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Supply the Gaussian noise standard deviation in units of [0,1].")
    if np.min(h) < 0 or abs(float(np.sum(h, dtype=np.float64)) - 1.0) > 1.0e-5:
        raise ValueError("The PSF must be nonnegative and sum to one.")


def regime(psf, sigma):
    """Reject inputs outside the four tested regimes instead of silently rounding."""
    for i, (side, blur, sd) in enumerate(REGIMES.values()):
        h = get_kernel(side, blur)
        if (
            h.shape == psf.shape
            and np.allclose(psf, h, atol=1.0e-8, rtol=1.0e-6)
            and abs(sd - sigma) < 1.0e-8
        ):
            return i
    raise ValueError(
        "The single-photo experiment supports only the four documented Gaussian cameras."
    )
