"""Known circular blur, its adjoint and damped inverse, and periodic differences."""
import numpy as np
import torch


def make_psf(kind):
    if kind == "gaussian":
        grid = np.arange(-4, 5, dtype=np.float64)
        psf = np.exp(-(grid[:, None] ** 2 + grid[None, :] ** 2) / (2 * 1.6**2))
    elif kind == "motion":
        psf = np.ones((1, 9), dtype=np.float64)
    else:
        raise ValueError(kind)
    return (psf / psf.sum()).astype(np.float32)


class CircularBlur:
    """Circular convolution and Tikhonov inversion with a centered 2D PSF."""

    def __init__(self, psf, shape, device="cpu", dtype=torch.float32):
        kernel = torch.as_tensor(psf, device=device, dtype=dtype)
        padded = torch.zeros(shape, device=device, dtype=dtype)
        padded[:kernel.shape[0], :kernel.shape[1]] = kernel
        padded = torch.roll(padded, (-(kernel.shape[0] // 2), -(kernel.shape[1] // 2)), (-2, -1))
        # For an origin-centered circular PSF, reflection maps index j to -j modulo the axis length.
        self.reflection_axes = tuple(
            axis for axis in (-2, -1)
            if torch.equal(padded, torch.roll(padded.flip((axis,)), 1, axis))
        )
        self.spectrum = torch.fft.fft2(padded)
        self.power = self.spectrum.abs().square()

    def apply(self, image):
        return torch.fft.ifft2(torch.fft.fft2(image) * self.spectrum).real

    def adjoint(self, image):
        return torch.fft.ifft2(torch.fft.fft2(image) * self.spectrum.conj()).real

    def inverse_filter(self, regularization):
        return self.spectrum.conj() / (self.power + regularization)

    def inverse(self, image, regularization):
        return torch.fft.ifft2(torch.fft.fft2(image) * self.inverse_filter(regularization)).real


def gradient(image):
    return torch.stack((torch.roll(image, -1, -2) - image, torch.roll(image, -1, -1) - image), dim=0)


def gradient_adjoint(field):
    return torch.roll(field[0], 1, -2) - field[0] + torch.roll(field[1], 1, -1) - field[1]


def total_variation(image):
    return gradient(image).abs().sum(dim=0).mean()


def grid_mask(image, phase, width=4):
    mask = torch.zeros_like(image)
    mask[..., phase % width::width, phase // width::width] = 1
    return mask
