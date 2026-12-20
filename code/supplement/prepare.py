"""Prepare four noisy observations per photograph and separate scoring references."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage import color, data, img_as_float32

from deblur import camera


def sources(args):
    """Keep the original photo order because each noise seed depends on it."""
    if args.split == "div2k":
        if args.div2k is None:
            raise ValueError("Provide --div2k pointing to DIV2K_valid_HR.")
        for i in range(801, 901):
            yield f"div2k_{i:04d}", args.div2k / f"{i:04d}.png", 620000 + i
        return
    if args.split in ("camera", "development"):
        yield "camera", None, 8100
        if args.split == "camera":
            return
        yield "grass", None, 8101
        if args.kodak is None:
            raise ValueError("Provide --kodak containing kodim04.png and kodim19.png.")
        yield "kodim04", args.kodak / "kodim04.png", 8102
        yield "kodim19", args.kodak / "kodim19.png", 8103

    subset = "train" if args.split == "development" else "test"
    if args.bsds is None:
        raise ValueError(f"Provide --bsds pointing to the parent of {subset}/.")
    paths = sorted((args.bsds / subset).glob("*.jpg"))
    if len(paths) != 200:
        raise ValueError(f"Expected 200 JPEGs in {args.bsds / subset} for seed alignment.")
    if subset == "train":
        indices = np.random.default_rng(123477).choice(200, 12, replace=False)
        paths = [paths[i] for i in indices]
    start = 24120 if subset == "train" else 35120
    for seed, path in enumerate(paths, start):
        yield "bsds_" + path.stem, path, seed


def crop(name, path, size):
    if path is None:
        gray = img_as_float32(getattr(data, name)())
    else:
        with Image.open(path) as image:
            if min(image.size) < size:
                raise ValueError(f"Image too small for a {size}-pixel crop: {path}")
            if size == 512:
                x, y = ((n - size) // 2 for n in image.size)
                image = image.crop((x, y, x + size, y + size))
            gray = img_as_float32(color.rgb2gray(np.asarray(image.convert("RGB"))))
    top, left = (np.array(gray.shape) - size) // 2
    return gray[top : top + size, left : left + size].copy()


def observations(clean, seed):
    # All four conditions share the same standardized Gaussian noise.
    noise = np.random.default_rng(seed).normal(size=clean.shape).astype(np.float32)
    for regime, (side, blur, sigma) in camera.REGIMES.items():
        psf = camera.get_kernel(side, blur)
        # Match the FFT backends used to generate the two benchmarks.
        if len(clean) == 512:
            full = np.zeros_like(clean)
            full[:side, :side] = psf
            full = np.roll(full, (-(side // 2),) * 2, (0, 1))
            blurred = np.fft.ifft2(np.fft.fft2(clean) * np.fft.fft2(full)).real.astype(np.float32)
        else:
            h = camera.psf_response(torch.from_numpy(psf), len(clean))
            blurred = torch.fft.ifft2(torch.fft.fft2(torch.from_numpy(clean)) * h).real.numpy()
        yield regime, dict(observed=blurred + sigma * noise, psf=psf, sigma=sigma)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Run from code/. Use a new folder for each split.
  python -m supplement.prepare --output ../runs/demo
  python -m supplement.prepare --split test --bsds /path/to/BSDS500/data/images --output ../runs/test
  python -m supplement.prepare --split div2k --div2k /path/to/DIV2K_valid_HR --output ../runs/div2k
  python -m supplement.prepare --split development --bsds /path/to/BSDS500/data/images --kodak /path/to/kodak --output ../runs/dev

The full splits contain 800 BSDS500 test observations, 400 DIV2K observations
and 64 development observations. The camera demo uses one development photo.""",
    )
    p.add_argument("--split", choices=("camera", "test", "development", "div2k"), default="camera")
    p.add_argument("--bsds", type=Path, help="BSDS500 images directory with test/ or train/")
    p.add_argument("--kodak", type=Path, help="Kodak PNG directory for development")
    p.add_argument("--div2k", type=Path, help="DIV2K_valid_HR directory")
    p.add_argument("--limit", type=int, help="First N photographs, each with four conditions")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    try:
        photos = list(islice(sources(args), args.limit))
        for _, path, _ in photos:
            if path is not None and not path.is_file():
                p.error(f"Missing image: {path}")
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "inputs").mkdir()
        (args.output / "references").mkdir()
        torch.set_num_threads(2)
        for name, path, seed in photos:
            clean = crop(name, path, 512 if args.split == "div2k" else 256)
            with (args.output / "references" / f"{name}.npy").open("xb") as f:
                np.save(f, clean)
            for regime, arrays in observations(clean, seed):
                with (args.output / "inputs" / f"{name}_{regime}_s{seed}.npz").open("xb") as f:
                    np.savez(f, **arrays)
    except (OSError, ValueError) as error:
        p.error(str(error))
    print(f"Prepared {len(photos)} references and {len(photos) * len(camera.REGIMES)} inputs.")


if __name__ == "__main__":
    main()
