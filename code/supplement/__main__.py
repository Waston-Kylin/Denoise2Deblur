"""Run one benchmark method on a measurement or a directory of measurements."""

import argparse
from pathlib import Path
import re

import numpy as np
import torch

from deblur import camera, restore
from . import classical, course, fit


METHODS = ("input", "linear", *course.STEPS, "hqs", "admm", "drunet", "full", *fit.ARMS)
HELP = """Run from code/ with Python 3.10+, NumPy and PyTorch.
Preparation and scoring also use Pillow and scikit-image.
  python -m supplement.prepare --output ../runs/demo
  python -m supplement direct ../runs/demo/inputs ../runs/demo/direct
  python -m supplement full ../runs/demo/inputs ../runs/demo/full
  python -m supplement.score ../runs/demo ../runs/demo/full --baseline ../runs/demo/direct

Comparisons
  input, linear       Observation and regularized linear inverse
  direct, tv, masked  Direct + A (100), + TV (50), Masked + A (300)
  hqs, admm           BM3D-HQS and BM3D-ADMM (24 iterations on CPU)
  drunet              Pretrained DRUNet-HQS (16 iterations, external weights)

Ablations (2,000 updates per measurement)
  full                Unmodified deblur.restore
  native              Sample at scale 1 only
  raw-skip            Replace Wz with z in the residual connection
  raw-template        Start training from y instead of Wy
  dual-noq            Disable shared quantization

Use separate output folders for different methods and data splits.
The published TV and masked runs use CUDA BF16. CPU runs use FP32.
BM3D requires bm3d==4.0.3 and bm4d==4.2.5. For DRUNet use
--weights /path/to/drunet_gray.pth from https://github.com/cszn/DPIR
"""


def run(args, source):
    with np.load(source, allow_pickle=False) as f:
        y = np.ascontiguousarray(f["observed"], dtype=np.float32)
        h = np.ascontiguousarray(f["psf"], dtype=np.float32)
        sigma = float(f["sigma"].item())
    camera.validate(y, h, sigma)
    if y.shape not in ((256, 256), (512, 512)):
        raise ValueError("Expected a 256 or 512 pixel square observation.")
    camera.regime(h, sigma)
    method, device = args.method, args.device
    if method == "full":
        return restore(y, h, sigma, device)

    meta = dict(method=method, measurement=camera.fingerprint(y, h, sigma), device=device)
    if method == "input":
        pred = y
    elif method == "linear":
        # The published linear control used the CPU and the actual input PSF.
        bank = camera.Bank(torch.from_numpy(h)[None], torch.tensor([sigma]), len(y))
        freq = camera.spectrum(torch.from_numpy(y)[None])
        pred = bank.encode(freq, torch.tensor([0]))[0][0].numpy()
    elif method in course.STEPS:
        suffix = re.search(r"_s(\d+)$", source.stem)
        seed = args.seed
        if seed is None:
            seed = int(suffix[1]) if suffix else 8100
        precision = "bf16" if device == "cuda" and method != "direct" else "fp32"
        meta.update(case_seed=seed, steps=course.STEPS[method], precision=precision)
        pred = course.restore(method, y, h, seed, device)
    elif method in fit.ARMS:
        pred = fit.restore(method, y, h, sigma, device)
    else:
        pred = classical.restore(method, y, h, sigma, device, args.weights)
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid prediction for {source.name}")
    return dict(prediction=pred, **meta)


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=HELP,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", choices=METHODS)
    p.add_argument("input", type=Path, help="One NPZ or a folder containing only observation NPZs")
    p.add_argument("output", type=Path, help="New NPZ or corresponding output directory")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--seed", type=int, help="DnCNN case seed (default: _sNNN filename suffix or 8100)")
    p.add_argument("--weights", type=Path, help="Official grayscale DRUNet checkpoint")
    args = p.parse_args()
    if (args.method == "drunet") != (args.weights is not None):
        p.error("Provide --weights for drunet only.")
    if args.seed is not None and args.method not in course.STEPS:
        p.error("--seed is for the DnCNN controls only.")
    if args.method in ("hqs", "admm", "linear", "input"):
        args.device = "cpu"
    elif args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use --device cpu.")
    if args.method in ("tv", "masked", "full", *fit.ARMS):
        if args.device == "cuda" and not torch.cuda.is_bf16_supported():
            p.error("This method requires BF16 support on CUDA. Use --device cpu for FP32.")
        if args.device == "cpu":
            print("Running in FP32. The published experiment used CUDA with BF16 autocast.")
        else:
            torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(1 if args.method in ("hqs", "admm") else 2)
    if args.input.is_dir():
        if args.output.suffix == ".npz" or args.output.is_file():
            p.error("A folder of observations requires an output folder.")
        jobs = [(src, args.output / src.name) for src in sorted(args.input.glob("*.npz"))]
        if not jobs:
            p.error("No observation NPZs found in the input folder.")
    else:
        if not args.input.is_file() or args.output.suffix != ".npz":
            p.error("Supply an existing input NPZ and a new .npz output.")
        jobs = [(args.input, args.output)]
    for _, dest in jobs:
        if dest.exists():
            p.error(f"Output already exists: {dest}")
    try:
        for source, dest in jobs:
            dest.parent.mkdir(parents=True, exist_ok=True)
            result = run(args, source)
            with dest.open("xb") as f:
                np.savez_compressed(f, **result)
            print(args.method, dest, flush=True)
    except (ImportError, ValueError, OSError, KeyError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
