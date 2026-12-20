"""Restore one grayscale NPZ containing observed, psf and sigma."""

import argparse
from pathlib import Path

import numpy as np

from .solver import restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Observation NPZ")
    parser.add_argument(
        "output", type=Path, help="New output NPZ with prediction and linear arrays"
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists. Choose a new file to preserve the previous result.")
    if args.output.suffix.lower() != ".npz":
        parser.error("The output file should end in .npz.")
    if not args.input.is_file():
        parser.error("Input file unavailable.")
    try:
        with np.load(args.input, allow_pickle=False) as f:
            observation = f["observed"], f["psf"], float(f["sigma"].item())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = restore(*observation, device=args.device)
    except (KeyError, ValueError, OSError, RuntimeError) as e:
        parser.error(str(e))
    with args.output.open("xb") as f:
        np.savez_compressed(f, **result)
    print(f"{args.output}   {result['device']}   {result['seconds'].sum():.2f} s")


if __name__ == "__main__":
    main()
