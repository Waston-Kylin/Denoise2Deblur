"""Single-image self-supervised deblurring with a known circular blur kernel.

Use this entry point to prepare observations, fit or reload models, compare
images and summarize the archived benchmark scores.
"""
import argparse
from pathlib import Path

from .images import REGIMES, compare, prepare
from .results import summarize
from .train import DEFAULT_PROTOCOL, METHODS, predict, train


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    prep = commands.add_parser("prepare", help="Generate a noisy observation with a known kernel")
    sources = prep.add_mutually_exclusive_group()
    sources.add_argument("--sample", choices=("camera", "grass"), help="Built-in development photograph")
    sources.add_argument("--image", type=Path, help="Local photograph for a 256 x 256 center crop")
    prep.add_argument("--regime", choices=REGIMES, default="standard_low")
    prep.add_argument("--noise-seed", type=int, default=9100)
    prep.add_argument("--with-reference", action="store_true", help="Save the evaluation-only clean crop")
    prep.add_argument("--output", type=Path, required=True)

    fit = commands.add_parser("train", help="Fit fresh weights to one observation")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True, help="Fresh run directory")
    fit.add_argument("--method", choices=METHODS, default="full")
    fit.add_argument("--seed", type=int, default=9100, help="Base seed from the case manifest")
    fit.add_argument("--steps", type=int, default=DEFAULT_PROTOCOL["steps"])
    fit.add_argument("--checkpoint-interval", type=int, default=DEFAULT_PROTOCOL["checkpoint_interval"])
    fit.add_argument("--device", default="auto", help="auto, cpu, cuda or a CUDA device index such as cuda:0")

    pred = commands.add_parser("predict", help="Reconstruct the observation used to fit a checkpoint")
    pred.add_argument("--data", type=Path, required=True)
    pred.add_argument("--checkpoint", type=Path, required=True)
    pred.add_argument("--output", type=Path, required=True)
    pred.add_argument("--device", default="cpu")

    plot = commands.add_parser("compare", help="Draw the observation, reconstruction and optional reference")
    plot.add_argument("--data", type=Path, required=True)
    plot.add_argument("--prediction", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)

    stats = commands.add_parser("summarize", help="Aggregate the archived scores using only standard Python")
    archive = Path(__file__).resolve().parents[1] / "results"
    stats.add_argument("--results", type=Path, default=archive if archive.is_dir() else Path("results"),
                       help="Directory containing cases.csv and scores.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "summarize":
        summarize(args.results)
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "train":
        train(args.data, args.output, args.method, args.seed, args.device,
              dict(steps=args.steps, checkpoint_interval=args.checkpoint_interval))
    elif args.command == "predict":
        import numpy as np

        prediction = predict(args.data, args.checkpoint, args.device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as destination:
            np.savez_compressed(destination, full=prediction)
        print(args.output)
    elif args.command == "compare":
        compare(args)


if __name__ == "__main__":
    main()
