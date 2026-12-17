"""Single-image Self2Self training with the released architecture's PyTorch port."""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiments.common import atomic_save, save_result, seed_torch
from models.self2self import Self2SelfUNet, stochastic_prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--data", type=Path, default=PROJECT / "data/noise2self_camera/images.npz")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.samples) < 1 or args.lr <= 0:
        parser.error("steps, samples and lr must be positive")
    seed_torch(args.seed)
    device = torch.device("cuda")
    with np.load(args.data) as archive:
        clean, noisy = archive["clean"], archive["noisy"]
    image = torch.from_numpy(noisy.copy())[None, None].to(device)
    model = Self2SelfUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8)
    start_step = 0
    previous_seconds = 0.0
    configuration = {
        "method": "Self2Self, PyTorch port of author code",
        "reference_commit": "a512a2ee6bb82d5b87772035b9331e6a57e36477",
        "source_demo_steps": 150000,
        "steps": args.steps,
        "learning_rate": args.lr,
        "seed": args.seed,
        "data": str(args.data.resolve()),
        "shape": list(noisy.shape),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_drop_probability": 0.3,
        "decoder_drop_probability": 0.3,
        "inference_samples": args.samples,
        "augmentation": "horizontal and vertical flips",
        "checkpoint_selection": "fixed training budget; final parameters",
        "torch": str(torch.__version__),
    }
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        previous = checkpoint["configuration"]
        for key in ["data", "seed", "learning_rate"]:
            if previous[key] != configuration[key]:
                raise ValueError(f"Resume configuration differs for {key}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        previous_seconds = checkpoint["training_seconds"]
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu())
        output = args.resume.resolve().parent
    else:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
        output = PROJECT / "runs/self2self" / stamp
        output.mkdir(parents=True, exist_ok=False)
    if start_step >= args.steps:
        parser.error("The total step budget must exceed the saved step.")
    (output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")
    print(f"Run directory: {output}", flush=True)
    print(f"Parameters: {configuration['parameters']:,}; input {tuple(image.shape)}", flush=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    losses = []
    mode = "a" if args.resume else "w"
    with (output / "training.csv").open(mode, newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "loss", "training_seconds"])
        if not args.resume:
            writer.writeheader()
        for step in range(start_step + 1, args.steps + 1):
            flip = torch.randint(4, ()).item()
            dimensions = [dimension for bit, dimension in enumerate([-2, -1]) if flip & (1 << bit)]
            target = torch.flip(image, dimensions)
            observed = (torch.rand_like(target) >= 0.3).float()
            prediction = model(target * observed, observed)
            hidden = 1 - observed
            loss = (hidden * (prediction - target).square()).sum() / hidden.sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step % 100 == 0 or step == args.steps:
                elapsed = previous_seconds + time.perf_counter() - started
                row = {"step": step, "loss": float(np.mean(losses)), "training_seconds": elapsed}
                writer.writerow(row)
                stream.flush()
                losses.clear()
                print(f"Step {step}/{args.steps} loss={row['loss']:.6f} elapsed={elapsed:.1f}s", flush=True)
            if step % 1000 == 0 or step == args.steps:
                atomic_save({
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "configuration": configuration,
                    "training_seconds": previous_seconds + time.perf_counter() - started,
                    "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state(),
                }, output / "last.pt")
    torch.cuda.synchronize()
    training_seconds = previous_seconds + time.perf_counter() - started
    inference_started = time.perf_counter()
    with torch.no_grad():
        prediction = stochastic_prediction(model, image, args.samples)[0, 0].cpu().numpy()
    metrics = save_result(output, clean, noisy, prediction, {
        "steps": args.steps, "inference_samples": args.samples,
        "training_seconds": training_seconds, "inference_seconds": time.perf_counter() - inference_started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 1024**2,
    })
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
