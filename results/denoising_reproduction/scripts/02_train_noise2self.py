"""Run the author's basic single-image Noise2Self experiment in modern PyTorch.

The model is imported from the pinned author source under references/.
Training defaults follow Single-Shot Denoising.ipynb. The grid mask is
vectorized, and metric imports are updated for current scikit-image.
"""

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from references.noise2self.models.dncnn import DnCNN


def make_masks(image):
    masks = torch.zeros((16, 1, 1, *image.shape[-2:]), device=image.device)
    for phase in range(16):
        masks[phase, ..., phase % 4::4, phase // 4::4] = 1
    return masks


def masked_input(image, mask, kernel):
    neighbor_average = F.conv2d(image, kernel, padding=1)
    return image * (1 - mask) + neighbor_average * mask


def save_checkpoint(path, model, optimizer, step, validation_loss, configuration):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "validation_loss": validation_loss,
        "configuration": configuration,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
    }, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--data", type=Path, default=PROJECT / "data/noise2self_camera/images.npz")
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0:
        parser.error("steps and lr must be positive")
    if not args.data.is_file():
        parser.error("Run scripts/01_prepare_noise2self_data.py first.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the image-process environment.")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")

    with np.load(args.data) as archive:
        clean = archive["clean"]
        noisy_array = archive["noisy"]
    if clean.shape != noisy_array.shape or clean.ndim != 2:
        raise ValueError("Expected clean/noisy grayscale images with matching shapes.")

    # NCHW means [batch size, channels, height, width].
    noisy = torch.from_numpy(noisy_array.copy())[None, None].to(device)
    model = DnCNN(channels=1, num_of_layers=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    masks = make_masks(noisy)
    kernel = noisy.new_tensor([[0.5, 1, 0.5], [1, 0, 1], [0.5, 1, 0.5]])
    kernel = (kernel / kernel.sum())[None, None]

    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    output = PROJECT / "runs" / "noise2self" / timestamp
    output.mkdir(parents=True, exist_ok=False)
    configuration = {
        "method": "Noise2Self single-shot author example",
        "reference_commit": "b306ca7ee1a8e1d4c4ad8f3a081b6e81c2c8f37d",
        "architecture": "DnCNN, 8 layers, 64 features, BatchNorm",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": args.steps,
        "learning_rate": args.lr,
        "seed": args.seed,
        "grid_width": 4,
        "training_phases": list(range(15)),
        "validation_phase": 15,
        "validation_interval": 10,
        "loss_reduction": "author's whole-image mean after masking",
        "checkpoint_selection": "lowest masked validation loss",
        "validation_protocol": "author example; validation pixels can appear as training inputs",
        "inference": "author's single-pass unmasked input, clipped to [0,1] for evaluation",
        "data": str(args.data.resolve()),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
    }
    (output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")
    print(f"Device: {configuration['gpu']}", flush=True)
    print(f"Input tensor: {tuple(noisy.shape)}", flush=True)
    print(f"Trainable parameters: {configuration['parameters']:,}", flush=True)
    print(f"Run directory: {output}", flush=True)

    best_validation = float("inf")
    best_step = 0
    history = []
    started = time.perf_counter()
    with (output / "training.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "train_loss", "validation_loss", "elapsed_seconds"])
        writer.writeheader()
        for step in range(args.steps):
            model.train()
            mask = masks[step % 15]
            network_input = masked_input(noisy, mask, kernel)
            prediction = model(network_input)

            # Clean pixels never enter this loss. The target is the noisy image.
            # Mean over the full image matches the author's reference code.
            loss = F.mse_loss(prediction * mask, noisy * mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step + 1}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 10 == 0 or step + 1 == args.steps:
                model.eval()
                with torch.no_grad():
                    validation_mask = masks[15]
                    validation_input = masked_input(noisy, validation_mask, kernel)
                    validation_prediction = model(validation_input)
                    validation_loss = F.mse_loss(validation_prediction * validation_mask, noisy * validation_mask).item()
                if not math.isfinite(validation_loss):
                    raise RuntimeError(f"Non-finite validation loss at step {step + 1}")
                row = {
                    "step": step + 1,
                    "train_loss": loss.item(),
                    "validation_loss": validation_loss,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                history.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"Step {step + 1:4d}/{args.steps}  train={row['train_loss']:.6f}  val={validation_loss:.6f}", flush=True)
                if validation_loss < best_validation:
                    best_validation = validation_loss
                    best_step = step + 1
                    save_checkpoint(output / "best.pt", model, optimizer, best_step, best_validation, configuration)

    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - started
    save_checkpoint(output / "last.pt", model, optimizer, args.steps, validation_loss, configuration)
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.no_grad():
        denoised = model(noisy)[0, 0].clamp(0, 1).cpu().numpy()

    metrics = {
        "noisy_psnr_db": float(peak_signal_noise_ratio(clean, noisy_array, data_range=1)),
        "denoised_psnr_db": float(peak_signal_noise_ratio(clean, denoised, data_range=1)),
        "noisy_ssim": float(structural_similarity(clean, noisy_array, data_range=1)),
        "denoised_ssim": float(structural_similarity(clean, denoised, data_range=1)),
        "best_step": best_step,
        "best_validation_loss": best_validation,
        "training_seconds": training_seconds,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 1024**2,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.save(output / "denoised.npy", denoised)
    plt.imsave(output / "denoised.png", denoised, cmap="gray", vmin=0, vmax=1)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, image, title in zip(axes, [clean, noisy_array, denoised], ["Clean reference", "Noisy observation", "Noise2Self"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output / "comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["step"] for row in history], [row["train_loss"] for row in history], label="Training")
    axis.plot([row["step"] for row in history], [row["validation_loss"] for row in history], label="Validation")
    axis.set(xlabel="Training step", ylabel="Masked MSE", yscale="log")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "loss_curve.png", dpi=150)
    plt.close(figure)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Results saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
