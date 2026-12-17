"""Train a single-image Noise2Void baseline on the same fixed noisy camera.

This ports the released U-Net, stratified masking and uniform_withCP sampling.
The single-image protocol and initial epoch budget are recorded explicitly.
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

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from models.noise2void import Noise2VoidUNet


def sample_patches(image, batch_size, generator, patch_size=64):
    height, width = image.shape[-2:]
    top = torch.randint(height - patch_size + 1, (batch_size, 1, 1), device=image.device, generator=generator)
    left = torch.randint(width - patch_size + 1, (batch_size, 1, 1), device=image.device, generator=generator)
    axis = torch.arange(patch_size, device=image.device)
    return image[0, 0, top + axis[None, :, None], left + axis[None, None, :]][:, None]


def make_blind_spots(patches, generator):
    """One random target per 8x8 box, as rounded from n2v_perc_pix=1.5.

uniform_withCP samples uniformly from the clipped 11x11 neighborhood,
including its center, matching the released default manipulator.
"""
    batch_size, _, height, width = patches.shape
    origins_y, origins_x = torch.meshgrid(
        torch.arange(0, height, 8, device=patches.device),
        torch.arange(0, width, 8, device=patches.device),
        indexing="ij",
    )
    origins_y = origins_y.flatten()[None]
    origins_x = origins_x.flatten()[None]
    shape = (batch_size, origins_y.numel())
    target_y = origins_y + torch.randint(8, shape, device=patches.device, generator=generator)
    target_x = origins_x + torch.randint(8, shape, device=patches.device, generator=generator)
    lower_y = (target_y - 5).clamp_min(0)
    lower_x = (target_x - 5).clamp_min(0)
    upper_y = (target_y + 6).clamp_max(height)
    upper_x = (target_x + 6).clamp_max(width)
    neighbor_y = lower_y + (torch.rand(shape, device=patches.device, generator=generator) * (upper_y - lower_y)).long()
    neighbor_x = lower_x + (torch.rand(shape, device=patches.device, generator=generator) * (upper_x - lower_x)).long()
    batch = torch.arange(batch_size, device=patches.device)[:, None]
    inputs = patches.clone()
    inputs[batch, 0, target_y, target_x] = patches[batch, 0, neighbor_y, neighbor_x]
    mask = torch.zeros_like(patches)
    mask[batch, 0, target_y, target_x] = 1
    return inputs, mask


def masked_mse(prediction, target, mask):
    return ((prediction - target).square() * mask).sum() / mask.sum()


def save_checkpoint(path, model, optimizer, scheduler, epoch, configuration, validation_loss, generator):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "configuration": configuration,
        "validation_loss": validation_loss,
        "sampling_rng_state": generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
    }, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0004)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--data", type=Path, default=PROJECT / "data/noise2self_camera/images.npz")
    args = parser.parse_args()
    if min(args.epochs, args.steps_per_epoch, args.batch_size) < 1 or args.lr <= 0:
        parser.error("epochs, steps-per-epoch, batch-size and lr must be positive")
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
    if clean.shape != noisy_array.shape or clean.ndim != 2 or min(clean.shape) < 64:
        raise ValueError("Expected matching grayscale images at least 64x64.")
    noisy = torch.from_numpy(noisy_array.copy())[None, None].to(device)
    mean = noisy.mean()
    standard_deviation = noisy.std(unbiased=False)
    if standard_deviation < 1e-8:
        raise ValueError("The noisy image has near-zero variance.")
    normalized = (noisy - mean) / standard_deviation
    generator = torch.Generator(device=device).manual_seed(args.seed)
    validation_generator = torch.Generator(device=device).manual_seed(args.seed + 1000)
    validation_targets = sample_patches(normalized, 128, validation_generator)
    validation_inputs, validation_masks = make_blind_spots(validation_targets, validation_generator)

    model = Noise2VoidUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    output = PROJECT / "runs" / "noise2void" / timestamp
    output.mkdir(parents=True, exist_ok=False)
    configuration = {
        "method": "Noise2Void single-image baseline, PyTorch port",
        "reference_commit": "c61b3b47c5cacc533f7e0e3db7cefab139d7b62a",
        "architecture": "n2v two-level U-Net, base 32, kernel 5, BatchNorm, linear output, no residual",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "total_steps": args.epochs * args.steps_per_epoch,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "patch_size": 64,
        "mask_box_size": 8,
        "actual_mask_percent": 100 / 64,
        "manipulator": "uniform_withCP, radius 5, includes center candidate",
        "normalization": {"mean": mean.item(), "std": standard_deviation.item()},
        "loss": "MSE averaged over selected pixels, in normalized units",
        "validation": "128 fixed noisy patches and masks from the same image; spatial overlap with training is possible",
        "checkpoint_selection": "minimum masked validation loss",
        "inference": "single full-image pass, denormalized and clipped to [0,1]",
        "protocol": "single-image basic reproduction; the author's BSD68 dataset benchmark uses a different data and architecture configuration",
        "data": str(args.data.resolve()),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
    }
    (output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")
    print(f"Device: {configuration['gpu']}", flush=True)
    print(f"Batch tensor: ({args.batch_size}, 1, 64, 64)", flush=True)
    print(f"Trainable parameters: {configuration['parameters']:,}", flush=True)
    print(f"Total updates: {configuration['total_steps']}", flush=True)
    print(f"Run directory: {output}", flush=True)

    best_validation = float("inf")
    best_epoch = 0
    history = []
    started = time.perf_counter()
    with (output / "training.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "step", "train_loss", "validation_loss", "learning_rate", "elapsed_seconds"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            accumulated = torch.zeros((), device=device)
            for step in range(args.steps_per_epoch):
                targets = sample_patches(normalized, args.batch_size, generator)
                inputs, mask = make_blind_spots(targets, generator)
                prediction = model(inputs)
                loss = masked_mse(prediction, targets, mask)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in epoch {epoch}, step {step + 1}")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                accumulated += loss.detach()
                if (step + 1) % 100 == 0:
                    print(f"Epoch {epoch}/{args.epochs}, step {step + 1}/{args.steps_per_epoch}, loss={loss.item():.6f}", flush=True)
            model.eval()
            with torch.no_grad():
                validation_loss = masked_mse(model(validation_inputs), validation_targets, validation_masks).item()
            if not math.isfinite(validation_loss):
                raise RuntimeError(f"Non-finite validation loss in epoch {epoch}")
            scheduler.step(validation_loss)
            row = {
                "epoch": epoch,
                "step": epoch * args.steps_per_epoch,
                "train_loss": accumulated.item() / args.steps_per_epoch,
                "validation_loss": validation_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.perf_counter() - started,
            }
            history.append(row)
            writer.writerow(row)
            stream.flush()
            print(f"Epoch {epoch} complete  train={row['train_loss']:.6f}  val={validation_loss:.6f}", flush=True)
            if validation_loss < best_validation:
                best_validation = validation_loss
                best_epoch = epoch
                save_checkpoint(output / "best.pt", model, optimizer, scheduler, epoch, configuration, validation_loss, generator)
            save_checkpoint(output / "last.pt", model, optimizer, scheduler, epoch, configuration, validation_loss, generator)

    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - started
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.no_grad():
        prediction = model(normalized) * standard_deviation + mean
        denoised = prediction[0, 0].clamp(0, 1).cpu().numpy()
    metrics = {
        "noisy_psnr_db": float(peak_signal_noise_ratio(clean, noisy_array, data_range=1)),
        "denoised_psnr_db": float(peak_signal_noise_ratio(clean, denoised, data_range=1)),
        "noisy_ssim": float(structural_similarity(clean, noisy_array, data_range=1)),
        "denoised_ssim": float(structural_similarity(clean, denoised, data_range=1)),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation,
        "training_seconds": training_seconds,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 1024**2,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.save(output / "denoised.npy", denoised)
    plt.imsave(output / "denoised.png", denoised, cmap="gray", vmin=0, vmax=1)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, image, title in zip(axes, [clean, noisy_array, denoised], ["Clean reference", "Noisy observation", "Noise2Void"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output / "comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="Training")
    axis.plot([row["epoch"] for row in history], [row["validation_loss"] for row in history], label="Validation")
    axis.set(xlabel="Epoch", ylabel="Masked MSE (normalized)", yscale="log")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "loss_curve.png", dpi=150)
    plt.close(figure)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Results saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
