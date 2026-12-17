import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def seed_torch(seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def atomic_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def markdown_table(frame, index=False):
    """Render small experiment tables without an optional formatting dependency."""
    frame = frame.reset_index() if index else frame
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}" if np.isfinite(value) else ""
        return str(value).replace("|", "\\|").replace("\n", " ")
    rows = [list(frame.columns), ["---"] * len(frame.columns), *frame.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)


def save_result(output, clean, observed, prediction, details):
    output = Path(output)
    prediction = np.clip(prediction, 0, 1).astype(np.float32)
    metrics = {
        "observed_psnr_db": float(peak_signal_noise_ratio(clean, observed, data_range=1)),
        "reconstructed_psnr_db": float(peak_signal_noise_ratio(clean, prediction, data_range=1)),
        "observed_ssim": float(structural_similarity(clean, observed, data_range=1)),
        "reconstructed_ssim": float(structural_similarity(clean, prediction, data_range=1)),
        **details,
    }
    np.save(output / "prediction.npy", prediction)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    titles = ["Clean reference", f"Observation {metrics['observed_psnr_db']:.2f} dB", f"Reconstruction {metrics['reconstructed_psnr_db']:.2f} dB"]
    for axis, image, title in zip(axes, [clean, observed, prediction], titles):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.savefig(output / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    return metrics
