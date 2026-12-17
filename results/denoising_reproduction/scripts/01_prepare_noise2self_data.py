"""Prepare the camera image and one fixed noisy observation for Noise2Self."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import data
from skimage.metrics import peak_signal_noise_ratio


def main():
    project = Path(__file__).resolve().parents[1]
    output = project / "data" / "noise2self_camera"
    output.mkdir(parents=True, exist_ok=True)

    # Pixel intensities change from integers in [0, 255] to floats in [0, 1].
    clean = data.camera().astype(np.float32) / 255.0
    seed = 3
    sigma = 0.1
    # Match the author's fixed-noise, clipped Gaussian example. Generate once.
    generator = np.random.RandomState(seed)
    noise = generator.normal(0, sigma, clean.shape)
    noisy = np.clip(clean + noise, 0, 1).astype(np.float32)
    np.savez_compressed(output / "images.npz", clean=clean, noisy=noisy)

    metadata = {
        "source": "skimage.data.camera",
        "shape": list(clean.shape),
        "seed": seed,
        "sigma_in_0_1_units": sigma,
        "noise_clipped_to_0_1": True,
        "noisy_psnr_db": float(peak_signal_noise_ratio(clean, noisy, data_range=1)),
        "clean_image_usage": "evaluation only",
    }
    (output / "data.json").write_text(json.dumps(metadata, indent=2) + "\n")

    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    for axis, image, title in zip(axes, [clean, noisy], ["Clean reference", "Fixed noisy observation"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output / "input_comparison.png", dpi=150)
    plt.close(figure)

    print(json.dumps(metadata, indent=2))
    print(f"Data file: {output / 'images.npz'}")
    print(f"Input comparison: {output / 'input_comparison.png'}")


if __name__ == "__main__":
    main()
