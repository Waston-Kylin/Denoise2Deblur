"""Prepare benchmark observations and render restored images with optional reference metrics."""


# Kernel side, blur standard deviation in pixels, noise standard deviation.
REGIMES = {
    "standard_low": (9, 1.6, 5 / 255),
    "standard_high": (9, 1.6, 25 / 255),
    "strong_low": (21, 3.2, 5 / 255),
    "strong_high": (21, 3.2, 25 / 255),
}


def source_image(image_path, sample):
    import numpy as np

    if image_path is None and sample is None:
        y, x = np.indices((64, 64))
        pattern = 0.15 + 0.25 * x / 63
        pattern[10:38, 8:28] += 0.43
        pattern[(x - 45)**2 + (y - 42)**2 < 11**2] += 0.36
        return pattern.astype(np.float32)

    from skimage import color, data, img_as_float32
    if sample:
        raw = getattr(data, sample)()
    else:
        from PIL import Image
        with Image.open(image_path) as source:
            raw = np.asarray(source.convert("RGB"))
    gray = img_as_float32(color.rgb2gray(raw) if raw.ndim == 3 else raw)
    if min(gray.shape) < 256:
        raise ValueError("Benchmark images need at least 256 pixels on each side.")
    row, col = (np.array(gray.shape) - 256) // 2
    return gray[row:row + 256, col:col + 256].copy()


def prepare(args):
    import numpy as np
    import torch

    from .operators import CircularBlur

    torch.set_num_threads(4)
    clean = source_image(args.image, args.sample)
    size, blur_sigma, sigma = REGIMES[args.regime]
    axis = np.arange(-(size // 2), size // 2 + 1)
    kernel = np.exp(-(axis[:, None]**2 + axis[None, :]**2) / (2 * blur_sigma**2))
    kernel = (kernel / kernel.sum()).astype(np.float32)
    blurred = CircularBlur(kernel, clean.shape).apply(torch.from_numpy(clean)).numpy()
    noise = np.random.default_rng(args.noise_seed).normal(size=clean.shape).astype(np.float32)
    arrays = dict(observed=blurred + noise * sigma, psf=kernel, sigma=np.array(sigma))
    if args.with_reference:
        arrays["clean"] = clean
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as destination:
        np.savez_compressed(destination, **arrays)
    print(args.output)


def compare(args):
    import matplotlib
    import numpy as np
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(args.data, allow_pickle=False) as data:
        observed = data["observed"]
        clean = data["clean"] if "clean" in data else None
    with np.load(args.prediction, allow_pickle=False) as prediction:
        restored = prediction["full"]

    panels = [("Observed", observed), ("Restored", restored)]
    if clean is not None:
        panels.append(("Reference", clean))
    if observed.ndim != 2 or any(image.shape != observed.shape for _, image in panels):
        raise ValueError("Expected grayscale images with matching height and width.")

    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.6), layout="constrained")
    for axis, (label, image) in zip(axes, panels):
        displayed = image.clip(0, 1)
        axis.imshow(displayed, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(label, loc="left", fontsize=13)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_frame_on(False)
        if clean is not None and label != "Reference":
            psnr = peak_signal_noise_ratio(clean, displayed, data_range=1)
            ssim = structural_similarity(clean, displayed, data_range=1)
            axis.set_xlabel(f"PSNR {psnr:.2f} dB   ·   SSIM {ssim:.3f}", fontsize=10)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        fig.savefig(output, format="png", dpi=132, facecolor="white")
    plt.close(fig)
