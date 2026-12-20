"""Score saved predictions against separate clean references, with optional paired differences."""

import argparse
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

from deblur import camera


def metrics(path, fingerprint, clean):
    with np.load(path, allow_pickle=False) as saved:
        # The original experiment runner used full/sha256 for the same fields.
        key, digest = ("prediction", "measurement") if "prediction" in saved else ("full", "sha256")
        if str(saved[digest]) != fingerprint:
            raise ValueError(f"Prediction and measurement do not match: {path}")
        out = saved[key]
    if out.shape != clean.shape or not np.isfinite(out).all():
        raise ValueError(f"Invalid output in {path}")
    pred = out.clip(0, 1)
    mse = np.mean((pred - clean) ** 2, dtype=np.float64)
    psnr = -10 * np.log10(mse) if mse else np.inf
    return psnr, structural_similarity(clean, pred, data_range=1.0)


def evaluate(data, paths, folders):
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            y, h, sigma = f["observed"], f["psf"], f["sigma"].item()
        digest = camera.fingerprint(y, h, sigma)
        condition = tuple(camera.REGIMES)[camera.regime(h, sigma)]
        photo, sep, seed = path.stem.rpartition(f"_{condition}_s")
        if not photo or not sep or not seed.isdigit():
            raise ValueError(f"Expected a file named by supplement.prepare: {path}")
        clean = np.load(data / "references" / (photo + ".npy"), allow_pickle=False)
        if clean.shape != y.shape or not np.isfinite(clean).all():
            raise ValueError(f"Invalid reference for {path.name}")
        scores = np.array([metrics(d / path.name, digest, clean) for d in folders])
        yield photo, condition, scores


def summarize(rows):
    photos = sorted({name for name, _, _ in rows})
    scores = np.stack([s for _, _, s in rows])
    result = list(scores[:, 0].mean(0))
    if scores.shape[1] == 2:
        # Resample photos, keeping all noise and blur settings of a photo together.
        delta = scores[:, 0] - scores[:, 1]
        result.extend(delta.mean(0))
        if len(photos) > 1:
            by_photo = np.array([delta[[r[0] == name for r in rows]].mean(0) for name in photos])
            n = len(photos)
            weights = np.random.default_rng(1961).multinomial(n, np.full(n, 1 / n), size=20000)
            bounds = np.percentile((weights / n) @ by_photo, [2.5, 97.5], axis=0)
            result.extend(bounds.T.ravel())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Directory created by supplement.prepare")
    p.add_argument("predictions", type=Path, help="Predictions with the original NPZ filenames")
    p.add_argument("--baseline", type=Path, help="Subtract this method on the same observations")
    p.add_argument("--case", help="Score only this input stem, e.g. camera_standard_low_s8100")
    args = p.parse_args()
    paths = sorted((args.data / "inputs").glob("*.npz"))
    if args.case:
        paths = [path for path in paths if path.stem == args.case]
    if not paths:
        p.error("No matching inputs.")
    folders = [args.predictions] + ([args.baseline] if args.baseline else [])
    try:
        rows = list(evaluate(args.data, paths, folders))
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))
    counts = {(photo, condition) for photo, condition, _ in rows}
    if not args.case and (len(counts) != len(rows) or
                          len(rows) != len({r[0] for r in rows}) * len(camera.REGIMES)):
        p.error("Expected four distinct conditions per photo. Use --case for a single input.")
    columns = ["condition", "cases", "psnr_db", "ssim"]
    if args.baseline:
        columns.extend(["delta_psnr_db", "delta_ssim"])
        if len({r[0] for r in rows}) > 1:
            columns.extend(["psnr_ci_low", "psnr_ci_high", "ssim_ci_low", "ssim_ci_high"])
    print(",".join(columns))
    labels = (rows[0][1],) if args.case else ("all", *camera.REGIMES)
    for label in labels:
        group = [r for r in rows if label == "all" or r[1] == label]
        print(label, len(group), *summarize(group), sep=",")


if __name__ == "__main__":
    main()
