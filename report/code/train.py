"""Per-image training protocol, validation, checkpoint I/O and inference.

The CLI reads the protocol before a device is selected. Numerical dependencies
are loaded when an observation is processed or a model is fitted.
"""
import csv
import hashlib
import json
import platform
import time
from importlib import metadata
from pathlib import Path


METHODS = {
    "full": dict(physical=True, scale=.1, consistency=.3),
    "direct": {},
    "tv": dict(tv=.002),
    "existing": dict(scale=.1, consistency=.3),
    "identity_residual": dict(identity_residual=True, scale=.1, consistency=.3),
    "physical": dict(physical=True),
    "physical_scale": dict(physical=True, scale=.1),
    "physical_consistency": dict(physical=True, consistency=.3),
}
DEFAULT_PROTOCOL = dict(
    steps=1500, checkpoint_interval=250, learning_rate=.001,
    validation_stride=12, validation_phase=78, validation_guard=0,
    validation_extra_guard=0, validation_extra_phases=[-1, 0, 21, 42],
    training_stride=8, warmup=300, ramp=300,
)


def runtime_info(device):
    """Record the software and device actually used for this fit."""
    import numpy as np
    import torch

    info = dict(python=platform.python_version(), os=platform.platform(),
                cpu=platform.processor() or platform.machine(), torch=str(torch.__version__),
                numpy=str(np.__version__), cuda_build=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), device=str(device),
                torch_cpu_threads=torch.get_num_threads())
    for package in ("scikit-image", "Pillow", "matplotlib"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        info.update(gpu=gpu.name, gpu_memory_bytes=gpu.total_memory)
    return info


def seed_torch(seed):
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(device):
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or --device auto.")
    return torch.device(device)


def load_observation(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as a:
        y, psf, sigma = a["observed"].copy(), a["psf"].copy(), float(a["sigma"])
    if y.ndim != 2 or psf.ndim != 2 or min(y.shape) < 12:
        raise ValueError("Expected a grayscale HxW observation, H,W >= 12, and 2D PSF.")
    if any(k > n for k, n in zip(psf.shape, y.shape)):
        raise ValueError("PSF must fit the observation.")
    if not np.isfinite(y).all() or not np.isfinite(psf).all() or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Nonfinite input or negative noise sigma.")
    return y.astype(np.float32), psf.astype(np.float32), sigma


def observation_sha256(observed, psf, sigma):
    """Identify the training inputs independently of NPZ metadata and evaluation labels."""
    import numpy as np

    digest = hashlib.sha256(b"deblur-observation-v1\0")
    for values in (observed, psf):
        array = np.ascontiguousarray(values, dtype="<f4")
        digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
        digest.update(array.tobytes())
    digest.update(np.asarray(sigma, dtype="<f8").tobytes())
    return digest.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def train(data, output, method="full", seed=9100, device="auto", protocol=None):
    """Fit one observation and save unmasked predictions at the requested checkpoints."""
    import numpy as np
    import torch

    from .losses import training_objective
    from .masking import training_sets, validation_sets
    from .model import KnownBlur, Reconstruction

    protocol = dict(DEFAULT_PROTOCOL, **(protocol or {}))
    if protocol["steps"] <= 0 or protocol["checkpoint_interval"] <= 0:
        raise ValueError("steps and checkpoint_interval must be positive")
    if protocol["training_stride"] < 1 or protocol["validation_stride"] < 1:
        raise ValueError("Mask strides must be positive")
    if not 0 <= protocol["validation_phase"] < protocol["validation_stride"]**2:
        raise ValueError("Validation phase is outside its grid")
    output, data = Path(output), Path(data)
    observation, psf, sigma = load_observation(data)
    device = resolve_device(device)
    seed_torch(1000+seed)
    y = torch.from_numpy(observation)[None, None].to(device)
    val, protected = validation_sets(y, protocol)
    if not val.any():
        raise ValueError("No validation targets for this image shape and validation grid")
    # Check the actual partitions before allocating a model or starting a run.
    # Both scheduled and random views can use any phase of the training grid.
    for phase in range(protocol["training_stride"]**2):
        targets, _ = training_sets(y, phase, 0, protected, protocol)
        if not targets.any():
            raise ValueError(f"No training targets in phase {phase} for image shape {observation.shape}")
    op = KnownBlur(psf, observation.shape, device)
    setting = dict(radius=0, sigma=sigma, **METHODS[method])
    model = Reconstruction(op, setting).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=protocol["learning_rate"])
    masks = torch.Generator().manual_seed(2000+seed)
    pseudo_rng = torch.Generator().manual_seed(3000+seed)
    config = dict(method=method, setting=setting, protocol=protocol, seed=seed,
                  runtime=runtime_info(device), data_name=data.name,
                  observation_sha256=observation_sha256(observation, psf, sigma))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty run: {output}")
    # Reserve the run before writing metrics or checkpoints, including for concurrent fits.
    with (output / "configuration.json").open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    records = []
    started = time.perf_counter()
    with (output/"training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "loss", "measurement", "tv", "consistency", "scale", "gamma", "seconds"])
        for step in range(1, protocol["steps"]+1):
            loss, fit, tv, consistency, scale_loss = training_objective(
                model, op, y, protected, setting, protocol, step, masks, pseudo_rng
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            seconds = time.perf_counter()-started
            gamma = float(model.gamma().detach()) if model.physical else 0.
            if step % 100 == 0 or step == protocol["steps"]:
                writer.writerow([step, *[float(t.detach()) for t in (loss, fit, tv, consistency, scale_loss)], gamma, seconds])
                stream.flush()
            if step % protocol["checkpoint_interval"] == 0 or step == protocol["steps"]:
                model.eval()
                with torch.no_grad():
                    predictions = []
                    for phase in protocol["validation_extra_phases"]:
                        hidden = protected if phase < 0 else training_sets(y, phase, protocol["validation_extra_guard"], protected, protocol)[1]
                        predictions.append(model(y, hidden))
                    stack = torch.stack(predictions)
                    mean = stack.mean(0)
                    losses = (op.apply(mean)-y).square()[val.bool()]
                    full = model(y, torch.zeros_like(y))
                records.append(dict(step=step, validation_mse=float(losses.mean()),
                                    mask_variance=float((stack-mean).square().mean()), seconds=seconds,
                                    gamma=gamma, parameters=sum(p.numel() for p in model.parameters())))
                save_json(output/"validation.json", records)
                np.savez_compressed(output/f"prediction_{step}.npz", full=full[0, 0].cpu().numpy(), validation=mean[0, 0].cpu().numpy())
                torch.save(dict(model=model.state_dict(), config=config, step=step), output/f"model_{step}.pt")
                print(f"step={step} noisy_validation_mse={float(losses.mean()):.7g} seconds={seconds:.1f}", flush=True)
    save_json(output/"complete.json", dict(steps=protocol["steps"], seconds=time.perf_counter()-started))


def predict(data, checkpoint, device="auto"):
    """Reload a per-image checkpoint and reconstruct its matching observation."""
    import numpy as np
    import torch

    from .model import KnownBlur, Reconstruction

    device = resolve_device(device)
    seed_torch(0)
    y, psf, sigma = load_observation(data)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    config = state["config"]
    setting = config["setting"]
    if not np.isclose(sigma, setting["sigma"]):
        raise ValueError("Noise sigma differs from the checkpoint's training observation.")
    saved_psf = state["model"]["psf"].cpu().numpy()
    if psf.shape != saved_psf.shape or not np.allclose(psf, saved_psf, atol=1e-7):
        raise ValueError("PSF differs from the checkpoint's training operator.")
    if "observation_sha256" in config:
        matches = observation_sha256(y, psf, sigma) == config["observation_sha256"]
    elif "data_sha256" in config:
        # First-release portable checkpoints recorded the SHA256 of the original NPZ.
        with Path(data).open("rb") as stream:
            matches = hashlib.file_digest(stream, "sha256").hexdigest() == config["data_sha256"]
    else:
        raise ValueError("Checkpoint has no fingerprint for its training observation.")
    if not matches:
        raise ValueError("Observation differs from the checkpoint's training observation.")
    model = Reconstruction(KnownBlur(psf, y.shape, device), setting).to(device).eval()
    model.load_state_dict(state["model"])
    yt = torch.from_numpy(y)[None, None].to(device)
    with torch.no_grad():
        return model(yt, torch.zeros_like(yt))[0, 0].cpu().numpy()
