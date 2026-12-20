"""Fit one fresh network from an observation, without saved weights or a training set."""

import math
import time
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from . import camera, model

METHOD = "in_level_reduced-2000"


@dataclass(frozen=True)
class Settings:
    """Fixed profile selected on the development photographs."""

    device: str
    seed: int = 65348
    side: int = 64
    batch: int = 4
    scales: tuple[float, ...] = (0.5, 0.75)
    steps: tuple[int, ...] = (2000,)
    refresh: int = 500
    width: int = 32
    blocks: tuple[int, ...] = (1, 1, 1)
    circular: bool = False
    lr: float = 0.0008
    ema: float = 0.985
    views: int = 8
    contrast: float = 0.2
    lo: float = 0.05
    hi: float = 0.25
    probability: float = 0.5


def quantize(x, width, u):
    """Shifted uniform quantization using the *same* origin at all locations."""
    return width * ((x / width + u).floor() + (0.5 - u))


class PatchSolver:
    """One compiled program, independent network and optimizer state per case."""

    def __init__(self, a, n):
        self.n = n
        self.a = a
        self.dev = a.device
        torch.manual_seed(a.seed)
        self.initial = model.make_model(a)
        self.net = deepcopy(self.initial)
        self.avg = deepcopy(self.initial).eval()
        self.opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=a.lr,
            weight_decay=0.0001,
            fused=a.device == "cuda",
            capturable=a.device == "cuda",
        )
        self.bank = camera.bank_for(list(camera.REGIMES), a.side, a.device)
        self.sensor = camera.bank_for(list(camera.REGIMES), n, a.device)
        self.scales = torch.tensor(a.scales, device=a.device)
        self.store = torch.zeros((8, n, n), device=a.device)
        self.ix = torch.zeros((a.batch,), device=a.device, dtype=torch.long)
        self.graph = None
        if a.device == "cuda":
            self.capture()

    def step(self):
        """Create four paired examples, update the residual network and its moving average."""
        a = self.a
        d = self.dev
        b = a.batch
        self.opt.zero_grad(set_to_none=True)
        rows = torch.randint(8, (b,), device=d)
        origin = torch.randint(self.n, (b, 2), device=d)
        scales = self.scales[torch.randint(len(a.scales), (b,), device=d)]
        base = camera.resample(self.store[rows], origin, scales, a.side)
        # Consume the same draws across all level-set and corruption controls.
        var = 1 + a.contrast * (2 * torch.rand(b, 1, 1, device=d) - 1)
        x = base.mean((-2, -1), keepdim=True) + (base - base.mean((-2, -1), keepdim=True)) * var
        u = torch.rand_like(x)
        # The discarded draw keeps the exact seed schedule of the paired comparison.
        _ = torch.randint(a.side, (b, 2, 1, 1), device=d)
        width = a.lo + (a.hi - a.lo) * torch.rand(b, 1, 1, device=d)
        strength = 1.0 * (torch.rand(b, 1, 1, device=d) < a.probability)
        detail = quantize(x, width, u[:, :1, :1]) - x
        target = x + strength * detail
        ids = self.ix
        noisy = self.bank.simulate(target, ids)
        anchor, z = self.bank.encode(noisy, ids)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=d == "cuda", cache_enabled=False):
            residual = self.net(z.contiguous(memory_format=torch.channels_last))
        loss = ((anchor - target) / self.bank.scale + residual.float()).square().mean()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.avg.parameters()), list(self.net.parameters()), 1.0 - a.ema
            )
        return loss

    def capture(self):
        # Run the initialization and capture entirely on a non-default stream.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.step()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                scalar = self.step()
            self.graph = (g, scalar)
        torch.cuda.current_stream().wait_stream(stream)

    @torch.no_grad()
    def reset(self, initial_image, i):
        """Explicitly clear all parameters, optimizer buffers, template and RNG."""
        self.net.load_state_dict(self.initial.state_dict())
        self.avg.load_state_dict(self.initial.state_dict())
        for values in self.opt.state.values():
            for v in values.values():
                if not torch.is_tensor(v):
                    raise TypeError("Unrecognized optimizer state.")
                v.zero_()
        self.ix.fill_(i)
        self.fill(initial_image)
        torch.manual_seed(self.a.seed + 1)

    @torch.no_grad()
    def fill(self, initial_image):
        self.store.copy_(torch.cat([camera.rotate(initial_image, k) for k in range(8)]))

    def train(self, y, i):
        a = self.a
        idx = torch.tensor([i], device=a.device)
        initial_image = self.sensor.encode(camera.spectrum(y), idx)[0]
        self.reset(initial_image, i)
        for k in range(1, a.steps[-1] + 1):
            if self.graph is not None:
                graph, loss = self.graph
                graph.replay()
            else:
                loss = self.step()
            emit = k in a.steps
            refresh = a.refresh and k % a.refresh == 0 and k != a.steps[-1]
            if not emit and not refresh:
                continue
            value = loss.item()
            if not math.isfinite(value):
                raise ArithmeticError((k, value))
            assert all(int(self.opt.state[p]["step"].item()) == k for p in self.net.parameters())
            with torch.no_grad():
                pred = model.infer(self.avg, self.sensor, y, idx, a.views, chunk=4)
                if not pred.isfinite().all():
                    raise ArithmeticError("Nonfinite estimate")
                if refresh:
                    self.fill(pred)
                if emit:
                    yield k, pred[0].cpu().numpy(), initial_image[0].cpu().numpy(), value


def restore(observed, psf, sigma, device="auto"):
    """Return the raw estimate and analytic start. Each invocation fits exactly one image."""
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Choose auto, cpu or cuda.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu or --device auto.")
    y = np.ascontiguousarray(observed, dtype=np.float32)
    psf = np.ascontiguousarray(psf, dtype=np.float32)
    sigma = float(sigma)
    camera.validate(y, psf, sigma)
    if y.shape not in ((256, 256), (512, 512)):
        raise ValueError("Expected a grayscale 256 x 256 or 512 x 512 observation.")
    i = camera.regime(psf, sigma)
    a = Settings(device=device)
    prior_threads = torch.get_num_threads()
    prior_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_num_threads(2)
        if device == "cuda":
            torch.backends.cudnn.allow_tf32 = True
        begin = time.perf_counter()
        solver = PatchSolver(a, len(y))
        src = torch.as_tensor(y, device=device)[None]
        ready = time.perf_counter()
        step, pred, linear, _ = next(solver.train(src, i))
        if step != a.steps[-1] or pred.shape != y.shape or not np.isfinite(pred).all():
            raise ArithmeticError("Invalid restoration.")
        end = time.perf_counter()
        return dict(
            prediction=pred,
            linear=linear,
            method=METHOD,
            measurement=camera.fingerprint(y, psf, sigma),
            seconds=np.array([ready - begin, end - ready]),
            device=device,
        )
    finally:
        torch.backends.cudnn.allow_tf32 = prior_tf32
        torch.set_num_threads(prior_threads)
