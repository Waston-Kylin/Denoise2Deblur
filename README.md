# Denoise2Deblur

**Self-Supervised Learning for Image Linear Inverse Problems: Theoretical Analysis and Single-Image Deblurring**

[**Project Report (PDF)**](./doc/report.pdf) · [**Presentation Slides (PDF)**](./doc/presentation.pdf) · [**Interactive SVD Error Demo**](./doc/singular_value.html) · [**Benchmark Results**](./results/deblurring/)

---

**Denoise2Deblur** studies why blind-spot self-supervised denoising methods (*Noise2Void*, *Noise2Self*, *Self2Self*) cannot be directly transferred to general linear inverse problems ($A \neq I$), and develops a single-image self-supervised deblurring solver that recovers sharp details **from a single blurred and noisy observation without any external clean training data or pretrained weights**.

![BSDS500 Deblurring Examples](./results/deblurring/figures/bsds500_selected_examples.png)
*Visual comparison on BSDS500 under Gaussian blur ($\sigma_b = 1.6\text{ px}$) and additive white Gaussian noise ($\sigma_n = 25/255$).*

## Problem Formulation & Theoretical Challenges

Many image restoration tasks follow the linear observation model:

$$
y = Au + n,
$$

where $u \in \mathbb{R}^d$ is the unknown clean image, $y \in \mathbb{R}^m$ is the degraded measurement, $A \in \mathbb{R}^{m \times d}$ is a known forward degradation operator (e.g., $A = I$ for denoising, circular/2D convolution for deblurring, Radon transform for CT), and $n \in \mathbb{R}^m$ is zero-mean measurement noise. The goal is to learn a reconstruction mapping $F_\theta(y) \approx u$ **without ground-truth targets**.

For **image denoising** ($A = I$), $\mathcal{J}$-invariant (blind-spot) predictors satisfy the exact self-supervised risk decomposition under conditional noise independence:

$$
\mathbb{E}\|F_\theta(y) - y\|_2^2 = \mathbb{E}\|F_\theta(y) - u\|_2^2 + \mathbb{E}\|n\|_2^2.
$$

When **$A \neq I$**, however, extending self-supervised learning faces fundamental theoretical obstacles (analyzed in detail in Sections 2–3 of the [Project Report](./doc/report.pdf)):

1. **Biased Observation Target**: $\mathbb{E}[y \mid u] = Au \neq u$; standard pixel-wise blind-spot losses converge to the degraded signal $Au$ rather than $u$.
2. **Degenerate Data Consistency & Noise Amplification**: Minimizing $\|AF_\theta(y) - y\|_2^2$ directly allows $F_\theta(y) = A^{-1}y = u + A^{-1}n$, severely amplifying noise along small singular values while leaving null-space components $\ker(A)$ unidentifiable.
3. **Measurement- vs. Image-Domain Risk Mismatch**: Even with held-out measurements $y_J$, the measurement error $\|A_J(\hat{u} - u)\|_2^2 = \sum_{i=1}^r \sigma_i^2 c_i^2$ down-weights high-frequency image errors by squared singular values $\sigma_i^2 \ll 1$ (see the [Interactive SVD Analysis](./doc/singular_value.html)).
4. **Correlated Noise & Masking Ill-Conditioning**: Linear pre-reconstructions $z = By$ introduce spatial noise correlation ($\operatorname{Cov}(Bn \mid u) = \tau^2 BB^\top$), while masking measurements enlarges the null space ($\ker(A) \subseteq \ker(A_{J^c})$).

## Method Overview

To address high-frequency loss attenuation and inverse noise amplification in **non-blind single-image deblurring** ($y = k * u + n$ with known blur kernel $k$ and noise level $\sigma_n$), our solver ([`code/deblur/`](./code/deblur/)) fits a fresh lightweight network directly to the single degraded observation via three core mechanisms:

- **Regularized Linear Inversion & Scaled Residual U-Net**: Instead of unconstrained inversion, we compute a frequency-domain derivative-regularized linear inverse $Wz$:

$$
\mathcal{F}(Wz)(\omega) = \frac{\overline{K(\omega)}}{|K(\omega)|^2 + \lambda(\omega)} \mathcal{F}(z)(\omega), \qquad \lambda(\omega) = \frac{\sigma_n^2 \rho(\omega)^2}{c_0},
$$

  which preserves high-SNR low/mid-frequency structures while suppressing high-frequency noise blow-up. A zero-initialized three-resolution Residual U-Net ($32 / 64 / 128$ channels) takes an 8-channel filter-bank & camera descriptor representation $\Phi(z)$ and predicts a scaled residual correction $F_\theta(z) = Wz + 0.05\,G_\theta(\Phi(z))$.
- **Two-Scale Synthetic Image-Domain Supervision**: Coarse structures in the preliminary template retain high contrast after regularized inversion, whereas fine details are strongly attenuated in measurement-domain re-blurring losses. Periodic bicubic downsampling of $64 \times 64$ patches by factors $s \in \{0.5, 0.75\}$ (with random contrast jitter) maps clean coarse structures into sharp high-frequency targets $v$. Synthesizing degraded pairs $z = Av + \eta$ ($\eta \sim \mathcal{N}(0, \sigma_n^2 I)$) enables direct **image-domain** residual training without $|K(\omega)|^2$ attenuation.
- **Shared-Threshold Random Quantization & Iterative Template Refresh**: With probability $0.5$, each downsampled target patch undergoes shifted uniform quantization using a single shared bin width $\Delta \in [0.05, 0.25]$ and random offset $U \in [0, 1)$, sharpening gentle edge ramps into crisp steps while remaining unbiased and contrast-preserving in expectation. Each image is trained for $2{,}000$ AdamW steps with EMA weight averaging ($0.985$), refreshing the sampling template every $500$ steps via 8-fold dihedral test-time augmentation (accelerated with BF16 mixed precision and CUDA Graphs on GPU).

## Repository Structure

```text
Denoise2Deblur/
├── code/
│   ├── deblur/                         # Standalone single-image self-supervised deblurring solver
│   │   ├── __init__.py                 # Package exports (restore, METHOD)
│   │   ├── __main__.py                 # CLI entry point (python -m deblur input.npz output.npz)
│   │   ├── camera.py                   # Gaussian camera regimes, FFT filter bank & bicubic resampling
│   │   ├── model.py                    # Three-resolution Residual U-Net & 8-view geometric TTA
│   │   └── solver.py                   # 2,000-step two-scale patch solver, shared quantization & CUDA Graph
│   └── supplement/                     # Benchmark preparation, baselines, ablations & paired scoring
│       ├── __main__.py                 # Unified runner for all baselines, proposed solver & ablations
│       ├── prepare.py                  # Observation & isolated reference builder (camera, BSDS500, DIV2K)
│       ├── course.py                   # Single-image DnCNN controls (Direct + A, + TV, Masked + A)
│       ├── classical.py                # Model-based & PnP controls (BM3D-HQS, BM3D-ADMM, DRUNet-HQS)
│       ├── drunet.py                   # Grayscale UNetRes loader for pretrained DPIR weights
│       ├── fit.py                      # Four single-component ablation variants of PatchSolver
│       └── score.py                    # PSNR/SSIM evaluation & 20,000-resample paired bootstrap CIs
├── doc/                                # Project documentation
│   ├── report.pdf                      # Full technical report (theory, method & experiments)
│   ├── presentation.pdf                # Presentation slides
│   └── singular_value.html             # Interactive singular-value error weighting visualization
└── results/                            # Experimental data, figures & baseline reproductions
    ├── deblurring/                     # Quantitative & qualitative deblurring benchmark results
    │   ├── data/                       # CSV tables (BSDS500, DIV2K, per-condition & ablations)
    │   ├── figures/                    # Visual comparison figures on BSDS500 and DIV2K
    │   ├── single_image/               # Method-by-method visual progression on a single image
    │   └── experimental_results.xlsx   # Complete workbook with 95% paired bootstrap CIs
    └── denoising_reproduction/         # Single-image denoising reproductions (N2S, N2V, S2S)
        ├── scripts/                    # Data preparation & training scripts (01–04)
        ├── models/                     # PyTorch ports of Noise2Void U-Net & Self2Self PConv U-Net
        ├── references/                 # Pinned upstream reference code & licenses
        └── runs/                       # Summary metrics, loss curves & visual comparisons
```

## Dependencies

- **Python** $\ge 3.10$
- **Core solver (`code/deblur/`)**: `torch` ($\ge 2.0$, CUDA with BF16 recommended; CPU FP32 supported) and `numpy`
- **Benchmark prep, scoring & denoising scripts (`code/supplement/`, `results/denoising_reproduction/`)**: `Pillow`, `scikit-image`, `matplotlib`
- **Optional external PnP comparators**:
  - `bm3d==4.0.3` and `bm4d==4.2.5` for `BM3D-HQS` (`hqs`) and `BM3D-ADMM` (`admm`)
  - Official DPIR grayscale checkpoint [`drunet_gray.pth`](https://github.com/cszn/DPIR) for pretrained `DRUNet-HQS` (`drunet`)

```bash
pip install torch numpy Pillow scikit-image matplotlib
# Optional for BM3D-HQS / BM3D-ADMM baselines:
pip install bm3d==4.0.3 bm4d==4.2.5
```

## Usage

Run all `deblur` and `supplement` commands from the [`code/`](./code/) directory. The solver supports $256 \times 256$ and $512 \times 512$ grayscale observations (intensities in $[0, 1]$) across four Gaussian blur-noise regimes:

| Regime | Gaussian PSF Size | Blur SD ($\sigma_b$) | Noise SD ($\sigma_n$) |
| :--- | :---: | :---: | :---: |
| `standard_low` | $9 \times 9$ | $1.6\text{ px}$ | $5 / 255$ |
| `standard_high` | $9 \times 9$ | $1.6\text{ px}$ | $25 / 255$ |
| `strong_low` | $21 \times 21$ | $3.2\text{ px}$ | $5 / 255$ |
| `strong_high` | $21 \times 21$ | $3.2\text{ px}$ | $25 / 255$ |

### 1. Quick Start & Standalone Solver (`code/deblur/`)

```bash
cd code

# Prepare the built-in camera demo (writes 4 degraded NPZs to inputs/ and clean NPY to references/)
python -m supplement.prepare --output ../runs/demo

# Restore a single observation NPZ directly with the standalone solver (--device: auto | cuda | cpu)
python -m deblur \
  ../runs/demo/inputs/camera_standard_high_s8100.npz \
  ../runs/demo/camera_restored.npz \
  --device auto
```

Each input `.npz` contains `observed` ($H \times W$ `float32`), `psf` (odd 2D Gaussian kernel summing to $1$), and `sigma` (noise SD in $[0, 1]$). The output `.npz` contains `prediction` (restored image), `linear` (initial regularized inverse $Wy$), `method` (`in_level_reduced-2000`), `measurement` (SHA-256 input fingerprint), `seconds`, and `device`.

You can also invoke `deblur.restore` directly in Python (with `code/` as the working directory or on `PYTHONPATH`):

```python
from deblur import restore
from deblur.camera import REGIMES, get_kernel

side, blur_sd, sigma = REGIMES["standard_high"]
result = restore(observed, get_kernel(side, blur_sd), sigma, device="auto")
restored_image, linear_estimate = result["prediction"], result["linear"]
```

### 2. Benchmark Comparisons, Ablations & Paired Scoring (`code/supplement/`)

`supplement` runs any baseline or ablation over either a single `.npz` file or a directory of observations, and evaluates predictions against isolated clean references with 20,000-resample paired bootstrap $95\%$ confidence intervals:

```bash
cd code

# Run baseline and proposed solver on the prepared demo folder
python -m supplement direct ../runs/demo/inputs ../runs/demo/direct
python -m supplement full   ../runs/demo/inputs ../runs/demo/full

# Score PSNR & SSIM (overall and per regime) with paired difference (full minus direct)
python -m supplement.score ../runs/demo ../runs/demo/full --baseline ../runs/demo/direct
```

To prepare the full benchmark splits used in the report ($800$ BSDS500 test cases, $400$ DIV2K cases, and $64$ development cases):

```bash
python -m supplement.prepare --split test --bsds /path/to/BSDS500/data/images --output ../runs/test
python -m supplement.prepare --split div2k --div2k /path/to/DIV2K_valid_HR --output ../runs/div2k
python -m supplement.prepare --split development --bsds /path/to/BSDS500/data/images --kodak /path/to/kodak --output ../runs/dev
```

**Available `python -m supplement <method>` Options:**

| Category | Method Flag | Description |
| :--- | :--- | :--- |
| **Linear & Raw** | `input` / `linear` | Degraded observation $y$ / regularized linear inverse $Wy$ |
| **DnCNN Controls** | `direct` / `tv` / `masked` | `Direct + A` (100 steps), `Direct + A + TV` (50 steps), `Masked + A` (300 steps) |
| **Classical PnP** | `admm` / `hqs` | `BM3D-ADMM` and `BM3D-HQS` (24 CPU iterations; requires `bm3d`, `bm4d`) |
| **Pretrained PnP** | `drunet` | `DRUNet-HQS` (16 iterations; pass `--weights /path/to/drunet_gray.pth`) |
| **Proposed** | `full` | Unmodified proposed solver (`deblur.restore`, 2,000 steps) |
| **Ablations** | `native` | Sample training patches at native scale ($1.0$) only |
| | `raw-skip` | Replace $Wz$ with raw input $z$ as the additive residual base |
| | `raw-template` | Use raw observation $y$ instead of $Wy$ as the initial template |
| | `dual-noq` | Disable patch-wise shared-threshold random quantization |

### 3. Reproducing Single-Image Denoising Baselines (`results/denoising_reproduction/`)

To reproduce the single-image self-supervised denoising baselines (*Noise2Self*, *Noise2Void*, and *Self2Self*) on the `Cameraman` image ($\sigma_n = 0.1$, CUDA required):

```bash
cd results/denoising_reproduction
python scripts/01_prepare_noise2self_data.py
python scripts/02_train_noise2self.py
python scripts/03_train_noise2void.py
python scripts/04_train_self2self.py
```

Pre-computed metrics, training curves, and visual comparisons are available under [`results/denoising_reproduction/runs/`](./results/denoising_reproduction/runs/).

## Experimental Highlights

Mean deblurring performance across 4 degradation conditions on **BSDS500** ($200 \text{ images} \times 4 = 800 \text{ cases}$) and **DIV2K** ($100 \text{ images} \times 4 = 400 \text{ cases}$), without any external training data for all methods except the supervised oracle reference `DRUNet-HQS (pretrained)`:

| Method | BSDS500 PSNR (dB) $\uparrow$ | BSDS500 SSIM $\uparrow$ | DIV2K PSNR (dB) $\uparrow$ | DIV2K SSIM $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| Degraded Input | 20.457 | 0.3779 | 21.106 | 0.3933 |
| Direct + $A$ | 19.954 | 0.4328 | — | — |
| Direct + $A$ + TV | 22.011 | 0.5204 | — | — |
| Masked + $A$ | 23.359 | 0.5981 | — | — |
| Linear Estimate ($Wy$) | 23.378 | 0.5897 | 24.387 | 0.6152 |
| BM3D-ADMM | 24.367 | 0.6640 | 25.733 | 0.7042 |
| BM3D-HQS | 24.409 | 0.6671 | 25.796 | 0.7083 |
| **Ours** | **24.498** | <u>0.6675</u> | <u>25.898</u> | <u>0.7096</u> |
| DRUNet-HQS *(pretrained)* | <u>24.486</u> | **0.6734** | **26.001** | **0.7178** |

Full per-condition breakdowns, paired bootstrap $95\%$ confidence intervals, and ablation tables are stored in [`results/deblurring/data/`](./results/deblurring/data/) and [`results/deblurring/experimental_results.xlsx`](./results/deblurring/experimental_results.xlsx).

## Documentation

| Document | Description |
| :--- | :--- |
| [Project Report (`doc/report.pdf`)](./doc/report.pdf) | Complete mathematical formulation, theoretical failure analysis for $A \neq I$, proposed single-image deblurring algorithm, and benchmark experiments. |
| [Presentation Slides (`doc/presentation.pdf`)](./doc/presentation.pdf) | Slide deck summarizing the theoretical framework, key challenges, proposed method, and experimental findings. |
| [Interactive SVD Analysis (`doc/singular_value.html`)](./doc/singular_value.html) | Interactive visualization demonstrating singular-value weighting between measurement-domain and image-domain reconstruction errors. |

## Key References

- **Noise2Void**: Krull, A., Buchholz, T.-O., & Jug, F. (2019). *Noise2Void — Learning Denoising From Single Noisy Images*. CVPR 2019.
- **Noise2Self**: Batson, J., & Royer, L. (2019). *Noise2Self: Blind Denoising by Self-Supervision*. ICML 2019.
- **Self2Self**: Quan, Y., Chen, M., Pang, T., & Ji, H. (2020). *Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image*. CVPR 2020.
- **ZSSR**: Shocher, A., Cohen, N., & Irani, M. (2018). *"Zero-Shot" Super-Resolution Using Deep Internal Learning*. CVPR 2018.
- **Scale-Equivariant Imaging**: Scanvic, J., Davies, M., Abry, P., & Tachella, J. (2026). *Scale-Equivariant Imaging: Self-Supervised Learning for Image Super-Resolution and Deblurring*. IEEE TCI.

## License & Acknowledgements

- The 8-layer `DnCNN` control in [`code/supplement/course.py`](./code/supplement/course.py) is adapted from `czbiohub-sf/noise2self` under the MIT License (see [`code/supplement/LICENSE.noise2self`](./code/supplement/LICENSE.noise2self)).
- The grayscale `UNetRes` comparator in [`code/supplement/drunet.py`](./code/supplement/drunet.py) is adapted from `cszn/DPIR` under the MIT License (see [`code/supplement/LICENSE.dpir`](./code/supplement/LICENSE.dpir)).
- Reference implementations and upstream open-source licenses for the single-image denoising reproductions (*Noise2Self*, *Noise2Void*, and *Self2Self*) are preserved under [`results/denoising_reproduction/references/`](./results/denoising_reproduction/references/).
