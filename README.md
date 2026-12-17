# Denoise2Deblur

**Self-Supervised Learning for Image Linear Inverse Problems: Theoretical Analysis and Single-Image Deblurring**

[**Project Report (PDF)**](./doc/report.pdf) · [**Presentation Slides (PDF)**](./doc/presentation.pdf) · [**Interactive SVD Error Demo**](./doc/singular_value.html) · [**Benchmark Results**](./results/deblurring/)

---

**Denoise2Deblur** studies why blind-spot self-supervised denoising methods (*Noise2Void*, *Noise2Self*, *Self2Self*) cannot be directly transferred to general linear inverse problems ($A \neq I$), and develops single-image self-supervised deblurring algorithms that recover sharp details **from a single blurred and noisy observation without any external clean training data**.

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

To address high-frequency loss attenuation and inverse noise amplification in **non-blind single-image deblurring** ($y = k * u + n$ with known blur kernel $k$ and noise level $\sigma_n$), our approach combines three key mechanisms:

- **Regularized Linear Inversion & Scaled Residual Learning**: Instead of unconstrained inversion, we compute a frequency-domain Tikhonov/Wiener regularized inverse $Wz$:

  $$
  \mathcal{F}(Wz)(\omega) = \frac{\overline{K(\omega)}}{|K(\omega)|^2 + \lambda(\omega)} \mathcal{F}(z)(\omega),
  $$

  which preserves high-SNR low/mid-frequency structures while suppressing high-frequency noise blow-up. The network predicts a zero-initialized scaled residual correction $F_\theta(z) = Wz + \alpha G_\theta(z)$ around this physical baseline.
- **Cross-Scale Synthetic Image-Domain Supervision**: Coarse structures in the preliminary template retain high contrast after regularized inversion, whereas fine details are strongly attenuated in measurement-domain re-blurring losses. Downsampling preliminary reconstructions by factors $s \in \{0.5, 0.75\}$ maps clean coarse structures into sharp high-frequency targets $v$. Synthesizing degraded pairs $z = Av + \eta$ ($\eta \sim \mathcal{N}(0, \sigma_n^2 I)$) enables direct **image-domain** supervision $\|F_\theta(z) - v\|_2^2$ without $|K(\omega)|^2$ attenuation.
- **Consistency & Edge Refinement**: The modular prototype in [`code/`](./code/) integrates held-out grid-masked measurement losses, dual-mask prediction consistency, and periodic bicubic scale synthesis; our full benchmarked pipeline (Section 4 of [`doc/report.pdf`](./doc/report.pdf)) further incorporates patch-wise shared-threshold random quantization (unbiased and contrast-preserving in expectation), EMA weight averaging, multi-round template refresh, and 8-fold geometric test-time augmentation.

## Repository Structure

```text
Denoise2Deblur/
├── code/                               # Single-image self-supervised deblurring package & CLI
│   ├── __main__.py                     # CLI entry point (prepare, train, predict, compare)
│   ├── operators.py                    # FFT circular convolution, Tikhonov inversion & TV
│   ├── model.py                        # Direct, identity-residual & inverse-residual DnCNN
│   ├── masking.py                      # Held-out validation & grid training partitions
│   ├── scale.py                        # Periodic bicubic downscaling ({0.5, 0.75}) for scale targets
│   ├── losses.py                       # Masked observation, consistency, TV & synthetic scale losses
│   ├── train.py                        # Per-image training loop, validation & checkpointing
│   └── images.py                       # Benchmark degradation regimes & comparison plotting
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
- **PyTorch** $\ge 2.0$ (CUDA recommended for training; `code/` supports both `--device cuda` and `--device cpu`)
- `numpy`, `scikit-image`, `Pillow`, `matplotlib`

Install all required packages via `pip`:

```bash
pip install torch numpy scikit-image Pillow matplotlib
```

## Usage

### 1. Single-Image Self-Supervised Deblurring (`code/`)

> **Note:** Because Python's standard library includes a built-in module named `code`, invoke the package as `Denoise2Deblur.code` with `PYTHONPATH=..` from the repository root (or `python -m Denoise2Deblur.code` from the parent directory).

Run the complete four-step pipeline (prepare observation $\rightarrow$ self-supervised training $\rightarrow$ checkpoint inference $\rightarrow$ side-by-side visual evaluation) from the `Denoise2Deblur/` root directory:

```bash
# 1. Generate a blurred & noisy observation from a built-in sample ("camera" or "grass")
#    or pass --image /path/to/photo.png for a 256x256 center crop.
#    --with-reference stores the clean crop strictly for post-hoc PSNR/SSIM evaluation.
PYTHONPATH=.. python -m Denoise2Deblur.code prepare \
  --sample camera \
  --regime standard_low \
  --with-reference \
  --output runs/demo_obs.npz

# 2. Fit a fresh single-image self-supervised model to the degraded observation
PYTHONPATH=.. python -m Denoise2Deblur.code train \
  --data runs/demo_obs.npz \
  --output runs/demo_fit \
  --method full \
  --steps 1500 \
  --device auto

# 3. Reconstruct the image from a saved per-image checkpoint
PYTHONPATH=.. python -m Denoise2Deblur.code predict \
  --data runs/demo_obs.npz \
  --checkpoint runs/demo_fit/model_1500.pt \
  --output runs/demo_pred.npz \
  --device auto

# 4. Render side-by-side visual comparison with PSNR and SSIM scores
PYTHONPATH=.. python -m Denoise2Deblur.code compare \
  --data runs/demo_obs.npz \
  --prediction runs/demo_pred.npz \
  --output runs/demo_compare.png
```

**Supported Degradation Regimes (`--regime`):**

| Regime | Gaussian PSF Size | Blur SD ($\sigma_b$) | Noise SD ($\sigma_n$) |
| :--- | :---: | :---: | :---: |
| `standard_low` | $9 \times 9$ | $1.6\text{ px}$ | $5 / 255$ |
| `standard_high` | $9 \times 9$ | $1.6\text{ px}$ | $25 / 255$ |
| `strong_low` | $21 \times 21$ | $3.2\text{ px}$ | $5 / 255$ |
| `strong_high` | $21 \times 21$ | $3.2\text{ px}$ | $25 / 255$ |

**Supported Self-Supervised & Ablation Variants (`--method`):**

| Method Flag | Physical Inverse Base | Dual-Mask Consistency | Multi-Scale Synthesis | TV Prior |
| :--- | :---: | :---: | :---: | :---: |
| `full` *(default)* | $\checkmark$ | $\checkmark$ | $\checkmark$ | — |
| `direct` | — | — | — | — |
| `tv` | — | — | — | $\checkmark$ |
| `existing` | — | $\checkmark$ | $\checkmark$ | — |
| `identity_residual` | Identity skip | $\checkmark$ | $\checkmark$ | — |
| `physical` | $\checkmark$ | — | — | — |
| `physical_scale` | $\checkmark$ | — | $\checkmark$ | — |
| `physical_consistency` | $\checkmark$ | $\checkmark$ | — | — |

### 2. Reproducing Single-Image Denoising Baselines (`results/denoising_reproduction/`)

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
| **Ours** | **None** | **24.498** | <u>0.6675</u> | <u>25.898</u> | <u>0.7096</u> |
| DRUNet-HQS *(pretrained)* | <u>24.486</u> | **0.6734** | **26.001** | **0.7178** |

Full per-condition breakdowns, paired bootstrap $95\%$ confidence intervals, and ablation tables are stored in [`results/deblurring/data/`](./results/deblurring/data/) and [`results/deblurring/experimental_results.xlsx`](./results/deblurring/experimental_results.xlsx).

## Documentation

| Document | Description |
| :--- | :--- |
| [Project Report (`doc/report.pdf`)](./doc/report.pdf) | Complete mathematical formulation, theoretical failure analysis for $A \neq I$, proposed single-image deblurring algorithm, and benchmark experiments. |
| [Presentation Slides (`doc/presentation.pdf`)](./doc/presentation.pdf) | Slide deck summarizing the theoretical framework, key challenges, and visual insights. |
| [Interactive SVD Analysis (`doc/singular_value.html`)](./doc/singular_value.html) | Interactive visualization demonstrating singular-value weighting between measurement-domain and image-domain reconstruction errors. |


## Key References

- **Noise2Void**: Krull, A., Buchholz, T.-O., & Jug, F. (2019). *Noise2Void — Learning Denoising From Single Noisy Images*. CVPR 2019.
- **Noise2Self**: Batson, J., & Royer, L. (2019). *Noise2Self: Blind Denoising by Self-Supervision*. ICML 2019.
- **Self2Self**: Quan, Y., Chen, M., Pang, T., & Ji, H. (2020). *Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image*. CVPR 2020.
- **ZSSR**: Shocher, A., Cohen, N., & Irani, M. (2018). *"Zero-Shot" Super-Resolution Using Deep Internal Learning*. CVPR 2018.
- **Scale-Equivariant Imaging**: Scanvic, J., Davies, M., Abry, P., & Tachella, J. (2026). *Scale-Equivariant Imaging: Self-Supervised Learning for Image Super-Resolution and Deblurring*. IEEE TCI.

## License & Acknowledgements

The `DnCNN` module in [`code/dncnn.py`](./code/dncnn.py) is adapted from `czbiohub-sf/noise2self` under the BSD 3-Clause License (see [`code/LICENSE.noise2self`](./code/LICENSE.noise2self)). Reference implementations and original licenses for baseline denoising reproductions are preserved under [`results/denoising_reproduction/references/`](./results/denoising_reproduction/references/).
