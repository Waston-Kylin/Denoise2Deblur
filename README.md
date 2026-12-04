# Denoise2Deblur

Self-Supervised Learning for General Linear Inverse Problems in Image Restoration.

## Background

Deep learning has achieved remarkable performance in image restoration tasks. However, conventional supervised learning methods typically require large-scale paired datasets consisting of degraded observations and their corresponding ground-truth images, which are often difficult to obtain in practical applications.

Self-supervised denoising methods, such as Noise2Void, Noise2Self, and Self2Self, address this limitation by exploiting the statistical dependencies of signals and the conditional independence of noise, enabling neural networks to learn restoration mappings without clean targets.

Nevertheless, these methods are primarily designed for image denoising. Their direct extension to general inverse problems, such as image deblurring and CT reconstruction, remains challenging.

This project investigates the theoretical difficulties of extending self-supervised denoising methods to general linear inverse problems and explores potential algorithmic improvements.

## Problem Formulation

Consider the general linear observation model:

$$
y = Au + n,
$$

where:

- $u \in \mathbb{R}^d$: the unknown ground-truth image;
- $y \in \mathbb{R}^m$: the observed measurement;
- $A \in \mathbb{R}^{m \times d}$: the forward operator;
- $n \in \mathbb{R}^m$: the measurement noise.

Different choices of the forward operator correspond to different image restoration tasks:

| Task | Forward Operator |
| :--- | :--- |
| Image Denoising | Identity Operator |
| Image Deblurring | Convolution Operator |
| Image Inpainting | Sampling Operator |
| Image Super-resolution | Blurring and Downsampling Operator |
| CT Reconstruction | Radon Transform |

The objective is to learn a reconstruction mapping

$$
F_\theta:\mathbb{R}^m \rightarrow \mathbb{R}^d,
\qquad F_\theta(y) \approx u,
$$

without access to ground-truth images.

For image denoising ($A=I$), existing self-supervised methods establish the following risk decomposition under appropriate statistical assumptions and $\mathcal{J}$-invariance:

$$
\mathbb{E}\|F_\theta(y)-y\|_2^2
=
\mathbb{E}\|F_\theta(y)-u\|_2^2
+
\mathbb{E}\|n\|_2^2.
$$

However, when $A \neq I$, this theoretical guarantee cannot be directly transferred to the image-domain reconstruction risk.

The main challenges investigated in this project include:

- The inconsistency between measurement-domain and image-domain risks.
- Degenerate solutions of data consistency objectives.
- Ill-conditioning, null-space ambiguity, and noise amplification.
- Violation of conditional noise independence after measurement transformations.
- Information loss introduced by self-supervised masking.

## Related Work

This project is primarily based on the following three representative self-supervised denoising methods:

- **Noise2Void (N2V)**  
  Krull, A., Buchholz, T. O., & Jug, F. (2019).  
  [Noise2Void: Learning Denoising from Single Noisy Images](https://openaccess.thecvf.com/content_CVPR_2019/html/Krull_Noise2Void_-_Learning_Denoising_From_Single_Noisy_Images_CVPR_2019_paper.html). CVPR 2019.

- **Noise2Self (N2S)**  
  Batson, J., & Royer, L. (2019).  
  [Noise2Self: Blind Denoising by Self-Supervision](https://proceedings.mlr.press/v97/batson19a.html). ICML 2019.

- **Self2Self (S2S)**  
  Quan, Y., Chen, M., Pang, T., & Ji, H. (2020).  
  [Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image](https://openaccess.thecvf.com/content_CVPR_2020/html/Quan_Self2Self_With_Dropout_Learning_Self-Supervised_Denoising_From_Single_Image_CVPR_2020_paper.html). CVPR 2020.

## Documentation

| Document | Description |
| :--- | :--- |
| [Project Report](./report/report.pdf) | Mathematical formulation, related methods, and theoretical analysis of self-supervised learning for general linear inverse problems. |
| [Presentation Slides](./pre/Denoise2Deblur.pdf) | Project presentation summarizing the theoretical foundations, existing methods, and major challenges. |

## 