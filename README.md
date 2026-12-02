# awesome-zero-shot-denoising

![papers](https://img.shields.io/badge/papers-124-blue) ![method families](https://img.shields.io/badge/method_families-3-green)

A companion index to the zero-shot denoising survey. Browse methods by the source of supervision, or look papers up by imaging scenario.

## Table of Contents

- [0. Overview](#overview)
- [1. N2N-style](#n2n)
  - [1.1 Direct pairing · Repeated acquisition over time](#n2n-1)
  - [1.2 Direct pairing · Spatial redundancy](#n2n-2)
  - [1.3 Direct pairing · Imaging-physics guidance](#n2n-3)
  - [1.4 Pseudo-pairing · Downsampling and subsampling](#n2n-4)
  - [1.5 Pseudo-pairing · Recorruption and noise injection](#n2n-5)
  - [1.6 Pseudo-pairing · Similarity and self-consistency](#n2n-6)
- [2. N2V-style](#n2v)
  - [2.1 Theory of the single-pixel blind spot](#n2v-1)
  - [2.2 Relaxed constraints and visible blind spots](#n2v-2)
  - [2.3 Decorrelating sampling](#n2v-3)
  - [2.4 Mask shapes and attention](#n2v-4)
  - [2.5 High-dimensional masking](#n2v-5)
  - [2.6 Medical and geophysical applications](#n2v-6)
- [3. Model-prior-assisted](#prior)
  - [3.1 Untrained networks and implicit representations](#prior-1)
  - [3.2 Structural regularisation and domain knowledge](#prior-2)
  - [3.3 Statistical and risk priors](#prior-3)
  - [3.4 Pretrained priors for natural images and general restoration](#prior-4)
  - [3.5 Pretrained priors for medical and scientific imaging](#prior-5)
- [4. Applications](#apps)
  - [4.1 Natural images](#apps-natural)
  - [4.2 Medical imaging](#apps-medical)
  - [4.3 Scientific imaging](#apps-scientific)
  - [4.4 Other imaging applications](#apps-other)
- [5. Related Surveys](#surveys)
- [6. Other Works](#other)
  - [6.1 Classical methods and supervised baselines](#baselines)
  - [6.2 Further works discussed in the text](#more)
  - [6.3 Outlook](#outlook)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

<a id="overview"></a>

## 0. Overview

This index organises the zero-shot denoising literature around one question: **when no paired noisy and clean images are available at training time, where does the supervision come from?** Within the scope of the survey a method may use a single noisy image, repeated observations, a known imaging model, or an external pretrained model. The data requirement of each method is listed under its category.

### [N2N-style](#n2n) · Learn from a second noisy view

<img src="figures/N2N-style.png" width="480" alt="Two noisy views of one scene supply the input and the training target.">

Noise2Noise uses a second observation of the same scene as the target. Neighbor2Neighbor constructs a pair from nearby samples in a single image. In both cases, the two views must agree closely enough on the underlying signal. [Chapter 3 · 39 entries](#n2n)

### [N2V-style](#n2v) · Predict a hidden pixel

<img src="figures/N2V-style.png" width="480" alt="The centre pixel is hidden, predicted from its neighbours, and compared with its held-out value.">

Noise2Void and Noise2Self predict each held-out value from its surroundings. The original noisy value supplies the target. Spatially correlated noise can make part of that noise predictable from neighbouring pixels. [Chapter 4 · 33 entries](#n2v)

### [Model-prior-assisted](#prior) · Constrain the reconstruction

<img src="figures/Model-prior-assisted.png" width="480" alt="A smoothness prior constrains the reconstruction fitted to noisy measurements.">

Deep Image Prior constrains the estimate through network structure. Noise2Score uses distributional information and noise statistics, while DDRM combines a pretrained diffusion prior with the measurement model. [Chapter 5 · 35 entries](#prior)

**No.** is the reference number at the end of the survey. Entries within a subsection are sorted by year, newest first. Titles link to the DOI, preprint or venue page.

The Code column lists only implementations **whose address is given in the paper itself**, labelled by framework: `PyTorch (author)` means a PyTorch implementation released by the authors themselves. A dash (—) means the paper gives no code address; an existing author repository is not listed in that case.

**Type Explanation**

| Type | N2N | N2V | Prior | N2C |
| --- | --- | --- | --- | --- |
| Meaning | Observation pairing or pseudo-pairing | Blind-spot or context prediction | Model-prior assistance | Supervised baseline trained on clean references |

<a id="n2n"></a>

## 1. N2N-style

Noise2Noise predicts one noisy observation of a scene from another. Under a squared loss, if the conditional mean of the target observation given the input equals that of the clean signal, both training objectives share the same population-risk optimum. When adjacent slices or sub-images are paired, check whether motion, texture or band differences change the target content.


<a id="n2n-1"></a>

### 1.1 Direct pairing · Repeated acquisition over time

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 28 | [Self-Supervised Noise Adaptive MRI Denoising via Repetition to Repetition (Rep2Rep) Learning](https://doi.org/10.1002/mrm.70155) | Magnetic Resonance in Medicine | N2N | Rep2Rep | — | Low-field MRI | 2026 |
| 30 | [Enhancing bone scan image quality: an improved self-supervised denoising approach](https://doi.org/10.1088/1361-6560/ad7e79) | Physics in Medicine & Biology | N2N | Self-supervised bone scan denoising | — | Whole-body bone scintigraphy | 2024 |
| 31 | [Deep ultrasound denoising without clean data](https://doi.org/10.1117/12.2650041) | Medical Imaging 2023: Ultrasonic Imaging and Tomography | N2N | Ultrasound RF denoising | — | Ultrasound RF data | 2023 |
| 29 | [SDnDTI: Self-supervised deep learning-based denoising for diffusion tensor MRI](https://doi.org/10.1016/j.neuroimage.2022.119033) | NeuroImage | N2N | SDnDTI | [PyTorch (author)](https://github.com/qiyuantian/SDnDTI) | Diffusion tensor MRI | 2022 |
| 27 | [Self-supervised PET denoising](https://doi.org/10.1007/s13139-020-00667-2) | Nuclear Medicine and Molecular Imaging | N2N | Self-supervised PET denoising | — | Brain PET | 2020 |

<a id="n2n-2"></a>

### 1.2 Direct pairing · Spatial redundancy

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | [Leveraging spatial-angular redundancy for self-supervised denoising of 3D fluorescence imaging without temporal dependency](https://doi.org/10.1038/s41467-025-66654-3) | Nature Communications | N2N | Light-field denoising | [PyTorch (author)](https://github.com/LF-denoising/LF-denoising) | 3D fluorescence microscopy | 2025 |
| 34 | [Guided Feature Fusion: Zero-Shot Framework for Hyperspectral Image Denoising](https://doi.org/10.1109/tgrs.2025.3591508) | IEEE Transactions on Geoscience and Remote Sensing | N2N | Guided feature fusion for hyperspectral imaging | — | Hyperspectral imaging | 2025 |
| 32 | [Self-supervised denoising of Nyquist-sampled volumetric images via deep learning](https://doi.org/10.1117/1.jmi.10.2.024005) | Journal of Medical Imaging | N2N | noise2Nyquist | [PyTorch (author)](https://github.com/mbapplegate/noise2Nyquist) | Confocal microscopy and CT | 2023 |

<a id="n2n-3"></a>

### 1.3 Direct pairing · Imaging-physics guidance

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 36 | [Lightweight Physics-Aware Zero-Shot UltrasoundPlane-Wave Denoising](https://doi.org/10.2139/ssrn.7304376) | SSRN | N2N | Physics-aware ultrasound denoising | — | Plane-wave ultrasound | 2026 |
| 35 | [Zero-Shot Low-dose CT Denoising via Sinogram Flicking](https://arxiv.org/abs/2504.07927) | arXiv | N2N | Sinogram Flicking | [PyTorch (author)](https://github.com/shiyongyi/Physics-Aware-Zero-Shot-CT-Sinogram-Denoising) | Low-dose CT | 2025 |
| 38 | [Zero-shot learning for denoising and super-resolution in multifocal structured illumination microscopy](https://doi.org/10.1364/oe.572072) | Optics Express | N2N | ZSDN-MSIM | — | Structured illumination microscopy | 2025 |
| 37 | [Zero-shot learning enables instant denoising and super-resolution in optical fluorescence microscopy](https://doi.org/10.1038/s41467-024-48575-9) | Nature Communications | N2N | ZS-DeconvNet | [PyTorch (author)](https://github.com/TristaZeng/ZS-DeconvNet) | Fluorescence microscopy | 2024 |
| 39 | [DAS-N2N: machine learning distributed acoustic sensing (DAS) signal denoising without clean data](https://doi.org/10.1093/gji/ggad460) | Geophysical Journal International | N2N | DAS-N2N | [PyTorch (author)](https://doi.org/10.5281/zenodo.7825683) | Seismic DAS data | 2023 |

<a id="n2n-4"></a>

### 1.4 Pseudo-pairing · Downsampling and subsampling

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | [Zero-Shot Noise2Mean: Gap Minimization for Efficient Denoising from a Single Noisy Image](https://doi.org/10.1609/aaai.v39i5.32575) | AAAI | N2N | Noise2Mean | — | Natural images | 2025 |
| 41 | [Zero-shot image denoising with hollow pair sampling and noise-aware attention](https://doi.org/10.1016/j.patcog.2025.111779) | Pattern Recognition | N2N | Hollow Pair Sampling | — | Natural and infrared images | 2025 |
| 45 | [Fast single-image denoising through self-observation](https://doi.org/10.1117/1.jei.34.2.023066) | Journal of Electronic Imaging | N2N | Single-image self-observation | — | Natural images | 2025 |
| 42 | [ZS-ACL: Light-Weight Zero-Shot Image Denoising Using Alpha-Conditional Loss](https://doi.org/10.1109/ivcnz64857.2024.10794484) | IVCNZ | N2N | ZS-ACL | [PyTorch (author)](https://github.com/kshahmir49/ZS-ACL) | Natural images and images with real noise | 2024 |
| 14 | [Zero-Shot Noise2Noise: Efficient Image Denoising without any Data](https://doi.org/10.1109/cvpr52729.2023.01347) | CVPR | N2N | ZS-N2N | [PyTorch (author)](https://colab.research.google.com/drive/1i82nyizTdszyHkaHBuKPbWnTzao8HF9b) | Natural images, microscopy and camera images | 2023 |
| 44 | [Random Sub-Samples Generation for Self-Supervised Real Image Denoising](https://doi.org/10.1109/iccv51070.2023.01116) | ICCV | N2N | SDAP | [PyTorch (author)](https://github.com/p1y2z3/SDAP) | Real noisy sRGB images | 2023 |
| 43 | [A fast blind zero-shot denoiser](https://doi.org/10.1038/s42256-022-00547-8) | Nature Machine Intelligence | N2N | Noise2Fast | [PyTorch (author)](https://github.com/jason-lequyer/Noise2Fast) | Microscopy and natural images | 2022 |
| 46 | [Noise2SR: Learning to Denoise from Super-Resolved Single Noisy Fluorescence Image](https://doi.org/10.1007/978-3-031-16446-0_32) | Lecture Notes in Computer Science | N2N | Noise2SR | — | Fluorescence microscopy | 2022 |
| 15 | [Neighbor2Neighbor: Self-Supervised Denoising from Single Noisy Images](https://doi.org/10.1109/cvpr46437.2021.01454) | CVPR | N2N | Neighbor2Neighbor | [PyTorch (author)](https://github.com/TaoHuang2018/Neighbor2Neighbor) | Natural images | 2021 |

<a id="n2n-5"></a>

### 1.5 Pseudo-pairing · Recorruption and noise injection

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 48 | [Learning to Recorrupt: Noise Distribution Agnostic Self-Supervised Image Denoising](https://arxiv.org/abs/2603.25869) | arXiv | N2N | Learning to Recorrupt | [PyTorch (author)](https://github.com/bemc22/Learning2Recorrupt) | Heavy-tailed and correlated noise | 2026 |
| 52 | [FM2S: Towards Spatially-correlated Noise Modeling in Zero-shot Fluorescence Microscopy Image Denoising](https://doi.org/10.1007/s11633-025-1595-8) | Machine Intelligence Research | N2N | FM2S | [PyTorch (author)](https://github.com/Danielement321/FM2S) | Fluorescence microscopy | 2026 |
| 53 | [Optimal Low-Signal Image Denoising via Binomial-Split Self-Supervised Learning](https://doi.org/10.1364/microscopy.2026.mt2b.2) | Optica Biophotonics Congress 2026 | N2N | Binomial-Split | — | Photon-limited microscopy | 2026 |
| 49 | [Positive2Negative: Breaking the Information-Lossy Barrier in Self-Supervised Single Image Denoising](https://doi.org/10.1109/cvpr52734.2025.01670) | CVPR | N2N | Positive2Negative | — | Natural images | 2025 |
| 50 | [IDR: Self-Supervised Image Denoising via Iterative Data Refinement](https://doi.org/10.1109/cvpr52688.2022.00214) | CVPR | N2N | IDR | [PyTorch (author)](https://github.com/zhangyi-3/IDR) | Real noisy sRGB images | 2022 |
| 47 | [Noisy-as-Clean: Learning Self-Supervised Denoising From Corrupted Image](https://doi.org/10.1109/tip.2020.3026622) | IEEE Transactions on Image Processing | N2N | Noisy-As-Clean | [PyTorch (author)](https://github.com/csjunxu/Noisy-As-Clean) | Natural images and low-field MRI | 2020 |
| 51 | [GAN2GAN: Generative Noise Learning for Blind Denoising with Single Noisy Images](https://arxiv.org/abs/1905.10488) | arXiv | N2N | GAN2GAN | [PyTorch (author)](https://github.com/csm9493/GAN2GAN) | Natural images | 2019 |

<a id="n2n-6"></a>

### 1.6 Pseudo-pairing · Similarity and self-consistency

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 55 | [Zero-Shot Image Denoising via Adaptive Multi-Candidate Feature Alignment with Non-Local Self-Similarity](https://doi.org/10.1109/cpnn71220.2026.11706418) | CPNN | N2N | AMCFA | — | Natural images | 2026 |
| 56 | [A multi-scale dual-branch spatial attention network with dynamic training for zero-shot image denoising](https://doi.org/10.1117/12.3119861) | ICDIP | N2N | DMPB | — | Natural images | 2026 |
| 57 | [Zero-shot image denoising via hybrid prior-guided pseudo sample generation](https://openaccess.thecvf.com/content/CVPR2026/html/Zhao_Zero-Shot_Image_Denoising_via_Hybrid_Prior-Guided_Pseudo_Sample_Generation_CVPR_2026_paper.html) | CVPR | N2N | ZS-HPD | — | Natural images | 2026 |
| 54 | [Pixel2Pixel: A Pixelwise Approach for Zero-Shot Single Image Denoising](https://doi.org/10.1109/tpami.2025.3546870) | IEEE Transactions on Pattern Analysis and Machine Intelligence | N2N | Pixel2Pixel | — | Natural images | 2025 |
| 58 | [Median2Median: Zero-shot Suppression of Structured Noise in Images](https://arxiv.org/abs/2510.01666) | arXiv | N2N | Median2Median | — | Natural and medical images | 2025 |
| 62 | [Zero-Shot CFC: Fast Real-World Image Denoising based on Cross-Frequency Consistency](https://arxiv.org/abs/2510.12646) | arXiv | N2N | Zero-Shot CFC | — | Real noisy sRGB images | 2025 |
| 63 | [HL-Net: Zero-shot image denoising algorithm based on hybrid learning](https://doi.org/10.1145/3707292.3707354) | Proceedings of the 2024 3rd International Conference on Artificial Intelligence and Intelligent Information Processing | N2N | HL-Net | — | Natural images | 2024 |
| 59 | [Noise Suppression With Similarity-Based Self-Supervised Deep Learning](https://doi.org/10.1109/tmi.2022.3231428) | IEEE Transactions on Medical Imaging | N2N | Noise2Sim | [PyTorch (author)](https://github.com/niuchuangnn/noise2sim) | Low-dose CT | 2023 |
| 60 | [PatchCraft Self-Supervised Training for Correlated Image Denoising](https://doi.org/10.1109/cvpr52729.2023.00561) | CVPR | N2N | Patch-Craft | [PyTorch (author)](https://github.com/grishavak/pcst) | Correlated noise | 2023 |
| 61 | [CVF-SID: Cyclic multi-Variate Function for Self-Supervised Image Denoising by Disentangling Noise from Image](https://doi.org/10.1109/cvpr52688.2022.01706) | CVPR | N2N | CVF-SID | [PyTorch (author)](https://github.com/Reyhanehne/CVF-SID_PyTorch) | Real noisy sRGB images | 2022 |

<a id="n2v"></a>

## 2. N2V-style

Training hides one pixel or a group of positions and predicts the hidden values from the visible neighbourhood only. When the neighbourhood can predict the signal and the target noise has zero mean given the context, the noisy pixels can supply the training target.

<a id="n2v-1"></a>

### 2.1 Theory of the single-pixel blind spot

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 19 | [Probabilistic Noise2Void: Unsupervised Content-Aware Denoising](https://doi.org/10.3389/fcomp.2020.00005) | Frontiers in Computer Science | N2V | P-N2V | [PyTorch (author)](https://github.com/juglab/pn2v) | Microscopy | 2020 |
| 10 | [Noise2Void - Learning Denoising From Single Noisy Images](https://doi.org/10.1109/cvpr.2019.00223) | CVPR | N2V | Noise2Void | [PyTorch (author)](https://github.com/juglab/n2v) | Natural and biological images | 2019 |
| 18 | [Noise2Self: blind denoising by self-supervision](https://proceedings.mlr.press/v97/batson19a.html) | ICML | N2V | Noise2Self | [PyTorch (author)](https://github.com/czbiohub-sf/noise2self) | Natural images and microscopy | 2019 |

<a id="n2v-2"></a>

### 2.2 Relaxed constraints and visible blind spots

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 67 | [Blind2Grad: Blind detail-preserving denoising via zero-shot with gradient regularized loss](https://doi.org/10.3934/math.2025637) | AIMS Mathematics | N2V | Blind2Grad | — | Natural images | 2025 |
| 69 | [Blind2Sound: Self-Supervised Image Denoising Without Residual Noise](https://doi.org/10.1109/iccv51701.2025.01202) | ICCV | N2V | Blind2Sound | [PyTorch (author)](https://anonymous.4open.science/r/Blind2Sound-1F33/) | Real noisy sRGB images | 2025 |
| 71 | [Zero-Shot Blind-Spot Image Denoising via Cross-Scale Non-Local Pixel Refilling](https://doi.org/10.52202/085713-4261) | NeurIPS | N2V | Cross-scale non-local pixel refilling | — | Medical imaging | 2025 |
| 66 | [Self2Grad: Self-Supervised Detail-Preserving Denoising of Single Noisy Images](https://doi.org/10.36227/techrxiv.24046023) | TechRxiv | N2V | Self2Grad | — | Natural images | 2023 |
| 68 | [Blind2Unblind: Self-Supervised Image Denoising with Visible Blind Spots](https://doi.org/10.1109/cvpr52688.2022.00207) | CVPR | N2V | Blind2Unblind | [PyTorch (author)](https://github.com/demonsjin/Blind2Unblind) | Real noisy sRGB images | 2022 |
| 70 | [Domino Denoise: An Accurate Blind Zero-Shot Denoiser using Domino Tilings](https://arxiv.org/abs/2212.02439) | arXiv | N2V | Domino Denoise | — | Natural images and microscopy | 2022 |
| 65 | [FBI-Denoiser: Fast Blind Image Denoiser for Poisson-Gaussian Noise](https://doi.org/10.1109/cvpr46437.2021.00571) | CVPR | N2V | FBI-Denoiser | [PyTorch (author)](https://github.com/csm9493/FBI-Denoiser) | Poisson–Gaussian noise | 2021 |
| 64 | [Noise2Same: Optimizing A Self-Supervised Bound for Image Denoising](https://arxiv.org/abs/2010.11971) | arXiv | N2V | Noise2Same | [PyTorch (author)](https://github.com/divelab/Noise2Same) | Natural images | 2020 |

<a id="n2v-3"></a>

### 2.3 Decorrelating sampling

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 74 | [APR-RD: Complemental Two Steps for Self-Supervised Real Image Denoising](https://doi.org/10.1609/aaai.v39i4.32447) | AAAI | N2V | APR-RD | [PyTorch (author)](https://github.com/HYK2017/APRRD) | Real noisy sRGB images | 2025 |
| 72 | [MM-BSN: Self-Supervised Image Denoising for Real-World with Multi-Mask based on Blind-Spot Network](https://doi.org/10.1109/cvprw59228.2023.00441) | CVPRW | N2V | MM-BSN | [PyTorch (author)](https://github.com/dannie125/MM-BSN) | Real noisy sRGB images | 2023 |
| 73 | [LG-BPN: Local and Global Blind-Patch Network for Self-Supervised Real-World Denoising](https://doi.org/10.1109/cvpr52729.2023.01741) | CVPR | N2V | LG-BPN | [PyTorch (author)](https://github.com/Wang-XIaoDingdd/LGBPN) | Real noisy sRGB images | 2023 |
| 21 | [AP-BSN: Self-Supervised Denoising for Real-World Images via Asymmetric PD and Blind-Spot Network](https://doi.org/10.1109/cvpr52688.2022.01720) | CVPR | N2V | AP-BSN | [PyTorch (author)](https://github.com/wooseoklee4/AP-BSN) | Real noisy sRGB images | 2022 |

<a id="n2v-4"></a>

### 2.4 Mask shapes and attention

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 75 | [TM-BSN: Triangular-Masked Blind-Spot Network for Real-World Self-Supervised Image Denoising](https://arxiv.org/abs/2604.04484) | arXiv | N2V | TM-BSN | [PyTorch (author)](https://github.com/parkjun210/TM-BSN) | Real noisy sRGB images | 2026 |
| 81 | [A Highly Efficient Zero-Shot Image Denoiser](https://doi.org/10.1109/tbc.2026.3691583) | IEEE Transactions on Broadcasting | N2V | HEZID | — | Real noisy sRGB images | 2026 |
| 77 | [SwinIA: Self-Supervised Blind-Spot Image Denoising Without Convolutions](https://doi.org/10.1109/wacv61041.2025.00687) | WACV | N2V | SwinIA | — | Real noisy sRGB images | 2025 |
| 78 | [Rethinking Transformer-Based Blind-Spot Network for Self-Supervised Image Denoising](https://doi.org/10.1609/aaai.v39i5.32506) | AAAI | N2V | TBSN | [PyTorch (author)](https://github.com/nagejacob/TBSN) | Real noisy sRGB images | 2025 |
| 76 | [PUCA: Patch-Unshuffle and Channel Attention for Enhanced Self-Supervised Image Denoising](https://doi.org/10.52202/075280-0843) | NeurIPS | N2V | PUCA | [PyTorch (author)](https://github.com/HyemiEsme/PUCA) | Real noisy sRGB images | 2023 |
| 79 | [Spatially Adaptive Self-Supervised Learning for Real-World Image Denoising](https://doi.org/10.1109/cvpr52729.2023.00956) | CVPR | N2V | Spatially adaptive self-supervision | [PyTorch (author)](https://github.com/nagejacob/SpatiallyAdaptiveSSID) | Real noisy sRGB images | 2023 |
| 80 | [Self-Supervised Image Denoising for Real-World Images With Context-Aware Transformer](https://doi.org/10.1109/access.2023.3243829) | IEEE Access | N2V | Context-aware Transformer | — | Real noisy sRGB images | 2023 |

<a id="n2v-5"></a>

### 2.5 High-dimensional masking

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 84 | [Lightweight Zero-Shot DoLP Denoising via Adaptive Masking and Directional Convolution](https://doi.org/10.1109/icigp68997.2026.11619690) | ICIGP | N2V | Adaptive masking for degree of linear polarisation (DoLP) | — | Infrared polarimetric imaging | 2026 |
| 82 | [Zero-Shot Hyperspectral Image Denoising With Self-Completion with Patterned Masks](https://doi.org/10.1109/icip49359.2023.10222109) | ICIP | N2V | Patterned masks for hyperspectral images | — | Hyperspectral imaging | 2023 |
| 83 | [Zero-Shot Hyperspectral Image Denoising Using Self-Completion With 3D Random Patterned Masks](https://doi.org/10.1109/access.2023.3298447) | IEEE Access | N2V | 3D random masks for hyperspectral images | — | Hyperspectral imaging | 2023 |

<a id="n2v-6"></a>

### 2.6 Medical and geophysical applications

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 89 | [A Self-Supervised One-Shot Learning Approach for Seismic Noise Reduction](https://doi.org/10.3390/app14219721) | Applied Sciences | N2V | One-shot Noise2Self for seismic data | — | Seismic data | 2024 |
| 90 | [Unsupervised Coherent Noise Removal From Seismological Distributed Acoustic Sensing Data](https://doi.org/10.1029/2024jh000356) | Journal of Geophysical Research: Machine Learning and Computation | N2V | Coherent noise removal in DAS | — | DAS | 2024 |
| 92 | [Self-supervised learning for denoising of multidimensional MRI data](https://doi.org/10.1002/mrm.30197) | Magnetic Resonance in Medicine | N2V | Multidimensional MRI | [PyTorch (author)](https://github.com/B9Kang/Multidimensional-Self2Self-MD-S2S) | MRI | 2024 |
| 87 | [Live 4D-OCT denoising with self-supervised deep learning](https://doi.org/10.1038/s41598-023-32695-1) | Scientific Reports | N2V | 4D-OCT | — | OCT | 2023 |
| 88 | [SSN2V: unsupervised OCT denoising using speckle split](https://doi.org/10.1038/s41598-023-37324-5) | Scientific Reports | N2V | SSN2V | — | OCT | 2023 |
| 91 | [A self-supervised deep learning approach for blind denoising and waveform coherence enhancement in distributed acoustic sensing data](https://doi.org/10.1109/tnnls.2021.3132832) | IEEE Transactions on Neural Networks and Learning Systems | N2V | Blind DAS denoising | [PyTorch (author)](https://doi.org/10.6084/m9.figshare.14152277) | DAS | 2023 |
| 93 | [Blip up-down acquisition for spin- and gradient-echo imaging (BUDA-SAGE) with self-supervised denoising enables efficient T 2 , T 2 *, para- and dia-magnetic susceptibility mapping](https://doi.org/10.1002/mrm.29219) | Magnetic Resonance in Medicine | N2V | BUDA-SAGE | [PyTorch (author)](https://github.com/zhangzijing123/BUDA-SAGE) | MRI | 2022 |
| 85 | [Noise2Void: unsupervised denoising of PET images](https://doi.org/10.1088/1361-6560/ac30a0) | Physics in Medicine & Biology | N2V | N2V-PET | — | Brain PET | 2021 |

<a id="prior"></a>

## 3. Model-prior-assisted

A prior can come from the structure of an untrained network, from imaging physics, from a noise distribution, or from external data.

<a id="prior-1"></a>

### 3.1 Untrained networks and implicit representations

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 102 | [SinDiff-denoise: single image denoising based on contrastive diffusion model](https://doi.org/10.1016/j.neucom.2026.133847) | Neurocomputing | Prior | Single-image contrastive diffusion | — | Natural images | 2026 |
| 103 | [A zero-shot deep image prior framework for denoising and deconvolution in fluorescence microscopy](https://arxiv.org/abs/2606.28431) | arXiv | Prior | Deep image prior for microscopy | [PyTorch (author)](https://github.com/qxyzs/SDIP) | Fluorescence microscopy | 2026 |
| 100 | [DeCompress: denoising via neural compression](https://arxiv.org/abs/2503.22015) | arXiv | Prior | Denoising via neural compression | — | Natural images | 2025 |
| 101 | [Zero-shot denoising via neural compression: theoretical and algorithmic framework](https://proceedings.neurips.cc/paper_files/paper/2025/hash/df30b1caf39e0e1f5353011398335af4-Abstract-Conference.html) | NeurIPS | Prior | ZS-NCD | [PyTorch (author)](https://github.com/Computational-Imaging-RU/ZS-NCDenoiser) | Natural images and images with Poisson noise | 2025 |
| 99 | [Self-supervised image denoising using implicit deep denoiser prior](https://ojs.aaai.org/index.php/AAAI/article/download/25245/25017) | AAAI | Prior | IDDP | — | Natural images and images with real noise | 2023 |
| 7 | [Zero-shot Blind Image Denoising via Implicit Neural Representations](https://arxiv.org/abs/2204.02405) | arXiv | Prior | Blind denoising via implicit neural representations | — | Natural images and images with real noise | 2022 |
| 98 | [Learning multi-scale deep image prior for high-quality unsupervised image denoising](https://doi.org/10.1111/cgf.14680) | Computer Graphics Forum | Prior | Multiscale deep image prior | — | Natural images and images with real noise | 2022 |
| 96 | [Deep hyperspectral prior: single-image denoising, inpainting, super-resolution](https://doi.org/10.1109/iccvw.2019.00477) | ICCVW | Prior | Deep hyperspectral prior | [PyTorch (author)](https://github.com/acecreamu/deep-hs-prior) | Hyperspectral imaging | 2019 |
| 97 | [Zero-shot hyperspectral image denoising with separable image prior](https://openaccess.thecvf.com/content_ICCVW_2019/papers/MDALC/Imamura_Zero-Shot_Hyperspectral_Image_Denoising_With_Separable_Image_Prior_ICCVW_2019_paper.pdf) | ICCVW | Prior | Separable image prior | — | Hyperspectral imaging | 2019 |
| 11 | [Deep image prior](https://doi.org/10.1109/CVPR.2018.00984) | CVPR | Prior | Deep Image Prior | [PyTorch (author)](https://github.com/DmitryUlyanov/deep-image-prior) | Natural and medical images | 2018 |

<a id="prior-2"></a>

### 3.2 Structural regularisation and domain knowledge

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 106 | [An l1 plug-and-play approach for MPI using a zero shot denoiser with evaluation on the 3D Open MPI dataset](https://arxiv.org/abs/2401.00275) | arXiv | Prior | ℓ1-PnP MPI | — | MPI | 2024 |
| 107 | [Self-supervised deep unrolled reconstruction using regularization by denoising](https://doi.org/10.1109/tmi.2023.3332614) | IEEE Transactions on Medical Imaging | Prior | DURED-Net | — | MRI | 2024 |
| 108 | [Self-supervised medical image denoising based on WISTA-Net for human healthcare in metaverse](https://doi.org/10.1109/jbhi.2023.3278538) | IEEE Journal of Biomedical and Health Informatics | Prior | WISTA-Net | — | Medical images | 2024 |
| 105 | [Cooperated spectral low-rankness prior and deep spatial prior for HSI unsupervised denoising](https://doi.org/10.1109/tip.2022.3211471) | IEEE Transactions on Image Processing | Prior | SLRP-DSP | — | Hyperspectral imaging | 2022 |
| 26 | [Noise2Atom: unsupervised denoising for scanning transmission electron microscopy images](https://doi.org/10.1186/s42649-020-00041-8) | Applied Microscopy | Prior | Noise2Atom | [PyTorch (author)](https://github.com/fengwang/Noise2Atom) | STEM | 2020 |
| 104 | [Learning deep image priors for blind image denoising](https://openaccess.thecvf.com/content_CVPRW_2019/papers/NTIRE/Hou_Learning_Deep_Image_Priors_for_Blind_Image_Denoising_CVPRW_2019_paper.pdf) | CVPRW | Prior | Learning deep image priors | — | Natural images | 2019 |

<a id="prior-3"></a>

### 3.3 Statistical and risk priors

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 113 | [Linear and nonlinear generative models for 'zero-shot' image denoising in the limit of few photons](https://doi.org/10.1007/s10851-025-01244-y) | Journal of Mathematical Imaging and Vision | Prior | Generative models for photon-limited imaging | — | Photon-limited images | 2025 |
| 112 | [Adapting low-dose CT denoisers for texture preservation using zero-shot local noise-level matching](https://doi.org/10.1002/mp.17015) | Medical Physics | Prior | LANCH | — | Low-dose CT | 2024 |
| 110 | [Score priors guided deep variational inference for unsupervised real-world single image denoising](https://doi.org/10.1109/iccv51070.2023.01189) | ICCV | Prior | ScoreDVI | — | Real noisy sRGB images | 2023 |
| 111 | [Self-supervised MRI denoising: leveraging Stein's unbiased risk estimator and spatially resolved noise maps](https://doi.org/10.1038/s41598-023-49023-2) | Scientific Reports | Prior | SURE with spatial noise maps | — | MRI | 2023 |
| 22 | [Noise2Score: Tweedie's Approach to Self-Supervised Image Denoising without Clean Images](https://arxiv.org/abs/2106.07009) | arXiv | Prior | Noise2Score | — | Natural images | 2021 |
| 109 | [Noise distribution adaptive self-supervised image denoising using Tweedie distribution and score matching](https://arxiv.org/abs/2112.03696) | arXiv | Prior | Adaptive Tweedie denoising | — | Natural images and images with real noise | 2021 |

<a id="prior-4"></a>

### 3.4 Pretrained priors for natural images and general restoration

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 115 | [Real2Real: invariant style alignment for unsupervised one-shot real noisy image denoising](https://doi.org/10.1016/j.inffus.2026.104410) | Information Fusion | Prior | Real2Real | — | Real noisy sRGB images | 2026 |
| 116 | [Self-supervised dynamic heterogeneous degradation modeling for unified zero-shot image restoration](https://openaccess.thecvf.com/content/CVPR2026/papers/Hu_Self-supervised_Dynamic_Heterogeneous_Degradation_Modeling_for_Unified_Zero-Shot_Image_Restoration_CVPR_2026_paper.pdf) | CVPR | Prior | UP-ZeroIR | — | General image degradations | 2026 |
| 8 | [Masked Pre-training Enables Universal Zero-shot Denoiser](https://doi.org/10.52202/079017-1023) | NeurIPS | Prior | MPI | [PyTorch (author)](https://github.com/krennic999/MPI) | Natural images, images with real noise and medical images | 2024 |
| 23 | [Zero-shot Denoising for Real-world Images](https://doi.org/10.1145/3703935.3703983) | Proceedings of the 2024 7th International Conference on Artificial Intelligence and Pattern Recognition | Prior | ZeD | — | Real noisy sRGB images | 2024 |
| 114 | [Provably robust score-based diffusion posterior sampling for plug-and-play image reconstruction](https://arxiv.org/abs/2403.17042) | arXiv | Prior | DPnP | [PyTorch (author)](https://github.com/x1xu/diffusion-plug-and-play) | Linear and nonlinear inverse problems | 2024 |
| 24 | [Denoising Diffusion Restoration Models](https://doi.org/10.52202/068431-1714) | NeurIPS | Prior | DDRM | [PyTorch (author)](https://github.com/bahjat-kawar/ddrm) | Natural images and general linear inverse problems | 2022 |
| 25 | [Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model](https://arxiv.org/abs/2212.00490) | arXiv | Prior | DDNM | [PyTorch (author)](https://github.com/wyhuai/DDNM) | Natural images and general linear inverse problems | 2022 |

<a id="prior-5"></a>

### 3.5 Pretrained priors for medical and scientific imaging

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 121 | [Diffusion prior-based zero-shot denoising for real-world fluorescence microscopy images via encoder-decoder guided sampling](https://doi.org/10.1364/boe.578464) | Biomedical Optics Express | Prior | ED-Diff | — | Fluorescence microscopy | 2026 |
| 117 | [Diffusion probabilistic priors for zero-shot low-dose CT image denoising](https://doi.org/10.1002/mp.17431) | Medical Physics | Prior | Diffusion probabilistic prior | — | Low-dose CT | 2025 |
| 118 | [FocalDiff: zero-shot ultra-low-dose CT denoising via focal diffusion models](https://doi.org/10.1016/j.measurement.2025.117510) | Measurement | Prior | FocalDiff | — | Ultra-low-dose CT | 2025 |
| 119 | [Zero-shot low-dose CT denoising across variable schemes via strip-scanning diffusion models](https://doi.org/10.1016/j.neucom.2025.129828) | Neurocomputing | Prior | SSDiff | — | Low-dose CT | 2025 |
| 120 | [Zero-shot low-dose CT image denoising via patch-based content-guided diffusion models](https://doi.org/10.1109/tim.2025.3547474) | IEEE Transactions on Instrumentation and Measurement | Prior | PCDiff | — | Low-dose CT | 2025 |
| 122 | [Zero-shot denoising for fluorescence lifetime imaging microscopy with intensity-guided learning](https://arxiv.org/abs/2503.13779) | arXiv | Prior | Intensity-guided FLIM denoising | — | FLIM | 2025 |

<a id="apps"></a>

## 4. Applications

Each row lists a modality or task. Read across the three method families to compare approaches. A dash indicates that this index lists no paper for that combination.

<a id="apps-natural"></a>

### 4.1 Natural images

Many single-image methods assume approximately independent noise. The real-camera studies below also address noise introduced by the imaging pipeline.

| Modality or task | N2N-style | N2V-style | Model-prior-assisted |
| --- | --- | --- | --- |
| Synthetic noise | [ZS-N2N (14)](https://doi.org/10.1109/cvpr52729.2023.01347)<br>[Neighbor2Neighbor (15)](https://doi.org/10.1109/cvpr46437.2021.01454)<br>[Positive2Negative (49)](https://doi.org/10.1109/cvpr52734.2025.01670) | [Noise2Void (10)](https://doi.org/10.1109/cvpr.2019.00223)<br>[Noise2Self (18)](https://proceedings.mlr.press/v97/batson19a.html) | [Deep Image Prior (11)](https://doi.org/10.1109/CVPR.2018.00984) |
| Real camera images | [CVF-SID (61)](https://doi.org/10.1109/cvpr52688.2022.01706)<br>[SDAP (44)](https://doi.org/10.1109/iccv51070.2023.01116) | [AP-BSN (21)](https://doi.org/10.1109/cvpr52688.2022.01720)<br>[LG-BPN (73)](https://doi.org/10.1109/cvpr52729.2023.01741)<br>[Blind2Unblind (68)](https://doi.org/10.1109/cvpr52688.2022.00207) | [ScoreDVI (110)](https://doi.org/10.1109/iccv51070.2023.01189)<br>[Real2Real (115)](https://doi.org/10.1016/j.inffus.2026.104410) |
| Industrial vision and rendering | [Noise2Noise (9)](https://proceedings.mlr.press/v80/lehtinen18a.html) | — | [ZeD (23)](https://doi.org/10.1145/3703935.3703983) |

<a id="apps-medical"></a>

### 4.2 Medical imaging

Clinical studies can draw on raw measurements, repeated acquisitions or normal-dose images from the same domain.

| Modality or task | N2N-style | N2V-style | Model-prior-assisted |
| --- | --- | --- | --- |
| X-ray CT | [Sinogram Flicking (35)](https://arxiv.org/abs/2504.07927)<br>[Noise2Sim (59)](https://doi.org/10.1109/tmi.2022.3231428)<br>[ZS4D (17)](https://doi.org/10.1109/trpms.2025.3593080) | [Projection-domain self-supervision (86)](https://doi.org/10.1109/embc46164.2021.9629859) | [PCDiff (120)](https://doi.org/10.1109/tim.2025.3547474)<br>[FocalDiff (118)](https://doi.org/10.1016/j.measurement.2025.117510) |
| MRI | [Rep2Rep (28)](https://doi.org/10.1002/mrm.70155)<br>[SDnDTI (29)](https://doi.org/10.1016/j.neuroimage.2022.119033) | [Blind-spot denoising for multidimensional MRI (92)](https://doi.org/10.1002/mrm.30197)<br>[BUDA-SAGE (93)](https://doi.org/10.1002/mrm.29219) | [SURE with spatial noise maps (111)](https://doi.org/10.1038/s41598-023-49023-2)<br>[DURED-Net (107)](https://doi.org/10.1109/tmi.2023.3332614) |
| Nuclear medicine and ultrasound | [Self-supervised PET denoising (27)](https://doi.org/10.1007/s13139-020-00667-2)<br>[Whole-body bone scintigraphy (30)](https://doi.org/10.1088/1361-6560/ad7e79)<br>[Ultrasound RF denoising (31)](https://doi.org/10.1117/12.2650041)<br>[Physics-aware ultrasound denoising (36)](https://doi.org/10.2139/ssrn.7304376) | [N2V-PET (85)](https://doi.org/10.1088/1361-6560/ac30a0) | — |
| Optical coherence tomography and mammography | — | [4D-OCT (87)](https://doi.org/10.1038/s41598-023-32695-1)<br>[SSN2V (88)](https://doi.org/10.1038/s41598-023-37324-5)<br>[Evaluation of Noise2Void in mammography (94)](https://doi.org/10.1038/s41598-025-19499-1) | — |
| Cross-modality medical image reconstruction | — | [Cross-scale non-local pixel refilling (71)](https://doi.org/10.52202/085713-4261) | [WISTA-Net (108)](https://doi.org/10.1109/jbhi.2023.3278538) |

<a id="apps-scientific"></a>

### 4.3 Scientific imaging

Physical and biological measurements often provide only one acquisition, sometimes with correlated noise.

| Modality or task | N2N-style | N2V-style | Model-prior-assisted |
| --- | --- | --- | --- |
| Optical microscopy | [ZS-DeconvNet (37)](https://doi.org/10.1038/s41467-024-48575-9)<br>[Light-field denoising (33)](https://doi.org/10.1038/s41467-025-66654-3)<br>[ZSDN-MSIM (38)](https://doi.org/10.1364/oe.572072)<br>[Noise2SR (46)](https://doi.org/10.1007/978-3-031-16446-0_32)<br>[FM2S (52)](https://doi.org/10.1007/s11633-025-1595-8)<br>[Binomial-Split (53)](https://doi.org/10.1364/microscopy.2026.mt2b.2) | [P-N2V (19)](https://doi.org/10.3389/fcomp.2020.00005) | [ED-Diff (121)](https://doi.org/10.1364/boe.578464)<br>[Intensity-guided FLIM denoising (122)](https://arxiv.org/abs/2503.13779)<br>[Deep image prior for microscopy (103)](https://arxiv.org/abs/2606.28431) |
| Electron microscopy (STEM) | — | — | [Noise2Atom (26)](https://doi.org/10.1186/s42649-020-00041-8) |
| Remote sensing and hyperspectral imaging | [Guided feature fusion (34)](https://doi.org/10.1109/tgrs.2025.3591508) | [Patterned masks for hyperspectral images (82)](https://doi.org/10.1109/icip49359.2023.10222109)<br>[3D random masks (83)](https://doi.org/10.1109/access.2023.3298447)<br>[Adaptive masking for degree of linear polarisation (DoLP) (84)](https://doi.org/10.1109/icigp68997.2026.11619690) | [Deep hyperspectral prior (96)](https://doi.org/10.1109/iccvw.2019.00477)<br>[Separable image prior (97)](https://openaccess.thecvf.com/content_ICCVW_2019/papers/MDALC/Imamura_Zero-Shot_Hyperspectral_Image_Denoising_With_Separable_Image_Prior_ICCVW_2019_paper.pdf)<br>[SLRP-DSP (105)](https://doi.org/10.1109/tip.2022.3211471) |
| Geophysics (seismology and DAS) | [DAS-N2N (39)](https://doi.org/10.1093/gji/ggad460) | [Coherent noise removal (90)](https://doi.org/10.1029/2024jh000356)<br>[Blind denoising and waveform enhancement (91)](https://doi.org/10.1109/tnnls.2021.3132832)<br>[One-shot Noise2Self for seismic data (89)](https://doi.org/10.3390/app14219721) | — |
| Particle and nuclear imaging (MPI and gamma-ray spectrometry) | — | [Self2Self for gamma-ray spectrometry (95)](https://doi.org/10.1016/j.apradiso.2026.112468) | [ℓ1-PnP MPI (106)](https://arxiv.org/abs/2401.00275) |

<a id="apps-other"></a>

### 4.4 Other imaging applications

| Modality or task | N2N-style | N2V-style | Model-prior-assisted |
| --- | --- | --- | --- |
| Restoration of degraded images | — | — | [DDRM (24)](https://doi.org/10.52202/068431-1714)<br>[DDNM (25)](https://arxiv.org/abs/2212.00490)<br>[UP-ZeroIR (116)](https://openaccess.thecvf.com/content/CVPR2026/papers/Hu_Self-supervised_Dynamic_Heterogeneous_Degradation_Modeling_for_Unified_Zero-Shot_Image_Restoration_CVPR_2026_paper.pdf)<br>[DPnP (114)](https://arxiv.org/abs/2403.17042) |
| Noise types (correlated, heavy-tailed and Poisson–Gaussian) | [Learning to Recorrupt (48)](https://arxiv.org/abs/2603.25869)<br>[Patch-Craft (60)](https://doi.org/10.1109/cvpr52729.2023.00561) | [FBI-Denoiser (65)](https://doi.org/10.1109/cvpr46437.2021.00571) | — |

<a id="surveys"></a>

## 5. Related Surveys

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | [Unleashing the Power of Self-Supervised Image Denoising: A Comprehensive Review](https://doi.org/10.2139/ssrn.5376372) | SSRN | Survey | Survey of self-supervised denoising | — | Image denoising | 2025 |
| 13 | [A contemporary survey on image reconstruction with unsupervised deep learning: from denoising to generation](https://doi.org/10.1007/s44267-025-00092-z) | Visual Intelligence | Survey | Survey of unsupervised reconstruction | — | Denoising and image reconstruction | 2025 |

<a id="other"></a>

## 6. Other Works

<a id="baselines"></a>

### 6.1 Classical methods and supervised baselines

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering](https://doi.org/10.1109/tip.2007.901238) | IEEE Transactions on Image Processing | Classical method | BM3D | [PyTorch (author)](https://webpages.tuni.fi/foi/GCF-BM3D/) | Natural images | 2007 |
| 3 | [FFDNet: Toward a Fast and Flexible Solution for CNN-Based Image Denoising](https://doi.org/10.1109/tip.2018.2839891) | IEEE Transactions on Image Processing | Supervised training / background | FFDNet | [PyTorch (author)](https://github.com/cszn/FFDNet) | Image denoising | 2018 |
| 6 | [Content-aware image restoration: pushing the limits of fluorescence microscopy](https://doi.org/10.1038/s41592-018-0216-7) | Nature Methods | Supervised training / background | CARE | [PyTorch (author)](https://github.com/CSBDeep/CSBDeep) | Fluorescence microscopy | 2018 |
| 2 | [Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising](https://doi.org/10.1109/tip.2017.2662206) | IEEE Transactions on Image Processing | Supervised training / background | DnCNN | [PyTorch (author)](https://github.com/cszn/DnCNN) | Image denoising | 2017 |
| 4 | [MemNet: A Persistent Memory Network for Image Restoration](https://doi.org/10.1109/iccv.2017.486) | ICCV | Supervised training / background | MemNet | [PyTorch (author)](https://github.com/tyshiwo/MemNet) | Image restoration | 2017 |
| 5 | [Image restoration using very deep convolutional encoder-decoder networks with symmetric skip connections](https://papers.nips.cc/paper_files/paper/2016/hash/0ed9422357395a0d4879191c66f4faa2-Abstract.html) | NeurIPS | Supervised training / background | Encoder–decoder with skip connections | — | Image restoration | 2016 |
| 124 | [Image Denoising: Can Plain Neural Networks Compete with BM3D?](https://ieeexplore.ieee.org/abstract/document/6247952) | CVPR | Supervised training / background | Multilayer perceptron | [PyTorch (author)](http://people.tuebingen.mpg.de/burger/neural_denoising/) | Image denoising | 2012 |
| 123 | [Extracting and Composing Robust Features with Denoising Autoencoders](https://doi.org/10.1145/1390156.1390294) | ICML | Supervised training / background | Denoising autoencoder | — | Representation learning | 2008 |

<a id="more"></a>

### 6.2 Further works discussed in the text

| No. | Title | Venue | Type | Algorithm Name | Code | Application | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 17 | [ZS4D: Zero-Shot Self-Similarity-Steered Denoiser for Volumetric Photon-Counting CT](https://doi.org/10.1109/trpms.2025.3593080) | IEEE Transactions on Radiation and Plasma Medical Sciences | N2N | ZS4D | — | Photon-counting CT | 2026 |
| 16 | [Recorrupted-to-Recorrupted: Unsupervised Deep Learning for Image Denoising](https://doi.org/10.1109/cvpr46437.2021.00208) | CVPR | N2N | R2R | — | Image denoising | 2021 |
| 9 | [Noise2Noise: learning image restoration without clean data](https://proceedings.mlr.press/v80/lehtinen18a.html) | ICML | N2N | Noise2Noise | [PyTorch (author)](https://github.com/NVlabs/noise2noise) | Photography, rendering and MRI | 2018 |
| 95 | [Application of Self2Self self-supervised denoising framework to airborne gamma-ray spectrometry data](https://doi.org/10.1016/j.apradiso.2026.112468) | Applied Radiation and Isotopes | N2V | Application of Self2Self | — | Airborne gamma-ray spectrometry | 2026 |
| 94 | [Assessment of an unsupervised denoising approach based on Noise2Void in digital mammography](https://doi.org/10.1038/s41598-025-19499-1) | Scientific Reports | N2V | Evaluation of Noise2Void | — | Digital mammography | 2025 |
| 86 | [Self-supervised Projection Denoising for Low-Dose Cone-Beam CT](https://doi.org/10.1109/embc46164.2021.9629859) | EMBC | N2V | Self-supervised projection-domain denoising | — | Cone-beam CT | 2021 |
| 20 | [Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image](https://doi.org/10.1109/cvpr42600.2020.00196) | CVPR | N2V | Self2Self | [PyTorch (author)](https://github.com/scut-mingqinchen/self2self) | Single-image denoising | 2020 |

<a id="outlook"></a>

### 6.3 Outlook

- **Correlated noise.** When the spatial correlation range of the noise is unknown, how should the pairing distance or mask size be chosen while preserving fine structure?
- **Prior–observation consistency.** How should early stopping, regularisation strength and diffusion steps be tuned, and how can generated details that lack observational support be identified?
- **Evaluation and deployment.** Without clean references, how should blind metrics and downstream-task evaluation be combined, and how should cross-device behaviour be compared under the same compute budget?

<a id="acknowledgements"></a>

## Acknowledgements

Thanks to the authors of the papers cited in the survey, and to the teams who released code so that methods can be reproduced and compared.

<a id="citation"></a>

## Citation

When citing a specific algorithm or experimental result, look up the original paper by the number in the tables.
