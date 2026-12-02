# awesome-zero-shot-denoising

![文献数](https://img.shields.io/badge/papers-124-blue) ![方法类别数](https://img.shields.io/badge/method_families-3-green)

零样本去噪综述的配套文献索引。可以按监督信息来源浏览方法，也可以从具体成像场景反查论文。

## Table of Contents

- [0. Overview](#overview)
- [1. N2N-style](#n2n)
  - [1.1 直接配对 · 时间重复采集](#n2n-1)
  - [1.2 直接配对 · 空间冗余](#n2n-2)
  - [1.3 直接配对 · 成像物理引导](#n2n-3)
  - [1.4 伪配对 · 下采样与子采样](#n2n-4)
  - [1.5 伪配对 · 重污染与噪声注入](#n2n-5)
  - [1.6 伪配对 · 相似性与自一致性](#n2n-6)
- [2. N2V-style](#n2v)
  - [2.1 单像素盲点的理论基础](#n2v-1)
  - [2.2 松弛约束与可见盲点](#n2v-2)
  - [2.3 去相关采样](#n2v-3)
  - [2.4 掩码形状与注意力](#n2v-4)
  - [2.5 高维掩码](#n2v-5)
  - [2.6 医学成像与地球物理应用](#n2v-6)
- [3. Model-prior-assisted](#prior)
  - [3.1 未训练网络与隐式表示](#prior-1)
  - [3.2 结构正则与领域知识](#prior-2)
  - [3.3 统计与风险先验](#prior-3)
  - [3.4 预训练先验在自然图像与通用复原中的应用](#prior-4)
  - [3.5 预训练先验在医学与科学成像中的应用](#prior-5)
- [4. Applications · 按应用查找](#apps)
- [5. Related Surveys · 相关综述](#surveys)
- [6. Other Works · 基础与补充文献](#other)
  - [6.1 经典方法与监督基线](#baselines)
  - [6.2 正文讨论的其他代表工作](#more)
  - [6.3 研究展望](#outlook)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

<a id="overview"></a>

## 0. Overview

本文用一个问题组织零样本去噪文献：**训练时没有成对的含噪图像与干净参考，模型从哪里得到监督信息？** 在本文的范围内，可以使用一张含噪图、多次观测、已知成像模型或外部预训练模型。各方法的数据要求列在所属类别下。

| 类别 | 监督或约束从哪里来 | 代表方法 | 原文章节与条目数 |
| --- | --- | --- | --- |
| [N2N-style](#n2n) | 用第二次观测或从原观测构造的样本作为预测目标 | Noise2Noise、Neighbor2Neighbor | 第 3 章 · 39 项 |
| [N2V-style](#n2v) | 隐藏目标位置，用可见上下文预测被隐藏的观测值 | Noise2Void、Noise2Self | 第 4 章 · 33 项 |
| [Model-prior-assisted](#prior) | 用网络结构、噪声统计或预训练分布约束与观测相符的解 | Deep Image Prior、Noise2Score、DDRM | 第 5 章 · 35 项 |

表中 **No.** 对应综述文末的参考文献编号。每个子类内按年份降序排列。论文标题链接至 DOI、预印本或会议页面。

代码栏只收录**论文本身给出地址**的实现：`GitHub` 表示论文给的地址就是 GitHub 仓库；`code` 表示论文给的是非 GitHub 地址（作者项目页或软件页、notebook、Zenodo/Figshare 归档、补充材料）。标「—」表示论文未给出代码地址（作者仓库即使存在也不收录）。

**Type Explanation**

| Type | N2N | N2V | Prior | N2C |
| --- | --- | --- | --- | --- |
| 含义 | 观测配对或伪配对 | 盲点或上下文预测 | 模型先验辅助 | 以干净参考训练的监督基线 |

<a id="n2n-1"></a>

## 1. N2N-style 

Noise2Noise 用同一场景的一次含噪观测预测另一次。在平方损失下，若目标观测在给定输入时的条件均值等于干净信号相应的条件均值，两种训练目标具有相同的总体风险最优预测。使用相邻切片或子图配对时，还需检查运动、纹理或波段差异是否改变了目标内容。


<a id="n2n-1"></a>

### 1.1 直接配对 · 时间重复采集

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 28 | [Self-Supervised Noise Adaptive MRI Denoising via Repetition to Repetition (Rep2Rep) Learning](https://doi.org/10.1002/mrm.70155) | Magnetic Resonance in Medicine | N2N | Rep2Rep | — | 低场 MRI | 2026 |
| 30 | [Enhancing bone scan image quality: an improved self-supervised denoising approach](https://doi.org/10.1088/1361-6560/ad7e79) | Physics in Medicine & Biology | N2N | 骨扫描自监督去噪 | — | 全身骨扫描 | 2024 |
| 31 | [Deep ultrasound denoising without clean data](https://doi.org/10.1117/12.2650041) | Medical Imaging 2023: Ultrasonic Imaging and Tomography | N2N | 超声射频去噪 | — | 超声 RF | 2023 |
| 29 | [SDnDTI: Self-supervised deep learning-based denoising for diffusion tensor MRI](https://doi.org/10.1016/j.neuroimage.2022.119033) | NeuroImage | N2N | SDnDTI | [GitHub](https://github.com/qiyuantian/SDnDTI) | 扩散张量 MRI | 2022 |
| 27 | [Self-supervised PET denoising](https://doi.org/10.1007/s13139-020-00667-2) | Nuclear Medicine and Molecular Imaging | N2N | PET 自监督去噪 | — | 脑 PET | 2020 |

<a id="n2n-2"></a>

### 1.2 直接配对 · 空间冗余

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | [Leveraging spatial-angular redundancy for self-supervised denoising of 3D fluorescence imaging without temporal dependency](https://doi.org/10.1038/s41467-025-66654-3) | Nature Communications | N2N | 光场去噪 | [GitHub](https://github.com/LF-denoising/LF-denoising) | 3D 荧光 | 2025 |
| 34 | [Guided Feature Fusion: Zero-Shot Framework for Hyperspectral Image Denoising](https://doi.org/10.1109/tgrs.2025.3591508) | IEEE Transactions on Geoscience and Remote Sensing | N2N | 高光谱引导融合 | — | 高光谱 | 2025 |
| 32 | [Self-supervised denoising of Nyquist-sampled volumetric images via deep learning](https://doi.org/10.1117/1.jmi.10.2.024005) | Journal of Medical Imaging | N2N | noise2Nyquist | [GitHub](https://github.com/mbapplegate/noise2Nyquist) | 共聚焦、CT | 2023 |

<a id="n2n-3"></a>

### 1.3 直接配对 · 成像物理引导

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 36 | [Lightweight Physics-Aware Zero-Shot UltrasoundPlane-Wave Denoising](https://doi.org/10.2139/ssrn.7304376) | SSRN | N2N | 物理感知超声去噪 | — | 超声平面波 | 2026 |
| 35 | [Zero-Shot Low-dose CT Denoising via Sinogram Flicking](https://arxiv.org/abs/2504.07927) | arXiv | N2N | Sinogram Flicking | [GitHub](https://github.com/shiyongyi/Physics-Aware-Zero-Shot-CT-Sinogram-Denoising) | 低剂量 CT | 2025 |
| 38 | [Zero-shot learning for denoising and super-resolution in multifocal structured illumination microscopy](https://doi.org/10.1364/oe.572072) | Optics Express | N2N | ZSDN-MSIM | — | 结构光显微 | 2025 |
| 37 | [Zero-shot learning enables instant denoising and super-resolution in optical fluorescence microscopy](https://doi.org/10.1038/s41467-024-48575-9) | Nature Communications | N2N | ZS-DeconvNet | [GitHub](https://github.com/TristaZeng/ZS-DeconvNet) | 荧光显微 | 2024 |
| 39 | [DAS-N2N: machine learning distributed acoustic sensing (DAS) signal denoising without clean data](https://doi.org/10.1093/gji/ggad460) | Geophysical Journal International | N2N | DAS-N2N | [code](https://doi.org/10.5281/zenodo.7825683) | DAS 地震 | 2023 |

<a id="n2n-4"></a>

### 1.4 伪配对 · 下采样与子采样

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | [Zero-Shot Noise2Mean: Gap Minimization for Efficient Denoising from a Single Noisy Image](https://doi.org/10.1609/aaai.v39i5.32575) | AAAI | N2N | Noise2Mean | — | 自然图像 | 2025 |
| 41 | [Zero-shot image denoising with hollow pair sampling and noise-aware attention](https://doi.org/10.1016/j.patcog.2025.111779) | Pattern Recognition | N2N | Hollow Pair Sampling | — | 自然、红外 | 2025 |
| 45 | [Fast single-image denoising through self-observation](https://doi.org/10.1117/1.jei.34.2.023066) | Journal of Electronic Imaging | N2N | 单图自观察 | — | 自然图像 | 2025 |
| 42 | [ZS-ACL: Light-Weight Zero-Shot Image Denoising Using Alpha-Conditional Loss](https://doi.org/10.1109/ivcnz64857.2024.10794484) | IVCNZ | N2N | ZS-ACL | [GitHub](https://github.com/kshahmir49/ZS-ACL) | 自然、真实噪声 | 2024 |
| 14 | [Zero-Shot Noise2Noise: Efficient Image Denoising without any Data](https://doi.org/10.1109/cvpr52729.2023.01347) | CVPR | N2N | ZS-N2N | [code](https://colab.research.google.com/drive/1i82nyizTdszyHkaHBuKPbWnTzao8HF9b) | 自然、显微、相机 | 2023 |
| 44 | [Random Sub-Samples Generation for Self-Supervised Real Image Denoising](https://doi.org/10.1109/iccv51070.2023.01116) | ICCV | N2N | SDAP | [GitHub](https://github.com/p1y2z3/SDAP) | 真实 sRGB | 2023 |
| 43 | [A fast blind zero-shot denoiser](https://doi.org/10.1038/s42256-022-00547-8) | Nature Machine Intelligence | N2N | Noise2Fast | [GitHub](https://github.com/jason-lequyer/Noise2Fast) | 显微、自然 | 2022 |
| 46 | [Noise2SR: Learning to Denoise from Super-Resolved Single Noisy Fluorescence Image](https://doi.org/10.1007/978-3-031-16446-0_32) | Lecture Notes in Computer Science | N2N | Noise2SR | — | 荧光显微 | 2022 |
| 15 | [Neighbor2Neighbor: Self-Supervised Denoising from Single Noisy Images](https://doi.org/10.1109/cvpr46437.2021.01454) | CVPR | N2N | Neighbor2Neighbor | [GitHub](https://github.com/TaoHuang2018/Neighbor2Neighbor) | 自然图像 | 2021 |

<a id="n2n-5"></a>

### 1.5 伪配对 · 重污染与噪声注入

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 48 | [Learning to Recorrupt: Noise Distribution Agnostic Self-Supervised Image Denoising](https://arxiv.org/abs/2603.25869) | arXiv | N2N | Learning to Recorrupt | [GitHub](https://github.com/bemc22/Learning2Recorrupt) | 重尾、相关噪声 | 2026 |
| 52 | [FM2S: Towards Spatially-correlated Noise Modeling in Zero-shot Fluorescence Microscopy Image Denoising](https://doi.org/10.1007/s11633-025-1595-8) | Machine Intelligence Research | N2N | FM2S | [GitHub](https://github.com/Danielement321/FM2S) | 荧光显微 | 2026 |
| 53 | [Optimal Low-Signal Image Denoising via Binomial-Split Self-Supervised Learning](https://doi.org/10.1364/microscopy.2026.mt2b.2) | Optica Biophotonics Congress 2026 | N2N | Binomial-Split | — | 低光子显微 | 2026 |
| 49 | [Positive2Negative: Breaking the Information-Lossy Barrier in Self-Supervised Single Image Denoising](https://doi.org/10.1109/cvpr52734.2025.01670) | CVPR | N2N | Positive2Negative | — | 自然图像 | 2025 |
| 50 | [IDR: Self-Supervised Image Denoising via Iterative Data Refinement](https://doi.org/10.1109/cvpr52688.2022.00214) | CVPR | N2N | IDR | [GitHub](https://github.com/zhangyi-3/IDR) | 真实 sRGB | 2022 |
| 47 | [Noisy-as-Clean: Learning Self-Supervised Denoising From Corrupted Image](https://doi.org/10.1109/tip.2020.3026622) | IEEE Transactions on Image Processing | N2N | Noisy-As-Clean | [GitHub](https://github.com/csjunxu/Noisy-As-Clean) | 自然、低场 MRI | 2020 |
| 51 | [GAN2GAN: Generative Noise Learning for Blind Denoising with Single Noisy Images](https://arxiv.org/abs/1905.10488) | arXiv | N2N | GAN2GAN | [GitHub](https://github.com/csm9493/GAN2GAN) | 自然图像 | 2019 |

<a id="n2n-6"></a>

### 1.6 伪配对 · 相似性与自一致性

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 55 | [Zero-Shot Image Denoising via Adaptive Multi-Candidate Feature Alignment with Non-Local Self-Similarity](https://doi.org/10.1109/cpnn71220.2026.11706418) | CPNN | N2N | AMCFA | — | 自然图像 | 2026 |
| 56 | [A multi-scale dual-branch spatial attention network with dynamic training for zero-shot image denoising](https://doi.org/10.1117/12.3119861) | ICDIP | N2N | DMPB | — | 自然图像 | 2026 |
| 57 | [Zero-shot image denoising via hybrid prior-guided pseudo sample generation](https://openaccess.thecvf.com/content/CVPR2026/html/Zhao_Zero-Shot_Image_Denoising_via_Hybrid_Prior-Guided_Pseudo_Sample_Generation_CVPR_2026_paper.html) | CVPR | N2N | ZS-HPD | — | 自然图像 | 2026 |
| 54 | [Pixel2Pixel: A Pixelwise Approach for Zero-Shot Single Image Denoising](https://doi.org/10.1109/tpami.2025.3546870) | IEEE Transactions on Pattern Analysis and Machine Intelligence | N2N | Pixel2Pixel | — | 自然图像 | 2025 |
| 58 | [Median2Median: Zero-shot Suppression of Structured Noise in Images](https://arxiv.org/abs/2510.01666) | arXiv | N2N | Median2Median | — | 自然、医学 | 2025 |
| 62 | [Zero-Shot CFC: Fast Real-World Image Denoising based on Cross-Frequency Consistency](https://arxiv.org/abs/2510.12646) | arXiv | N2N | Zero-Shot CFC | — | 真实 sRGB | 2025 |
| 63 | [HL-Net: Zero-shot image denoising algorithm based on hybrid learning](https://doi.org/10.1145/3707292.3707354) | Proceedings of the 2024 3rd International Conference on Artificial Intelligence and Intelligent Information Processing | N2N | HL-Net | — | 自然图像 | 2024 |
| 59 | [Noise Suppression With Similarity-Based Self-Supervised Deep Learning](https://doi.org/10.1109/tmi.2022.3231428) | IEEE Transactions on Medical Imaging | N2N | Noise2Sim | [GitHub](https://github.com/niuchuangnn/noise2sim) | 低剂量 CT | 2023 |
| 60 | [PatchCraft Self-Supervised Training for Correlated Image Denoising](https://doi.org/10.1109/cvpr52729.2023.00561) | CVPR | N2N | Patch-Craft | [GitHub](https://github.com/grishavak/pcst) | 相关噪声 | 2023 |
| 61 | [CVF-SID: Cyclic multi-Variate Function for Self-Supervised Image Denoising by Disentangling Noise from Image](https://doi.org/10.1109/cvpr52688.2022.01706) | CVPR | N2N | CVF-SID | [GitHub](https://github.com/Reyhanehne/CVF-SID_PyTorch) | 真实 sRGB | 2022 |

<a id="n2v"></a>

## 2. N2V-style

训练时遮住一个像素或一组位置，只用可见邻域预测被遮住的值。当邻域能够预测信号、目标噪声在给定上下文时均值为零，含噪像素可以提供训练目标。

<a id="n2v-1"></a>

### 2.1 单像素盲点的理论基础

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 19 | [Probabilistic Noise2Void: Unsupervised Content-Aware Denoising](https://doi.org/10.3389/fcomp.2020.00005) | Frontiers in Computer Science | N2V | P-N2V | [GitHub](https://github.com/juglab/pn2v) | 显微 | 2020 |
| 10 | [Noise2Void - Learning Denoising From Single Noisy Images](https://doi.org/10.1109/cvpr.2019.00223) | CVPR | N2V | Noise2Void | [GitHub](https://github.com/juglab/n2v) | 自然、生物 | 2019 |
| 18 | [Noise2Self: blind denoising by self-supervision](https://proceedings.mlr.press/v97/batson19a.html) | ICML | N2V | Noise2Self | [GitHub](https://github.com/czbiohub-sf/noise2self) | 自然、显微 | 2019 |

<a id="n2v-2"></a>

### 2.2 松弛约束与可见盲点

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 67 | [Blind2Grad: Blind detail-preserving denoising via zero-shot with gradient regularized loss](https://doi.org/10.3934/math.2025637) | AIMS Mathematics | N2V | Blind2Grad | — | 自然图像 | 2025 |
| 69 | [Blind2Sound: Self-Supervised Image Denoising Without Residual Noise](https://doi.org/10.1109/iccv51701.2025.01202) | ICCV | N2V | Blind2Sound | [code](https://anonymous.4open.science/r/Blind2Sound-1F33/) | 真实 sRGB | 2025 |
| 71 | [Zero-Shot Blind-Spot Image Denoising via Cross-Scale Non-Local Pixel Refilling](https://doi.org/10.52202/085713-4261) | NeurIPS | N2V | 跨尺度非局部回填 | — | 医学影像 | 2025 |
| 66 | [Self2Grad: Self-Supervised Detail-Preserving Denoising of Single Noisy Images](https://doi.org/10.36227/techrxiv.24046023) | TechRxiv | N2V | Self2Grad | — | 自然图像 | 2023 |
| 68 | [Blind2Unblind: Self-Supervised Image Denoising with Visible Blind Spots](https://doi.org/10.1109/cvpr52688.2022.00207) | CVPR | N2V | Blind2Unblind | [GitHub](https://github.com/demonsjin/Blind2Unblind) | 真实 sRGB | 2022 |
| 70 | [Domino Denoise: An Accurate Blind Zero-Shot Denoiser using Domino Tilings](https://arxiv.org/abs/2212.02439) | arXiv | N2V | Domino Denoise | — | 自然、显微 | 2022 |
| 65 | [FBI-Denoiser: Fast Blind Image Denoiser for Poisson-Gaussian Noise](https://doi.org/10.1109/cvpr46437.2021.00571) | CVPR | N2V | FBI-Denoiser | [GitHub](https://github.com/csm9493/FBI-Denoiser) | 泊松-高斯 | 2021 |
| 64 | [Noise2Same: Optimizing A Self-Supervised Bound for Image Denoising](https://arxiv.org/abs/2010.11971) | arXiv | N2V | Noise2Same | [GitHub](https://github.com/divelab/Noise2Same) | 自然图像 | 2020 |

<a id="n2v-3"></a>

### 2.3 去相关采样

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 74 | [APR-RD: Complemental Two Steps for Self-Supervised Real Image Denoising](https://doi.org/10.1609/aaai.v39i4.32447) | AAAI | N2V | APR-RD | [GitHub](https://github.com/HYK2017/APRRD) | 真实 sRGB | 2025 |
| 72 | [MM-BSN: Self-Supervised Image Denoising for Real-World with Multi-Mask based on Blind-Spot Network](https://doi.org/10.1109/cvprw59228.2023.00441) | CVPRW | N2V | MM-BSN | [GitHub](https://github.com/dannie125/MM-BSN) | 真实 sRGB | 2023 |
| 73 | [LG-BPN: Local and Global Blind-Patch Network for Self-Supervised Real-World Denoising](https://doi.org/10.1109/cvpr52729.2023.01741) | CVPR | N2V | LG-BPN | [GitHub](https://github.com/Wang-XIaoDingdd/LGBPN) | 真实 sRGB | 2023 |
| 21 | [AP-BSN: Self-Supervised Denoising for Real-World Images via Asymmetric PD and Blind-Spot Network](https://doi.org/10.1109/cvpr52688.2022.01720) | CVPR | N2V | AP-BSN | [GitHub](https://github.com/wooseoklee4/AP-BSN) | 真实 sRGB | 2022 |

<a id="n2v-4"></a>

### 2.4 掩码形状与注意力

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 75 | [TM-BSN: Triangular-Masked Blind-Spot Network for Real-World Self-Supervised Image Denoising](https://arxiv.org/abs/2604.04484) | arXiv | N2V | TM-BSN | [GitHub](https://github.com/parkjun210/TM-BSN) | 真实 sRGB | 2026 |
| 81 | [A Highly Efficient Zero-Shot Image Denoiser](https://doi.org/10.1109/tbc.2026.3691583) | IEEE Transactions on Broadcasting | N2V | HEZID | — | 真实 sRGB | 2026 |
| 77 | [SwinIA: Self-Supervised Blind-Spot Image Denoising Without Convolutions](https://doi.org/10.1109/wacv61041.2025.00687) | WACV | N2V | SwinIA | — | 真实 sRGB | 2025 |
| 78 | [Rethinking Transformer-Based Blind-Spot Network for Self-Supervised Image Denoising](https://doi.org/10.1609/aaai.v39i5.32506) | AAAI | N2V | TBSN | [GitHub](https://github.com/nagejacob/TBSN) | 真实 sRGB | 2025 |
| 76 | [PUCA: Patch-Unshuffle and Channel Attention for Enhanced Self-Supervised Image Denoising](https://doi.org/10.52202/075280-0843) | NeurIPS | N2V | PUCA | [GitHub](https://github.com/HyemiEsme/PUCA) | 真实 sRGB | 2023 |
| 79 | [Spatially Adaptive Self-Supervised Learning for Real-World Image Denoising](https://doi.org/10.1109/cvpr52729.2023.00956) | CVPR | N2V | 空间自适应 | [GitHub](https://github.com/nagejacob/SpatiallyAdaptiveSSID) | 真实 sRGB | 2023 |
| 80 | [Self-Supervised Image Denoising for Real-World Images With Context-Aware Transformer](https://doi.org/10.1109/access.2023.3243829) | IEEE Access | N2V | 上下文 Transformer | — | 真实 sRGB | 2023 |

<a id="n2v-5"></a>

### 2.5 高维掩码

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 84 | [Lightweight Zero-Shot DoLP Denoising via Adaptive Masking and Directional Convolution](https://doi.org/10.1109/icigp68997.2026.11619690) | ICIGP | N2V | DoLP 自适应掩码 | — | 红外偏振 | 2026 |
| 82 | [Zero-Shot Hyperspectral Image Denoising With Self-Completion with Patterned Masks](https://doi.org/10.1109/icip49359.2023.10222109) | ICIP | N2V | HSI 图案掩码 | — | 高光谱 | 2023 |
| 83 | [Zero-Shot Hyperspectral Image Denoising Using Self-Completion With 3D Random Patterned Masks](https://doi.org/10.1109/access.2023.3298447) | IEEE Access | N2V | HSI 3D 随机掩码 | — | 高光谱 | 2023 |

<a id="n2v-6"></a>

### 2.6 医学成像与地球物理应用

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 89 | [A Self-Supervised One-Shot Learning Approach for Seismic Noise Reduction](https://doi.org/10.3390/app14219721) | Applied Sciences | N2V | 地震 one-shot N2S | — | 地震 | 2024 |
| 90 | [Unsupervised Coherent Noise Removal From Seismological Distributed Acoustic Sensing Data](https://doi.org/10.1029/2024jh000356) | Journal of Geophysical Research: Machine Learning and Computation | N2V | DAS 相干噪声 | — | DAS | 2024 |
| 92 | [Self-supervised learning for denoising of multidimensional MRI data](https://doi.org/10.1002/mrm.30197) | Magnetic Resonance in Medicine | N2V | 多维 MRI | [GitHub](https://github.com/B9Kang/Multidimensional-Self2Self-MD-S2S) | MRI | 2024 |
| 87 | [Live 4D-OCT denoising with self-supervised deep learning](https://doi.org/10.1038/s41598-023-32695-1) | Scientific Reports | N2V | 4D-OCT | — | OCT | 2023 |
| 88 | [SSN2V: unsupervised OCT denoising using speckle split](https://doi.org/10.1038/s41598-023-37324-5) | Scientific Reports | N2V | SSN2V | — | OCT | 2023 |
| 91 | [A self-supervised deep learning approach for blind denoising and waveform coherence enhancement in distributed acoustic sensing data](https://doi.org/10.1109/tnnls.2021.3132832) | IEEE Transactions on Neural Networks and Learning Systems | N2V | DAS 盲去噪 | [code](https://doi.org/10.6084/m9.figshare.14152277) | DAS | 2023 |
| 93 | [Blip up-down acquisition for spin- and gradient-echo imaging (BUDA-SAGE) with self-supervised denoising enables efficient T 2 , T 2 *, para- and dia-magnetic susceptibility mapping](https://doi.org/10.1002/mrm.29219) | Magnetic Resonance in Medicine | N2V | BUDA-SAGE | [GitHub](https://github.com/zhangzijing123/BUDA-SAGE) | MRI | 2022 |
| 85 | [Noise2Void: unsupervised denoising of PET images](https://doi.org/10.1088/1361-6560/ac30a0) | Physics in Medicine & Biology | N2V | N2V-PET | — | 脑 PET | 2021 |

<a id="prior"></a>

## 3. Model-prior-assisted

先验可以来自未训练网络的结构、成像物理、噪声分布或外部数据。

<a id="prior-1"></a>

### 3.1 未训练网络与隐式表示

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 102 | [SinDiff-denoise: single image denoising based on contrastive diffusion model](https://doi.org/10.1016/j.neucom.2026.133847) | Neurocomputing | Prior | 单图对比扩散 | — | 自然图像 | 2026 |
| 103 | [A zero-shot deep image prior framework for denoising and deconvolution in fluorescence microscopy](https://arxiv.org/abs/2606.28431) | arXiv | Prior | 显微 DIP | [GitHub](https://github.com/qxyzs/SDIP) | 荧光显微 | 2026 |
| 100 | [DeCompress: denoising via neural compression](https://arxiv.org/abs/2503.22015) | arXiv | Prior | 神经压缩去噪 | — | 自然图像 | 2025 |
| 101 | [Zero-shot denoising via neural compression: theoretical and algorithmic framework](https://proceedings.neurips.cc/paper_files/paper/2025/hash/df30b1caf39e0e1f5353011398335af4-Abstract-Conference.html) | NeurIPS | Prior | ZS-NCD | [GitHub](https://github.com/Computational-Imaging-RU/ZS-NCDenoiser) | 自然、泊松 | 2025 |
| 99 | [Self-supervised image denoising using implicit deep denoiser prior](https://ojs.aaai.org/index.php/AAAI/article/download/25245/25017) | AAAI | Prior | IDDP | — | 自然、真实噪声 | 2023 |
| 7 | [Zero-shot Blind Image Denoising via Implicit Neural Representations](https://arxiv.org/abs/2204.02405) | arXiv | Prior | INR 盲降噪 | — | 自然、真实噪声 | 2022 |
| 98 | [Learning multi-scale deep image prior for high-quality unsupervised image denoising](https://doi.org/10.1111/cgf.14680) | Computer Graphics Forum | Prior | 多尺度 DIP | — | 自然、真实噪声 | 2022 |
| 96 | [Deep hyperspectral prior: single-image denoising, inpainting, super-resolution](https://doi.org/10.1109/iccvw.2019.00477) | ICCVW | Prior | 深度高光谱先验 | [GitHub](https://github.com/acecreamu/deep-hs-prior) | 高光谱 | 2019 |
| 97 | [Zero-shot hyperspectral image denoising with separable image prior](https://openaccess.thecvf.com/content_ICCVW_2019/papers/MDALC/Imamura_Zero-Shot_Hyperspectral_Image_Denoising_With_Separable_Image_Prior_ICCVW_2019_paper.pdf) | ICCVW | Prior | 可分离图像先验 | — | 高光谱 | 2019 |
| 11 | [Deep image prior](https://doi.org/10.1109/CVPR.2018.00984) | CVPR | Prior | Deep Image Prior | [GitHub](https://github.com/DmitryUlyanov/deep-image-prior) | 自然、医学 | 2018 |

<a id="prior-2"></a>

### 3.2 结构正则与领域知识

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 106 | [An l1 plug-and-play approach for MPI using a zero shot denoiser with evaluation on the 3D Open MPI dataset](https://arxiv.org/abs/2401.00275) | arXiv | Prior | ℓ1-PnP MPI | — | MPI | 2024 |
| 107 | [Self-supervised deep unrolled reconstruction using regularization by denoising](https://doi.org/10.1109/tmi.2023.3332614) | IEEE Transactions on Medical Imaging | Prior | DURED-Net | — | MRI | 2024 |
| 108 | [Self-supervised medical image denoising based on WISTA-Net for human healthcare in metaverse](https://doi.org/10.1109/jbhi.2023.3278538) | IEEE Journal of Biomedical and Health Informatics | Prior | WISTA-Net | — | 医学图像 | 2024 |
| 105 | [Cooperated spectral low-rankness prior and deep spatial prior for HSI unsupervised denoising](https://doi.org/10.1109/tip.2022.3211471) | IEEE Transactions on Image Processing | Prior | SLRP-DSP | — | 高光谱 | 2022 |
| 26 | [Noise2Atom: unsupervised denoising for scanning transmission electron microscopy images](https://doi.org/10.1186/s42649-020-00041-8) | Applied Microscopy | Prior | Noise2Atom | [GitHub](https://github.com/fengwang/Noise2Atom) | STEM | 2020 |
| 104 | [Learning deep image priors for blind image denoising](https://openaccess.thecvf.com/content_CVPRW_2019/papers/NTIRE/Hou_Learning_Deep_Image_Priors_for_Blind_Image_Denoising_CVPRW_2019_paper.pdf) | CVPRW | Prior | 学习深度图像先验 | — | 自然图像 | 2019 |

<a id="prior-3"></a>

### 3.3 统计与风险先验

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 113 | [Linear and nonlinear generative models for 'zero-shot' image denoising in the limit of few photons](https://doi.org/10.1007/s10851-025-01244-y) | Journal of Mathematical Imaging and Vision | Prior | 少光子生成模型 | — | 低光子图像 | 2025 |
| 112 | [Adapting low-dose CT denoisers for texture preservation using zero-shot local noise-level matching](https://doi.org/10.1002/mp.17015) | Medical Physics | Prior | LANCH | — | 低剂量 CT | 2024 |
| 110 | [Score priors guided deep variational inference for unsupervised real-world single image denoising](https://doi.org/10.1109/iccv51070.2023.01189) | ICCV | Prior | ScoreDVI | — | 真实 sRGB | 2023 |
| 111 | [Self-supervised MRI denoising: leveraging Stein's unbiased risk estimator and spatially resolved noise maps](https://doi.org/10.1038/s41598-023-49023-2) | Scientific Reports | Prior | SURE + 噪声图 | — | MRI | 2023 |
| 22 | [Noise2Score: Tweedie's Approach to Self-Supervised Image Denoising without Clean Images](https://arxiv.org/abs/2106.07009) | arXiv | Prior | Noise2Score | — | 自然图像 | 2021 |
| 109 | [Noise distribution adaptive self-supervised image denoising using Tweedie distribution and score matching](https://arxiv.org/abs/2112.03696) | arXiv | Prior | Tweedie 自适应 | — | 自然、真实噪声 | 2021 |

<a id="prior-4"></a>

### 3.4 预训练先验在自然图像与通用复原中的应用

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 115 | [Real2Real: invariant style alignment for unsupervised one-shot real noisy image denoising](https://doi.org/10.1016/j.inffus.2026.104410) | Information Fusion | Prior | Real2Real | — | 真实 sRGB | 2026 |
| 116 | [Self-supervised dynamic heterogeneous degradation modeling for unified zero-shot image restoration](https://openaccess.thecvf.com/content/CVPR2026/papers/Hu_Self-supervised_Dynamic_Heterogeneous_Degradation_Modeling_for_Unified_Zero-Shot_Image_Restoration_CVPR_2026_paper.pdf) | CVPR | Prior | UP-ZeroIR | — | 通用退化 | 2026 |
| 8 | [Masked Pre-training Enables Universal Zero-shot Denoiser](https://doi.org/10.52202/079017-1023) | NeurIPS | Prior | MPI | [GitHub](https://github.com/krennic999/MPI) | 自然、真实、医学 | 2024 |
| 23 | [Zero-shot Denoising for Real-world Images](https://doi.org/10.1145/3703935.3703983) | Proceedings of the 2024 7th International Conference on Artificial Intelligence and Pattern Recognition | Prior | ZeD | — | 真实 sRGB | 2024 |
| 114 | [Provably robust score-based diffusion posterior sampling for plug-and-play image reconstruction](https://arxiv.org/abs/2403.17042) | arXiv | Prior | DPnP | [GitHub](https://github.com/x1xu/diffusion-plug-and-play) | 线性 / 非线性 | 2024 |
| 24 | [Denoising Diffusion Restoration Models](https://doi.org/10.52202/068431-1714) | NeurIPS | Prior | DDRM | [GitHub](https://github.com/bahjat-kawar/ddrm) | 自然、通用线性 | 2022 |
| 25 | [Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model](https://arxiv.org/abs/2212.00490) | arXiv | Prior | DDNM | [GitHub](https://github.com/wyhuai/DDNM) | 自然、通用线性 | 2022 |

<a id="prior-5"></a>

### 3.5 预训练先验在医学与科学成像中的应用

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 121 | [Diffusion prior-based zero-shot denoising for real-world fluorescence microscopy images via encoder-decoder guided sampling](https://doi.org/10.1364/boe.578464) | Biomedical Optics Express | Prior | ED-Diff | — | 荧光显微 | 2026 |
| 117 | [Diffusion probabilistic priors for zero-shot low-dose CT image denoising](https://doi.org/10.1002/mp.17431) | Medical Physics | Prior | 扩散概率先验 | — | 低剂量 CT | 2025 |
| 118 | [FocalDiff: zero-shot ultra-low-dose CT denoising via focal diffusion models](https://doi.org/10.1016/j.measurement.2025.117510) | Measurement | Prior | FocalDiff | — | 超低剂量 CT | 2025 |
| 119 | [Zero-shot low-dose CT denoising across variable schemes via strip-scanning diffusion models](https://doi.org/10.1016/j.neucom.2025.129828) | Neurocomputing | Prior | SSDiff | — | 低剂量 CT | 2025 |
| 120 | [Zero-shot low-dose CT image denoising via patch-based content-guided diffusion models](https://doi.org/10.1109/tim.2025.3547474) | IEEE Transactions on Instrumentation and Measurement | Prior | PCDiff | — | 低剂量 CT | 2025 |
| 122 | [Zero-shot denoising for fluorescence lifetime imaging microscopy with intensity-guided learning](https://arxiv.org/abs/2503.13779) | arXiv | Prior | FLIM 强度引导 | — | FLIM | 2025 |

<a id="apps"></a>

## 4. Applications · 按应用查找

按"这张图给谁看、用来做什么"分四个一级类，二级按观测对象或模态划分，同一篇论文涉及多个场景时只按主场景归一处。

| 应用分类 | 对应方法 |
| --- | --- |
| **1 自然图像** | 单图；噪声近似独立 |
| 1.1 合成噪声 | [ZS-N2N（14）](https://doi.org/10.1109/cvpr52729.2023.01347)、[Neighbor2Neighbor（15）](https://doi.org/10.1109/cvpr46437.2021.01454)、[Positive2Negative（49）](https://doi.org/10.1109/cvpr52734.2025.01670)、[Noise2Void（10）](https://doi.org/10.1109/cvpr.2019.00223)、[Noise2Self（18）](https://proceedings.mlr.press/v97/batson19a.html)、[Deep Image Prior（11）](https://doi.org/10.1109/CVPR.2018.00984) |
| 1.2 真实相机图像 | [AP-BSN（21）](https://doi.org/10.1109/cvpr52688.2022.01720)、[LG-BPN（73）](https://doi.org/10.1109/cvpr52729.2023.01741)、[Blind2Unblind（68）](https://doi.org/10.1109/cvpr52688.2022.00207)、[CVF-SID（61）](https://doi.org/10.1109/cvpr52688.2022.01706)、[SDAP（44）](https://doi.org/10.1109/iccv51070.2023.01116)、[ScoreDVI（110）](https://doi.org/10.1109/iccv51070.2023.01189)、[Real2Real（115）](https://doi.org/10.1016/j.inffus.2026.104410) |
| 1.3 工业视觉与渲染 | [ZeD（23）](https://doi.org/10.1145/3703935.3703983)、[Noise2Noise（9）](https://proceedings.mlr.press/v80/lehtinen18a.html) |
| **2 医学影像** | 数据条件：临床诊断；多可取得原始测量、重复采集或同域正常剂量图 |
| 2.1 X 射线 CT | [Sinogram Flicking（35）](https://arxiv.org/abs/2504.07927)、[Noise2Sim（59）](https://doi.org/10.1109/tmi.2022.3231428)、[PCDiff（120）](https://doi.org/10.1109/tim.2025.3547474)、[FocalDiff（118）](https://doi.org/10.1016/j.measurement.2025.117510)、[ZS4D（17）](https://doi.org/10.1109/trpms.2025.3593080)、[投影域自监督（86）](https://doi.org/10.1109/embc46164.2021.9629859) |
| 2.2 MRI | [Rep2Rep（28）](https://doi.org/10.1002/mrm.70155)、[SDnDTI（29）](https://doi.org/10.1016/j.neuroimage.2022.119033)、[多维 MRI 盲点（92）](https://doi.org/10.1002/mrm.30197)、[BUDA-SAGE（93）](https://doi.org/10.1002/mrm.29219)、[SURE 与噪声图（111）](https://doi.org/10.1038/s41598-023-49023-2)、[DURED-Net（107）](https://doi.org/10.1109/tmi.2023.3332614) |
| 2.3 核医学与超声 | [自监督 PET（27）](https://doi.org/10.1007/s13139-020-00667-2)、[N2V-PET（85）](https://doi.org/10.1088/1361-6560/ac30a0)、[全身骨扫描（30）](https://doi.org/10.1088/1361-6560/ad7e79)、[超声射频（31）](https://doi.org/10.1117/12.2650041)、[物理感知超声（36）](https://doi.org/10.2139/ssrn.7304376) |
| 2.4 光学相干与乳腺摄影 | [4D-OCT（87）](https://doi.org/10.1038/s41598-023-32695-1)、[SSN2V（88）](https://doi.org/10.1038/s41598-023-37324-5)、[Noise2Void 乳腺评估（94）](https://doi.org/10.1038/s41598-025-19499-1) |
| 2.5 跨模态医学重建 | [WISTA-Net（108）](https://doi.org/10.1109/jbhi.2023.3278538)、[跨尺度非局部回填（71）](https://doi.org/10.52202/085713-4261) |
| **3 科学成像** | 数据条件：非临床的物理或生物测量；多为单份数据且噪声相关 |
| 3.1 光学显微 | [ZS-DeconvNet（37）](https://doi.org/10.1038/s41467-024-48575-9)、[光场去噪（33）](https://doi.org/10.1038/s41467-025-66654-3)、[ZSDN-MSIM（38）](https://doi.org/10.1364/oe.572072)、[Noise2SR（46）](https://doi.org/10.1007/978-3-031-16446-0_32)、[FM2S（52）](https://doi.org/10.1007/s11633-025-1595-8)、[Binomial-Split（53）](https://doi.org/10.1364/microscopy.2026.mt2b.2)、[P-N2V（19）](https://doi.org/10.3389/fcomp.2020.00005)、[ED-Diff（121）](https://doi.org/10.1364/boe.578464)、[FLIM 强度引导（122）](https://arxiv.org/abs/2503.13779)、[显微 DIP（103）](https://arxiv.org/abs/2606.28431) |
| 3.2 电子显微（STEM） | [Noise2Atom（26）](https://doi.org/10.1186/s42649-020-00041-8) |
| 3.3 遥感与高光谱 | [引导特征融合（34）](https://doi.org/10.1109/tgrs.2025.3591508)、[HSI 图案掩码（82）](https://doi.org/10.1109/icip49359.2023.10222109)、[三维随机掩码（83）](https://doi.org/10.1109/access.2023.3298447)、[深度高光谱先验（96）](https://doi.org/10.1109/iccvw.2019.00477)、[可分离图像先验（97）](https://openaccess.thecvf.com/content_ICCVW_2019/papers/MDALC/Imamura_Zero-Shot_Hyperspectral_Image_Denoising_With_Separable_Image_Prior_ICCVW_2019_paper.pdf)、[SLRP-DSP（105）](https://doi.org/10.1109/tip.2022.3211471)、[DoLP 自适应掩码（84）](https://doi.org/10.1109/icigp68997.2026.11619690) |
| 3.4 地球物理（地震与 DAS） | [DAS-N2N（39）](https://doi.org/10.1093/gji/ggad460)、[相干噪声去除（90）](https://doi.org/10.1029/2024jh000356)、[盲去噪与波形增强（91）](https://doi.org/10.1109/tnnls.2021.3132832)、[地震 one-shot N2S（89）](https://doi.org/10.3390/app14219721) |
| 3.5 粒子与核成像（MPI、伽马能谱） | [ℓ1-PnP MPI（106）](https://arxiv.org/abs/2401.00275)、[Self2Self 伽马能谱（95）](https://doi.org/10.1016/j.apradiso.2026.112468) |
| **4 其他成像** |  |
| 4.1 退化复原 | [DDRM（24）](https://doi.org/10.52202/068431-1714)、[DDNM（25）](https://arxiv.org/abs/2212.00490)、[UP-ZeroIR（116）](https://openaccess.thecvf.com/content/CVPR2026/papers/Hu_Self-supervised_Dynamic_Heterogeneous_Degradation_Modeling_for_Unified_Zero-Shot_Image_Restoration_CVPR_2026_paper.pdf)、[DPnP（114）](https://arxiv.org/abs/2403.17042) |
| 4.2 噪声类型（相关、重尾、泊松-高斯） | [Learning to Recorrupt（48）](https://arxiv.org/abs/2603.25869)、[Patch-Craft（60）](https://doi.org/10.1109/cvpr52729.2023.00561)、[FBI-Denoiser（65）](https://doi.org/10.1109/cvpr46437.2021.00571) |



<a id="surveys"></a>

## 5. Related Surveys · 相关综述

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | [Unleashing the Power of Self-Supervised Image Denoising: A Comprehensive Review](https://doi.org/10.2139/ssrn.5376372) | SSRN | Survey | 自监督去噪综述 | — | 图像去噪 | 2025 |
| 13 | [A contemporary survey on image reconstruction with unsupervised deep learning: from denoising to generation](https://doi.org/10.1007/s44267-025-00092-z) | Visual Intelligence | Survey | 无监督重建综述 | — | 去噪与图像重建 | 2025 |

<a id="other"></a>

## 6. Other Works · 基础与补充文献

<a id="baselines"></a>

### 6.1 经典方法与监督基线

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering](https://doi.org/10.1109/tip.2007.901238) | IEEE Transactions on Image Processing | 传统方法 | BM3D | [code](https://webpages.tuni.fi/foi/GCF-BM3D/) | 自然图像 | 2007 |
| 3 | [FFDNet: Toward a Fast and Flexible Solution for CNN-Based Image Denoising](https://doi.org/10.1109/tip.2018.2839891) | IEEE Transactions on Image Processing | 监督训练 / 背景 | FFDNet | [GitHub](https://github.com/cszn/FFDNet) | 图像去噪 | 2018 |
| 6 | [Content-aware image restoration: pushing the limits of fluorescence microscopy](https://doi.org/10.1038/s41592-018-0216-7) | Nature Methods | 监督训练 / 背景 | CARE | [GitHub](https://github.com/CSBDeep/CSBDeep) | 荧光显微 | 2018 |
| 2 | [Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising](https://doi.org/10.1109/tip.2017.2662206) | IEEE Transactions on Image Processing | 监督训练 / 背景 | DnCNN | [GitHub](https://github.com/cszn/DnCNN) | 图像去噪 | 2017 |
| 4 | [MemNet: A Persistent Memory Network for Image Restoration](https://doi.org/10.1109/iccv.2017.486) | ICCV | 监督训练 / 背景 | MemNet | [GitHub](https://github.com/tyshiwo/MemNet) | 图像复原 | 2017 |
| 5 | [Image restoration using very deep convolutional encoder-decoder networks with symmetric skip connections](https://papers.nips.cc/paper_files/paper/2016/hash/0ed9422357395a0d4879191c66f4faa2-Abstract.html) | NeurIPS | 监督训练 / 背景 | 带跳连的编码器–解码器 | — | 图像复原 | 2016 |
| 124 | [Image Denoising: Can Plain Neural Networks Compete with BM3D?](https://ieeexplore.ieee.org/abstract/document/6247952) | CVPR | 监督训练 / 背景 | 多层感知机 | [code](http://people.tuebingen.mpg.de/burger/neural_denoising/) | 图像去噪 | 2012 |
| 123 | [Extracting and Composing Robust Features with Denoising Autoencoders](https://doi.org/10.1145/1390156.1390294) | ICML | 监督训练 / 背景 | 去噪自编码器 | — | 表征学习 | 2008 |

<a id="more"></a>

### 6.2 正文讨论的其他代表工作

| No. | Title | Venue | Type | Algorithm Name / 方法 | Code | APP / 应用 | Year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 17 | [ZS4D: Zero-Shot Self-Similarity-Steered Denoiser for Volumetric Photon-Counting CT](https://doi.org/10.1109/trpms.2025.3593080) | IEEE Transactions on Radiation and Plasma Medical Sciences | N2N | ZS4D | — | 光子计数 CT | 2026 |
| 16 | [Recorrupted-to-Recorrupted: Unsupervised Deep Learning for Image Denoising](https://doi.org/10.1109/cvpr46437.2021.00208) | CVPR | N2N | R2R | — | 图像去噪 | 2021 |
| 9 | [Noise2Noise: learning image restoration without clean data](https://proceedings.mlr.press/v80/lehtinen18a.html) | ICML | N2N | Noise2Noise | [GitHub](https://github.com/NVlabs/noise2noise) | 摄影、渲染、MRI | 2018 |
| 95 | [Application of Self2Self self-supervised denoising framework to airborne gamma-ray spectrometry data](https://doi.org/10.1016/j.apradiso.2026.112468) | Applied Radiation and Isotopes | N2V | Self2Self 应用 | — | 航空伽马能谱 | 2026 |
| 94 | [Assessment of an unsupervised denoising approach based on Noise2Void in digital mammography](https://doi.org/10.1038/s41598-025-19499-1) | Scientific Reports | N2V | Noise2Void 应用评估 | — | 数字乳腺摄影 | 2025 |
| 86 | [Self-supervised Projection Denoising for Low-Dose Cone-Beam CT](https://doi.org/10.1109/embc46164.2021.9629859) | EMBC | N2V | 投影域自监督去噪 | — | 锥束 CT | 2021 |
| 20 | [Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image](https://doi.org/10.1109/cvpr42600.2020.00196) | CVPR | N2V | Self2Self | [GitHub](https://github.com/scut-mingqinchen/self2self) | 单图去噪 | 2020 |

<a id="outlook"></a>

### 6.3 研究展望

- **相关噪声。** 当噪声的空间相关范围未知时，如何选择配对距离或掩码大小，同时保留细小结构？
- **先验与观测一致性。** 如何调节早停、正则强度和扩散步数，并识别缺少观测支持的生成细节？
- **评价与部署。** 缺少干净参考时，如何结合盲评和下游任务评价，并在相同计算预算下比较跨设备表现？

<a id="acknowledgements"></a>

## Acknowledgements

感谢原综述所引论文的作者，以及公开代码、便于读者复现和比较方法的研究团队。

<a id="citation"></a>

## Citation

引用具体算法或实验结果时，可按表中编号查找原论文。
