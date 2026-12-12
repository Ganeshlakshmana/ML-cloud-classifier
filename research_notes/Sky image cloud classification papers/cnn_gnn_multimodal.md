# CNN-, GNN- and multimodal (image + meteorological) ground-based cloud classification, 2021–2026

Scope notes for the report writer:
- Only sky-looking (ground-based) cameras. Transformer/ViT/SSL papers are covered by other researchers. They show up here only where they are the sole source for a CNN baseline number, a dataset fact, or an image-only vs. image+weather ablation. Each such case is flagged "(out-of-scope paper, used as data source)".
- Several publishers (IEEE, Wiley/AGU, PeerJ, core.ac.uk, DOAJ) blocked automated full-text access. Numbers from those papers are marked "unverified" or "snippet only". All other numbers were read from the full-text HTML of the paper (MDPI, PMC, Copernicus).
- Dataset relevance to the hackathon (180° fisheye all-sky images): MGCD, GRSCD, ASGC, NRELCD and the Gran Canaria dataset are fisheye/all-sky. CCSN is ordinary photos with trees, mountains and other background. GCD's camera type was not confirmed. SWIMCAT is 784 images in 5 classes.

## Q1. Which CNN/GNN/multimodal papers since 2021 report state-of-the-art results on GCD, MGCD, CCSN and SWIMCAT, and what are the exact numbers?

### Takeaway
No single paper is state of the art in a comparable sense. Every group uses its own split, augmentation and re-trained baselines, so headline accuracies cannot be compared across papers. Self-reported best numbers:
- **GCD:** ALGA-DenseNet 97.94% (PLOS ONE 2025, a CNN+ViT hybrid); CloudMViT 95.13% (AMT 2026, lightweight hybrid); CloudDenseNet 93.43% (Sensors 2023, pure CNN, on a 12k-image subset).
- **MGCD:** CloudRVE 98.15% (image-only RepVGG, AMT 2024); improved combined CNN 90.08% (Applied Sciences 2022, image-only).
- **CCSN:** Xception 97.66% (PeerJ CS 2024, snippet only); Cloud-MobiNet 97.45%, train/val figure (Atmosphere 2023); ALGA-DenseNet 97.25%.
- **SWIMCAT:** saturated (≈95–99%). No strong 2021+ CNN result was found.

Among strict CNN/GNN/multimodal papers, I found **no verified 2021+ paper that actually fuses meteorological sensor data with a CNN or GNN on MGCD**. The 2021+ multimodal MGCD work I found is Transformer-based (MMST 2023, HFT 2025). The CNN/GNN multimodal line (JFCNN, DMF, HMF, MMFN, DTFN, heterogeneous-feature GCN) is all 2018–2020.

### Cited Findings

**Per-paper profiles (2021–2026, in scope)**

**1. CGAT, Context Graph Attention Network (GNN).**
- Citation: Shuang Liu, Linlin Duan, Zhong Zhang, Xiaozhong Cao, Tariq S. Durrani, "Ground-Based Remote Sensing Cloud Classification via Context Graph Attention Network", *IEEE TGRS*, vol. 60, 2022, art. 5602711, DOI 10.1109/TGRS.2021.3063255 — [AMiner record](https://aminer.org/pub/609a6ed6e4510cd7c89265f3/ground-based-remote-sensing-cloud-classification-via-context-graph-attention-network); [library record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_ieee_primary_9378936)
- Problem: most methods learn features from each image in isolation and ignore correlations between images. CGAT builds a graph over cloud images and uses a "context graph attention layer" that learns context attention coefficients to aggregate node features. It also released **GCD**, described as the largest ground-based cloud classification dataset — [AMiner record](https://aminer.org/pub/609a6ed6e4510cd7c89265f3/ground-based-remote-sensing-cloud-classification-via-context-graph-attention-network)
- GCD: 19,000 images at 512×512 from nine Chinese provinces, 7 classes:

  | Class | Images |
  |---|---|
  | Cumulus | 1,525 |
  | Altocumulus/Cirrocumulus | 1,475 |
  | Cirrus/Cirrostratus | 1,906 |
  | Clear sky | 3,739 |
  | Stratocumulus/Stratus/Altostratus | 3,636 |
  | Cumulonimbus/Nimbostratus | 5,764 |
  | Mixed | 955 |

  Sources: [Remote Sens. 2022 SSL paper (out-of-scope paper, used as data source)](https://www.mdpi.com/2072-4292/14/22/5821/htm); [ALGA-DenseNet, PLOS ONE 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/). ALGA-DenseNet calls the official split 10,000 train / 9,000 test.
- CGAT's own accuracy on GCD: **not verified** (the IEEE full text was not accessible). See Gaps.

**2. Improved Combined Convolutional Network, "ICN" (CNN; images only).**
- Citation: Wen Zhu, Tianliang Chen, Beiping Hou, Chen Bian, Aihua Yu, Lingchao Chen, Ming Tang, Yuzhen Zhu, "Classification of Ground-Based Cloud Images by Improved Combined Convolutional Network", *Applied Sciences* 12(3):1570, 2022, DOI 10.3390/app12031570 — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
- Datasets:
  - MGCD: 8,000 images, 4,000 train / 4,000 test, 7 classes. The meteorological data exist in the dataset but the authors used images only.
  - NRELCD (self-built): 15,450 all-sky images from NREL MIDC (2018–2020), 1024×1024, 7 classes, chronological 70/30 split (10,800 / 4,650) — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
- Architecture: ResNet50 and VGG16 sub-networks run in parallel, plus:
  - overlap pooling (3×3, stride 2);
  - "ECA-WS", a weight-sharing channel attention that adds global *max* pooling next to average pooling so the black, invalid fisheye corners do not dominate;
  - entropy- and class-prior-weighted decision fusion of the two sub-networks.
  — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
- Why: ResNet50 extracts "depth" (semantic) features. VGG16 keeps early, input-resolution "width" detail. Overlap pooling reduces redundancy from the uniform sky background. The fusion handles class imbalance — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
- Results (accuracy / macro-F1):

  | Model | MGCD | NRELCD |
  |---|---|---|
  | ICN (proposed) | 90.08% / 87.85% | 95.60% / 95.01% |
  | ResNet50 baseline | 88.05% / 85.69% | 94.04% / 93.12% |
  | VGG16 | 87.20% | 94.15% |
  | Inception_v3 | 88.32% | 94.20% |
  | MobileNet_v2 | 86.92% | 93.73% |
  | CloudNet | 81.14% | 92.17% |
  | MMFN (uses meteorological data, quoted) | 88.63% | not reported |

  — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
- Attention-module comparison on MGCD: CBAM 88.95%, SE 89.51%, ECA 89.63%, ECA-WS 90.08% — [MDPI](https://mdpi.com/2076-3417/12/3/1570)

**3. Cloud-MobiNet (lightweight CNN; CCSN).**
- Citation: Emmanuel Kwabena Gyasi, Purushotham Swarnalatha, "Cloud-MobiNet: An Abridged Mobile-Net Convolutional Neural Network Model for Ground-Based Cloud Classification", *Atmosphere* 14(2):280, 2023, DOI 10.3390/atmos14020280 — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)
- Dataset: CCSN, 2,543 images, 11 classes (10 WMO genera plus contrails), augmented to 44,434 images — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)
- Architecture: an ImageNet MobileNet block followed by a "Support MobileNet" block of three dense layers. Chosen because depthwise-separable convolutions suit smartphone and embedded deployment — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)
- Results:
  - 97.45% is a *training/validation* accuracy.
  - Test accuracy is ≈96%: 106 of 110 held-out images, macro-F1 0.96.
  - The paper's comparison table quotes CloudNet at 88.0% on CCSN.

  — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)
- Protocol concerns:
  - The paper is inconsistent about the test-set size (110 per class vs. 110 in total).
  - The parameter count is not reported.
  - Deployment on a smartphone is not quantified.

  — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)

**4. CloudDenseNet (lightweight CNN).**
- Citation: Sheng Li, Min Wang, Shuo Sun, Jia Wu, Zhihao Zhuang, "CloudDenseNet: Lightweight Ground-Based Cloud Classification Method for Large-Scale Datasets Based on Reconstructed DenseNet", *Sensors* 23(18):7957, 2023, DOI 10.3390/s23187957 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- Datasets — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/):
  - GCD subset: 12,000 images balanced and augmented to 21,000, 7 classes, 3:1:1 split.
  - HBMCD: 25,118 images, 11 classes.
  - CCSN: 2,543 images, 11 classes.
  - SWIMCAT: 784 images, used only to pick the backbone.
- Architecture: DenseNet121 with:
  - SE attention blocks;
  - sharpened-cosine convolution (SCConv) replacing ordinary convolutions;
  - a redesigned FC head with a skip branch from dense block 1 and dropout 0.8;
  - Focal Loss and staged fine-tuning from ImageNet weights.

  The model has 8.73M parameters (DenseNet121 has 7.98M) — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- Why: DenseNet121 scored best (95.51%) of nine backbones on SWIMCAT. Dense connectivity gives feature reuse and few parameters, which suits on-device use — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- Results (accuracy, GCD / HBMCD / CCSN); all baselines were re-trained by the authors:

  | Model | GCD | HBMCD | CCSN |
  |---|---|---|---|
  | CloudDenseNet | **93.43%** | **92.35%** | **90.70%** |
  | DenseNet121 | 88.35% | 86.06% | 85.87% |
  | ResNet50 | 84.28% | 82.18% | 81.09% |
  | EfficientNet-B7 | 83.12% | 81.95% | 80.46% |
  | SEResNet18 | 88.39% | 86.91% | 84.68% |
  | TGCN | 90.97% | 88.14% | 87.71% |
  | CloudNet | 89.17% | 87.03% | 86.43% |
  | DeepCloud | 88.56% | 86.28% | 85.67% |
  | VGG19 | 83.27% | 81.06% | 80.13% |

  — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- GCD ablation: plain DenseNet 87.95% → full model 93.43% — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)

**5. CloudRVE, improved RepVGG with attention (CNN; images only, on the multimodal datasets).**
- Citation: Chaojun Shi, Leile Han, Ke Zhang, Hongyin Xiang, Xingkuan Li, Zibo Su, Xian Zheng, "Improved RepVGG ground-based cloud image classification with attention convolution", *Atmospheric Measurement Techniques* 17:979–997, 2024, DOI 10.5194/amt-17-979-2024 — [AMT](https://amt.copernicus.org/articles/17/979/2024/)
- Datasets — [AMT](https://amt.copernicus.org/articles/17/979/2024/):
  - MGCD: 8,000 fisheye all-sky images, 1024×1024, 7 classes, with temperature, humidity, pressure and wind speed (not used by the model).
  - GRSCD: 8,000 images, 7 classes, 50/50 split.
- Architecture — [AMT](https://amt.copernicus.org/articles/17/979/2024/):
  - RepVGG multi-branch blocks (3×3 + two 1×1 + identity), meant to capture local detail and rich gradient information;
  - "NECA", an ECA variant using double global *average* pooling and no dimensionality reduction, meant to capture global features while ignoring the black invalid area of fisheye images;
  - warm-up learning-rate schedule;
  - structural re-parameterisation into a single-branch VGG-style model at inference, for speed and memory.

  Model size: 105.17 MB.
- Why: the authors say ordinary CNNs "poorly associate long-distance clouds" — [AMT](https://amt.copernicus.org/articles/17/979/2024/)
- Results — [AMT](https://amt.copernicus.org/articles/17/979/2024/):
  - **MGCD 98.15%** and **GRSCD 98.07%** accuracy.
  - Plain RepVGG baseline: 95.57% on MGCD and 95.42% on GRSCD.
  - Ablation gain over the original RepVGG: +2.58 pts accuracy and +2.69 pts average F1 on MGCD.
  - Compared methods: CloudNet, CloudA, Eff-Swin-T, VGG16, ResNet50, ShuffleNet, EfficientNet, ViT-L, Swin-T and RepVGG. The full Table 7 could not be extracted (PDF not text-readable).

**6. ALGA-DenseNet, multi-scale DenseNet + attention + frozen ViT (hybrid; CNN-led).**
- Citation: Binbin Tu, Haoyuan Zhou, Xiaowei Han, Jiawei Bao, Linfei Zhao, Nanmu Hui, "ALGA-DenseNet ground-based cloud classification network based on multi-scale features", *PLOS ONE* 20(10):e0333999, 2025, DOI 10.1371/journal.pone.0333999. Code at github.com/H1-MONEY/ALGA-DMA-Cloud-Classification — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- Datasets: GCD (19,000 images, re-split 70/20/10) and CCSN — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- Architecture — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/):
  - a frozen DenseNet-121 feature extractor;
  - parallel mixed-kernel convolutions for multi-scale features;
  - modified depthwise-separable convolution;
  - ALGA attention (Adaptive Local and Global Attention);
  - a frozen ViT-B/16 as global-feature extractor;
  - dynamic multi-head attention.

  About 97.6M parameters in total, of which only ≈4.8M are trainable.
- Why: DenseNet reuses features with few parameters, mixed kernels handle the wide range of cloud sizes, and ViT models long-range dependencies — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- Results — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/):

  | Model | GCD accuracy |
  |---|---|
  | ALGA-DenseNet | **97.94%** (F1 0.9779) |
  | DenseNet baseline | 85.87% |
  | ResNet50 | 90.37% |
  | MobileNetV2 | 92.27% |
  | GoogLeNet | 93.45% |
  | VGG16 | 88.74% |

  On **CCSN**, ALGA-DenseNet reaches 97.25% (F1 0.9729). Removing Color Jitter augmentation drops GCD accuracy to 91.13%. Results come from a single run trained for 10 epochs.

**7. CloudMViT, lightweight CNN + cross-scale self-attention hybrid for edge devices (borderline: hybrid).**
- Citation: Wei Xu, Ningning Wu, Lin Feng, "CloudMViT: Cloud Classification Using Ground-Based Remote Sensing Imagery and a Lightweight Hybrid Architecture". EGUsphere preprint 2026 (DOI 10.5194/egusphere-2026-1512); final version *AMT* 19:7745–7763, 2026 (DOI 10.5194/amt-19-7745-2026) — [EGUsphere/AMT](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/)
- Architecture: ECA-DP dual-pooling channel attention (to suppress sky background and emphasise cloud edges), depthwise-separable convolutions, 2×2 cross-scale self-attention, and "CloudGhost" feature compression — [EGUsphere/AMT](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/)
- Results — [EGUsphere/AMT](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/):
  - HBMCD (25,118 images, 10 genera): 98.81%.
  - GCD (12,000 images, 7 classes): 95.13%.
  - On an RK3588 board with INT8 quantisation: 94.79% accuracy, 0.47 MB, 21.58 FPS.
  - Quantisation costs 4.02 pts; cirrocumulus recall falls from 97.39% to 87.06%.

**8. Transfer-learning benchmark on fisheye all-sky images (most similar setup to the hackathon).**
- Citation: Ruymán Hernández-López, Carlos M. Travieso-González, Nabil I. Ajali-Hernández, "Sky Image Classification Based on Transfer Learning Approaches", *Sensors* 24(12):3726, 2024, DOI 10.3390/s24123726 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)
- Dataset: Vivotek fisheye all-sky camera in Gran Canaria. 4,500 images in 3 classes (clear / partly cloudy / cloudy), resized to 200×200 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)
- Method: ImageNet-pretrained EfficientNet B0–B7, EfficientNetV2 and ResNet-50/101, each with a GAP + dropout head, evaluated with **5-fold cross-validation** — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)
- Results: best is EfficientNetV2-B1/B2 at 98.09% (±0.34). ResNet-50 reaches 97.56% (±0.42), so every backbone lands within ≈0.8 pts — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)

**9. Xception and other CNNs on CCSN (snippet only).**
- Citation: Mehmet Guzel, Muruvvet Kalkan, Erkan Bostanci, Koray Acici, Tunc Asuroglu, "Cloud type classification using deep learning with cloud images", *PeerJ Computer Science* 10:e1779, 2024, DOI 10.7717/peerj-cs.1779 — [PeerJ](https://peerj.com/articles/cs-1779)
- Result: compared MobileNetV2, InceptionV3, EfficientNetV2L, VGG16, Xception, ConvNeXtSmall and ResNet152V2 on CCSN; Xception was best at **97.66%** — [PeerJ](https://peerj.com/articles/cs-1779); also tabulated in [Hernández-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933). The full text was blocked, so the split and augmentation protocol are unverified.

**10. Voting in transfer-learning ensembles.**
- Citation: Mario Manzo, Simone Pellino, "Voting in Transfer Learning System for Ground-Based Cloud Classification", arXiv:2103.04667, 2021 — [arXiv](https://arxiv.org/abs/2103.04667)
- Method: a bottom-up ensemble of pretrained CNNs whose predictions are combined by statistical voting. The abstract notes the difficulty of unbalanced data. The abstract gives no numbers or datasets; the full text was not read — [arXiv](https://arxiv.org/abs/2103.04667)

**11. Species- and variety-level classification (CNN vs ViT).**
- Citation: Szymon Kopeć, Grzegorz Duniec, Bogdan Bochenek, "Classification of Cloud Species and Varieties in Ground-Based Images Using Artificial Neural Networks", EGUsphere preprint 2026, DOI 10.5194/egusphere-2026-1551, under review for AMT — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/)
- Results — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/):
  - F1 of 49–79% for species.
  - Hierarchical genus-specific models improve some species by more than 19 pts.
  - **CNNs beat Transformers on smaller training sets; Transformers win on larger ones.**
  - Accuracy grows logarithmically with dataset size.

**Multimodal (image + meteorological) results on MGCD**
- MGCD = 8,000 samples. Each sample is one 1024×1024 image from a fisheye sky camera covering 180° plus temperature (°C), humidity (%RH), pressure (hPa) and wind speed (m/s). There are 7 classes — [MMST, Sensors 2023 (out-of-scope paper, used as data source)](https://www.mdpi.com/1424-8220/23/9/4222/htm)
- The last CNN-based multimodal SOTA I could verify is MMFN at 88.63% on MGCD (Liu et al., *Remote Sensing* 2020). It fuses global and local visual features with the meteorological features — [Zhu et al. 2022 Table 4](https://mdpi.com/2076-3417/12/3/1570); [Strathprints MMFN record](https://strathprints.strath.ac.uk/71307)
- Size of the meteorological gain: MMST (Wei, Zhu, Guo, Ni, *Sensors* 23(9):4222, 2023, Swin-Transformer-based) reports **88.22% image-only vs. 91.30% image+meteorological** on MGCD, a gain of **+3.08 pts**. The previous best on MGCD was about 90% — [MDPI](https://www.mdpi.com/1424-8220/23/9/4222/htm) (out-of-scope paper, used as data source)
- In the older hand-crafted baselines tabulated by MMST, adding the meteorological vector helped by about 0–1 pt (e.g., BoVW 66.15 → 67.20; CLBP(24,3) 69.18 → 69.68) — [MDPI](https://www.mdpi.com/1424-8220/23/9/4222/htm)
- A 2025 IEEE JSTARS "Hierarchical Fusion Transformer" (HFT) fuses modalities with self- and cross-attention and released a 10,000-sample, 7-class multimodal database (search snippet only; numbers unverified) — [DOAJ record](https://doaj.org/article/e61814f9b7a44fc5869edabd66cfe7db)
- Image-only CNNs now match or beat the old multimodal CNNs on MGCD: ICN 90.08% and CloudRVE 98.15% vs. MMFN 88.63% — [Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570); [Shi et al. 2024](https://amt.copernicus.org/articles/17/979/2024/)

**SWIMCAT**
- SWIMCAT has 784 images in 5 classes; the smallest class has 85 images — [Remote Sens. 2022 SSL paper (out-of-scope paper, used as data source)](https://www.mdpi.com/2072-4292/14/22/5821/htm)
- DenseNet121 reaches 95.51% on SWIMCAT — [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- CloudA, a CNN, reports ≈98.63% average accuracy on SWIMCAT plus a total-sky library (snippet; venue and year unverified, likely 2020) — [library record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_journals_2511353682)
- DeepCloud (2017) exceeds 95% on SWIMCAT — [search snippet citing AMT 2024](https://amt.copernicus.org/articles/17/979/2024/)

### Inferences
- In practice SWIMCAT and CCSN are saturated (≈95–98%) and say little about fisheye performance. The most informative benchmarks for a 180° fisheye hackathon are **MGCD/GRSCD** (fisheye all-sky, 7 classes, 8,000 images), the Gran Canaria fisheye study, and NRELCD (all-sky imager).
- "SOTA" claims of 97–98% (ALGA-DenseNet, CloudRVE, Cloud-MobiNet) come from single runs on custom re-splits, often with heavy augmentation. The ≈88–91% figures from MGCD's standard 4,000/4,000 split (ICN, MMFN, MMST) are probably closer to what a team will see on a hard 7-class fisheye task.
- The 2021+ evidence suggests meteorological fusion is worth about +3 pts on MGCD, at least in one Transformer paper. A strong image backbone matters more than the fusion. For a hackathon, image-only fine-tuning is the higher-value first step.

### Gaps
- CGAT's and TGCN's own reported accuracies on GCD and GRSCD could not be verified: the IEEE and Wiley full texts returned 403 or bot-check pages.
  - CloudDenseNet's re-implementation gives TGCN 90.97% on its GCD subset.
  - A figure of 89.48% is attributed to TGCN by one source and to CloudNet by another — [Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570) cites 89.48% for a task-based GCN in its introduction.
- No 2021–2026 paper fusing a CNN or GNN with MGCD meteorological data could be verified. The Liu/Li/Zhang (Tianjin Normal Univ.) multimodal CNN/GCN line appears to stop around 2020, and later multimodal work is Transformer-based (MMST 2023, HFT 2025).
- No 2021+ CNN paper with verified results on SWIMCAT-ext was found.
- CloudRVE's full baseline table (Table 7) was not extractable. Its CloudNet, ResNet50 and EfficientNet numbers on MGCD are therefore unknown here.
- Guzel et al. 2024 (CCSN 97.66%): split and augmentation protocol unverified (PeerJ blocked).

## Q2. What design ideas recur (multi-scale features, attention, lightweight networks, sensor fusion, graph reasoning)?

### Takeaway
Five ideas keep recurring:
1. An ImageNet-pretrained CNN backbone (DenseNet121, ResNet50, RepVGG, MobileNet, EfficientNet).
2. A cheap channel-attention module (SE, ECA or an ECA variant) bolted on.
3. Multi-scale or multi-branch convolutions for clouds of very different sizes.
4. Lightweight or re-parameterised designs for edge deployment.
5. Graph or meteorological fusion, mainly in 2018–2022 work from one group (Tianjin Normal Univ., Liu/Zhang/Durrani).

A fisheye-specific trick appears twice: attention pooling designed to ignore the black corners outside the fisheye circle.

### Cited Findings
- **Channel attention.**
  - Zhu et al. 2022 add ECA-WS (weight-sharing average- plus max-pool ECA). It beats CBAM, SE and plain ECA on MGCD (90.08 vs 88.95/89.51/89.63) — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
  - CloudRVE uses NECA — [AMT 2024](https://amt.copernicus.org/articles/17/979/2024/)
  - CloudDenseNet inserts SE blocks — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
  - CloudMViT uses ECA-DP dual-pooling attention, worth +5.31 pts in ablation — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/)
- **Fisheye black-border handling.** ECA-WS adds global max pooling to avoid the invalid black corners of all-sky images — [Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570). NECA is designed to "ignore the black invalid area" — [AMT 2024](https://amt.copernicus.org/articles/17/979/2024/)
- **Multi-scale / multi-branch features.**
  - ALGA-DenseNet uses parallel mixed-kernel convolutions. Removing them drops GCD accuracy from 97.94% to 95.13% — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
  - CloudRVE uses multi-branch RepVGG blocks — [AMT 2024](https://amt.copernicus.org/articles/17/979/2024/)
  - ICN combines a deep (ResNet50) and a high-resolution/shallow (VGG16) branch — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
  - CloudMViT uses cross-scale attention — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/)
- **Lightweight / edge.**
  - Cloud-MobiNet: MobileNet for smartphones — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)
  - CloudDenseNet: 8.73M parameters — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
  - CloudRVE: re-parameterisation for faster inference — [AMT 2024](https://amt.copernicus.org/articles/17/979/2024/)
  - CloudMViT: 0.47 MB INT8 model at 21.58 FPS on RK3588 — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/)
- **Graph reasoning.** CGAT treats cloud images as graph nodes and learns context attention coefficients to aggregate features across correlated images — [AMiner](https://aminer.org/pub/609a6ed6e4510cd7c89265f3/ground-based-remote-sensing-cloud-classification-via-context-graph-attention-network). Its predecessor TGCN (GRL 2020) builds a fully connected graph of cloud-image feature vectors and released GRSCD (8,000 images) — [search summary of the GRL abstract](https://doi.org/10.1029/2020GL087338). A 2020 TGRS paper used CNN features from images plus meteorological data as graph nodes with similarity-based adjacency — [AMiner](https://www.aminer.org/pub/5ecbc7be9fced0a24b509d7c/multimodal-ground-based-remote-sensing-cloud-classification-via-learning-heterogeneous-deep-features)
- **Meteorological fusion.** The pattern is a separate branch (MLP or residual blocks) for the 4-dimensional weather vector, concatenated with image features before the classifier — [MMST](https://www.mdpi.com/1424-8220/23/9/4222/htm); [DMF 2018](https://link.springer.com/article/10.1186/s13638-018-1062-0)
- **Training tricks.**
  - Focal Loss and staged unfreezing — [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
  - Color Jitter worth +6.81 pts on GCD — [ALGA-DenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
  - Warm-up learning rate — [CloudRVE](https://amt.copernicus.org/articles/17/979/2024/)
  - Entropy-weighted decision fusion for class imbalance — [ICN](https://mdpi.com/2076-3417/12/3/1570)

### Inferences
- For a hackathon, the cheapest high-value takeaways are:
  1. Fine-tune an ImageNet CNN (EfficientNet, DenseNet or ResNet).
  2. Mask or crop the black fisheye corners, or use pooling that is robust to them.
  3. Use rotation and flip augmentation (fisheye images are rotation-symmetric) and colour jitter.
  4. Handle class imbalance (focal loss or class weights).
- Graph models (TGCN, CGAT) relate images to each other across the dataset (transductive-style). They are more complex to implement and offer no verified accuracy advantage over strong CNNs in later re-implementations.

### Gaps
- No paper found that applies GNN reasoning over *regions within* one all-sky image (as opposed to graphs over images) for ground-based cloud typing in 2021–2026.
- No paper reports FLOPs/latency consistently. CloudDenseNet reports only parameters.

## Q3. How much better are these than a plain fine-tuned ResNet/EfficientNet, and are the baselines fair?

### Takeaway
Within a single paper, the proposed models typically beat a re-trained ResNet50/EfficientNet baseline by about 1.5–9 pts. Across papers, the *same* baseline on the *same* dataset swings by about 9 pts (ResNet50 on GCD: 81.00% → 84.28% → 90.37%), and CloudNet swings by about 14 pts (75.58% → 89.17%). Baselines are therefore not fair or comparable across papers. Most of the claimed improvements are on the order of the variation caused by splits and training recipes. On a carefully cross-validated fisheye dataset, plain EfficientNet and ResNet differ by less than 1 pt.

### Cited Findings
- **ResNet50 on GCD across papers:**

  | Paper | ResNet50 on GCD | Setup |
  |---|---|---|
  | Remote Sens. 2022 SSL paper | 81.00% OA | 70/30 split, 19,000 images |
  | CloudDenseNet | 84.28% | 12,000-image balanced subset |
  | ALGA-DenseNet | 90.37% | 70/20/10 re-split |

  Sources: [SSL paper](https://www.mdpi.com/2072-4292/14/22/5821/htm); [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/); [ALGA-DenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- **EfficientNet on GCD:** EfficientNet-B0 is the best CNN baseline at 90.48% (16,900/2,100 split) — [Li et al. 2022 Transformer paper (out-of-scope paper, used as data source)](https://www.mdpi.com/2072-4292/14/16/3978/htm). EfficientNet-B7 gets 83.12% in CloudDenseNet — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- **CloudNet on GCD:** 75.58% — [SSL paper](https://www.mdpi.com/2072-4292/14/22/5821/htm); 89.17% — [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- **CloudNet on MGCD:** 81.14% — [Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570)
- **DenseNet on GCD:** 85.87% — [ALGA-DenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/); 88.35% (DenseNet121) and 87.95% (ablation) — [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- **GCD split sizes differ by paper:**

  | Paper | Split |
  |---|---|
  | Official | 10,000 / 9,000 |
  | SSL paper | 13,304 / 5,696 |
  | Li et al. 2022 | 16,900 / 2,100 |
  | ALGA-DenseNet | 70/20/10 |
  | CloudDenseNet | balanced 12,000 → 21,000 with 3:1:1 |

  Sources: [ALGA-DenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/); [SSL paper](https://www.mdpi.com/2072-4292/14/22/5821/htm); [Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978/htm); [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- **Gains over the paper's own plain backbone:**

  | Paper | Dataset | Baseline → proposed | Gain |
  |---|---|---|---|
  | ICN | MGCD | ResNet50 88.05% → 90.08% | +2.03 pts |
  | ICN | NRELCD | ResNet50 94.04% → 95.60% | +1.56 pts |
  | CloudRVE | MGCD | RepVGG 95.57% → 98.15% | +2.58 pts |
  | CloudDenseNet | GCD | ResNet50 84.28% → 93.43% | +9.15 pts |
  | CloudDenseNet | GCD | DenseNet121 88.35% → 93.43% | +5.08 pts |
  | ALGA-DenseNet | GCD | ResNet50 90.37% → 97.94% | +7.57 pts |

  Sources: [ICN](https://mdpi.com/2076-3417/12/3/1570); [CloudRVE](https://amt.copernicus.org/articles/17/979/2024/); [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/); [ALGA-DenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- **Cross-validated benchmark:** under 5-fold cross-validation on fisheye all-sky images (3 classes), ResNet-50 scores 97.56 ± 0.42%, EfficientNet-B0 97.67 ± 0.46% and the best EfficientNetV2-B1 98.09 ± 0.34%. The fair-baseline gap is therefore ≈0.5 pt — [Hernández-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933). The authors explicitly say a fair comparison with other studies would require identical data — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)
- **Single runs, no variance:**
  - ALGA-DenseNet: one run, no variance or seeds — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
  - ICN: one chronological split, no variance — [MDPI](https://mdpi.com/2076-3417/12/3/1570)
  - Cloud-MobiNet: ≈110-image test set, no CV — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)
- **Prior work quoted inconsistently.** ALGA-DenseNet's introduction cites Liu et al. at 90.97% and Heinle et al. at ≈97%, but its own re-implementation table gives 79.8% and 93.66% for the same methods — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- **Cross-dataset comparison tables.** Cloud-MobiNet's comparison table puts results from different datasets (CCSN, ASGC, GCD, MGCD, NRELCD, own all-sky) side by side — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm)

### Inferences
- A well-tuned fine-tuned ResNet50/EfficientNet-B0 with good augmentation is probably within about 2–5 pts of most published "novel" CNN architectures on 7-class fisheye data. Much of the reported 5–9-pt gains likely reflects weak baseline training (e.g., EfficientNet-B7 scoring below DenseNet121) rather than architectural merit.
- For hackathon judging, reporting macro-F1 with a fixed, leakage-free split (ideally split by day or time, as NRELCD's chronological split does) would be more credible than mirroring paper protocols. Augmenting before splitting (possibly the case in Cloud-MobiNet) inflates accuracy.

### Gaps
- No paper ran a controlled, multi-seed comparison of a modern strong-recipe ResNet/EfficientNet against these bespoke CNNs on GCD or MGCD under the official split.

## Q4. What limitations do the authors themselves state?

### Takeaway
Authors repeatedly flag:
- confusion between visually similar classes (Sc vs Cb, Ns vs St, Cc vs Cs, Al-Ci vs Mixed);
- the weakness of a "Mixed cloud" label;
- dependence on image features alone (no cloud height or thickness);
- downscaling high-resolution fisheye images;
- small or single-site datasets;
- edge or quantisation accuracy loss.

### Cited Findings
- **CloudDenseNet** — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/):
  - Stratocumulus and cumulonimbus are often confused (similar colour and texture). Per-class F1 is ≈85–86% for these vs ≈97–99% for others; the per-class table may be misaligned in the source.
  - Accuracy is lower on HBMCD and CCSN because of subtle inter-class differences and background clutter (trees, peaks, meadows).
  - Hyperparameter tuning is future work.
- **ALGA-DenseNet** — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/):
  - Colour augmentation may suppress chromatic cues tied to cloud microphysics.
  - Fog, haze and transitional states are excluded.
  - A single "Mixed" label and a fixed viewpoint limit the task to scene-level, single-label recognition.
  - The GCD taxonomy groups by visual similarity rather than by formation mechanism.
  - Future work: meteorological inputs and UAV edge deployment.
- **ICN (Zhu et al. 2022)** — [MDPI](https://mdpi.com/2076-3417/12/3/1570):
  - Image-only classification; cloud height, thickness and speed could help.
  - Transitional cloud images were excluded.
  - Merging mixed clouds into one class is "not ideal".
- **CloudRVE** — [AMT 2024](https://amt.copernicus.org/articles/17/979/2024/):
  - CNNs reach a bottleneck as datasets grow.
  - Image features only.
  - Future work: CNN+Transformer and cloud height and thickness.
- **MMST** (multimodal, out-of-scope paper, used as data source) — [MDPI](https://www.mdpi.com/1424-8220/23/9/4222/htm):
  - Mixed-cloud F1 is 77.51%, and Al-Ci precision is 73.95% (confused with Mixed).
  - Downscaling 1024×1024 to 256×256 loses information.
  - The dataset is small.
  - Concatenation fusion raises compute cost.
- **Cloud-MobiNet** — [MDPI](https://www.mdpi.com/2073-4433/14/2/280/htm):
  - Ns/St and Cc/Cs are confused.
  - No camera sensor or controlled setting was used, and lighting variation was not tested.
  - The model predicts type only (no height or cover).
- **CloudMViT** — [EGUsphere/AMT](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/):
  - INT8 quantisation costs 4.02 pts overall; cirrocumulus recall drops 97.39 → 87.06%, since high-frequency textures suffer most.
  - Mixed-precision or quantisation-aware training is suggested.
- **Hernández-López et al.** — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933):
  - Class boundaries (partly cloudy vs others) are ambiguous.
  - Single site and camera; data not public.
  - Cross-study comparisons are unfair because the data differ.
- **Kopeć et al. 2026** — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/): species-level F1 is only 49–79%, and gains shrink as data grows.

### Inferences
- Expect the hardest hackathon classes to be mixed or multi-layer skies, and the stratiform pairs (St/Ns/As, Sc/Cb), as well as thin high clouds (Cc/Ci/Cs). Per-class F1 and a confusion matrix will be more informative than overall accuracy.
- Keeping more of the fisheye resolution (or using tiles or crops) may help thin, high-frequency clouds (cirrus, cirrocumulus), given the downscaling and quantisation findings.

### Gaps
- Few papers report failure analysis by time of day, sun glare or season. None of those read report performance near the sun or horizon in fisheye images.

## Q5. Is there older foundational work (pre-2021) that recent papers build on?

### Takeaway
Two foundations matter:
- **CloudNet / CCSN** (Zhang et al., GRL 2018) is the universal CNN baseline.
- The **Tianjin Normal University group** (Shuang Liu, Zhong Zhang, Mei Li, Xiaozhong Cao, Tariq Durrani) built the multimodal and graph line and released MGC/MGCD (2018–2020), GRSCD (TGCN, 2020) and GCD (CGAT, 2021/2022).

Nearly every 2021–2026 paper benchmarks on these datasets and baselines.

### Cited Findings
- **CloudNet (Zhang et al., *Geophysical Research Letters*, Aug 2018).**
  - CNN classifier released with CCSN: 2,543 images, 11 classes including contrails — [DOAJ record](https://doaj.org/article/29f21975fb3948548b1e446572073246); [Cloud-MobiNet](https://www.mdpi.com/2073-4433/14/2/280/htm)
  - Quoted as 88.0% on CCSN — [Cloud-MobiNet](https://www.mdpi.com/2073-4433/14/2/280/htm)
  - Re-implemented baseline in most later papers; its parameter count is given as 34.1M — [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- **DMF.** Liu & Li, "Deep multimodal fusion for ground-based cloud classification in weather station networks", *EURASIP J. Wireless Comm. & Networking*, 2018. CNN visual features plus temperature, humidity, pressure and wind speed, classified with an SVM, on the MGC dataset — [Springer](https://link.springer.com/article/10.1186/s13638-018-1062-0)
- **JFCNN.** Liu et al., *Remote Sensing* 10(6):822, 2018. A two-stream joint-fusion CNN for images and meteorological data — [MDPI](https://www.mdpi.com/2072-4292/10/6/822/html)
- **MMFN.** Liu, Li, Zhang, Xiao, Durrani, "Multi-evidence and multi-modal fusion network for ground-based cloud recognition", *Remote Sensing* 2020. Introduced MGCD (8,000 samples, fisheye 180°, 7 classes plus 4 weather variables); 88.63% on MGCD — [Strathprints](https://strathprints.strath.ac.uk/71307); [MMST dataset description](https://www.mdpi.com/1424-8220/23/9/4222/htm); [Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570)
- **Other multimodal work cited on MGCD by MMST (2023):** HMF (Liu et al., *IEEE Access* 2019) and DTFN (deep tensor fusion, Li et al., *Ad Hoc Networks* 2020) — [MMST](https://www.mdpi.com/1424-8220/23/9/4222/htm)
- **Heterogeneous deep features (IEEE TGRS 2020).** "Multimodal Ground-Based Remote Sensing Cloud Classification via Learning Heterogeneous Deep Features": CNN features plus a GCN over multimodal sample features, concatenated — [AMiner](https://www.aminer.org/pub/5ecbc7be9fced0a24b509d7c/multimodal-ground-based-remote-sensing-cloud-classification-via-learning-heterogeneous-deep-features)
- **TGCN.** Liu et al., "Ground-Based Cloud Classification Using Task-Based Graph Convolutional Network", *GRL* 2020, DOI 10.1029/2020GL087338. Released GRSCD (8,000 images) — [DOI](https://doi.org/10.1029/2020GL087338) (abstract via search snippet only)
- **Earlier CNN baselines still cited:** DeepCloud (2017; >95% on SWIMCAT) and DCAFs (Shi et al., *IEEE GRSL* 2017) — [AMT 2024](https://amt.copernicus.org/articles/17/979/2024/); [MMST](https://www.mdpi.com/1424-8220/23/9/4222/htm)

### Inferences
- MGCD (available via github.com/shuangliutjnu/Multimodal-Ground-based-Cloud-Database, per [MMST](https://www.mdpi.com/1424-8220/23/9/4222/htm)) is the closest public analogue to a 180° fisheye hackathon dataset. It is the best place to look for pretraining or sanity-check data.

### Gaps
- Exact headline accuracies of JFCNN, HMF, DTFN, TGCN and the TGRS 2020 heterogeneous-feature model could not be verified from primary text (blocked access, or reported only in figures).
