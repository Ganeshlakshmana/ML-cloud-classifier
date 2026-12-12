# Transformers, self-supervised / foundation models, CLIP and VLMs for ground-based cloud classification (2021–2026)

Scope note: ground-based sky cameras only. Satellite work appears only where labelled "ANALOGY / GENERAL". Numbers marked "verified" were read from the primary source's text or tables. "Snippet-only" means I could not open the full text and the number comes from a search-result snippet or abstract.

Dataset quick reference, as described in the primary papers below:
- **GCD (TJNU Ground-based Cloud Dataset):** 19,000 images at 512×512 px from 9 Chinese provinces, 2019–2020. 7 classes: Cu; Ac/Cc; Ci/Cs; clear sky; Sc/St/As; Cb/Ns; mixed. Official split is 10,000 train / 9,000 test. It is imbalanced: Cb/Ns has 5,764 images and Mixed has 955. Sources: [Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821), [Bou Dagher et al. 2026](https://arxiv.org/html/2609.26631).
- **CCSN:** 2,543 images in 11 classes (10 WMO genera plus contrails) per [Tu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/). [Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978) lists CCSN as 30,000 images at 256×256, which is apparently after augmentation. Treat CCSN image counts with care.
- **ASGC:** all-sky fisheye camera at Muztagh, Xinjiang. 20,000 images at 460×460 px in 7 classes. Source: [Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978).
- **HBMCD:** all-sky imager at a China Meteorological Administration station. 25,118 images at 1358×1358 px, with 10 WMO genera plus a cloud-free class. Source: [Xu et al. 2026, AMT](https://amt.copernicus.org/articles/19/7745/2026/).
- **SWIMCAT:** 784 patches in 5 sky classes. It is mentioned in related work but not used in any transformer or VLM paper I found. Source: [Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821).

---

## Q1. Which transformer-based cloud classifiers since 2021 report top results, and by how much do they beat CNN baselines?

### Takeaway
Transformer and hybrid CNN-Transformer models report 93–98% accuracy on GCD, CCSN and the all-sky datasets ASGC and HBMCD. The cleanest controlled comparison is Li et al. 2022, where everything used the same pipeline and ImageNet pretraining. There a plain Swin-T beat the best CNN (EfficientNet-B0) by about 1.1–1.9 points, and the CNN+Swin hybrid beat it by about 2.8–3.1 points. Larger "wins" in other papers (for example 97.94% against a ResNet50 at 90.37% on GCD) come with different splits, heavy augmentation and paper-specific baselines. Baseline numbers for the same model on the same dataset vary by more than 15 points across papers, so cross-paper leaderboards are not trustworthy.

### Cited Findings

**Li, Qiu, Cao, Wu & Zhang (2022). "A Novel Method for Ground-Based Cloud Image Classification Using Transformer." *Remote Sensing* 14(16):3978. DOI [10.3390/rs14163978](https://doi.org/10.3390/rs14163978). Verified.**
- Model: the first 13 MBConv layers of EfficientNet-B0 extract local features and feed Swin-T (stages 2-2-6-2, shifted-window attention). The loss is cross-entropy plus center loss (λ=0.01). Swin was ImageNet-1K pretrained and trained with AdamW and cosine LR at 448×448 input. — [MDPI](https://www.mdpi.com/2072-4292/14/16/3978)
- Why a transformer: the authors argue that CNNs model global features poorly because convolution is local. They say the transformer's global modelling suits cloud images, where clouds can fill the whole frame or occupy only a small part of it. They describe this as, to their knowledge, the first transformer for ground-based cloud image classification. — [MDPI](https://www.mdpi.com/2072-4292/14/16/3978)
- Accuracy, hybrid / plain Swin-T / best CNN (EfficientNet-B0). The other baselines (ViT-B, ViT-L, ResNet, DenseNet, CloudNet, DeepCloud, CGAT) are in Table 8, which I could not read as text. — [MDPI](https://www.mdpi.com/2072-4292/14/16/3978)
  - ASGC (all-sky fisheye, 7 classes): 94.24 / 92.86 / 91.47
  - CCSN (11 classes): 92.73 / 91.06 / 89.97
  - GCD (7 classes): 93.57 / 92.38 / 90.48
- Hardest classes: on GCD the lowest recall was Sc (85.33%) and the lowest precision was Cb (89.49%). On ASGC both precision and recall were below 90% for Sc. Errors came from illumination making Sc look like Cb and from changes in viewpoint as clouds move. — [MDPI](https://www.mdpi.com/2072-4292/14/16/3978)

**Xu, Wu & Feng (2026). "CloudMViT: cloud classification using ground-based remote sensing imagery and a lightweight hybrid architecture." *Atmospheric Measurement Techniques* 19:7745–7763. DOI [10.5194/amt-19-7745-2026](https://doi.org/10.5194/amt-19-7745-2026). Verified, except that Table 11 (the baseline values) was an image.**
- Model: a hybrid built on MobileViT. It adds dual-pooling channel attention (ECA-DP), self-attention over 2×2 patches, depthwise-separable convolutions and "CloudGhost" channel compression. It has only 0.14 M parameters and 0.32 GFLOPs. — [AMT](https://amt.copernicus.org/articles/19/7745/2026/)
- Why this model: it targets deployment on edge devices. The INT8 version on an RK3588 board reached 94.79% on HBMCD, 4.02 points below the PC result. — [AMT](https://amt.copernicus.org/articles/19/7745/2026/)
- Results: 98.81% on HBMCD (all-sky imager, 10 genera plus clear) and 95.13% on GCD (macro-F1 94.17%). Ablation: MobileViT-S alone scored 89.83% on HBMCD and 89.30% on GCD, and adding ECA-DP raised these to 95.14% and 94.34%. SqueezeNet scored 88.84%. No ViT or Swin baselines were run. — [AMT](https://amt.copernicus.org/articles/19/7745/2026/)
- Data handling: GCD was cleaned from 19,000 to 12,000 images and then augmented to 60,000. HBMCD was augmented from 25,118 to 125,590 and split 4:1. — [AMT](https://amt.copernicus.org/articles/19/7745/2026/)

**Tu, Zhou, Han, Bao, Zhao & Hui (2025). "ALGA-DenseNet ground-based cloud classification network based on multi-scale features." *PLoS ONE* 20(10):e0333999. DOI [10.1371/journal.pone.0333999](https://doi.org/10.1371/journal.pone.0333999). Verified.**
- Model: a frozen DenseNet121 combined with a frozen pretrained ViT-B/16 used as a global feature extractor, joined by local/global attention (ALGA) and dynamic multi-head attention (DMA) modules. Of about 97.6 M parameters, only about 4.8 M (4.93%) are trainable. Training ran for 10 epochs. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- Results: 97.94% on GCD (re-split 70/20/10) and 97.25% on CCSN. GCD baselines in the same paper: DenseNet 85.87, ResNet50 90.37, AlexNet 89.65, VGG16 88.74, MobileNetV2 92.27, GoogLeNet 93.45. No ViT or Swin baseline was reported. Removing colour-jitter augmentation dropped GCD accuracy from 97.94% to 91.13%. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)

**Other transformer papers (snippet-only, not verified):**
- "CloudViT: A Lightweight Ground-Based Cloud Image Classification Model with the Ability to Capture Global Features" (2025) is a lightweight CNN-transformer hybrid. A snippet says it has trouble separating Cc from Ac and Cs from Ci/As "due to the high similarity of samples within these classes". The full text returned HTTP 403. — [ScienceDirect](https://www.sciencedirect.com/org/science/article/pii/S1546221825004552)
- "A ground-based cloud image classification method for photovoltaic power prediction based on Convolutional Neural Networks and Vision Transformer" (Engineering Applications of AI, 2025) is a CNN+ViT hybrid. I could not read its details. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0952197625015842)
- "Convective cloud identification in all-sky ground-based and satellite-based images using vision transformers" (Meteorology and Atmospheric Physics, 2026). A snippet says it compares Swin, ViT and DeiT for detecting Cb and towering Cu and that they beat older CNNs. The full text was paywalled, so I have no numbers. — [Springer](https://link.springer.com/article/10.1007/s00703-026-01191-2)
- MMST is a Swin-based multimodal model that adds meteorological sensor data. It reports 91.30% on MGCD (snippet). It is out of scope because it uses sensor fusion. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10180870/)
- ANALOGY (satellite, not ground cameras): "CloudViT: exploring cloud type classification with vision transformers in global satellite data" (ACP 2026) uses MODIS data, with ground observations supplying only the labels. — [ACP](https://acp.copernicus.org/articles/26/5447/2026/)

**Baseline numbers for the same dataset (GCD) disagree across papers. Verified:**
- ResNet-50: 81.00% in [Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821) (random 70/30 split) versus 90.37% in [Tu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/) (70/20/10 split with colour jitter).
- Frozen ImageNet ResNet50 with a new head and no augmentation: 73.5% on the official 10k/9k split, macro-F1 0.700 — [Bou Dagher et al. 2026](https://arxiv.org/html/2609.26631)
- EfficientNet-B0 fine-tuned at 448 px: 90.48% — [Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978)

### Inferences
- In the one controlled comparison (Li 2022), the transformer advantage is real but modest: about +1–2 points for plain Swin-T over the best CNN and about +3 points for the hybrid. Claims of +5 to +12 points elsewhere set the proposed model against weaker or differently trained baselines.
- Training choices (fine-tuning versus frozen backbone, input resolution, augmentation, split) move GCD accuracy by roughly 73% to 98%. That range is much larger than the gap between CNNs and transformers. For a hackathon team, fine-tuning a pretrained backbone with good augmentation matters more than the choice of architecture.
- Two in-scope papers use genuinely fisheye all-sky data: ASGC in Li 2022 and HBMCD in CloudMViT. Both report results at least as high as on GCD/CCSN, so transformers and hybrids appear to work on 180° fisheye inputs without special changes. Neither paper does fisheye-specific processing beyond resizing.
- Augmentation inflation is possible: CloudMViT reports augmenting HBMCD to 125,590 samples and then splitting 4:1. If the split came after augmentation, near-duplicates of the same image could sit in both train and test and inflate accuracy. The paper's wording suggests this order, but I could not confirm it.

### Gaps
- I could not read Li 2022 Table 8 (ViT-B/ViT-L and other baselines as text), CloudMViT Table 11, the CloudViT (2025) paper, or the convective-cloud ViT paper (2026, paywalled).
- I found no paper that benchmarks modern off-the-shelf backbones (ConvNeXt, Swin-V2, EVA, DINOv2-ViT) side by side under one protocol on GCD or CCSN.

---

## Q2. Are there papers using self-supervised or semi-supervised learning to cope with few labels on sky images?

### Takeaway
Yes, but there are few, and the gains are modest. On GCD, MoCo-style contrastive pretraining (Lv 2022) beat a supervised ResNet-50 by about 3.6 points at 70% labels, but never actually tested low-label regimes. On all-sky fisheye segmentation, DeepCluster or inpainting pretraining on about 286k unlabeled images beat ImageNet initialisation by 3.7 points of pixel accuracy (Fabel 2022, DLR/PSA). A German work-in-progress ViT foundation model for all-sky images (MAE + DINO + multi-view, about 147k images) beat ImageNet-pretrained ViT-B by only about 1–3 F1 points on 3 of 4 coarse classes (Ribouh 2025). A 2026 GCD benchmark found that simple semi-supervised pseudo-labeling and active learning give almost no gain over plain transfer learning.

### Cited Findings

**Lv, Li, Chen, Lu & Wang (2022). "Classification of Ground-Based Cloud Images by Contrastive Self-Supervised Learning." *Remote Sensing* 14(22):5821. DOI [10.3390/rs14225821](https://doi.org/10.3390/rs14225821). Verified.**
- Method: two stages. First, contrastive self-supervised pretraining (InfoNCE loss, a queue of 4096 negatives, a momentum encoder, explicitly "inspired by" MoCo) on a ResNet-50. Then fine-tuning on labelled GCD. The motivation is to "reduce the dependence on the number of labeled samples". — [MDPI](https://www.mdpi.com/2072-4292/14/22/5821)
- GCD results at a 70/30 random split (OA / AA / kappa): — [MDPI](https://www.mdpi.com/2072-4292/14/22/5821)
  - CSSL: 84.62 / 83.33 / 0.8093
  - ResNet-50: 81.00 / 76.59
  - VGG-19: 75.32
  - CloudNet: 75.58
  - BOMS: 61.76
- Best hyperparameters were temperature τ=0.5 and momentum m=0.999. The method is sensitive to them: τ=0.01 gave 82.02% and m=0.8 gave 80.78%. — [MDPI](https://www.mdpi.com/2072-4292/14/22/5821)
- Caveat: the paper runs no reduced-label experiments, and it does not say which or how many images were used for unlabeled pretraining. — [MDPI](https://www.mdpi.com/2072-4292/14/22/5821)

**Fabel, Nouri, Wilbert, Blum, Triebel, Hasenbalg, Kuhn, Zarzalejo & Pitz-Paal (2022). "Applying self-supervised learning for semantic cloud segmentation of all-sky images." *Atmospheric Measurement Techniques* 15:797–809. DOI [10.5194/amt-15-797-2022](https://doi.org/10.5194/amt-15-797-2022). Verified. This is segmentation, not image classification, but the camera is a 180° fisheye all-sky imager, the setup closest to the hackathon's.**
- Task: per-pixel classes clear sky / low / mid / high cloud layer. Camera: Mobotix Q25 fisheye at CIEMAT's Plataforma Solar de Almería. — [AMT](https://amt.copernicus.org/articles/15/797/2022/)
- Data: 286,477 unlabeled images for pretraining and only 770 labelled images (616 train / 154 validation). Pretext tasks were inpainting plus super-resolution, and DeepCluster. The model was a U-Net with a ResNet34 encoder. — [AMT](https://amt.copernicus.org/articles/15/797/2022/)
- Pixel accuracy / mIoU: self-supervised 85.8 / 80.5; ImageNet init 82.1 / 77.1; random init 78.3 / 72.1. The largest per-class gains were on mid- and high-layer clouds. — [AMT](https://amt.copernicus.org/articles/15/797/2022/)

**Ribouh, Behrens, Boschert & Zehner (2025). "A Self-Supervised Vision Foundation Model for All-Sky Imagery: Preliminary Validation of a Multi-View Self-Supervised Learning Framework." EnviroInfo 2025, *Lecture Notes in Informatics (GI)*, pp. 89–98. DOI [10.18420/env2025_07](https://doi.org/10.18420/env2025_07). Verified. Authors are from HSBI Minden and TH Rosenheim, Germany.**
- Data: four synchronised CMS Schreder ASI-16 fisheye all-sky imagers in Buttenwiesen, Germany. 146,932 unlabeled images were used for SSL training. — [GI Digital Library PDF](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)
- Method: the ViT encoder combines three objectives. MAE (75% masking) learns texture, DINO-style self-distillation learns semantics, and a cross-view consistency loss ties the four cameras together. A fisheye-aware static mask stops the model from learning the black border. — [GI PDF](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)
- Why ViT and SSL: global self-attention, because "the significance of a cloud in one part of the sky is often dependent on the conditions of the entire sky dome". ImageNet backbones "learn edges and object parts that have little to do with atmospheric optics". — [GI PDF](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)
- Classification test: 1,000 balanced images in 4 coarse classes (clear, partial, heavy, overcast), fine-tuned with a lightweight head at 224 px. Pretraining was only 250 of 400 epochs done. Per-class F1 for random init / ImageNet ViT-B / SSL: — [GI PDF](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)
  - Clear: 78.57 / 100.00 / 98.99
  - Overcast: 70.69 / 90.72 / 93.62
  - Heavy: 40.91 / 80.77 / 82.46
  - Partial: 38.24 / 82.83 / 83.87
- Inconsistency in the paper: it says 1,000 images but lists the split as 800 / 200 / 200. — [GI PDF](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)

**Bou Dagher, Bu-Dager & Zegarlinski (2026). "Label-Efficient Learning for Ground-Based Sky-Image Classification: A Benchmark of Transfer Learning, Active Learning, and Pseudo-Labeling on GCD." arXiv [2609.26631](https://arxiv.org/abs/2609.26631), 22 Sep 2026 (preprint). Verified.**
- Setup: frozen ImageNet ResNet50 with a new head (GAP, Dense 256, dropout), on the official GCD split, mean of 5 seeds. — [arXiv HTML](https://arxiv.org/html/2609.26631)
- Supervised accuracy by label fraction: — [arXiv HTML](https://arxiv.org/html/2609.26631)

  | Labels | Accuracy |
  |---|---|
  | 1% | 0.635 |
  | 3% | 0.699 |
  | 5% | 0.708 |
  | 10% | 0.715 |
  | 20% | 0.724 |
  | 40% | 0.730 |
  | 100% | 0.735 |

- Pseudo-labeling (τ=0.95) and uncertainty-based active learning were within about ±0.01 of supervised. Against a control matched for the number of updates, the pseudo-label gain was about zero or negative, for example −0.0018 at 40%. — [arXiv HTML](https://arxiv.org/html/2609.26631)
- Stated limitations: one frozen backbone, no augmentation, only GCD, no labelled validation set. — [arXiv HTML](https://arxiv.org/html/2609.26631)

**Other self-supervised work (snippet-only or adjacent):**
- "Let's Unleash the Network Judgment: A Self-Supervised Approach for Cloud Image Analysis" (*AI for the Earth Systems* 2(2), 2023). A snippet describes a joint-embedding self-distillation method trained on about 85,000 unlabeled all-sky images plus 400 labelled WSISEG images. Its results concern cloud cover, diurnal cycle, cloud-base height and label-free segmentation, not cloud-type accuracy. — [AMS journals](https://journals.ametsoc.org/view/journals/aies/2/2/AIES-D-22-0063.1.xml)
- ANALOGY (satellite): Geiss et al. (2023), "Self-Supervised Cloud Classification," *AIES* 3(1), DOI 10.1175/AIES-D-23-0036.1. Self-supervised CNN embeddings of marine low-cloud satellite imagery reach "comparable classification accuracy to supervised" models with very few labels. No numbers were on the OSTI page. — [OSTI](https://www.osti.gov/pages/biblio/2281413-self-supervised-cloud-classification)

### Inferences
- Pretrained initialisation matters most. Random-init ViT gave per-class F1 of 38–79 versus 81–100 for ImageNet init (Ribouh 2025), and random init was also clearly worst in Fabel 2022. Domain-specific SSL adds a further 1–4 points on top of ImageNet, which helps but is not decisive.
- A frozen ImageNet backbone with a linear-style head plateaus around 73% on GCD (Bou Dagher 2026). Fine-tuned models reach 90–98%. Frozen generic features are therefore a weak substitute for fine-tuning on cloud images. This matters for the "use a foundation model's frozen features" idea in Q3.
- With only about 200 labelled images per class (Ribouh 2025), an ImageNet-pretrained ViT-B fine-tuned on coarse sky classes already reaches F1 above 80 on every class. A hackathon team with a few hundred labels per class can expect a usable classifier from straightforward fine-tuning.

### Gaps
- No paper evaluated off-the-shelf DINOv2, MAE or CLIP features (linear probe or fine-tune) on GCD, CCSN or SWIMCAT. I searched specifically and found nothing.
- Lv 2022 never ran low-label experiments, so I found no published curve of contrastive SSL accuracy against label fraction for ground-based cloud types.
- Ribouh 2025 is a work in progress. Final results after full pretraining, and any release of weights, were not found.

---

## Q3. Has anyone benchmarked CLIP or VLMs (GPT-4V/4o, Gemini, Claude, LLaVA, Qwen-VL, etc.) on ground-based cloud-type classification, zero-shot or few-shot? How do they compare with supervised models?

### Takeaway
I found exactly one cloud-specific VLM benchmark, Cerentini et al. 2025. It is small: 45 horizon-camera images (not fisheye), 4 coarse WMO groups, judged by another LLM. The best models scored about 69–72% "class accuracy": Claude 3.5 Sonnet 71.67, Grok Vision Beta 70.00, GPT-4o 68.89. Small open models did worse: Qwen-VL-7B 50.56 and Gemini 2.0 Flash Lite 45.56. By my arithmetic, always guessing "all four present" would score about 53%. Recall on low-coverage images often fell to 0–12.5%. I found no study of zero-shot CLIP or VLMs on GCD, CCSN, SWIMCAT or any fisheye all-sky cloud-type dataset. The general evidence (the CLIP paper) points the same way: zero-shot CLIP is weak on specialised imagery (EuroSAT 59.6% zero-shot versus 98.1% linear probe for the same model). Fine-tuned supervised cloud classifiers report 93–98% on 7–11 class datasets. A small VLM used zero-shot is very unlikely to replace a trained classifier. Using its image encoder as a frozen or fine-tuned backbone is the defensible way to use it.

### Cited Findings

**Cerentini, Arrais, Juncklaus Martins, Mantelli Neto, da Luz & von Wangenheim (2025). "Evaluating Vision-Enabled LLMs: a Comparative Study on Cloud Detection using Horizon Camera Imagery." *International Journal of Advanced Remote Sensing and GIS* 13(1):3557–3569, published 9 Apr 2025. No DOI listed. Authors are from UFSC and INPE, Brazil. Verified from the full-text PDF.**
- Data: a curated subset of 45 images from Clouds-1500, which has 1,500 images at 2592×1944 from ground cameras aimed at the horizon (not fisheye) at UFSC in Brazil, collected 2021–2023. The classes are 4 coarse WMO groups: Cirriform, Cumuliform, Stratiform, Stratocumuliform. — [journal page](https://cloudjl.com/index.php/RemoteSensing/article/view/72); [PDF](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)
- Image selection: 3 images for each of the 15 combinations of classes. Two have high coverage of the class and one has low coverage. — [PDF](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)
- Protocol: zero-shot, accessed through OpenRouter. The prompt asks the model to identify clouds, classify them by WMO type, give their location and coverage, and describe visual characteristics. A second LLM ("Gemini 2.0 flash thinking exp") with the BAML library turns the answers into JSON and scores them true/false against the mask-derived ground truth, "being lenient in cloud coverage and position". — [PDF](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)
- Table 1, accuracy for Class / Position / Coverage: — [PDF](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)

  | Model | Class | Position | Coverage |
  |---|---|---|---|
  | Claude 3.5 Sonnet | 71.67 | 66.11 | 63.33 |
  | Grok Vision Beta | 70.00 | 62.22 | 58.89 |
  | GPT-4o | 68.89 | 62.22 | 61.67 |
  | GPT-4o mini | 68.89 | 58.89 | 48.89 |
  | Gemini 2.0 Pro | 62.78 | 55.0 | 51.67 |
  | LLaMA 3.2 11B Vision | 62.78 | 53.33 | 43.89 |
  | Pixtral 12B | 62.22 | 56.11 | 43.33 |
  | Gemini Pro 1.5 | 61.11 | 61.67 | 55.0 |
  | Pixtral Large | 61.11 | 48.89 | 48.33 |
  | Claude 3 Haiku | 60.56 | 50.0 | 46.67 |
  | Gemini Flash 1.5 | 60.0 | 60.56 | 52.78 |
  | Qwen VL 72B | 60.0 | 55.56 | 51.11 |
  | Qwen VL Plus | 60.0 | 54.44 | 47.78 |
  | Nova Lite / Nova Pro | 59.44 | 54.44 | 50.0 / 51.11 |
  | LLaMA 3.2 90B Vision | 57.78 | 52.78 | 38.33 |
  | Qwen VL 7B | 50.56 | 49.44 | 41.11 |
  | Gemini 2.0 Flash Lite | 45.56 | 45.0 | 41.67 |

- Table 2 (recall on high- vs low-coverage images per class) shows sharp collapses on harder images: — [PDF](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)
  - Claude 3.5 Sonnet, Stratiform: 68.75 high → 12.5 low
  - Gemini Pro 1.5, Stratiform low-coverage: 0.0
  - Qwen VL 7B, Cirriform: 0.0 (both high and low)
  - Pixtral 12B was the most consistent, at 100 in most cells.
- Authors' framing: the abstract says leading models "exhibited accuracy drops of 30–50%" in low-coverage cases and that effectiveness "depends on task complexity, model architecture, and domain-specific adaptations". — [journal page](https://cloudjl.com/index.php/RemoteSensing/article/view/72)
- Authors' future work: compare newer LLMs, other structured-output libraries and other prompts, and use more images. — [PDF](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)
- The paper includes no supervised baseline.

**General evidence on CLIP zero-shot vs linear probe in specialised domains (not clouds). Radford et al. (2021), "Learning Transferable Visual Models From Natural Language Supervision," ICML 2021, arXiv [2103.00020](https://arxiv.org/abs/2103.00020). Verified from the PDF tables.**
- EuroSAT (10-class satellite land use), best model ViT-L/14@336px: zero-shot 59.6% versus 98.1% for a linear probe on the same CLIP features (Tables 11 and 10). CLIP RN50 zero-shot was 41.1%. — [arXiv](https://arxiv.org/abs/2103.00020)
- DTD (texture recognition, a useful analogue because cloud typing relies heavily on texture), same model: zero-shot 55.7% versus linear probe 83.0%. RESISC45: zero-shot 71.7% versus linear probe 94.9%. — [arXiv](https://arxiv.org/abs/2103.00020)
- Figure 5: on EuroSAT, zero-shot CLIP is 37.1 points below a linear probe on ResNet-50 features, the largest deficit of the 27 datasets. — [arXiv](https://arxiv.org/abs/2103.00020)
- Figure 7: "Flowers102 and EuroSAT underperform one-shot models". On these datasets a linear classifier trained on one labelled example per class beats zero-shot prompting. — [arXiv](https://arxiv.org/abs/2103.00020)
- The authors write that zero-shot CLIP "is quite weak on several specialized, complex, or abstract tasks such as satellite image classification". They also found that prompts naming the domain help, using variants of "a satellite photo of a {label}". — [arXiv](https://arxiv.org/abs/2103.00020)

**Other general / analogy evidence (snippet-only):**
- ANALOGY (satellite cloud presence): zero-shot CLIP reached a true-positive rate of at least 0.9 for clouds, but "consistently struggled with detecting cloud-free images". Fine-tuned variants were also tested. — [arXiv 2308.00541](https://arxiv.org/abs/2308.00541)
- GENERAL (ImageNet): a 2026 preprint finds GPT-4o is the strongest MLLM as an image classifier, at about 76% on re-annotated ImageNet labels, still below supervised models. — [arXiv 2603.06578](https://arxiv.org/html/2603.06578)

### Inferences
- **Chance level in Cerentini et al.** This is my own arithmetic from Table 1 and Table 2, not stated by the authors.
  - All Class scores are multiples of 1/180, for example 71.67 = 129/180. That fits 45 images × 4 classes = 180 present/absent judgements.
  - Table 2 denominators (16 high-coverage and 8 low-coverage per class) imply each class is present in 24 of the 45 images.
  - A trivial "all four classes are present" answer would therefore score 96/180 ≈ 53.3%.
  - So the best frontier VLMs are only about 15–18 points above a trivial baseline on a coarse 4-group task, and small open models (Qwen-VL-7B at 50.6%, Gemini 2.0 Flash Lite at 45.6%) are at or below it.
- **Hackathon implication.** The task has 180° fisheye images and probably finer classes than 4 coarse groups. A small VLM used zero-shot, as a drop-in classifier, should be expected to do much worse than a fine-tuned CNN or ViT, which reach 90–98% on 7–11 classes in the papers above. Evidence on the two task types is not directly comparable (different data, classes and metrics), so this is an inference, not a measured head-to-head result.
- **Better ways to use a VLM, in order of evidence:**
  1. Use the CLIP/SigLIP/DINOv2 image encoder as a backbone and train a linear probe or fine-tune it on the labelled sky images. The CLIP paper shows a linear probe closes most of the zero-shot gap on specialised data (59.6% → 98.1% on EuroSAT).
  2. Use a VLM for weak labelling or for explaining predictions, not as the final classifier.
  3. Few-shot prompting with example images: no cloud-specific evidence exists, so this is untested.
- **Bias in the benchmark.** The Cerentini benchmark is graded by another LLM with lenient matching. That may inflate or add noise to scores, and the authors do not measure judge reliability.
- **Fisheye specifics.** Fisheye distortion, the black circular border and sun glare are absent from typical web training images. These are plausible extra failure modes for zero-shot VLMs, but no study measures them.

### Gaps
- No study evaluates zero-shot or few-shot CLIP, SigLIP, LLaVA, Qwen-VL, GPT-4o, Gemini or Claude on GCD, CCSN, SWIMCAT, MGCD or any fisheye all-sky cloud-genus dataset. I searched several phrasings.
- No study tests prompt learning (CoOp/MaPLe) or LoRA fine-tuning of VLMs on ground-based cloud images.
- No published comparison of a VLM against a supervised model on the same cloud test set exists.
- I found no evidence on newer VLMs (for example Qwen2.5/3-VL, Gemini 2.5, Claude 4.x) for cloud typing.

---

## Q4. Any few-shot, domain-adaptation or cross-dataset generalisation studies (train on one dataset, test on another)?

### Takeaway
I found essentially none for 2021–2026 that use transformers or foundation models on ground-based sky images. Every recent transformer paper trains and tests separately on each dataset. CloudMViT and ALGA-DenseNet both call this "generalisation", but neither runs a true cross-dataset test. The only explicit cross-domain study of ground-based cloud classification I found predates 2021. Every few-shot cloud study I found uses non-ground-based imagery.

### Cited Findings
- CloudMViT was "transferred to the GCD dataset for training and validation", meaning retrained on GCD. It did not train on HBMCD and test on GCD. — [AMT 2026](https://amt.copernicus.org/articles/19/7745/2026/)
- ALGA-DenseNet trained separately on CCSN and called this "good generalizability and adaptability". It did not test across datasets. — [PMC 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- Fabel et al. state their results come from a single camera at one site and that generalisation to other cameras was not tested. — [AMT 2022](https://amt.copernicus.org/articles/15/797/2022/)
- Ribouh et al. build view-invariance into pretraining with a cross-view consistency loss across 4 co-located cameras. This is the only work found that targets robustness to camera differences. No cross-site test is reported. — [GI 2025](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)
- Pre-2021, out of date range: "Cross-Domain Ground-Based Cloud Classification Based on Transfer of Local Features and Discriminative Metric Learning" (*Remote Sensing* 10(1):8, 2018). It notes that images from different cloud databases vary widely in appearance, that handcrafted features (LBP, CLBP, BoW) adapt poorly across domains, and that accuracy depends on how many target-domain images are included. — [MDPI DOI](https://doi.org/10.3390/rs10010008)
- ANALOGY (not ground-based, snippet-only): a TU Delft MSc thesis on few-shot classification of meso-scale cloud formations pretrains an encoder with cosine, supervised-contrastive and Barlow Twins objectives, then applies a prototypical-network head on the target set. — [TU Delft repository](https://repository.tudelft.nl/file/File_b430b42f-144f-4ab6-830e-2b0c2e6e9726)

### Inferences
- Reported in-dataset accuracies of 93–98% probably overstate how a model performs on a new camera, site or season. This includes the hackathon's own 180° camera if a team pretrains on GCD or CCSN. The pre-2021 cross-domain study and the single-site caveats in Fabel and CloudMViT support caution.
- For the hackathon, the practical consequence is that fine-tuning on the hackathon's own camera images is necessary. Public datasets with different cameras and lenses (GCD/CCSN are mostly normal-lens photos, ASGC/HBMCD are fisheye) should be treated as pretraining or augmentation sources, not as substitutes.

### Gaps
- I found no 2021–2026 unsupervised or source-free domain-adaptation paper for ground-based cloud-type classification.
- I found no few-shot (N-way K-shot) benchmark on ground-based sky images, and no CLIP few-shot linear-probe study on cloud genera.

---

## Q5. Limitations stated by the authors

### Takeaway
The same limitations recur across papers:
- confusion between visually similar genera (Sc vs Cb/Ns, Ac vs Cc/Ci, Cs vs Ci/As)
- illumination and viewpoint effects
- the weak "mixed" class
- single-site, single-camera data
- missing height cues, since cloud genus partly depends on altitude
- for VLMs, collapse on low-coverage or thin-cloud images

### Cited Findings
- **Li 2022 (Swin hybrid):** Sc is confused with Cb because of illumination, and viewpoint changes as clouds move cause errors. Future work is "various improvements for Transformer". — [MDPI](https://www.mdpi.com/2072-4292/14/16/3978)
- **Lv 2022 (contrastive SSL):**
  - Deep models are slow to train compared with BOMS.
  - Classes C5 (Sc/St/As) and C6 (Cb/Ns) are often confused, with 219 and 225 errors.
  - Mixed clouds have the lowest F1, 0.7072.
  - Some images are "hard even for experts".
  - Future work: the "extremely insufficient" label case.
  - [MDPI](https://www.mdpi.com/2072-4292/14/22/5821)
- **CloudMViT 2026:**
  - Ac and Ci are hard to separate under background clouds or noise.
  - The model needs "more diverse and large-scale data".
  - INT8 quantisation hurts high-frequency texture classes: Cc recall fell from 97.39 to 87.06, Sc from 98.98 to 93.02.
  - Future work: multispectral or multimodal fusion.
  - VLMs and foundation models are not mentioned.
  - [AMT](https://amt.copernicus.org/articles/19/7745/2026/)
- **ALGA-DenseNet 2025:**
  - Not validated on fog, haze or transitional states.
  - The single "Mixed" label means no multi-label output.
  - Fixed viewpoint.
  - The GCD taxonomy groups by visual similarity, not by formation mechanism.
  - Strong colour augmentation may hide physically meaningful colour cues.
  - [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)
- **Fabel 2022:**
  - Mid-layer clouds score lowest because adjacent layers get confused, and high clouds are sometimes missed.
  - Thin low clouds in twilight, distant clouds near the horizon (low resolution at low elevation in fisheye images) and textureless stratus overcasts are hard.
  - Single camera; code is proprietary and data available on request.
  - [AMT](https://amt.copernicus.org/articles/15/797/2022/)
- **Ribouh 2025:** pretraining was incomplete (250 of 400 epochs) when results were reported, the classification set is small (1,000 images, 4 coarse classes), and the data covers only some seasons. — [GI](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)
- **Cerentini 2025 (VLMs):** 30–50% accuracy drops on low-coverage images, results depend heavily on the model, and future work needs more images, newer models and other prompts. — [journal page](https://cloudjl.com/index.php/RemoteSensing/article/view/72)
- **Bou Dagher 2026:** single frozen backbone, no augmentation, only GCD, simple active-learning and semi-supervised baselines, no validation set, no class weighting. — [arXiv](https://arxiv.org/html/2609.26631)
- **Context (pure CNN, out of scope, snippet-only):** Kopeć et al. (QJRMS 2024) reached 97.4% on 4 common genera but about 80% on 7 genera, with Sc/Ns confusion. They note that cloud height, not visible in a single image, is "a critical indicator" for separating some genera. — [Wiley QJRMS](https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.4865)

### Inferences
- The confusions that recur (Sc vs Cb/Ns, Ac vs Cc vs Ci, Cs vs As) are physically hard. Even experts rely on height and time evolution to separate them. Any model, transformer or VLM, will probably plateau on these classes. Teams should expect most errors there and could consider merging classes if the hackathon's metric allows.
- No 2021–2026 paper reports calibration, per-class uncertainty or robustness to sun glare, rain drops or dirt on the lens. These issues are typical of real fisheye all-sky cameras.

### Gaps
- I could not access the full limitations sections of the 2025 CloudViT (CMC) paper or the 2026 convective-cloud ViT paper.
- I found no author-stated analysis of failure modes specific to fisheye distortion in transformer classifiers.
