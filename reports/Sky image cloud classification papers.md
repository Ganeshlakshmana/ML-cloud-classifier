# Fine-tuned networks still outclass VLMs at cloud typing

The best 2021–2026 research on classifying cloud types from ground-based sky cameras settles on one recipe. Take an image network pretrained on everyday photos and fine-tune it on labelled sky images, and it reaches **roughly 90–98% accuracy on coarse 7–11-class datasets**. That includes true 180° fisheye sets such as MGCD (98.15%, CloudRVE, 2024) and HBMCD (98.81%, CloudMViT, 2026). Those headline numbers, however, measure evaluation protocol as much as scientific progress. The same ResNet50 on the same GCD dataset scores anywhere from **73.5% to 90.4%** depending on how the data was split and how the model was trained. The one controlled CNN-versus-transformer comparison found only a **1–3 point** edge. Several top results augment or re-pool images before splitting them, which can put near-copies of one photo on both sides of the train/test line. Older studies that re-tested on randomly drawn new images saw accuracy fall by about 20 points. Trained meteorologists match a gold standard only **55–65%** of the time on fine-grained cloud classes. Near-perfect benchmark scores therefore reflect coarse, merged classes and favourable splits, not a solved problem.

On the VLM question the evidence is thin but points one way. The only cloud-specific benchmark put the best frontier models at **~69–72%** on four coarse cloud groups, about 15–18 points above a trivial "every class is present" answer. Small open models such as Qwen-VL-7B (50.6%) landed at or below that trivial level. A small VLM used zero-shot will not replace a trained classifier, though its image encoder is a sensible backbone. The open gaps persist because expert labels are costly and disputed, every camera differs, data access is restricted, and journals reward new architectures over better evaluation. Those gaps are: saturated benchmarks from a few Chinese and Singaporean sites, incompatible label schemes, single-label treatment of mixed skies, no cross-camera tests, untested glare, twilight and fog, unused time sequences, and no VLM test on fisheye data. For the hackathon, the literature points to five habits: split validation by day, fine-tune a standard pretrained backbone, mask the fisheye border, report macro-F1 with a confusion matrix, and pitch an honest, leakage-free number.

## Five small benchmarks anchor a field that reports 95–98%

Nearly every method paper since 2021 trains and tests on one of five public benchmarks, built by one group in Singapore and three in China. A 2024 survey counted **72 open sky-image datasets, of which only 13 suit cloud classification**. It found most of them gated behind email requests or signed agreements that generally forbid commercial use ([Nie et al. 2024](https://arxiv.org/html/2211.14709v2)). Not all of them look like a 180° fisheye frame. CCSN consists of ordinary photos with trees and mountain peaks in the background. SWIMCAT is small square patches cut out of whole-sky images. GCD's camera type is not clearly documented. The genuinely hemispherical sets are MGCD and its sibling GRSCD, HBMCD, ASGC and the openly licensed DeepSky.

| Dataset | Camera and geometry | Size and labels | Reported accuracy range | Relevance to 180° fisheye |
|---|---|---|---|---|
| [SWIMCAT](https://malea.winkler.site/swimcat.html) (Singapore, 2015) | 125×125 patches cropped from whole-sky images | 784 patches, 5 visual classes (not WMO genera) | ~95–98.6% | Saturated sanity check; patches, not full frames |
| [CCSN](https://github.com/upuil/CCSN-Database) (China, 2018) | Ordinary camera photos with ground clutter | 2,543 images, 10 WMO genera + contrail | 90.7–97.7% | Different geometry; backgrounds hurt models |
| [MGCD](https://www.mdpi.com/2072-4292/12/3/464) / GRSCD (Tianjin, 2020) | 180° fisheye, 1024×1024, plus temperature, humidity, pressure, wind | 8,000 images each, 7 merged classes | 88–98% | Closest public analogue; MGCD's official split is time-ordered |
| [GCD](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/) (9 Chinese provinces, 2021) | 512×512; camera type unclear | 19,000 images (a cleaned 12,000 subset in some papers), 7 merged classes, imbalanced | 73.5–97.9% | Least saturated; widest spread of protocols |
| [HBMCD](https://amt.copernicus.org/articles/19/7745/2026/) (Chinese met-service station, 2021) | Whole-sky imager | 25,118 images, 10 WMO genera + no cloud | 92.4–98.8% | Largest set that follows the WMO genera |
| [ASGC](https://www.mdpi.com/2072-4292/14/16/3978) (Muztagh, Xinjiang) | All-sky fisheye, 460×460 | 20,000 images, 7 classes | 91.5–94.2% | Fisheye test bed for transformers |
| [DeepSky](https://zenodo.org/records/8208505) (Greek group, 2023) | All-sky images over two years | >7,000 images, 7 categories | Not benchmarked in these sources | Open CC BY 4.0 licence |

Two facts about this table shape everything that follows. First, three of these benchmarks are effectively **saturated**, meaning top scores are so close to 100% that new methods can barely be told apart. HBMCD results crept from 97.35% to 98.45% to 98.81% across successive papers ([Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/)). A reviewer of a 2024 MGCD paper called the step "from 96-97% accuracy to 98%" "relatively marginal" ([AMT peer review](https://amt.copernicus.org/articles/17/979/2024/amt-17-979-2024-discussion.html)). Only GCD on its official split and fine-grained tasks still separate methods. Classifying WMO cloud *species* rather than genera yields F1 scores of just **49–79%** ([Kopeć et al. 2026](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/)).

Second, the datasets disagree about what a "class" is. The World Meteorological Organization defines ten cloud genera, subdivided into species and varieties ([WMO Cloud Atlas](https://cloudatlas.wmo.int/en/principles-of-cloud-classification.html)). CCSN and HBMCD use those ten genera plus one extra class. MGCD, GRSCD and GCD descend from a 2010 seven-class scheme for whole-sky imagers ([Heinle et al. 2010](https://amt.copernicus.org/articles/3/557/2010/)). That scheme merges look-alike genera into seven classes:

| Class | Genera merged into it |
|---|---|
| Cumulus | cumulus |
| Altocumulus + cirrocumulus | altocumulus, cirrocumulus |
| Cirrus + cirrostratus | cirrus, cirrostratus |
| Clear sky | none |
| Stratocumulus + stratus + altostratus | stratocumulus, stratus, altostratus |
| Cumulonimbus + nimbostratus | cumulonimbus, nimbostratus |
| Mixed | catch-all for skies with several types |

SWIMCAT uses five purely visual categories such as "veil" and "patterned". A Vienna group uses the 30-class synoptic (SYNOP) weather-report code with up to three labels per sky ([EMS2025 abstract](https://meetingorganizer.copernicus.org/EMS2025/EMS2025-439.html)). The merges have a physical logic. Several genus pairs differ mainly in altitude, which a single camera image cannot show, and Polish researchers call cloud height "a critical indicator" for separating some genera ([Kopeć et al. 2024](https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.4865)). The result is that a score on one dataset cannot be compared with a score on another.

## Fifteen papers map the 2021–2026 state of the art

The papers below fall into three camps. The first races for accuracy with new supervised architectures. The second tries to need fewer labels, or adds weather-station data. The third questions the task itself: whether one label per image makes sense, and whether the labels can be trusted. Here is a short decoder for the jargon used throughout.

| Term | Plain meaning |
|---|---|
| CNN (convolutional neural network) | The classic image-recognition network. It slides small filters over the image to detect edges, then textures, then shapes. ResNet, DenseNet, EfficientNet, VGG, RepVGG and MobileNet are CNN families. |
| Transformer, ViT, Swin | A newer design that cuts the image into patches and lets every patch "attend" to every other patch. It can relate a cloud on one side of the sky to the other. Swin is a transformer that attends within shifting local windows. |
| Pretrained (on ImageNet) | The network first learned from a huge collection of everyday labelled photos, and that general visual knowledge is reused. |
| Fine-tuning vs frozen features ("linear probe") | Fine-tuning keeps training the pretrained network on your cloud images. A frozen backbone keeps those weights fixed and trains only a small classifier on top. |
| Self-supervised learning (SSL) | Pretraining on unlabelled images with a puzzle task, such as filling in masked patches, so expensive labels are needed only at the end. |
| Data augmentation | Creating extra training images by rotating, flipping or colour-shifting real ones. |
| Data leakage | Near-copies of test images sneak into training, so the score overstates how the model does on genuinely new data. |
| Accuracy vs macro-F1 | Accuracy is the share of images classified correctly. Macro-F1 averages a per-class score, so rare classes count as much as common ones. |
| VLM, CLIP | A vision-language model (GPT-4o, Claude, Qwen-VL) takes an image plus a text prompt and answers in text. CLIP is a paired image/text encoder that can classify by matching images to label descriptions. "Zero-shot" means no training on your labels. |

| Paper | Data and camera | Model in one line | Headline result | Read with care because |
|---|---|---|---|---|
| [Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978), *Remote Sensing* | GCD, CCSN, ASGC (fisheye) | EfficientNet-B0 front end + Swin-T transformer | 93.57% GCD, 94.24% ASGC | Cleanest CNN-vs-transformer test: +1–3 pts |
| [Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570) (ICN), *Applied Sciences* | MGCD (fisheye), NRELCD (all-sky) | ResNet50 + VGG16 with fisheye-aware attention | 90.08% MGCD, 95.60% NRELCD | Time-ordered splits; ~2 pts over ResNet50 |
| [Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821), *Remote Sensing* | GCD | Contrastive self-supervised ResNet-50 | 84.62% vs 81.00% supervised | Random split; no reduced-label test |
| [Fabel et al. 2022](https://amt.copernicus.org/articles/15/797/2022/), *AMT* | 286k unlabelled + 770 labelled fisheye images, Spain | Self-supervised U-Net segmentation | 85.8% vs 82.1% pixel accuracy | Per-pixel cloud layers, not image classes |
| [Li et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/) (CloudDenseNet), *Sensors* | GCD, HBMCD, CCSN | DenseNet121 + attention + focal loss | 93.43% / 92.35% / 90.70% | Augmented before splitting |
| [Wei et al. 2023](https://www.mdpi.com/1424-8220/23/9/4222/htm) (MMST), *Sensors* | MGCD images + weather data | Swin transformer + weather branch | 88.22% → 91.30% with weather | Images shrunk from 1024 to 256 px |
| [Kim et al. 2023](https://amt.copernicus.org/articles/16/5403/2023/), *AMT* | 180° fisheye, Korea, day and night | CNN estimating cloud cover (0–10 tenths) | 0.92 accuracy; beats satellite and ceilometer | Cloud cover, not type |
| [Shi et al. 2024](https://amt.copernicus.org/articles/17/979/2024/) (CloudRVE), *AMT* | MGCD, GRSCD (fisheye) | RepVGG + fisheye-aware attention | 98.15% / 98.07% | Reviewers: marginal gain, unclear ground truth |
| [Hernández-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933), *Sensors* | 4,500 fisheye images, Gran Canaria, 3 classes | Off-the-shelf EfficientNet / ResNet | 97.56–98.09% (5-fold cross-validation) | All backbones within ~0.8 pt |
| [Tu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/) (ALGA-DenseNet), *PLoS ONE* | GCD, CCSN | Frozen DenseNet121 + frozen ViT + attention | 97.94% / 97.25% | Re-pooled official split; single run |
| [Ribouh et al. 2025](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content), EnviroInfo | 147k unlabelled fisheye images, 4 cameras, Germany | Self-supervised ViT "foundation model" | +1–3 F1 over ImageNet ViT on 3 of 4 classes | Unfinished pretraining; 4 coarse classes |
| [Rosenberger et al. 2025](https://imgw.univie.ac.at/en/about-us/staff/detailed-view-ucris/pure/ede67678-5eec-4a64-a3e2-1ca4378b6693/show/publ/Pure), *Earth and Space Science* | Vienna, 30 SYNOP classes, multi-label | Ensemble of 10 ResNets | Ensemble beats best single network in every class | Noisy observer labels |
| [Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/) (CloudMViT), *AMT* | HBMCD (whole-sky), GCD | 0.14M-parameter MobileViT hybrid | 98.81% / 95.13%; 94.79% on an edge board | Augmented before 4:1 split |
| [Bou Dagher et al. 2026](https://arxiv.org/abs/2609.26631), arXiv | GCD official split | Frozen ResNet50 + pseudo-labels / active learning | 73.5% plateau; 63.5% with 1% of labels | Frozen backbone, no augmentation |
| [Kopeć et al. 2026](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/), preprint | Polish observer photos | CNNs vs transformers, hierarchical | Species F1 49–79% | Ordinary cameras, not fisheye |

### Supervised networks push coarse-class accuracy toward 98%

**Li, Qiu, Cao, Wu and Zhang (2022)** built what they describe as the first transformer for ground-based cloud images. Their argument is that a CNN sees only local neighbourhoods, while a cloud can fill the whole frame or occupy a small corner, so a network that relates distant parts of the sky should help. They used the first layers of EfficientNet-B0 to pick up fine texture and fed the result into a Swin-T transformer that reasons over the whole sky. The network took 448×448 inputs and was tested on GCD, CCSN and ASGC, a 20,000-image fisheye set from Xinjiang. Every model shared one pipeline and ImageNet pretraining, which makes this the cleanest CNN-versus-transformer comparison in the literature. The hybrid scored **93.57% on GCD, 92.73% on CCSN and 94.24% on fisheye ASGC**. Plain Swin-T beat the best CNN by 1.1–1.9 points, and the hybrid beat it by 2.8–3.1 ([Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978)). Errors concentrated on stratocumulus, which under some lighting looks like cumulonimbus.

**Zhu et al. (2022), "ICN"**, ran two well-known CNNs side by side. ResNet50 supplied deep "what is it" features and VGG16 supplied fine early detail, and their votes were merged with weights that compensate for class imbalance. The fisheye-specific trick was an attention add-on that uses max-pooling as well as average-pooling, so the black corners outside the fisheye circle do not swamp the signal. On MGCD (180° fisheye, official 4,000/4,000 split) it reached **90.08% versus 88.05% for plain ResNet50**. On NRELCD, a 15,450-image all-sky set from the US National Renewable Energy Laboratory split chronologically 70/30, it reached **95.60% versus 94.04%** ([Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570)). A two-point gain over a plain backbone, measured on time-ordered splits, is one of the more trustworthy numbers in this field.

**CloudDenseNet (Li et al. 2023)** began by testing nine standard backbones on SWIMCAT. DenseNet121 scored best (95.51%) and reuses features efficiently, so the authors kept it. They then added squeeze-and-excitation attention, a modified convolution, a new classifier head and focal loss, a loss function that gives more weight to hard and rare examples. The 8.73-million-parameter model scored **93.43% on GCD, 92.35% on HBMCD and 90.70% on CCSN**, about five points above the paper's own DenseNet121 baseline ([Li et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)). Two caveats temper this. The authors balanced GCD by capping and augmenting classes to 21,000 images *before* a 3:1:1 split, so augmented copies of one photo may sit on both sides. Their re-trained baselines also look weak: EfficientNet-B7 scored 83.12%, below DenseNet121.

**CloudRVE (Shi et al. 2024)** holds the top fisheye number. It is built on RepVGG, a CNN that trains with several parallel branches for rich detail and then mathematically folds them into one fast path for deployment. The team added an attention module designed to "ignore the black invalid area" of fisheye frames, plus a warm-up learning-rate schedule. On the two Tianjin 180° datasets it scored **98.15% on MGCD and 98.07% on GRSCD**, 2.58 points above plain RepVGG ([Shi et al. 2024](https://amt.copernicus.org/articles/17/979/2024/)). Reviewers were unimpressed. One called the gain "relatively marginal", asked whether MGCD and GRSCD share images, and asked "'Accuracy' respect to what?" The paper was published as is ([AMT peer review](https://amt.copernicus.org/articles/17/979/2024/amt-17-979-2024-discussion.html)). Its RepVGG baseline (95.57%) also sits 7.5 points above ICN's ResNet50 (88.05%) on the "same" MGCD. A gap that size between two standard backbones more plausibly reflects different splits and training recipes than better architecture.

**Hernández-López, Travieso-González and Ajali-Hernández (2024)** is the study closest to the TU Berlin setting. It asks how far off-the-shelf transfer learning goes on a 180° fisheye camera in Gran Canaria: 4,500 images in three classes (clear, partly cloudy, cloudy), shrunk to 200×200 pixels. The authors fine-tuned ImageNet-pretrained EfficientNet B0–B7, EfficientNetV2 and ResNet-50/101 with a simple classifier head. Rarely for this field, they used 5-fold cross-validation and reported the spread across folds. The best models, EfficientNetV2-B1/B2, scored **98.09% ± 0.34**, and ResNet-50 scored **97.56% ± 0.42**. Every backbone landed within about 0.8 points of the others ([Hernández-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)). Under a fair protocol, the choice of backbone barely mattered. The authors also warn that comparisons with other studies would need identical data.

**ALGA-DenseNet (Tu et al. 2025)** reports the highest GCD number. It freezes two large pretrained networks, DenseNet121 for local texture and a ViT-B/16 transformer for global context. On top it trains attention and multi-scale convolution modules, which amount to only about 4.8 million of its 97.6 million parameters. It reported **97.94% on GCD and 97.25% on CCSN** ([Tu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)). Its ablations are instructive for a newcomer: removing colour-jitter augmentation alone dropped GCD accuracy to 91.13%, a bigger swing than most architecture changes. The evaluation, however, merged GCD's official 10,000/9,000 split and re-split it 70/20/10, trained for 10 epochs in a single run, and reported no variance. The result therefore cannot be compared with official-split numbers.

**CloudMViT (Xu, Wu and Feng 2026)** targets edge devices. It is a MobileViT hybrid with only **0.14 million parameters**. A dual-pooling attention module suppresses plain sky and sharpens cloud edges, and was worth 5.31 points in ablation. The model reported **98.81% on HBMCD** (whole-sky imager, 10 WMO genera plus clear) and **95.13% on GCD**. After compression to 8-bit integers (INT8) it ran at **21.58 frames per second on a small RK3588 board at 94.79% accuracy** ([Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/)). Compression hurt finely textured clouds most: cirrocumulus recall fell from 97.39% to 87.06%. The protocol is the weak point. The authors augmented HBMCD from 25,118 to 125,590 images and then split 4:1, and their 25,118-image test set is exactly 20% of the augmented total. Rotated or recoloured copies of one photo may therefore appear in both training and test.

### Self-supervision and weather data add a few points, not a leap

Self-supervised learning tries to escape the labelling bottleneck by learning from unlabelled sky images first.

**Lv et al. (2022)** applied MoCo-style contrastive pretraining to a ResNet-50 before fine-tuning on GCD. In contrastive pretraining, the network learns to recognise two altered copies of the same image as a pair. The method scored **84.62% versus 81.00%** for plain supervised training on a random 70/30 split. However, the paper never tested the low-label setting it was designed for, and it did not say which images were used for pretraining ([Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821)).

**Fabel et al. (2022)**, from the German Aerospace Center, worked on a fisheye camera at the Plataforma Solar de Almería in Spain. They pretrained on **286,477 unlabelled images** and fine-tuned on only **770 labelled ones** to label each pixel as clear sky, low, mid or high cloud. Self-supervised pretraining reached 85.8% pixel accuracy, against 82.1% for ImageNet initialisation and 78.3% for random initialisation. The largest gains were on mid- and high-level clouds ([Fabel et al. 2022](https://amt.copernicus.org/articles/15/797/2022/)).

**Ribouh et al. (2025)** pushed this toward a German "foundation model" for all-sky imagery. They used 146,932 unlabelled images from four synchronised fisheye cameras and combined three training goals: masked-patch reconstruction, DINO-style self-distillation, and consistency across cameras. A fixed mask stopped the network from learning the black fisheye border. Their argument is that ImageNet networks "learn edges and object parts that have little to do with atmospheric optics". On a 1,000-image, four-class test, random initialisation gave per-class F1 of only 38–79. An ImageNet ViT-B already gave 81–100. The self-supervised model added 1–3 F1 points on three of the four classes, with pretraining only 250 of 400 epochs complete ([Ribouh et al. 2025](https://dl.gi.de/server/api/core/bitstreams/04280d74-52c9-4084-91e9-6c18acc52973/content)).

**Bou Dagher et al. (2026)** is the most sobering of these. With a *frozen* ImageNet ResNet50, no augmentation and the official GCD split, averaged over five seeds, accuracy plateaued fast:

| Share of labels used | Accuracy |
|---|---|
| 1% | 63.5% |
| 10% | 71.5% |
| 100% | 73.5% |

Pseudo-labelling and active learning moved results by about ±1 point ([Bou Dagher et al. 2026](https://arxiv.org/abs/2609.26631)). Generic frozen features alone sit far below the 90%+ that fine-tuned models report.

Weather data gives a similarly modest gain. **MMST (Wei et al. 2023)** paired MGCD images with temperature, humidity, pressure and wind speed in a Swin-based model, and accuracy rose from **88.22% image-only to 91.30%**, a gain of 3.08 points ([Wei et al. 2023](https://www.mdpi.com/1424-8220/23/9/4222/htm)). The older CNN fusion line from Tianjin peaked at 88.63% on MGCD with weather data. Image-only CNNs have since matched or passed it ([Zhu et al. 2022](https://mdpi.com/2076-3417/12/3/1570)). A strong image backbone matters more than sensor fusion.

### Newer work reframes the task around mixed skies, cover and species

**Rosenberger, Dorninger and Weissmann (2025)** treat cloud classification the way weather observers actually report it. Each observation at Vienna's Hohe Warte station can carry up to three of 30 SYNOP classes, so a single image can have several labels (multi-label). The ground truth is the operational observer's report, and each observation comes with four RGB pictures, one per compass direction ([EMS2025 abstract](https://meetingorganizer.copernicus.org/EMS2025/EMS2025-439.html)). The team trained an ensemble of 10 identically initialised ResNets from scratch, resampling each class to fight extreme imbalance. The ensemble average beat the best single network in every class, and calibration was good except in heavily augmented classes ([Univ. Vienna record](https://imgw.univie.ac.at/en/about-us/staff/detailed-view-ucris/pure/ede67678-5eec-4a64-a3e2-1ca4378b6693/show/publ/Pure)). Here "calibration" means that the model's stated confidence matches how often it is right.

**Kim, Cha and Lee (2023)** show what a deployed 180° fisheye system looks like. Their Korean camera estimated cloud *cover* in tenths, day and night. They used only the central 160° of the image (zenith angle below 80°), corrected lens distortion, and shrank frames to 128×128. They trained on 2019 and tested on a separate year, 2020 (4,742 images). The model reached **0.92 accuracy and ~93% of cases within ±2 tenths**, beating both the GK-2A satellite product (RMSE 2.31 vs 1.40 tenths) and a ceilometer (RMSE 3.34). Sunrise and sunset were its weakest periods ([Kim et al. 2023](https://amt.copernicus.org/articles/16/5403/2023/)).

**Kopeć, Duniec and Bochenek (2026)** went below the genus level to WMO species and varieties, and reached F1 scores of only 49–79%. Separate models for each genus improved some species by more than 19 points. Two findings matter for anyone with limited data: **CNNs beat transformers on smaller training sets while transformers won on larger ones**, and accuracy grew only logarithmically with dataset size ([Kopeć et al. 2026](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/)).

## Training recipe and data splits move scores more than architecture does

The strongest pattern across these papers is that *how* a model is trained and tested swings results far more than *which* model is used. Consider one backbone on one dataset:

| How ResNet50 was run on GCD | Accuracy | Source |
|---|---|---|
| Frozen, no augmentation, official 10k/9k split | 73.5% | [Bou Dagher et al. 2026](https://arxiv.org/abs/2609.26631) |
| Fine-tuned, random 70/30 split | 81.00% | [Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821) |
| Balanced 12k subset, augmented before 3:1:1 split | 84.28% | [Li et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/) |
| 70/20/10 re-split with colour jitter | 90.37% | [Tu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/) |

The older CloudNet baseline swings from 75.58% to 89.17% across papers ([Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821); [Li et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)). Set against those **17-point recipe effects**, the controlled architecture effects are small. Swin-T beat EfficientNet-B0 by 1–2 points ([Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978)). EfficientNet and ResNet differed by under a point under cross-validation ([Hernández-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)). The 5–9-point gains that papers claim over their own baselines therefore likely reflect weakly trained baselines as much as better ideas. Headline numbers also need reading carefully. Cloud-MobiNet's widely quoted 97.45% on CCSN is a training/validation figure, and its held-out test was about 110 images ([Gyasi & Swarnalatha 2023](https://www.mdpi.com/2073-4433/14/2/280/htm)).

Leakage is the likeliest hidden inflator. No paper has audited near-duplicates in these benchmarks. Several recent papers nonetheless describe textbook risks: augmenting before splitting (CloudMViT, CloudDenseNet), and merging an official split and re-splitting without saying whether images were grouped by day or site (ALGA-DenseNet). Sky cameras typically capture frames minutes apart, so neighbouring frames are near-copies. A random per-image split then lets the model "recognise the day" rather than the cloud type. Good practice exists but is rare. MGCD's official protocol trains on the first eleven months and tests on the next eleven ([Liu et al. 2020](https://www.mdpi.com/2072-4292/12/3/464)), NRELCD was split chronologically, and Kim et al. tested on a different year. The best evidence of the size of the effect is older. Heinle et al. reached about **97% with leave-one-out cross-validation but about 75% on randomly drawn new images** ([Heinle et al. 2010](https://amt.copernicus.org/articles/3/557/2010/)). Wacker et al. reported 80–90% on curated single-type images but **50–70% on random multi-type images** ([Wacker et al. 2015](https://boris.unibe.ch/74999)). In medical imaging, per-image instead of per-patient splits produced a public dataset version with 92% train/test overlap, which shows how easily this happens ([Scientific Data 2022](https://www.nature.com/articles/s41597-022-01618-6)). No one has yet published the decisive experiment: the same model, random split versus day-blocked split, on one sky-camera benchmark.

The labels themselves set a ceiling. A University of Vienna study compared seven observers at one station, simultaneous reports from three nearby stations over more than 50 years, and five meteorologists independently labelling over 350 ground-based images. **Single observers matched a gold standard only 55–65% of the time** on SYNOP classes, and inter-observer agreement was similar. Majority voting over four observers plus merging similar classes reached only about 70% ([Rosenberger et al., EGU 2026](https://meetingorganizer.copernicus.org/EGU26/EGU26-18898.html)). With up to three of 30 types per sky, agreement topped out at a Matthews correlation coefficient of 0.33. Agreement was always higher on textbook atlas photos than on everyday all-sky images ([Rosenberger et al. 2026](https://rmets.onlinelibrary.wiley.com/doi/10.1002/met.70239)). None of SWIMCAT, CCSN, GCD, MGCD or HBMCD reports agreement between annotators. A 98% score on these sets therefore measures consistency with one labelling convention on coarse, merged classes. That consistency is probably helped by curation: one paper says GCD shrank from 19,000 to 12,000 images "after removing invalid samples" ([Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/)).

Across papers, errors cluster on the same physically hard pairs:

| Confusion | Evidence |
|---|---|
| Stratocumulus vs cumulonimbus or nimbostratus | Stratocumulus recall 85.33% on GCD ([Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978)) |
| Altocumulus vs cirrocumulus vs cirrus | [Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/) |
| The "mixed" class | F1 0.71 ([Lv et al. 2022](https://www.mdpi.com/2072-4292/14/22/5821)) and 77.5% ([Wei et al. 2023](https://www.mdpi.com/1424-8220/23/9/4222/htm)) |

Experts separate these pairs using altitude and how clouds evolve over time, and neither is visible in a single frame.

## Small VLMs score near a trivial baseline on cloud typing

Only one study has benchmarked VLMs on ground-based cloud typing. **Cerentini et al. (2025)** took 45 images from horizon-pointing (not fisheye) cameras in Brazil and covered four coarse WMO groups: cirriform, cumuliform, stratiform and stratocumuliform. They asked 18 VLMs, zero-shot, to name the cloud types present along with their position and coverage. A second LLM then turned the free-text answers into structured scores against mask-derived ground truth, "being lenient" on coverage and position ([Cerentini et al. 2025](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)).

| Model | Type | Class accuracy |
|---|---|---|
| Claude 3.5 Sonnet | Frontier, proprietary | 71.67% |
| Grok Vision Beta | Frontier, proprietary | 70.00% |
| GPT-4o / GPT-4o mini | Proprietary | 68.89% |
| LLaMA 3.2 11B Vision | Small, open | 62.78% |
| Pixtral 12B | Small, open | 62.22% |
| Qwen VL 72B | Large, open | 60.00% |
| Qwen VL 7B | Small, open | 50.56% |
| Gemini 2.0 Flash Lite | Small, proprietary | 45.56% |
| *Trivial "all four groups present" answer (derived)* | — | *≈53.3%* |

The trivial-baseline row is a back-calculation from the paper's own tables, not the authors' figure. The scores are multiples of 1/180, which matches 45 images × 4 present/absent decisions. The recall tables imply each group appears in 24 of the 45 images, so answering "all four" every time would score about 96/180. On that reading, the best frontier models beat a do-nothing answer by only 15–18 points, and the small open models sit at or below it. Performance collapsed when a cloud covered little of the sky: Claude 3.5 Sonnet's stratiform recall fell from 68.75% to 12.5%, and Qwen-VL-7B never detected cirriform clouds at all ([Cerentini et al. 2025](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)). The study is small, uses an unvalidated LLM judge and includes no supervised baseline. Its message is still consistent with everything else known.

General evidence points the same way. In the original CLIP paper, zero-shot classification was weakest on specialised imagery. On EuroSAT satellite land-use images the best CLIP model scored **59.6% zero-shot but 98.1% with a linear probe** trained on its own frozen features. On DTD, a texture dataset and a fair analogue for cloud typing, it scored 55.7% versus 83.0%. On EuroSAT, a linear classifier trained on a single labelled example per class beat zero-shot prompting. The authors call zero-shot CLIP "quite weak" on "specialized, complex, or abstract tasks such as satellite image classification" ([Radford et al. 2021](https://arxiv.org/abs/2103.00020)). Even training a small classifier on frozen generic features is not enough for clouds: a frozen ImageNet ResNet50 plateaus near 73.5% on GCD, while fine-tuned models reach 90–98% ([Bou Dagher et al. 2026](https://arxiv.org/abs/2609.26631)). One 2026 preprint finds GPT-4o is the best multimodal LLM at plain ImageNet classification at about 76%, still below supervised models ([arXiv 2603.06578](https://arxiv.org/html/2603.06578)).

The case for VLMs deserves a fair statement. No study has tested newer small VLMs (Qwen2.5/3-VL, Gemini 2.5, Claude 4.x) on clouds. Nor has any study tested few-shot prompting with example images, lightweight fine-tuning of a VLM, or any VLM on fisheye frames. Fisheye distortion, the black circular border and sun glare are rare in web training data, which plausibly makes fisheye frames harder rather than easier for a zero-shot model, but no one has measured this. A VLM fine-tuned on your labels also stops being a zero-shot replacement: it becomes a heavier trained classifier. The evidence-backed verdict is that **a small zero-shot VLM will not replace a trained classifier on this task**. Its image encoder, used as a backbone and fine-tuned, is legitimate. The VLM itself is useful mainly for explanations and for spot-checking labels.

## Gaps persist because labels, cameras and incentives resist fixes

The first gap is **narrow, saturated benchmarks**. The standard datasets come from a few sites in Singapore and China, cover few climates and camera types, and are mostly closed to pooling. The 2024 survey names a "lack of massive and diversified sky image samples", costly hardware, uneven quality control and restricted licences. It also finds that combining images with other sensor data remains "very limited" ([Nie et al. 2024](https://arxiv.org/html/2211.14709v2)). Because the field has **no shared taxonomy or split protocol**, groups keep optimising on random-split benchmarks where fractions of a point are easy to publish. ALGA-DenseNet's own authors call for "a more physically meaningful taxonomy" and multi-label support ([Tu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)). No authoritative translation table between the WMO, merged seven-class, SWIMCAT and SYNOP schemes was found.

The second gap is **untrustworthy, single-label ground truth**. Experts disagree, real skies often hold several cloud layers at once, and a "mixed" bin throws that information away. Rosenberger's multi-label ensemble is the main exception, and it still relies on single-observer reports ([Univ. Vienna record](https://imgw.univie.ac.at/en/about-us/staff/detailed-view-ucris/pure/ede67678-5eec-4a64-a3e2-1ca4378b6693/show/publ/Pure)). Labelling persists as a gap because expert time is expensive and, as the Vienna work shows, even experts cannot provide a clean answer. The authors put it bluntly: annotation reliability is "rarely assessed", so the accuracy of an automated method "cannot be reliably determined" ([EGU 2026](https://meetingorganizer.copernicus.org/EGU26/EGU26-18898.html)).

The third gap is **generalisation to new cameras and sites**, which is essentially untested for cloud *type*. CloudMViT's "transfer" to GCD was a retraining, ALGA-DenseNet trained each dataset separately, and Fabel's group notes that its single-camera results were not tested on other cameras ([Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/); [Fabel et al. 2022](https://amt.copernicus.org/articles/15/797/2022/)). The closest evidence comes from solar forecasting. There, models trained at one site show "significant errors" elsewhere, and pretraining on diverse data then fine-tuning locally matched baseline performance with **80% less local data** ([Nie et al. 2024](https://arxiv.org/abs/2211.02108v2)). Each lens, sensor, dome, exposure setting and horizon differs, so a cross-camera benchmark needs several groups to share data under compatible licences, and that has not happened.

The fourth gap is **hard conditions that are excluded rather than solved**. Fog, haze and transitional clouds were left out by ALGA-DenseNet and ICN. Twilight is the weakest period for deployed fisheye systems ([Kim et al. 2023](https://amt.copernicus.org/articles/16/5403/2023/)). Most segmentation errors occur where scattered sunlight surrounds the sun ([Hasenbalg et al. 2020](https://www.researchgate.net/publication/340016810_Benchmarking_of_six_cloud_segmentation_algorithms_for_ground-based_all-sky_imagers)). Smudges and soiling on the dome produce colour ratios that read as cloud ([UC San Diego sky imager](https://www.researchgate.net/publication/260997647_Solar_irradiance_forecasting_using_a_ground-based_sky_imager_developed_at_UC_San_Diego)). No 2021–2026 paper measured how raindrops or dome soiling affect type classification, and none reported failures near the sun or horizon. These are partly physics limits rather than modelling failures. A saturated pixel in a single exposure holds no recoverable information, and a flat image cannot show the 3-D layering an observer judges by eye.

The fifth gap is **methods the field has not tried**. No peer-reviewed 2021–2026 paper compared single-frame with multi-frame cloud-type classification, even though cloud motion and evolution help separate types. No study evaluated off-the-shelf DINOv2, CLIP or SigLIP features on GCD, CCSN, SWIMCAT or MGCD. No VLM has been tested on any fisheye cloud-type dataset. Incentives explain much of this. Solar forecasting, the best-funded user of sky cameras, increasingly predicts irradiance end-to-end and skips cloud type. Those models behave like "very smart persistence", lagging events they could see coming ([Paletta et al. 2021](https://arxiv.org/abs/2102.00721v3)). An older Stanford study found that routing images by sky condition to specialised sub-models improved PV forecasts by about 6% ([Nie et al. 2020](https://www.x-mol.com/paper/1300490544001290240)), but nobody has tested whether WMO cloud types help a modern forecaster. Daylighting research, meanwhile, classifies skies into luminance-distribution types, and fisheye cameras can stand in for expensive sky scanners there ([Granados-López et al. 2021](https://onlinelibrary.wiley.com/doi/10.1155/2021/2636157)). Cloud genus classification sits between these communities, and journals keep rewarding new architectures over evaluation work.

## Conclusion

The field's bottleneck has moved from network design to evaluation and labels. Once a fair protocol is in place, standard pretrained backbones sit within a point or two of bespoke architectures. Data splits, augmentation and label conventions, by contrast, move scores by 10–20 points. The meaningful ceiling is set by how far human experts agree, not by the leaderboards' 98%. The most valuable open questions are therefore cheap to ask with a single camera's data. How much does a day-blocked split lower the score compared with a random one? Does a VLM come anywhere near a fine-tuned network on fisheye frames? Do neighbouring frames improve classification? None of these has a published answer, and each could be run in a day.

The second shift is in what cloud type is *for*. End-to-end solar forecasters already bypass it, and daylighting research classifies skies by luminance instead. Cloud type's most defensible value is as an interpretable regime label, such as "cumulus means ramps" or "overcast stratus means stable, low output", rather than as an end in itself. Work that ties a classifier's output to a downstream physical quantity will matter more than another fraction of a point on a saturated benchmark.

---

## Hackathon playbook for 12 December: advice, not literature findings

*Everything in this section is a practical recommendation drawn from the research above. Where a step rests on a specific paper, it says so; the rest is standard machine-learning practice.*

### Settle the validation split before choosing a model

Spend the first fifteen minutes asking the organisers a few questions, because the answers decide your strategy:

| Ask about | Why it matters |
|---|---|
| How the hidden test set was drawn: random frames, or held-out days | Decides whether your validation can track the leaderboard |
| The label scheme: WMO genera, merged classes, a "mixed" class | Determines which classes will be confused |
| One annotator or several | Single-annotator labels on fine classes are noisy |
| The leaderboard metric | Accuracy and macro-F1 reward different trade-offs |
| Timestamps, HDR images, weather or irradiance data, night frames | Each unlocks or rules out specific tricks below |

If the test frames are random draws from the same days as the training data, a model that memorises days will be rewarded. Your day-blocked validation will then look pessimistic, and you should say so openly in the pitch. If the test comes from held-out days, a day-blocked split is the only internal number that will track the leaderboard.

Either way, group your validation folds by calendar day or by contiguous time block (for example, scikit-learn's `GroupKFold` with the date as the group). Apply augmentation only inside the training data loader. Run a quick near-duplicate check, such as perceptual hashes, across folds. Avoid tuning dozens of submissions against the live leaderboard: if it scores only part of the test set, rankings can reshuffle at the end.

| Pitfall | What the research shows | What to do |
|---|---|---|
| Random per-frame split | ~97% → ~75% on new images ([Heinle et al. 2010](https://amt.copernicus.org/articles/3/557/2010/)); 80–90% → 50–70% ([Wacker et al. 2015](https://boris.unibe.ch/74999)) | Group folds by day; report the day-blocked score as your headline |
| Augmenting before splitting | Risk documented in CloudMViT and CloudDenseNet | Augment only in the training loader |
| Trusting one run | Fold-to-fold spread of ±0.3–0.5 pt even on easy 3-class fisheye data ([Hernández-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)) | Average 3 seeds or folds before believing a 0.5-pt gain |
| Accuracy hiding rare classes | "Mixed" F1 of ~0.71–0.78 in published models | Track macro-F1 and a confusion matrix; use class weights or focal loss |
| Black fisheye corners and horizon clutter | Two top papers built attention to ignore the border; Kim et al. kept only zenith angles below 80° | Apply a circular mask; try a horizon crop and compare |
| Shrinking images too far | MMST lists 1024 → 256 px as a limitation; compression hurt cirrocumulus most | Train at 384–512 px if the GPU allows, which matters most for thin high cloud |
| Heavy colour augmentation | Colour jitter added 6.81 pts on GCD, but its authors warn it can erase physical colour cues ([Tu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12574847/)) | Use mild jitter; test with and without on the day-blocked split |
| Sun glare and twilight | Most errors occur near the sun and at sunrise and sunset | Report day and twilight separately; inspect errors near the sun |

### Start with a pretrained backbone, then iterate on data handling

**First baseline.** Freeze a pretrained encoder (ImageNet ResNet50, or a CLIP, SigLIP or DINOv2 image encoder) and train logistic regression on its features. This takes under an hour and gives you a floor; expect it to plateau well below fine-tuning, as on GCD.

**Main model.** Fine-tune an ImageNet-pretrained EfficientNet-B0/EfficientNetV2-B1 or ResNet50. On fisheye data these sit within a point of each other ([Hernández-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11207933)). Then try ConvNeXt-Tiny or Swin-T at 384–448 px with AdamW and a cosine learning-rate schedule, as in [Li et al. 2022](https://www.mdpi.com/2072-4292/14/16/3978). If you have only a few thousand labelled images, lean toward CNNs: [Kopeć et al. 2026](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/) found transformers overtake CNNs only with more data. ConvNeXt and DINOv2 have never been benchmarked on sky-camera clouds, so any result you get with them is new.

**Augmentation and imbalance.** Use any-angle rotations and flips, since a zenith-pointing sky looks plausible rotated. Handle imbalance with class weights or focal loss.

**Ensembling.** Average 3–5 models or seeds, plus rotated test-time copies; [Rosenberger et al.'s](https://imgw.univie.ac.at/en/about-us/staff/detailed-view-ucris/pure/ede67678-5eec-4a64-a3e2-1ca4378b6693/show/publ/Pure) ensemble beat its best single member in every class.

**Optional extras.** Add weather data only after the image model is solid; it was worth about 3 points in [MMST](https://www.mdpi.com/1424-8220/23/9/4222/htm). If frames come in timed sequences and the rules allow it, average predictions over neighbouring frames, since the literature has not tested temporal cues. Skip external datasets for a one-day event. MGCD and GCD require signed agreements, label schemes differ, and cross-site shift means your own labelled TU Berlin images matter most. DeepSky (CC BY 4.0) is the exception if you want extra pretraining data.

### Use the VLM as a backbone or a foil, not as the classifier

Do not build the leaderboard submission on a zero-shot small VLM. The one cloud benchmark puts small open models at or below a trivial baseline, and the leaderboard set may be large enough that per-image VLM calls are slow next to a CNN; CloudMViT runs at about 22 frames per second on a small board.

Instead, put the VLM to work in one of three roles. **As a backbone**, take the CLIP or SigLIP image encoder and fine-tune it like any other network. **As a foil**, run a small VLM zero-shot on about 200 day-held-out validation images with the organisers' class definitions in the prompt, and put its macro-F1 next to your fine-tuned model's; that is the first fisheye head-to-head anyone will have seen, and it answers the "can a VLM replace this?" question with your own data. **As an explainer**, use it to generate plain-language descriptions of your classifier's predictions for the demo.

### Pitch an honest number and a physical story

A two-minute pitch has room for about five beats, each roughly 20–30 seconds.

| Beat | What to show or say |
|---|---|
| Why the hosts care | TU Berlin's lighting-technology chair runs a rooftop sky scanner that measures 145 sky directions every two minutes, "one of just four in the world" ([TU Berlin](https://www.tu.berlin/en/research/our-labs-in-focus/sky-scanner)), and fisheye cameras can substitute for scanners in sky-type classification ([Granados-López et al. 2021](https://onlinelibrary.wiley.com/doi/10.1155/2021/2636157)). Confirm whether the hackathon camera belongs to that chair before claiming the link. For solar power, frame cloud type as a regime signal: cumulus means ramps, stratus means stable, low output. |
| The approach | One sentence: pretrained backbone, fisheye mask, day-blocked validation. |
| Your honest number | Day-blocked macro-F1, shown next to the score a random split would have given. That gap is the field's open leakage question, answered on TU Berlin data. |
| Where it fails, and why | A confusion matrix whose errors fall on stratocumulus/cumulonimbus, the altocumulus/cirrocumulus/cirrus group and "mixed": the same distinctions where trained meteorologists agree only 55–65% of the time ([Rosenberger et al., EGU 2026](https://meetingorganizer.copernicus.org/EGU26/EGU26-18898.html)). |
| One distinctive extra | Either the VLM-versus-classifier comparison, or deployability: a 0.47 MB model can run at about 22 frames per second on edge hardware, at a cost of about four points ([Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/)). |

Close with what you would build next: multi-label output for mixed skies, a cloud-cover head, and temporal smoothing. Those are the gaps the literature leaves open.
