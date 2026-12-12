# Ground-based cloud classification from sky images: datasets, taxonomies, benchmarks, surveys and open gaps (focus 2021–2026, plus foundational datasets)

Scope note: covers ground-based sky cameras only. Model architectures, solar nowcasting and fisheye/glare engineering are out of scope and appear only where a paper is the source of a dataset statistic or a stated limitation. Where sources disagree on a number, both values are given and the conflict is flagged. Several journal pages (Wiley) returned HTTP 403, so a few numbers come from search-result snippets of those pages; these are marked "(snippet)".

---

## Q1. Which datasets exist and are most used, and which are saturated (near-100% accuracy) and so no longer informative?

### Takeaway
The four most-used classification benchmarks are SWIMCAT, CCSN, MGCD/GRSCD and GCD, with HBMCD increasingly used since 2023. All come from a handful of groups in Singapore and China. SWIMCAT, HBMCD and MGCD/GRSCD are effectively saturated: reported accuracies are 95–99%, and new papers gain fractions of a percentage point. GCD and fine-grained WMO species/SYNOP tasks are not saturated. Their spread of results (about 73% to 98% on GCD, depending on protocol; F1 of 49–79% for WMO species) shows the real difficulty, and much of that spread comes from inconsistent evaluation protocols rather than better models.

### Cited Findings

#### A. Master dataset table (classification datasets)

| Dataset | Year / origin | Camera type | # images | Classes (names) | Resolution | Label type | Class balance | Licence / access | Known issues / conflicts |
|---|---|---|---|---|---|---|---|---|---|
| **SWIMCAT** (Singapore Whole-sky IMaging CATegories) | 2015; Dev, Lee & Winkler, IEEE ICIP 2015, pp. 422–426, DOI 10.1109/ICIP.2015.7350833 | WAHRSIS calibrated ground-based **whole-sky imager**, Singapore, Jan 2013–May 2014. Images are **patches cropped from** whole-sky images | 784 patches | 5: clear sky, patterned clouds, thick dark clouds, thick white clouds, veil clouds (visual categories, **not WMO genera**) | 125×125 px | Single-label | Per-class counts not on the official page (gap) | CC BY-NC 4.0; request form | Tiny; not WMO-compliant; patches cut from the same parent images (leakage risk, see Q2) |
| **SWIMCAT-ext** | 2020; Vinh Truong Hoang (Ho Chi Minh City Open University), Mendeley Data DOI 10.17632/vwdd9grvdp.1 | **Not a sky imager.** "Collected from the Internet and labelled by a technical expert" | 2,100 | 6: SWIMCAT's 5 + thin white clouds | Not stated | Single-label | Not stated | CC BY 4.0 | Shares the name, but the images are internet photos, not WAHRSIS images. Single expert labeller |
| **CCSN** (Cirrus Cumulus Stratus Nimbus) | 2018; Zhang, Liu, Zhang & Song (NUIST), "CloudNet…", *GRL* 45:8665–8672, DOI 10.1029/2018GL077787 | **Ordinary camera ("sky photo image", SPI)** per the Nie et al. survey. The official page gives no camera or source | 2,543 | 11: 10 WMO genera (Ac, As, Cb, Cc, Ci, Cs, Cu, Ns, Sc, St) + contrail (Ct) | 256×256 JPEG (official repo) **vs** 400×400 (Sensors 2023 paper). Conflict | Single-label | Mildly imbalanced: Ci 139 to Sc 340 (Ac 221, As 188, Cb 242, Cc 268, Ci 139, Cs 287, Ct 200, Cu 182, Ns 274, Sc 340, St 202; sums to 2,543) | Harvard Dataverse DOI 10.7910/DVN/CADDPD. Nie et al. list it as **CC0 1.0**; the GitHub page shows no licence and uses a request form. Conflict | Backgrounds (trees, peaks, meadows) hurt performance; luminance varies. One paper calls it "10 categories" (inconsistent class count) |
| **GRSCD** (Ground-based Remote Sensing Cloud Database) | 2020; Liu, Li, Zhang, Cao & Durrani (Tianjin Normal Univ., TJNU), *GRL* 2020, DOI 10.1029/2020GL087338 (TGCN paper) | All-sky imager (ASI) per Nie et al. | 8,000 | 7 sky types (same scheme as MGCD) | Not verified | Single-label | Not verified | Signed agreement (Zenodo/GitHub) | Possibly overlaps MGCD: same group, same size, same 7 classes. A 2024 AMT referee asked whether the two "contain subsets of images which are the same" |
| **MGCD** (Multimodal Ground-based Cloud Dataset) | 2020; Liu, Li, Zhang, Xiao & Durrani, *Remote Sensing* 12(3):464, DOI 10.3390/rs12030464 | Sky camera with **fisheye lens**, Tianjin, Mar 2017–Dec 2018. Each image paired with temperature, humidity, pressure and wind speed | 8,000 (4,000 train / 4,000 test) | 7: cumulus; altocumulus+cirrocumulus; cirrus+cirrostratus; clear sky; stratocumulus+stratus+altostratus; cumulonimbus+nimbostratus; mixed | 1024×1024 JPEG | Single-label | Per-class counts only in a figure (not extracted) | GitHub `shuangliutjnu/Multimodal-Ground-based-Cloud-Database`; signed agreement per Nie et al. | **Temporal split:** first 11 months train, second 11 months test (a good practice). One 2021 arXiv paper reports a "1,720" MGCD size (unresolved conflict) |
| (Predecessor) JFCNN dataset | 2018; Liu et al. | Tianjin sky camera | 3,711 | 7 | – | Single-label | – | Not public | Random 2:1 split |
| **GCD** (TJNU Ground-based Cloud Dataset) | Liu, Duan, Zhang, Cao & Durrani, "Ground-based remote sensing cloud classification via context graph attention network", IEEE TGRS (2021/2022) | Nie et al. classify it as SPI (not fisheye). Images from **9 Chinese provinces** (Tianjin, Anhui, Sichuan, Gansu, Shandong, Hebei, Liaoning, Jiangsu, Hainan), 2019–2020 | **19,000** (official 10,000 train / 9,000 test) **vs 12,000** in other papers. Conflict | 7: same scheme as MGCD. Clear sky = cloudiness ≤10% | 512×512 JPEG | Single-label; "mixed" class for scenes with two or more types | **Conflict:** "highly imbalanced" in the 12,000-image version (Cb/Ns 3,610; clear 2,514; Cu 1,550; Ac/Cc 1,450; Sc/St/As 1,296; Ci/Cs 884; mixed 696) vs "balanced distribution" per ALGA-DenseNet (2025) | Signed agreement (GitHub) | 12,000 is said to be what remained "after removing invalid samples" (CloudMViT 2026). Papers re-split the data in different ways (see Q2) |
| **HBMCD** (Huayun BJUT-MIP Cloud Dataset) | 2021; Beijing Univ. of Technology (Jia Kebin's team) with Huayun Sounding (Beijing) Meteorological Technology; *J. Beijing Univ. Technol.* 2021 (Chinese) | **Whole-sky imager** at the Huayun Shengda / China Meteorological Administration station | 25,118 (or 25,119 in the original paper) | 11: 10 WMO genera + no cloud (Ac 2,256; As 2,584; Cb 1,392; Cc 1,302; Ci 3,075; Cs 2,638; Cu 3,100; No cloud 3,804; Ns 1,236; Sc 2,148; St 1,583) | **Conflict:** 256×256 (Sensors 2023) vs 1358×1358 (AMT 2026) | Single-label | Moderately imbalanced (1,236 to 3,804 per class) | Called the "largest open" WMO-compliant set. Download page and licence not verified | Single site. All splits seen in this research were random and made after augmentation (see Q2) |
| **DeepSky** | 2023; Tsourounis, Kastaniotis, Tzoumanikas, Andrianakos, Panagopoulos, Kazantzidis, Theocharatos & Economou (Univ. Patras / Irida Labs), IMVIP 2023 | **All-sky images** collected over 2 years (Greece, inferred from affiliations) | >7,000 | 7 categories (names not on the record page) | Not stated | Not stated | Not stated | CC BY 4.0 (Zenodo 8208505); GitHub repo "work in progress" | Details not verifiable from the landing pages |
| **IMGW Poland** | 2024; Kopeć et al., *QJRMS*, DOI 10.1002/qj.4865 | Photos by professional observers at IMGW-PIB stations (**ordinary cameras**, not fisheye) | >200,000 photos; a genera sample archive is published | Genera: 97.4% on 4 classes (Ci, Cu, St, clear), extended to 11. 2026 follow-up covers 14 WMO species and 9 varieties | – | – | – | IMGW public-data repository (terms not checked) | Species-level F1 is only 49–79% (2026 preprint) |
| **Vienna SYNOP (Rosenberger et al.)** | 2025; *Earth and Space Science* 12, e2024EA004112, DOI 10.1029/2024EA004112 | 4 RGB pictures per instance (one per cardinal direction) | Not stated in abstracts | **30 SYNOP classes** (CL/CM/CH, 10 per level); up to 3 labels per instance | – | **Multi-label** | "Highly skewed"; class-specific resampling used | Data for the companion uncertainty paper on Zenodo 18257027, CC BY 4.0 | Labels are operational human SYNOP reports (noisy, see Q5) |
| Luo et al. (AMT 2024) | 2024; *AMT* 17, 3765 | Ground-based all-sky imager | 4,000 | 4: cirrus, clear sky, cumulus, stratus | – | Single-label | – | – | – |
| Others listed by the Nie et al. survey | TCIS 2016 (ASI, 5 classes, Tibet); Zenithal 2018 (infrared, 5); FGCDR 2019 (ASI, 8); WMD 2020 (ASI, 4; Zenodo CC BY-NC 4.0); Girasol 2021 (ASI HDR grayscale, 4 sky conditions; DRYAD CC0); NIMS-KMA 2021 (ASI day+night, 10); NAO-CAS XJ 2022 (ASI, 4); PSA Fabel 2022 (ASI, 3 layers) | | | | | | | Mostly email or agreement access | Image counts and resolutions not extracted |

Sources for the table:
- SWIMCAT facts — [SWIMCAT official page](https://malea.winkler.site/swimcat.html); [ICIP 2015 record](https://www.scilit.net/publications/4c437be5f574920266b9778182abaffe)
- SWIMCAT-ext — [Mendeley Data](https://data.mendeley.com/datasets/vwdd9grvdp/1)
- CCSN — [CCSN GitHub](https://github.com/upuil/CCSN-Database); [GRL record](https://doaj.org/article/29f21975fb3948548b1e446572073246); per-class counts, 400×400 and background issues from [Li et al. 2023, CloudDenseNet, Sensors 23(18):7957](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/); CC0 and SPI from [Nie et al. survey](https://arxiv.org/html/2211.14709v2); "10 categories" from [Liu et al. 2020, Remote Sensing](https://www.mdpi.com/2072-4292/12/3/464)
- MGCD and JFCNN — [Liu et al. 2020, Remote Sensing 12(3):464](https://www.mdpi.com/2072-4292/12/3/464)
- GRSCD 8,000 — [TGCN record](https://www.bohrium.com/paper-details/ground-based-cloud-classification-using-task-based-graph-convolutional-network/812670529755414529-42)
- GRSCD/MGCD overlap question — [AMT 2024 peer review](https://amt.copernicus.org/articles/17/979/2024/amt-17-979-2024-discussion.html)
- MGCD "1,720" conflict — search snippet of [arXiv 2103.04667](https://arxiv.org/pdf/2103.04667) (not verified in the full text)
- GCD — 19,000 / 10k+9k / ≤10% clear / "balanced" from [Tu et al. 2025, ALGA-DenseNet, PLoS ONE 20(10):e0333999](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999); 12,000 counts and "highly imbalanced" from [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/); provinces, 2019–2020, meteorologist annotation and "12,000 retained after removing invalid samples" from [Xu, Wu & Feng 2026, CloudMViT, AMT 19:7745–7763](https://amt.copernicus.org/articles/19/7745/2026/); GCD paper — [CGAT record](https://www.bohrium.com/paper-details/ground-based-remote-sensing-cloud-classification-via-context-graph-attention-network/812487159222108160-3879)
- HBMCD — [original BJUT paper](https://journal.bjut.edu.cn/bjgydxxb/cn/article/pdf/preview/10.11936/bjutxb2020120033.pdf) (via search summary); counts and 256×256 from [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/); 1358×1358, the CMA station and 25,118 from [CloudMViT](https://amt.copernicus.org/articles/19/7745/2026/)
- DeepSky — [Zenodo 8208505](https://zenodo.org/records/8208505); [GitHub](https://github.com/dimkastan/DeepSky-classification-dataset)
- IMGW — [IMGW repository entry](https://danepubliczne.imgw.pl/en/repository/Artificial-neural-networks-in-automatic-image-classifications-of-cloud-from-ground-based-observations-using-deep-learning-models); [Kopeć et al. 2026 preprint egusphere-2026-1551](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/)
- Vienna — [EMS2025-439 abstract](https://meetingorganizer.copernicus.org/EMS2025/EMS2025-439.html); [Univ. Vienna record](https://img.univie.ac.at/ueber-uns/mitarbeiterinnen/detailansicht-ucris/pure/32da0ddd-e428-4b9a-aba2-10c79ad295f3/show/publ/Pure/); [Zenodo 18257027](https://zenodo.org/records/18257027)
- Luo — [AMT 17:3765, 2024](https://amt.copernicus.org/articles/17/3765/2024/)
- Other datasets — [Nie et al. survey](https://arxiv.org/html/2211.14709v2)

#### B. Segmentation datasets (pixel-level; often reused for cloud-cover work)

| Dataset | Year / authors | Camera | # images | Labels | Resolution | Licence / access | Notes |
|---|---|---|---|---|---|---|---|
| **SWIMSEG** | 2017; Dev, Lee & Winkler, *IEEE JSTARS* 10(1):231–242 | WAHRSIS whole-sky imager, Singapore, Oct 2013–Jul 2015 | 1,013 patches | Binary sky/cloud; ground truth prepared with input from Singapore Meteorological Services experts | 600×600 (each patch covers about 60–70° of sky) | CC BY-NC 4.0; request form | Patches, not full fisheye frames |
| **SWINSEG / SHWIMSEG / SWINySEG** | 2017 / 2018 / 2019; same group | WAHRSIS; night / HDR / day+night | Counts not extracted | Binary | – | Project site; CC BY-NC 4.0 (SWINySEG) | – |
| **HYTA** | 2011 binary; 2015 ternary (sky, thin cloud, thick cloud) | SPI; Beijing and Conghua, China | – | 2 or 3 classes | – | GitHub | – |
| **WSISEG** | 2020; Xie et al., "SegCloud", *AMT* 13:1953–1961 | ASC100 all-sky camera, **180° fisheye**, no sun tracker or shading strip; Anhui Air Traffic Management Bureau | 400 (340 train / 60 test; test = 10 clear, 10 overcast, 40 partly cloudy) | Cloud (255), sky (100), undefined (sun and background, 0) | 2000×1944, HDR fusion of 10 exposures | GitHub (only "examples" clearly public) | Excludes heavy haze and fog. Annotators and agreement not described |
| **GPCD** (Ground-based Pixel-level Cloud Dataset) | IEEE DataPort | Ground-based | 714 | 8 categories following WMO genera (pixel-level) | – | IEEE DataPort | Rare pixel-level cloud-type labels |
| **Almería ASI segmentation** | about 2025; Zenodo 16647156 (related DLR work: Magiera 2025) | All-sky imager at a solar research facility in southern Spain | 818 | Per-pixel cloud-class masks | – | CC BY 4.0 | – |
| **LenghuSky-8** | 2026; Rui et al., arXiv 2603.16429 (CVPR Findings 2026) | All-sky camera at the Lenghu astronomical site | 429,620 frames, 2018–2025, 81.2% night-time | Star-aware cloud masks; 1,111 manually labelled class-balanced images | 512×512 | CC BY 4.0 (article) | Says existing datasets are "short, daylight-biased, or lack astrometric calibration" |

Sources for segmentation datasets:
- SWIMSEG — [SWIMSEG page](https://malea.winkler.site/swimseg.html)
- SWINSEG, SHWIMSEG, SWINySEG and HYTA — [Nie et al. survey](https://arxiv.org/html/2211.14709v2)
- WSISEG — [Xie et al. 2020, AMT](https://amt.copernicus.org/articles/13/1953/2020/)
- GPCD — [IEEE DataPort](https://ieee-dataport.org/documents/ground-based-pixel-level-cloud-dataset-gpcd) (search snippet)
- Almería — [Zenodo 16647156](https://zenodo.org/records/16647156) (search snippet); [Magiera 2025 DLR](https://elib.dlr.de/216095/1/Magiera2025_Advancing.pdf) (title only)
- LenghuSky-8 — [arXiv 2603.16429](https://arxiv.org/abs/2603.16429)

#### C. Saturation evidence (reported accuracies by dataset)

- **SWIMCAT:**
  - DeepCloud (Ye et al. 2017) reached >95%, but the dataset "contains fewer than 800 samples, failing to comply with the WMO cloud classification standards" — [CloudMViT preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/egusphere-2026-1512.pdf) (snippet)
  - CloudA (2020) averaged about 98.63% — [CloudA record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_journals_2511353682) (snippet)
  - A plain DenseNet121 reached 95.51% with a 1:1 split — [CloudDenseNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
  - No verified report of exactly 100% was found.
- **HBMCD:** LCCNet 97.35%, then CloudViT 98.45%, then CloudMViT 98.81% (macro P/R/F1 >98.7%). CloudDenseNet reports only 92.35%, so protocols differ — [HBMCD search summary / CloudViT](https://www.techscience.com/cmc/v83n3/60987/html); [CloudMViT](https://amt.copernicus.org/articles/19/7745/2026/)
- **MGCD / GRSCD:** Improved RepVGG reached 98.15% and 98.07% — [Shi et al. 2024, AMT 17:979–997](https://amt.copernicus.org/articles/17/979/2024/). A referee called the improvement "relatively marginal … from 96-97% accuracy to 98%" — [AMT peer review](https://amt.copernicus.org/articles/17/979/2024/amt-17-979-2024-discussion.html). The original MMFN result on MGCD was 88.63% — [Liu et al. 2020](https://www.mdpi.com/2072-4292/12/3/464) (via search summary).
- **CCSN:**
  - CloudNet reported "near-perfect accuracy for most categories" (a reviewer's paraphrase) — [CloudNet record](https://www.bohrium.com/paper-details/cloudnet-ground-based-cloud-classification-with-deep-convolutional-neural-network/817351345387339777-42) (snippet)
  - ALGA-DenseNet 97.25% — [PLoS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999)
  - CloudDenseNet 90.70% — [Sensors 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- **GCD (not saturated, protocol-dependent):**
  - Frozen ImageNet ResNet50 features gave 0.735 ± 0.003 accuracy with all labels and 0.730 with only 40% of labels — [Bou Dagher et al. 2026, arXiv 2609.26631](https://arxiv.org/abs/2609.26631)
  - CloudDenseNet 93.43% — [Sensors 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
  - CloudMViT 95.13% — [AMT 2026](https://amt.copernicus.org/articles/19/7745/2026/)
  - ALGA-DenseNet 97.94% after merging and re-splitting the official split — [PLoS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999)
- **Hard, unsaturated tasks:**
  - WMO species classification: F1 49–79% — [Kopeć et al. 2026 preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/)
  - 30-class multi-label SYNOP: about 83% precision (secondary citation, not verified) — [Kopeć et al. 2026 preprint PDF](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/egusphere-2026-1551.pdf) (snippet)
  - Randomly selected real-world images: about 75% (Heinle 2010) and 50–70% (Wacker 2015) — see Q2 and Q5.
- The Nie et al. survey (2024) counted 72 open-source sky-image datasets; 13 are suitable for cloud classification and 15 for segmentation — [Nie et al., RSER 189:113977 (2024)](https://ideas.repec.org/a/eee/rensus/v189y2024ipbs1364032123008353.html); [arXiv v2](https://arxiv.org/html/2211.14709v2)

### Inferences
- **Most used:** In method papers from 2020–2026, the datasets that recur are SWIMCAT (as a small sanity check), CCSN, MGCD/GRSCD, GCD and, since about 2023, HBMCD. Nearly all come from Singapore (Dev/Winkler) or three Chinese groups (NUIST, TJNU, BJUT). The field's "standard" benchmarks therefore cover very few climates and camera types.
- **Saturated:** SWIMCAT (5 visual classes, 784 patches), HBMCD (about 98.8%) and MGCD/GRSCD (about 98%) no longer separate methods meaningfully. Gains of 0.1–1 point fall within the noise of a random split, and most papers give no variance or repeated-run statistics (ALGA-DenseNet explicitly reports none).
- **Still informative:** GCD with its *official* 10k/9k split, fine-grained WMO species and varieties, multi-label SYNOP, and any cross-site or cross-camera test.
- **For the TU Berlin hackathon (180° fisheye):** The closest public analogues in image geometry are the fisheye or whole-sky sets: MGCD/GRSCD, HBMCD, DeepSky, WSISEG, and full-frame WAHRSIS images (SWIMCAT and SWIMSEG are crops). CCSN, SWIMCAT-ext and IMGW are ordinary-camera or internet photos, so pretraining on them adds a domain shift (horizon, trees, perspective).

### Gaps
- SWIMCAT per-class counts are not on the official page and were not verified from the ICIP paper.
- I could not resolve these conflicts from primary text:
  - GCD 19,000 vs 12,000, and whether the official 10k/9k split is temporal or by site
  - HBMCD resolution (256 vs 1358 px) and its licence
  - CCSN resolution (256 vs 400 px) and licence (CC0 vs unstated)
  - The MGCD "1,720" figure
- DeepSky camera, class names and per-class counts are not on the Zenodo or GitHub landing pages.
- SWINSEG, SHWIMSEG and SWINySEG image counts were not extracted.
- No Papers with Code leaderboard was consulted (the site has been discontinued and redirected).

---

## Q2. Are there documented data-leakage problems (e.g., near-identical consecutive frames split across train/test) inflating reported accuracy?

### Takeaway
No paper found explicitly audits leakage in SWIMCAT, CCSN, GCD or HBMCD. But dataset papers and recent method papers document protocols that are textbook leakage risks:
- random per-image splits of temporally dense sky-camera data
- data augmentation applied *before* the train/test split
- re-pooling official splits
- patches cut from the same parent image

The best direct evidence that this inflates accuracy is old but clear. Heinle et al. (2010) got about 97% with leave-one-out cross-validation but about 75% on randomly drawn new images. Wacker et al. (2015) got 80–90% on curated single-type images but 50–70% on random images.

### Cited Findings
- **Augmentation before splitting (2026, AMT):**
  - CloudMViT augmented HBMCD from 25,118 to 125,590 images and GCD to 60,000, then split 4:1. The reported "PC-side test set" is 25,118 images, exactly 20% of the augmented total.
  - The paper "does not say whether augmented copies of the same source image could appear in both sets."
  - Its conclusions also call 25,118 the "total test set", which contradicts Section 3, where 25,118 is the original dataset size.
  - Source: [Xu, Wu & Feng 2026, AMT 19:7745](https://amt.copernicus.org/articles/19/7745/2026/)
- **Capping and augmenting before a 3:1:1 split (2023, Sensors):** CloudDenseNet capped each GCD class at 3,000 images and augmented smaller classes, then split 3:1:1 into 12,600 / 4,200 / 4,200 (a total of 21,000 > 12,000 originals) — [Li et al. 2023, Sensors](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
- **Re-pooling the official split (2025, PLoS ONE):** ALGA-DenseNet merged GCD's official 10,000/9,000 split and re-split it 70/20/10. The authors split before augmentation "to guarantee the integrity and independence of our evaluation sets." The text does not say whether the split was by image, scene or location, so near-duplicate leakage cannot be ruled out. Their 97.94% therefore cannot be compared with results on the official split — [Tu et al. 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999)
- **Leakage-aware counter-example:** MGCD's official protocol uses a **temporal split** (first 11 months train, second 11 months test), which avoids adjacent-frame leakage. The earlier JFCNN dataset (3,711 samples) used a *random* 2:1 split — [Liu et al. 2020, Remote Sensing](https://www.mdpi.com/2072-4292/12/3/464)
- **Possible cross-dataset overlap:** An AMT referee noted that the descriptions of MGCD and GRSCD were "exactly the same" and asked whether the datasets "contain subsets of images which are the same". The referee also asked how the "true" classification was established and "'Accuracy' respect to what?" The paper was published "as is" — [AMT 2024 peer review](https://amt.copernicus.org/articles/17/979/2024/amt-17-979-2024-discussion.html)
- **Patch-derived dataset:** SWIMCAT's 784 patches were "selected from images" captured over 17 months. Multiple patches can come from one whole-sky image or day — [SWIMCAT page](https://malea.winkler.site/swimcat.html). No paper found tests patch-level vs image-level splitting on SWIMCAT.
- **Optimistic validation vs random real-world images:**
  - Heinle et al. 2010 (7 classes, kNN, whole-sky imager): leave-one-out cross-validation gave about 97% accuracy; a test on random images gave about 75% (up to 88% counting only "serious" errors) — [Heinle, Macke & Srivastav 2010, AMT 3:557–567](https://amt.copernicus.org/articles/3/557/2010/)
  - Wacker et al. 2015 (sky cameras in Switzerland): 80–90% when an image held a single cloud class, but 50–70% for completely randomly selected images with multiple cloud classes. Possible human labelling errors were also noted — [Wacker et al. 2015, JGR Atmospheres 120(2):695–707](https://boris.unibe.ch/74999) (snippet)
  - Aebi et al. (2017, AMT) reused the method for 6 classes, with a 50–70% mean success rate — same snippet source.
- **Analogue from another domain:** In OCT medical imaging, per-image rather than per-patient splits inflated test accuracy, with one public dataset version having 92% train/test overlap — [Nature Scientific Data 2022](https://www.nature.com/articles/s41597-022-01618-6). A sky-image GitHub project warns that "consecutive photos from the same storm look identical" and splits by day — [SkyVision GitHub](https://github.com/Pavithran030/SkyVision) (low-authority, illustrative only).

### Inferences
- The protocol details above make it likely that some 97–99% results on HBMCD and GCD are inflated:
  - augmentation before the split (rotated or gamma-shifted copies of one image on both sides)
  - random per-image splits of data sampled at minute-level intervals
- This is an inference from the described procedures, not a measured effect. No one has published a "same model, random vs. day-blocked split" comparison on these benchmarks.
- The roughly 20-point drops (97% to 75%; 80–90% to 50–70%) when moving from curated or LOO-CV evaluation to random operational images are the best quantitative hint at how large the gap is.
- **Practical hackathon implication:** split by day (or contiguous time block), never by random frame. Apply augmentation only inside the training fold. Check for near-duplicates (e.g., perceptual hashes) across folds.

### Gaps
- No primary-source audit of exact or near-duplicate images in CCSN, GCD or HBMCD was found.
- I could not confirm whether GCD's official 10k/9k split is temporal, by site, or random.
- I could not confirm whether HBMCD frames are temporally consecutive (acquisition interval not found).

---

## Q3. What taxonomies are used, how do they map to WMO cloud genera, and why does this fragment research?

### Takeaway
At least four incompatible labelling schemes are in use:
1. WMO's 10 genera (± a clear or contrail class): CCSN, HBMCD, IMGW
2. Coarse 7-class "sky-type" groupings that merge genera by visual similarity and add a "mixed" class: Heinle 2010, then MGCD, GRSCD and GCD
3. Purely visual non-WMO categories: SWIMCAT's 5 classes
4. The synoptic SYNOP scheme of 30 classes (10 each for low, mid and high levels), multi-label: Vienna

Further variants exist (4-class sets; WMO species and varieties). Because labels are not interchangeable, results cannot be compared across datasets. Merged classes hide physically meaningful distinctions. Single-label schemes force multi-layer skies into an arbitrary "mixed" bin.

### Cited Findings
- **WMO International Cloud Atlas:** Clouds "continuously evolve and appear in an infinite variety of forms". They are classified Linnaeus-style into genera, species and varieties, plus supplementary features, accessory clouds, mother-clouds and special clouds. The ten described types are Ci, Cc, Cs, Ac, As, Ns, Sc, St, Cu and Cb. Transitional forms "are observed fairly often" but are not described — [WMO Cloud Atlas, principles of classification](https://cloudatlas.wmo.int/en/principles-of-cloud-classification.html)
- **WMO full depth:** 14 species and 9 varieties. Automated systems covering the full WMO taxonomy "remain largely unexplored" — [Kopeć et al. 2026 preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/)
- **SYNOP scheme:** one of ten classes at each of three altitude levels (CL, CM, CH). Rosenberger et al. treat it as 30 classes with up to 3 labels per observation, and say theirs is "the first" automatic classification with this scheme — [EGU26-18898](https://meetingorganizer.copernicus.org/EGU26/EGU26-18898.html); [EMS2025-439](https://meetingorganizer.copernicus.org/EMS2025/EMS2025-439.html)
- **Origin of the 7-class scheme:** Heinle et al. 2010 defined seven classes for whole-sky imagers — [AMT 2010](https://amt.copernicus.org/articles/3/557/2010/):
  - high thin clouds (Ci+Cs)
  - high patched cumuliform (Cc+Ac)
  - stratocumulus
  - low cumuliform (Cu)
  - thick clouds (Cb+Ns)
  - stratiform (St+As)
  - clear sky
- **MGCD/GCD variant:** keeps the 7-class idea but regroups it — Cu; Ac+Cc; Ci+Cs; clear; Sc+St+As; Cb+Ns; **mixed** — [MGCD paper](https://www.mdpi.com/2072-4292/12/3/464); [ALGA-DenseNet](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999). Note that Heinle keeps Sc separate and puts As with St, whereas MGCD/GCD merge Sc+St+As and add "mixed".
- **SWIMCAT's 5 classes** (clear, patterned, thick dark, thick white, veil) are visual. The dataset "fail[s] to comply with the WMO cloud classification standards" — [CloudMViT preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1512/egusphere-2026-1512.pdf) (snippet). Rough correspondence, my inference: veil ≈ Cs/As; patterned ≈ Cc/Ac/Sc; thick dark ≈ Ns/Cb/St; thick white ≈ Cu/Sc. This mapping is not given by the authors.
- **WMO-genus datasets:** CCSN uses 10 genera + contrail (contrail is not a WMO genus; it is a homogenitus special cloud) — [CCSN GitHub](https://github.com/upuil/CCSN-Database). HBMCD uses 10 genera + no cloud, and is called the "largest dataset that conforms to the WMO classification standard" — [CloudMViT](https://amt.copernicus.org/articles/19/7745/2026/)
- **4-class schemes:** Luo et al. 2024 (Ci, clear, Cu, St) — [AMT 2024](https://amt.copernicus.org/articles/17/3765/2024/); IMGW 2024 (Ci, Cu, St, clear) — [IMGW repository](https://danepubliczne.imgw.pl/en/repository/Artificial-neural-networks-in-automatic-image-classifications-of-cloud-from-ground-based-observations-using-deep-learning-models); also WMD, Girasol and NAO-CAS XJ — [Nie et al.](https://arxiv.org/html/2211.14709v2)
- **Authors' own criticisms of merged taxonomies:**
  - ALGA-DenseNet says grouping by visual similarity rather than formation mechanism "may mask critical distinctions"
  - Its single "Mixed" label means multi-label classification is not supported
  - It recommends curating "a more physically meaningful taxonomy"
  - Source: [Tu et al. 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999)
- **"Mixed" class:** in GCD it is "more complex and ambiguous", and its errors fall mainly on Cu, Ac and Cb — [CloudMViT](https://amt.copernicus.org/articles/19/7745/2026/)
- **Cloud cover (okta) and binary sky/cloud segmentation** form a parallel, separate label space (SWIMSEG, WSISEG and others). Sky-camera cloud cover agrees with other methods within ±1 okta in 65–85% of cases — [Wacker et al. 2015](https://boris.unibe.ch/74999) (snippet)

### Inferences
- **Fragmentation mechanism:** each group picks the label set that suits its instrument and application (solar forecasting wants thin vs thick and layer heights; meteorological services want WMO/SYNOP; aviation wants Cb/TCu). The results:
  - a model trained on GCD's "Sc+St+As" cannot be scored on CCSN's separate Sc, St and As classes
  - cross-dataset transfer and pooled training need hand-made, lossy class mappings
  - leaderboard numbers are not comparable across papers
- **Altitude:** the WMO genera are partly defined by cloud height (e.g., Ac vs Cc, As vs Cs differ mainly in altitude and apparent element size). A single RGB fisheye image carries no direct altitude information. This is one reason most image datasets merge altitude-separated pairs (Ac+Cc, Ci+Cs).
- **Single-label scheme:** a sky often contains several layers at once. The "mixed" class and SYNOP's multi-label CL/CM/CH structure are two different answers to that problem.

### Gaps
- No authoritative published crosswalk between the SWIMCAT, GCD/MGCD, Heinle, CCSN/HBMCD and SYNOP schemes was found. The mapping given above is partly my own inference.
- The WMO cloud-coding pages (CL/CM/CH code definitions) were not fetched. The SYNOP description comes from the Rosenberger et al. abstracts.

---

## Q4. What do recent survey/review papers (2021–2026) list as open problems?

### Takeaway
A dedicated, peer-reviewed 2021–2026 survey of *ground-based cloud-type classification* was not found despite several targeted searches. The main recent review is Nie et al. (2024, RSER), a dataset survey framed around solar forecasting that also catalogues classification and segmentation datasets. The open problems recur across that survey, the 2026 human-uncertainty work, and the "limitations/future work" sections of 2023–2026 method papers:
- scarce, non-diverse data with restrictive access
- class imbalance
- ambiguous, visually merged taxonomies
- a missing multi-label treatment
- no fog, haze, night or transitional conditions
- poor generalisation across sites
- unverified human ground truth
- marginal benchmark gains

### Cited Findings
- **Nie, Y., Li, X., Paletta, Q., Aragon, M., Scott, A., Brandt, A. (2024).** "Open-source sky image datasets for solar forecasting with deep learning: A comprehensive survey." *Renewable and Sustainable Energy Reviews* 189(B), 113977. DOI 10.1016/j.rser.2023.113977. Preprint arXiv:2211.14709, "Open-Source Ground-based Sky Image Datasets for Very Short-term Solar Forecasting, Cloud Analysis and Modeling: A Comprehensive Survey". Sources: [RePEc](https://ideas.repec.org/a/eee/rensus/v189y2024ipbs1364032123008353.html); [Stanford listing](https://eao.stanford.edu/publications/photovoltaic-output-forecasting/open-source-sky-image-datasets-solar-forecasting-deep); [arXiv HTML](https://arxiv.org/html/2211.14709v2)
  - Summary: 72 open datasets, ranked with an 8-dimension multi-criteria scheme. 47 suit forecasting or cloud motion, 15 segmentation, 13 classification.
  - Open challenges listed:
    - "lack of massive and diversified sky image samples"
    - costly devices and maintenance
    - limited exposure of datasets
    - variable quality, with many datasets reporting no QC information
    - restricted access (email or signed agreements), with "commercial use … generally prohibited"
    - multimodal fusion of images and sensors is "very limited"
    - human-labelled segmentation maps are preferable to algorithm-generated ones
- **Rosenberger, Dorninger & Weissmann (2026)**, *Meteorological Applications*, DOI 10.1002/met.70239, "Uncertainty of SYNOP cloud classifications by human observers". Not a review, but frames a field-level gap: studies use human annotations as ground truth, yet "the reliability and accuracy of those annotations are rarely assessed". Without assessing the ground truth, the accuracy of a new automated method cannot be reliably determined — [EGU26-18898](https://meetingorganizer.copernicus.org/EGU26/EGU26-18898.html); [Wiley record](https://rmets.onlinelibrary.wiley.com/doi/10.1002/met.70239) (snippet)
- **Limitations stated in recent method papers** (no survey available, so these stand in):
  - **ALGA-DenseNet (PLoS ONE 2025):**
    - no validation under "fog, haze, or transitional cloud states"
    - the single "Mixed" label rules out multi-label and view-invariant analysis
    - visually grouped taxonomy masks distinctions
    - colour augmentation may erase physically meaningful chromatic cues
    - calls for more diverse real-world data, a physically meaningful taxonomy, multi-label support, edge deployment and meteorological covariates
    - Source: [Tu et al. 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999)
  - **CloudMViT (AMT 2026):** Ac vs Ci is hard with background clouds or noise; Cu/Cb and Ac/Cc confusions; needs "more diverse, large-scale data"; multispectral or multimodal fusion; quantisation hurts high-texture classes (Cc recall 97.39% to 87.06% under INT8) — [Xu et al. 2026](https://amt.copernicus.org/articles/19/7745/2026/)
  - **CloudDenseNet (Sensors 2023):** sample imbalance is "quite prevalent" in the field; GCD is "highly imbalanced"; Sc vs Cb is the hardest pair (P/R <90%); CCSN backgrounds hurt performance — [Li et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10537665/)
  - **Label-efficient benchmark (arXiv 2026):** annotation is time-consuming when types are similar or mixed. Frozen-feature accuracy plateaus at about 73% with 40% of labels. Active learning and pseudo-labelling add little over transfer learning, and accepted pseudo-labels skew toward easy classes — [Bou Dagher et al. 2026](https://arxiv.org/abs/2609.26631)
  - **Contrastive SSL (Remote Sensing 2022):** deep learning "face[s] a shortage of labeled samples"; SWIMCAT has only 784 images — [rs14225821](https://doi.org/10.3390/rs14225821) (snippet)
  - **Luo et al. (AMT 2024):** depends on large labelled datasets and compute; performance in extreme lighting (very bright or dark) still needs work — [AMT 17:3765](https://amt.copernicus.org/articles/17/3765/2024/) (snippet)
  - **Convective clouds (Springer, 2026):** hazardous convective cloud classification from ground-based sky imagery is understudied, and vision transformers have not been thoroughly evaluated for it — [Meteorol. Atmos. Phys. 2026](https://link.springer.com/article/10.1007/s00703-026-01191-2) (snippet)
  - **Aviation dataset paper (date uncertain, ResearchGate):** existing datasets "lack critical categories important to aviation" — [ResearchGate 397698400](https://www.researchgate.net/publication/397698400_Ground-Based_Cloud_Type_Classification_for_Aviation_Weather_Hazard_Detection_Using_Deep_Learning) (snippet)
  - **LenghuSky-8 (2026):** existing all-sky datasets are "short, daylight-biased, or lack astrometric calibration" — [arXiv 2603.16429](https://arxiv.org/abs/2603.16429)
  - **Peer review of RepVGG (AMT 2024):** gains are marginal (96–97% to 98%); restricted to 7 categories from two predefined datasets; no rain or fog; unclear how ground truth was set; the Cu class dominates — [AMT discussion](https://amt.copernicus.org/articles/17/979/2024/amt-17-979-2024-discussion.html)
  - **WMO species (2026):** the full taxonomy is "largely unexplored"; species-level F1 is 49–79%; accuracy follows a logarithmic trend with dataset size — [Kopeć et al. 2026](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/)

### Inferences
- **Why the gaps persist:**
  - **Labelling is expensive and expert-dependent.** Even experts disagree (Q5), so building large, clean, WMO-level datasets is slow.
  - **Hardware is costly and site-specific,** so each group collects at one or a few sites with one camera. Cross-site generalisation is rarely tested.
  - **Access terms discourage pooling:** non-commercial licences and signed agreements.
  - **No community-agreed taxonomy or split protocol exists,** so papers keep optimising on saturated, random-split benchmarks where gains are easy to publish.
  - **Venues reward architecture novelty** (most 2023–2026 papers are new CNN or ViT variants) over dataset and evaluation work.
- **Under-explored directions relevant to a fisheye hackathon:**
  - multi-label or per-layer labelling
  - day-, site- or camera-blocked evaluation
  - calibration and uncertainty, plus "abstain on ambiguous" outputs
  - fog, haze, night and rain conditions
  - label-noise-aware training using multi-annotator labels

### Gaps
- Despite multiple targeted searches, no 2021–2026 peer-reviewed survey specific to ground-based cloud-*type* classification was found in Remote Sensing, Atmosphere, Earth-Science Reviews, Atmospheric Research or Artificial Intelligence Review. One may exist (possibly Chinese-language or in a less-indexed venue).
- A 2026 ResearchGate "systematic review" of ML cloud detection and weather forecasting appeared in search, but its text was garbled and unverifiable: [ResearchGate 411653640](https://www.researchgate.net/publication/411653640_MACHINE_LEARNING-ENABLED_CLOUD_DETECTION_AND_WEATHER_FORECASTING_A_SYSTEMATIC_REVIEW_FOR_SUSTAINABLE_ENVIRONMENT_MONITORING)
- Foundational reviews I know of but did **not** verify in this session (candidates for the report writer to flag as unverified):
  - Tapakis & Charalambides (2013, *Solar Energy*), review of cloud detection and classification equipment and methods
  - Dev, Wen, Lee & Winkler (2016, *IEEE GRSM*), tutorial on ground-based image analysis

---

## Q5. How well do human experts agree on cloud-type labels?

### Takeaway
Poorly, once the label set gets fine-grained or the images are ordinary all-sky frames rather than textbook examples. In the best controlled study (Vienna, 2025–2026):
- single meteorologists reach only about 55–65% accuracy against a gold standard on SYNOP classes
- inter-observer agreement is similar
- majority voting over four observers plus merging similar classes reaches only about 70%
- agreement on a 30-type multi-label scheme is MCC ≤0.33
- agreement is always higher on atlas-quality images than on everyday all-sky images

This sets a realistic ceiling on any model trained on single-annotator labels. It also suggests that 98% benchmark accuracies measure consistency with one labeller's conventions, not physical truth.

### Cited Findings
- **Rosenberger, Dorninger & Weissmann (EGU 2026, Univ. Vienna)** — [EGU26-18898](https://meetingorganizer.copernicus.org/EGU26/EGU26-18898.html)
  - Three experiments:
    - (a) non-simultaneous observations by 7 observers at one Vienna station
    - (b) simultaneous observations at 3 nearby stations over >50 years
    - (c) 5 meteorologists independently classifying >350 ground-based RGB images
  - Results:
    - single-observer accuracy vs gold standard about 55–65%; inter-observer agreement "of similar magnitude"
    - majority vote of four observers plus merging similar categories gives close to 70%
    - for operational on-site observations, all-sky image annotation was correct in only 30–40% of cases
    - observers and stations are biased toward specific cloud types, and environmental or meteorological factors explain this only partly
    - many errors come from confusing visually similar categories, attributed to the complexity of the SYNOP scheme
    - classification is partly subjective (e.g., transitional stages)
    - accuracy depends heavily on the dataset
- **Same study, journal version:** Rosenberger et al. 2026, *Meteorological Applications*, DOI 10.1002/met.70239. With up to three of 30 cloud types to choose, inter-observer agreement reached **MCC up to 0.33**. Agreement was "always higher on gold-standard atlas images than on everyday all-sky images" — [Wiley](https://rmets.onlinelibrary.wiley.com/doi/10.1002/met.70239) (snippet; full text 403). The data and code are released (CC BY 4.0) — [Zenodo 18257027](https://zenodo.org/records/18257027). Zenodo says the paper was "submitted Jan 2026"; the Wiley listing indicates 2026 publication.
- **Companion ML work** (Earth and Space Science 2025): an ensemble of 10 ResNets trained on 30 SYNOP classes (multi-label) with Vienna Hohe Warte observer reports as ground truth. Many errors are false negatives. The authors state that "cloud classification is subjective to some extent" because clouds are often in transitional stages — [EMS2025-439](https://meetingorganizer.copernicus.org/EMS2025/EMS2025-439.html)
- **Wacker et al. 2015 (Switzerland):** classification success with sky cameras depends partly on "possible visual misclassifications by the human" labelers. Success rates were 80–90% on single-class images vs 50–70% on random multi-class images — [Wacker et al. 2015](https://boris.unibe.ch/74999) (snippet)
- **Cloud cover:** sky-camera cloud cover is within 1 okta of other methods, including human visual observations, in 65–85% of cases. The camera-vs-observer bias depends on cloudiness and must be accounted for when homogenising records — [Wacker et al. 2015](https://boris.unibe.ch/74999) (snippet)
- **Labelling practices in benchmark datasets:**
  - GCD: "professionally annotated by meteorologists" — [ALGA-DenseNet](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0333999); or "meteorologists and cloud-observation researchers" — [CloudMViT](https://amt.copernicus.org/articles/19/7745/2026/)
  - SWIMSEG: "input from experts at Singapore Meteorological Services" — [SWIMSEG page](https://malea.winkler.site/swimseg.html)
  - SWIMCAT-ext: "a technical expert" — [Mendeley](https://data.mendeley.com/datasets/vwdd9grvdp/1)
  - WSISEG: labels "manually created using photograph editing software", with no annotator count or agreement given — [Xie et al. 2020](https://amt.copernicus.org/articles/13/1953/2020/)
  - None of these datasets reports inter-annotator agreement.
- **The question is now raised in review:** an AMT referee (2026, a satellite cloud-pattern paper) asked whether inter-annotator agreement was assessed and, if only one annotator was used, that this be acknowledged as a limitation — [egusphere-2026-915 discussion](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-915/) (satellite, so tangential; illustrates the norm)

### Inferences
- **Labels are an upper bound:** if trained meteorologists agree only about 55–65% on SYNOP-level classes, a model scored against one annotator's labels cannot meaningfully exceed that annotator's consistency. Accuracies of 95–99% on GCD and HBMCD are plausible only because:
  - (i) the classes are coarse and merged
  - (ii) curation may drop ambiguous frames (GCD dropped 7,000 "invalid" images, if the 19k-to-12k account is right)
  - (iii) protocol leakage (Q2)
- **Practical hackathon implications:**
  - expect confusion between Ac/Cc, Ci/Cs, Cu/Cb, Sc/Cb and the "mixed" class
  - consider reporting per-class F1 and a confusion matrix rather than accuracy alone
  - consider soft or multi-label targets, or an "uncertain" output
  - if the organisers' labels come from a single annotator, treat about 60–70% agreement on fine classes as a realistic reference point, not a failure

### Gaps
- Full text of the Meteorological Applications paper was not accessible (403). Per-class confusion and kappa values beyond MCC ≤0.33 could not be extracted.
- No inter-annotator agreement study was found for any of the standard benchmarks (SWIMCAT, CCSN, GCD, MGCD, HBMCD).
- Older classic studies of observer-vs-observer cloud-*type* agreement (e.g., from national weather services in the 1980s–2000s) were not located in this session.
