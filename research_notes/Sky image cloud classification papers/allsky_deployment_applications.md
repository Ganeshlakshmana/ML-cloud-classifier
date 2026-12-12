# Real-world deployment of all-sky imager (180° fisheye) cloud classification, 2021–2026: practical challenges and links to solar energy and daylighting

Scope note: Ground-based sky cameras only. Architecture benchmarks on GCD/CCSN/SWIMCAT, dataset taxonomy surveys and VLM/CLIP studies are out of scope (covered by other researchers). Some pre-2021 papers are included only where they are the primary source for a key fact; each is marked **(pre-2021)**. Anything marked **[unverified]** comes from search snippets or secondary summaries and was not confirmed against the full text.

Method note: about 30 searches and fetches. Wiley/AGU (Rosenberger 2025; Fabel 2024) returned HTTP 403, the HAL page was bot-blocked, and the NREL PDF of the Paletta 2023 review did not resolve. For those papers, details come from abstracts, repository records and citing papers, not full texts.

---

## Q1. Fisheye-specific issues (horizon distortion, sun glare/overexposure, shadow bands, HDR, soiling/raindrops, night) and how preprocessing affects classification

### Takeaway
Most classification and segmentation errors in deployed all-sky imagers (ASIs) cluster in a few places: around the sun (glare, saturation/blooming, dome soiling lit up by the sun), at twilight, and near the horizon. Practical systems therefore crop the low-elevation ring (for example, using only zenith angles below 80°), correct the distortion, and treat the circumsolar region specially. Published work on raindrop or dome-contamination detection is thin. Calibrated HDR luminance imaging is mature in daylighting research, but its post-processing is still not standardized.

### Cited Findings
- **Circumsolar glare causes false "cloud" labels.** A 2026 deep-learning study in *Atmosphere* 17(2):142 ("Deep Learning-Based All-Sky Cloud Image Recognition") reports that when the sun is in the field of view, strong glare and circumsolar brightness make threshold methods (NRBR, and the SONA 502U camera's built-in algorithm) label cloud-free regions as cloud. [unverified: full text not read] — [MDPI Atmosphere DOI](https://doi.org/10.3390/atmos17020142); [ResearchGate](https://www.researchgate.net/publication/400191908_Deep_Learning-Based_All-Sky_Cloud_Image_Recognition)
- **Benchmark of six ASI cloud segmentation algorithms (pre-2021):** Hasenbalg, M., Kuhn, P., Wilbert, S., Nouri, B., Kazantzidis, A. (2020), "Benchmarking of six cloud segmentation algorithms for ground-based all-sky imagers," *Solar Energy* 201, 596–614. Per the search summary, most errors occur when separating clear sky from scattered sunlight around the sun. Threshold values had to be lowered to keep the sun disk out of the cloud mask, and an FCN (fully convolutional network) did best in the circumsolar region. Volume and pages are from memory. — [ResearchGate](https://www.researchgate.net/publication/340016810_Benchmarking_of_six_cloud_segmentation_algorithms_for_ground-based_all-sky_imagers)
- **Soiling and scratches look like cloud (pre-2021, UC San Diego).** The UCSD sky imager forecasting paper notes that smudges, soiling and scratches produce high red-blue ratios, which a red-blue-ratio classifier reads as cloud. Separate work cited in the same results notes that saturation and blooming make the sun look much larger than its true disk, and that the sun lights up dome soiling in the circumsolar region. — [ResearchGate: Solar irradiance forecasting using a ground-based sky imager developed at UC San Diego](https://www.researchgate.net/publication/260997647_Solar_irradiance_forecasting_using_a_ground-based_sky_imager_developed_at_UC_San_Diego); [ResearchGate: Modelling the clear-sky intensity distribution using a sky imager](https://www.researchgate.net/publication/279754556_Modelling_the_clear-sky_intensity_distribution_using_a_sky_imager)
- **Infrared ASIs avoid solar glare, according to a vendor.** Reuniwatt says its infrared all-sky camera (Sky InSight) avoids the glare problem. This is a vendor claim, not independent validation. — [Reuniwatt](https://reuniwatt.com/en/products-and-services/247-all-sky-observation-sky-insight/)
- **Night and twilight: Kim, Cha & Lee (2023).** Kim, B.-Y., Cha, J. W., Lee, Y. H. (2023), "Estimation of 24 h continuous cloud cover using a ground-based imager with a convolutional neural network," *Atmos. Meas. Tech.* 16, 5403–5413, doi:10.5194/amt-16-5403-2023.
  - Camera: ACOS (Automatic Cloud Observation System), fisheye, 180° field of view, at the Daejeon Regional Office of Meteorology, Korea.
  - Preprocessing: used only the central 160° (zenith angle below 80°), applied distortion correction, resized images to 128×128, and excluded snow, fog and equipment-fault images. ISO and exposure were set automatically for day and night.
  - Weakest period: sunrise and sunset. Sky glow makes sky and cloud hard to separate, and the CNN underestimates 9–10 tenths cover.
  - Training data: sunrise/sunset images were only 16.23% of the training set.
  - The authors suggest optical correction of the dome may be needed.
  — [AMT 16, 5403 (2023)](https://amt.copernicus.org/articles/16/5403/2023/)
- **Kim, Cha & Chang (2021), "Twenty-four-hour cloud cover calculation using a ground-based imager with machine learning," AMT 14, 6695–6710.** The authors' earlier day-and-night system used support vector regression, random forest and gradient boosting on features such as time of day, solar zenith angle and colour-channel statistics. It was validated against human observers. Authors and title are from memory and match the AMT volume/pages; the method summary comes from a search snippet. — [AMT 14, 6695 (2021)](https://amt.copernicus.org/articles/14/6695/2021/)
- **Fisheye photometry needs vignetting correction.** For calibrated fisheye photometry (night sky brightness), lens transmission can fall below 50% at the image edge relative to the centre, so vignetting correction is essential. Careful calibration gives about 10% photometric precision. — [arXiv 1709.09558, "Measuring night sky brightness: methods and challenges"](https://arxiv.org/pdf/1709.09558)
- **HDR is needed for sky luminance.** Sky scanners have limited resolution and slow scan times. A fisheye camera is the alternative, but it needs multi-exposure HDR imaging to cover the sky's full luminance range. — [Univ. Navarra: "Evaluation of two procedures for selecting the CIE standard sky type using high dynamic range images"](https://academica-e.unavarra.es/handle/2454/39382)
- **HDR post-processing is not standardized (EU HiDyn project, with TU Berlin).** HiDyn worked on SI traceability for HDR imaging systems. It notes that HDR luminance images often come from heavy post-processing of image sequences, which lacks standardization and uncertainty figures. Listed applications include glare and skyglow. — [TU Berlin HiDyn project page](https://www.tu.berlin/li/forschung/projekte/abgeschlossene-projekte/hidyn-1)
- **Infrared camera with a narrow field of view (arXiv 2101.08694).** This study used a four-class scheme (clear, cumulus, stratus, nimbus). It suggests a wider-field all-sky camera could reduce confusion between nimbus and cumulus, which implies that narrow fields of view lose context. Authors (likely Terrén-Serrano & Martínez-Ramón, UNM) are [unverified]. — [arXiv 2101.08694](https://arxiv.org/html/2101.08694v4.pdf)

### Inferences
- In practice, preprocessing for a classifier on 180° fisheye images should include:
  - a fixed horizon mask (drop zenith angles above roughly 75–80°, where distortion, buildings and haze dominate);
  - optionally, a sun-position-based circumsolar mask computed from the timestamp and site coordinates;
  - filtering or flagging of night and twilight frames by solar zenith angle.
- Kim et al. (2023) is a concrete, citable template for this. Its evaluation split by solar zenith angle (day < 80°, twilight 80–100°, night > 100°) is a good evaluation design to copy.
- Glare and soiling errors are largely sensor and physics problems: saturation is irreversible in a single low-dynamic-range exposure. Better classifiers alone cannot fully fix them. HDR bracketing, shadow bands/sun-blocking or infrared sensors address the cause.
- None of the sources found quantify how much undistortion (versus keeping the native fisheye geometry) changes CNN classification accuracy. Most deep models are trained directly on cropped fisheye images.

### Gaps
- No 2021–2026 paper was found on automatic detection of raindrops, snow or dust on the dome, or on how they affect cloud-type classification. DLR runs soiling-related ASI research, but no specific publication was found in this search.
- No controlled ablation was found measuring the effect of horizon masking, undistortion or sun masking on cloud-type classification accuracy, as opposed to segmentation or irradiance error.
- No recent paper on shadow bands/sun-blockers and their effect on classification was found. Older total-sky imagers (TSI, which use a mirror with a shadow band) are known to have this issue, but no 2021–2026 primary source was located.
- Paletta et al. proposed a polar-invariance transform for fisheye images ("SPIN", around 2022). Not verified in this search.

---

## Q2. Multi-label and mixed-sky classification; cloud cover (okta) vs cloud type

### Takeaway
Real skies often contain several cloud genera at once. The strongest recent move to multi-label classification with operational ground truth is Rosenberger et al. (2025, up to 3 of 30 WMO classes per image). Cloud cover (tenths/okta) estimation is a more mature deployment task than cloud-type classification: Kim et al. (2023) reach about 93% agreement within ±2 tenths against human observers and beat satellite and ceilometer estimates. Many solar-energy systems sidestep "type" and use cloud layer (low/mid/high) or optical thickness instead.

### Cited Findings
- **Rosenberger, M., Dorninger, M., Weissmann, M. (2025), "Deriving WMO Cloud Classes From Ground-Based RGB Pictures With a Residual Neural Network Ensemble," *Earth and Space Science* 12, e2024EA004112, doi:10.1029/2024EA004112.**
  - Task: multi-label residual networks trained from scratch.
  - Ground truth: operational human observations from Vienna Hohe Warte, with up to three of 30 cloud classes per instance.
  - Model: an ensemble of 10 identically initialised networks, differing only in training randomness.
  - Imbalance handling: class-specific resampling against a highly imbalanced class distribution.
  - Results: each member beats random and climatological predictions, and the ensemble mean beats the best single member in every class. Reliability diagrams show underconfidence in heavily augmented classes and good calibration in the others.
  - A later preprint summarises it as reaching 83% precision despite extreme class imbalance.
  - [unverified] Whether the camera is a true 180° fisheye. Full text was 403-blocked.
  — [Univ. Vienna record](https://imgw.univie.ac.at/en/about-us/staff/detailed-view-ucris/pure/ede67678-5eec-4a64-a3e2-1ca4378b6693/show/publ/Pure); [ESS Open Archive preprint](https://essopenarchive.org/doi/full/10.22541/essoar.173238627.78556717/v1); [EGU25 abstract](https://meetingorganizer.copernicus.org/EGU25/EGU25-10253.html); [later preprint citing 83% precision, egusphere-2026-1551](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1551/egusphere-2026-1551.pdf)
- **DLR thesis (2020): multi-label "trait" classifier.** Alongside a pixel-wise segmentation model, it trains a multi-label classifier that tags all-sky images with traits such as "free sun disk". This shows that deployment-relevant labels are often traits like "sun visible" rather than WMO genera. — [DLR elib 136767](https://elib.dlr.de/136767/)
- **Fabel, Y., Nouri, B., Wilbert, S., …, Pitz-Paal, R. (2022), "Applying self-supervised learning for semantic cloud segmentation of all-sky images," AMT 15, 797–809, doi:10.5194/amt-15-797-2022 (DLR).**
  - Task: pixel-wise four classes (clear sky, low-layer, mid-layer, high-layer cloud). This is effectively a spatial multi-label answer to mixed skies.
  - Model: self-supervised pretraining on unlabeled ASI images, then fine-tuning.
  - Results:

    | Initialisation | Pixel accuracy (4 classes) |
    |---|---|
    | Self-supervised | 85.8% |
    | ImageNet | 82.1% |
    | Random | 78.3% |

  - Binary cloud/clear task: 95% pixel accuracy, more than 7 points above a clear-sky-library (CSL) method.
  - Why self-supervised: labelled ASI masks are expensive, while unlabelled ASI images are abundant.
  - The authors note that most prior segmentation work is binary and does not separate cloud types.
  — [AMT 15, 797 (2022)](https://amt.copernicus.org/articles/15/797/2022/)
- **Cloud cover (tenths) vs human observers: Kim, Cha & Lee (2023).** CNN with an 11-class softmax (0–10 tenths). Trained on 2019 data, tested on a separate year (2020, 4,742 images).
  - Overall: accuracy 0.92, bias −0.13 tenths, RMSE 1.40 tenths, R = 0.95, about 93% within ±2 tenths. Daily means: RMSE 0.63, R = 0.99.
  - Comparison on 4,634 common cases:

    | Method | Accuracy | Bias (tenths) | RMSE (tenths) | R | Within ±2 tenths |
    |---|---|---|---|---|---|
    | CNN imager | 0.92 | −0.13 | 1.40 | 0.95 | ~93% |
    | GK-2A satellite | 0.89 | 0.33 | 2.31 | 0.87 | 83% |
    | Vaisala CL31 ceilometer | 0.86 | −1.58 | 3.34 | 0.76 | 74% |

  - Limitations: single site, one test year, duplicates from resampling with replacement, no 3-D judgement like a human observer.
  — [AMT 16, 5403 (2023)](https://amt.copernicus.org/articles/16/5403/2023/)
- **Solar-oriented class schemes are ad hoc:**
  - an infrared study uses 4 classes (clear, cumulus, stratus, nimbus) — [arXiv 2101.08694](https://arxiv.org/html/2101.08694v4.pdf);
  - a DLR ASI uncertainty study (pre-2021) uses up to nine cloud types plus clear sky and an explicit "multi-cloud" class for mixed skies, plus eight DNI-variability classes — [ResearchGate: Real-Time Uncertainty Specification of All Sky Imager Derived Irradiance Nowcasts](https://www.researchgate.net/publication/332964622_Real-Time_Uncertainty_Specification_of_All_Sky_Imager_Derived_Irradiance_Nowcasts);
  - the early UCSD work (pre-2021) used clear / optically thin / optically thick pixels — [ResearchGate, UCSD TSI 2011](https://www.researchgate.net/publication/229121332_Intra-hour_forecasting_with_a_total_sky_imager_at_the_UC_San_Diego_solar_energy_testbed).
- **Multi-label segmentation into sky / thin cloud / thick cloud** (U-Net, Singapore; pre-2021): Dev et al., arXiv 1903.06562. — [arXiv 1903.06562](https://arxiv.org/pdf/1903.06562)
- **MMST (multi-modal Swin Transformer)** adds meteorological sensor data to images for 7 WMO-based categories, but it is single-label. — [PMC10180870](https://pmc.ncbi.nlm.nih.gov/articles/PMC10180870/)

### Inferences
- For a hackathon, a single-label softmax over cloud genera is mis-specified when skies are mixed.
  - Multi-label: sigmoid per class plus binary cross-entropy, evaluated with per-class F1 and mAP (mean average precision).
  - Or a "dominant type + cloud fraction" two-head model.
  - Both match current practice better (Rosenberger 2025; Kim 2023).
- Okta/tenths is well defined and has operational ground truth (human observers, ceilometers, satellites). Cloud type has noisy, observer-dependent labels. That asymmetry largely explains why okta estimation is closer to "solved" than type classification.
- Solar-energy groups (DLR, UCSD) favour physically meaningful labels: layer height (low/mid/high), optical thickness, sun-disk visible. These map onto irradiance attenuation better than WMO genera do.

### Gaps
- No public all-sky (180°) dataset with per-image multi-label WMO genus annotations and an open licence was confirmed in this search. Whether Rosenberger's Vienna data are released was not verified.
- Inter-observer agreement on cloud genus labels (the label-noise ceiling) was not found in the sources reviewed.

---

## Q3. Temporal / video approaches for cloud-type classification

### Takeaway
Temporal modelling of all-sky image sequences is common in solar forecasting: transformers and LSTMs on image sequences, and video prediction. Very little peer-reviewed 2021–2026 work was found that uses frame sequences specifically to improve cloud-type classification. This is a genuine gap and a plausible hackathon angle: motion, texture evolution and cloud speed help separate, for example, cumulus from stratocumulus.

### Cited Findings
- **Fabel et al. (2024), "Combining Deep Learning and Physical Models: A Benchmark Study on All-Sky Imager-Based Solar Nowcasting Systems," *Solar RRL* 8(4), 2300808, doi:10.1002/solr.202300808 (DLR).**
  - Model: a transformer trained end-to-end on sequences of sky images plus irradiance measurements, making point forecasts up to 20 min ahead.
  - Compared against two hybrid physical systems, with and without the DL model.
  - A citing paper reports a 28-day benchmark dataset, and says the DL model beat the hybrids under most aggregation conditions at 0–20 min lead time [secondary summary; full text 403-blocked].
  — [Wiley](https://onlinelibrary.wiley.com/doi/full/10.1002/solr.202300808); [TUM portal](https://portal.fis.tum.de/en/publications/combining-deep-learning-and-physical-models-a-benchmark-study-on-/)
- **Paletta, Q., Arbod, G., Lasenby, J. (2021), "Benchmarking of deep learning irradiance forecasting models from sky images – An in-depth analysis," *Solar Energy* 224, 855–867; arXiv 2102.00721.** Four DL architectures on sequences of hemispherical sky images plus exogenous variables; about 20% forecast skill at 10 min ahead. Findings are covered under Q5. — [arXiv 2102.00721](https://arxiv.org/abs/2102.00721v3)
- **SkyGPT (Nie et al., 2023, arXiv 2306.11682):** probabilistic short-term solar forecasting from synthetic sky videos generated by a physics-constrained VideoGPT. The temporal model is used for forecasting, not classification. — [arXiv 2306.11682](https://arxiv.org/html/2306.11682v1)
- **CloudpredNet** (VQ-VAE + GPT-style transformer; predicts about 10 min of future ground-based cloud images) and **USF-Net** (arXiv 2511.09045; spatio-temporal fusion for extrapolating cloud image sequences) are both prediction, not classification. — [ResearchGate CloudpredNet](https://www.researchgate.net/publication/373570076_CloudpredNet_An_Ultra-Short-Term_Movement_Prediction_Model_for_Ground-Based_Cloud_Image); [arXiv 2511.09045](https://arxiv.org/pdf/2511.09045)
- **Zhang & Wang (June 2026), arXiv 2606.06102**, "Step-adaptive multimodal fusion network with multi-scale cloud feature learning for ultra-short-term solar irradiance forecasting."
  - Model: InceptionNeXt image features plus a TempAttnLSTM over meteorological time series.
  - Data: NREL data and PV stations in Shandong. Camera type not stated.
  - Target: irradiance, not cloud type.
  — [arXiv 2606.06102](https://arxiv.org/abs/2606.06102)
- **3D-CNN on consecutive cloud images:** a search summary mentions an earlier paper using a 3D-CNN on consecutive cloud images for classification (texture plus temporal cues). The primary source was not identified [unverified].
- **SKIPP'D** provides concurrent high-frequency sky video alongside images, so temporal methods can be tested on it. — [arXiv 2207.00913](https://arxiv.org/abs/2207.00913)

### Inferences
- The lack of temporal cloud-type classifiers probably persists for two reasons:
  - Labels are per-observation (for example, hourly synoptic reports), not per-frame.
  - The solar community, which owns most of the sequence data, optimises irradiance directly rather than cloud type.
- A cheap hackathon temporal baseline: stack 3–5 consecutive frames as channels, or compute optical-flow magnitude and direction features, then feed them to the same CNN. Compare against single-frame accuracy.

### Gaps
- No 2021–2026 peer-reviewed paper was confirmed that benchmarks single-frame vs multi-frame cloud-type classification on all-sky imagery.

---

## Q4. Cross-site / cross-camera generalization and domain shift

### Takeaway
Domain shift is well documented for sky-image irradiance forecasting. Models trained at one site work locally but show significant errors off-site. The best-supported remedies are pre-training on large, diverse multi-site data and then fine-tuning, plus physics-based output normalisation (clear-sky index) with few-shot calibration. Equivalent cross-camera studies for cloud-type classification were not found. Classification papers (Kim 2023, Rosenberger 2025) are single-site.

### Cited Findings
- **Nie, Y., Paletta, Q., Scott, A., Pomares, L. M., Arbod, G., Sgouridis, S., Lasenby, J., Brandt, A. (2024), "Sky image-based solar forecasting using deep learning with heterogeneous multi-location data: Dataset fusion versus transfer learning," *Applied Energy* 369; arXiv 2211.02108.**
  - Data: sky image datasets from three continents, collected by three research groups.
  - Compared: local models, global models trained on fused data, and locally fine-tuned transfer learning.
  - Main result: local models work locally but show "significant errors" off-site. Pre-training on a large, diverse source and transferring generally performed best.
  - Data efficiency: a fine-tuned model reached roughly baseline performance with 80% less local training data.
  - The global model can adapt to individual locations but may need more training effort.
  — [Stanford EAO](https://eao.stanford.edu/publications/journal-articles/sky-image-based-solar-forecasting-using-deep-learning-heterogeneous); [IDEAS/RePEc](https://ideas.repec.org/a/eee/appene/v369y2024ics030626192400850x.html); [arXiv 2211.02108](https://arxiv.org/abs/2211.02108v2)
- **Paletta, Q., Nie, Y., Saint-Drenan, Y.-M., Le Saux, B. (2024), "Improving cross-site generalisability of vision-based solar forecasting models with physics-informed transfer learning," *Energy Conversion and Management* (2024).**
  - Problem: deep models need years of local data, which industry cannot wait for.
  - Tested: zero-shot transfer, and few-shot calibration with a single day of local data.
  - Main result: normalising outputs with local clear-sky models helps transfer.
  - Reported skill gains (abstract): close to 25% in cloudy conditions and over 700% in clear-sky conditions compared with previous methods. Calibrating with overcast-weather data added further gains. Exact metric definitions not verified.
  — [HAL hal-04595797](https://hal.sorbonne-universite.fr/OIE/hal-04595797v1); [AMiner](https://aminer.org/pub/661f6bbf13fb2c6cf61e1ff6/improving-cross-site-generalisability-of-vision-based-solar-forecasting-models-with-physics)
- **SPIRIT (arXiv 2502.10307), "Short-term Prediction of solar IRradIance for zero-shot Transfer learning using Foundation Models":** uses foundation-model features for zero-shot cross-site transfer. Results not verified. — [arXiv 2502.10307](https://arxiv.org/html/2502.10307v2)
- **Transfer from Folsom (California) to Nottingham (UK)**, *Applied Energy* 2025, for very-short-term solar forecasting [unverified details]. — [Nottingham repository](https://nottingham-repository.worktribe.com/OutputFile/40555326)
- **Varaschin & Silva (2025), arXiv 2503.21966**, "Benchmarking Deep Learning-Based Methods for Irradiance Nowcasting with Sky Images": benchmarks across the Folsom, SIRTA and NREL datasets [details unverified]. — [arXiv 2503.21966](https://arxiv.org/html/2503.21966v1)
- **The ASI-based classification and cover papers found are single-site.** Kim et al. 2023 (Daejeon only) lists single site and one test year as limitations — [AMT 16, 5403](https://amt.copernicus.org/articles/16/5403/2023/). Rosenberger et al. 2025 used Vienna only — [Univ. Vienna record](https://imgw.univie.ac.at/en/about-us/staff/detailed-view-ucris/pure/ede67678-5eec-4a64-a3e2-1ca4378b6693/show/publ/Pure).
- **Paletta et al. (2023) review**, "Advances in solar forecasting: Computer vision with deep learning," *Advances in Applied Energy* 11, 100150, doi:10.1016/j.adapen.2023.100150. It calls for more cross-comparison of DL forecasting models; as reported by pv-magazine, it also calls for grid operators to build skills in these methods. — [DOAJ](https://doaj.org/article/2a0e4232abc1496f94c7c1eae607001b); [pv-magazine](https://www.pv-magazine.com/2023/09/20/computer-vision-for-solar-forecasts/)

### Inferences
- Sources of domain shift for fisheye cameras:
  - lens projection and field of view (180° vs 360°-marketed fisheyes);
  - sensor colour response and auto-exposure behaviour (critical for red/blue ratio cues);
  - dome type and soiling;
  - horizon obstructions;
  - latitude (sun path, so glare location);
  - local cloud climatology (class priors).
- In a hackathon on a single TU Berlin camera, a model trained on public datasets (for example SWIMCAT or GCD, captured with different cameras and fields of view) should be expected to degrade on TU Berlin images. Fine-tuning on even a small local labelled set is the evidence-backed remedy (Nie et al. 2024).
- Physics-informed normalisation works because it strips site-specific, predictable structure (sun geometry, clear-sky irradiance) from the target. The analogue for classification would be sun-position-aware masking and colour normalisation.

### Gaps
- No 2021–2026 study was found that trains a cloud-type classifier on one all-sky camera and tests it on a different camera or site.
- Exact numbers for off-site error inflation in Nie et al. (2024) were not extracted (full text not read).

---

## Q5. Link to solar irradiance nowcasting: does cloud type feed forecasting, or do end-to-end models bypass it?

### Takeaway
Modern intra-hour sky-image forecasting follows two paradigms.
- **Physical/hybrid pipelines (DLR, UCSD heritage):** segment clouds, estimate height and motion, assign transmittance, ray-trace shadows. They use cloud information explicitly, but usually as binary/layer/optical-thickness masks rather than WMO genera.
- **End-to-end deep models (Stanford/Nie, Cambridge/Paletta, DLR's 2024 transformer):** go from image sequences straight to irradiance or PV power, with no explicit cloud classification.

End-to-end models now match or beat hybrids at 0–20 min (Fabel 2024). They still lag events and act like "very smart persistence" (Paletta 2021). Evidence that explicit sky-condition classification helps exists but is modest: about 6% improvement with condition-specific sub-models in Nie et al. (2020). Cloud type has the clearest value as a regime label: model routing, uncertainty estimation, transmittance assignment, and choosing clear-sky frames.

### Cited Findings
- **End-to-end DL models behave like "very smart persistence" (Paletta, Arbod & Lasenby 2021).**
  - Setup: four DL architectures on sky-image sequences; about 20% forecast skill at 10 min (vs smart persistence).
  - Behaviour: models follow persistence in time while reducing its worst errors, and show a consistent temporal lag.
  - Failure: they often fail to anticipate clouds covering the sun, even when the camera has already captured them.
  - Evaluation: forecast skill plus ramp and time-distortion metrics.
  — [arXiv 2102.00721](https://arxiv.org/abs/2102.00721v3); [Papers with Code](https://physics.paperswithcode.com/paper/benchmarking-of-deep-learning-irradiance)
- **DLR's end-to-end transformer vs hybrid physical systems (Fabel et al. 2024).** The transformer, trained end-to-end on image sequences and irradiance, was compared with two hybrid systems over 0–20 min. Per a citing summary, DL beat the hybrids under most conditions [full numbers unverified]. — [Wiley](https://onlinelibrary.wiley.com/doi/full/10.1002/solr.202300808); [ResearchGate](https://www.researchgate.net/publication/376691245_Combining_deep_learning_and_physical_models_a_benchmark_study_on_all-sky_imager-based_solar_nowcasting_systems)
- **The same DLR line labels pixels as clear / low / mid / high cloud** rather than by type. The benchmark notes that most ASI methods only separate cloudy from clear because cloud types are visually similar and highly variable. — [ResearchGate (Fabel 2024)](https://www.researchgate.net/publication/376691245_Combining_deep_learning_and_physical_models_a_benchmark_study_on_all-sky_imager-based_solar_nowcasting_systems); [AMT 15, 797 (2022)](https://amt.copernicus.org/articles/15/797/2022/)
- **Explicit classification-then-predict (pre-2021, Stanford):** Nie, Y., Sun, Y., Chen, Y., Orsini, R., Brandt, A. (2020), "PV power output prediction from sky images using convolutional neural network: The comparison of sky-condition-specific sub-models and an end-to-end model," *J. Renewable Sustainable Energy* 12, 046101, doi:10.1063/5.0014016.
  - Pipeline: classify sky condition first, either with a CNN trained on clear-sky-index labels or with a physics-based threshold on fractional cloudiness, then route each image to a condition-specific sub-model.
  - Result (per abstract): about 6% better than the end-to-end CNN overall (7% sunny, 6% cloudy), with 6% fewer trainable parameters.
  - Note: the classes are sunny/cloudy, not WMO genera.
  — [X-MOL record (abstract)](https://www.x-mol.com/paper/1300490544001290240); [Stanford EAO PV forecasting publications](https://eao.stanford.edu/publications/photovoltaic-output-forecasting)
- **Cloud type as a transmittance prior (DLR, pre-2021).** Nouri et al. (2019), "Determination of cloud transmittance for all sky imager based solar nowcasting," *Solar Energy*. It states that cloud-type classification could improve how transmittance is assigned, but presents this as potential rather than demonstrated. The same source says ASIs support forecasts up to about 30 min ahead, and up to 60 min when combined with satellite. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0038092X19301306)
- **Classification for uncertainty (DLR, pre-2021).** The real-time uncertainty study classifies conditions into 8 DNI variability classes and up to nine cloud types plus "multi-cloud" to attach uncertainty to ASI nowcasts. — [ResearchGate](https://www.researchgate.net/publication/332964622_Real-Time_Uncertainty_Specification_of_All_Sky_Imager_Derived_Irradiance_Nowcasts)
- **Classification as a pipeline utility.** In the infrared nowcasting study, the cloud classifier selects clear-sky images for background modelling and flags which images need segmentation. — [arXiv 2101.08694](https://arxiv.org/html/2101.08694v4.pdf)
- **Single-layer assumption.** MACIN, a stereo two-camera nowcasting model validated with synthetic cloud data, derives cloud-base height stereographically and assumes a single cloud layer. That is exactly the case where multi-layer or type information would matter. — [AMT 16, 3257 (2023)](https://amt.copernicus.org/articles/16/3257/2023/)
- **Weather-type / regime routing is still used in PV forecasting.** Examples: 2025–2026 papers that cluster weather types or classify weather before forecasting (CNN–Autoformer with sky-image cloud features), and an older SVM cloud classification from total-sky images for PV forecasting (pre-2021) that the authors say improved accuracy. Gains not verified. — [MDPI Energies 19(17):3978](https://www.mdpi.com/1996-1073/19/17/3978); [ResearchGate: weather classification + dynamic cloud tracking](https://www.researchgate.net/publication/401285782_Ultrashort-term_PV_power_forecasting_based_on_weather_classification_and_dynamic_cloud_tracking_deterministic_and_probabilistic_modeling); [ResearchGate: SVM cloud classification for PV forecasting](https://www.researchgate.net/publication/282988657_SVM_based_cloud_classification_model_using_total_sky_images_for_PV_power_forecasting)
- **SKIPP'D dataset: Nie, Y., Li, X., Scott, A., Sun, Y., Venugopal, V., Brandt, A. (2023), "SKIPP'D: A SKy Images and Photovoltaic Power Generation Dataset for short-term solar forecasting," *Solar Energy* 255, 171–179; arXiv 2207.00913 (Stanford EAO group).**
  - Content: three years (2017–2019) of quality-controlled, down-sampled sky images and PV power; plus raw high-resolution images, concurrent sky video and a code base.
  - Camera: per later users, a fisheye camera; raw images 2048×2048, video at 20 fps, PV data at 1-min resolution; daytime only.
  - Labels: no cloud-type labels are mentioned. Its targets are PV power. [Benchmark image size of 64×64 is from memory and unverified.]
  — [arXiv 2207.00913](https://arxiv.org/abs/2207.00913); [Hugging Face torchgeo/skippd](https://huggingface.co/datasets/torchgeo/skippd)
- **The irradiance-forecasting community is converging on end-to-end and multi-sensor DL.** The Paletta et al. (2023) review covers DL on sky cameras, satellites and sensor networks, and argues that physical models and numerical weather prediction (NWP) struggle to assimilate cloud information. — [DOAJ](https://doaj.org/article/2a0e4232abc1496f94c7c1eae607001b); [OSTI](https://www.osti.gov/pages/biblio/1997245-advances-solar-forecasting-computer-vision-deep-learning)

### Inferences
- **Answer to the key question:** for point irradiance forecasts, end-to-end models largely bypass explicit WMO cloud-type classification, and they perform at least as well as hybrids at 0–20 min. Cloud-type or regime information is still useful in four places:
  1. **Conditioning or routing:** about 6% gain in Nie 2020.
  2. **Uncertainty and probabilistic forecasting:** variability classes in DLR work.
  3. **Physical pipelines:** transmittance and cloud-layer assumptions (DLR; MACIN's single-layer assumption).
  4. **Explanation and diagnostics:** why a forecast failed, for example thin cirrus vs cumulus near the sun.
  
  The "very smart persistence" lag (Paletta 2021) suggests that DL models do not yet exploit cloud dynamics well. Physically meaningful intermediate representations (cloud layer, type, motion) are a candidate fix, though no definitive study was found.
- For a hackathon pitch, cloud type can be framed as an interpretable regime signal for solar nowcasting. Examples: "cumulus present → expect ramps; overcast stratus → low and stable output; cirrus → small attenuation, glare-prone detection". This framing is more defensible than claiming cloud type is required for forecasting.

### Gaps
- No 2021–2026 controlled study was found that adds WMO cloud-type labels as an auxiliary input or multi-task head to an end-to-end ASI irradiance model and reports the gain. It is an open question.
- Fabel 2024 numbers (RMSE, forecast skill by variability class) and Nie 2020 metric definitions were not verified from full texts.
- UC San Diego / Kleissl group 2021–2026 work linking cloud classification to forecasting was not surfaced. Their known contributions are earlier (TSI/USI forecasting). No recent Kleissl paper on cloud-type classification was confirmed.
- CSP plants: DLR ASI nowcasting targets DNI for concentrating solar power (CSP), as the DNI-variability classes show. No 2021–2026 operational CSP deployment paper was retrieved in this search.
- EKO all-sky cameras were not specifically investigated.

---

## Q6. Daylighting / lighting-technology link: CIE standard general sky types, sky luminance from images, and TU Berlin Lichttechnik

### Takeaway
In lighting research, sky images matter less for cloud genera and more for **sky luminance distribution**. The CIE standard general sky (CIE S 011 / ISO 15469) defines 15 relative luminance distributions (5 overcast, 5 intermediate, 5 clear) used in daylighting design and simulation. Classifying an image into one of those 15 types, or estimating luminance per sky patch from calibrated HDR fisheye images, is an active niche: an ANN on 1,500 Burgos images (2021), HDR-based sky-type selection, and VAE-LSTM radiance prediction in Hong Kong (2025).

TU Berlin's Fachgebiet Lichttechnik (Prof. Stephan Völker; Dr. Martine Knoop, daylight specialist) runs a rooftop daylight measuring site with a luminance sky scanner and a spectral sky scanner (145 patches, every 2 minutes, since 2014/2015). Their published sky work is on spectral sky models, the Berlin daylight locus, and HDR/camera luminance metrology, not on fisheye cloud classification. No TU Berlin Lichttechnik publication on 180° camera cloud classification was found.

### Cited Findings
- **CIE standard general sky.** ISO 15469 / CIE S 011 groups skies into 15 standard types: 5 clear, 5 partly cloudy/intermediate, 5 overcast. The standard citations (CIE S 011/E:2003; ISO 15469:2004) are from prior knowledge and were not fetched. — [Sky-camera patent describing the scheme](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11746594); [Sky camera system patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10253564)
- **Granados-López, D., et al. (2021), "Pixel-Based Image Processing for CIE Standard Sky Classification through ANN," *Complexity* 2021, 2636157, doi:10.1155/2021/2636157.**
  - Data: 1,500 sky images from Burgos, Spain, about 100 per CIE type, labelled with concurrent sky-scanner data.
  - Model: ANN on pixel features (not a deep CNN).
  - Finding: blue monochromatic channels improved classification, both for the 15 CIE types and for simpler schemes. The authors conclude fisheye cameras can substitute for sky scanners for this task.
  - Co-author list beyond the first author not verified.
  — [Wiley/Complexity](https://onlinelibrary.wiley.com/doi/10.1155/2021/2636157); [ResearchGate](https://www.researchgate.net/publication/357214911_Pixel-Based_Image_Processing_for_CIE_Standard_Sky_Classification_through_ANN)
- **Choosing the CIE type from HDR fisheye images (Univ. Navarra).** "Evaluation of two procedures for selecting the CIE standard sky type using high dynamic range images" uses DSLR auto-exposure-bracketed HDR fisheye images. A related CCD-camera study selects the CIE type with the lowest CV(RMSE) of patch-by-patch luminance across 145 patches, and found the Igawa model fit measured luminance better than CIE or Perez. Year not verified. — [Univ. Navarra repository](https://academica-e.unavarra.es/handle/2454/39382); [Sustainability 10(5):1556, "Sky Luminance Measurements Using CCD Camera…"](https://doi.org/10.3390/su10051556)
- **Hong Kong (2025): CIE classification plus VAE-LSTM.** Short-term prediction of all-sky radiance distribution, combining CIE sky classification with a VAE-LSTM. Image sequence length, resolution and weather conditions affect accuracy. Authors not verified. — [ResearchGate 388343476](https://www.researchgate.net/publication/388343476_Short-term_prediction_of_All-Sky_radiance_distribution_based_on_CIE_sky_classification_and_VAE_LSTM_model)
- **Code: EPFL LIPID lab sky categorisation (GitHub, Poletto).** Uses a ResNet50 backbone with an MLP head for CIE-related daylit sky categorisation, and proposes a lighter three-class sky-condition target as an alternative to the 15 CIE types. Accuracy unverified; code only. — [GitHub ArnaudPoletto/lipid-daylit-sky-categorization](https://github.com/ArnaudPoletto/lipid-daylit-sky-categorization)
- **HDR sky imaging in daylighting simulation:** Inanici, Abboushi, Safranek (2023), "Evaluation of sky spectra and sky models in daylighting simulations," *Lighting Research & Technology*, doi:10.1177/14771535221103400. — [SAGE](https://journals.sagepub.com/doi/10.1177/14771535221103400)
- **TU Berlin Lichttechnik daylight measuring site:**
  - History: operated "since the early 1990s"; recently reactivated and expanded under the project "Use of Daylight in Buildings IV". Parameters are recorded every two minutes.
  - Instruments:

    | Measured parameter | Instrument | Maker |
    |---|---|---|
    | Global irradiance | Pyranometer | Kipp & Zonen |
    | Direct irradiance | Pyrheliometer | Kipp & Zonen |
    | Direct illuminance | Luxmeter with tube | TU Berlin |
    | Horizontal and four vertical illuminances | Daylight photometer head | PRC Krochmann |
    | Luminance of 145 sky patches | Luminance sky scanner | PRC Krochmann |
    | Spectral radiance of 145 sky patches | Spectral sky scanner (on the EN building roof) | Czibula & Grundmann |

  - Spectral sky scanner: described as the "core of the measuring site". Measuring since October 2014; tested and calibrated in the first half of 2017.
  - The page mentions no all-sky, fisheye or HDR camera.
  — [TU Berlin Laboratories and Workshops](https://www.tu.berlin/en/li/institutions-and-services/laboratories-and-workshops)
- **TU Berlin "Labs in focus: Sky Scanner" page:**
  - People: Prof. Stephan Völker (head), Dr. Martine Knoop (deputy, daylight specialist).
  - Instrument: the spectral sky scanner is described as "one of just four in the world", measuring "every two minutes in 145 different directions" (the page says since 2015).
  - Goals: characterise daylight and why it benefits wellbeing, and inform building design.
  - Related work: Nils Weber's simplified, lower-cost daylight sensor, aimed at city-wide sensor networks to map available daylight.
  - The page mentions no camera.
  — [TU Berlin: A closer look at TU Berlin's labs: Measuring the Sky](https://www.tu.berlin/en/research/our-labs-in-focus/sky-scanner)
- **Spectral and colour publications from the TU Berlin scanner data:**
  - Diakite & Knoop, "Data-driven spectral sky models: A review", builds on a large spatially, spectrally and temporally resolved dataset from TU Berlin. Per a secondary summary, luminance-based sky spectrum models did reasonably well under overcast skies, but errors were 3–4.5× larger under clear skies. The year (around 2019–2021) and venue were not verified. — [Semantic Scholar](https://www.semanticscholar.org/paper/Data-driven-spectral-sky-models:-A-review-Diakite-Knoop/d610e7793bed91ec52b9b6482c2c65ae92301c7e)
  - The CIE x046:2019 paper OP31, "Approach to analyse seasonal and geographical variations in daylight", covers the Berlin daylight locus. — [CIE x046-OP31 PDF](https://files.cie.co.at/x046_2019/x046-OP31.pdf)
  - IEA SHC Task 61 / EBC Annex 77 Subtask C3 technical report, "Spectral sky models for advanced daylight simulations". TU Berlin involvement is likely but not verified. — [IEA SHC report](https://www.iea-shc.org/Data/Sites/1/publications/IEA-SHC-Task61--Technical-Report-C3-Spectral-sky-models.pdf)
  - LEUKOS (2021), "Reconstruction of Daylight Spectral Power Distribution Based on Correlated Color Temperature: A Comparative Study between the CIE Approach and Localized Procedures…", doi:10.1080/15502724.2021.1989310. Authors and TU Berlin affiliation not verified. — [Taylor & Francis](https://www.tandfonline.com/doi/full/10.1080/15502724.2021.1989310)
  - Knoop et al. (2018/2019), LEUKOS, "Methods to Describe and Measure Lighting Conditions in Experiments on Non-Image-Forming Aspects", doi:10.1080/15502724.2018.1518716. — [Taylor & Francis](https://www.tandfonline.com/doi/full/10.1080/15502724.2018.1518716)
  - Damage and recalibration: a search summary indicates the scanner was damaged during a TU Berlin building renovation and will be recalibrated with a new strategy after repair [unverified; source page not identified].
- **TU Berlin camera-based luminance metrology:**
  - The 2021/22 annual report lists a project calibrating a digital camera to measure luminance (road-lighting context). — [Jahresbericht 2021/22](https://www.static.tu.berlin/fileadmin/www/10002179/PDF/Jahresberichte/2023-04-21_--_Voelker_2022_Jahresbericht_annual-report_2021-22_Fachgebiet_Lichttechnik.pdf)
  - The EU HiDyn project worked on HDR imaging traceability (skyglow and glare among the use cases). — [HiDyn](https://www.tu.berlin/li/forschung/projekte/abgeschlossene-projekte/hidyn-1)
  - Nils Weber's 2017 Lux junior paper develops a simplified sensor resolving spectrum and direction. — [TU Ilmenau Lux junior 2017 PDF](https://www.tu-ilmenau.de/fileadmin/Bereiche/MB/lichttechnik/Lux_junior/2017/Weber_Luxjunior_2017.pdf)
  - The completed "Loss of the Night" project (2013–2015) studied night-sky brightening. — [TU Berlin completed projects](https://www.tu.berlin/en/li/research/projects-2/completed-projects)

### Inferences
- **Why a lighting-technology chair would record 180° sky images (inference, not confirmed by TU Berlin):**
  - The chair already measures sky luminance and spectral radiance at 145 patches (the Tregenza-style subdivision used in CIE daylight measurement practice; this mapping is from prior knowledge).
  - A fisheye camera adds much higher spatial resolution, near-instant capture (a scanner takes time per scan), cloud morphology context, and a cheap path to CIE sky-type classification. Granados-López 2021 shows a camera can replace a scanner for that task.
  - Camera and scanner together give co-located ground truth: scanner luminance per patch can label camera images with CIE sky types or calibrate camera pixels to luminance. This is a natural hackathon dataset design.
  - The hosts' framing (solar power, weather forecasts, satellite observation) is broader than daylighting. Cloud type and cloud cover from the camera could serve all three, and also explain daylight variability (for example, overcast skies giving near-CIE overcast distributions).
- A hackathon team could propose predicting CIE sky type or "clear / intermediate / overcast" alongside cloud type. This connects directly to the host chair's research (daylight availability and sky models).
- If the TU Berlin camera images are low dynamic range (single exposure), the sun region is saturated and absolute luminance cannot be recovered. This limits luminance-distribution work but not cloud-type classification.

### Gaps
- No TU Berlin Lichttechnik publication (2021–2026) on fisheye/all-sky camera cloud classification or camera-based sky luminance mapping was found. Their published sky work is scanner-based spectral sky modelling.
- Camera model, HDR capability, sampling interval and whether TU Berlin co-records the camera with the sky scanner are unknown and should be asked at the hackathon.
- No 2021–2026 deep-CNN paper benchmarking 15-class CIE sky-type classification from all-sky images with scanner ground truth was found. The confirmed 2021 work is an ANN; the ResNet work is a GitHub repository.

---

## Q7. Which problems remain unsolved, and why? (synthesis across Q1–Q6)

### Takeaway
The unsolved problems are mostly data and physics problems, not architecture problems:
- labels are expensive and noisy;
- cameras differ and drift (lens, exposure, soiling);
- the sun saturates sensors;
- twilight and night have little signal;
- the solar community's own incentives push towards end-to-end irradiance targets rather than cloud-type labels.

### Cited Findings
- **Label cost and imbalance.** Self-supervised pretraining improved four-class ASI segmentation from 82.1% (ImageNet init) to 85.8% because unlabelled images are plentiful and masks are costly — [Fabel et al. 2022, AMT](https://amt.copernicus.org/articles/15/797/2022/). Multi-label WMO classification needed class-specific resampling against extreme imbalance and still showed miscalibration in heavily augmented classes — [Rosenberger et al. 2025](https://imgw.univie.ac.at/en/about-us/staff/detailed-view-ucris/pure/ede67678-5eec-4a64-a3e2-1ca4378b6693/show/publ/Pure).
- **Visual ambiguity between types.** Most ASI methods only separate cloudy from clear because cloud shapes vary and types look alike. — [Fabel et al. 2024 (ResearchGate)](https://www.researchgate.net/publication/376691245_Combining_deep_learning_and_physical_models_a_benchmark_study_on_all-sky_imager-based_solar_nowcasting_systems)
- **Cross-site errors and data needs.** Models show significant errors off-site and need years of local data. Transfer learning cuts local data needs by about 80%, and clear-sky normalisation and one-day calibration help. — [Nie et al. 2024](https://arxiv.org/abs/2211.02108v2); [Paletta et al. 2024](https://hal.sorbonne-universite.fr/OIE/hal-04595797v1)
- **Physics and sensor limits.** Glare and circumsolar saturation cause false cloud labels ([Atmosphere 2026](https://doi.org/10.3390/atmos17020142); [Hasenbalg 2020](https://www.researchgate.net/publication/340016810_Benchmarking_of_six_cloud_segmentation_algorithms_for_ground-based_all-sky_imagers)). Soiling mimics cloud ([UCSD](https://www.researchgate.net/publication/260997647_Solar_irradiance_forecasting_using_a_ground-based_sky_imager_developed_at_UC_San_Diego)). Twilight sky glow degrades cloud cover estimation ([Kim et al. 2023](https://amt.copernicus.org/articles/16/5403/2023/)). HDR post-processing lacks standardisation ([HiDyn](https://www.tu.berlin/li/forschung/projekte/abgeschlossene-projekte/hidyn-1)).
- **Forecasting dynamics unsolved.** DL nowcasts lag and miss sun-occlusion events even when the camera sees them coming. — [Paletta et al. 2021](https://arxiv.org/abs/2102.00721v3)
- **Missing 3-D information.** Single-camera images lack the 3-D judgement human observers use ([Kim et al. 2023](https://amt.copernicus.org/articles/16/5403/2023/)). Stereo systems still often assume a single cloud layer ([MACIN, AMT 2023](https://amt.copernicus.org/articles/16/3257/2023/)).

### Inferences
- Persistence of each gap, by cause:
  - **Data cost and labels.** Expert WMO genus labelling is slow and inconsistent. Okta has operational ground truth, cloud type mostly does not, so cloud cover progresses faster.
  - **Hardware diversity.** Each site uses different lenses, sensors, domes and exposure logic, and public datasets are small and camera-specific. This makes cross-camera benchmarks rare.
  - **Physics.** Saturation near the sun, low twilight and night signal, and 2-D projections of 3-D multi-layer clouds are information limits that no classifier fully overcomes.
  - **Incentives.** Solar forecasting (the best-funded user of ASIs) optimises irradiance error end-to-end, so cloud-type classifiers get little downstream validation. Daylighting uses CIE luminance types, not cloud genera, so cloud-type work sits between communities.
- **Hackathon-ready contributions, ranked by feasibility for an ML newcomer:**
  1. Fixed horizon mask plus sun-position mask, with a before/after accuracy comparison.
  2. A multi-label head (sigmoid plus binary cross-entropy) or a "cloud cover + dominant type" two-head model.
  3. Separate reporting of day / twilight / night performance, with zenith-angle bins as in Kim 2023.
  4. Fine-tuning a pretrained backbone on a small local labelled set, with the off-the-shelf model as baseline, echoing the Nie 2024 transfer findings.
  5. A short frame-stack temporal baseline.
  6. Mapping outputs to solar regimes (ramp risk) or CIE clear/intermediate/overcast, to connect with the hosts' motivations.

### Gaps
- No quantitative study was found that compares how much each factor (labels vs hardware vs physics) contributes to cloud-type classification error.
- The hackathon dataset's specifics (labels, HDR or not, frame rate, co-located irradiance or scanner data) are unknown and determine which of these gaps can actually be addressed.
