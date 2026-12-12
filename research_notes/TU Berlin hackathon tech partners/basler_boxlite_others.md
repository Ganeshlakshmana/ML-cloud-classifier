# TU Berlin ML Hackathon (12 Dec 2026): less-prominent partners (Basler, BoxLite, Science & Startups, ECDF, Stiftung Innovation in der Hochschullehre)

Research done 12 Dec 2026, limited to about 15 tool calls. Pages fetched directly: Luma event page, pypylon GitHub README, BoxLite README, science-startups.berlin, digital-future.berlin, stiftung-hochschullehre.de. Basler pylon AI facts come from Basler pages via search snippets: a direct fetch of baslerweb.com returned HTTP 406.

## Q0. What does the event page itself say about these partners and the challenge?

### Takeaway
The Luma page text names only Anthropic, n8n and Nebius. None of the five partners in this file are mentioned, so they probably appear only as cover-image logos. No partner prizes are listed. The organizer and data source are named, though, and that sets up the partner pitch angles below.

### Cited Findings
- The event is the "TU Berlin Machine Learning Hackathon", organized by the **Department of Artificial Intelligence and Land Use Change at TU Berlin**. Hosts on Luma: Sarib and Annette Rudolph. — [Luma](https://luma.com/vjpy6vb2)
- The challenge is to classify cloud types from **180° sky camera images recorded by TU Berlin's Chair of Lighting Technology**. The page names no camera model or brand. Stated motivation: solar power supply, weather forecast accuracy, and satellite observation. — [Luma](https://luma.com/vjpy6vb2)
- Judging: the top 5 leaderboard teams give 2-minute pitches, and teams that don't place first can still win through their pitch. Winner gets $1,000 in Anthropic API credits "and more". Every participant gets $100 in Anthropic credits, n8n Pro and Nebius GPU access. — [Luma](https://luma.com/vjpy6vb2)
- Schedule: doors 12:00, opening 13:00, hacking 13:30–18:30, pitches 18:45, awards 19:15. Venue: TU Berlin Institute of Mathematics, Building MA, Room MA043, Str. des 17. Juni 136. — [Luma](https://luma.com/vjpy6vb2)
- The page text does not mention Basler, BoxLite, Science & Startups, ECDF, or Stiftung Innovation in der Hochschullehre. — [Luma](https://luma.com/vjpy6vb2)

### Inferences
- The pitch is 2 minutes, so a partner reference has to fit in one sentence or one slide. A single "deployment and impact" slide (edge camera via Basler, startup path via Science & Startups, open teaching notebook via the Stiftung) covers three partners in about 15 seconds.
- These partners probably have reps or judges in the room (inference from the logos only). Short, accurate references will likely land better than heavy integrations.

### Gaps
- The judges, the judging rubric beyond "pitch", and any partner reps attending are not published.
- The camera hardware used by the Chair of Lighting Technology was not found. It is unknown whether it is a Basler camera (see Q1).

## Q1. Basler: what it offers, fisheye/sky-camera link, and an edge-deployment angle

### Takeaway
Basler makes industrial machine-vision cameras. **pypylon** is its official, BSD-3-licensed Python binding, with prebuilt wheels for macOS arm64, so it installs on the team's Mac. Basler's **pylon AI** runs ONNX models inside its vTools pipeline, so "our timm model exported to ONNX can drop into a Basler pylon AI pipeline" is a defensible pitch line. I found **no evidence** that Basler sells a fisheye all-sky camera, or that the hackathon images come from a Basler camera.

### Cited Findings
- pypylon is "the official python wrapper for the Basler pylon Camera Software Suite". It controls Basler cameras and includes the pylon Data Processing API. License: BSD-3-Clause. — [GitHub basler/pypylon](https://github.com/basler/pypylon)
- Install: `pip3 install pypylon`. Supports Python 3.9–3.15 on Windows x64, Linux x86_64/aarch64, and **macOS x86_64 and arm64 (macOS 14 Sonoma or newer)**. The full pylon SDK is recommended but not required for the binary wheel. — [GitHub basler/pypylon](https://github.com/basler/pypylon)
- README grab pattern: `with pylon.InstantCamera(pylon.FirstFound) as camera:` → `camera.StartGrabbingMax(100)` → `while camera.IsGrabbing():` → `with camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException) as grab_result:` → `if grab_result.GrabSucceeded():` → `grab_result.GetFirstImageDataComponent().Array` gives a NumPy array. (Older samples use `pylon.TlFactory.GetInstance().CreateFirstDevice()` plus `grabResult.Array`. The current README uses `pylon.FirstFound`.) — [GitHub basler/pypylon](https://github.com/basler/pypylon)
- pypylon 26.06 has breaking changes. For example, `cam.Gain = 42` is deprecated in favour of `cam.Gain.Value = 42`. — [GitHub basler/pypylon](https://github.com/basler/pypylon)
- The README mentions hardware-free "Camera Emulation" test suites (`pytest tests/genicam tests/pylon/emulated ...`). — [GitHub basler/pypylon](https://github.com/basler/pypylon)
- **pylon AI** has two parts: the pylon AI Platform, a web app that optimizes models using image data, and **pylon AI vTools**, add-ons that run models inside pylon vTools workflows. Models must be **ONNX**, which covers PyTorch, TensorFlow and NVIDIA TAO. Inference runs on **NVIDIA Triton Inference Server**, installed via a pylon supplementary package. Basler provides no pretrained models. The Platform has a 30-day free trial and the AI vTools a 180-day trial. Basler also pitches it for "benchmarking of your own AI models directly on the target hardware". — [Basler pylon AI](https://www.baslerweb.com/en/software/pylon-ai/); [Basler docs: Introduction to pylon AI](https://ja.docs.baslerweb.com/introduction-to-pylon-ai) (via search snippets; a direct fetch returned HTTP 406)
- Basler's embedded support reportedly includes the NXP i.MX 8M Plus. — Cisco white paper on AI machine vision, via search snippet: [Cisco WP](https://www.cisco.com/c/en/us/solutions/collateral/artificial-intelligence/accelerating-ai-machine-vision-wp.pdf) (not fetched; low confidence)
- All-sky cameras in solar and meteorology research usually use other hardware. DLR's Eye2Sky network (about 30 stations, one sky image every 30 s) uses **Mobotix Q25** cloud cameras with ventilation and heating. Other systems use Canon DSLRs with Sigma fisheye lenses. — [DLR Eye2Sky](https://www.dlr.de/en/ve/research-and-transfer/expertise/laboratories-infrastructures/eye2sky); [Wikipedia: Whole sky camera](https://en.wikipedia.org/wiki/Whole_sky_camera)
- A search for Basler-branded fisheye all-sky cameras returned no Basler products. — (negative search result; see Gaps)

### Inferences
- **Claim to avoid:** don't say the dataset came from a Basler camera unless the organizers confirm it at the 13:00 opening. Ask the Basler rep or the Chair of Lighting Technology. If it is a Basler camera, the edge-deployment story gets much stronger.
- **Pitch line (inference):** "Basler cameras plus a fisheye lens and our ONNX classifier give a low-cost, industrial-grade all-sky imager for PV plants. It's an alternative to bespoke sky imagers like Mobotix-based Eye2Sky stations."

#### Fast integration ideas (<1–2 h)
1. **ONNX export (15–20 min):** `torch.onnx.export(model, dummy, "cloudnet.onnx", opset_version=17, dynamic_axes={"input":{0:"b"}})`. Check that `onnxruntime` predictions match the PyTorch ones, and report CPU latency per image as an "edge budget" number. This is the artifact that pylon AI vTools consume (ONNX-only, verified above), so one slide can say "pylon AI-ready".
2. **`edge_capture.py` (30–45 min):** a capture loop that uses pypylon if a camera is found and otherwise falls back to a folder of test images. Pattern: `InstantCamera(pylon.FirstFound)` → `StartGrabbing` → `RetrieveResult` → `.Array` → fisheye preprocessing (circular mask and resize, as in train.py) → `onnxruntime` session → print class and confidence. Wrap the pypylon part in `try/except` so the demo runs without hardware.
   - Unverified (from memory of pypylon samples, not confirmed this session): setting env var `PYLON_CAMEMU=1` before import creates emulated cameras, which pypylon can grab from. Emulated cameras can reportedly load images from a directory via the `ImageFilename` / `ImageFileMode` features. If that works on the Mac wheel, the demo can show a "Basler (emulated)" camera streaming the test set. Test before claiming it.
3. **Edge benchmark table:** model size (MB), parameter count, ONNX CPU latency on M-series, and accuracy. For the pitch: "a small timm backbone runs at X ms/frame on CPU, so a sky image every 30 s (Eye2Sky cadence) needs under 1% of an embedded CPU." The Eye2Sky cadence is cited above; the latency figure has to come from the team's own measurement.
4. Optional: int8 dynamic quantization of the ONNX model (`onnxruntime.quantization.quantize_dynamic`) as an "embedded-ready" bonus. Mention NXP i.MX 8M Plus class hardware only with the low-confidence caveat.

### Gaps
- Not verified: whether Basler sells fisheye lenses or a sky-imaging reference design. It is also unknown whether TU Berlin's Chair of Lighting Technology uses Basler cameras for its 180° sky images.
- Not verified this session: the current product names of Basler embedded vision kits (e.g., NXP/NVIDIA dev kits) and the full pylon AI vTools list. The baslerweb.com fetch failed with HTTP 406.
- `PYLON_CAMEMU` emulation and image-folder loading on macOS arm64 were not verified against the docs.

## Q2. BoxLite: what it is and how to use it in ~1 hour

### Takeaway
BoxLite (github.com/boxlite-ai/boxlite, Apache-2.0) is an open-source, daemonless **micro-VM sandbox for AI agents**. It runs OCI/Docker images in hardware-isolated VMs, has Python, Node, Go and Rust SDKs plus a CLI, and **supports macOS on Apple Silicon via Hypervisor.framework**. A fast use is to let a Claude agent run untrusted analysis or audit code inside a BoxLite box against the team's predictions.

### Cited Findings
- Tagline: "The compute substrate for AI agents". It runs OCI container images inside hardware-isolated micro-VMs that can keep state across sessions. Each box has its own kernel, plus seccomp/sandbox-exec and resource limits. — [BoxLite README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)
- It is daemonless: usable as an embedded library without root or a background service, with an optional server mode. It is OCI-native and runs images such as `python:slim` and `node:alpine`. — [BoxLite README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)
- Platforms: **macOS Apple Silicon (macOS 12+) via Hypervisor.framework**, Linux x86_64/ARM64 with KVM, and Windows via WSL2 with KVM. — [BoxLite README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)
- Install: Python `pip install boxlite` (Python 3.10+); Node `npm install @boxlite-ai/boxlite`; Go `go get github.com/boxlite-ai/boxlite/sdks/go`; Rust `cargo add boxlite ...`; CLI `curl -fsSL https://sh.boxlite.ai | sh` or `cargo install boxlite-cli`. — [BoxLite README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)
- Python quickstart: `async with boxlite.SimpleBox(image="python:slim") as box: result = await box.exec("python", "-c", "print('Hello from BoxLite!')"); print(result.stdout)` — [BoxLite README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)
- Features: egress restriction via `allow_net`, secrets injected at the host proxy, bidirectional file copy, port forwarding, and persistence (stop/restart, clone, and export as `.boxlite` archives). Self-hosted "agentic cloud" deployment into AWS or GCP. GPU support is not mentioned. — [BoxLite README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)
- Agent integrations: a Pydantic AI sandbox backend, `boxlite-openai-agents` (sandbox client for the OpenAI Agents SDK), and a community guide for running Claude Code inside a BoxLite micro-VM. — [Pydantic AI docs: BoxLite sandbox](https://pydantic.dev/docs/ai/harness/boxlite-sandbox/); [PyPI boxlite-openai-agents](https://pypi.org/project/boxlite-openai-agents/); [BoxLite README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)
- An MCP server, **`boxlite-mcp`**, is on PyPI. Its docs show the Claude Code install `claude mcp add boxlite -- uvx boxlite-mcp`. — [PyPI boxlite-mcp](https://pypi.org/project/boxlite-mcp/0.2.4/) (seen in search snippet; page not fetched; the main README does not mention the MCP server)
- The project was previously under `boxlite-labs`. A fork exists at github.com/fglogan/boxlite and is not official. — [boxlite-labs examples](https://github.com/boxlite-labs/boxlite-python-examples); [search result listing](https://github.com/fglogan/boxlite)

### Inferences
- **Best fit for this team:** "safe agentic analysis". A Claude agent (Anthropic credits are provided) writes and runs analysis code in a BoxLite box, isolated from the team's laptop and data except for files copied in explicitly. This pairs two partners (Anthropic and BoxLite) in one story.
- GPU or MPS is unlikely to be available inside the micro-VM (inference: GPU isn't mentioned, and VMs on macOS generally don't expose Metal). Keep training and inference on the host and use the box only for CPU-light audit and analysis scripts.

#### Fast integration ideas (<1 h)
1. **Prediction auditor (30–45 min):** after `predict.py` writes `preds.csv` (plus val-set labels), a short Python script uses `boxlite.SimpleBox(image="python:slim")`. It copies in the CSV and an analysis script (Claude-generated or hand-written: confusion matrix, per-class recall, calibration/ECE, low-confidence images list) and execs it in the box. It sets no network or uses `allow_net` restricted, then copies results out. Pitch line: "AI-written analysis code never touches the host. It runs in a hardware-isolated micro-VM."
2. **Claude Code + MCP (10–15 min, if it works):** `claude mcp add boxlite -- uvx boxlite-mcp`, then ask Claude Code to "run stress.py-style robustness checks inside a BoxLite sandbox". Verify first: the MCP package was seen only in search snippets.
3. **Reproducibility capsule:** export the box as a `.boxlite` archive containing the inference script plus ONNX model, so judges can "reproduce our prediction in one command". This doubles as the Stiftung "reproducible teaching artifact" angle (Q5).
- Risk: the first image pull needs internet and may be slow on venue Wi-Fi. Pre-pull `python:slim` before 13:30.

### Gaps
- GitHub star count, company or maintainer identity, and the exact `boxlite-mcp` tool list were not verified.
- Untested whether the Python SDK API (e.g., file copy method names) matches the quickstart on the current release. Check `help(boxlite)` before relying on file copy.

## Q3. Science & Startups: what it offers and a startup pitch angle

### Takeaway
Science & Startups is the joint, free, equity-free startup service of FU, HU and TU Berlin, with Charité. It offers funding-program support (Berliner Startup Stipendium, EXIST, AI NATION), incubators and coaching, and was ranked top 12 in Europe in the FT's 2026 start-up hub ranking. The pitch angle is a commercial path: "sky-camera cloud classification as a product for PV plant operators and grid operators", with a named next step via AI NATION or the Berliner Startup Stipendium.

### Cited Findings
- It is the joint startup service of Freie Universität Berlin, Humboldt-Universität zu Berlin and Technische Universität Berlin, in partnership with Charité, helping research-based ideas become companies. Consulting and programs are free and equity-free. — [science-startups.berlin](https://www.science-startups.berlin/)
- Services: free 1:1 advisor appointments, introductions to business angels and VCs, access to university labs and coworking, co-founder matching, free Startup Academy workshops, and a no-application "Pre-Incubation Club" evening series. — [science-startups.berlin](https://www.science-startups.berlin/)
- Funding programs it supports:
  - **Berliner Startup Stipendium:** €2,500/person/month for up to 12 months, teams of 2–4 (ESF+/State of Berlin).
  - **EXIST Startup Grant:** up to €3,000/person/month for 12 months, up to 3 people, plus a €35k budget.
  - **EXIST Transfer of Research.**
  - **AI NATION Grant:** up to €45,000 per team over 6 months.
  - **AI NATION Accelerator:** up to €10k material grants for incorporated AI startups.
  — [science-startups.berlin](https://www.science-startups.berlin/)
- Launchpads: AI NATION (AI), Leap (quantum), 6G/xG-Incubator, greenCHEM. No dedicated climate or energy hub is listed. — [science-startups.berlin](https://www.science-startups.berlin/)
- **ESA's Business Incubation Centre (ESA BIC) is expanding to Berlin, with Science & Startups as operational partner.** — [science-startups.berlin](https://www.science-startups.berlin/)
- Ecosystem Report 2026: 3,337 startups linked to the three universities, ~€110bn enterprise value, €26bn raised, 146k jobs. — [science-startups.berlin](https://www.science-startups.berlin/)
- FT/Statista/Sifted "Europe's Leading Start-Up Hubs 2026": top 12 in Europe, #1 in Berlin, top 2 university hub in Germany. — [science-startups.berlin](https://www.science-startups.berlin/); [BUA news, Feb 2026](https://www.berlin-university-alliance.de/en/items/2026/260218-science-and-startups-ft-ranking.html)
- The service has coordinated the universities' startup support jointly since 2021, with earlier joint coordination from 2016. It runs incubators including Adlershof, a Startup-Villa in Dahlem and a Mitte site. — [Adlershof directory](https://www.adlershof.de/en/companies-institutes/directory/firma/detail/science-startups-startup-inkubator-adlershof); [FU Berlin](https://fu-berlin.de/en/exzellenz/aktuelles/meldungen/2021/210610-science-and-start-ups.html)
- In March 2026 it raised €8M for a new round of the Berlin Startup Scholarship program. — [BUA news, Mar 2026](https://www.berlin-university-alliance.de/en/items/2026/260320-science-startups-berliner-startup-stipendium.html)

### Inferences
- **Pitch angle (one slide, 20 s):** "Who pays? PV plant operators, because cloud-driven ramp events cause forecast errors and curtailment. A cheap camera plus our ONNX model gives on-site cloud typing and feeds nowcasting. Next step: AI NATION Grant (up to €45k) or the Berliner Startup Stipendium via Science & Startups." Cite the Luma motivation (solar power, forecasting, satellite observation) as the problem statement.
- **Bonus hook:** the Luma page lists "satellite observation" as a use case, and ESA BIC Berlin (via Science & Startups) fits a space and earth-observation spin-off story: ground-truth cloud labels for satellite products.
- Keep market numbers out unless sourced. A qualitative "who pays / why now / next step" is safer in 2 minutes than invented TAM figures.

### Gaps
- No sourced market-size figure for sky imagers or PV nowcasting was collected (out of scope and budget).
- Exact application steps and deadlines (e.g., the current Berliner Startup Stipendium batch) were not captured. The site mentions a current BSS Batch V call focused on resilient manufacturing.

## Q4. ECDF (Einstein Center Digital Future): focus and pitch angle

### Takeaway
ECDF is a Berlin interdisciplinary digitalization research center, a joint project of TU Berlin, Charité, FU and HU funded by the Einstein Foundation, chaired by TU Berlin's Prof. Odej Kao. Its current themes include Sustainable Cities, data-driven and AI methods, and digital infrastructure. The relevant pitch angle is "data-driven, sustainable urban energy": rooftop PV forecasting in cities from cheap sky cameras.

### Cited Findings
- ECDF "stands for independent, interdisciplinary research on shaping and reflecting the digital transformation", bringing together academia, industry, politics and civil society. — [digital-future.berlin](https://www.digital-future.berlin/en/)
- It is a joint project of TU Berlin, Charité, FU Berlin and HU Berlin and a program of the Einstein Stiftung Berlin. It opened 3 April 2017, is a public-private partnership initiating about 50 new professorships, and has been in its second funding phase ("ECDF-Next Generation") since 1 April 2023, funded to at least April 2028. Chair of the executive board: Prof. Odej Kao (TU Berlin). — [ECDF about page](https://web2.ecdf.tu-berlin.de/en/about-us/einstein-center-digital-future/); [Einstein Foundation](https://www.einsteinfoundation.de/en/fellows-projects/einstein-centers/einstein-center-digital-future) (via search summary)
- Research areas on the current site: **Transforming Communities**, **Integrated Health** (AI-supported healthcare), and **Sustainable Cities** ("how digitalization can contribute to the design of sustainable, resilient, and people-centered urban spaces", using data-driven approaches). The 2023 annual report also lists digital infrastructure and methods and algorithms. — [digital-future.berlin](https://www.digital-future.berlin/en/); [ECDF Jahresbericht 2023](https://digital-future.berlin/fileadmin/Digital-Future/Jahrsberichte/241021_ecdf-jahresbericht-2023-SCREEN_DE.pdf) (via search summary)
- First Research Circle, launched 28 Oct 2026: "Conscious City – Biogenic Urban Construction", on how data science and AI can help scale timber construction in Berlin. — [digital-future.berlin](https://www.digital-future.berlin/en/)
- ECDF runs its own hackathon, **"Bodies in Digital Contexts", on 11–13 Dec 2026**, the same weekend. — [digital-future.berlin](https://www.digital-future.berlin/en/)

### Inferences
- **Pitch angle (one sentence):** "This fits ECDF's Sustainable Cities agenda: a low-cost, data-driven sensor for urban solar. Cloud-type nowcasting from rooftop sky cameras helps integrate rooftop PV into Berlin's grid." Fold it into the impact slide.
- ECDF is a methods-and-algorithms, interdisciplinary research center, so a judge from there would likely value methodological rigor: proper validation splits (by day or time, not random frames, to avoid leakage from near-duplicate consecutive sky images), robustness tests (stress.py), and honest error analysis. This is an inference about judging taste, not a sourced fact.
- ECDF's concurrent hackathon suggests its logo is general Berlin ecosystem support rather than a specific challenge interest (inference).

### Gaps
- No explicit ECDF link to energy, meteorology or sky imaging was found. No ECDF professorship tied to the hackathon's organizing department (AI and Land Use Change) was verified.

## Q5. Stiftung Innovation in der Hochschullehre: relevance and pitch angle

### Takeaway
The Stiftung is a Hamburg-based trust foundation (under the Toepfer Stiftung gGmbH) that funds structural innovation in German university teaching, through programs such as Freiraum, "Hochschullehre durch Digitalisierung stärken" and Lehrarchitektur, plus AI-competence training for lecturers. Its logo most likely reflects funding of the hackathon as a teaching or learning format through a funded TU Berlin project (inference; no direct link was found). The pitch angle is a reproducible, open, educational notebook or repo that other students could learn from.

### Cited Findings
- The foundation aims to "set impulses for systemic change in studies and teaching" ("setzt Impulse für systemische Veränderungen in Studium und Lehre"). Legal form: a Treuhandstiftung run by the Toepfer Stiftung gGmbH, Hamburg. — [stiftung-hochschullehre.de](https://stiftung-hochschullehre.de/)
- Programs listed: Freiraum, Hochschullehre durch Digitalisierung stärken, Lehrarchitektur, Die Welt ist mein Campus, Fokus Netzwerke, Fokus Portale. There is an AI strand, "KI-Kompetenzen stärken", including "KI-Fortbildungen für Hochschullehrende". There is a new call, Freiraum 2028, and the University:Future Festival runs 8–10 June 2027. — [stiftung-hochschullehre.de](https://stiftung-hochschullehre.de/)
- Hackathons inside Stiftung-funded projects have precedent: TU Dresden ran a hackathon within the Stiftung-funded "Digitalisierung in Disziplinen Partizipativ Umsetzen :: Competencies Connected" project, and Leuphana's AI Hackathon lists the Stiftung as a supporter. — [TU Dresden](https://tu-dresden.de/zill/das-zentrum/news/hackathon); [Leuphana AI Hackathon](https://www.leuphana.de/en/partners/leuphana-entrepreneurship-center/consultancy/leuphana-ai-hackathon.html)
- Berlin's 2025 Lehrarchitektur press release names FU Berlin, UdK Berlin and HTW Berlin as Berlin funding recipients, not TU Berlin. TU Berlin may still hold grants under other programs (e.g., Freiraum, Digitalisierung). — [Berlin Senate press release 2025](https://www.berlin.de/sen/wgp/presse/2025/pressemitteilung.1555224.php)

### Inferences
- The logo likely reflects a Stiftung-funded TU Berlin teaching project, for example a Freiraum or digital-teaching grant held by the organizing department, that finances the hackathon as an experiential learning format (inference; not verified).
- **Pitch angle:** "Everything is open and reproducible. A single README or notebook goes from raw fisheye images to predictions, with fixed seeds, a pinned environment and an error-analysis section, so it can serve as a teaching case for an ML or environmental-sensing course." A judge from a teaching-innovation funder may value transferability and documentation (inference).
- **Fast deliverable (30–45 min):** a `README.md` or `walkthrough.ipynb` with: (1) the fisheye preprocessing visualized (circular mask, sun glare), (2) a training-curve figure, (3) a confusion matrix with 3 annotated failure cases ("why the model confuses class X and Y"), and (4) a one-command reproduction (`python predict.py ...`, or the BoxLite capsule from Q2). Link the public repo on the final slide.

### Gaps
- Funders and budget were not verified this session. From prior knowledge, not confirmed here: it was founded around 2020 under the Bund-Länder "Zukunftsvertrag Studium und Lehre stärken", with about €150M per year. Don't state these in the pitch without checking.
- No source was found linking the Stiftung to this TU Berlin hackathon or to the Department of AI and Land Use Change.
