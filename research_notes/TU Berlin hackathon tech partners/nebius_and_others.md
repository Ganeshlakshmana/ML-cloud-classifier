# Nebius (GPU partner) and other, less-prominent partners: TU Berlin ML Hackathon, 12 Dec 2026

Research done 12 Dec 2026 (event day). About 20 tool calls. Anthropic, n8n and the Lightning partner are out of scope and covered elsewhere.

Event facts that matter for every section below:
- Agenda: doors open 12:00, opening and challenge announcement 13:00, hacking 13:30–18:30, top-5 pitches 18:45, awards 19:15. Venue is TU Berlin, Institute of Mathematics, Building MA, room MA043, Str. des 17. Juni 136 — [Luma](https://luma.com/vjpy6vb2)
- Sponsor wording, verbatim: "Every participant receives $100 in API Credits by Anthropic, n8n Pro, GPU by Nebius and more!" Luma names no other sponsors and does not say how credits are handed out or redeemed — [Luma](https://luma.com/vjpy6vb2)
- Winning team prize: "$1,000 in API Credits from Anthropic and more". Teams that are not first on the leaderboard can still win through their pitch. Mentors are on site — [Luma](https://luma.com/vjpy6vb2)
- The allai listing says "no GPUs are needed" and no prior ML experience is required. Bring a laptop and charger — [allai.events](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)

---

## Q1. Which Nebius product do participants get, how is it redeemed, how fast is zero-to-GPU, and what are the pitfalls?

### Takeaway
"GPU by Nebius" almost certainly means a **Nebius AI Cloud promo code** (USD credit for GPU VMs). Nobody has published the amount, the product or the delivery method; expect a code by email or at the 13:00 kickoff. Token Factory (the inference API, formerly AI Studio) is billed separately and usually gets its own code. If the code is worth $25 or more, billing activates **without a card**. A team that already has an account can realistically go from zero to `torch.cuda.is_available()==True` in 15–30 minutes through the web console or the CLI. The main risks are code timing, the card or initial-payment requirement, unknown GPU quotas, and slow data upload over venue Wi-Fi.

### Cited Findings
**What is offered (event-specific facts are thin)**
- Luma says only "GPU by Nebius", with no amount, product or redemption details — [Luma](https://luma.com/vjpy6vb2)
- Neither TU Berlin group page mentions Nebius. Both only invite "volunteers and sponsors who would like to support the event" — [TU Berlin AI & Land Use](https://www.tu.berlin/ai-climate-land-use); [TU Berlin go221404](https://www.tu.berlin/go221404/)
- Nebius hackathons usually hand out **per-event promo codes**, often announced at kickoff or emailed after approval. Examples: a lablab.ai hackathon gave $25 in Nebius AI Studio credits to up to 400 approved participants, with the code announced at the kickoff stream; a Nebius CUDA hackathon gave a $200 grant. Taken from search-result summaries of [lablab.ai Nebius hackathon](https://lablab.ai/ai-hackathons/nebius-ai-studio-hackathon) and [nebius.com/events/cuda-hackathon/promocodes](https://nebius.com/events/cuda-hackathon/promocodes) (pages not opened)
- In the Nebius AI Builder Program, the **AI Cloud** and **Token Factory** codes arrive in separate emails, sometimes at different times, and can come a day after approval. In other words, they are two separate credit pools. Source: search summary of [DataTalks.Club Nebius credits page](https://datatalks.club/docs/courses/production-ai-agents-generative-media/nebius-credits/) and [Nebius Builder terms](https://nebius.com/builders-terms-and-conditions) (not opened; unverified detail)

**Redemption (official docs)**
- Steps with billing already set up: web console → **Billing** → **Apply promo code** → enter the code → **Apply promo code** → check the credit under Transactions. Codes are in USD and cannot pay an outstanding invoice. Some codes expire, so apply them before the expiry date — [Nebius docs: promo codes](https://docs.nebius.com/signup-billing/payments/promo-codes)
- Card rule: a code of **$25 or more** activates billing **without a bank card**, and resources stop when the balance runs out. A code **under $25** requires adding a card and paying **$5** up front, with the credit added on top — [Nebius docs: promo codes](https://docs.nebius.com/signup-billing/payments/promo-codes)
- **Conflict:** the Nebius pricing page says "the first payment has a $25 minimum" — [Nebius prices](https://nebius.com/prices). An older doc version quoted in a search snippet said adding a card triggers a $25 charge. The current docs page says $5. Treat the exact top-up amount as unverified.
- The promo-code docs only mention "Nebius AI Cloud resources" and say nothing about Token Factory — [Nebius docs: promo codes](https://docs.nebius.com/signup-billing/payments/promo-codes)

**Region, images and VM shape (official quickstart)**
- The quickstart works in region **eu-north1**. Its boot image family is **`ubuntu24.04-cuda13.0`**, which "ships with NVIDIA GPU drivers". PyTorch is not documented as preinstalled — [Nebius compute quickstart](https://docs.nebius.com/compute/quickstart.md)
- Single-GPU example: `--resources-platform gpu-h100-sxm --resources-preset 1gpu-16vcpu-200gb`, with a 50 GiB `network_ssd` boot disk and a public IP — [Nebius compute quickstart](https://docs.nebius.com/compute/quickstart.md)
- The quickstart passes SSH access in through cloud-init: a user with passwordless sudo and your `~/.ssh/id_ed25519.pub`. It warns: "Do not use the `root` or `admin` usernames." Connect with `ssh <user>@<public-ip>` — [Nebius compute quickstart](https://docs.nebius.com/compute/quickstart.md)
- There are two L40S platforms, **`gpu-l40s-a`** (Intel Ice Lake) and **`gpu-l40s-d`** (AMD EPYC 9654), both in eu-north1 — search summary of [Nebius docs: VM types](https://docs.nebius.com/compute/virtual-machines/types). Third-party preset names include `gpu-l40s-a` `1gpu-8vcpu-32gb` / `1gpu-16vcpu-64gb` / `1gpu-24vcpu-96gb` and `gpu-l40s-d` `1gpu-16vcpu-96gb` — [Northflank listing](https://northflank.com/cloud/nebius/instances/gpu-l40s-a_1gpu-16vcpu-64gb) (third-party; confirm in the console)
- VMs can be created from the web console, the CLI, Terraform or the SDKs — search summary of [Nebius VM manage docs](https://docs.nebius.com/compute/virtual-machines/manage)

**CLI install and profile (official, verbatim)**
- Install: `curl -sSL https://artifacts.nebius.cloud/cli/install.sh | bash`, then `exec -l $SHELL`, then `nebius version` — [Nebius CLI install](https://docs.nebius.com/cli/install.md)
- Profile, interactive: `nebius profile create`. It prompts for the endpoint `api.nebius.cloud`, auth type `federation`, the federation endpoint `auth.nebius.com`, and opens a browser login. Non-interactive form: `nebius profile create --profile $PROFILE_NAME --endpoint api.nebius.cloud --federation-endpoint auth.nebius.com --parent-id $PROJECT_ID`. Verify with `nebius profile list` — [Nebius CLI install](https://docs.nebius.com/cli/install.md)

### 15-minute setup checklist (assembles the cited commands; steps marked UNVERIFIED were not confirmed in docs this session)
Recommended split: **one teammate does only this** while the others keep iterating on the Mac. Set a hard abort at **14:00**: no working GPU by then means drop it.

1. **Before 13:30 (pre-event, 5 min):** sign up at console.nebius.com, create an SSH key if needed (`ssh-keygen -t ed25519`), and on the Mac run `brew install jq`. Apply the promo code as soon as it arrives (Billing → Apply promo code).
2. **Fastest route, web console (recommended, about 5 min).** Compute → Create VM. Region eu-north1. Platform **L40S (`gpu-l40s-a` or `-d`), preset with 1 GPU and at least 16 vCPU**. Use H100 `gpu-h100-sxm` / `1gpu-16vcpu-200gb` as the fallback if L40S capacity is missing. Image **Ubuntu 24.04 + CUDA 13.0** (`ubuntu24.04-cuda13.0`), disk 100 GiB network SSD, public IP on, username (not root or admin), paste the public key. Console field names are UNVERIFIED but correspond to the CLI flags above.
3. **CLI route (alternative):**
   ```bash
   curl -sSL https://artifacts.nebius.cloud/cli/install.sh | bash && exec -l $SHELL
   nebius profile create            # browser login; choose default project
   # UNVERIFIED subnet lookup:
   export SUBNET_ID=$(nebius vpc subnet list --format json | jq -r '.items[0].metadata.id')
   export USER_DATA="#cloud-config
   users:
     - name: hacker
       sudo: ALL=(ALL) NOPASSWD:ALL
       shell: /bin/bash
       ssh_authorized_keys:
         - $(cat ~/.ssh/id_ed25519.pub)"
   export VM_ID=$(nebius compute instance create \
     --name cloudhack-gpu \
     --resources-platform gpu-h100-sxm --resources-preset 1gpu-16vcpu-200gb \
     --boot-disk-managed-disk-name cloudhack-boot \
     --boot-disk-managed-disk-type network_ssd \
     --boot-disk-managed-disk-size-gibibytes 100 \
     --boot-disk-managed-disk-block-size-bytes 4096 \
     --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13.0 \
     --boot-disk-attach-mode READ_WRITE \
     --network-interfaces '[{"name":"eth0","subnet_id":"'"$SUBNET_ID"'","ip_address":{},"public_ip_address":{}}]' \
     --cloud-init-user-data "$USER_DATA" \
     --format jsonpath='{.metadata.id}')
   # Public IP (jq path UNVERIFIED; quickstart reads first NIC's public address and strips "/prefix"):
   export IP=$(nebius compute instance get --id $VM_ID --format json | jq -r '.status.network_interfaces[0].public_ip_address.address' | cut -d/ -f1)
   ```
   The platform, preset, disk and image flags come verbatim from the [quickstart](https://docs.nebius.com/compute/quickstart.md). The `--network-interfaces` JSON shape and the cloud-init heredoc are adapted and UNVERIFIED. For L40S, swap to `--resources-platform gpu-l40s-a --resources-preset 1gpu-16vcpu-64gb` (preset name from a third-party listing).
4. **On the VM (about 3–5 min):**
   ```bash
   ssh hacker@$IP
   nvidia-smi
   sudo apt-get update && sudo apt-get install -y python3-venv tmux   # Ubuntu 24.04 blocks system-wide pip (PEP 668)
   python3 -m venv ~/v && source ~/v/bin/activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CUDA-13 driver runs cu12.x wheels (driver backward-compat)
   pip install timm pandas scikit-learn pillow
   python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name())"
   ```
   These are general practice, not from Nebius docs. Pick the CUDA wheel index that matches the current PyTorch release.
5. **Data and code (2–10 min, depends on Wi-Fi):** if the organisers share a download URL, **`wget`/`curl` it directly on the VM**, because datacenter bandwidth is far faster than uploading from the venue. Otherwise run `rsync -az --progress ./ hacker@$IP:~/proj/`, sending pre-resized images (for example 384 px) to cut the upload size.
6. **Train in tmux:** `tmux new -s t` → `python train.py --device cuda ...`. Use AMP (bf16), `channels_last`, `num_workers` set to the vCPU count, and `pin_memory=True`. Pull results back with `rsync -az hacker@$IP:~/proj/outputs/ ./outputs/`.
7. **Tear down at 18:30:** `nebius compute instance delete --id $VM_ID` (exact syntax UNVERIFIED), and check that the boot disk is deleted too. Whether billing continues for stopped VMs or orphaned disks is UNVERIFIED.

### Inferences
- "GPU by Nebius" most likely means an AI Cloud promo code worth somewhere around $25–$200, following Nebius's usual hackathon pattern. If it is $25 or more, no card is needed. This is unconfirmed for this event.
- The AI Cloud code probably **does not** cover Token Factory API calls, given that the Builder Program issues separate codes. Check both balances.
- Realistic time to first GPU: about 15 min if the account exists and the code is applied before 13:30, and 30+ min if sign-up, billing verification or a quota request happens during hacking. Shaky Wi-Fi uploads can add another 10–20 min.
- The allai statement "no GPUs are needed" suggests the dataset and task were sized for laptops. That lowers the value of a cloud GPU for a simple baseline but not for ensembles or high-resolution runs.

### Gaps
- The exact credit amount, product (AI Cloud vs Token Factory) and delivery channel for this event are not published anywhere I could reach. Ask the organisers at 13:00.
- Default GPU quotas for new Nebius accounts, and whether a quota request is needed for a first GPU VM, are not in the docs I fetched.
- I found no Nebius-preinstalled "PyTorch / JupyterLab" ML image in the docs. Only `ubuntu24.04-cuda13.0` (drivers) is documented. Nebius may offer Jupyter through its marketplace or applications page ([applications-containers docs](https://docs.nebius.com/compute/virtual-machines/applications-containers.md) exist), but I did not verify this.
- The subnet-ID lookup command, the exact console field names, and delete or stop billing semantics are not verified.
- The $5 vs $25 first-payment conflict is unresolved.

---

## Q2. Which GPU should we pick for fine-tuning ConvNeXt-Tiny on ~10k images in under 30 min, and what does it cost per hour?

### Takeaway
Use **one L40S (48 GB) with at least 16 vCPUs**, from about $1.55/h. That is enough for ConvNeXt-Tiny/Small/Base and Swin at 224–384 px, plus a few ensemble members, well inside 30 minutes. An H100 ($4.50/h) gains little for 10k images because data loading on the CPU becomes the bottleneck first. Only pick it if L40S capacity is unavailable or credits are plentiful.

### Cited Findings
- Nebius on-demand prices per GPU-hour: **B300 $9.50**, **B200 $8.50**, **H200 $5.40** (16 vCPU / 200 GB), **H100 $4.50** (16 vCPU / 200 GB), **RTX PRO 6000 $1.80** (24 vCPU / 218 GB), **L40S Intel from $1.55** (8–40 vCPU / 32–160 GB), **L40S AMD from $1.82** (16–192 vCPU / 96–1152 GB). Prices exclude VAT and are billed in USD — [Nebius prices](https://nebius.com/prices)
- The official 1-GPU H100 preset is `gpu-h100-sxm` / `1gpu-16vcpu-200gb`. GPU clusters are supported only on H100, H200 and B200 platforms, and are not needed here — [Nebius compute quickstart](https://docs.nebius.com/compute/quickstart.md)
- Both L40S platforms (`gpu-l40s-a`, `gpu-l40s-d`) are available in eu-north1 — search summary of [Nebius VM types](https://docs.nebius.com/compute/virtual-machines/types)

### Inferences
- **Cost for the whole event:** five hours on an L40S is about $8–9, and on an H100 about $22.50. Even a $25 code covers a full afternoon on an L40S.
- **Rough throughput (my estimate, not sourced; benchmark in the first 5 minutes):** ConvNeXt-Tiny training at 224 px with AMP might run about 1,000–1,500 img/s on an L40S and about 2,500+ img/s on an H100. An Apple-Silicon Mac on MPS is likely an order of magnitude slower, around 100–250 img/s. For 10k images that is roughly 10 s/epoch on an L40S versus 1–2 min/epoch on the Mac. At 384 px, compute grows about 3×.
- On a GPU, the bottleneck for this dataset size will usually be **JPEG decoding and augmentation** on the vCPUs. Choose a preset with 16 or more vCPUs, pre-resize images once, or cache decoded tensors in RAM. 10k images at 384 px in uint8 is about 4.4 GB, which fits in VM RAM.
- 48 GB of VRAM on an L40S allows large batches and higher resolution (448–512 px) for ConvNeXt-Base or Swin-B, which the Mac cannot do in reasonable time.

### Gaps
- I found no measured ConvNeXt-Tiny img/s benchmarks for L40S or H100 versus Apple MPS this session. The numbers above are estimates and need a quick timing run.
- Real-time L40S stock in eu-north1 on 12 Dec is unknown.

---

## Q3. Which vision models does Nebius Token Factory host, what is the API format, and what does it cost?

### Takeaway
Token Factory (formerly Nebius AI Studio) exposes an **OpenAI-compatible API** at `https://api.tokenfactory.nebius.com/v1/`, authenticated with `NEBIUS_API_KEY`. It accepts images as URL or base64 `image_url` parts. The model catalogue lists **12 image-capable models**. Visible IDs include `nvidia/Nemotron-3.5-Super-VL`, `moonshotai/Kimi-K3.1-Pro`, `deepseek-ai/DeepSeek-V4.1-Flash-1017(-fast)`, `thinkingmachines/Inkling-2-Small` and `meta-models/muse-spark-open`. Qwen2.5-VL-72B is still advertised on the vision solutions page. Zero-shot VLM labelling of a few thousand images should cost about a dollar or less at Qwen2.5-VL-class prices. It is useful as a pitch comparison or a label-noise check, not as the main classifier.

### Cited Findings
- AI Studio was renamed **Token Factory** and added vision-language models with per-token pricing — [Nebius blog](https://nebius.com/blog/posts/studio-embeddings-vision-and-language-models) (via search summary)
- The base URL is `https://api.tokenfactory.nebius.com/v1/`, with the key in the `NEBIUS_API_KEY` env var. Older pages show `api.studio.nebius.com` — [Token Factory switch guide](https://docs.tokenfactory.nebius.com/switch); [Token Factory quickstart](https://docs.tokenfactory.nebius.com/quickstart.md)
- Vision example: OpenAI Python client; a user message with a `text` part and an `image_url` part; `max_tokens=300`; model `Qwen/Qwen2-VL-72B-Instruct`. Images can be sent "as a URL" or "as a base64 encoded image". The page gives no base64 example, no image-size limit and no list of models — [Token Factory vision docs](https://docs.tokenfactory.nebius.com/api-reference/examples/vision-capabilities.md)
- Current models page: the Input-modality filter shows **12 image-capable models**. Named on the page: `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` (text and image), `thinkingmachines/Inkling-2-Small`, `moonshotai/Kimi-K3.1-Pro`, `nvidia/Nemotron-3.5-Super-VL` (text, image and video), `meta-models/muse-spark-open` (image and video), and `zai-org/GLM-5.2` ("multimodal", image input not explicit). IDs were inferred from URL paths. The page shows no prices and no free tier — [Nebius Token Factory models](https://nebius.com/token-factory/models)
- The Nebius vision solutions page lists **Qwen2.5-VL-72B-Instruct** and **Kimi-K2.6** as VLMs available via the OpenAI-compatible API — [Nebius vision solutions](https://nebius.com/solutions/vision) (via search summary)
- **Qwen3-VL** (235B-A22B, 30B-A3B) appears in a benchmark table in the Nebius × Eigen AI post. Whether it is available in Token Factory is unconfirmed — [Nebius blog: Eigen AI](https://nebius.com/blog/posts/nebius-and-eigen-ai-partner-to-accelerate-frontier-open-source-ai-inference) (via search summary)
- Gemma-3-27b-it is listed with vision on Nebius only by third-party catalogues (unverified) — search summary, [getmaxim Nebius model library](https://www.getmaxim.ai/bifrost/model-library/provider/nebius)
- **Prices (third-party, may be stale):** Qwen2.5-VL-72B costs about **$0.25 / 1M input** and **$0.75 / 1M output** tokens. Qwen2-VL-7B costs about $0.02 / $0.06 per 1M. Qwen2-VL-72B is marked "Model Deactivated" on one aggregator, so the docs example model may no longer work — [getmaxim: qwen2.5-vl-72b](https://www.getmaxim.ai/bifrost/llm-cost-calculator/provider/nebius/model/qwen2.5-vl-72b-instruct); [getmaxim: qwen2-vl-72b](https://www.getmaxim.ai/bifrost/model-library/compare/nebius/qwen2-vl-72b-instruct.md)
- Third-party note: Nebius disabled its Text-to-Image API on 13 Apr 2026. This affects image generation only, not vision input — [Agno docs](https://docs.agno.com/tools/toolkits/models/nebius) (via search summary)

**Usage sketch.** The base URL, key variable and message shape come from Nebius docs. The base64 data-URL form follows the standard OpenAI convention and is UNVERIFIED for Nebius. Check model IDs with `client.models.list()` first.
```python
import os, base64
from openai import OpenAI
client = OpenAI(base_url="https://api.tokenfactory.nebius.com/v1/",
                api_key=os.environ["NEBIUS_API_KEY"])
print([m.id for m in client.models.list().data if "VL" in m.id or "vl" in m.id])  # discover IDs
LABELS = ["cirrus", "cumulus", "stratus", "..."]  # replace with challenge classes
b64 = base64.b64encode(open("sky.jpg", "rb").read()).decode()
r = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-72B-Instruct",   # or nvidia/Nemotron-3.5-Super-VL etc.
    temperature=0, max_tokens=8,
    messages=[{"role": "user", "content": [
        {"type": "text", "text": f"This is a 180° all-sky camera image. Answer with exactly one label from {LABELS}."},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
print(r.choices[0].message.content)
```

### Inferences
- **Cost estimate (mine):** about 1–2k tokens per image including the prompt, times 2,000 images, is 2–4M input tokens. At about $0.25/M that is roughly $0.50–$1.00. Use async or concurrent requests; running sequentially at about 1–2 s per call would take 30–60 min for 2k images.
- Zero-shot VLMs are unlikely to beat a fine-tuned ConvNeXt on fine-grained cloud genera, and all-sky fisheye images are out of their typical training distribution. Good uses within 5 hours: (a) a "foundation-model baseline vs our model" slide for the pitch, (b) flagging disagreements to find mislabeled training images, (c) generating natural-language explanations for the demo. Downsize images to about 512–768 px to cut tokens.
- Token Factory usage probably needs its own credit or code, separate from the AI Cloud GPU code.

### Gaps
- The official Token Factory price list (`tokenfactory.nebius.com/organization/prices`) returned 403, so I have no official per-model prices for the current vision models (Nemotron-3.5-Super-VL, Kimi-K3.1-Pro and others).
- Five of the 12 image-capable models on the catalogue page were not identifiable. Whether Qwen2.5-VL-72B or Qwen3-VL is still live is unverified.
- Rate limits, image-size limits and max images per request are not documented on the vision page.

---

## Q4. Who are the other partners, what do they offer, and how can a team use each quickly?

### Takeaway
No public page names any sponsor beyond **Anthropic, n8n and Nebius** ("and more" is unspecified). The less-prominent stakeholders are academic. The **TU Berlin Chair of Lighting Technology** recorded the sky-camera images and is named as "host" on allai. The **Department of AI and Land Use Change** (Jun.-Prof. Dr. Annette Rudolph) organises the event, and on-site mentors are provided. A public **Roboflow Universe "CloudClass"** dataset under a TU Berlin workspace may be related. I found no LinkedIn posts by the organisers.

### Cited Findings
- **TU Berlin Department of AI and Land Use Change** (Künstliche Intelligenz und Landnutzungswandel, part of the Institute of Landscape Architecture and Environmental Planning, Faculty VI). Led by Prof./Jun.-Prof. Dr. Annette Rudolph; team listed as Mahan Azizi, Dr. Pedro Alencar and M.Sc. Marie-Christin Eckert. Focus: AI, Earth observation and geodata for land use, water balance and biodiversity. It announces the ML Hackathon on 12 Dec with 100 spots and "warmly welcome[s] volunteers and sponsors" — [TU Berlin AI & Land Use](https://www.tu.berlin/ai-climate-land-use); [TU Berlin go221404](https://www.tu.berlin/go221404/)
- **Organisers on Luma:** Sarib (contact saribstudent@gmail.com) and Annette Rudolph, organised by the Department of AI and Land Use Change — [Luma](https://luma.com/vjpy6vb2)
- **Chair of Lighting Technology (Fachgebiet Lichttechnik), TU Berlin:** recorded the 180° sky-camera images. Luma frames the motivation as solar power supply, forecast accuracy and satellite Earth observation — [Luma](https://luma.com/vjpy6vb2). The allai listing calls the event "Hosted by the Chair of Lighting Technology at TU Berlin" — [allai.events](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)
- **Inconsistencies:** allai lists 15:00–20:00, while the agenda runs 12:00–19:15. allai names the Lighting chair as host, while Luma names the Land Use department as organiser — [allai.events](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml); [Luma](https://luma.com/vjpy6vb2)
- **Roboflow Universe "CloudClass":** a cloud-image classification dataset published by a "Technische Universität Berlin" workspace. The page returned 403, so image count, classes and licence are unverified — [Roboflow Universe CloudClass](https://universe.roboflow.com/technische-universitt-berlin-mzsxg/cloudclass) (via search summary)
- **Nebius's Berlin hackathon presence (context only):** the Nebius Build Week Hackathon with NVIDIA took place in Berlin on 18 Oct 2026 at Delta Campus + CODE University, with partners including Siemens, SAP, **n8n**, Cognition, Tavily, Black Forest Labs, Toloka, Qwen and Reflection. This shows Nebius and n8n already co-sponsor Berlin hackathons, but there is no direct link to this event — [Nebius blog: Build Week to GTC Berlin](https://nebius.com/blog/posts/from-build-week-to-gtc-berlin) (via search summary)
- No LinkedIn or social posts by the organisers about this event turned up in two searches. Search results showed unrelated Berlin events such as Cold Start Distributed AI Hack and Nebius Build Berlin.

**Partner table with fast integration ideas** (ideas are my inferences)
| Partner / stakeholder | What they offer (sourced) | Fast integration idea (inference) |
|---|---|---|
| Nebius | "GPU by Nebius" (amount unknown); AI Cloud GPU VMs; Token Factory VLM API | L40S VM for bigger models, 384 px and ensembles; Token Factory VLM zero-shot baseline slide |
| Chair of Lighting Technology, TU Berlin | Recorded the 180° sky-camera dataset; listed as host on allai | Ask the on-site staff about camera geometry and fisheye mask, timestamps, exposure and sun position. Apply a circular sky mask, crop out the horizon and buildings, and test sun-glare masking. Tie the pitch to solar and daylight forecasting. |
| Dept. AI & Land Use Change (Rudolph) | Organiser; Earth-observation and geodata expertise; mentors on site | Pitch angle: ground-truth cloud typing to support satellite cloud masking and land-use remote sensing; ask mentors which metric the leaderboard uses |
| Roboflow Universe "CloudClass" (TU Berlin workspace) | Possibly related public cloud-classification dataset (unverified) | Check the licence and the rules; if allowed, use it for extra pretraining or to sanity-check class definitions |
| "and more" | Unspecified | Ask at check-in |

### Inferences
- The judges are likely domain academics in lighting technology and Earth observation. A pitch that shows physical understanding (fisheye geometry, sun glare, solar relevance) and reliability (calibration, confusion matrix, per-class errors) may outweigh a small leaderboard margin, especially since non-first teams "can still win through their pitch".
- The ConvNeXt/Swin plus GPU approach should be paired with domain preprocessing such as the circular mask, which costs little and is worth mentioning in the pitch.

### Gaps
- No public list of "and more" sponsors.
- No LinkedIn or social posts from Sarib, Rudolph or the Lighting chair were found, possibly because of search coverage limits.
- The Roboflow CloudClass contents and licence could not be verified (403), and nothing confirms it is the hackathon dataset.

---

## Q5. Is a cloud GPU worth it in a 5-hour event compared with the local Mac? (decision rule)

### Takeaway
It is worth it **only if** the setup is parallelised (one person) and time-boxed (abort at 14:00), and the local Mac is actually the bottleneck. A Mac epoch of over ~2–3 min, a plan for 384 px or more, or a plan for 3+ backbones or ensembles all count. Otherwise the Mac (plus a sensible ConvNeXt-Tiny at 224–288 px) is enough. The organisers explicitly say "no GPUs are needed".

### Cited Findings
- Hacking runs 13:30–18:30, with a live leaderboard and top-5 pitches — [Luma](https://luma.com/vjpy6vb2)
- "No GPUs are needed" — [allai.events](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)
- An L40S costs from $1.55/h and an H100 $4.50/h — [Nebius prices](https://nebius.com/prices). A code of $25 or more needs no card — [Nebius docs](https://docs.nebius.com/signup-billing/payments/promo-codes)

### Inferences: decision rule
1. **Prerequisite gate:** is the Nebius credit applied and a console login working by **13:45**? If not, stay on the Mac for now and retry once codes arrive. Never block the main team on it.
2. **Bottleneck test (first 15 min):** run 1 epoch of the baseline on the Mac.
   - Under ~1 min/epoch at the target resolution, and the plan is fewer than 3 model variants: **stay local**.
   - Over ~2–3 min/epoch, or the plan includes 384–512 px, ConvNeXt-Base/Swin, k-fold CV, TTA or a 3+ model ensemble: **use the GPU**.
3. **Abort rule:** if `torch.cuda.is_available()` is not True on the VM with data in place by **14:00–14:15**, drop it. Sunk cost is under $1.
4. **Workflow if you go GPU:** keep `train.py`/`predict.py` device-agnostic (`cuda` → `mps` → `cpu`). The Mac does quick experiments and the submission plumbing, and the VM runs long and high-resolution jobs plus ensembles in tmux. rsync checkpoints and predictions back. Make the final submission from saved prediction files so a VM failure cannot break it.
5. **Stop the GPU in the last 30 min (about 18:00).** Use that time for ensembling predictions locally, the pitch, and VM teardown.

### Gaps
- Without the dataset size and resolution (announced at 13:00) and the team's actual Mac chip, the Mac-vs-GPU speed ratio is estimated, not measured.
- The leaderboard metric and submission limits are unknown. They affect how much extra compute matters.
