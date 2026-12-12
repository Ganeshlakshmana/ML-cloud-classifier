# Integrating Anthropic (Claude API) and n8n into a sky-camera cloud-classification hackathon project

Scope note: researched 12 Dec 2026. Claude facts come from Anthropic's official docs (platform.claude.com), fetched today, plus Anthropic's `claude-api` skill reference that ships with Claude Code (cached 2026-11-03; it points to the same docs). n8n facts come from docs.n8n.io and n8n.io/pricing, fetched today. Items marked **[UNVERIFIED]** come from background knowledge or search snippets only. Design principle throughout, taken from the brief: **the fine-tuned CNN decides the class. Claude explains, audits and reviews. n8n moves the results to people (alerts, logs, human review).**

---

## Q1. What do the partners offer participants, how are credits/plans activated, and how long does setup take?

### Takeaway
Anthropic's credits are API credits on the first-party Claude Console. Promotional offers are normally redeemed with a code in the Console and then show up under Billing. I found nothing that describes how this specific hackathon delivers its credits. For n8n, the cloud trial needs no credit card but is tightly capped. Self-hosting (`npx n8n` or Docker) is free, works in minutes, and can reach a localhost model directly. Expect about 10–15 minutes of setup for each tool.

### Cited Findings
- The Claude API has **no free tier or self-serve trial, and new accounts get no free credits**. You can buy credits (minimum $5) on the Console Billing page, claim the monthly API credits included with Max/Ultra/Team plans, or contact sales. — [Anthropic pricing docs (FAQ)](https://platform.claude.com/docs/en/about-claude/pricing)
- Anthropic program offers (startup program) are **redeemed with a code in the Claude Console**, and those credits apply **only to the first-party Claude API**, not to AWS, Google Cloud or Azure. — [Claude Startups](https://claude.com/startups) (search snippet)
- The promotional credit balance appears at **Console > Settings > Billing, under "Promotional credits"**, with its amount and expiry date. Plan-included monthly credits "don't cover interactive Claude Code sessions". This refers to subscriber plan credits, not hackathon codes. — [Claude support: monthly API credits for Max/Ultra/Team](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans) (search snippet)
- Authentication options for the SDK, in resolution order: `ANTHROPIC_API_KEY`, then `ANTHROPIC_AUTH_TOKEN`, then an OAuth profile from `ant auth login` (browser sign-in to a Claude Console account). A bare `anthropic.Anthropic()` works after `ant auth login` with no env var set. — claude-api skill reference (Anthropic, cached 2026-11-03)
- **n8n plans** (cloud): Starter €20/mo (2.5K executions), **Pro €50/mo billed annually (10K executions/month, unlimited active workflows, 20/50 concurrency, up to 9,600 Assistant credits/mo, Gateway credits included, 40-minute max execution, 30-day log retention)**. Business (€667/mo) is self-hosted only. — [n8n pricing](https://n8n.io/pricing/)
- **n8n Cloud trial: no credit card required.** Trial limits are **1,000 executions, 5 concurrent, 180-second execution timeout**, 1 team project, 800 Assistant credits plus 100 AI credits. The page does not state the trial length. — [n8n pricing](https://n8n.io/pricing/)
- **Self-hosted Community edition** is available on GitHub. With self-hosting, the AI Assistant is bring-your-own-key, so no credit limits apply. — [n8n pricing](https://n8n.io/pricing/)
- On n8n Cloud, the Anthropic credential can use **"Use Gateway credits" instead of your own Anthropic API key**. — [n8n Anthropic Chat Model docs](https://docs.n8n.io/integrations/builtin/cluster-nodes/sub-nodes/n8n-nodes-langchain.lmchatanthropic/)
- The fastest local start is `npx n8n` (Node.js **20.19–24.x**), served at **http://localhost:5678**. The npm `n8n` package stays on the last **2.x** release. Version 3.0+ needs the one-line setup or Docker. — [n8n npm install docs](https://docs.n8n.io/hosting/installation/npm/)

### Inferences
- **Anthropic setup, about 10 minutes:** create or sign in to a Claude Console account, redeem the organizer's credit code or link, confirm under Billing > Promotional credits, then either run `ant auth login` or create an API key and `export ANTHROPIC_API_KEY=...`, then `pip install anthropic`. Use **one team Console organization** so the credits pool together. Each participant has $100, so a team of 4 would have $400 if the organizer allows pooling **[UNVERIFIED]**.
- **n8n setup:** if the "n8n Pro" grant is a cloud coupon, the cloud is the quickest UI with nothing to install. However, the cloud **cannot reach `localhost:8000`**, so it needs a tunnel to your FastAPI server (Q3). The most robust demo setup is `npx n8n` on the same laptop as the model: local n8n calls `http://localhost:8000` directly, and **outbound** calls (Slack, Telegram sendMessage, Google Sheets, Anthropic API) work without a tunnel. Only **inbound** triggers from the internet need one.
- Claude Code (for development speed) can bill against Console API credits when signed in with a Console account **[UNVERIFIED for hackathon credits]**. Agentic coding with Opus burns credits much faster than the image pipeline does, so watch the Billing page.

### Gaps
- I found no official TU Berlin event page and no Anthropic page describing how this event's $100/participant and $1,000 winner credits are delivered (code vs. invite link), when they expire, or whether they can be pooled. A search for the event only turned up a TU Berlin "CloudClass" dataset on [Roboflow](https://universe.roboflow.com/technische-universitt-berlin-mzsxg/cloudclass), which may or may not be related. Ask the organizers.
- What exactly "n8n Pro" means here (cloud Pro coupon? duration?) is not documented anywhere I could find.

---

## Q2. Current Claude model IDs and API facts (vision/base64, structured outputs, tool use, batch, prompt caching)

### Takeaway
Use `claude-opus-5-5` ($4/$20 per MTok) as the default, `claude-sonnet-5-5` ($2/$10) as the mid-tier, and `claude-haiku-5-5` ($0.10/$0.50) for bulk work. All three accept base64 JPEG/PNG/WebP images and support JSON-schema structured outputs, the 50%-off Batch API and prompt caching. Watch three API changes: forced `tool_choice` returns a 400 on Opus 5.5 and Sonnet 5.5, thinking can't be disabled on Opus 5.5 (lower `effort` instead), and sampling parameters (temperature etc.) are rejected on new models.

### Cited Findings
**Models and prices (per million tokens, input / output)** — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
| Model | Model ID (claude-api skill) | Input | Output | Cache hit | Batch in/out |
|---|---|---|---|---|---|
| Claude Opus 5.5 | `claude-opus-5-5` | $4 | $20 | $0.20 (0.05x) | $2 / $10 |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | $2 | $10 | $0.10 (0.05x) | $1 / $5 |
| Claude Haiku 5.5 (prompts ≤100K tokens) | `claude-haiku-5-5` | $0.10 | $0.50 | $0.01 | $0.05 / $0.25 |
| Claude Fable 5.2 (top model) | `claude-fable-5-2` | $8 | $40 | $0.20 | $4 / $20 |
- Anthropic's own advice: "Start with Claude Opus 5.5 for most workloads. Then, try a lower effort level, Claude Sonnet 5.5, or Claude Haiku 5.5, and compare cost per completed task." — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- **Vision support:** Opus 5.5, Sonnet 5.5 and Haiku 5.5 are all on the Vision page's supported-models list. Supported formats: **JPEG, PNG, GIF, WebP**. Images can be sent as `base64` source, `url` source, or a Files API `file_id`. — [Vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- **Limits:** up to **600 images per API request** (100 for 200K-context models). Max **8000×8000 px**. **10 MB per image (base64)** on the Claude API. 128 MB request limit. Requests with more than 20 images get a stricter per-image dimension limit, so keep images ≤3,000 px. — [Vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- **Image token cost:** `⌈width/28⌉ × ⌈height/28⌉` visual tokens. Claude 4.7+ models (which includes Opus/Sonnet/Haiku 5.5) are "high-resolution" tier: max long edge **2,576 px, max 4,784 visual tokens**. Larger images are downscaled. Examples: 1000×1000 = **1,296 tokens**, 1092×1092 = 1,521, 1920×1080 = 2,691. The docs' own example: "At Claude Opus 5.5's $4 USD per million (high-resolution tier), the [1000×1000] image costs about $5.18 USD per thousand." The docs also recommend downsampling to control cost. — [Vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- **Vision limitations in the docs:** may hallucinate on "low-quality, rotated, or very small images under 200 pixels". Spatial outputs are approximate. Counts are approximate. — [Vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- **Base64 image block** (Python): `{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}`, followed by a `{"type":"text"}` block in the same user message. — claude-api skill Python README; [Vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- **Structured outputs:** `output_config: {"format": {"type": "json_schema", "schema": {...}}}` on `messages.create()`, or `client.messages.parse(..., output_format=PydanticModel)` with the result in `response.parsed_output`. The old top-level `output_format` parameter on `create()` is deprecated. Schemas need `required` and `additionalProperties: false`. — claude-api skill (refers to [Structured outputs docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs))
- **Forced tool use is removed** on Opus 5.5 / Sonnet 5.5 (and Fable 5.1/5.2): `tool_choice: {type: "any"}` or `{type: "tool"}` returns **400**. Use `auto` + `strict: true`, or structured outputs. The pricing table lists no "any/tool" overhead for Opus 5.5/Sonnet 5.5, but does for Haiku 5.5 (406 tokens). — claude-api skill; [Anthropic pricing (tool use table)](https://platform.claude.com/docs/en/about-claude/pricing)
- **Thinking and effort:** on Opus 5.5, thinking can't be disabled (`{type:"disabled"}` returns 400). The control is `output_config: {"effort": "low"|"medium"|"high"|"xhigh"|"max"}`, and the **default is `medium`**. On Sonnet 5.5, `disabled` returns 400 and `{type:"between_tools"}` turns thinking off (effort ≤ high). Haiku 5.5 allows `disabled` at effort ≤ high. Thinking is billed whether or not it is displayed. `temperature`/`top_p`/`top_k` are rejected (400) on Opus 5.5 and Sonnet 5.5. Assistant-message prefill returns 400. — claude-api skill (Anthropic, cached 2026-11-03)
- **Refusals:** always check `stop_reason == "refusal"`. The skill recommends opting into server-side fallbacks for Opus 5.5 / Sonnet 5.5: beta `server-side-fallback-2026-07-01` + `fallbacks: "default"`. — claude-api skill
- **Batch API:** `client.messages.batches.create(requests=[Request(custom_id=..., params=MessageCreateParamsNonStreaming(...))])`, then poll `retrieve(id).processing_status == "ended"`, then iterate `results(id)`. Up to **100,000 requests / 256 MB per batch**. **Most finish within 1 hour, maximum 24 hours.** Results are kept 29 days. **50% off** both input and output. Vision, tools and caching are supported. Results arrive in any order, so key them by `custom_id`. — claude-api skill batches reference; [Anthropic pricing (batch table)](https://platform.claude.com/docs/en/about-claude/pricing)
- **Prompt caching:** `cache_control: {"type": "ephemeral"}` (5-minute TTL, write costs 1.25x) or `{"type":"ephemeral","ttl":"1h"}` (write costs 2x). Cache reads cost **0.05x on Opus 5.5 and Sonnet 5.5** and 0.1x elsewhere. A top-level `cache_control` enables automatic caching. Max 4 breakpoints. The **minimum cacheable prefix is 512 tokens on Opus/Sonnet/Haiku 5.5**. Shorter prefixes silently don't cache, which you can see as `cache_creation_input_tokens: 0`. Caching and Batch discounts stack. — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing); claude-api skill prompt-caching reference

### Inferences
- A short system prompt (under 512 tokens) won't cache. Caching only pays off if you **cache a few-shot reference gallery** (e.g., one labelled example image per cloud class) at the front of every request (see Q7 for numbers).
- For JSON output on Opus 5.5 / Sonnet 5.5, **use `output_config.format` (structured outputs), not a forced tool call.** Old "force a tool to get JSON" tutorials will now return 400.
- Set `effort: "low"` for per-image explanations. The default (`medium` on Opus 5.5, `high` on Sonnet 5.5) spends extra thinking tokens on a short caption.
- Send Claude a resized ~768–1024 px JPEG, not the CNN's 224/384 px input. Images under 200 px degrade accuracy according to the docs.

### Gaps
- The exact `anthropic-version` header for raw HTTP calls on 12 Dec 2026 was not verified. The skill mentions a newer API version `2026-10-21` alongside the long-standing `2023-06-01`. Use the SDK instead of raw HTTP to avoid the issue.
- I did not verify whether `client.messages.parse()` accepts an `output_config={"effort": ...}` alongside `output_format`. The sketch in Q4 uses the documented raw-schema `create()` form to avoid this.

---

## Q3. Fastest way to run n8n, node names, and how n8n calls a local Python model

### Takeaway
Run `npx n8n`, or the `n8nio/n8n` Docker image on port 5678, on the laptop that runs the FastAPI model. Then use **Webhook → HTTP Request (Form-Data, "n8n Binary File") → Anthropic node (Image › Analyze Image) or Anthropic Chat Model + AI Agent → Slack/Telegram/Google Sheets**. If n8n runs in the cloud or in Docker, it reaches the model through `cloudflared tunnel --url http://localhost:8000` or `host.docker.internal`.

### Cited Findings
- **Run options:** `npx n8n` (try without installing), or `npm install n8n -g` then `n8n start`. Node 20.19–24.x. UI at http://localhost:5678. — [n8n npm docs](https://docs.n8n.io/hosting/installation/npm/)
- **Docker** (n8n marks this page as outdated and recommends Docker Compose):
  `docker volume create n8n_data` then
  `docker run -it --rm --name n8n -p 5678:5678 -e GENERIC_TIMEZONE="Europe/Berlin" -e TZ="Europe/Berlin" -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true -v n8n_data:/home/node/.n8n n8nio/n8n`. The docs mention `host.docker.internal` as the way containers reach services on the host. — [n8n Docker docs](https://docs.n8n.io/hosting/installation/docker/)
- n8n's own dev tunnel setup writes **`WEBHOOK_URL`** (and `N8N_PROXY_HOPS=1`) into n8n's env so webhook URLs show the public tunnel address. It uses cloudflared and is development-only. — [n8n npm docs](https://docs.n8n.io/hosting/installation/npm/); [n8n Docker docs](https://docs.n8n.io/hosting/installation/docker/)
- **Anthropic nodes in n8n:**
  - **Anthropic** app node (`n8n-nodes-langchain.anthropic`). Resources: **Image › Analyze Image**, Document › Analyze Document, Text › Message a Model, File (upload/list/get/delete), Prompt (generate/improve/templatize). The docs page does not list Analyze Image's parameters. — [n8n Anthropic node docs](https://docs.n8n.io/integrations/builtin/app-nodes/n8n-nodes-langchain.anthropic/)
  - **Anthropic Chat Model** sub-node (`n8n-nodes-langchain.lmchatanthropic`). Supplies Claude to agents/chains. Options: Maximum Number of Tokens, Sampling Temperature, Top K, Top P, and **Prompt Caching (Disabled / 5 Minutes / 1 Hour)**. Credential: Anthropic API key, or "Use Gateway credits" on n8n Cloud. In sub-nodes, expressions resolve to the first input item only. The page's model list ("Claude or Claude Instant") looks out of date. — [n8n Anthropic Chat Model docs](https://docs.n8n.io/integrations/builtin/cluster-nodes/sub-nodes/n8n-nodes-langchain.lmchatanthropic/)
- **Webhook node:** methods DELETE/GET/HEAD/PATCH/POST/PUT. The **test** URL is registered via "Listen for Test Event" / "Execute workflow" and shows data in the editor. The **production** URL is registered when the workflow is published, and runs show under Executions. Since v1.1 it **receives binary files (images) without extra settings**. The "Field Name for Binary Data" option names the binary field. Respond modes: Immediately / When Last Node Finishes / Using 'Respond to Webhook' Node / Streaming (v2.1+). **Max payload 16 MB** (self-hosted: `N8N_PAYLOAD_SIZE_MAX`). — [n8n Webhook docs](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.webhook/)
- **HTTP Request node:** body types Form URLencoded, **Form-Data**, JSON, **n8n Binary File**, Raw. To upload an image from a previous node, use Form-Data with Parameter Type **n8n Binary File**, Name = the form field, and Input Data Field Name = the incoming binary field. **Import cURL** is available (v3+). Response Format: Autodetect/File/JSON/Text. Timeout and batching options exist. The page does not cover localhost access. — [n8n HTTP Request docs](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.httprequest/)
- **Exposing localhost:** `cloudflared tunnel --url http://localhost:8000` gives a random `*.trycloudflare.com` URL with **no account or domain needed**. It lasts only while the process runs, the URL changes every start, there is no uptime guarantee, it returns HTTP 429 at its usage limit, and **SSE is not supported**. — [Cloudflare Quick Tunnels docs](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/) (search snippets)

### Inferences
- **Decision table:**
  | n8n runs on | Model (FastAPI :8000) URL in HTTP Request node | Inbound triggers (Telegram/Slack webhooks, judges' phones) |
  |---|---|---|
  | `npx n8n` on the same laptop | `http://localhost:8000/predict` | need a tunnel to :5678, and set `WEBHOOK_URL` to it |
  | Docker on Mac/Windows | `http://host.docker.internal:8000/predict` | same as above |
  | Docker on Linux | `host.docker.internal` only after adding `--add-host=host.docker.internal:host-gateway` **[UNVERIFIED]** | same as above |
  | n8n Cloud (Pro/trial) | public tunnel URL, e.g. `https://xyz.trycloudflare.com/predict` (or `ngrok http 8000` **[UNVERIFIED cmd]**) | work natively (cloud has a public URL) |
- **Recommendation:** use local `npx n8n` for the build (no tunnels, no 180 s trial timeout, no 1,000-execution cap). Add one cloudflared tunnel to port 5678 only if the demo needs an inbound trigger such as a Telegram bot. For a Telegram Trigger, set `WEBHOOK_URL=https://<tunnel>/` before starting n8n, because Telegram requires a public HTTPS webhook **[UNVERIFIED]**.
- Minimal FastAPI wrapper around the existing `predict.py`. This is a sketch: replace `load_model()` and `run()` with the team's code.
  ```python
  # serve.py  ->  uvicorn serve:app --host 0.0.0.0 --port 8000
  import io
  from fastapi import FastAPI, UploadFile, File
  from PIL import Image
  from predict import load_model, run          # team's existing code
  from audit import check_quality              # dark/overexposed/corrupt flags

  app = FastAPI()
  model = load_model("checkpoints/best.pt")

  @app.post("/predict")
  async def predict(file: UploadFile = File(...)):
      img = Image.open(io.BytesIO(await file.read())).convert("RGB")
      top1, conf, top2 = run(model, img)       # same fields as predict.py CSV
      return {"filename": file.filename, "pred": top1, "confidence": float(conf),
              "second": top2, "quality": check_quality(img)}
  ```
  In n8n's HTTP Request node: Method POST, URL as in the table, Send Body on, Body Content Type **Form-Data**, parameter Name `file`, Parameter Type **n8n Binary File**, Input Data Field Name = the Webhook's binary field (check the Webhook output, e.g. `data` **[UNVERIFIED default name]**).
- Because sampling parameters return 400 on Opus/Sonnet 5.5, **leave "Sampling Temperature / Top K / Top P" unset in the Anthropic Chat Model node.** If an n8n structured-output parser or agent forces a tool call and gets "tool_choice … not supported for this model", switch that node to `claude-haiku-5-5` or `claude-opus-5`, which still accept forced tool choice according to the pricing table's any/tool column. **[UNVERIFIED that n8n sends these; this is a risk to test early.]**

### Gaps
- The parameter list for Analyze Image in the Anthropic node (binary vs URL input, model picker) is not on the docs page. Check in the UI.
- Not verified whether the n8n version shipped via npm (2.x) lists the 5.5 model IDs in its dropdowns. If not, the model field may accept a typed ID or expression **[UNVERIFIED]**.

---

## Q4. Concrete Claude integrations (each under ~1–2 h) and code sketches

### Takeaway
The highest-value, lowest-risk roles for Claude are (1) a structured "meteorologist explanation + solar implication" for each prediction in the demo, (2) a second-opinion review of low-confidence or quality-flagged frames, and (3) a batch label-noise audit of the training images the CNN disagrees with. Claude acts as a second annotator; humans decide. Behind these: (4) generating a robustness/pitch narrative from `stress.py` and the confusion matrix, and (5) Claude Code for development speed.

### Cited Findings
- Vision supports base64 images; structured outputs constrain the response to a JSON schema; the Batch API halves cost and finishes in ≤24 h (most within 1 h); prompt caching reads cost 0.05x on Opus/Sonnet 5.5 with a 512-token minimum. — see Q2 sources ([Vision](https://platform.claude.com/docs/en/build-with-claude/vision), [Pricing](https://platform.claude.com/docs/en/about-claude/pricing), claude-api skill)
- Precedent: Anthropic's Opus 4.6 hackathon gave its "Keep Thinking" prize to **TARA**, which "turns dashcam road footage into a full investment appraisal" using Opus's vision. Third place, **PostVisit.ai**, explained diagnoses "in plain language" with physician oversight. In both, vision or explanation fed a domain decision, with humans in the loop. — [Anthropic: Built with Opus 4.6 winners](https://claude.com/blog/meet-the-winners-of-our-built-with-opus-4-6-claude-code-hackathon)
- Precedent: the Opus 4.8 Build Day winner **Tekton** ran "independent verifier sub-agents" (all 20 tests passed). Runner-up **Sim Francisco** showed backtest numbers and cut inference cost "10 to 100 times" by clustering. — [Anthropic: Opus 4.8 Build Day winners](https://claude.com/blog/meet-the-winners-of-our-claude-opus-4-8-build-day-hackathon)
- The Claude Agent SDK (`claude-agent-sdk` / `@anthropic-ai/claude-agent-sdk`) is "Claude Code packaged as a library", a different product from the API's Tool Runner. Docs: `code.claude.com/docs/en/agent-sdk`. — claude-api skill

### Inferences — ranked integration ideas
| # | Integration | Value for score / pitch | Build time | Notes |
|---|---|---|---|---|
| 1 | **Explain-each-prediction card**: image + CNN top-2 + confidence → JSON {agrees, visual evidence, ≤2-sentence explanation, solar impact enum, image issue enum} | Makes the demo understandable to non-meteorologist judges. Ties cloud type to PV operations (cumulus → ramp risk) | ~1 h | Use structured outputs + `effort:"low"`. Cache a reference gallery |
| 2 | **Second-opinion triage**: run #1 only when `confidence < τ`, top-2 margin is small, or `audit.py` flags the frame. Claude names the likely failure cause (sun glare, droplets on the dome, dark frame, obstruction) | A credible "AI reviews AI" story. Lowers operator alert fatigue | +30 min on top of #1 | Claude never overrides the CNN's class silently. Disagreements go to a human (n8n #3) |
| 3 | **Label-noise audit (Batch API)**: take the top-N training images by CNN loss or prediction≠label (out-of-fold). Claude, given the class definitions, returns {label_plausible, suggested_class, reason}. A human relabels the agreed cases | Can directly raise leaderboard accuracy if the dataset has mislabels | 1–1.5 h + batch wait | Submit **early** (≤24 h SLA). Can run synchronously for ≤200 images instead |
| 4 | **Robustness narrative / pitch generator**: feed `stress.py` output, confusion matrix and 5 example cards → 2-minute pitch script + a "where the model fails and why" slide text | Saves time in the final hour. Turns metrics into a story | 20–30 min | Text-only, costs a few cents |
| 5 | **Claude Code / Agent SDK for dev speed**: scaffold `serve.py`, n8n workflow, plotting, pitch | Time saver, not a demo feature | n/a | Agentic coding uses far more tokens than the pipeline. Monitor credits |
- Better than "Claude classifies": **Claude as explainer + adjudicator, with physics context.** Pass sun elevation and time of day (e.g., computed with pvlib **[UNVERIFIED tool choice]**) in the text block so the solar-impact statement is grounded. The cumulus→ramp-risk, stratus→steady-attenuation mapping is domain knowledge, not taken from a fetched source here. Get it checked by a team member with meteorology background.
- Pitch line: **"The CNN decides, Claude explains and audits, n8n acts."** Accuracy stays on the leaderboard model, and the partner tech adds visible operational value.

#### Sketch A — explanation card with structured output (Python, `anthropic` SDK)
```python
import base64, io, json, anthropic
from PIL import Image

client = anthropic.Anthropic()   # after `ant auth login`, or export ANTHROPIC_API_KEY
MODEL = "claude-opus-5-5"        # budget options: "claude-sonnet-5-5", "claude-haiku-5-5"

SYSTEM = ("You are a meteorologist reviewing 180-degree fisheye all-sky camera frames for a solar-park operator. "
          "A fine-tuned CNN already classified the frame; do not re-classify from scratch. Explain the prediction "
          "in plain language, cite visible evidence, say whether you agree, and state the PV implication. "
          "Classes: <team's class list with one-line WMO-style definitions>.")

SCHEMA = {
  "type": "object",
  "properties": {
    "agrees_with_classifier": {"type": "boolean"},
    "visual_evidence": {"type": "array", "items": {"type": "string"}},
    "explanation": {"type": "string"},
    "solar_impact": {"type": "string", "enum": ["clear_sky", "mild_loss", "ramp_risk", "heavy_attenuation", "uncertain"]},
    "image_issue": {"type": "string", "enum": ["none", "sun_glare", "dark", "overexposed", "droplets_or_dirt", "obstruction"]},
    "suggested_class": {"type": "string"}
  },
  "required": ["agrees_with_classifier", "visual_evidence", "explanation", "solar_impact", "image_issue", "suggested_class"],
  "additionalProperties": False,
}

def jpeg_b64(path, max_edge=1024):             # 1024x1024 -> ~1,369 visual tokens; 768 -> ~784
    im = Image.open(path).convert("RGB"); im.thumbnail((max_edge, max_edge))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode()

def explain(path, pred, conf, second):
    resp = client.messages.create(
        model=MODEL, max_tokens=2000, system=SYSTEM,
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64(path)}},
            {"type": "text", "text": f"CNN: {pred} ({conf:.0%}); runner-up: {second}. Explanation max 2 sentences."},
        ]}],
    )
    if resp.stop_reason == "refusal":
        return None
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text) | {"usage_in": resp.usage.input_tokens, "usage_out": resp.usage.output_tokens}
```
- Optional, recommended by Anthropic's skill for Opus 5.5 / Sonnet 5.5: refusal fallback via `client.beta.messages.create(..., betas=["server-side-fallback-2026-07-01"], fallbacks="default")`. Cloud images are very unlikely to trigger refusals, so this can be skipped if it causes SDK-version friction.
- **Few-shot cache (optional):** put one labelled reference image per class at the start of the user content, with `"cache_control": {"type": "ephemeral"}` on the last reference block. The query image and text go after it. Check `resp.usage.cache_read_input_tokens > 0` on the second call.

#### Sketch B — label-noise audit via Batch API
```python
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

AUDIT_SCHEMA = {"type": "object", "properties": {
    "label_plausible": {"type": "boolean"},
    "suggested_class": {"type": "string"},
    "reason": {"type": "string"}},
  "required": ["label_plausible", "suggested_class", "reason"], "additionalProperties": False}

reqs = [Request(custom_id=f"img-{i}", params=MessageCreateParamsNonStreaming(   # keep a dict i -> path
    model="claude-sonnet-5-5", max_tokens=1500, system=SYSTEM,
    output_config={"effort": "low", "format": {"type": "json_schema", "schema": AUDIT_SCHEMA}},
    messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64(p, 768)}},
        {"type": "text", "text": f"Dataset label: {lab}. CNN out-of-fold prediction: {pred} ({c:.0%}). Is the label plausible?"}]}]))
  for i, (p, lab, pred, c) in enumerate(suspects)]      # suspects = top-N high-loss / pred!=label rows

batch = client.messages.batches.create(requests=reqs)
# poll: client.messages.batches.retrieve(batch.id).processing_status == "ended"
# then: for r in client.messages.batches.results(batch.id): if r.result.type == "succeeded": r.result.message.content
```
- `custom_id` probably has a character/length limit **[UNVERIFIED]**, so use index IDs, not raw filenames. Per the docs, results come back in any order.

### Gaps
- No published evidence on Claude's accuracy specifically as a *label auditor* for cloud types. Validate on ~30 images with known labels before trusting it. The brief's prior research says VLM zero-shot accuracy is about 70% on 4 coarse classes, so use Claude only to **flag** candidates for human relabeling, never to auto-relabel.

---

## Q5. Concrete n8n integrations (each under ~1–2 h) and config sketches

### Takeaway
Build one "Sky Ops" workflow that the judges can watch: an image arrives, gets classified, explained and alerted on, then logged. Optionally add a human-review loop for low-confidence frames and a chat agent over the log. Use n8n's native Anthropic nodes for at least one step so the partner integration is visible.

### Cited Findings
- Node building blocks and behaviour: Webhook (binary-capable, 16 MB, test vs production URLs, Respond to Webhook mode); HTTP Request (Form-Data + n8n Binary File, Import cURL); Anthropic app node (Image › Analyze Image, Text › Message a Model); Anthropic Chat Model sub-node (prompt caching option). — [Webhook](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.webhook/), [HTTP Request](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.httprequest/), [Anthropic node](https://docs.n8n.io/integrations/builtin/app-nodes/n8n-nodes-langchain.anthropic/), [Anthropic Chat Model](https://docs.n8n.io/integrations/builtin/cluster-nodes/sub-nodes/n8n-nodes-langchain.lmchatanthropic/)
- An n8n-sponsored challenge (Bright Data × n8n on DEV) required a **publicly reachable n8n chat interface or a demo video, plus the workflow JSON**. — [DEV: n8n × Bright Data challenge](https://dev.to/devteam/join-the-real-time-ai-agents-challenge-powered-by-n8n-and-bright-data-5000-in-prizes-across-five-3nmb) (search snippet)
- Cloud trial cap: 180-second execution timeout and 1,000 executions. — [n8n pricing](https://n8n.io/pricing/)

### Inferences — workflows
**W1. "Sky Ops" alert pipeline (core, ~1–1.5 h).** Node chain:
1. **Webhook** (POST, path `sky`, Respond = "Using 'Respond to Webhook' Node"). Feed it from a simple replay script that posts test-set frames every N seconds, e.g. `curl -F "file=@frame.jpg" http://localhost:5678/webhook/sky` (the exact production path prefix is **[UNVERIFIED]**; copy it from the node). Alternative trigger: **Schedule Trigger** + read a folder (local-file node names **[UNVERIFIED]**).
2. **HTTP Request** → `POST http://localhost:8000/predict`, Form-Data `file` = n8n Binary File (Q3).
3. **IF**: `{{$json.confidence}} < 0.6` OR `{{$json.quality}} != "ok"` OR `{{$json.pred}} == "cumulus"` (whatever condition the team defines as ramp risk).
4. True branch → **Anthropic › Image › Analyze Image** on the frame, with the CNN result in the prompt and a request for the JSON fields from Sketch A. For guaranteed structured outputs or a cached gallery, call a FastAPI `/explain` endpoint (Sketch A) via HTTP Request instead.
5. **Slack** or **Telegram** "send message": "Ramp risk: cumulus (87%) at 13:42. Claude: 'Bright, separated cauliflower tops near the sun; expect PV swings in the next 10–20 min.'" Outbound only, so no tunnel needed.
6. **Google Sheets › Append row** (timestamp, file, pred, conf, second, Claude agrees?, solar_impact, image_issue). This sheet doubles as a live dashboard for the pitch.
7. **Respond to Webhook** returning the combined JSON.

**W2. Low-confidence human-in-the-loop review (~45 min on top of W1).** Post the frame plus the CNN's and Claude's opinions to Slack/Telegram and record the reviewer's answer in a "relabel_candidates" sheet. This creates an active-learning loop that can be retrained in the last hours. n8n's "send and wait for response" style operations exist for some messaging nodes **[UNVERIFIED]**. A fallback is a simple reply-keyword parser, or a manually edited sheet column.

**W3. Telegram "point your camera at the sky" bot (~1 h, inbound so it needs a tunnel or n8n Cloud).** Telegram Trigger → same pipeline → reply with the explanation card. Very effective in a live pitch because judges can try it. Caveat: phone photos aren't 180° fisheye, so expect domain shift. Label it "demo mode", or send a sky-cam frame from the test set instead.

**W4. "Ask the sky log" chat agent (~45 min).** Chat Trigger → **AI Agent** with the **Anthropic Chat Model** sub-node (prompt caching: 5 minutes) and tools: Google Sheets read and an HTTP Request tool that calls `/predict`. Example questions: "How many ramp-risk events in the last hour? Show the least confident one." This shows agentic use of both partners. Watch the forced-tool-choice/sampling-parameter risk (Q3).

**W5. End-of-run report (~20 min).** Schedule Trigger → read the sheet → Anthropic › Text › Message a Model ("summarize today's sky and PV-risk timeline for an operator") → email/Slack. Can also be used as a pitch artifact.

- **Export the workflow JSON into the repo and record a 30–60 s screen capture of W1 running.** This covers the same deliverables an n8n-sponsored challenge asked for (cited above) and is a backup if live Wi-Fi or tunnels fail on stage.

### Gaps
- No n8n template was found for vision classification + alerting that matches this use case. The node chain above is assembled from the per-node docs and has not been tested end-to-end.

---

## Q6. What do judges/partners reward in "best use of Claude" / "best use of n8n" prizes?

### Takeaway
I found no published rubric for a "best use of Claude" or "best use of n8n" prize. The evidence that exists points the same way: judges reward real-world impact, non-trivial and multi-step use of the partner tech (not "one text-generation call"), a working live demo, and measurable validation or cost engineering. n8n challenges also reward usability and ask for a reachable demo plus the workflow JSON.

### Cited Findings
- An AI Tinkerers NYC hackathon rubric scored "use of Claude" on a 1–5 scale, where **2 = simple text generation and 3 = multi-step tasks or complex state management**. Higher tiers were not visible. — [AI Tinkerers NYC hackathon entries](https://nyc.aitinkerers.org/hackathons/h_Y-vxS47Mi6I/entries) (search snippet only)
- Anthropic's Opus 4.6 hackathon winners were domain-impact tools: housing-permit automation (1st), a kids' visual IDE (2nd, which came with $30,000 in API credits), plain-language post-visit medical explanations with physician oversight (3rd), and **vision-based** dashcam → infrastructure appraisal ("Keep Thinking" prize). The article states that "judges from the Claude team" chose them but publishes no criteria. — [Anthropic blog](https://claude.com/blog/meet-the-winners-of-our-built-with-opus-4-6-claude-code-hackathon)
- The Opus 4.8 Build Day (12 hours, 310 participants, $500 credits each) winners featured **verifier sub-agents with passing tests**, **quantified backtests**, and **inference-cost reduction**. No criteria were published. — [Anthropic blog](https://claude.com/blog/meet-the-winners-of-our-claude-opus-4-8-build-day-hackathon)
- The n8n × Bright Data challenge judged on **use of the underlying technology** and **accessibility/user-friendliness**. It required a public n8n chat interface or demo video plus the workflow JSON. — [DEV challenge post](https://dev.to/devteam/join-the-real-time-ai-agents-challenge-powered-by-n8n-and-bright-data-5000-in-prizes-across-five-3nmb); [contest rules](https://dev.to/page/n8nbrightdata-challenge-2025-08-13-contest-rules) (search snippets)

### Inferences
- To score as "deep use" of Claude: vision + structured JSON + a decision rule (only review uncertain frames) + a verification step (Claude's agreement rate on a labelled sample) + cost engineering (batch/caching, cost per 1,000 images). Put one slide with **numbers**, e.g. "Claude agreed with CNN on X% of confident frames; flagged Y mislabeled training images, Z confirmed by humans; cost $0.00N per frame".
- To score on n8n: a visible, working workflow that triggers a real action (an alert) and logs it, built and changed live in the editor, with the workflow JSON in the repo. Usability counts too, so make the alert message readable.
- In the 2-minute pitch, spend ~20 s on partner tech framed as **operations value** ("the CNN tops the leaderboard; Claude + n8n make it usable by a solar-park operator"). Don't present Claude as the classifier.

### Gaps
- The TU Berlin event's own partner-prize criteria (if any exist beyond the $1,000 Anthropic credit for the winning team) were not found online. Ask the Anthropic and n8n representatives at the event what they want to see.

---

## Q7. Cost estimate: tokens per explanation and how many images $100 covers

### Takeaway
One explanation call (1024 px image + prompt + short JSON) costs about 2,000 input and about 400 output tokens. That is roughly **$0.008 on Sonnet 5.5 (~12,500 images per $100)**, **$0.016 on Opus 5.5 (~6,250)** or **$0.0004 on Haiku 5.5 (~250,000)**. Batch halves these. The demo realistically needs only ~1,000 calls, so credits are not the constraint. Time is.

### Cited Findings
- Visual tokens = `⌈w/28⌉ × ⌈h/28⌉`. 1000×1000 = 1,296 tokens. The high-res tier caps at 4,784 tokens / 2,576 px long edge. — [Vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- Prices: Opus 5.5 $4/$20, Sonnet 5.5 $2/$10, Haiku 5.5 $0.10/$0.50 per MTok. Batch is 50% off. Cache reads cost 0.05x (Opus/Sonnet 5.5) or 0.1x, 5-minute cache writes cost 1.25x, and the discounts stack. — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Thinking tokens are billed even when not displayed (display defaults to "omitted" on these models). — claude-api skill

### Inferences (my arithmetic, using the formula and prices above)
- Visual tokens by resize: 512² → 19×19 = **361**; 768² → 28×28 = **784**; 1024² → 37×37 = **1,369**; an unresized 1920² frame → 69×69 = **4,761**. Resizing to 768–1024 px cuts image cost 3.5–6x compared with a ~2K raw fisheye frame.
- Assumed call: ~1,369 image + ~600 text = **~2,000 input**, and **~400 output** (≈150 JSON + ≈250 low-effort thinking). The thinking share is an assumption: measure `usage.output_tokens` on 10 calls first.
  | Model | Cost/call | Images per $100 | With Batch (50%) |
  |---|---|---|---|
  | Opus 5.5 | 2,000×$4/M + 400×$20/M = **$0.016** | ~6,250 | ~12,500 |
  | Sonnet 5.5 (mid-tier) | 2,000×$2/M + 400×$10/M = **$0.008** | ~12,500 | ~25,000 |
  | Haiku 5.5 | 2,000×$0.10/M + 400×$0.50/M = **$0.0004** | ~250,000 | ~500,000 |
- At 768 px (~1,400 input tokens), Sonnet 5.5 drops to about $0.0068/call (~14,700 per $100).
- **Few-shot gallery caching:** 8 reference images at 768 px is about 6,272 tokens, plus ~500 tokens of text, for ~6,800 tokens. Uncached on Sonnet 5.5 that is $0.0136 per call. As cache reads ($0.10/M) it is ~$0.00068 per call, plus a ~$0.017 write each time the 5-minute cache goes cold. That is about 20x cheaper for the gallery, but only if calls are less than 5 minutes apart (or the 1-hour TTL is used).
- Realistic hackathon budget: ~500 test-set explanations + ~300 audit images + ~200 live-demo calls ≈ 1,000 calls ≈ **$16 on Opus 5.5 or $8 on Sonnet 5.5**. A team's pooled credits (e.g., 4 × $100) leave plenty of room for Claude Code use during development, which is the most likely way to drain credits.

### Gaps
- The hackathon images' native resolution is unknown (it affects token counts if not resized).
- Actual output-token counts, including adaptive thinking at `effort: "low"`, were not measured. The 400-token figure is an estimate.
- Rate limits for a newly funded Console org (usage tier) were not checked. Bursty parallel calls could hit 429s. The SDK retries twice by default (claude-api skill).
