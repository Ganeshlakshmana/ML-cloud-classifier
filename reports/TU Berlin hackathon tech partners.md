# Protect the leaderboard, then showcase partners

The TU Berlin Machine Learning Hackathon shows **nine partner logos** on its Luma cover image: Basler, Nebius, Anthropic, Science & Startups, LightningChart, n8n, Stiftung Innovation in der Hochschullehre, ECDF and BoxLite. It publishes only **three perks**, which are $100 in Anthropic API credits, "n8n Pro" and "GPU by Nebius" for every participant. It also publishes **one prize**: $1,000 in Anthropic API credits "and more" for the winning team. No partner-specific prize, track or judging rubric appears anywhere online, so partner integrations buy pitch credibility and sponsor goodwill, not guaranteed points.

The format sets the priorities. Only the **top five leaderboard teams pitch**, so the leaderboard acts as a gate. An hour of partner work that costs a top-five place is worth nothing. The best split is one teammate on integrations while everyone else improves the model. That teammate works in this order:

1. **A time-boxed Nebius GPU.** It is the only partner offer that can raise the score.
2. **Claude as reviewer and label auditor, never as classifier.** The best frontier vision-language models scored only about 70% on four coarse cloud groups.
3. **A LightningChart dashboard** built from CSVs cloudkit already writes.
4. **A 45-minute n8n alert workflow.**
5. **A 20-minute ONNX export** that earns a one-sentence Basler edge-deployment claim.

Skip BoxLite, Nebius Token Factory, Basler camera emulation, Lightning AI and anything that needs a live tunnel. Every integration reads cloudkit's output files and never touches `predict.py`, and a checked submission is frozen by 18:00. In the two-minute pitch, partners get about 25 seconds and one framing line: the CNN decides, Claude explains and audits, n8n alerts, and LightningChart shows the evidence.

## Nine logos, three published perks, and the data provider is not a sponsor

**The event page text names only Anthropic, n8n and Nebius.** It says: "Every participant receives $100 in API Credits by Anthropic, n8n Pro, GPU by Nebius and more!" ([Luma](https://luma.com/vjpy6vb2)). The other six partners appear only as logos on the cover graphic, laid out in three rows below the TU Berlin header ([Luma cover image](https://images.lumacdn.com/uploads/os/dbaf9e0d-c9cb-4d40-83dc-6817e33f43cd.png)). That explains why aggregator listings show three partners ([Bond](https://bondcommunity.ai/hackathons/berlin)) or none ([allai.events](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)). The **Department of Artificial Intelligence and Land Use Change** organises the event, and the Luma hosts are Sarib and Annette Rudolph. The images are "real 180° sky camera images, recorded by the Chair of Lighting Technology at TU Berlin" ([Luma](https://luma.com/vjpy6vb2)). The department's own page names no sponsors and still invites them ([TU Berlin](https://www.tu.berlin/en/ai-climate-land-use)). This is **TU Berlin's first hackathon** ([Luma](https://luma.com/vjpy6vb2)), so there is no earlier edition to show how partners judged.

The research threads disagreed on one partner, and the cover image settles it. The user's "ligntningcharge" is **LightningChart**, the data-visualisation library vendor. Its wordmark and yellow lightning-bolt icon sit in the middle row of the logo grid ([Luma cover image](https://images.lumacdn.com/uploads/os/dbaf9e0d-c9cb-4d40-83dc-6817e33f43cd.png)). One thread could not see the image and guessed "ligntningcharge" meant the Chair of Lighting Technology. That chair is the **data provider, not a tech partner**, and allai.events calls it the host ([allai.events](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)). Lightning AI (Lightning Studios, LitServe) appears nowhere and should be ignored.

Three things are **not published**:

- How any credit is claimed: codes, links or email.
- What the "and more" in both the perk line and the prize line refers to.
- Whether LightningChart, BoxLite or Basler hand anything to participants.

Sorting the logos into groups is our reading, not something the event states. Anthropic, Nebius, n8n, LightningChart and BoxLite are technology or credit providers. Basler is an industry camera company that fits the sky-camera theme. Science & Startups, ECDF and the Stiftung are Berlin funding and ecosystem bodies with no software to integrate.

| Partner | What it is | What participants get (sourced) | Fastest access | Verdict for today |
|---|---|---|---|---|
| Anthropic | Claude API | $100 API credits each; $1,000 for the winning team ([Luma](https://luma.com/vjpy6vb2)). Without them the API has no free tier ([pricing](https://platform.claude.com/docs/en/about-claude/pricing)) | Console account before 13:00. Redeem the code. `ant auth login` (or set `ANTHROPIC_API_KEY`). `pip install anthropic`. About 10 min | **Do**: explanation and label-audit script |
| Nebius | GPU cloud and inference API | "GPU by Nebius", amount unknown. Codes of $25 or more activate billing without a card ([Nebius docs](https://docs.nebius.com/signup-billing/payments/promo-codes)). L40S from $1.55/h, H100 $4.50/h ([prices](https://nebius.com/prices)) | Sign up and add an SSH key before 13:30. Billing → Apply promo code. Create the VM in the web console. 15–30 min | **Conditional**: only if the Mac is the bottleneck; abort at 14:15 |
| LightningChart | GPU-accelerated Python charting | Nothing event-specific is published. Free trial and Data Scientist keys exist ([PyPI](https://pypi.org/project/lightningchart/)). A free student licence is also offered ([student licences](https://lightningchart.com/free-license-for-students/)) | `pip install lightningchart` (needs Python 3.10 or later, so the 3.11 venv works). Get a key from lightningchart.com/python-charts in a browser. About 10 min | **Do**: dashboard for the pitch |
| n8n | Workflow automation | "n8n Pro", form unknown. Cloud trial needs no card but is capped at 1,000 executions and 180 s per run ([n8n pricing](https://n8n.io/pricing/)) | `npx n8n` with Node 20.19–24.x, then open localhost:5678 ([n8n docs](https://docs.n8n.io/hosting/installation/npm/)). About 10 min | **Do a minimal version** once the submission is safe |
| Basler | Machine-vision cameras | Nothing event-specific. pypylon is BSD-3 with macOS arm64 wheels ([pypylon](https://github.com/basler/pypylon)). pylon AI runs ONNX models ([Basler](https://www.baslerweb.com/en/software/pylon-ai/)) | `pip install onnx onnxruntime` for the export. pypylon only if a camera is on site | **20-min ONNX export** for one pitch sentence |
| BoxLite | Micro-VM sandbox for AI agents | Open source (Apache-2.0). Runs on Apple Silicon via Hypervisor.framework ([README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)) | `pip install boxlite`, then pull an image over venue Wi-Fi | **Skip** unless everything else is done |
| Science & Startups | Joint startup service of FU, HU and TU Berlin | Free, equity-free advice. AI NATION Grant up to €45,000. Berliner Startup Stipendium €2,500 per person per month ([site](https://www.science-startups.berlin/)) | Nothing to install | One pitch sentence |
| ECDF | Einstein Center Digital Future | Sustainable Cities research theme ([ECDF](https://www.digital-future.berlin/en/)) | Nothing to install | Half a pitch sentence |
| Stiftung Innovation in der Hochschullehre | Foundation for innovation in university teaching | Funds structural change in teaching ([Stiftung](https://stiftung-hochschullehre.de/)) | Nothing to install | Open, reproducible README |

## No partner prize exists, so partner work earns credibility, not points

**The only published prize is the grand prize.** The format is fixed: "The top five teams on the leaderboard give a 2-minute pitch. Teams that do not place first on the leaderboard can still win through their pitch." Everything else is deferred: "We'll share full challenge details at the start of the Hackathon" ([Luma](https://luma.com/vjpy6vb2)). There is one challenge and no tracks. Mentors are on site. No jury list, pitch rubric, leaderboard metric or "best use of X" award has been published anywhere. Partner integrations therefore count for exactly what they add to a pitch that only happens after a top-five leaderboard finish.

What the pitch judges reward is not published, but the evidence points one way. The organisers come from land-use remote sensing and the data from lighting technology. That makes judges with physical-science instincts likely: they will reward honest validation, an explanation of failure modes and a credible real-world use. This is an inference. Anthropic is the one sponsor that funds the grand prize, so it is the partner most likely to be watching how Claude is used, though this too is inferred.

Partner-run judging elsewhere favours depth over logo collection. Anthropic's own hackathon winners include a **vision-based** dashcam-to-infrastructure appraisal tool and plain-language medical explanations with physician oversight ([Anthropic](https://claude.com/blog/meet-the-winners-of-our-built-with-opus-4-6-claude-code-hackathon)). A later Build Day rewarded "independent verifier sub-agents", quantified backtests and cuts to inference cost ([Anthropic](https://claude.com/blog/meet-the-winners-of-our-claude-opus-4-8-build-day-hackathon)). One community rubric scored simple text generation 2 out of 5 and multi-step use 3 ([AI Tinkerers](https://nyc.aitinkerers.org/hackathons/h_Y-vxS47Mi6I/entries)). An n8n-sponsored challenge judged use of the technology and user-friendliness, and asked entrants to submit the workflow JSON plus a demo ([DEV](https://dev.to/devteam/join-the-real-time-ai-agents-challenge-powered-by-n8n-and-bright-data-5000-in-prizes-across-five-3nmb)). The lesson is consistent: show **multi-step use with a verification number**, not a single API call.

That same standard explains why Claude should not classify. The only cloud-specific VLM benchmark put **Claude 3.5 Sonnet at 71.67%** and GPT-4o at 68.89% on four coarse cloud groups. By our calculation, a trivial "all four groups present" answer scores about 53%. Recall collapsed when a cloud covered little of the sky ([Cerentini et al. 2025](https://cloudjl.com/index.php/RemoteSensing/article/download/72/72/196)). Fine-tuned classifiers, by contrast, reach 90–98% on 7–11 classes. Even trained meteorologists agree with a gold standard only **55–65%** of the time on fine classes ([EGU 2026](https://meetingorganizer.copernicus.org/EGU26/EGU26-18898.html)). The defensible role for Claude is the one a careful human reviewer would play. It explains the classifier's choice, flags bad frames and questions suspicious training labels, while a person makes the final call.

### Six questions to ask at the 13:00 opening

| Ask about | Exact question | What the answer changes |
|---|---|---|
| Credits | How are the Anthropic, n8n and Nebius credits delivered (code, link or email)? Per person or per team? Can we pool them in one Console organisation? When do they expire? Does the Nebius code cover AI Cloud GPUs, Token Factory or both? | Whether the Nebius plan can finish before 14:15. One team Anthropic organisation instead of four |
| "And more" | Do LightningChart, BoxLite or Basler provide keys, licences or hardware today, and are their representatives here? | A free LightningChart key from the vendor removes the biggest access risk |
| Metric and split | Is the leaderboard scored on accuracy or macro-F1? Is the test set random frames or held-out days? Is there a public/private split, a submission limit, and an exact closing time? | Validation strategy and when to freeze |
| Judging | Who judges the pitches, against what criteria? Does use of partner technology count? Are there any partner side prizes? | Whether partners get 25 s of the pitch or 10 s |
| Rules | May we send competition images to external APIs (Anthropic, Nebius)? May we relabel training images, use external data or use pretrained weights? | Gates the Claude explanations and the label audit entirely |
| Data | Which camera and lens recorded the images? Is it a Basler? Do files carry timestamps? | Whether a Basler claim is allowed, the sky-dome mapping, and day-grouped validation |

## Five integrations ranked by value per hour

One rule keeps every integration safe: **each one is a separate script that reads files cloudkit already writes**. Those files are `submission_debug.csv` (pred, conf, second-best class, status), `stress.csv`, and validation predictions produced by running `predict.py` on the day-grouped validation images. No integration script imports from, edits or writes the submission path. Outputs go to their own folder. If a key, a library version or the Wi-Fi fails, the leaderboard entry is untouched.

| Rank | Integration | Partner | Build time | What it buys | Start when |
|---|---|---|---|---|---|
| 1 | Bigger, higher-resolution or ensembled training on a cloud GPU | Nebius | 15–30 min setup, hard abort at 14:15 | The only partner offer that can raise the score | 13:30, in parallel, only if the Mac is the bottleneck |
| 2 | `claude_review.py`: explains low-confidence test frames, audits suspicious training labels | Anthropic | 60–90 min | "AI reviews AI" story, a measured audit number, possibly cleaner labels | After the first submission lands |
| 3 | `viz_lc.py`: confusion matrix and stress-test dashboard | LightningChart | 30–60 min | The pitch's main visual evidence | Once validation predictions exist |
| 4 | Sky-ops alert workflow: webhook → Telegram/Slack → sheet | n8n | about 45 min | Operations story plus a 30-second demo clip | After the Claude review CSV exists |
| 5 | ONNX export plus CPU latency | Basler (pylon AI format) | about 20 min | A measured edge-deployment sentence | Last hour, from the final checkpoint |

### Nebius is the only partner that can move the score, so time-box it

Two signals point against a GPU. The listing says "no GPUs are needed" ([allai.events](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)), and cloudkit already trains on Apple-Silicon MPS. Treat the GPU as an option, not a plan. In the first 15 minutes, time one training epoch on the Mac at the target resolution. Spend the GPU only if one of these holds:

- An epoch takes more than about 2–3 minutes.
- The plan calls for 384–512 px inputs.
- The plan calls for a larger ConvNeXt or Swin backbone, k-fold training, or a model ensemble.

Ensembles in particular are where extra compute most directly lifts a leaderboard score.

**Costs are not the constraint.** An L40S costs from **$1.55 per hour** and an H100 $4.50 per hour ([Nebius prices](https://nebius.com/prices)). Even a $25 code covers a whole afternoon on an L40S, and codes of $25 or more need no bank card ([Nebius docs](https://docs.nebius.com/signup-billing/payments/promo-codes)). Codes under $25 need a card and an up-front payment. The docs say $5 for that payment, but the pricing page mentions a $25 minimum, so treat the amount as unverified. Nebius often issues AI Cloud and Token Factory credits as separate codes, so check which one arrived.

One person does the whole setup while the others keep iterating on the Mac:

1. Before 13:30, sign up at console.nebius.com and create an SSH key.
2. When the code arrives, apply it under Billing → Apply promo code.
3. Create a VM in region **eu-north1** with the `ubuntu24.04-cuda13.0` image, which "ships with NVIDIA GPU drivers". Choose an L40S preset with one GPU and at least 16 vCPUs, falling back to `gpu-h100-sxm` / `1gpu-16vcpu-200gb` ([Nebius quickstart](https://docs.nebius.com/compute/quickstart.md)). Do not use `root` or `admin` as the username.

Then, on the VM (general practice, not from Nebius docs):

```bash
sudo apt-get update && sudo apt-get install -y python3-venv tmux
python3 -m venv ~/v && source ~/v/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # pick the wheel index matching current PyTorch
pip install timm pandas scikit-learn pillow
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
# data: wget the organisers' URL directly on the VM, or rsync pre-resized images from the Mac
tmux new -s t   # then run train.py with the CUDA device; confirm cloudkit's device flag first
```

Apply three rules:

- **Abort at 14:15.** If `torch.cuda.is_available()` is not `True` with the data in place by then, drop the GPU. The money lost is under a dollar.
- **Copy files back, never submit from the VM.** Copy checkpoints and prediction files to the Mac with `rsync`, and build the final submission locally so a dead VM cannot sink it.
- **Shut down at 18:00.** Delete the VM and its boot disk then. Whether stopped VMs or leftover disks keep billing is unverified.

Skip **Token Factory**, Nebius's OpenAI-compatible VLM API ([Token Factory docs](https://docs.tokenfactory.nebius.com/quickstart.md)). It probably needs a separate credit pool, its current per-model prices could not be verified, and a zero-shot VLM baseline duplicates what the Claude script below can produce in 15 minutes.

### Claude reviews and audits the CNN; it never classifies

Build one script, `claude_review.py`, with two modes.

**Explain mode** works on test frames. It takes the rows of `submission_debug.csv` where confidence is below a threshold (say 0.6) or where `audit.py`/`predict.py` set a non-ok status. For each frame it sends Claude the image together with the CNN's top-1 class, its confidence and the runner-up class. Claude returns a structured card:

- whether it agrees with the CNN
- the visible evidence
- a two-sentence explanation
- an image-issue label (sun glare, dark, overexposed, droplets or dirt, obstruction)
- a solar-impact label (clear sky, mild loss, ramp risk, heavy attenuation)

**Claude's answer never changes `submission.csv`.** The cards feed the pitch and the n8n alerts.

**Audit mode** works on training labels:

1. Run `predict.py` over the labelled images.
2. Select the images where the prediction contradicts the label with high confidence. These are the training images the trained model still rejects.
3. Ask Claude, given the organisers' class definitions, whether each label is plausible.
4. A human confirms each flag.

Validate Claude first on about 30 images with known labels, because no published evidence covers it as a cloud-label auditor. Apply relabels only if the rules allow it, and only if a retrain improves day-grouped macro-F1. Either way the audit yields a pitch number: "Claude flagged N labels; we confirmed M."

**Optional 15-minute add-on, the foil.** Change the prompt to "pick one class" on about 200 day-held-out validation frames. Report Claude's zero-shot macro-F1 next to the CNN's. That gives a fisheye VLM-versus-CNN head-to-head on TU Berlin's own data, which the literature has never published.

Four API details matter on the current models:

- **Structured outputs.** Set `output_config.format` with a JSON schema; the schema needs `required` and `additionalProperties: false` ([structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)). Older tutorials force a tool call to get JSON, but forced `tool_choice` returns a 400 error on Opus 5.5 and Sonnet 5.5.
- **No sampling parameters.** `temperature`, `top_p` and `top_k` are rejected.
- **Thinking stays on.** Thinking cannot be disabled on Opus 5.5. Set `effort: "low"` instead.
- **Image size.** Send images resized to **768–1024 px**. The docs warn of hallucination on images under 200 px. A 1000×1000 image costs about 1,296 tokens ([Vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)).

By our arithmetic from the published prices, one call (about 2,000 input and 400 output tokens) costs about **$0.016 on Opus 5.5** and $0.008 on Sonnet 5.5 ([pricing](https://platform.claude.com/docs/en/about-claude/pricing)). A realistic day of around 1,000 calls therefore costs $8–16. That is small against pooled $100-per-person credits. Claude Code used for development is the likelier way to drain them. For more than about 200 audit images, the Batch API halves the cost and usually finishes within an hour, though it can take up to 24 hours. Below that, synchronous calls are simpler.

To authenticate, run `ant auth login` against the Console organisation that holds the credits, or export `ANTHROPIC_API_KEY`. If the team also codes with Claude Code and it warns that its own `/login` is expiring, run `/login` first. Otherwise Claude Code can switch to the Console sign-in without asking, which sends the conversation so far to the credits organisation and bills it there.

The sketch below follows Anthropic's current SDK documentation but has not been run. Adapt the column names to cloudkit's actual CSV headers.

```python
# claude_review.py  (explain mode; reads cloudkit output, never writes submission.csv)  [sketch, unrun]
import base64, io, json
import anthropic, pandas as pd
from PIL import Image

client = anthropic.Anthropic()   # after `ant auth login`, or with ANTHROPIC_API_KEY set
SYSTEM = ("You review 180-degree all-sky camera frames for a solar-park operator. A fine-tuned CNN already "
          "classified the frame; do not re-classify from scratch. Say whether you agree, cite visible evidence, "
          "flag image problems and state the PV implication. Classes: <organisers' classes + 1-line definitions>")
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["agrees", "evidence", "explanation", "image_issue", "solar_impact"],
          "properties": {
              "agrees": {"type": "boolean"}, "evidence": {"type": "string"}, "explanation": {"type": "string"},
              "image_issue": {"type": "string", "enum": ["none", "sun_glare", "dark", "overexposed",
                                                        "droplets_or_dirt", "obstruction"]},
              "solar_impact": {"type": "string", "enum": ["clear_sky", "mild_loss", "ramp_risk",
                                                         "heavy_attenuation", "uncertain"]}}}

def jpeg_b64(path, edge=1024):
    im = Image.open(path).convert("RGB"); im.thumbnail((edge, edge))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode()

def review(path, prompt):
    r = client.beta.messages.create(
        model="claude-opus-5-5", max_tokens=4000, system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",  # refusal fallback; drop if SDK rejects it
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64(path)}},
            {"type": "text", "text": prompt}]}])
    if r.stop_reason == "refusal":
        return {}
    return json.loads(next(b.text for b in r.content if b.type == "text"))

df = pd.read_csv("submission_debug.csv")                       # adapt column names
todo = df[(df.conf < 0.6) | (df.status != "ok")].head(100)
cards = [{**row._asdict(), **review(row.path, f"CNN: {row.pred} ({row.conf:.0%}); runner-up: {row.second}. "
                                     "Explanation max 2 sentences.")} for row in todo.itertuples(index=False)]
pd.DataFrame(cards).to_csv("out/claude_review.csv", index=False)
```

Audit mode reuses `review()` with a second schema (`label_plausible`, `suggested_class`, `reason`) and a prompt that states the dataset label and the CNN's prediction. The sketch opts into Anthropic's server-side refusal fallback. Cloud photos are unlikely to trigger refusals, so delete those two arguments if the installed SDK version rejects them. Use `claude-sonnet-5-5` for the bulk audit only if credits run short.

### LightningChart turns cloudkit's CSVs into the pitch's visual evidence

LightningChart Python is `pip install lightningchart`. Version 2.2.1 was released on 10 December 2026, needs Python 3.10 or later, and ships as a pure-Python wheel ([PyPI](https://pypi.org/project/lightningchart/)). **It has no keyless mode.** The licence key must be set before any chart is created. Trial keys need an exact `license_information` dictionary, shown in the sketch below ([official agent guidance](https://github.com/Lightning-Chart/lightningchart-python-mcp-server/blob/master/src/lightningchart_mcp_server/context.md)).

Get the free trial or Data Scientist key from lightningchart.com/python-charts in a normal browser before 13:30. The vendor's pages block automated fetchers, so it is unknown whether keys are issued instantly. The free student licence requires a student email and proof of enrolment, must be credited in published work, and has an unknown turnaround ([student licences](https://lightningchart.com/free-license-for-students/)), so don't count on it today. Ask a LightningChart representative directly if one is present.

The vendor warns that AI coding agents "often produce broken LightningChart Python code" by mixing in Matplotlib or old API versions. If the team codes with Claude Code, add the vendor's MCP server first: `claude mcp add lightningchart-python -- uvx lightningchart-mcp-server@latest` ([MCP server](https://github.com/Lightning-Chart/lightningchart-python-mcp-server)).

Build two charts in 30–45 minutes and stop:

- **A confusion-matrix heatmap** on the day-grouped validation split. `train.py` writes only a PNG, so compute the matrix from validation predictions with scikit-learn instead of editing `train.py`.
- **A bar chart of accuracy per corruption type** from `stress.csv`.

Together they show where the model fails and how robust it is. LightningChart's showcase material centres on domain dashboards, real-time streams and polar heatmaps ([docs index](https://lightningchart.com/python-charts/docs/llms.txt)). Two stretch goals use those strengths, each about 45–60 minutes:

- **A sky-dome polar heatmap** that resamples the fisheye frame, or a Grad-CAM map, into azimuth × zenith bins.
- **A live dashboard** that replays test predictions in timestamp order.

Both rely on method signatures that could not be verified, so build them only with time to spare.

Charts render in a browser window, and Python export to PNG is unconfirmed. Screenshot the windows for slides and keep cloudkit's Matplotlib `confusion_matrix.png` as a fallback. Credit "Visualised with LightningChart Python" on the slide, which the student licence requires anyway. Names marked ⚠ below are unverified.

```python
# viz_lc.py  (reads CSVs only)  [sketch, unrun; ⚠ = signature unverified]
import os, pandas as pd, lightningchart as lc
from sklearn.metrics import confusion_matrix
lc.set_license(license_key=os.environ["LIGHTNINGCHART_LICENSE"],
               license_information={"appTitle": "LightningChart Python Trial", "company": "LightningChart Ltd."})  # trial keys
val = pd.read_csv("out/val_preds.csv")          # predict.py on day-grouped val images, joined with labels
labels = sorted(val.label.unique()); n = len(labels)
cm = confusion_matrix(val.label, val.pred, labels=labels, normalize="true")
chart = lc.ChartXY(theme=lc.Themes.Light, title="Confusion matrix, day-grouped validation")
s = chart.add_heatmap_grid_series(columns=n, rows=n)                                   # ⚠ kwarg names
s.set_start(x=0, y=0); s.set_end(x=n, y=n); s.set_step(x=1, y=1)
s.invalidate_intensity_values(cm.tolist()); s.set_intensity_interpolation(False)
s.set_palette_coloring(steps=[{"value": 0, "color": lc.Color("white")},
                              {"value": 1, "color": lc.Color("blue")}])                 # ⚠ may need more kwargs
ax = chart.get_default_x_axis(); ax.set_tick_strategy("Empty")
for i, lab in enumerate(labels):
    t = ax.add_custom_tick(); t.set_value(i + 0.5); t.set_text(lab)
chart.open()
stress = pd.read_csv("stress.csv")                                                     # adapt column names
bars = lc.BarChart(title="Accuracy under corruption")                                  # ⚠ kwargs
bars.set_sorting("disabled")
bars.set_data([{"category": r.corruption, "value": float(r.accuracy)} for r in stress.itertuples()])  # ⚠ dict format
bars.open()
```

### A 45-minute n8n workflow turns predictions into operator alerts

The robust design runs n8n locally with `npx n8n` and **reverses the usual data flow**. Instead of n8n calling the model, a few lines of Python post each row of `claude_review.csv` to an n8n **Webhook** node. That node accepts POST requests with payloads of up to 16 MB ([Webhook docs](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.webhook/)). The chain:

1. **Webhook** receives the row.
2. **IF** passes frames where `solar_impact` is `ramp_risk` or Claude disagrees with the CNN.
3. **Telegram or Slack** sends a readable alert. Telegram needs a bot token created in advance.
4. **Google Sheets** appends a log row; skip it if OAuth setup eats time.

Every outbound call from a local n8n works without a tunnel. This avoids two problems. First, n8n Cloud cannot reach a laptop's localhost without a public tunnel. Second, Cloudflare's quick tunnels change URL on every restart and carry no uptime guarantee ([Cloudflare](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/)). The cloud trial's **180-second execution timeout and 1,000-execution cap** ([n8n pricing](https://n8n.io/pricing/)) are a further reason to stay local unless the "n8n Pro" grant turns out to be a ready cloud workspace.

```python
import requests, pandas as pd
URL = "http://localhost:5678/webhook-test/sky"   # copy the exact test or production URL from the Webhook node
for row in pd.read_csv("out/claude_review.csv").to_dict("records"):
    requests.post(URL, json=row, timeout=10)
```

The URL path above is unverified. Copy the real one from the node. The test URL listens only after clicking "Listen for test event", and the production URL works only once the workflow is published.

An optional 20-minute addition puts both sponsors in one workflow: n8n's Anthropic node (Text › Message a Model) summarises the sheet into an end-of-day operator report ([n8n Anthropic node](https://docs.n8n.io/integrations/builtin/app-nodes/n8n-nodes-langchain.anthropic/)). Leave the node's temperature and top-K/top-P options unset, because the 5.5 models reject sampling parameters. Test early whether any agent or output-parser node forces a tool call, since that would return a 400 error.

The more elaborate version takes another 30–45 minutes: a FastAPI `serve.py` around `predict.py` that n8n calls with HTTP Request, Form-Data and the "n8n Binary File" setting. It adds no story the simple version lacks. Either way, **export the workflow JSON into the repository and record a 30–60-second screen capture** of an alert arriving. Those are the artefacts an n8n-judged challenge asked for, and the recording replaces a risky live demo.

### A 20-minute ONNX export earns one honest Basler sentence

Basler's pylon AI runs customer models inside pylon vTools workflows on NVIDIA Triton, and **models must be ONNX** ([Basler pylon AI](https://www.baslerweb.com/en/software/pylon-ai/)). Exporting the final timm model to ONNX and checking it against PyTorch therefore supports a modest, true claim: "our model is in the format Basler's pylon AI consumes." A measured CPU latency per frame turns that into an edge-budget number. DLR's Eye2Sky network captures one sky image every 30 seconds ([DLR](https://www.dlr.de/en/ve/research-and-transfer/expertise/laboratories-infrastructures/eye2sky)), so a few milliseconds per frame is a tiny fraction of the available time.

Do not claim the dataset came from a Basler camera. **No evidence links Basler to fisheye all-sky cameras** or to this dataset, and Eye2Sky itself uses Mobotix cameras. Ask at the opening instead. Skip pypylon's camera emulation: it is unverified on the macOS wheel and shows judges nothing new.

```python
import time, numpy as np, onnxruntime as ort, torch
model.eval().cpu(); x = torch.randn(1, 3, 384, 384)              # use train.py's input size
torch.onnx.export(model, x, "out/cloudnet.onnx", opset_version=17, input_names=["input"],
                  output_names=["logits"], dynamic_axes={"input": {0: "b"}})
sess = ort.InferenceSession("out/cloudnet.onnx")
print("max diff", np.abs(model(x).detach().numpy() - sess.run(None, {"input": x.numpy()})[0]).max())
t = time.perf_counter(); [sess.run(None, {"input": x.numpy()}) for _ in range(50)]
print("ms/frame", (time.perf_counter() - t) / 50 * 1000)
```

### Five things to skip, and three partners that need only a sentence

**BoxLite** is a capable micro-VM sandbox with a Python SDK and Apple-Silicon support ([README](https://raw.githubusercontent.com/boxlite-ai/boxlite/HEAD/README.md)). Its natural use here is running Claude-written analysis code in isolation, which is invisible in a two-minute pitch. Its first image pull also depends on venue Wi-Fi. Do it only if a BoxLite representative judges and everything else is finished.

Also skip:

- **Nebius Token Factory**, for the reasons above.
- **pypylon emulation.**
- **Lightning AI and LitServe**, which are not partners.
- **Any inbound trigger that needs a public tunnel**, such as a Telegram bot the judges message.
- **Refactoring `train.py` onto a new framework.**

**Science & Startups, ECDF and the Stiftung** have nothing to install. They earn at most one sentence between them:

- **Science & Startups:** a commercial next step for PV operators, through the AI NATION Grant (up to €45,000 per team) or the Berliner Startup Stipendium ([Science & Startups](https://www.science-startups.berlin/)).
- **ECDF:** the fit with its Sustainable Cities agenda ([ECDF](https://www.digital-future.berlin/en/)).
- **The Stiftung:** an open, reproducible README that another course could teach from ([Stiftung](https://stiftung-hochschullehre.de/)).

Write that README in the last hour only if it takes 15 minutes or less.

## A schedule that freezes a checked submission at 18:00

The timetable assumes a team of three or four, with one person owning partner work. With two people, drop n8n and Nebius. Working solo, build only the Claude explanation cards and the LightningChart confusion matrix, and only after the first submission is on the board.

| Time | Model people | Integration owner | Gate |
|---|---|---|---|
| 12:00–13:00 | Set up the venv; dry-run cloudkit on sample images | Create Anthropic Console, LightningChart and Nebius accounts plus SSH key. Install Node and run `npx n8n` once. `pip install anthropic lightningchart onnx onnxruntime` | All installs finished before the opening |
| 13:00–13:30 | Ask the six questions; download data; run `audit.py` | Redeem credits; make one test Claude call and one test chart | Credits confirmed working |
| 13:30–14:15 | Baseline on the day-grouped split; first `submission.csv`; `check_submission.py` | Nebius VM, only if the epoch test says so | **14:15: a valid submission is on the leaderboard; GPU running or abandoned** |
| 14:15–15:45 | Iterate on resolution, backbone and augmentations; use the GPU for heavy runs | `claude_review.py` in explain and audit modes | Review CSV exists |
| 15:45–16:30 | Check audit flags by hand; retrain if relabels are confirmed and allowed | `viz_lc.py` confusion matrix and stress bars | Dashboard screenshots saved |
| 16:30–17:15 | Final training runs and ensemble members | n8n workflow, JSON export, screen recording | **17:15: no new integration work** |
| 17:15–18:00 | Ensemble predictions, submit, `check_submission.py`, keep a last-known-good copy | ONNX export and latency; build slides | **18:00: final checked submission in**; shut down the Nebius VM |
| 18:00–18:30 | Resubmit only a validated improvement | Rehearse the pitch three times with a timer | Nothing new runs on stage |

Five guardrails protect the submission:

- **Partner scripts only read.** They consume cloudkit's outputs and never write `submission.csv`.
- **Claude never sets a prediction.** No Claude output enters the submission.
- **Relabels go through validation.** Label changes reach the leaderboard only through a retrain whose day-grouped macro-F1 beats the previous one.
- **Every submission is checked.** Each one passes `check_submission.py`, and the last-known-good file is copied aside before anything replaces it.
- **Demos are pre-recorded.** Anything that depends on the network on stage is a recording.

The 30-minute buffer before 18:30 absorbs a slow final ensemble. If the organisers announce an earlier cutoff or a submission limit at 13:00, move every gate earlier by the same amount.

## Twenty-five seconds of partners inside a two-minute pitch

A two-minute pitch holds about five beats. Partner technology should appear inside the beats that carry the argument, never as a closing logo parade.

| Time | Beat | What to show | Partner mention |
|---|---|---|---|
| 0:00–0:20 | Why it matters | One fisheye frame from the Chair of Lighting Technology's camera. Cloud type is a regime signal for solar output (cumulus means ramps, stratus means steady low output) | None |
| 0:20–0:45 | Method and honest number | Pretrained timm backbone, fisheye-aware augmentations, day-grouped validation, macro-F1 | "Final ensemble trained on a Nebius L40S" (only if true) |
| 0:45–1:10 | Where it fails | Confusion matrix and stress-test bars | "Visualised with LightningChart" |
| 1:10–1:35 | From prediction to operator | One Claude card on a low-confidence frame; a 5-second clip of the alert arriving | "The CNN decides, Claude explains and audits, n8n alerts." "Claude flagged N labels, we confirmed M" |
| 1:35–2:00 | Deployable next step | ONNX at X ms per frame on CPU, in the format Basler's pylon AI runs. Open repository | One sentence on the startup path (Science & Startups) or the urban-solar fit (ECDF) |

Six rules keep this credible:

- Name only partners the team actually used.
- Pair every partner claim with a number: agreement rate, labels confirmed, milliseconds, cost per frame.
- Never present Claude as the classifier.
- Never claim the camera is a Basler.
- Leave out market-size figures nobody has sourced.
- Make no live API calls on stage. The pitch starts 15 minutes after hacking ends, on venue Wi-Fi, and a recorded clip cannot fail.

If the 13:00 answer says partner use is not judged, cut the partner lines to about ten seconds and give the time to the failure analysis. One objection deserves a fair hearing: domain judges may read sponsor mentions as decoration. The defence is to make each mention carry evidence (audit numbers, robustness charts, a latency budget) rather than a brand name.

## Conclusion

The pitch only happens after a top-five leaderboard finish, and that changes the usual hackathon calculation. Partner technology has conditional value: it multiplies a good model's chances in the pitch round and contributes nothing below fifth place. So the best partner work is cheap and reuses existing outputs. cloudkit's debug file already records confidence, the runner-up class and an image-status flag, which is exactly the input a Claude reviewer needs. `stress.csv` and the validation predictions are already the raw material for a LightningChart dashboard. The integrations worth doing are the ones that turn existing outputs into evidence, not ones that add new machinery.

The second takeaway is that rigour and partner value turn out to be the same thing here. Claude used as a label auditor produces a measurable label-noise figure. A LightningChart confusion matrix on a day-grouped split shows honest failure modes. An ONNX latency number turns "deployable" from an adjective into a measurement. Those are the qualities that both research-minded judges and partner judges have rewarded elsewhere. A team that frames partner technology this way loses nothing if partner use goes unscored, and stands out if it is scored.
