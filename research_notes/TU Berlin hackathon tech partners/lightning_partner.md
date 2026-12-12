# "Lightning" tech partner of the TU Berlin ML Hackathon (12 Dec 2026): identity, fast access, integrations

Research date: 12 Dec 2026, the day of the event. Tool budget: about 20 calls. lightningchart.com HTML pages sit behind a Cloudflare JavaScript challenge, so WebFetch and curl could not read them. I did not try to bypass it. Facts about LightningChart pages therefore come from three places: (a) the official machine-readable `llms.txt` indexes, which are not challenged; (b) LightningChart's own official GitHub agent-guidance file; (c) search-engine summaries of the blocked pages, labelled as such below.

## 1. Which "Lightning" company is the partner, with evidence?

### Takeaway
Neither public event listing names any "Lightning" partner. The Luma page names only Anthropic, n8n and Nebius. "ligntningcharge" may be a mishearing of the **Chair of Lighting Technology** (Fachgebiet Lichttechnik) at TU Berlin, which recorded the 180° sky images and is called the host on allai.events. A partner may also have been announced only at the 13:00 opening. If a Lightning partner is real, **LightningChart** fits the misspelling ("lightningchar…") much better than Lightning AI, and it fits the "visualise your results" angle. That ranking is inference, not confirmation.

### Cited Findings
- The Luma page (TU Berlin Machine Learning Hackathon, Sat 12 Dec 2026, Room MA043, Institute of Mathematics, Str. des 17. Juni 136) names only Anthropic, n8n and Nebius. It says every participant receives "$100 in API Credits by Anthropic, n8n Pro, GPU by Nebius and more!" The winning team gets "$1,000 in API Credits from Anthropic and more!" The only image alt text is "Cover Image for TU Berlin Machine Learning Hackathon". No LightningChart, Lightning AI or other "Lightning" entity appears. — [Luma event page](https://luma.com/vjpy6vb2)
- Luma lists the hosts as Sarib and Annette Rudolph, and the organizer as the Department of Artificial Intelligence and Land Use Change, TU Berlin. The images were "recorded by the Chair of Lighting Technology at TU Berlin". — [Luma event page](https://luma.com/vjpy6vb2)
- allai.events lists no tech partners or sponsors. The description says the event is "Hosted by the Chair of Lighting Technology at TU Berlin". The fetch summary noted that "Lighting" is the only similar word on the page. — [allai.events listing](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)
- Schedule: doors open 12:00, opening and challenge at 13:00, hacking 13:30–18:30, top-5 leaderboard teams give 2-minute pitches at 18:45, awards at 19:15. Teams that don't finish first on the leaderboard "can still win through their pitch". — [Luma event page](https://luma.com/vjpy6vb2)
- allai.events gives the time as 15:00–20:00 but the same 12:00/13:00 schedule in its description. This is an internal inconsistency, and the Luma timing is the primary source. — [allai.events listing](https://allai.events/event/tu-berlin-hackathon-cloud-classification-with-sky-images-ml)
- A general web search for the event's partners found no partner announcement. — web search "TU Berlin Machine Learning Hackathon cloud classification sky images partners" (no relevant hits)

### Inferences
- "ligntningcharge" sits closer in spelling to "LightningChart" than to "Lightning AI". "Lighting Technology" is another plausible source of the confusion because it appears prominently in the challenge text.
- The team should **confirm at the opening (13:00)** whether a Lightning partner exists and whether it has its own prize or track. If none exists, the integrations below are still worth doing as visual or engineering polish for the 2-minute pitch, but they won't earn partner-prize credit.
- Of the two candidates, LightningChart fits better on the evidence: a charting library suits an image-classification challenge where the pitch, not just the leaderboard, can win. Lightning AI's main offer, cloud GPUs, overlaps with Nebius, which already provides GPUs at this event.

### Gaps
- I couldn't see slides, Discord or WhatsApp posts, or on-site banners. The partner list may have changed after the public pages were last updated.
- I couldn't confirm that "Chair of Lighting Technology" was the source of the confusion. It is a hypothesis.

## 2. How to install and license it quickly (package, licence key, free academic/trial options)?

### Takeaway
LightningChart Python is `pip install lightningchart` (v2.2.1, released 10 Dec 2026, Python ≥3.10, OS-independent pure-Python wheel). **It always needs a licence key; there is no keyless mode.** The fastest route is the free trial or "Data Scientist" free key from lightningchart.com/python-charts/, set with `lc.set_license(...)`. A free student licence also exists (student email plus proof of enrolment, LightningChart must be credited), but its turnaround time is unknown, so don't count on it during a 5-hour hack. For Lightning AI, LitServe is `pip install litserve` with no key. Lightning Studios need a lightning.ai account, and the size of the free-credit allowance is disputed.

### Cited Findings
**LightningChart Python**
- Package `lightningchart`, latest 2.2.1 released 10 Dec 2026. Requires Python 3.10+. One pure-Python wheel classified OS-independent; no explicit macOS or Apple Silicon note. Install with `pip install lightningchart`. — [PyPI: lightningchart](https://pypi.org/project/lightningchart/)
- PyPI describes the licence tiers as follows. "Data Scientist (free/premium)" covers personal projects, scripting and notebooks, and includes a 7-day free trial of premium features. "Software Developer" is a per-seat perpetual licence for embedding charts in distributed commercial software. PyPI links to a 7-day trial licence, a student licence and the docs. — [PyPI: lightningchart](https://pypi.org/project/lightningchart/)
- PyPI example: `lc.set_license("your-license-key")`, then `chart = lc.ChartXY(theme=lc.Themes.Light, title="Line Chart")`, `chart.add_line_series().add(x, y)`, `chart.open()`. — [PyPI: lightningchart](https://pypi.org/project/lightningchart/)
- Official agent guidance from LightningChart Ltd's GitHub (MIT): "A license key MUST be set before creating any chart"; "There is no keyless mode"; get a free licence from https://lightningchart.com/python-charts/. When using a **trial** key, `license_information` must be *exactly* `{'appTitle': 'LightningChart Python Trial', 'company': 'LightningChart Ltd.'}`:
  ```python
  lc.set_license(
      license_key=os.environ['LIGHTNINGCHART_LICENSE'],
      license_information={'appTitle': 'LightningChart Python Trial', 'company': 'LightningChart Ltd.'},
  )
  ```
  — [Lightning-Chart/lightningchart-python-mcp-server: context.md](https://github.com/Lightning-Chart/lightningchart-python-mcp-server/blob/master/src/lightningchart_mcp_server/context.md)
- The docs index lists separate licensing pages: "Licensing" ("LightningChart Python is a license-protected library, meaning that in order to use it, you need a license key"), "Data Scientist License", "Software Developer License" and "Student License". — [LightningChart Python docs llms.txt](https://lightningchart.com/python-charts/docs/llms.txt)
- Student licence, from a search-engine summary of the blocked pages. LightningChart Python is free for non-commercial use with indefinite validity, while the .NET and JS student licences last one year. Applicants need a student email and proof of enrolment (student ID, enrolment certificate or transcript). LightningChart must be credited in the work. Licences are non-transferable, so each teammate needs their own, and there is no dedicated support. The key is passed to `set_license`. — [Free LightningChart licenses for students](https://lightningchart.com/free-license-for-students/); [Student License EULA](https://lightningchart.com/eula/lightningchart-student-license/); [Docs: Student license](https://lightningchart.com/python-charts/docs/licensing/student-license/) (search summary only; pages returned HTTP 403 / Cloudflare challenge to direct fetch)
- Reseller price reference: a Data Scientist renewal listed at $882 for one year (search summary). — [ComponentSource: LightningChart Python licensing](https://www.componentsource.com/product/lightningchart-python/licensing)
- LightningChart publishes an official MCP server so AI coding agents (it names Claude Code, Cursor and others) use the current API instead of guessing: `claude mcp add lightningchart-python -- uvx lightningchart-mcp-server@latest`, or `pip install lightningchart-mcp-server`. — [lightningchart-python-mcp-server README](https://github.com/Lightning-Chart/lightningchart-python-mcp-server)
- Community example repos keep the key in an untracked `license_key.txt` (they ship `license_key.txt.example`) and call `lc.set_license(key)` positionally. — [gibanator/lightningchart_vitalsigns](https://github.com/gibanator/lightningchart_vitalsigns); [gibanator/lightningchart_thyroid](https://github.com/gibanator/lightningchart_thyroid)

**Lightning AI (alternative)**
- LitServe: `pip install litserve`, Apache-2.0, no key needed for local serving. A free tier is mentioned for cloud deploy (`lightning deploy server.py --cloud`), described as a "Generous free tier with pay as you go". — [Lightning-AI/LitServe](https://github.com/Lightning-AI/LitServe)
- Lightning's billing FAQ (search snippet) says every account gets 1 free 4-CPU Studio and other CPUs and GPUs are billed. Third-party trackers conflict on the free GPU allowance. One reports a Sept 2026 change from 15 monthly credits to a one-time grant of up to 30 credits (5 on signup, 25 after adding a card). Another reports a Nov 2026 change to "up to 50 free GPU hours". — [Lightning billing FAQ](https://lightning.ai/docs/platform/overview/faq/billing.md); [usagepricing.com Nov 2026 entry](https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-11-16-free-plan-gpu-hours-storage-cut)

### Inferences
- **Fastest LightningChart path (about 10 min):** each team member requests the free or trial key on lightningchart.com/python-charts/ in a real browser, which passes the Cloudflare check, then runs `export LIGHTNINGCHART_LICENSE=...` and `pip install lightningchart` in the existing venv. Apply for the student licence too, but don't depend on it arriving in time.
- If a LightningChart representative is on site, ask for a hackathon key directly. Vendors sponsoring hackathons usually provide one, though I found no source confirming this for this event.
- With Claude Code available (Anthropic credits are part of the event), adding the official LightningChart MCP server is the quickest way to get correct v2.2 API calls. LightningChart itself warns that agents mix in Matplotlib, Plotly and old-API code.
- Getting GPU minutes on Lightning AI may require a card, and the free allowance is unclear. Since Nebius already supplies GPUs at this event, Lightning Studios add little beyond LitServe.

### Gaps
- Whether the free or trial key is issued instantly or after manual review: the pages were unreadable (Cloudflare).
- Student-licence approval time: unknown.
- Whether a hackathon-specific licence or promo code exists for this event: no source found.

## 3. What chart types/features fit this project, and 3–5 concrete integrations in under 1–2 hours

### Takeaway
LightningChart Python v2.2 has features that map closely to this project. A **PolarChart heatmap** can render the 180° fisheye sky as a true sky dome (azimuth × zenith). A **ChartXY heatmap grid** suits the confusion matrix. A **BarChart** suits per-class F1 and stress-test accuracy. A **Dashboard** (grid layout) with **live mode** (`open(live=True)`) can stream predictions like a sky-camera monitoring station. Scrolling heatmaps and 3D surfaces are also available. Best pitch value for the effort: one Dashboard combining the sky-dome polar heatmap, the confusion matrix, stress-test bars and a live prediction timeline.

### Cited Findings
- The docs index lists these chart types. PolarChart: "high resolution Polar heat-maps", plus polar line, point, area, polygon and sector. ChartXY Heatmap ("high resolution heatmaps") and Scrolling heatmap (real-time streaming). BarChart. Dashboard ("organizing multiple charts in a grid layout"). Container (more flexible positioning, new in 2.1). Chart3D Surface and Scrolling surface (real-time). Gauge, Pie, Data Grid ("tabular data alongside charts"), Legend, Cursor. Guides cover "Real-time data", "Displaying charts — browser, notebook, and live mode" and "Notebook usage". — [LightningChart Python docs llms.txt](https://lightningchart.com/python-charts/docs/llms.txt)
- The API index confirms class names `lightningchart.charts.polar_chart.PolarChart`, `PolarChartDashboard`, `lightningchart.series.polar_heatmap_series.PolarHeatmapSeries`, `lightningchart.series.heatmap_grid_series.HeatmapGridSeries`, `lightningchart.charts.bar_chart.BarChart`, `BarChartDashboard`, `lightningchart.charts.dashboard.Dashboard`, `ChartXYDashboard`, `GaugeChartDashboard`, `DataGridDashboard` and `lightningchart.set_license`. — [LightningChart Python API llms.txt](https://lightningchart.com/python-charts/api-documentation/llms.txt)
- Official polar heatmap example (search summary of the blocked page): creates a `PolarChart`, calls `add_heatmap_series(sectors=4, annuli=3)`, supplies an intensity matrix, sets `set_palette_coloring`, uses bilinear interpolation and opens the chart. The polar heatmap arrived in v1.0 (12 Nov 2024). — [Docs: Polar heatmap example](https://lightningchart.com/python-charts/docs/examples/polar-chart/heatmap/) (search summary); [ComponentSource v1.0 release](https://www.componentsource.com/product/lightningchart-python/releases/2909351)
- Official guidance: `chart.open()` renders a static chart (browser in scripts, inline IFrame in Jupyter). `chart.open(live=True)` is for data added after opening. Bulk data uses `series.add(x=[...], y=[...])`. Streaming uses `series.append_samples(x_values=[...], y_values=[...])`. Retention uses `series.set_max_sample_count(max_sample_count=..., automatic=False)`. A scrolling X axis uses `get_default_x_axis().set_scroll_strategy(strategy='scrolling')`. Auto X uses `add_line_series(schema={'x': {'pattern': 'progressive'}})`. Prefer `lc.Dashboard` over many separate charts. — [context.md (official)](https://github.com/Lightning-Chart/lightningchart-python-mcp-server/blob/master/src/lightningchart_mcp_server/context.md)
- Verified Dashboard usage in a community repo: `lc.Dashboard(columns=3, rows=4, theme=lc.Themes.Black)`, `dashboard.ChartXY(column_index=0, row_index=0, column_span=2, title='ECG')`, `dashboard.GaugeChart(column_index=2, row_index=0, row_span=2)`, `series.set_max_sample_count(10000)`, `dashboard.open(live=True)`, a loop of `series.add(x[i:i+5], y[i:i+5])`, then `dashboard.close()`. The same repo uses the older `add_line_series(data_pattern='ProgressiveX')`, which shows the API changed between versions. — [gibanator/lightningchart_vitalsigns dashboard.py](https://github.com/gibanator/lightningchart_vitalsigns/blob/98ada6202da3fd561cdd152db5bca4d3b518369d/dashboard.py)
- Verified heatmap-grid (correlation/confusion-style matrix) usage: `chart.add_heatmap_grid_series(...)`, `.set_start(x=0, y=0)`, `.set_end(x=n, y=n)`, `.set_step(x=1, y=1)`, `.set_wireframe_stroke(thickness=1, color=lc.Color('lightgrey'))`, `.invalidate_intensity_values(matrix.tolist())`, `.set_intensity_interpolation(False)`, `.set_palette_coloring(steps=[{"value": v, "color": lc.Color('blue')}, ...], ...)`. Axis labels use `x_axis.set_tick_strategy('Empty')` and `x_axis.add_custom_tick().set_tick_label_rotation(90)` with `.set_value(i + 0.5)` / `.set_text(label)`. Legend: `chart.add_legend(data=heatmap_series)`. — [soroush62/19-Channel-EEG…: 2.Cross-CorrelationMatrix.py](https://github.com/soroush62/19-Channel-EEG-Data-Analysis-Tutorial-with-LightningChart-Python)
- Verified BarChart usage: `bar_chart = lc.BarChart(...)`, `bar_chart.set_sorting('disabled')`, `bar_chart.set_data(data_list)`, `bar_chart.open()`. — [hataheriandani/Analysis_of_Sea_Ice_Levels_in_Python bar.py](https://github.com/hataheriandani/Analysis_of_Sea_Ice_Levels_in_Python)
- A multiclass-classification notebook (XGBoost + LightningChart) uses `lc.Dashboard(columns=1, rows=2)`, `lc.BarChart` (feature importance), `lc.PieChart(...).add_slices(...)`, and train/test loss curves via `add_line_series().append_samples(...)` with `add_legend().add(...)`. — [gibanator/lightningchart_thyroid](https://github.com/gibanator/lightningchart_thyroid)
- A LightningChart blog tutorial (search summary) builds a 2×2 Dashboard with a ChartXY heatmap used as a **confusion matrix**, a Chart3D bar chart and a separate polar heatmap. This is the vendor's own showcase of ML-evaluation visuals. — [LightningChart blog: AI sensors data analysis](https://lightningchart.com/blog/python/ai-sensors-data-analysis/) (search summary only)
- v2.2 added cursor customisation, PointableTextBox callouts, CheckBox and ButtonBox UI elements. — [dev.to: LightningChart Python 2.2](https://dev.to/omar_lightningchart/announcing-lightningchart-for-python-22-plotting-library-2lf7)
- LitServe minimal API: `class X(ls.LitAPI)` with `setup(self, device)` and `predict(self, request)`, then `ls.LitServer(X(max_batch_size=1), accelerator="auto").run(port=8000)`. — [Lightning-AI/LitServe](https://github.com/Lightning-AI/LitServe)

### Inferences — concrete integrations (ranked by judge impact per hour)

All code below is **sketch code**. API names marked ✔ appear verbatim in the cited official guidance or in working repos. Names marked ⚠ are inferred (from API class names or search summaries) and should be checked with `help()` or the official MCP server before relying on them.

**Common setup**
```python
import os, numpy as np, pandas as pd
import lightningchart as lc                                   # ✔
lc.set_license(license_key=os.environ["LIGHTNINGCHART_LICENSE"],  # ✔ (trial: add license_information exactly as in §2)
               license_information={"appTitle": "LightningChart Python Trial", "company": "LightningChart Ltd."})
```

**A. Sky-dome polar heatmap of the fisheye image, the "wow" visual (about 45–60 min).** A 180° all-sky image is already polar: azimuth is the angle around the centre, and zenith angle grows with radius (approximately linear for an equidistant fisheye, which is an assumption to check against the camera). Resample the image, or better, a Grad-CAM or per-patch confidence map, into azimuth × zenith bins and plot it on a PolarChart. The judges then see "where in the sky the model sees cumulus vs cirrus". This links directly to the solar-forecasting story from the challenge text.
```python
from PIL import Image
img = np.asarray(Image.open("sky.jpg").convert("L"), dtype=float)
H, W = img.shape; cx, cy, R = W/2, H/2, min(W, H)/2              # check the real circle centre/radius
n_az, n_zen = 360, 90
az = np.deg2rad(np.arange(n_az)); zen = np.arange(n_zen) / n_zen
A, Z = np.meshgrid(az, zen, indexing="ij")
xs = (cx + Z*R*np.cos(A)).astype(int).clip(0, W-1); ys = (cy + Z*R*np.sin(A)).astype(int).clip(0, H-1)
values = img[ys, xs]                                             # shape (sectors, annuli); maybe transpose — check docs

chart = lc.PolarChart(theme=lc.Themes.Dark, title="Sky dome: brightness / Grad-CAM")   # ⚠ ctor kwargs
hm = chart.add_heatmap_series(sectors=n_az, annuli=n_zen)       # ⚠ (from docs example summary)
hm.invalidate_intensity_values(values.tolist())                  # ⚠ name verified only for HeatmapGridSeries
hm.set_palette_coloring(steps=[{"value": 0, "color": lc.Color("black")},
                               {"value": 255, "color": lc.Color("white")}])  # ⚠ for polar
chart.open()                                                     # ✔
```

**B. Confusion-matrix heatmap from audit.py's CSV (about 20–30 min).** The pattern is verified from a working repo.
```python
cm = pd.read_csv("confusion_matrix.csv", index_col=0); labels = list(cm.columns); n = len(labels)
chart = lc.ChartXY(theme=lc.Themes.Light, title="Confusion matrix (normalised)")      # ✔
s = chart.add_heatmap_grid_series(columns=n, rows=n)             # ⚠ kwarg names (method ✔)
s.set_start(x=0, y=0); s.set_end(x=n, y=n); s.set_step(x=1, y=1)  # ✔
s.invalidate_intensity_values((cm.values / cm.values.sum(1, keepdims=True)).tolist())  # ✔
s.set_intensity_interpolation(False)                              # ✔
s.set_palette_coloring(steps=[{"value": 0, "color": lc.Color("white")},
                              {"value": 1, "color": lc.Color("blue")}])               # ✔ (other kwargs may be needed)
x_axis = chart.get_default_x_axis(); x_axis.set_tick_strategy("Empty")               # ✔
for i, lab in enumerate(labels):
    t = x_axis.add_custom_tick(); t.set_value(i + 0.5); t.set_text(lab)               # ✔
chart.open()
```

**C. Per-class F1 and stress-test robustness bars (about 15–20 min).**
```python
f1 = pd.read_csv("per_class_f1.csv")    # columns: class, f1
bc = lc.BarChart(title="Per-class F1", theme=lc.Themes.Light)   # ⚠ kwargs (class ✔)
bc.set_sorting("disabled")                                       # ✔
bc.set_data([{"category": r["class"], "value": float(r["f1"])} for _, r in f1.iterrows()])  # method ✔, dict format ⚠
bc.open()
```
Do the same with stress.py output (accuracy per corruption: blur, noise, brightness, JPEG and so on). Grouped bars for clean vs corrupted would be stronger, but the grouped/stacked API is unverified. The thyroid repo shows `barchart_grouped` exists as a pattern.

**D. "Sky-camera monitoring station" live Dashboard (about 45–60 min).** Simulate the camera feed by replaying test images in timestamp order. Stream predicted class index and confidence into a live timeline, a gauge for current confidence and an optional scrolling heatmap of class probabilities over time. Real-time streaming is LightningChart's core selling point, so this shows the product's strength rather than using it like Matplotlib.
```python
dash = lc.Dashboard(columns=3, rows=2, theme=lc.Themes.Black)                         # ✔
tl = dash.ChartXY(column_index=0, row_index=0, column_span=2, title="Predicted cloud type over time")  # ✔
conf = dash.ChartXY(column_index=0, row_index=1, column_span=2, title="Confidence")    # ✔
g = dash.GaugeChart(column_index=2, row_index=0, row_span=2)                          # ✔
cls_s = tl.add_point_series()      # ⚠ point series method name; add_line_series ✔
conf_s = conf.add_line_series(); conf_s.set_max_sample_count(5000)                    # ✔
dash.open(live=True)                                                                  # ✔
for t, (c, p) in enumerate(zip(pred_class_idx, pred_conf)):    # from predict.py CSV
    cls_s.add([t], [c]); conf_s.add([t], [p])                  # ✔ add(x, y); or append_samples(x_values=, y_values=) ✔
    g.set_value(p)                                             # ⚠
    time.sleep(0.05)
```

**E. Live training curves during train.py (about 15 min).** Open a live ChartXY before training and call `train_loss.add([epoch], [loss])` and `val_acc.add([epoch], [acc])` each epoch (✔ add / open(live=True)). It is cheap, and it shows something moving during the pitch or demo.

**Recommended pitch package:** combine A + B + C (+ D if time allows) in one `lc.Dashboard`. Use `dash.PolarChart(...)` / `dash.BarChart(...)` (⚠ inferred from `PolarChartDashboard` / `BarChartDashboard` classes) so everything sits on one screen. Credit "Visualised with LightningChart Python" on the slide, which the student EULA requires anyway.

**Lightning AI alternatives (if the partner turns out to be Lightning AI):**
1. **LitServe API around predict.py (about 30 min, verified API).**
   ```python
   import litserve as ls, torch, timm, io, base64
   from PIL import Image
   class CloudAPI(ls.LitAPI):
       def setup(self, device):
           self.model = timm.create_model("<arch>", num_classes=N); self.model.load_state_dict(torch.load("best.pt", map_location=device))
           self.model.eval().to(device); self.device = device   # plus the same eval transform as predict.py
       def predict(self, request):
           img = Image.open(io.BytesIO(base64.b64decode(request["image_b64"]))).convert("RGB")
           with torch.no_grad(): p = self.model(tfm(img).unsqueeze(0).to(self.device)).softmax(-1)[0]
           return {"class": CLASSES[int(p.argmax())], "confidence": float(p.max())}
   if __name__ == "__main__":
       ls.LitServer(CloudAPI(max_batch_size=1), accelerator="auto").run(port=8000)   # ✔ (structure from README)
   ```
   `accelerator="auto"` picking MPS on Apple Silicon is unverified in this session; fall back to `"cpu"` if needed.
2. **Lightning Studio GPU** for a bigger timm backbone or k-fold training. Only worthwhile if free credits arrive quickly; Nebius GPUs are the event's official GPU offer.
3. **PyTorch Lightning Trainer** refactor: not recommended under time pressure, because rewriting train.py risks breaking a working pipeline for little judge value.

### Gaps
- The exact signatures of `PolarChart.add_heatmap_series`, the polar intensity-setting method, `GaugeChart.set_value`, the `BarChart.set_data` dict format, and Dashboard factory methods for Polar and Bar charts could not be read from the docs (Cloudflare). Verify with `help(lc.PolarChart)` after installing, or through the official MCP server.
- Whether LightningChart can export a chart to PNG from Python (for slides) was not confirmed. No `save_to_file`-style method turned up in the API index or in code search. The fallback is an OS screenshot of the browser window.
- The fisheye projection model of the TU Berlin Lichttechnik sky camera (equidistant vs equisolid) is unknown. The polar mapping in sketch A assumes equidistant.

## 4. What did this company reward at past hackathons and what impressed them?

### Takeaway
I found **no verifiable record** of LightningChart prizes, tracks or winners at past hackathons. Searches on Devpost and the general web returned only unrelated "Lightning Network" crypto hackathons. What the company itself promotes, through official tutorials, intern projects and its blog, is domain-specific scientific dashboards: medical vitals, EEG, seismic, solar wind, sensor AI with confusion-matrix heatmaps. These lean on real-time streaming, dashboards, polar and 3D charts. For Lightning AI, there is evidence of past events (AI Hack Day, a "Storm Chaser Challenge" with a $1K prize) but no criteria were found.

### Cited Findings
- A search for LightningChart hackathon sponsorships and prizes found none. The results covered unrelated Lightning Network hackathons and a Salesforce "Lightning Challenge". — web searches "LightningChart hackathon prize university 2026" and "\"LightningChart\" hackathon sponsor challenge" (no LightningChart hits; e.g. [Strike Lightning hackathon (Devpost)](https://strike.devpost.com/) is unrelated)
- LightningChart's showcase material is domain-specific scientific and engineering dashboards. Examples: a "Defense Industry AI sensors Data Analysis" tutorial with a confusion-matrix heatmap and a polar heatmap ([LightningChart blog](https://lightningchart.com/blog/python/ai-sensors-data-analysis/), search summary). Public repos titled "…with LightningChart Python" cover EEG, oil and gas pipeline monitoring, seismic monitoring, solar-wind/aurora, vital signs, and real-time audio with PyQt. One repo is described as "LightningChart Python articles done during my internship". — GitHub repo search results: [soroush62/19-Channel-EEG…](https://github.com/soroush62/19-Channel-EEG-Data-Analysis-Tutorial-with-LightningChart-Python), [Welkro/lightningchart-python-seismic-monitor](https://github.com/Welkro/lightningchart-python-seismic-monitor), [gibanator/lightningchart_aurora](https://github.com/gibanator/lightningchart_aurora), [Mikael-Vnen/LightningChart-Python-articles](https://github.com/Mikael-Vnen/LightningChart-Python-articles)
- LightningChart markets itself on performance: "GPU-accelerated … high-performance rendering of large datasets, real-time streams, 3D, maps, dashboards and scientific visualization". — [context.md (official)](https://github.com/Lightning-Chart/lightningchart-python-mcp-server/blob/master/src/lightningchart_mcp_server/context.md)
- Lightning AI has held its own events, for example "AI Hack Day" at GitHub's San Francisco campus (no prize details in the result). It also ran a "Lightning AI Storm Chaser Challenge Series" advertised as "Win 1K" (title only). — [Lightning AI Hack Day page](https://lightning.ai/pages/events/hackathon/ai-hack-day); [W&B ML News: Storm Chaser Challenge](https://wandb.ai/telidavies/ml-news/reports/Win-1K-With-The-Lightning-AI-Storm-Chaser-Challenge-Series--VmlldzoyMzU1ODEz)

### Inferences
- A charting vendor's judge is likely to value: (1) visuals that use the library's distinctive strengths (live streaming, polar heatmap, many synchronised charts in a dashboard, large data) rather than charts any library can draw; (2) a clear domain story, such as "a sky-camera monitoring console for solar-power forecasting"; (3) visible credit to the product. The sky-dome polar heatmap and the live monitoring dashboard hit all three.
- For Lightning AI, a running LitServe endpoint called live during the pitch is the most demonstrable use.

### Gaps
- No past prize criteria, amounts or winning projects were found for either company. No Devpost or Junction pages listing LightningChart prizes turned up within the call budget.

## 5. Any gotchas (licence key at runtime, Jupyter vs script, macOS support, offline use)?

### Takeaway
Main risks: (1) **no key, no chart**, since there is no keyless mode, trial keys need the exact `license_information` dict, and student keys may not arrive in time; (2) **API drift between versions** (old tutorials use `data_pattern='ProgressiveX'`, while v2.x guidance uses `schema={'x': {'pattern': 'progressive'}}`), so trust only v2.2 docs or the MCP server; (3) charts render in a **browser or IFrame**, not as image files, and PNG export is unverified; (4) the docs site blocks automated fetchers, so read the docs in a normal browser or use the `llms.txt` indexes or the MCP server.

### Cited Findings
- No keyless mode; the key must be set before any chart is created; trial keys need the exact `license_information`. — [context.md (official)](https://github.com/Lightning-Chart/lightningchart-python-mcp-server/blob/master/src/lightningchart_mcp_server/context.md)
- Display: `chart.open()` opens a browser from scripts and an inline IFrame in Jupyter. `open(live=True)` is needed when data changes after opening. A full-dataset re-send per update is discouraged. — [context.md (official)](https://github.com/Lightning-Chart/lightningchart-python-mcp-server/blob/master/src/lightningchart_mcp_server/context.md)
- It works in "Jupyter notebooks and standalone scripts", with NumPy, Pandas and PyQt. Python ≥3.10. Pure-Python wheel, OS-independent; macOS is not specifically mentioned. — [PyPI: lightningchart](https://pypi.org/project/lightningchart/)
- The API changed across versions. A community dashboard uses `add_line_series(data_pattern='ProgressiveX')` ([vitalsigns dashboard.py](https://github.com/gibanator/lightningchart_vitalsigns/blob/98ada6202da3fd561cdd152db5bca4d3b518369d/dashboard.py)), while official current guidance uses `add_line_series(schema={'x': {'pattern': 'progressive'}})` and warns "Version matters" ([context.md](https://github.com/Lightning-Chart/lightningchart-python-mcp-server/blob/master/src/lightningchart_mcp_server/context.md)).
- LightningChart warns that AI agents "often produce broken LightningChart Python code because they mix it with Matplotlib, Plotly, LightningChart JS, old API versions, or guessed method signatures". — [lightningchart-python-mcp-server README](https://github.com/Lightning-Chart/lightningchart-python-mcp-server)
- The student licence is non-transferable (one per teammate), requires crediting LightningChart and includes no support (search summary). — [Free LightningChart licenses for students](https://lightningchart.com/free-license-for-students/)
- lightningchart.com docs and licensing pages returned HTTP 403 with a "Just a moment… Enable JavaScript and cookies" Cloudflare challenge to WebFetch and curl. The `llms.txt` indexes returned HTTP 200. — direct observation during this research ([docs llms.txt](https://lightningchart.com/python-charts/docs/llms.txt))
- Python 3.10+ is required. — [PyPI: lightningchart](https://pypi.org/project/lightningchart/)

### Inferences
- Check the venv's Python version first (`python -V`). If the timm pipeline runs on 3.9, LightningChart won't install, so create a separate 3.10+ venv just for visualisation scripts that read the CSVs. This also isolates the main pipeline from dependency risk.
- Keep the visualisation **decoupled**: separate `viz_lc.py` scripts that read the CSVs train.py, predict.py, audit.py and stress.py already produce. Nothing in the training or inference path changes, so a licence or API problem can't break the leaderboard submission.
- Have Matplotlib PNG fallbacks of the same plots ready for slides in case the key fails or the conference Wi-Fi is down.
- Do a **dry run with Wi-Fi off** before the pitch. Whether licence validation or chart rendering needs internet is unverified (see Gaps). The browser-based rendering suggests a local server plus web assets, which may be bundled.
- Apple Silicon: a pure-Python wheel should install, and rendering happens in the browser through WebGL, so no native GPU dependency is expected. This is not explicitly confirmed by the vendor.
- On Lightning AI and LitServe on a Mac: test `accelerator="auto"` versus `"mps"` versus `"cpu"` locally. Running the server and the LightningChart live dashboard on the same laptop is fine for a demo.

### Gaps
- Offline behaviour (licence validation phone-home, bundled JS assets): not documented in any page I could read.
- PNG/SVG export from Python: unconfirmed.
- How long the trial key lasts (7 days per PyPI) and whether it watermarks charts: watermarking is not documented in the sources I could read.
- Whether `lightningchart` 2.2.1 has any known issues on macOS 27 / Apple Silicon: no source found.
