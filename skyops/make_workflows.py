"""Write the two n8n workflows of the SkyOps loop as importable JSON (n8n -> Workflows -> Import from file).

  skyops/n8n/skyops_router.json         Webhook -> trust router + solar impact (Code) -> Switch:
                                          0 alert  : sky regime changed -> Claude writes the operator briefing
                                          1 log    : trusted, nothing changed -> acknowledge
                                          2 review : model unsure (< 0.6) -> Claude explains the doubt + expert form link
                                        Also decides when enough expert labels arrived to request a retrain.
  skyops/n8n/skyops_expert_review.json  n8n Form for the human expert; on submit the browser is redirected to the
                                        SkyOps station on the Mac (localhost), which records the label.

After import: select your Anthropic credential on the two "Claude" HTTP nodes, activate both workflows,
and pass the router's production webhook URL + the form URL to skyops/live.py.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "n8n"
MODEL = "claude-haiku-5-5"
RETRAIN_EVERY = 5          # expert labels per retrain request (small so the demo shows it)
STATION = "http://localhost:8766"

ROUTER_CODE = r"""
// SkyOps trust router: the model's measured reliability decides what happens next.
// Out-of-fold evidence (1,381 skies): conf >= 0.6 -> 96.7 % correct; conf < 0.6 -> 36.7 % wrong.
const TRUST = 0.6, RETRAIN_EVERY = %RETRAIN_EVERY%;
const IMPACT = {
  "Clear sky":                 ["high, stable", 0, "no action - maximum yield expected"],
  "Cumulonimbus/Nimbostratus": ["very low, storm", 3, "storm protocol: curtail, protect equipment, lightning watch"],
  "Cumulus":                   ["high but broken", 3, "fast ramps (up to +/-50% in minutes): pre-charge battery, enable ramp-rate control"],
  "Stratocumulus/Altostratus": ["reduced, variable", 2, "lower the intraday forecast, keep spinning reserve"],
  "Stratus":                   ["low, flat (diffuse)", 1, "re-forecast lower; low variability - good window for maintenance"],
  "Cirrostratus/Cirrus":       ["slightly reduced", 1, "thin high cloud: small diffuse loss, watch for thickening"],
  "Altocumulus/Cirrocumulus":  ["moderate, patchy", 2, "patchy shading: moderate ramps, keep battery headroom"],
};
const f = $json.body ?? $json;
const [pv, risk, action] = IMPACT[f.pred_name] ?? ["unknown", 1, "check manually"];
const trusted = f.conf >= TRUST;
// debounced: a new regime must be seen in 2 consecutive trusted frames before the operator is alerted
const regimeChanged = trusted && f.pred_name !== f.prev_regime && f.pred_name === f.last_trusted;
const route = !trusted ? "review" : (regimeChanged ? "alert" : "log");
const retrain = (f.labels_since_retrain ?? 0) >= RETRAIN_EVERY;
const pct = (x) => (100 * x).toFixed(0) + "%";
const top = f.top2_names.map((n, i) => `${n} (${pct(f.top2_probs[i])})`).join(" vs ");
const sun = f.sun_az == null ? "sun hidden" : `sun at azimuth ${f.sun_az} deg, zenith ${f.sun_zen} deg`;
const ctx = `Sky camera frame ${f.id}: model says ${f.pred_name} at ${pct(f.conf)} confidence (${top}). ` +
            `Cloud cover ${pct(f.cloud_cover)} of the dome, ${sun}. Previous sky regime: ${f.prev_regime ?? "none"}.`;
const prompt = route === "alert"
  ? `You brief the operator of a 20 MW solar PV plant. ${ctx} Expected PV output: ${pv}; ramp risk ${risk}/3; ` +
    `standard action: ${action}. Write exactly 2 short sentences: what changed in the sky and what the operator ` +
    `should do in the next 30 minutes. No preamble.`
  : `You assist a meteorologist reviewing a sky-camera cloud classifier. ${ctx} The model is unsure (below the 60% ` +
    `trust threshold, where 37% of its answers are wrong). In at most 3 short bullet points: why these two cloud ` +
    `types are easy to confuse, and which visual cue in an all-sky image would settle it. No preamble.`;
return [{ json: { ...f, route, route_index: {alert: 0, log: 1, review: 2}[route], trusted, regime_changed: regimeChanged,
  pv_output: pv, ramp_risk: risk, action, retrain, prompt } }];
""".replace("%RETRAIN_EVERY%", str(RETRAIN_EVERY))

ALERT_FMT = r"""
const f = $('Trust router + solar impact').item.json;
const text = ($json.content ?? []).map(b => b.text ?? "").join(" ").trim();
return [{ json: { id: f.id, route: "alert", regime: f.pred_name, pv_output: f.pv_output, ramp_risk: f.ramp_risk,
  action: f.action, briefing: text, retrain: f.retrain } }];
"""

LOG_FMT = r"""
const f = $json;
return [{ json: { id: f.id, route: "log", regime: f.pred_name, pv_output: f.pv_output, ramp_risk: f.ramp_risk,
  retrain: f.retrain } }];
"""

REVIEW_FMT = r"""
const f = $('Trust router + solar impact').item.json;
const text = ($json.content ?? []).map(b => b.text ?? "").join(" ").trim();
const q = new URLSearchParams({ frame_id: f.id, model_guess: f.top2_names[0], alternative: f.top2_names[1] });
return [{ json: { id: f.id, route: "review", candidates: f.top2_names, reasoning: text,
  review_form: `${f.form_url}?${q.toString()}`, retrain: f.retrain } }];
"""


def claude_node(name, pos):
    return {
        "parameters": {
            "method": "POST", "url": "https://api.anthropic.com/v1/messages",
            "authentication": "predefinedCredentialType", "nodeCredentialType": "anthropicApi",
            "sendHeaders": True,
            "headerParameters": {"parameters": [{"name": "anthropic-version", "value": "2023-06-01"}]},
            "sendBody": True, "specifyBody": "json",
            "jsonBody": "={{ JSON.stringify({ model: '%s', max_tokens: 300, messages: [{ role: 'user', content: $json.prompt }] }) }}" % MODEL,
            "options": {"timeout": 30000},
        },
        "name": name, "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2, "position": pos,
        "notes": "Select your Anthropic credential here (Credential for Anthropic API).", "notesInFlow": True,
    }


def code(name, js, pos):
    return {"parameters": {"jsCode": js.strip()}, "name": name, "type": "n8n-nodes-base.code",
            "typeVersion": 2, "position": pos}


def respond(name, pos):
    return {"parameters": {"respondWith": "json", "responseBody": "={{ JSON.stringify($json) }}", "options": {}},
            "name": name, "type": "n8n-nodes-base.respondToWebhook", "typeVersion": 1.1, "position": pos}


def router():
    nodes = [
        {"parameters": {"httpMethod": "POST", "path": "skyops-frame", "responseMode": "responseNode", "options": {}},
         "name": "Sky frame in", "type": "n8n-nodes-base.webhook", "typeVersion": 2, "position": [0, 300],
         "webhookId": "skyops-frame"},
        code("Trust router + solar impact", ROUTER_CODE, [240, 300]),
        {"parameters": {"mode": "expression", "numberOutputs": 3, "output": "={{ $json.route_index }}"},
         "name": "Route by trust", "type": "n8n-nodes-base.switch", "typeVersion": 3.2, "position": [480, 300]},
        claude_node("Claude: operator briefing", [740, 100]),
        code("Format alert", ALERT_FMT, [980, 100]),
        respond("Respond alert", [1220, 100]),
        code("Format log", LOG_FMT, [740, 300]),
        respond("Respond log", [980, 300]),
        claude_node("Claude: why unsure?", [740, 500]),
        code("Format review", REVIEW_FMT, [980, 500]),
        respond("Respond review", [1220, 500]),
    ]
    conn = {
        "Sky frame in": {"main": [[{"node": "Trust router + solar impact", "type": "main", "index": 0}]]},
        "Trust router + solar impact": {"main": [[{"node": "Route by trust", "type": "main", "index": 0}]]},
        "Route by trust": {"main": [[{"node": "Claude: operator briefing", "type": "main", "index": 0}],
                                    [{"node": "Format log", "type": "main", "index": 0}],
                                    [{"node": "Claude: why unsure?", "type": "main", "index": 0}]]},
        "Claude: operator briefing": {"main": [[{"node": "Format alert", "type": "main", "index": 0}]]},
        "Format alert": {"main": [[{"node": "Respond alert", "type": "main", "index": 0}]]},
        "Format log": {"main": [[{"node": "Respond log", "type": "main", "index": 0}]]},
        "Claude: why unsure?": {"main": [[{"node": "Format review", "type": "main", "index": 0}]]},
        "Format review": {"main": [[{"node": "Respond review", "type": "main", "index": 0}]]},
    }
    return {"name": "SkyOps router (trust-aware cloud alerts)", "nodes": nodes, "connections": conn,
            "settings": {"executionOrder": "v1"}, "pinData": {}}


def expert_review():
    classes = ["Clear sky", "Cumulonimbus/Nimbostratus", "Cumulus", "Stratocumulus/Altostratus",
               "Stratus", "Cirrostratus/Cirrus", "Altocumulus/Cirrocumulus"]
    nodes = [
        {"parameters": {
            "formTitle": "SkyOps expert review",
            "formDescription": "The cloud classifier was unsure about this sky (below its 60% trust threshold). "
                               "Look at the frame in the SkyOps station tab and choose the cloud type you see.",
            "formFields": {"values": [
                {"fieldLabel": "Frame ID", "fieldName": "frame_id", "fieldType": "hiddenField"},
                {"fieldLabel": "Model's guess", "fieldName": "model_guess", "fieldType": "hiddenField"},
                {"fieldLabel": "Cloud type you see", "fieldName": "cloud_type", "fieldType": "dropdown",
                 "fieldOptions": {"values": [{"option": c} for c in classes]}, "requiredField": True},
                {"fieldLabel": "How sure are you?", "fieldName": "expert_confidence", "fieldType": "dropdown",
                 "fieldOptions": {"values": [{"option": o} for o in ["certain", "fairly sure", "guessing"]]}},
            ]},
            "responseMode": "lastNode",
            "options": {"path": "skyops-review", "appendAttribution": False},
        }, "name": "Expert review form", "type": "n8n-nodes-base.formTrigger", "typeVersion": 2.2,
            "position": [0, 300], "webhookId": "skyops-review"},
        {"parameters": {
            "operation": "completion", "respondWith": "redirect",
            "redirectUrl": "=" + STATION + "/label?id={{ encodeURIComponent($json.frame_id) }}"
                           "&label={{ encodeURIComponent($json.cloud_type) }}"
                           "&model_guess={{ encodeURIComponent($json.model_guess) }}"
                           "&sure={{ encodeURIComponent($json.expert_confidence) }}",
        }, "name": "Send label to SkyOps station", "type": "n8n-nodes-base.form", "typeVersion": 1,
            "position": [260, 300], "webhookId": "skyops-review-end"},
    ]
    conn = {"Expert review form": {"main": [[{"node": "Send label to SkyOps station", "type": "main", "index": 0}]]}}
    return {"name": "SkyOps expert review (human in the loop)", "nodes": nodes, "connections": conn,
            "settings": {"executionOrder": "v1"}, "pinData": {}}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "skyops_router.json").write_text(json.dumps(router(), indent=1))
    (OUT / "skyops_expert_review.json").write_text(json.dumps(expert_review(), indent=1))
    print("wrote", *sorted(p.name for p in OUT.glob("*.json")))
