"""FastAPI dashboard.

Endpoints:
    GET  /                  -> HTML dashboard with chart.js
    GET  /api/runs          -> list of runs in results/
    GET  /api/runs/{name}   -> records for a specific run file (basename or path)
    POST /api/runs/aggregate  -> rollup metrics for posted records
    GET  /healthz           -> liveness probe
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from src.dashboard import aggregate, list_runs, load_run, position_curve


RESULTS_DIR = os.environ.get("LCLEVAL_OUT_DIR", "results")

app = FastAPI(title="long-context-llm-eval dashboard", version="0.1.0")


@app.get("/api/runs")
def get_runs() -> list[dict[str, Any]]:
    return list_runs(RESULTS_DIR)


@app.get("/api/runs/{name}")
def get_run(name: str) -> dict[str, Any]:
    p = Path(RESULTS_DIR) / name
    if not p.exists():
        matches = list(Path(RESULTS_DIR).rglob(name))
        if not matches:
            raise HTTPException(status_code=404, detail="run not found")
        p = matches[0]
    data = load_run(p)
    data["aggregate"] = aggregate(data.get("records", []))
    data["position_curve"] = position_curve(data.get("records", []))
    return data


@app.post("/api/runs/aggregate")
def post_aggregate(payload: dict[str, Any]) -> dict[str, Any]:
    return aggregate(payload.get("records", []))


_INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"/>
<title>long-context-llm-eval</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
body { font-family: system-ui, sans-serif; margin: 24px; max-width: 1100px; }
h1 { font-weight: 600; }
.row { display: flex; gap: 16px; flex-wrap: wrap; }
.card { border: 1px solid #ddd; border-radius: 8px; padding: 16px; flex: 1 1 480px; }
.muted { color: #888; font-size: 13px; }
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #eee; padding: 6px 10px; text-align: left; font-size: 14px; }
</style>
</head>
<body>
<h1>long-context LLM eval</h1>
<p class="muted">Compare frontier LLMs on needle-in-haystack, multi-doc QA, summarization and retrieval at 32k - 1M tokens.</p>
<div class="row">
  <div class="card"><h3>runs</h3><div id="runs"></div></div>
  <div class="card"><h3>per-model summary</h3><canvas id="byModel"></canvas></div>
</div>
<div class="card"><h3>position recall (lost-in-the-middle)</h3><canvas id="posRecall"></canvas></div>
<div class="card"><h3>raw rollup</h3><div id="rollup"></div></div>

<script>
const PALETTE = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f'];
function color(i){ return PALETTE[i % PALETTE.length]; }

async function loadRuns() {
  const r = await fetch('/api/runs');
  const runs = await r.json();
  const root = document.getElementById('runs');
  if (runs.length === 0) { root.innerHTML = '<i>no runs yet</i>'; return; }
  const links = runs.map(x => `<div><a href="#" data-run="${x.path}">${x.name} @ ${x.target_tokens} tok (${x.n_records} records)</a></div>`);
  root.innerHTML = links.join('');
  document.querySelectorAll('[data-run]').forEach(a => {
    a.onclick = (e) => { e.preventDefault(); loadRun(a.dataset.run.split(/[\\\\/]/).pop()); };
  });
  if (runs[0]) loadRun(runs[0].path.split(/[\\\\/]/).pop());
}
async function loadRun(name) {
  const r = await fetch('/api/runs/' + encodeURIComponent(name));
  const data = await r.json();
  drawByModel(data.aggregate.rows);
  drawPosRecall(data.position_curve);
  drawRollup(data.aggregate.rows);
}
function drawByModel(rows) {
  const labels = rows.map(r => r.model + ' / ' + r.task);
  const primary = rows.map(r => r.exact_match_mean ?? r.recall_mean ?? r.rouge1_f_mean ?? 0);
  const ctx = document.getElementById('byModel');
  if (window._byModel) window._byModel.destroy();
  window._byModel = new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets: [{ label: 'primary metric', data: primary, backgroundColor: labels.map((_,i)=>color(i)) }] },
    options: { responsive: true, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 1 } } }
  });
}
function drawPosRecall(byModel) {
  const datasets = Object.entries(byModel || {}).map(([m, pts], i) => ({
    label: m, data: pts.map(p => ({x: p.depth, y: p.hit})), showLine: true, fill: false,
    borderColor: color(i), backgroundColor: color(i)
  }));
  const ctx = document.getElementById('posRecall');
  if (window._posRecall) window._posRecall.destroy();
  window._posRecall = new Chart(ctx, {
    type: 'scatter',
    data: { datasets },
    options: { scales: { x: { title: { display: true, text: 'depth' } }, y: { min: 0, max: 1, title: { display: true, text: 'recall' } } } }
  });
}
function drawRollup(rows) {
  if (!rows.length) { document.getElementById('rollup').innerHTML = '<i>no rows</i>'; return; }
  const cols = ['model','task',...Object.keys(rows[0]).filter(k => k!=='model'&&k!=='task')];
  let html = '<table><thead><tr>' + cols.map(c=>`<th>${c}</th>`).join('') + '</tr></thead><tbody>';
  for (const r of rows) {
    html += '<tr>' + cols.map(c => `<td>${typeof r[c]==='number' ? r[c].toFixed(3) : (r[c] ?? '')}</td>`).join('') + '</tr>';
  }
  html += '</tbody></table>';
  document.getElementById('rollup').innerHTML = html;
}
loadRuns();
</script>
</body></html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(_INDEX_HTML)


@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse({"ok": True})
