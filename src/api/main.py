"""FastAPI dashboard.

Endpoints:
    GET  /                  -> HTML dashboard with chart.js
    GET  /api/runs          -> list of runs in results/
    GET  /api/runs/{name}   -> records for a specific run file (basename)
    POST /api/runs/aggregate  -> rollup metrics for posted records
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from src.dashboard import aggregate, list_runs, load_run


RESULTS_DIR = os.environ.get("LCLEVAL_OUT_DIR", "results")

app = FastAPI(title="long-context-llm-eval dashboard", version="0.1.0")


@app.get("/api/runs")
def get_runs() -> list[dict[str, Any]]:
    return list_runs(RESULTS_DIR)


@app.get("/api/runs/{name}")
def get_run(name: str) -> dict[str, Any]:
    p = Path(RESULTS_DIR) / name
    if not p.exists():
        # try recursive
        matches = list(Path(RESULTS_DIR).rglob(name))
        if not matches:
            raise HTTPException(status_code=404, detail="run not found")
        p = matches[0]
    data = load_run(p)
    data["aggregate"] = aggregate(data.get("records", []))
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
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #eee; padding: 6px 10px; text-align: left; font-size: 14px; }
</style>
</head>
<body>
<h1>long-context LLM eval</h1>
<div class="row">
  <div class="card"><h3>runs</h3><div id="runs"></div></div>
  <div class="card"><h3>per-model summary</h3><canvas id="byModel"></canvas></div>
</div>
<div class="card"><h3>position recall</h3><canvas id="posRecall"></canvas></div>
<script>
async function loadRuns() {
  const r = await fetch('/api/runs');
  const runs = await r.json();
  const root = document.getElementById('runs');
  if (runs.length === 0) { root.innerHTML = '<i>no runs yet</i>'; return; }
  const links = runs.map(x => `<div><a href="#" data-run="${x.path}">${x.name} @ ${x.target_tokens} tok</a></div>`);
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
  drawPosRecall(data.records);
}
function drawByModel(rows) {
  const labels = rows.map(r => r.model + ' / ' + r.task);
  const em = rows.map(r => r.exact_match_mean ?? r.recall_mean ?? r.rouge1_f_mean ?? 0);
  const ctx = document.getElementById('byModel');
  if (window._byModel) window._byModel.destroy();
  window._byModel = new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets: [{ label: 'primary metric', data: em }] },
    options: { responsive: true, plugins: { legend: { display: false } } }
  });
}
function drawPosRecall(records) {
  const byModel = {};
  for (const r of records) {
    const d = (r.meta || {}).depth;
    if (d == null) continue;
    const key = r.model;
    byModel[key] = byModel[key] || [];
    byModel[key].push({ x: d, y: (r.scores || {}).exact_match || 0 });
  }
  const datasets = Object.entries(byModel).map(([m, pts]) => ({
    label: m, data: pts.sort((a,b)=>a.x-b.x), showLine: true, fill: false
  }));
  const ctx = document.getElementById('posRecall');
  if (window._posRecall) window._posRecall.destroy();
  window._posRecall = new Chart(ctx, {
    type: 'scatter',
    data: { datasets },
    options: { scales: { x: { title: { display: true, text: 'depth' } }, y: { min: 0, max: 1 } } }
  });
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
