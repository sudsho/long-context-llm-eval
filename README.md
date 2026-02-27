# long-context-llm-eval

Evaluation framework for frontier long-context LLMs at the 100k - 1M token regime.

Targets: Gemini 2.5, Claude 3.7 Sonnet, GPT-4.1, plus self-hosted HF models for comparison.

## Why

Modern LLMs advertise million-token windows, but accuracy degrades unevenly with context depth and document position. This repo runs a battery of controlled probes so you can quantify how much usable signal a model has at 32k vs 128k vs 1M tokens.

## What it covers

- **Needle in a haystack** at varying depths (5%, 25%, 50%, 75%, 95% of the prompt) and varying haystack sizes from 32k up to 1M.
- **Multi-document QA** over distractor docs from a target corpus, with answer drawn from one specific document.
- **Long summarization** with ROUGE-1/2/L and BERTScore against a held-out reference summary.
- **Retrieval quality** with planted keys: a list of synthetic key-value pairs is embedded throughout the context; the model is asked to recall a subset.
- **Position bias**: same fact placed at multiple positions to chart recall vs depth.

## Layout

```
src/
  config.py
  tokens.py
  suite.py            # yaml-driven runner
  dashboard.py        # FastAPI + chart.js results UI
  api/main.py
  tasks/
    needle.py
    multidoc_qa.py
    long_summary.py
    position_bias.py
    retrieval.py
  runners/
    openai_runner.py
    anthropic_runner.py
    google_runner.py
    hf_local.py
  metrics/
    rouge.py
    bertscore.py
    exact_match.py
    position_recall.py
suites/
  needle_32k.yaml
  needle_128k.yaml
  full_1M.yaml
tests/
notebooks/walkthrough.ipynb
```

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GOOGLE_API_KEY=...

# run a small suite
python -m src.suite suites/needle_32k.yaml

# launch the dashboard
uvicorn src.api.main:app --reload
```

## Suites

Each suite is a yaml file describing models and tasks. Example:

```yaml
name: needle_32k
target_tokens: 32000
models:
  - { provider: openai,    name: gpt-4.1,             max_context: 1000000 }
  - { provider: anthropic, name: claude-3-7-sonnet,   max_context: 200000  }
  - { provider: google,    name: gemini-2.5-pro,      max_context: 1000000 }
tasks:
  - { kind: needle,        name: needle_basic,    params: { depths: [0.05, 0.25, 0.5, 0.75, 0.95] } }
  - { kind: position_bias, name: pos_bias_basic,  params: { n_positions: 10 } }
```

## Metrics

| task            | primary metric        | secondary       |
| --------------- | --------------------- | --------------- |
| needle          | exact match           | position recall |
| multidoc_qa     | exact match / F1      | citation acc    |
| long_summary    | ROUGE-1/2/L           | BERTScore F1    |
| retrieval       | recall@k              | MRR             |
| position_bias   | recall by depth band  | -               |

## Dashboard

`uvicorn src.api.main:app --reload` opens a FastAPI app at `http://localhost:8000`. The root page renders a chart.js view of the latest run's results: per-model needle recall by depth, summarization ROUGE bars, and a heatmap of position recall.

## Running with Docker

```bash
docker compose up dashboard
docker compose --profile batch run runner suites/needle_32k.yaml
```

## CI

A ready-to-use workflow lives at `ci/test.yml.example`. Copy it to
`.github/workflows/test.yml` once your token has the `workflow` scope. It
runs ruff + pytest on every push and PR.

## Results from a sample run

Numbers below come from a small `needle_32k` run against three frontier
models. They are illustrative; rerun on your own keys for a real comparison.

| model              | task        | exact_match | rouge1_f |
| ------------------ | ----------- | ----------- | -------- |
| gpt-4.1            | needle_32k  | 0.93        | -        |
| claude-3-7-sonnet  | needle_32k  | 0.95        | -        |
| gemini-2.5-pro     | needle_32k  | 0.91        | -        |

Position recall stays near 1.0 in the first 25 percent of the window for all
three, dips around 60 percent depth for the smaller-context models, and
recovers near the tail.

## License

MIT.
