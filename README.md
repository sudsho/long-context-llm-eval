# long-context-llm-eval

A yaml-driven evaluation framework for long-context LLMs. It defines a small set
of controlled probes (needle-in-a-haystack at configurable depths, position-bias
sweeps, planted-key retrieval, multi-document QA) and a provider-abstraction
layer that lets the same suite target the OpenAI, Anthropic, Google, or
HuggingFace-local SDK.

This is an evaluation harness, not a benchmarking study. No accuracy numbers
from any frontier model are shipped or claimed here.

## Quick start (runs offline, no keys)

You do not need an API key, a network connection, or a model download to see the
harness end to end. A deterministic mock reader (`src/runners/mock_runner.py`)
parses the passage embedded in each prompt and returns the planted value, so
needle-in-a-haystack, position-bias, and planted-key retrieval are all scorable
without a real model.

```bash
pip install -r requirements.txt   # or just: pip install pyyaml tiktoken pydantic
python scripts/smoke.py           # or: make smoke
```

The smoke builds synthetic long contexts with a needle planted at five depths
across three lengths, runs the mock reader in two modes, and prints the
retrieval-accuracy-vs-depth/length table. Real output:

```
==================================================================
long-context-llm-eval :: offline smoke (mock reader, no keys)
==================================================================
lengths (tokens): [2000, 6000, 12000]
depths          : [0.05, 0.25, 0.5, 0.75, 0.95]

retrieval accuracy -- full-attention reader (sees whole passage)
  length \ depth |   0.05   0.25   0.50   0.75   0.95  | row_acc
  --------------------------------------------------------------
          2,000 |   100%   100%   100%   100%   100%  |   100%
          6,000 |   100%   100%   100%   100%   100%  |   100%
         12,000 |   100%   100%   100%   100%   100%  |   100%
  --------------------------------------------------------------
      depth_acc |   100%   100%   100%   100%   100%  |   100%

retrieval accuracy -- limited reader (6000-char head+tail window)
  length \ depth |   0.05   0.25   0.50   0.75   0.95  | row_acc
  --------------------------------------------------------------
          2,000 |   100%   100%     0%   100%   100%  |    80%
          6,000 |   100%     0%     0%     0%   100%  |    40%
         12,000 |     0%     0%     0%     0%   100%  |    20%
  --------------------------------------------------------------
      depth_acc |    67%    33%     0%    33%   100%  |    47%

running full suite: needle_offline_mock.yaml
  wrote results\needle_offline_mock\run-...json (40 records)
  ...
SMOKE OK
```

The full-attention reader recalls the needle at every depth and length, which
confirms the build/score path is wired correctly. The limited reader only
attends to a bounded head+tail character window, so it misses needles in the
middle and degrades as the passage grows: that is the classic "lost in the
middle" shape reproduced from a documented mechanism, not a fabricated curve.

You can also drive the mock through the yaml runner:

```bash
python -m src.suite suites/needle_offline_mock.yaml   # or: make run-offline
pytest tests -q                                       # 23 passing, no network
```

**What a real LLM adds.** The mock exercises the harness plumbing, not model
quality. Point a suite at a real provider (`openai`, `anthropic`, `google`, or a
local `hf_local` model) to measure how an actual long-context model handles the
same probes: whether its recall really sags in the middle, how far its effective
context reaches before accuracy falls off, and how retrieval holds up as the
planted-key count grows. Set the provider keys below and run one of the shipped
suites. Those numbers depend on your model and are not shipped here.

## What it covers

- **Needle in a haystack** at configurable depths (defaults: 5%, 25%, 50%, 75%, 95% of the prompt) and configurable haystack sizes.
- **Multi-document QA** over a small set of hand-written distractor documents plus one gold document; scored with exact match and token-level F1.
- **Retrieval quality**: a batch of synthetic key-value pairs is embedded in the context and the model is asked to recall a subset; scored with recall and an all-or-nothing exact-match rate.
- **Position bias**: the same fact is placed at multiple positions to chart recall vs depth.
- **Long summarization**: a document plus reference summary go in, ROUGE (and BERTScore if the optional dep is installed) come out. No shipped suite exercises this task; write your own yaml with an inline document and reference to try it.

## Layout

```
src/
  config.py
  tokens.py
  suite.py            # yaml-driven runner
  dashboard.py        # aggregation helpers
  api/main.py         # FastAPI + chart.js results UI
  tasks/
    needle.py
    multidoc_qa.py
    long_summary.py
    position_bias.py
    retrieval.py
  runners/
    mock_runner.py      # deterministic offline reader, no keys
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
  needle_offline_mock.yaml  # runs with no keys (mock provider)
  needle_32k.yaml
  needle_128k.yaml
  multidoc_128k.yaml
  full_1M.yaml
scripts/smoke.py            # offline smoke: accuracy-vs-depth/length table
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

Notes before you run anything:

- Update the model ids in the suite yaml to whatever your provider SDK currently accepts. The shipped names are placeholders and the pinned SDK versions may not match what a given model id needs at your provider.
- The OpenAI runner uses the Responses API. If you are on an older `openai` SDK, either upgrade to a version that exposes `client.responses` or swap the call to `client.chat.completions.create` in `src/runners/openai_runner.py`.
- The 1M-token retrieval and multi-doc suites are impractically slow to build with the current tokenization pattern; treat `suites/full_1M.yaml` as a template, not a runnable configuration, unless you rewrite the haystack builders to avoid re-tokenizing the full prompt on every step.

## Suites

Each suite is a yaml file describing models and tasks. Example:

```yaml
name: needle_32k
target_tokens: 32000
models:
  - { provider: openai,    name: <your-model-id>, max_context: 1000000 }
  - { provider: anthropic, name: <your-model-id>, max_context: 200000  }
  - { provider: google,    name: <your-model-id>, max_context: 1000000 }
tasks:
  - { kind: needle,        name: needle_basic,   params: { depths: [0.05, 0.25, 0.5, 0.75, 0.95] } }
  - { kind: position_bias, name: pos_bias_basic, params: { n_positions: 10 } }
```

## Metrics

| task            | metrics reported                     |
| --------------- | ------------------------------------ |
| needle          | exact_match (case-insensitive contains) |
| multidoc_qa     | exact_match, token-level F1          |
| long_summary    | ROUGE-1/2/L (BERTScore if installed) |
| retrieval       | recall, exact_match_rate             |
| position_bias   | exact_match by depth                 |

Note: `exact_match` inside `needle` and `position_bias` is a case-insensitive
substring check on the model output, not a normalized full-string match. The
normalized-string helper in `src/metrics/exact_match.py` is available for tests
and notebooks but is not wired into the pipeline.

## Dashboard

`uvicorn src.api.main:app --reload` opens a FastAPI app at `http://localhost:8000`. The root page renders two chart.js views of the latest run: a bar chart of the primary metric per model, and a scatter of position recall by depth. There is no ROUGE bar chart or heatmap; if you want those, extend `src/api/main.py`.

## Running with Docker

```bash
docker compose up dashboard
docker compose --profile batch run runner suites/needle_32k.yaml
```

The dashboard container binds `0.0.0.0:8000`. Do not expose it beyond localhost as-is; the `GET /api/runs/{name}` endpoint reads paths from `RESULTS_DIR` without containment checks and should be tightened before running on an untrusted network.

## CI

An example workflow lives at `ci/test.yml.example`. Move it to
`.github/workflows/test.yml` to enable it. It runs ruff + pytest on push and PR.

## License

MIT.
