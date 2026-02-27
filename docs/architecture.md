# Architecture

```
suite.yaml ──┐
             ▼
        SuiteConfig  (pydantic)
             │
             ▼
   ┌─────────┴───────────┐
   │                     │
   ▼                     ▼
 tasks.factory        runners.factory
   │                     │
   ▼                     ▼
 build()             generate()
   │                     │
   └─────► run_suite ────┘
                 │
                 ▼
        results/run-*.json
                 │
                 ▼
          dashboard.aggregate
                 │
                 ▼
          FastAPI + chart.js
```

Tasks build prompts and own their scoring. Runners are thin wrappers around
provider SDKs that return `GenResult`. The suite runner glues both together,
caches outputs to disk, and serializes the records to JSON. The FastAPI app
reads the JSON files and renders rollups.
