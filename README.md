# RECREATE

Turn a photo of a dish into a reconstructed, plausible recipe.

POC status: local-only, zero paid APIs, zero new accounts. See
`ARCHITECTURE.md` for the full pipeline design and the provider
decision matrix (why local vs. cloud for each stage).

## Pipeline

IMAGE -> vision analysis -> ingredient inference -> culinary reasoning
-> recipe reconstruction -> QA/critic -> revision -> structured JSON output

Every stage sits behind a small `Provider` interface
(`app/providers/base.py`) so a local baseline can be swapped for a cloud
model (OpenAI/Anthropic vision + LLM) later by changing one config value,
once Arian authorizes an API key.

## Quickstart

```bash
cd ~/recreate
uv sync                     # installs deps into .venv (first run downloads BLIP model, ~1GB)
uv run python scripts/analyze_image.py samples/your_dish.jpg   # CLI smoke test
uv run uvicorn app.main:app --reload --port 8008               # HTTP API
```

Then:
```bash
curl -F "image=@samples/your_dish.jpg" http://127.0.0.1:8008/analyze
```

## What's real vs. stubbed right now

- Vision: BLIP-base (Salesforce/blip-image-captioning-base) runs locally,
  produces a real caption + basic image stats. Free, no key, CPU-friendly.
- Reasoning/recipe/QA: deterministic rule engine using a small local food
  knowledge table. Not an LLM (none authorized yet) — but fully functional,
  transparent, and honestly labelled as heuristic in the output
  (`confidence` and `method` fields).
- Cloud provider classes exist as documented stubs
  (`app/providers/cloud_vision.py`, `app/providers/cloud_reasoning.py`) —
  wired to the same interface, inert until an API key is supplied via env var.
  Enabling them is REQUIRES_USER_APPROVAL (new paid API).

## Feedback loop
`POST /feedback` appends to `data/feedback.jsonl` (dish id, rating, notes).
Not yet used to retrain/adjust anything — groundwork for M2+.
