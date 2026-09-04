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

- Vision — two local, free options, no account, nothing sent over the network:
  - **BLIP-base (default)**: Salesforce/blip-image-captioning-base, produces
    a real caption + basic image stats. Free, no key, CPU-friendly, caption
    only (no direct Q&A about the image).
  - **Ollama moondream (optional, better structure)**: a real local
    vision-language model (~1.7GB) that can answer targeted questions about
    the photo (what ingredients, how cooked), giving noticeably more
    structured/accurate observations than caption-parsing alone. Free, no
    API key, fully offline once pulled. Falls back to BLIP automatically if
    Ollama isn't running or the model isn't pulled.
- Reasoning/recipe/QA — two local, free options, no account, nothing sent
  over the network:
  - **Rule engine (default)**: deterministic, using a small local food
    knowledge table. Fast, transparent, honestly labelled as heuristic.
  - **Ollama local LLM (optional, better quality)**: a real small local
    language model (default `qwen2.5:3b-instruct`, ~2GB) does the
    reasoning/recipe/critique/revision steps via a local Ollama server.
    Free, no API key, no account, fully offline once the model is pulled.
    Automatically falls back to the rule engine if Ollama isn't running
    or the model isn't pulled, so the pipeline never hard-fails.

    Setup:
    ```bash
    brew install ollama
    brew services start ollama          # runs the local server on :11434
    ollama pull qwen2.5:3b-instruct     # ~2GB, one-time download (reasoning)
    ollama pull moondream               # ~1.7GB, one-time download (vision)
    RECREATE_VISION_PROVIDER=ollama RECREATE_LLM_PROVIDER=ollama \
      uv run uvicorn app.main:app --reload --port 8008
    # or for the CLI:
    RECREATE_VISION_PROVIDER=ollama RECREATE_LLM_PROVIDER=ollama \
      uv run python scripts/analyze_image.py samples/real_pizza_margherita.jpg
    ```
    Note: the full local-LLM pipeline takes ~30-60s per image on an 8GB M1
    (fine for background/batch use, not yet real-time UI-responsive).
- Cloud provider classes exist as documented stubs
  (`app/providers/cloud_vision.py`, `app/providers/cloud_reasoning.py`) —
  wired to the same interface, inert until an API key is supplied via env var.
  Enabling them is REQUIRES_USER_APPROVAL (new paid API).

## Web UI (M4 start, 2026-09-04)
A minimal browser frontend now ships at `app/static/index.html`, served by
the same FastAPI app at `/` (drag-and-drop upload, renders the recipe card
with ingredients/steps/QA report, 1-5 star feedback wired to `/feedback`).
No new dependency, no build step, no account. Verified end-to-end with the
server running (`uv run uvicorn app.main:app --port 8008`):
`/` and `/static/index.html` return HTTP 200, a real `/analyze` call against
`samples/real_pizza_margherita.jpg` returns a full recipe in ~11s, and
`/feedback` writes a real entry to `data/feedback.jsonl`. Full test suite
still 20/20 passing after the change.

This is the first concrete step toward M4 (mobile/web client) — a real,
usable local web app now exists, not just a curl-only backend.

## Feedback loop
`POST /feedback` appends to `data/feedback.jsonl` (dish id, rating, notes).
Not yet used to retrain/adjust anything — groundwork for M2+.

## M3 progress (2026-09-01)
- Fixed a real bug found via an actual Ollama pipeline run: `pipeline_trace`
  on the final recipe was hardcoded to `"local-blip-base"` / `"local-rule-engine"`
  regardless of which vision/reasoning providers actually ran. It now
  reports the true provider names end-to-end (verified against a live
  `RECREATE_VISION_PROVIDER=ollama RECREATE_LLM_PROVIDER=ollama` run).
- Added a per-dish `quantities` table to `food_knowledge.py` (all 17 dishes)
  plus a generic fallback for staple seasonings, wired into the rule-based
  reasoning provider (`quantity_for`). Ingredients inferred from the dish
  knowledge table (e.g. mozzarella for pizza) now carry a real, honest
  quantity estimate instead of a bare name — this is exactly the gap the
  local Ollama LLM's own QA critic flagged as a high-severity issue before
  the fix. Ingredients extracted straight from a vision caption word (e.g.
  "tomatoes") are intentionally left with `quantity=None` when truly
  unknown, rather than guessed.
- Added regression tests (`tests/test_local_reasoning.py`) covering both
  fixes. Full suite: 19/19 passing.
