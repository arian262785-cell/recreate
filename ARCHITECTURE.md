# RECREATE — Architecture v0.1 (POC)

## Vision
Photo of a dish -> structured, plausible, revised recipe. Modular pipeline,
no single "describe this food" LLM call. Every stage is a swappable Provider
behind a small interface so components upgrade independently.

## Environment inspected (2026-08-30)
- Mac mini / MacBook, Apple M1, 8 GB RAM, ~34 GB free disk (arm64, macOS 27).
  -> RAM is the binding constraint. Large local VLMs (LLaVA-13B etc.) are not
     realistic here. Small local vision models (BLIP-base, ~1GB) run fine.
- Python 3.9.6 (system) + uv installed with 3.10/3.11 toolchains available.
  -> Project uses uv-managed Python 3.11 venv, isolated from system Python
     and from other Hermes/Codex projects.
- Node v26.8.1, npm 11.19, Docker 29.6.2, git 2.54, Homebrew present.
- No Ollama installed. No existing torch/transformers/opencv in system pip.
- No existing "recreate"-like project. mcp-servers/ has unrelated agent-reach
  and graphiti tooling (not reused here; different domain).
- No API keys available/authorized for this project (OPERATING_RULES.md:
  no new paid API/service without Arian). This shapes provider choice below.

## Pipeline stages (as in the brief)
IMAGE -> VISION ANALYSIS -> INGREDIENT INFERENCE -> CULINARY REASONING
-> RECIPE RECONSTRUCTION -> QA/CRITIC -> REVISION -> STRUCTURED OUTPUT -> FEEDBACK

Each stage is a Python class implementing a narrow `Provider` protocol
(see app/providers/base.py) so it can be swapped without touching the
orchestrator or the schema.

## Provider decision matrix (quality / cost / latency / local / privacy / license / scale / maintenance)

### Vision analysis (image -> structured observations)
| Option | Quality | Cost | Latency | Local | Privacy | License | Scale | Maintenance |
|---|---|---|---|---|---|---|---|---|
| Claude/GPT-4o vision (API) | High | ~$0.005-0.02/img | 1-3s | No | Sends image out | Commercial OK | Easy | Low |
| BLIP-base (local, HF) | Low-Med (captioning only, no structured JSON) | Free | 1-4s CPU | Yes | Full | Apache-2.0/BSD, commercial OK | Limited by RAM/CPU | Medium |
| LLaVA/Qwen2-VL local (7B+) | Med-High | Free | Too slow / OOM on 8GB | Yes | Full | Varies | Not viable on this HW | High |
| Rule-based only (no ML) | Very low | Free | Instant | Yes | Full | N/A | Trivial | Low |

Decision: **BLIP-base runs now (local, free, real image understanding) to
produce a genuine caption + basic visual features (dominant colors, coarse
composition), feeding a rule/template-based structuring layer.** This is
deliberately modest — it is a real, working, zero-cost baseline, not a mock.
A `CloudVisionProvider` stub is wired into the same interface so that when
Arian authorizes an API key (OpenAI or Anthropic vision, cheap per image),
quality upgrades by swapping one config value — no architecture change.

### Culinary reasoning / recipe reconstruction / QA-critic (text reasoning)
| Option | Quality | Cost | Latency | Local | Notes |
|---|---|---|---|---|---|
| Claude/GPT-4/GPT-4o-mini (API) | High | Cheap (mini) | 1-3s | No | Best fit once a key is authorized |
| Local 7-8B LLM (Ollama/llama.cpp) | Medium | Free | Slow on 8GB, likely to swap/OOM | Yes | Not installed; would need ~5-6GB just for a quantized 7B model, leaving little headroom |
| Template/rule-based reasoning (POC) | Low-Med, deterministic, transparent | Free | Instant | Yes | What ships now |

Decision: ship a **deterministic rule/template reasoning engine** now
(ingredient/technique heuristics keyed off the BLIP caption + a small local
food-knowledge table), behind the same Provider interface as an
`LLMReasoningProvider` stub. This gives an honestly-labelled, fully working
end-to-end pipeline today with zero cost and zero new accounts, and a single
config switch (`RECREATE_LLM_PROVIDER=openai|anthropic`) to upgrade quality
the moment Arian authorizes a key — flagged as REQUIRES_USER_APPROVAL.

## Data flow / schema
See app/schemas.py — Pydantic models for VisionObservation, Ingredient,
RecipeDraft, QAReport, RecipeFinal. JSON in/out at every stage boundary
(no uncontrolled prose crossing a stage boundary).

## Interfaces (app/providers/base.py)
```
class VisionProvider(Protocol):
    def analyze(self, image_path: str) -> VisionObservation: ...

class ReasoningProvider(Protocol):
    def infer_ingredients(self, obs: VisionObservation) -> list[Ingredient]: ...
    def reconstruct_recipe(self, obs, ingredients) -> RecipeDraft: ...
    def critique(self, draft: RecipeDraft) -> QAReport: ...
    def revise(self, draft: RecipeDraft, qa: QAReport) -> RecipeFinal: ...
```

## Service layer
FastAPI app (app/main.py): `POST /analyze` (multipart image upload) ->
runs orchestrator.run_pipeline() -> returns RecipeFinal JSON.
`GET /health`. No DB required for POC; feedback capture writes to a local
JSONL file (data/feedback.jsonl) — trivial to swap for Postgres later.

## Why not build the mobile app / production system yet
Per project instructions: POC first. This scaffold is structured so the
FastAPI service can back a future iOS/Android/web client unchanged
(clean REST boundary, stateless requests, JSON schema already versioned).

## What requires Arian before it can go further (REQUIRES_USER_APPROVAL)
1. Any paid vision/LLM API key (OpenAI or Anthropic) to upgrade vision +
   reasoning quality beyond the local baseline.
2. Any hosting/deployment decision (this stays local-only for now).
3. Any account creation (App Store / Play Store) for future mobile release.

## Next milestones (not yet built)
- M1 (this session): local BLIP + rule engine, FastAPI service, CLI test
  harness, working end-to-end run on a real sample image, feedback logging.
- M2: swap in cloud vision+LLM once key is authorized; compare quality/cost.
- M3: structured confidence calibration, ingredient DB, unit conversion.
- M4: mobile/web client.
