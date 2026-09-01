"""Local LLM reasoning provider backed by Ollama (free, local, no API key).

Uses a small instruction-tuned model (default: qwen2.5:3b-instruct, ~2GB,
fits comfortably in 8GB RAM) to do real language-model reasoning for
ingredient inference, technique reasoning, recipe drafting, QA critique
and revision -- a genuine quality upgrade over the pure rule engine, still
zero cost and fully local (nothing leaves the machine, no account).

Falls back to LocalRuleReasoningProvider automatically if Ollama isn't
running or the model isn't pulled yet, so the pipeline never hard-fails.
"""
from __future__ import annotations

import json
import logging

from app.providers.local_reasoning import LocalRuleReasoningProvider
from app.providers.ollama_client import OllamaNotAvailable, chat_json, is_available
from app.schemas import (
    Confidence,
    CulinaryReasoning,
    Ingredient,
    Provenance,
    QAIssue,
    QAReport,
    RecipeDraft,
    RecipeFinal,
    VisionObservation,
)

logger = logging.getLogger("recreate.ollama_reasoning")

_SYSTEM = (
    "You are a precise culinary reasoning engine. You always respond with "
    "a single valid JSON object matching exactly the fields requested, no "
    "prose, no markdown fences. Be concrete and concise. If uncertain, say "
    "so inside the JSON fields rather than inventing false certainty."
)

_VALID_CONFIDENCE = {"high", "medium", "low"}
_VALID_PROVENANCE = {"visible", "inferred"}


def _safe_confidence(value, default=Confidence.MEDIUM) -> Confidence:
    v = str(value).strip().lower() if value else ""
    return Confidence(v) if v in _VALID_CONFIDENCE else default


def _safe_provenance(value, default=Provenance.INFERRED) -> Provenance:
    v = str(value).strip().lower() if value else ""
    return Provenance(v) if v in _VALID_PROVENANCE else default


def _as_list(value) -> list:
    """Small local LLMs sometimes return a string instead of a list for
    list-typed fields. Coerce gracefully instead of raising."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        # split on common separators as a best-effort recovery
        parts = [p.strip() for p in value.replace(";", ",").split(",")]
        return [p for p in parts if p]
    return [str(value)]


class OllamaReasoningProvider:
    name = "ollama-local-llm"

    def __init__(self, model: str | None = None):
        self.model = model
        self._fallback = LocalRuleReasoningProvider()
        self._available = is_available(model)
        if not self._available:
            logger.warning(
                "Ollama not available (server down or model not pulled) -- "
                "falling back to LocalRuleReasoningProvider for this run."
            )

    # -- helpers -----------------------------------------------------
    def _ask(self, user_prompt: str) -> dict:
        return chat_json(_SYSTEM, user_prompt, model=self.model)

    # -- ReasoningProvider interface ---------------------------------
    def infer_ingredients(self, obs: VisionObservation) -> list[Ingredient]:
        if not self._available:
            return self._fallback.infer_ingredients(obs)
        try:
            prompt = (
                "Given this vision observation of a food photo (JSON), list the "
                "likely ingredients. Respond with JSON: "
                '{"ingredients": [{"name": str, "confidence": "high"|"medium"|"low", '
                '"provenance": "visible"|"inferred", "notes": str}]}\n\n'
                f"Observation: {obs.model_dump_json()}"
            )
            data = self._ask(prompt)
            out = []
            for item in data.get("ingredients", [])[:15]:
                out.append(
                    Ingredient(
                        name=str(item.get("name", "")).strip() or "unknown",
                        confidence=_safe_confidence(item.get("confidence")),
                        provenance=_safe_provenance(item.get("provenance")),
                        notes=item.get("notes"),
                    )
                )
            return out or self._fallback.infer_ingredients(obs)
        except (OllamaNotAvailable, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ollama infer_ingredients failed, falling back: %s", exc)
            return self._fallback.infer_ingredients(obs)

    def reason_technique(
        self, obs: VisionObservation, ingredients: list[Ingredient]
    ) -> CulinaryReasoning:
        if not self._available:
            return self._fallback.reason_technique(obs, ingredients)
        try:
            prompt = (
                "Given this vision observation and ingredient list (JSON), infer "
                "cooking technique and order. Respond with JSON: "
                '{"likely_techniques": [str], "cooking_order": [str], '
                '"seasoning_notes": [str], "texture_targets": [str]}\n\n'
                f"Observation: {obs.model_dump_json()}\n"
                f"Ingredients: {json.dumps([i.model_dump() for i in ingredients])}"
            )
            data = self._ask(prompt)
            return CulinaryReasoning(
                likely_techniques=_as_list(data.get("likely_techniques")),
                cooking_order=_as_list(data.get("cooking_order")),
                seasoning_notes=_as_list(data.get("seasoning_notes")),
                texture_targets=_as_list(data.get("texture_targets")),
            )
        except (OllamaNotAvailable, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ollama reason_technique failed, falling back: %s", exc)
            return self._fallback.reason_technique(obs, ingredients)

    def reconstruct_recipe(
        self,
        obs: VisionObservation,
        ingredients: list[Ingredient],
        reasoning: CulinaryReasoning,
    ) -> RecipeDraft:
        if not self._available:
            return self._fallback.reconstruct_recipe(obs, ingredients, reasoning)
        try:
            prompt = (
                "Write a plausible recipe reconstructed from this dish photo "
                "analysis (JSON). Respond with JSON matching exactly: "
                '{"dish_name": str, "dish_description": str, "servings": int, '
                '"equipment": [str], "preparation_steps": [str], '
                '"cooking_temperature": str|null, "cooking_time": str|null, '
                '"difficulty": "easy"|"medium"|"hard", "uncertainties": [str], '
                '"possible_variations": [str]}\n\n'
                f"Observation: {obs.model_dump_json()}\n"
                f"Ingredients: {json.dumps([i.model_dump() for i in ingredients])}\n"
                f"Reasoning: {reasoning.model_dump_json()}"
            )
            data = self._ask(prompt)
            return RecipeDraft(
                dish_name=data.get("dish_name") or obs.caption.title(),
                dish_description=data.get("dish_description") or obs.caption,
                servings=int(data.get("servings") or 2),
                ingredients=ingredients,
                equipment=_as_list(data.get("equipment")),
                preparation_steps=_as_list(data.get("preparation_steps")),
                cooking_temperature=data.get("cooking_temperature"),
                cooking_time=data.get("cooking_time"),
                difficulty=data.get("difficulty", "medium"),
                uncertainties=_as_list(data.get("uncertainties")),
                possible_variations=_as_list(data.get("possible_variations")),
            )
        except (OllamaNotAvailable, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ollama reconstruct_recipe failed, falling back: %s", exc)
            return self._fallback.reconstruct_recipe(obs, ingredients, reasoning)

    def critique(self, draft: RecipeDraft) -> QAReport:
        if not self._available:
            return self._fallback.critique(draft)
        try:
            prompt = (
                "Critique this recipe draft (JSON) for internal consistency, "
                "missing info, and plausibility. Respond with JSON: "
                '{"passed": bool, "issues": [{"field": str, "problem": str, '
                '"severity": "high"|"medium"|"low", "suggestion": str|null}], '
                '"notes": str|null}\n\n'
                f"Draft: {draft.model_dump_json()}"
            )
            data = self._ask(prompt)
            issues = [
                QAIssue(
                    field=i.get("field", "general"),
                    problem=i.get("problem", ""),
                    severity=_safe_confidence(i.get("severity")),
                    suggestion=i.get("suggestion"),
                )
                for i in data.get("issues", [])
            ]
            passed = bool(data.get("passed", not any(i.severity == Confidence.HIGH for i in issues)))
            return QAReport(passed=passed, issues=issues, notes=data.get("notes"))
        except (OllamaNotAvailable, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ollama critique failed, falling back: %s", exc)
            return self._fallback.critique(draft)

    def revise(
        self, draft: RecipeDraft, qa: QAReport, vision_provider: str = "unknown-vision"
    ) -> RecipeFinal:
        if not self._available:
            return self._fallback.revise(draft, qa, vision_provider)
        try:
            prompt = (
                "Revise this recipe draft (JSON) to address the QA issues found "
                "(JSON). Respond with JSON matching the RecipeDraft fields plus "
                '"overall_confidence": "high"|"medium"|"low". Keep ingredients '
                "list unchanged (omit it from your response).\n\n"
                f"Draft: {draft.model_dump_json()}\n"
                f"QA: {qa.model_dump_json()}"
            )
            data = self._ask(prompt)
            merged = draft.model_dump()
            for key in (
                "dish_name", "dish_description", "servings", "equipment",
                "preparation_steps", "cooking_temperature", "cooking_time",
                "difficulty", "uncertainties", "possible_variations",
            ):
                if key in data and data[key] not in (None, [], ""):
                    value = data[key]
                    if key in ("equipment", "preparation_steps", "uncertainties", "possible_variations"):
                        value = _as_list(value)
                    merged[key] = value
            overall = _safe_confidence(data.get("overall_confidence"))
            return RecipeFinal(
                **merged,
                overall_confidence=overall,
                qa_report=qa,
                pipeline_trace=[
                    f"{vision_provider} (vision)",
                    f"{self.name} (reasoning, recipe, QA, revision)",
                ],
            )
        except (OllamaNotAvailable, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ollama revise failed, falling back: %s", exc)
            return self._fallback.revise(draft, qa, vision_provider)
