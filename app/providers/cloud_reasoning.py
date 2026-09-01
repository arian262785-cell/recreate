"""Cloud LLM reasoning provider stub. INERT until an API key is supplied.

Same rationale as cloud_vision.py: wired to the ReasoningProvider
interface so swapping in GPT-4o-mini/Claude for reasoning + recipe +
QA-critic is a one-line config change once Arian authorizes a key.
"""
from __future__ import annotations

import os

from app.schemas import CulinaryReasoning, Ingredient, QAReport, RecipeDraft, RecipeFinal, VisionObservation


class CloudReasoningNotConfigured(RuntimeError):
    pass


class CloudReasoningProvider:
    name = "cloud-reasoning (not configured)"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("RECREATE_LLM_API_KEY")

    def _require_key(self):
        if not self.api_key:
            raise CloudReasoningNotConfigured(
                "No LLM API key configured. This is a stub -- set "
                "RECREATE_LLM_API_KEY (REQUIRES_USER_APPROVAL from Arian) "
                "to enable cloud reasoning, or use LocalRuleReasoningProvider."
            )

    def infer_ingredients(self, obs: VisionObservation) -> list[Ingredient]:
        self._require_key()
        raise NotImplementedError

    def reason_technique(self, obs: VisionObservation, ingredients: list[Ingredient]) -> CulinaryReasoning:
        self._require_key()
        raise NotImplementedError

    def reconstruct_recipe(self, obs, ingredients, reasoning) -> RecipeDraft:
        self._require_key()
        raise NotImplementedError

    def critique(self, draft: RecipeDraft) -> QAReport:
        self._require_key()
        raise NotImplementedError

    def revise(
        self, draft: RecipeDraft, qa: QAReport, vision_provider: str = "unknown-vision"
    ) -> RecipeFinal:
        self._require_key()
        raise NotImplementedError
