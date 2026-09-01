"""Provider interfaces. Every pipeline stage is swappable behind these.

Concrete implementations live alongside this file (local_*.py = free/local,
cloud_*.py = paid API, inert stubs until a key is authorized).
"""
from __future__ import annotations

from typing import Protocol

from app.schemas import (
    CulinaryReasoning,
    Ingredient,
    QAReport,
    RecipeDraft,
    RecipeFinal,
    VisionObservation,
)


class VisionProvider(Protocol):
    name: str

    def analyze(self, image_path: str) -> VisionObservation: ...


class ReasoningProvider(Protocol):
    name: str

    def infer_ingredients(self, obs: VisionObservation) -> list[Ingredient]: ...

    def reason_technique(
        self, obs: VisionObservation, ingredients: list[Ingredient]
    ) -> CulinaryReasoning: ...

    def reconstruct_recipe(
        self,
        obs: VisionObservation,
        ingredients: list[Ingredient],
        reasoning: CulinaryReasoning,
    ) -> RecipeDraft: ...

    def critique(self, draft: RecipeDraft) -> QAReport: ...

    def revise(
        self, draft: RecipeDraft, qa: QAReport, vision_provider: str = "unknown-vision"
    ) -> RecipeFinal: ...
