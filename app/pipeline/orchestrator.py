"""Orchestrator: wires the pipeline stages together in order.

IMAGE -> vision -> ingredients -> technique reasoning -> recipe draft
-> QA critique -> revision -> RecipeFinal
"""
from __future__ import annotations

from app.config import get_reasoning_provider, get_vision_provider
from app.schemas import RecipeFinal


def run_pipeline(image_path: str) -> RecipeFinal:
    vision = get_vision_provider()
    reasoning = get_reasoning_provider()

    observation = vision.analyze(image_path)
    ingredients = reasoning.infer_ingredients(observation)
    technique = reasoning.reason_technique(observation, ingredients)
    draft = reasoning.reconstruct_recipe(observation, ingredients, technique)
    qa = reasoning.critique(draft)
    final = reasoning.revise(draft, qa, vision_provider=observation.provider)

    return final
