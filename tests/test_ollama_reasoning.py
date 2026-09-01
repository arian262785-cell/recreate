"""Tests for the Ollama-backed local LLM reasoning provider.

These tests mock the Ollama HTTP call so they run fast, offline, and
deterministically in CI -- no dependency on a running `ollama serve` or a
pulled model. A separate manual smoke test (see README) covers the real
end-to-end path against a live Ollama server.
"""
from __future__ import annotations

from unittest.mock import patch

from app.providers.ollama_reasoning import OllamaReasoningProvider
from app.schemas import Confidence, Provenance, VisionObservation


def _obs() -> VisionObservation:
    return VisionObservation(
        caption="a plate of pizza with melted cheese",
        probable_dish="pizza",
        visible_ingredients=["pizza", "cheese", "plate"],
        visible_sauces=["sauce"],
        garnishes=[],
        cooking_state=["baked"],
        dominant_colors=["red", "yellow"],
        portion_estimate="unknown",
        vision_confidence=Confidence.MEDIUM,
        provider="local-blip-base",
    )


@patch("app.providers.ollama_reasoning.is_available", return_value=True)
@patch("app.providers.ollama_reasoning.chat_json")
def test_infer_ingredients_parses_llm_json(mock_chat, _mock_avail):
    mock_chat.return_value = {
        "ingredients": [
            {"name": "mozzarella", "confidence": "high", "provenance": "visible", "notes": "melted on top"},
            {"name": "basil", "confidence": "low", "provenance": "inferred", "notes": "common garnish"},
        ]
    }
    provider = OllamaReasoningProvider()
    result = provider.infer_ingredients(_obs())
    assert len(result) == 2
    assert result[0].name == "mozzarella"
    assert result[0].confidence == Confidence.HIGH
    assert result[1].provenance == Provenance.INFERRED


@patch("app.providers.ollama_reasoning.is_available", return_value=False)
def test_falls_back_when_ollama_unavailable(_mock_avail):
    provider = OllamaReasoningProvider()
    result = provider.infer_ingredients(_obs())
    # falls back to rule engine -- still returns a usable list, no crash
    assert isinstance(result, list)
    assert len(result) > 0


@patch("app.providers.ollama_reasoning.is_available", return_value=True)
@patch("app.providers.ollama_reasoning.chat_json", side_effect=ValueError("bad json"))
def test_falls_back_on_malformed_llm_output(mock_chat, _mock_avail):
    provider = OllamaReasoningProvider()
    result = provider.infer_ingredients(_obs())
    assert isinstance(result, list)
    assert len(result) > 0


@patch("app.providers.ollama_reasoning.is_available", return_value=True)
@patch("app.providers.ollama_reasoning.chat_json")
def test_full_pipeline_stages_with_llm(mock_chat, _mock_avail):
    obs = _obs()
    provider = OllamaReasoningProvider()

    mock_chat.return_value = {"ingredients": [{"name": "dough", "confidence": "high", "provenance": "visible"}]}
    ingredients = provider.infer_ingredients(obs)

    mock_chat.return_value = {
        "likely_techniques": ["baking"],
        "cooking_order": ["prep dough", "add toppings", "bake"],
        "seasoning_notes": ["salt in dough"],
        "texture_targets": ["crispy crust"],
    }
    reasoning = provider.reason_technique(obs, ingredients)
    assert reasoning.likely_techniques == ["baking"]

    mock_chat.return_value = {
        "dish_name": "Margherita Pizza",
        "dish_description": "classic pizza",
        "servings": 2,
        "equipment": ["oven"],
        "preparation_steps": ["make dough", "top", "bake"],
        "cooking_temperature": "250C",
        "cooking_time": "12 min",
        "difficulty": "medium",
        "uncertainties": ["exact cheese blend unknown"],
        "possible_variations": ["add pepperoni"],
    }
    draft = provider.reconstruct_recipe(obs, ingredients, reasoning)
    assert draft.dish_name == "Margherita Pizza"

    mock_chat.return_value = {"passed": True, "issues": [], "notes": "looks fine"}
    qa = provider.critique(draft)
    assert qa.passed is True

    mock_chat.return_value = {"overall_confidence": "medium"}
    final = provider.revise(draft, qa)
    assert final.dish_name == "Margherita Pizza"
    assert final.overall_confidence == Confidence.MEDIUM
    assert "ollama-local-llm" in final.pipeline_trace[0]
