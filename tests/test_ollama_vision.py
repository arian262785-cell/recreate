"""Tests for the Ollama-backed local vision provider (moondream).

Mocks the Ollama HTTP calls so tests run fast/offline/deterministic.
A live end-to-end smoke test against a real running Ollama server is done
manually (see README) since it needs the model pulled and takes longer.
"""
from __future__ import annotations

from unittest.mock import patch

from app.providers.ollama_vision import OllamaVisionProvider
from app.schemas import VisionObservation


SAMPLE_IMAGE = "samples/real_pizza_margherita.jpg"


@patch("app.providers.ollama_vision._ask_image")
@patch("app.providers.ollama_vision._is_available", return_value=True)
def test_analyze_builds_observation_from_llm_answers(mock_avail, mock_ask):
    # caption, ingredients, cooking-state -- three sequential calls
    mock_ask.side_effect = [
        "A margherita pizza with melted mozzarella, tomato sauce and basil.",
        "dough, tomato sauce, mozzarella, basil",
        "baked",
    ]
    provider = OllamaVisionProvider()
    obs = provider.analyze(SAMPLE_IMAGE)
    assert isinstance(obs, VisionObservation)
    assert obs.provider == "ollama-moondream"
    assert "mozzarella" in obs.visible_ingredients
    assert "baked" in obs.cooking_state
    assert obs.image_width and obs.image_height


@patch("app.providers.ollama_vision._is_available", return_value=False)
def test_falls_back_to_blip_when_unavailable(_mock_avail):
    provider = OllamaVisionProvider()
    obs = provider.analyze(SAMPLE_IMAGE)
    assert isinstance(obs, VisionObservation)
    assert obs.provider == "local-blip-base"


@patch("app.providers.ollama_vision._ask_image", side_effect=RuntimeError("boom"))
@patch("app.providers.ollama_vision._is_available", return_value=True)
def test_falls_back_on_error(_mock_avail, _mock_ask):
    provider = OllamaVisionProvider()
    obs = provider.analyze(SAMPLE_IMAGE)
    assert isinstance(obs, VisionObservation)
    assert obs.provider == "local-blip-base"
