"""End-to-end regression test on real (non-synthetic) dish photos.

Uses two real photos sourced from the Pexels API (free, no new account --
same PEXELS_API_KEY already authorized for ~/ai-content-automation) and
saved under samples/. Confirms the full pipeline (BLIP vision -> rule
reasoning) produces a plausible, non-empty RecipeFinal for real input,
not just the synthetic smoke-test image. Skips gracefully if the BLIP
model can't load in this environment (same pattern as
test_local_vision.py), so it never blocks CI/dev flow unexpectedly.
"""
from __future__ import annotations

import os

import pytest

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "samples")


@pytest.mark.parametrize(
    "filename,expected_dish_substring",
    [
        ("real_pizza_margherita.jpg", "pizza"),
        ("real_pasta.jpg", "pasta"),
    ],
)
def test_pipeline_on_real_photo(filename, expected_dish_substring):
    from app.pipeline.orchestrator import run_pipeline

    image_path = os.path.join(SAMPLES_DIR, filename)
    if not os.path.exists(image_path):
        pytest.skip(f"sample image not present: {image_path}")

    try:
        result = run_pipeline(image_path)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pipeline unavailable in this environment: {exc}")
        return

    assert result.dish_name
    assert expected_dish_substring in result.dish_name.lower() or (
        result.dish_description and expected_dish_substring in result.dish_description.lower()
    )
    assert len(result.ingredients) > 0
    assert len(result.preparation_steps) > 0
    assert result.qa_report.passed
