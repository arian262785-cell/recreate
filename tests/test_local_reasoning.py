"""Tests for the local rule-based reasoning provider (no model download
needed) and schema validity. Vision-model tests are separate/slow (see
test_local_vision.py) since they trigger a BLIP model download.
"""
from __future__ import annotations

from app.providers.local_reasoning import LocalRuleReasoningProvider
from app.schemas import Confidence, VisionObservation


def make_observation(**overrides) -> VisionObservation:
    base = dict(
        caption="a plate of pizza with melted cheese",
        probable_dish="a plate of pizza with melted cheese",
        visible_ingredients=["pizza", "cheese", "plate"],
        visible_sauces=["sauce"],
        garnishes=["basil"],
        cooking_state=["baked"],
        dominant_colors=["red", "yellow"],
        portion_estimate="unknown",
        vision_confidence=Confidence.MEDIUM,
        provider="test-stub",
    )
    base.update(overrides)
    return VisionObservation(**base)


def test_infer_ingredients_returns_visible_and_inferred():
    provider = LocalRuleReasoningProvider()
    obs = make_observation()
    ingredients = provider.infer_ingredients(obs)
    assert len(ingredients) > 0
    provenances = {i.provenance for i in ingredients}
    assert "visible" in provenances or "inferred" in provenances


def test_full_pipeline_runs_local_reasoning():
    provider = LocalRuleReasoningProvider()
    obs = make_observation()
    ingredients = provider.infer_ingredients(obs)
    reasoning = provider.reason_technique(obs, ingredients)
    draft = provider.reconstruct_recipe(obs, ingredients, reasoning)
    qa = provider.critique(draft)
    final = provider.revise(draft, qa)

    assert final.dish_name
    assert final.ingredients
    assert final.preparation_steps
    assert final.qa_report is not None
    assert final.overall_confidence in (Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW)
    assert "local-rule-engine (ingredients, reasoning, recipe, QA, revision)" in final.pipeline_trace


def test_qa_flags_empty_ingredients():
    from app.schemas import RecipeDraft

    provider = LocalRuleReasoningProvider()
    empty_draft = RecipeDraft(
        dish_name="mystery dish",
        dish_description="no data",
        ingredients=[],
        preparation_steps=[],
    )
    qa = provider.critique(empty_draft)
    assert qa.passed is False
    assert any(i.field == "ingredients" for i in qa.issues)


def test_inferred_ingredients_carry_quantities():
    """Regression: dish-specific companion ingredients (e.g. mozzarella for
    pizza) must come with a real, honest quantity/unit estimate, not just
    a bare name -- this is what the QA critic (see ollama pipeline runs)
    correctly flagged as missing before this fix.
    """
    provider = LocalRuleReasoningProvider()
    obs = make_observation()
    ingredients = provider.infer_ingredients(obs)

    inferred = {i.name: i.quantity for i in ingredients if i.provenance == "inferred"}
    assert "mozzarella" in inferred
    assert inferred["mozzarella"] == "150 g"
    assert all(v is not None for v in inferred.values())


def test_companion_ingredients_for_unmatched_dish_are_low_confidence():
    """Calibration: when the caption doesn't match any known dish (fallback
    to DEFAULT_HINT), the resulting 'companion' ingredients are a generic
    guess (salt/pepper/olive oil), not real dish-specific knowledge. They
    must not carry the same MEDIUM confidence as a genuine dish match (e.g.
    mozzarella for a recognized pizza) -- that would overstate how much the
    pipeline actually knows.
    """
    provider = LocalRuleReasoningProvider()
    obs = make_observation(
        caption="a plate of unidentifiable food",
        visible_ingredients=[],
        visible_sauces=[],
    )
    ingredients = provider.infer_ingredients(obs)

    inferred = [i for i in ingredients if i.provenance == "inferred"]
    assert inferred, "expected fallback companion ingredients from DEFAULT_HINT"
    assert all(i.confidence == Confidence.LOW for i in inferred)


def test_revise_records_real_vision_provider_in_trace():
    """Regression: pipeline_trace must reflect whichever vision provider
    actually ran (e.g. ollama-moondream), not a hardcoded 'local-blip-base'
    string regardless of what was configured.
    """
    provider = LocalRuleReasoningProvider()
    obs = make_observation(provider="ollama-moondream")
    ingredients = provider.infer_ingredients(obs)
    reasoning = provider.reason_technique(obs, ingredients)
    draft = provider.reconstruct_recipe(obs, ingredients, reasoning)
    qa = provider.critique(draft)
    final = provider.revise(draft, qa, vision_provider=obs.provider)

    assert final.pipeline_trace[0] == "ollama-moondream (vision)"
