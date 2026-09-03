"""Deterministic rule-based reasoning provider. No LLM, no API key.

Honest about being heuristic: every generated field is derived from
`food_knowledge.py` lookups + simple string logic, and confidence/
uncertainty fields are populated so the UI can show the user this is a
best-effort reconstruction, not verified ground truth.

Swap for `CloudReasoningProvider` (OpenAI/Anthropic) once a key is
authorized -- same interface, much better inference quality.
"""
from __future__ import annotations

from app.providers.food_knowledge import lookup, quantity_for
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


class LocalRuleReasoningProvider:
    name = "local-rule-engine"

    def infer_ingredients(self, obs: VisionObservation) -> list[Ingredient]:
        dish_key, hint = lookup(obs.caption)

        ingredients: list[Ingredient] = []

        for name in obs.visible_ingredients[:8]:
            ingredients.append(
                Ingredient(
                    name=name,
                    quantity=quantity_for(name, hint),
                    confidence=Confidence.LOW,
                    provenance=Provenance.VISIBLE,
                    notes="extracted from vision caption text",
                )
            )

        # A real dish match gives us genuine dish-specific knowledge; the
        # DEFAULT_HINT fallback is a generic guess (salt/pepper/olive oil)
        # with no dish-specific signal behind it, so it must not be
        # presented with the same confidence as an actual match.
        companion_confidence = (
            Confidence.LOW if dish_key == "unidentified dish" else Confidence.MEDIUM
        )
        companion_notes = (
            "generic fallback -- dish not recognized from the caption"
            if dish_key == "unidentified dish"
            else f"typical component of {dish_key}"
        )
        for name in hint["companions"]:
            if not any(name.split()[0] in i.name for i in ingredients):
                ingredients.append(
                    Ingredient(
                        name=name,
                        quantity=quantity_for(name, hint),
                        confidence=companion_confidence,
                        provenance=Provenance.INFERRED,
                        notes=companion_notes,
                    )
                )

        for sauce in obs.visible_sauces:
            ingredients.append(
                Ingredient(
                    name=sauce,
                    quantity=quantity_for(sauce, hint),
                    confidence=Confidence.LOW,
                    provenance=Provenance.VISIBLE,
                )
            )

        return ingredients

    def reason_technique(
        self, obs: VisionObservation, ingredients: list[Ingredient]
    ) -> CulinaryReasoning:
        _, hint = lookup(obs.caption)
        techniques = list(hint["techniques"])
        for state in obs.cooking_state:
            if state != "unknown" and state not in techniques:
                techniques.append(state)

        return CulinaryReasoning(
            likely_techniques=techniques,
            cooking_order=[
                "prep and portion ingredients",
                "apply primary cooking technique",
                "season to taste",
                "plate and garnish",
            ],
            seasoning_notes=["salt and pepper to taste (not directly verifiable from image)"],
            texture_targets=obs.cooking_state if obs.cooking_state != ["unknown"] else [],
        )

    def reconstruct_recipe(
        self,
        obs: VisionObservation,
        ingredients: list[Ingredient],
        reasoning: CulinaryReasoning,
    ) -> RecipeDraft:
        dish_key, hint = lookup(obs.caption)
        dish_name = dish_key if dish_key != "unidentified dish" else obs.caption.title()

        steps = []
        steps.append("Prepare and measure all listed ingredients.")
        for tech in reasoning.likely_techniques:
            steps.append(f"Apply {tech} as the primary cooking step.")
        steps.append("Season to taste based on the seasoning notes.")
        steps.append("Plate, matching the observed garnish and presentation style.")

        uncertainties = [
            "Exact quantities are estimates -- no scale reference in the photo.",
            "Some ingredients may be visually hidden (inside sauces, under garnish, etc.).",
        ]
        if obs.vision_confidence == Confidence.LOW:
            uncertainties.append(
                "Vision analysis had low confidence in identifying the dish precisely."
            )

        return RecipeDraft(
            dish_name=dish_name,
            dish_description=obs.caption,
            servings=2,
            ingredients=ingredients,
            equipment=hint["equipment"],
            preparation_steps=steps,
            cooking_temperature=hint["temperature"],
            cooking_time=hint["time"],
            difficulty="medium" if len(ingredients) > 5 else "easy",
            uncertainties=uncertainties,
            possible_variations=[
                "Swap protein/base ingredient for a comparable alternative.",
                "Adjust seasoning intensity to preference.",
            ],
        )

    def critique(self, draft: RecipeDraft) -> QAReport:
        issues: list[QAIssue] = []

        if not draft.ingredients:
            issues.append(
                QAIssue(field="ingredients", problem="no ingredients identified", severity=Confidence.HIGH)
            )
        if not draft.preparation_steps:
            issues.append(
                QAIssue(field="preparation_steps", problem="no steps generated", severity=Confidence.HIGH)
            )
        if draft.cooking_temperature is None and draft.cooking_time is None:
            issues.append(
                QAIssue(
                    field="cooking_temperature/cooking_time",
                    problem="no temperature or time could be inferred",
                    severity=Confidence.LOW,
                    suggestion="Mark as stovetop/no-bake or request user clarification.",
                )
            )
        low_conf_count = sum(1 for i in draft.ingredients if i.confidence == Confidence.LOW)
        if draft.ingredients and low_conf_count / len(draft.ingredients) > 0.6:
            issues.append(
                QAIssue(
                    field="ingredients",
                    problem="majority of ingredients are low-confidence",
                    severity=Confidence.MEDIUM,
                    suggestion="Surface confidence levels prominently to the user.",
                )
            )

        passed = not any(i.severity == Confidence.HIGH for i in issues)
        return QAReport(passed=passed, issues=issues)

    def revise(
        self, draft: RecipeDraft, qa: QAReport, vision_provider: str = "unknown-vision"
    ) -> RecipeFinal:
        data = draft.model_dump()
        data["_vision_provider"] = vision_provider

        for issue in qa.issues:
            if issue.field == "cooking_temperature/cooking_time" and issue.suggestion:
                if data["cooking_temperature"] is None and data["cooking_time"] is None:
                    data["cooking_time"] = "not applicable / no-cook or unclear from image"

        conf_values = [i["confidence"] for i in data["ingredients"]] or ["medium"]
        high = conf_values.count("high")
        med = conf_values.count("medium")
        low = conf_values.count("low")
        if low >= med + high:
            overall = Confidence.LOW
        elif med >= high:
            overall = Confidence.MEDIUM
        else:
            overall = Confidence.HIGH

        return RecipeFinal(
            **{k: v for k, v in data.items() if k != "_vision_provider"},
            overall_confidence=overall,
            qa_report=qa,
            pipeline_trace=[
                f"{data.get('_vision_provider', 'unknown-vision')} (vision)",
                f"{self.name} (ingredients, reasoning, recipe, QA, revision)",
            ],
        )
