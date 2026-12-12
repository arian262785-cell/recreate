"""Pydantic schemas shared across all pipeline stages.

Every stage boundary passes one of these models as JSON -- no uncontrolled
prose crosses a boundary. Keep these stable; provider implementations may
change freely as long as they still produce/consume these shapes.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Provenance(str, Enum):
    VISIBLE = "visible"
    INFERRED = "inferred"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class VisionObservation(BaseModel):
    """Structured output of the vision analysis stage."""

    caption: str = Field(..., description="Free-text caption from the vision model")
    probable_dish: Optional[str] = None
    visible_ingredients: list[str] = Field(default_factory=list)
    visible_sauces: list[str] = Field(default_factory=list)
    garnishes: list[str] = Field(default_factory=list)
    cooking_state: list[str] = Field(
        default_factory=list, description="e.g. grilled, fried, raw, browned, charred"
    )
    dominant_colors: list[str] = Field(default_factory=list)
    portion_estimate: Optional[str] = None
    plating_style: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    vision_confidence: Confidence = Confidence.MEDIUM
    provider: str = Field(..., description="Which vision provider produced this")


class Ingredient(BaseModel):
    name: str
    quantity: Optional[str] = None
    unit: Optional[str] = None
    confidence: Confidence = Confidence.MEDIUM
    provenance: Provenance = Provenance.INFERRED
    notes: Optional[str] = None


class CulinaryReasoning(BaseModel):
    likely_techniques: list[str] = Field(default_factory=list)
    cooking_order: list[str] = Field(default_factory=list)
    seasoning_notes: list[str] = Field(default_factory=list)
    texture_targets: list[str] = Field(default_factory=list)


class RecipeDraft(BaseModel):
    dish_name: str
    dish_description: str
    servings: int = 2
    ingredients: list[Ingredient] = Field(default_factory=list)
    equipment: list[str] = Field(default_factory=list)
    preparation_steps: list[str] = Field(default_factory=list)
    cooking_temperature: Optional[str] = None
    cooking_time: Optional[str] = None
    difficulty: Optional[str] = None
    uncertainties: list[str] = Field(default_factory=list)
    possible_variations: list[str] = Field(default_factory=list)


class QAIssue(BaseModel):
    field: str
    problem: str
    severity: Confidence = Confidence.MEDIUM
    suggestion: Optional[str] = None


class QAReport(BaseModel):
    passed: bool
    issues: list[QAIssue] = Field(default_factory=list)
    notes: Optional[str] = None


class RecipeFinal(RecipeDraft):
    overall_confidence: Confidence = Confidence.MEDIUM
    qa_report: QAReport
    pipeline_trace: list[str] = Field(
        default_factory=list, description="Which providers/stages produced this result"
    )


class FeedbackEntry(BaseModel):
    dish_name: str
    rating: int = Field(..., ge=1, le=5)
    notes: Optional[str] = None


class ScaleRecipeRequest(BaseModel):
    recipe: RecipeDraft
    target_servings: int = Field(..., ge=1, le=50)


class ShoppingListItem(BaseModel):
    name: str
    quantity: Optional[str] = None
    unit: Optional[str] = None
    category: str = "Other"
    provenance: Provenance = Provenance.INFERRED


class ShoppingListResponse(BaseModel):
    dish_name: str
    servings: int
    items: list[ShoppingListItem] = Field(default_factory=list)
