"""Deterministic recipe scaling and categorized shopping-list generation."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

from app.schemas import Ingredient, RecipeDraft, ShoppingListItem, ShoppingListResponse

RANGE_RE = re.compile(r"^\s*([0-9]+(?:[./][0-9]+)?)\s*[-–]\s*([0-9]+(?:[./][0-9]+)?)\s*$")
NUM_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?|[0-9]+/[0-9]+)\s*$")

CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Produce", ("tomato", "onion", "garlic", "basil", "lemon", "lime", "pepper", "spinach", "lettuce", "herb", "avocado", "potato", "carrot", "mushroom", "salad", "parsley", "cilantro")),
    ("Protein & Dairy", ("chicken", "beef", "pork", "salmon", "shrimp", "egg", "cheese", "parmesan", "mozzarella", "butter", "cream", "milk", "yogurt", "tofu", "bacon", "fish")),
    ("Pantry & Spices", ("olive oil", "oil", "salt", "flour", "pasta", "spaghetti", "penne", "fusilli", "macaroni", "rice", "sugar", "vinegar", "soy sauce", "broth", "stock", "bread", "paprika", "cumin", "oregano", "chili", "sauce", "noodle")),
]


def _parse_number(token: str) -> Optional[float]:
    token = token.strip()
    if "/" in token:
        try:
            return float(Fraction(token))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return float(token)
    except ValueError:
        return None


def _format_number(value: float) -> str:
    rounded = round(value, 2)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def scale_quantity(quantity: Optional[str], factor: float) -> Optional[str]:
    if quantity is None:
        return None
    m_range = RANGE_RE.match(quantity)
    if m_range:
        low = _parse_number(m_range.group(1))
        high = _parse_number(m_range.group(2))
        if low is not None and high is not None:
            return f"{_format_number(low * factor)}-{_format_number(high * factor)}"
    m_num = NUM_RE.match(quantity)
    if m_num:
        val = _parse_number(m_num.group(1))
        if val is not None:
            return _format_number(val * factor)
    return quantity


def categorize_ingredient(name: str) -> str:
    lower = name.lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(k in lower for k in keywords):
            return category
    return "Other"


def scale_recipe(recipe: RecipeDraft, target_servings: int) -> RecipeDraft:
    base = max(1, recipe.servings)
    factor = target_servings / base
    scaled_ingredients = [
        Ingredient(
            name=ing.name,
            quantity=scale_quantity(ing.quantity, factor),
            unit=ing.unit,
            confidence=ing.confidence,
            provenance=ing.provenance,
            notes=ing.notes,
        )
        for ing in recipe.ingredients
    ]
    return recipe.model_copy(
        update={
            "servings": target_servings,
            "ingredients": scaled_ingredients,
        }
    )


def build_shopping_list(
    recipe: RecipeDraft,
    target_servings: Optional[int] = None,
) -> ShoppingListResponse:
    effective = scale_recipe(recipe, target_servings) if target_servings else recipe
    items = [
        ShoppingListItem(
            name=ing.name,
            quantity=ing.quantity,
            unit=ing.unit,
            category=categorize_ingredient(ing.name),
            provenance=ing.provenance,
        )
        for ing in effective.ingredients
    ]
    items.sort(key=lambda item: (item.category, item.name.lower()))
    return ShoppingListResponse(
        dish_name=effective.dish_name,
        servings=effective.servings,
        items=items,
    )
