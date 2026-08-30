"""Small local food-knowledge table used by the rule-based reasoning
provider. Intentionally small and readable -- expand freely; this is a
POC baseline, not a claim of culinary completeness.

Maps a caption/ingredient keyword -> typical companion ingredients,
techniques, and rough seasoning, so the reasoning stage can go beyond
"repeat what BLIP said" without needing an LLM.
"""
from __future__ import annotations

DISH_HINTS: dict[str, dict] = {
    "pizza": {
        "companions": ["tomato sauce", "mozzarella", "olive oil", "basil", "flour", "yeast"],
        "techniques": ["baking"],
        "temperature": "230-250°C (450-480°F)",
        "time": "10-14 minutes",
        "equipment": ["oven", "pizza stone or tray"],
    },
    "burger": {
        "companions": ["beef patty", "bun", "lettuce", "tomato", "cheese", "onion", "pickles"],
        "techniques": ["grilling", "pan-searing"],
        "temperature": "medium-high heat",
        "time": "3-5 minutes per side",
        "equipment": ["grill or skillet"],
    },
    "salad": {
        "companions": ["mixed greens", "olive oil", "vinegar", "salt", "pepper"],
        "techniques": ["raw assembly"],
        "temperature": None,
        "time": "10 minutes prep",
        "equipment": ["mixing bowl"],
    },
    "pasta": {
        "companions": ["pasta", "olive oil", "garlic", "parmesan", "salt"],
        "techniques": ["boiling", "sauteing"],
        "temperature": "rolling boil for pasta, medium for sauce",
        "time": "8-12 minutes",
        "equipment": ["pot", "pan"],
    },
    "sushi": {
        "companions": ["sushi rice", "nori", "rice vinegar", "soy sauce", "wasabi"],
        "techniques": ["raw preparation", "rice seasoning"],
        "temperature": None,
        "time": "30-45 minutes",
        "equipment": ["bamboo mat", "sharp knife"],
    },
    "steak": {
        "companions": ["beef steak", "salt", "pepper", "butter", "garlic", "thyme"],
        "techniques": ["pan-searing", "grilling"],
        "temperature": "high heat sear, rest 5 min",
        "time": "3-6 minutes per side depending on thickness",
        "equipment": ["heavy skillet or grill"],
    },
    "soup": {
        "companions": ["stock", "onion", "carrot", "celery", "salt", "pepper"],
        "techniques": ["simmering"],
        "temperature": "low simmer",
        "time": "20-40 minutes",
        "equipment": ["pot"],
    },
    "curry": {
        "companions": ["onion", "garlic", "ginger", "curry spices", "coconut milk", "oil"],
        "techniques": ["sauteing", "simmering"],
        "temperature": "medium then low simmer",
        "time": "25-40 minutes",
        "equipment": ["pot or wok"],
    },
    "cake": {
        "companions": ["flour", "sugar", "eggs", "butter", "baking powder"],
        "techniques": ["baking", "mixing"],
        "temperature": "170-180°C (340-355°F)",
        "time": "25-40 minutes",
        "equipment": ["oven", "mixing bowl", "baking tin"],
    },
}

DEFAULT_HINT = {
    "companions": ["salt", "pepper", "olive oil"],
    "techniques": ["preparation method not confidently identified"],
    "temperature": None,
    "time": None,
    "equipment": ["basic kitchen equipment"],
}


def lookup(caption: str) -> tuple[str, dict]:
    caption_lower = caption.lower()
    for key, hint in DISH_HINTS.items():
        if key in caption_lower:
            return key, hint
    return "unidentified dish", DEFAULT_HINT
