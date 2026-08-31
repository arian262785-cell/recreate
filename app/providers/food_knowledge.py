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
    "carbonara": {
        "companions": ["spaghetti", "eggs", "pecorino romano", "guanciale or bacon", "black pepper"],
        "techniques": ["boiling", "pan-rendering", "emulsifying off heat"],
        "temperature": "rolling boil for pasta, low/off heat for egg sauce",
        "time": "15-20 minutes",
        "equipment": ["pot", "pan", "mixing bowl"],
    },
    "sandwich": {
        "companions": ["bread", "butter or spread", "cheese", "lettuce", "tomato", "deli meat"],
        "techniques": ["assembly", "optional toasting/grilling"],
        "temperature": "medium heat if toasted",
        "time": "5-10 minutes",
        "equipment": ["knife", "cutting board", "pan or toaster if grilled"],
    },
    "fried rice": {
        "companions": ["rice", "egg", "soy sauce", "spring onion", "garlic", "oil"],
        "techniques": ["stir-frying"],
        "temperature": "high heat",
        "time": "10-15 minutes",
        "equipment": ["wok or large pan"],
    },
    "tacos": {
        "companions": ["tortillas", "protein filling", "onion", "cilantro", "lime", "salsa"],
        "techniques": ["searing/grilling filling", "assembly"],
        "temperature": "medium-high heat for filling",
        "time": "15-20 minutes",
        "equipment": ["pan or grill", "tortilla warmer"],
    },
    "risotto": {
        "companions": ["arborio rice", "stock", "onion", "white wine", "parmesan", "butter"],
        "techniques": ["sauteing", "gradual stock ladling", "constant stirring"],
        "temperature": "gentle simmer",
        "time": "25-30 minutes",
        "equipment": ["wide heavy pot", "ladle"],
    },
    "omelette": {
        "companions": ["eggs", "butter", "salt", "pepper", "cheese or herbs"],
        "techniques": ["whisking", "pan-frying"],
        "temperature": "medium-low heat",
        "time": "5-8 minutes",
        "equipment": ["non-stick pan", "whisk"],
    },
    "smoothie bowl": {
        "companions": ["frozen fruit", "yogurt or milk", "granola", "fresh fruit topping", "honey"],
        "techniques": ["blending", "assembly"],
        "temperature": None,
        "time": "10 minutes",
        "equipment": ["blender", "bowl"],
    },
    "dumplings": {
        "companions": ["dough wrappers", "ground meat or vegetables", "ginger", "soy sauce", "sesame oil"],
        "techniques": ["filling and folding", "steaming or pan-frying"],
        "temperature": "steaming heat or medium-high for pan-fry",
        "time": "20-30 minutes",
        "equipment": ["steamer or pan with lid"],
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
