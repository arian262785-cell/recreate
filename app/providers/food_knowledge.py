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
        "quantities": {
            "tomato sauce": "150 g",
            "mozzarella": "150 g",
            "olive oil": "1 tbsp",
            "basil": "a small handful",
            "flour": "250 g",
            "yeast": "7 g (1 packet)",
        },
    },
    "burger": {
        "companions": ["beef patty", "bun", "lettuce", "tomato", "cheese", "onion", "pickles"],
        "techniques": ["grilling", "pan-searing"],
        "temperature": "medium-high heat",
        "time": "3-5 minutes per side",
        "equipment": ["grill or skillet"],
        "quantities": {
            "beef patty": "2x 150 g",
            "bun": "2 pieces",
            "lettuce": "2 leaves",
            "tomato": "2 slices",
            "cheese": "2 slices",
            "onion": "1/4, sliced",
            "pickles": "4 slices",
        },
    },
    "salad": {
        "companions": ["mixed greens", "olive oil", "vinegar", "salt", "pepper"],
        "techniques": ["raw assembly"],
        "temperature": None,
        "time": "10 minutes prep",
        "equipment": ["mixing bowl"],
        "quantities": {
            "mixed greens": "150 g",
            "olive oil": "2 tbsp",
            "vinegar": "1 tbsp",
            "salt": "to taste",
            "pepper": "to taste",
        },
    },
    "pasta": {
        "companions": ["pasta", "olive oil", "garlic", "parmesan", "salt"],
        "techniques": ["boiling", "sauteing"],
        "temperature": "rolling boil for pasta, medium for sauce",
        "time": "8-12 minutes",
        "equipment": ["pot", "pan"],
        "quantities": {
            "pasta": "200 g",
            "olive oil": "2 tbsp",
            "garlic": "2 cloves",
            "parmesan": "30 g",
            "salt": "to taste",
        },
    },
    "sushi": {
        "companions": ["sushi rice", "nori", "rice vinegar", "soy sauce", "wasabi"],
        "techniques": ["raw preparation", "rice seasoning"],
        "temperature": None,
        "time": "30-45 minutes",
        "equipment": ["bamboo mat", "sharp knife"],
        "quantities": {
            "sushi rice": "300 g",
            "nori": "2 sheets",
            "rice vinegar": "2 tbsp",
            "soy sauce": "to taste",
            "wasabi": "to taste",
        },
    },
    "steak": {
        "companions": ["beef steak", "salt", "pepper", "butter", "garlic", "thyme"],
        "techniques": ["pan-searing", "grilling"],
        "temperature": "high heat sear, rest 5 min",
        "time": "3-6 minutes per side depending on thickness",
        "equipment": ["heavy skillet or grill"],
        "quantities": {
            "beef steak": "2x 200 g",
            "salt": "to taste",
            "pepper": "to taste",
            "butter": "1 tbsp",
            "garlic": "2 cloves",
            "thyme": "2 sprigs",
        },
    },
    "soup": {
        "companions": ["stock", "onion", "carrot", "celery", "salt", "pepper"],
        "techniques": ["simmering"],
        "temperature": "low simmer",
        "time": "20-40 minutes",
        "equipment": ["pot"],
        "quantities": {
            "stock": "1 liter",
            "onion": "1, diced",
            "carrot": "2, diced",
            "celery": "2 stalks, diced",
            "salt": "to taste",
            "pepper": "to taste",
        },
    },
    "curry": {
        "companions": ["onion", "garlic", "ginger", "curry spices", "coconut milk", "oil"],
        "techniques": ["sauteing", "simmering"],
        "temperature": "medium then low simmer",
        "time": "25-40 minutes",
        "equipment": ["pot or wok"],
        "quantities": {
            "onion": "1, diced",
            "garlic": "3 cloves",
            "ginger": "1 tbsp, grated",
            "curry spices": "2 tbsp",
            "coconut milk": "400 ml",
            "oil": "1 tbsp",
        },
    },
    "cake": {
        "companions": ["flour", "sugar", "eggs", "butter", "baking powder"],
        "techniques": ["baking", "mixing"],
        "temperature": "170-180°C (340-355°F)",
        "time": "25-40 minutes",
        "equipment": ["oven", "mixing bowl", "baking tin"],
        "quantities": {
            "flour": "250 g",
            "sugar": "180 g",
            "eggs": "3",
            "butter": "125 g",
            "baking powder": "1 tsp",
        },
    },
    "carbonara": {
        "companions": ["spaghetti", "eggs", "pecorino romano", "guanciale or bacon", "black pepper"],
        "techniques": ["boiling", "pan-rendering", "emulsifying off heat"],
        "temperature": "rolling boil for pasta, low/off heat for egg sauce",
        "time": "15-20 minutes",
        "equipment": ["pot", "pan", "mixing bowl"],
        "quantities": {
            "spaghetti": "200 g",
            "eggs": "2 whole + 1 yolk",
            "pecorino romano": "50 g",
            "guanciale or bacon": "100 g",
            "black pepper": "to taste",
        },
    },
    "sandwich": {
        "companions": ["bread", "butter or spread", "cheese", "lettuce", "tomato", "deli meat"],
        "techniques": ["assembly", "optional toasting/grilling"],
        "temperature": "medium heat if toasted",
        "time": "5-10 minutes",
        "equipment": ["knife", "cutting board", "pan or toaster if grilled"],
        "quantities": {
            "bread": "2 slices",
            "butter or spread": "1 tbsp",
            "cheese": "1-2 slices",
            "lettuce": "1-2 leaves",
            "tomato": "2-3 slices",
            "deli meat": "50-80 g",
        },
    },
    "fried rice": {
        "companions": ["rice", "egg", "soy sauce", "spring onion", "garlic", "oil"],
        "techniques": ["stir-frying"],
        "temperature": "high heat",
        "time": "10-15 minutes",
        "equipment": ["wok or large pan"],
        "quantities": {
            "rice": "300 g cooked",
            "egg": "2",
            "soy sauce": "2 tbsp",
            "spring onion": "2, sliced",
            "garlic": "2 cloves",
            "oil": "1 tbsp",
        },
    },
    "tacos": {
        "companions": ["tortillas", "protein filling", "onion", "cilantro", "lime", "salsa"],
        "techniques": ["searing/grilling filling", "assembly"],
        "temperature": "medium-high heat for filling",
        "time": "15-20 minutes",
        "equipment": ["pan or grill", "tortilla warmer"],
        "quantities": {
            "tortillas": "6 small",
            "protein filling": "300 g",
            "onion": "1/2, diced",
            "cilantro": "a small handful",
            "lime": "1, cut into wedges",
            "salsa": "to taste",
        },
    },
    "risotto": {
        "companions": ["arborio rice", "stock", "onion", "white wine", "parmesan", "butter"],
        "techniques": ["sauteing", "gradual stock ladling", "constant stirring"],
        "temperature": "gentle simmer",
        "time": "25-30 minutes",
        "equipment": ["wide heavy pot", "ladle"],
        "quantities": {
            "arborio rice": "180 g",
            "stock": "750 ml",
            "onion": "1/2, diced",
            "white wine": "100 ml",
            "parmesan": "40 g",
            "butter": "1 tbsp",
        },
    },
    "omelette": {
        "companions": ["eggs", "butter", "salt", "pepper", "cheese or herbs"],
        "techniques": ["whisking", "pan-frying"],
        "temperature": "medium-low heat",
        "time": "5-8 minutes",
        "equipment": ["non-stick pan", "whisk"],
        "quantities": {
            "eggs": "3",
            "butter": "1 tsp",
            "salt": "to taste",
            "pepper": "to taste",
            "cheese or herbs": "a small handful",
        },
    },
    "smoothie bowl": {
        "companions": ["frozen fruit", "yogurt or milk", "granola", "fresh fruit topping", "honey"],
        "techniques": ["blending", "assembly"],
        "temperature": None,
        "time": "10 minutes",
        "equipment": ["blender", "bowl"],
        "quantities": {
            "frozen fruit": "200 g",
            "yogurt or milk": "100 ml",
            "granola": "30 g",
            "fresh fruit topping": "a handful",
            "honey": "1 tsp",
        },
    },
    "dumplings": {
        "companions": ["dough wrappers", "ground meat or vegetables", "ginger", "soy sauce", "sesame oil"],
        "techniques": ["filling and folding", "steaming or pan-frying"],
        "temperature": "steaming heat or medium-high for pan-fry",
        "time": "20-30 minutes",
        "equipment": ["steamer or pan with lid"],
        "quantities": {
            "dough wrappers": "20 pieces",
            "ground meat or vegetables": "250 g",
            "ginger": "1 tsp, grated",
            "soy sauce": "1 tbsp",
            "sesame oil": "1 tsp",
        },
    },
}

DEFAULT_HINT = {
    "companions": ["salt", "pepper", "olive oil"],
    "techniques": ["preparation method not confidently identified"],
    "temperature": None,
    "time": None,
    "equipment": ["basic kitchen equipment"],
    "quantities": {"salt": "to taste", "pepper": "to taste", "olive oil": "1 tbsp"},
}

# Fallback quantities for common seasoning/staple items when a dish hint
# doesn't specify one explicitly (e.g. an ingredient extracted straight
# from the vision caption text rather than from the companions list).
GENERIC_QUANTITIES: dict[str, str] = {
    "salt": "to taste",
    "pepper": "to taste",
    "black pepper": "to taste",
    "olive oil": "1-2 tbsp",
    "oil": "1-2 tbsp",
    "garlic": "1-2 cloves",
    "onion": "1, diced",
    "butter": "1 tbsp",
    "sugar": "to taste",
    "water": "as needed",
}


def lookup(caption: str) -> tuple[str, dict]:
    caption_lower = caption.lower()
    for key, hint in DISH_HINTS.items():
        if key in caption_lower:
            return key, hint
    return "unidentified dish", DEFAULT_HINT


def quantity_for(name: str, hint: dict) -> str | None:
    """Best-effort quantity lookup: dish-specific hint first, then a
    generic staple-ingredient table, else None (genuinely unknown --
    left blank rather than guessed, per the honesty-over-fabrication rule).
    """
    quantities = hint.get("quantities", {})
    if name in quantities:
        return quantities[name]
    return GENERIC_QUANTITIES.get(name.lower())
