"""Local, free vision provider using BLIP image captioning (Salesforce/blip
-image-captioning-base). Runs on CPU, ~1GB model, no API key, no network
call at inference time (only the first download).

This is deliberately modest: BLIP gives a real caption, not a structured
food breakdown. We derive coarse structured fields (dominant colors,
cooking-state keywords) from the caption + basic pixel analysis so the
rest of the pipeline still gets JSON, not prose. Swap in CloudVisionProvider
for real per-field structured vision output once a vision API key exists.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from PIL import Image

from app.schemas import Confidence, VisionObservation

_COOKING_STATE_KEYWORDS = {
    "grilled": ["grill", "griddle", "char"],
    "fried": ["fried", "fry", "crispy", "crispy-fried"],
    "baked": ["baked", "roasted", "oven"],
    "raw": ["raw", "fresh", "sliced raw", "sushi", "salad"],
    "steamed": ["steamed", "steam"],
    "boiled": ["boiled", "poached"],
    "browned": ["golden", "browned", "seared", "caramelized"],
}

_SAUCE_WORDS = ["sauce", "gravy", "dressing", "glaze", "salsa", "dip", "syrup", "cream"]
_GARNISH_WORDS = ["parsley", "basil", "cilantro", "mint", "sesame", "herbs", "chives", "lemon wedge"]

_COLOR_NAMES = {
    "red": (200, 60, 60),
    "green": (60, 150, 70),
    "brown": (120, 80, 50),
    "yellow": (220, 200, 60),
    "orange": (220, 130, 40),
    "white": (230, 230, 225),
    "black": (30, 30, 30),
    "cream": (240, 225, 190),
}


def _closest_color_name(rgb: tuple[int, int, int]) -> str:
    best, best_dist = "brown", float("inf")
    for name, ref in _COLOR_NAMES.items():
        dist = sum((a - b) ** 2 for a, b in zip(rgb, ref))
        if dist < best_dist:
            best, best_dist = name, dist
    return best


def _dominant_colors(image: Image.Image, n: int = 3) -> list[str]:
    small = image.convert("RGB").resize((64, 64))
    pixels = list(small.getdata())
    quantized = [tuple((c // 32) * 32 for c in p) for p in pixels]
    counts = Counter(quantized).most_common(n)
    names = []
    for rgb, _ in counts:
        name = _closest_color_name(rgb)
        if name not in names:
            names.append(name)
    return names


@lru_cache(maxsize=1)
def _load_blip():
    from transformers import BlipForConditionalGeneration, BlipProcessor

    model_id = "Salesforce/blip-image-captioning-base"
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    return processor, model


class LocalBlipVisionProvider:
    name = "local-blip-base"

    def analyze(self, image_path: str) -> VisionObservation:
        image = Image.open(image_path)
        image.load()

        processor, model = _load_blip()
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=40)
        caption = processor.decode(out[0], skip_special_tokens=True).strip()

        caption_lower = caption.lower()

        cooking_state = [
            state
            for state, keywords in _COOKING_STATE_KEYWORDS.items()
            if any(kw in caption_lower for kw in keywords)
        ]
        sauces = [w for w in _SAUCE_WORDS if w in caption_lower]
        garnishes = [w for w in _GARNISH_WORDS if w in caption_lower]

        # naive noun-ish extraction: strip stopwords, keep content words as
        # candidate "visible ingredients" -- crude but transparent & free.
        stop = {
            "a", "an", "the", "of", "with", "and", "on", "in", "is", "are",
            "plate", "bowl", "table", "top", "close", "up", "picture",
            "photo", "image",
        }
        words = re.findall(r"[a-zA-Z]+", caption_lower)
        visible = [w for w in words if w not in stop and len(w) > 2]
        # dedupe preserving order
        seen = set()
        visible_ingredients = []
        for w in visible:
            if w not in seen:
                seen.add(w)
                visible_ingredients.append(w)

        return VisionObservation(
            caption=caption,
            probable_dish=caption,
            visible_ingredients=visible_ingredients,
            visible_sauces=sauces,
            garnishes=garnishes,
            cooking_state=cooking_state or ["unknown"],
            dominant_colors=_dominant_colors(image),
            portion_estimate="unknown (no depth/scale reference in image)",
            plating_style=None,
            image_width=image.width,
            image_height=image.height,
            vision_confidence=Confidence.MEDIUM if cooking_state else Confidence.LOW,
            provider=self.name,
        )
