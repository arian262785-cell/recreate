"""Local vision provider using a local Ollama vision-language model
(default: moondream, ~1.7GB, phi2+clip). Free, no API key, no account,
fully offline once pulled.

Unlike BLIP-base (caption-only), moondream can answer direct questions
about the image, so we ask it targeted questions and assemble a
VisionObservation with more structured fields than pure caption parsing.

Falls back to LocalBlipVisionProvider automatically if Ollama isn't
running or the model isn't pulled, so the pipeline never hard-fails.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import urllib.error
import urllib.request

from PIL import Image

from app.providers.local_vision import LocalBlipVisionProvider, _dominant_colors
from app.providers.ollama_client import OLLAMA_HOST, OllamaNotAvailable
from app.schemas import Confidence, VisionObservation

logger = logging.getLogger("recreate.ollama_vision")

DEFAULT_VISION_MODEL = "moondream"

_COOKING_STATE_KEYWORDS = {
    "grilled": ["grill", "griddle", "char"],
    "fried": ["fried", "fry", "crispy"],
    "baked": ["baked", "roasted", "oven"],
    "raw": ["raw", "fresh", "uncooked"],
    "steamed": ["steamed", "steam"],
    "boiled": ["boiled", "poached"],
    "browned": ["golden", "browned", "seared", "caramelized"],
}


def _is_available(model: str = DEFAULT_VISION_MODEL, timeout: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        names = {m.get("name", "") for m in tags.get("models", [])}
        return any(n == model or n.startswith(model.split(":")[0]) for n in names)
    except Exception:
        return False


def _ask_image(image_b64: str, prompt: str, model: str, timeout: float = 60.0) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise OllamaNotAvailable(f"Cannot reach Ollama vision model at {OLLAMA_HOST}: {exc}") from exc
    return (body.get("response") or "").strip()


class OllamaVisionProvider:
    name = "ollama-moondream"

    def __init__(self, model: str | None = None):
        self.model = model or DEFAULT_VISION_MODEL
        self._fallback = LocalBlipVisionProvider()
        self._available = _is_available(self.model)
        if not self._available:
            logger.warning(
                "Ollama vision model '%s' not available -- falling back to "
                "LocalBlipVisionProvider for this run.", self.model,
            )

    def analyze(self, image_path: str) -> VisionObservation:
        if not self._available:
            return self._fallback.analyze(image_path)

        try:
            image = Image.open(image_path)
            image.load()
            rgb = image.convert("RGB")

            import io

            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            caption = _ask_image(
                image_b64,
                "Describe this food photo in one concise sentence: what dish is "
                "it, and what are the main visible ingredients?",
                self.model,
            )
            ingredients_raw = _ask_image(
                image_b64,
                "List only the visible food ingredients in this photo, comma "
                "separated, lowercase, no other text.",
                self.model,
            )
            state_raw = _ask_image(
                image_b64,
                "In one or two words, how does this food appear to be cooked "
                "(e.g. grilled, fried, baked, raw, boiled, steamed)? Answer "
                "with just the word(s).",
                self.model,
            )

            caption = caption or "a plate of food"
            caption_lower = caption.lower()

            visible_ingredients = [
                w.strip() for w in re.split(r"[,\n]", ingredients_raw) if w.strip()
            ][:15]

            state_lower = state_raw.lower()
            cooking_state = [
                state
                for state, keywords in _COOKING_STATE_KEYWORDS.items()
                if any(kw in state_lower or kw in caption_lower for kw in keywords)
            ]

            sauces = [w for w in ["sauce", "gravy", "dressing", "glaze", "salsa", "dip", "syrup", "cream"] if w in caption_lower]
            garnishes = [w for w in ["parsley", "basil", "cilantro", "mint", "sesame", "herbs", "chives", "lemon wedge"] if w in caption_lower]

            return VisionObservation(
                caption=caption,
                probable_dish=caption,
                visible_ingredients=visible_ingredients or [caption_lower.split()[0]] if caption_lower else [],
                visible_sauces=sauces,
                garnishes=garnishes,
                cooking_state=cooking_state or ["unknown"],
                dominant_colors=_dominant_colors(image),
                portion_estimate="unknown (no depth/scale reference in image)",
                plating_style=None,
                image_width=image.width,
                image_height=image.height,
                vision_confidence=Confidence.MEDIUM if visible_ingredients else Confidence.LOW,
                provider=self.name,
            )
        except (OllamaNotAvailable, OSError, ValueError, RuntimeError) as exc:
            logger.warning("Ollama vision analyze failed, falling back to BLIP: %s", exc)
            return self._fallback.analyze(image_path)
