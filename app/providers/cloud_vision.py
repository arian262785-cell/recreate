"""Cloud vision provider stub. INERT until an API key is supplied.

Wiring is here so upgrading vision quality later is a one-line config
change (RECREATE_VISION_PROVIDER=openai|anthropic) -- no architecture
change. Enabling this is REQUIRES_USER_APPROVAL: it means a new paid API
key must be authorized by Arian first (see OPERATING_RULES.md).
"""
from __future__ import annotations

import os

from app.schemas import VisionObservation


class CloudVisionNotConfigured(RuntimeError):
    pass


class CloudVisionProvider:
    """Stub for OpenAI/Anthropic vision. Raises until configured."""

    name = "cloud-vision (not configured)"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("RECREATE_VISION_API_KEY")

    def analyze(self, image_path: str) -> VisionObservation:
        if not self.api_key:
            raise CloudVisionNotConfigured(
                "No vision API key configured. This is a stub -- set "
                "RECREATE_VISION_API_KEY (REQUIRES_USER_APPROVAL from Arian) "
                "to enable cloud vision, or use LocalBlipVisionProvider."
            )
        raise NotImplementedError(
            "Cloud vision call not implemented yet -- implement once a "
            "provider (OpenAI/Anthropic) and key are approved."
        )
