"""Config: chooses which providers to instantiate, all local/free by
default. Cloud providers only activate if the relevant env var is set
(and that itself requires Arian's prior approval per project rules).
"""
from __future__ import annotations

import os

VISION_PROVIDER = os.environ.get("RECREATE_VISION_PROVIDER", "local")
LLM_PROVIDER = os.environ.get("RECREATE_LLM_PROVIDER", "local")

FEEDBACK_LOG_PATH = os.environ.get(
    "RECREATE_FEEDBACK_LOG", os.path.join(os.path.dirname(__file__), "..", "data", "feedback.jsonl")
)


def get_vision_provider():
    if VISION_PROVIDER == "local":
        from app.providers.local_vision import LocalBlipVisionProvider

        return LocalBlipVisionProvider()
    if VISION_PROVIDER == "ollama":
        from app.providers.ollama_vision import OllamaVisionProvider

        return OllamaVisionProvider()
    if VISION_PROVIDER in ("openai", "anthropic"):
        from app.providers.cloud_vision import CloudVisionProvider

        return CloudVisionProvider()
    raise ValueError(f"Unknown RECREATE_VISION_PROVIDER={VISION_PROVIDER}")


def get_reasoning_provider():
    if LLM_PROVIDER == "local":
        from app.providers.local_reasoning import LocalRuleReasoningProvider

        return LocalRuleReasoningProvider()
    if LLM_PROVIDER == "ollama":
        from app.providers.ollama_reasoning import OllamaReasoningProvider

        return OllamaReasoningProvider()
    if LLM_PROVIDER in ("openai", "anthropic"):
        from app.providers.cloud_reasoning import CloudReasoningProvider

        return CloudReasoningProvider()
    raise ValueError(f"Unknown RECREATE_LLM_PROVIDER={LLM_PROVIDER}")
