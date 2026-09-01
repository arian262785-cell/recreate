"""Thin client for a local Ollama server (http://127.0.0.1:11434).

Ollama runs open-weight LLMs fully locally: free, no API key, no account,
no data leaves the machine. Requires `ollama serve` running (started via
`brew services start ollama`) and at least one model pulled, e.g.:

    ollama pull qwen2.5:3b-instruct

This client sends JSON-mode chat requests and returns parsed JSON, with a
clear error if the server isn't running or the model isn't pulled yet.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("RECREATE_OLLAMA_MODEL", "qwen2.5:3b-instruct")


class OllamaNotAvailable(RuntimeError):
    pass


def chat_json(system: str, user: str, model: str | None = None, timeout: float = 60.0) -> dict:
    """Send a chat request to Ollama, asking for a strict JSON object back.

    Returns the parsed dict. Raises OllamaNotAvailable if the server is
    unreachable or the model isn't pulled (with a helpful message), or
    ValueError if the model's output wasn't valid JSON.
    """
    payload = {
        "model": model or DEFAULT_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise OllamaNotAvailable(
            f"Cannot reach Ollama at {OLLAMA_HOST}. Is it running? "
            f"Try: brew services start ollama (error: {exc})"
        ) from exc

    content = body.get("message", {}).get("content", "")
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ollama did not return valid JSON: {content[:300]!r}") from exc


def is_available(model: str | None = None, timeout: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        names = {m.get("name", "") for m in tags.get("models", [])}
        target = model or DEFAULT_MODEL
        return any(n == target or n.startswith(target.split(":")[0]) for n in names)
    except Exception:
        return False
