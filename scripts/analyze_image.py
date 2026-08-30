#!/usr/bin/env python3
"""CLI smoke test: run the full pipeline on a local image and print the
resulting recipe JSON. Usage:

    uv run python scripts/analyze_image.py samples/your_dish.jpg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline.orchestrator import run_pipeline  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print("Usage: analyze_image.py <path-to-image>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not Path(image_path).exists():
        print(f"File not found: {image_path}")
        sys.exit(1)

    result = run_pipeline(image_path)
    print(json.dumps(json.loads(result.model_dump_json()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
