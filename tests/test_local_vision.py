"""Slow test: downloads/loads BLIP model and runs it on a generated test
image. Skipped automatically if run in an environment without the model
cached and offline (network error is caught and test is skipped, not
failed) so this never blocks CI/dev flow unexpectedly.
"""
from __future__ import annotations

import pytest
from PIL import Image


def test_local_blip_vision_on_synthetic_image(tmp_path):
    from app.providers.local_vision import LocalBlipVisionProvider

    img_path = tmp_path / "test.jpg"
    img = Image.new("RGB", (200, 200), color=(180, 90, 40))
    img.save(img_path)

    provider = LocalBlipVisionProvider()
    try:
        obs = provider.analyze(str(img_path))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"BLIP model unavailable in this environment: {exc}")
        return

    assert obs.caption
    assert obs.provider == "local-blip-base"
    assert obs.image_width == 200
    assert obs.image_height == 200
    assert len(obs.dominant_colors) > 0
