"""Test fixtures enforcing local/CI environment parity for openenv-daw."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_hf_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent ambient local Hugging Face tokens/caches from masking CI-only failures."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
