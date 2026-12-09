"""Standalone Gradio entrypoint for openenv-daw (local and Hugging Face Gradio Spaces).

Uses the official OpenEnv Gradio theme and CSS (``OPENENV_GRADIO_THEME``, ``OPENENV_GRADIO_CSS``)
so standalone local runs and Hugging Face ``sdk: gradio`` Spaces look identical to OpenEnv Spaces.

Run locally:
    uv run python app.py
    # or: uv run openenv-daw-ui

Deploy to a Hugging Face Gradio Space:
    python scripts/push_gradio_space.py --out dist/gradio-space --mode cpu
    python scripts/push_gradio_space.py --push --repo-id <you>/openenv-daw-studio --mode zerogpu
"""

from __future__ import annotations

import os
from typing import Any

# On Hugging Face ZeroGPU, `spaces` MUST be imported before torch / transformers.
if os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true", "yes"):
    try:
        import spaces  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        pass

from openenv.core.env_server.gradio_theme import OPENENV_GRADIO_CSS, OPENENV_GRADIO_THEME
from openenv_daw.server.backends import resolve_backend
from openenv_daw.server.daw_environment import DawEnvironment
from openenv_daw.server.ui.local_model import preload_zerogpu_model
from openenv_daw.server.ui.studio import build_standalone_studio


def _env_factory() -> DawEnvironment:
    backend = os.getenv("OPENENV_DAW_BACKEND")
    return DawEnvironment(backend_factory=resolve_backend(backend) if backend else None)


# ZeroGPU requires eager model load at module scope so weights are packed before @spaces.GPU calls.
preload_zerogpu_model()


def create_demo():
    return build_standalone_studio(env_factory=_env_factory)


def launch_kwargs() -> dict[str, Any]:
    return {
        "server_name": os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        "server_port": int(os.getenv("GRADIO_SERVER_PORT", os.getenv("PORT", "7860"))),
        "theme": OPENENV_GRADIO_THEME,
        "css": OPENENV_GRADIO_CSS,
        "ssr_mode": False,
    }


def main() -> None:
    create_demo().launch(**launch_kwargs())


if __name__ == "__main__":
    main()
