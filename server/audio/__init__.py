"""Pure-NumPy audio synthesis and session rendering for openenv-daw.

Zero external downloads or native audio libraries: uses only ``numpy`` and the Python standard
library so it runs identically locally and on Hugging Face Spaces.
"""

from __future__ import annotations

from .render import DEFAULT_SAMPLE_RATE, audition_item, render_session, session_duration_seconds

__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "audition_item",
    "render_session",
    "session_duration_seconds",
]
