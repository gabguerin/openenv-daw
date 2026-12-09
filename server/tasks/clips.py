"""The local human clip bank: cleaned 4 and 8 bar clips built by ``scripts/build_human_clips.py``
from the Groove MIDI Dataset (CC BY 4.0), EMOPIA+ (non-commercial) and POP909. The clips are
never committed or redistributed (``outputs/`` is gitignored; see ``clip_manifest.yaml``).

The bank is opt-in so that tasks stay reproducible: set ``OPENENV_DAW_CLIPS`` to a
``human_clips.jsonl`` (or leave ``outputs/corpora/human_clips.jsonl`` in the working directory).
With no bank the vague task families fall back to procedural material and the public
``heldout.jsonl`` and CI never depend on it. The bank only changes the notes of oracles and of the
clips a task starts from: the request, the checks and the scoring bands do not depend on it."""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path
from typing import Any

ENV_VAR = "OPENENV_DAW_CLIPS"
DEFAULT_PATH = Path("outputs/corpora/human_clips.jsonl")
PACKAGE_DEFAULT_PATH = Path(__file__).resolve().parents[2] / DEFAULT_PATH

Clip = dict[str, Any]


def bank_path() -> Path | None:
    raw = os.environ.get(ENV_VAR)
    if raw:
        path = Path(raw)
        return path if path.is_file() else None
    for path in (DEFAULT_PATH, PACKAGE_DEFAULT_PATH):
        if path.is_file():
            return path
    return None


@cache
def _load(path: str) -> tuple[Clip, ...]:
    return tuple(json.loads(x) for x in Path(path).read_text().splitlines() if x)


def load_bank() -> list[Clip]:
    """Every clip of the bank, or none when there is no bank."""
    path = bank_path()
    return list(_load(str(path))) if path else []


def clips_for(
    kind: str,
    *,
    split: str = "train",
    bars: int | None = None,
    **labels: str,
) -> list[Clip]:
    """Bank clips of ``kind`` (``drums`` or ``tonal``) in ``split`` (``train`` or ``bench``) that
    carry every given label (``archetype=``, ``quadrant=``, ``mood=`` ...)."""
    return [
        c
        for c in load_bank()
        if c["kind"] == kind
        and c["split"] == split
        and (bars is None or c["bars"] == bars)
        and all(c.get(k) == v for k, v in labels.items())
    ]
