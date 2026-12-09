"""Music-theory helpers (ported and trimmed from ableton-sidekick ``core/music.py``)."""

from __future__ import annotations

from functools import cache
from importlib import resources
from typing import Any

import yaml

ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# General MIDI drum pitches used by the drum_kit device.
KICK, SNARE, CLAP, CLOSED_HAT, OPEN_HAT = 36, 38, 39, 42, 46
GM_KICK = frozenset({35, 36})
GM_BACKBEAT = frozenset({37, 38, 39, 40})
GM_HATS_RIDE = frozenset({42, 44, 46, 51, 53, 59})
GM_CRASH_TOMS = frozenset({41, 43, 45, 47, 48, 49, 50, 52, 55, 57})


def root_pc(root: str) -> int:
    """Pitch class of a root such as ``F``, ``F#`` or ``Bb``."""
    pc = ROOTS[root[0].upper()]
    for acc in root[1:]:
        pc += 1 if acc in "#♯" else -1 if acc in "b♭" else 0
    return pc % 12


def scale_classes(key: str) -> list[int]:
    """Pitch classes of ``"F# minor"`` style keys."""
    root, mode = key.split()
    steps = MAJOR if mode.lower() == "major" else MINOR
    r = root_pc(root)
    return sorted((r + s) % 12 for s in steps)


# Krumhansl-Schmuckler key profiles (pitch class weights from probe-tone experiments)
KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def pc_histogram(notes: list[tuple[int, float]]) -> list[float]:
    """Duration-weighted pitch class histogram of ``(pitch, duration)`` pairs."""
    h = [0.0] * 12
    for pitch, dur in notes:
        h[pitch % 12] += dur
    return h


def key_correlations(notes: list[tuple[int, float]]) -> list[tuple[str, float]]:
    """Correlation of the notes' pitch class histogram with each of the 24 key profiles, best
    first (all 0 for no notes)."""
    hist = pc_histogram(notes)
    out = []
    for root in range(12):
        rot = hist[root:] + hist[:root]
        for mode, prof in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            ma, mb = sum(rot) / 12, sum(prof) / 12
            num = sum((x - ma) * (y - mb) for x, y in zip(rot, prof, strict=True))
            den = (sum((x - ma) ** 2 for x in rot) * sum((y - mb) ** 2 for y in prof)) ** 0.5
            out.append((f"{PC_NAMES[root]} {mode}", num / den if den and sum(hist) else 0.0))
    return sorted(out, key=lambda kr: -kr[1])


def detect_key(notes: list[tuple[int, float]]) -> tuple[str, float]:
    """Krumhansl-Schmuckler key of ``(pitch, duration)`` pairs (``"F# minor"``) and the
    correlation of its profile with the notes (0 for no notes)."""
    key, r = key_correlations(notes)[0]
    return key, max(r, 0.0)


# A key whose profile correlates within this of the best one is as good a reading of the notes:
# A minor and C major share their notes, so a piece in either is "in a minor key" only if its
# tonic evidence tips it, and a near tie must not decide a reward.
KEY_TIE = 0.08


def plausible_keys(notes: list[tuple[int, float]], tie: float = KEY_TIE) -> list[str]:
    """Keys within ``tie`` of the best Krumhansl-Schmuckler correlation, best first."""
    ranked = key_correlations(notes)
    return [k for k, r in ranked if r >= ranked[0][1] - tie]


def in_key_share(notes: list[tuple[int, float]], key: str) -> float:
    """Share of the notes' duration whose pitch class is in ``key``."""
    ok = set(scale_classes(key))
    total = sum(d for _, d in notes)
    return sum(d for p, d in notes if p % 12 in ok) / total if total else 0.0


def scale_pitches(key: str, lo: int, hi: int) -> list[int]:
    ok = set(scale_classes(key))
    return [p for p in range(lo, hi + 1) if p % 12 in ok]


def triad(root: int, steps: tuple[int, ...], degree: int, octave: int = 3) -> list[int]:
    """Diatonic triad on scale ``degree`` (0-based) as MIDI pitches; octave 3 puts C at 48."""
    base = 12 * (octave + 1)
    return [base + root + steps[(degree + k) % 7] + 12 * ((degree + k) // 7) for k in (0, 2, 4)]


def note_name(pitch: int) -> str:
    return f"{PC_NAMES[pitch % 12]}{pitch // 12 - 1}"


NUMERALS = {
    "i": 0,
    "ii": 1,
    "iii": 2,
    "iv": 3,
    "v": 4,
    "vi": 5,
    "vii": 6,
}  # roman numeral -> scale degree


def roman_chord(key: str, numeral: str) -> list[int]:
    """Pitch classes (root, third, fifth) of a roman-numeral triad in ``key``. The degree comes
    from the numeral, the quality from its case: upper = major, lower = minor, and trailing
    ``°``/``o``/``ø`` = diminished (minor third + diminished fifth). Minor keys use the natural
    minor scale, so ``V`` is the (major) dominant on the fifth degree."""
    root, mode = key.split()
    steps = MAJOR if mode.lower() == "major" else MINOR
    raw = numeral.strip()
    dim = raw.endswith(("°", "o", "ø"))
    base = raw[:-1] if dim else raw
    deg = NUMERALS[base.lower()]
    r = (root_pc(root) + steps[deg]) % 12
    third = 3 if dim else (4 if base.isupper() else 3)
    fifth = 6 if dim else 7
    return [r, (r + third) % 12, (r + fifth) % 12]


def voice_lead(prev: list[int] | None, pcs: list[int], lo: int = 48, hi: int = 72) -> list[int]:
    """Voicing of the triad ``pcs`` between ``lo`` and ``hi`` that moves least from ``prev``
    (MIDI pitches); the first chord is the root-position triad at or above ``lo``."""
    from itertools import product

    options = [[p for p in range(lo, hi + 1) if p % 12 == pc] for pc in pcs]
    if prev is None:
        root = min(options[0])
        out = [root]
        for pc in pcs[1:]:
            out.append(min(p for p in range(out[-1] + 1, out[-1] + 13) if p % 12 == pc))
        return out

    def parallel(c: list[int]) -> bool:
        """Outer voices move together a perfect fifth or octave apart in both chords."""
        lo_iv, hi_iv = (prev[-1] - prev[0]) % 12, (c[-1] - c[0]) % 12
        return lo_iv in (0, 7) and hi_iv == lo_iv and (c[0] - prev[0]) * (c[-1] - prev[-1]) > 0

    cands = [sorted(c) for c in product(*options)]
    best = min(
        cands,
        key=lambda c: (
            parallel(c),
            sum(abs(a - b) for a, b in zip(c, sorted(prev), strict=True)),
            -len(set(c) & set(prev)),
            sum(c),
        ),
    )
    return best


@cache
def mood_profiles() -> dict[str, dict[str, dict[str, Any]]]:
    """``{"emotions": {...}, "styles": {...}}`` from ``tasks/mood_profiles.yaml``: what a vague
    word ("dark", "funky") means in notes, calibrated on human clips (see that file)."""
    text = resources.files("openenv_daw.server.tasks").joinpath("mood_profiles.yaml").read_text()
    return yaml.safe_load(text)  # type: ignore[no-any-return]
