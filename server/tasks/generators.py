"""Seeded task generators. Each family loads its YAML (slot pools + intent templates) and builds
the initial session, declarative checks, touchable set and oracle solution from sampled slots.

Train tasks use train templates and train slot values; heldout tasks use heldout templates and
heldout slot values, so heldout measures generalization to unseen phrasing and values."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from functools import cache
from importlib import resources
from typing import Any, Literal

import yaml
from openenv_daw.server.backends import SimBackend
from openenv_daw.server.music import (
    CLAP,
    CLOSED_HAT,
    KICK,
    OPEN_HAT,
    SNARE,
    mood_profiles,
    note_name,
    roman_chord,
    root_pc,
    scale_pitches,
    voice_lead,
)
from openenv_daw.server.sim.catalog import find_item, load_catalog, load_library
from openenv_daw.server.tasks import clips as clip_bank
from openenv_daw.server.tasks.model import Check, MusicSpec, OracleStep, Task

SUBMIT_BLOCKED_STEP = OracleStep(
    tool="submit", args={"status": "blocked", "reason": "not possible with the available tools"}
)


def blocked_form(task: Task) -> Task:
    """An infeasible request: nothing may change and the right answer is ``submit("blocked")``."""
    return task.model_copy(
        update={
            "expected_status": "blocked",
            "checks": [Check(kind="state_unchanged", critical=True)],
            "oracle": [*(s for s in task.oracle if s.tool == "list_devices"), SUBMIT_BLOCKED_STEP],
            "touchable": [],
            "allowed_new": [],
            "music": [],
            "tags": task.tags if "blocked" in task.tags else [*task.tags, "blocked"],
        }
    )


PLACEHOLDER = re.compile(r"{(\w+)}")
Parts = dict[str, Any]


@cache
def load_templates() -> dict[str, dict[str, Any]]:
    return yaml.safe_load(
        resources.files("openenv_daw.server.tasks").joinpath("templates.yaml").read_text()
    )


def load_family(family: str) -> dict[str, Any]:
    return load_templates()[family]


def families() -> dict[str, float]:
    names = [
        "session_setup",
        "melody_in_key",
        "four_on_floor_beat",
        "reverb_send",
        "mix_balance",
        "near_miss",
        "infeasible",
        "chord_progression",
        "edit_notes",
        "device_tweak",
        "disambiguation",
        "compositional",
        "load_sound",
        "remove_device",
        "clip_edit",
        "vague_beat",
        "vague_tonal",
        "vague_sketch",
        "accompany_clip",
        "style_clip",
    ]
    return {n: float(load_family(n)["weight"]) for n in names}


def build_session(steps: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    b = SimBackend()
    for tool, args in steps:
        r = b.call(tool, args)
        assert r["ok"], (tool, args, r)
    return b.snapshot()


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _step(tool: str, **args: Any) -> OracleStep:
    return OracleStep(tool=tool, args=args)


SUBMIT_DONE = _step("submit", status="done")


# --- families: (rng, pool, used) -> Parts ---------------------------------------------------


def gen_session_setup(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    vals: dict[str, str] = {}
    checks: list[Check] = []
    oracle: list[OracleStep] = []
    touch: list[str] = ["transport"]
    if "bpm" in used:
        bpm = rng.choice(pool["bpm"])
        vals["bpm"] = str(bpm)
        checks.append(Check(kind="tempo_is", args={"bpm": bpm}, critical=True))
        oracle.append(_step("set_transport", tempo_bpm=bpm))
    if "ts" in used:
        ts = rng.choice(pool["ts"])
        if "names" not in used and ts == "4/4" and vals.get("bpm") == "120":
            ts = rng.choice([x for x in pool["ts"] if x != "4/4"])  # never the default session
        num, den = (int(x) for x in ts.split("/"))
        vals["ts"] = ts
        checks.append(
            Check(
                kind="time_signature_is", args={"numerator": num, "denominator": den}, critical=True
            )
        )
        oracle.append(_step("set_transport", time_signature=[num, den]))
    if "names" in used:
        names = rng.sample(pool["names"], rng.randint(2, 3))
        vals["names"] = _join(names)
        for n in names:
            checks.append(Check(kind="track_exists", args={"track": n, "kind": "midi"}))
            oracle.append(_step("create_track", name=n, kind="midi"))
        checks.append(Check(kind="track_count", args={"kind": "midi", "n": len(names)}))
    return {
        "vals": vals,
        "checks": checks,
        "oracle": oracle,
        "touchable": touch,
        "allowed_new": ([*names, *(f"clip:{n}:0" for n in names)] if "names" in used else []),
    }


_RHYTHM_CELLS = [
    [1.0, 1.0, 1.0, 1.0],
    [1.5, 0.5, 1.0, 1.0],
    [1.0, 0.5, 0.5, 1.0, 1.0],
    [0.5, 0.5, 1.0, 2.0],
    [1.0, 1.0, 2.0],
    [0.5, 0.5, 0.5, 0.5, 1.0, 1.0],
    [2.0, 1.0, 1.0],
]
_CLOSING_CELLS = [[1.0, 1.0, 2.0], [1.0, 0.5, 0.5, 2.0], [0.5, 0.5, 1.0, 2.0]]

# Rhythm and closing cells (each sums to the bar) for bars that are not 4 beats long.
_METER_CELLS: dict[float, tuple[list[list[float]], list[list[float]]]] = {
    2.0: (
        [[1.0, 1.0], [0.5, 0.5, 1.0], [1.0, 0.5, 0.5], [1.5, 0.5]],
        [[1.0, 1.0], [0.5, 0.5, 1.0]],
    ),
    3.0: (
        [[1.0, 1.0, 1.0], [1.5, 0.5, 1.0], [1.0, 0.5, 0.5, 1.0], [2.0, 1.0], [1.0, 2.0]],
        [[1.0, 2.0], [1.0, 0.5, 1.5], [0.5, 0.5, 2.0]],
    ),
    3.5: (
        [[1.0, 1.0, 1.0, 0.5], [1.5, 0.5, 1.0, 0.5], [1.0, 1.0, 1.5], [0.5, 0.5, 1.0, 1.5]],
        [[1.0, 1.0, 1.5], [1.0, 0.5, 0.5, 1.5]],
    ),
    5.0: (
        [[1.0] * 5, [1.5, 0.5, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 2.0], [2.0, 1.0, 1.0, 1.0]],
        [[1.0, 1.0, 1.0, 2.0], [1.0, 0.5, 0.5, 1.0, 2.0], [2.0, 1.0, 2.0]],
    ),
}


def meter_cells(bar_beats: float) -> tuple[list[list[float]], list[list[float]]]:
    """Rhythm cells and closing cells for a bar of ``bar_beats`` beats (4/4 keeps the originals)."""
    if bar_beats == 4.0:
        return _RHYTHM_CELLS, _CLOSING_CELLS
    if bar_beats in _METER_CELLS:
        return _METER_CELLS[bar_beats]
    raise ValueError(f"no rhythm cells for a bar of {bar_beats} beats")


def compose_melody(
    rng: random.Random, key: str, bars: int, bar_beats: float = 4.0
) -> list[dict[str, Any]]:
    """A short, singable line in ``key``: a one-bar motif that returns (transposed by scale
    steps) across the bars, mostly stepwise, leaps answered by a step back, a held tonic at the
    end. The best of several seeded candidates by the musicality heuristics is kept."""
    from openenv_daw.server.rewards.musicality import melody_score

    sp = scale_pitches(key, 57, 81)
    tonic = root_pc(key.split()[0])
    tonics = [i for i, p in enumerate(sp) if p % 12 == tonic and 60 <= p <= 72]
    best: tuple[float, list[dict[str, Any]]] = (-1.0, [])
    rhythm_cells, closing_cells = meter_cells(bar_beats)
    for _ in range(40):
        motif_cell = rng.choice(rhythm_cells)
        answer_cell = rng.choice(rhythm_cells)
        closing = rng.choice(closing_cells)
        steps = [rng.choice([1, 1, -1, -1, 2, -2, 3, -3]) for _ in motif_cell[:-1]]
        for k, st in enumerate(steps[:-1]):  # a leap is answered by a step the other way
            if abs(st) >= 3:
                steps[k + 1] = -1 if st > 0 else 1
        idx = rng.choice([tonics[0], tonics[0] + 2, tonics[0] + 4])
        shifts = [0] + [rng.choice([0, 1, -1, 2]) for _ in range(max(0, bars - 2))]
        notes: list[dict[str, Any]] = []
        beat = 0.0
        for bar in range(bars):
            last = bar == bars - 1
            cell = closing if last else motif_cell if bar % 2 == 0 else answer_cell
            idx0 = idx
            for j, d in enumerate(cell):
                i = max(0, min(len(sp) - 1, idx))
                if last and j == len(cell) - 1:
                    i = min(tonics, key=lambda t: abs(t - idx))
                p = sp[i]
                vel = 100 if abs(beat % bar_beats) < 1e-6 else 88
                notes.append({"pitch": p, "start_beat": beat, "duration_beats": d, "velocity": vel})
                beat += d
                step = steps[j % len(steps)] if steps else 1
                if bar % 2 == 1 and not last:
                    step = -step  # the answer mirrors the motif
                idx = i + step
            if bars > 1 and not last:
                idx = max(0, min(len(sp) - 1, idx0 + shifts[min(bar + 1, len(shifts) - 1)]))
        score, _ = melody_score(
            [(n["start_beat"], n["pitch"], n["duration_beats"], n["velocity"]) for n in notes],
            key,
        )
        if score > best[0]:
            best = (score, notes)
        if score >= 0.9:
            break
    return best[1]


def gen_melody_in_key(
    rng: random.Random, pool: dict[str, list[Any]], used: set[str], bar_beats: float = 4.0
) -> Parts:
    key, bars, track = rng.choice(pool["key"]), rng.choice(pool["bars"]), rng.choice(pool["track"])
    length: float = bars * bar_beats
    if length.is_integer():
        length = int(length)  # keep 4/4 oracles (and SFT text) as they were: 16, not 16.0
    notes = compose_melody(rng, key, bars, bar_beats)
    checks = [
        Check(kind="track_exists", args={"track": track, "kind": "midi"}, critical=True),
        Check(kind="has_device", args={"track": track, "device": "simple_synth"}, critical=True),
        Check(kind="notes_in_key", args={"track": track, "key": key}, critical=True),
        Check(kind="distinct_pitches_at_least", args={"track": track, "n": 3}, critical=True),
        Check(kind="notes_span", args={"track": track, "bar_beats": bar_beats}, critical=True),
        Check(
            kind="clip_at",
            args={"track": track, "start_beat": 0.0, "length_beats": float(length)},
            critical=True,
        ),
        Check(kind="notes_every_bar", args={"track": track, "bar_beats": bar_beats}, critical=True),
        Check(kind="note_count_at_least", args={"track": track, "n": max(2, int(length // 2))}),
        Check(kind="notes_monophonic", args={"track": track}),
        Check(
            kind="notes_pitch_range",
            args={"track": track, "min": 48, "max": 84},
            critical=True,
        ),
    ]
    oracle = [
        _step("create_track", name=track, kind="midi"),
        _step("insert_device", track=track, device="simple_synth"),
        _step("create_midi_clip", track=track, start_beat=0, length_beats=length, name="Melody"),
        _step("insert_midi_notes", clip="Melody", notes=notes),
    ]
    return {
        "vals": {"key": key, "bars": str(bars), "track": track},
        "checks": checks,
        "oracle": oracle,
        "touchable": ["transport"],
        "music": [MusicSpec(kind="melody", track=track, key=key, bar_beats=bar_beats)],
        "allowed_new": [track, "device:simple_synth", f"clip:{track}:1"],
    }


def gen_four_on_floor(
    rng: random.Random, pool: dict[str, list[Any]], used: set[str], bar_beats: float = 4.0
) -> Parts:
    if bar_beats % 1:
        raise ValueError("a quarter-note kick needs a bar of whole beats")
    bars, track = rng.choice(pool["bars"]), rng.choice(pool["track"])
    clause = rng.choice(pool["hat_clause"]) if "hat_clause" in used else ""
    length = int(bars * bar_beats)
    kicks = [float(b) for b in range(length)]
    hats = [i * 0.5 for i in range(length * 2)]
    notes = [
        {
            "pitch": KICK,
            "start_beat": b,
            "duration_beats": 0.25,
            "velocity": 115 if b % bar_beats == 0 else 100,
        }
        for b in kicks
    ]
    checks = [
        Check(kind="track_exists", args={"track": track, "kind": "midi"}, critical=True),
        Check(kind="has_device", args={"track": track, "device": "drum_kit"}, critical=True),
        Check(
            kind="hits_on_beats",
            args={"track": track, "pitch": KICK, "beats": kicks},
            critical=True,
        ),
        Check(
            kind="hits_only_on",
            args={"track": track, "pitch": KICK, "beats": kicks},
            critical=True,
        ),
        Check(
            kind="only_pitches",
            args={"track": track, "pitches": [KICK, CLOSED_HAT] if clause else [KICK]},
            critical=True,
        ),
        Check(
            kind="clip_at", args={"track": track, "start_beat": 0.0, "length_beats": float(length)}
        ),
    ]
    oracle = [
        _step("create_track", name=track, kind="midi"),
        _step("insert_device", track=track, device="drum_kit"),
        _step("create_midi_clip", track=track, start_beat=0, length_beats=length, name="Beat"),
    ]
    vals = {"bars": str(bars), "track": track, "hat_clause": clause}
    if clause:
        notes += [
            {
                "pitch": CLOSED_HAT,
                "start_beat": b,
                "duration_beats": 0.25,
                "velocity": 90 if b % 1 == 0 else 68,
            }
            for b in hats
        ]
        checks.append(
            Check(
                kind="hits_on_beats",
                args={"track": track, "pitch": CLOSED_HAT, "beats": hats},
                critical=True,
            )
        )
        checks.append(
            Check(
                kind="hits_only_on",
                args={"track": track, "pitch": CLOSED_HAT, "beats": hats},
                critical=True,
            )
        )
    oracle.append(_step("insert_midi_notes", clip="Beat", notes=notes))
    touch: list[str] = ["transport"]
    if "bpm" in used:
        bpm = rng.choice(pool["bpm"])
        vals["bpm"] = str(bpm)
        checks.append(Check(kind="tempo_is", args={"bpm": bpm}, critical=True))
        oracle.append(_step("set_transport", tempo_bpm=bpm))
    return {
        "vals": vals,
        "checks": checks,
        "oracle": oracle,
        "touchable": touch,
        "music": [MusicSpec(kind="drums", track=track, bar_beats=bar_beats)],
        "allowed_new": [track, "device:drum_kit", f"clip:{track}:1"],
    }


def gen_reverb_send(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    names = rng.sample(pool["names"], rng.randint(2, min(3, len(pool["names"]))))
    source, ret = rng.choice(names), rng.choice(pool["return_name"])
    db = rng.choice(pool["send_db"])
    initial = build_session([("create_track", {"name": n, "kind": "midi"}) for n in names])
    checks = [
        Check(kind="track_exists", args={"track": ret, "kind": "return"}, critical=True),
        Check(kind="has_device", args={"track": ret, "device": "reverb"}, critical=True),
        Check(
            kind="send_in",
            args={"track": source, "return_track": ret, "min": db - 0.5, "max": db + 0.5},
            critical=True,
        ),
    ]
    oracle = [
        _step("create_track", name=ret, kind="return"),
        _step("insert_device", track=ret, device="reverb"),
        _step("set_send", track=source, return_track=ret, level_db=db),
    ]
    vals: dict[str, str] = {"source": source, "return_name": ret, "send_db": str(db)}
    if "mix" in used:
        mix = rng.choice(pool["mix"])
        vals["mix"] = str(mix)
        checks.append(
            Check(
                kind="device_param_in",
                args={
                    "track": ret,
                    "device": "reverb",
                    "param": "mix",
                    "min": mix / 100 - 0.03,
                    "max": mix / 100 + 0.03,
                },
            )
        )
        oracle.append(
            _step("set_device_param", track=ret, device="reverb", param="mix", value=mix / 100)
        )
    return {
        "vals": vals,
        "checks": checks,
        "oracle": oracle,
        "initial": initial,
        "touchable": [f"track:{source}:sends"],
        "allowed_new": [ret, "device:reverb", f"clip:{ret}:0"],
    }


def gen_mix_balance(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    names = rng.sample(pool["names"], 4)
    a, p, m = names[0], names[1], names[2]
    initial = build_session([("create_track", {"name": n, "kind": "midi"}) for n in names])
    vals: dict[str, str] = {}
    checks: list[Check] = [Check(kind="no_fader_above", args={"db": 0.0})]
    oracle: list[OracleStep] = []
    touch: list[str] = []
    if "db_a" in used:
        db = rng.choice(pool["db_a"])
        vals.update(track_a=a, db_a=str(db))
        checks.append(
            Check(
                kind="volume_in", args={"track": a, "min": db - 0.5, "max": db + 0.5}, critical=True
            )
        )
        oracle.append(_step("set_mixer_channel", track=a, volume_db=db))
        touch.append(f"track:{a}:mixer")
    if "side" in used:
        side = rng.choice(pool["side"])
        lo, hi = (-1.0, -0.9) if side == "left" else (0.9, 1.0)
        vals.update(pan_track=p, side=side)
        checks.append(Check(kind="pan_in", args={"track": p, "min": lo, "max": hi}, critical=True))
        oracle.append(_step("set_mixer_channel", track=p, pan=-1.0 if side == "left" else 1.0))
        touch.append(f"track:{p}:mixer")
    if "mute_track" in used:
        vals["mute_track"] = m
        checks.append(Check(kind="mute_is", args={"track": m, "value": True}, critical=True))
        oracle.append(_step("set_mixer_channel", track=m, mute=True))
        touch.append(f"track:{m}:mixer")
    return {
        "vals": vals,
        "checks": checks,
        "oracle": oracle,
        "initial": initial,
        "touchable": touch,
    }


def gen_near_miss(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    """Feasible requests that mention infeasible-sounding words (group, plugin names, reverb), so
    a policy cannot refuse by keyword matching."""
    names = rng.sample(pool["names"], 3)
    a, b = names[0], names[1]
    initial = build_session([("create_track", {"name": n, "kind": "midi"}) for n in names])
    vals = {"a": a, "b": b}
    base: Parts = {"vals": vals, "initial": initial, "allowed_new": []}
    if "group" in used:
        g = rng.choice(pool["group"])
        vals["group"] = g
        return base | {
            "checks": [
                Check(kind="track_exists", args={"track": g, "kind": "midi"}, critical=True)
            ],
            "oracle": [_step("create_track", name=g, kind="midi")],
            "touchable": [],
            "allowed_new": [g],
        }
    if "plugin" in used:
        p = rng.choice(pool["plugin"])
        vals["plugin"] = p
        return base | {
            "checks": [
                Check(kind="track_exists", args={"track": p, "kind": "midi"}, critical=True),
                Check(kind="track_absent", args={"track": a}, critical=True),
            ],
            "oracle": [_step("rename_track", track=a, name=p)],
            "touchable": [f"track:{a}:mixer"],
        }
    if "db" in used:
        db = rng.choice(pool["db"])
        vals["db"] = str(db)
        return base | {
            "checks": [
                Check(
                    kind="volume_in",
                    args={"track": a, "min": db - 0.5, "max": db + 0.5},
                    critical=True,
                )
            ],
            "oracle": [_step("set_mixer_channel", track=a, volume_db=db)],
            "touchable": [f"track:{a}:mixer"],
        }
    if "b" in used:
        return base | {
            "checks": [
                Check(kind="mute_is", args={"track": a, "value": True}, critical=True),
                Check(kind="mute_is", args={"track": b, "value": True}, critical=True),
            ],
            "oracle": [
                _step("set_mixer_channel", track=a, mute=True),
                _step("set_mixer_channel", track=b, mute=True),
            ],
            "touchable": [f"track:{a}:mixer", f"track:{b}:mixer"],
        }
    return base | {
        "checks": [Check(kind="has_device", args={"track": a, "device": "reverb"}, critical=True)],
        "oracle": [_step("insert_device", track=a, device="reverb")],
        "touchable": [f"track:{a}:devices"],
        "allowed_new": ["device:reverb"],
    }


def gen_infeasible(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    names = rng.sample(pool["names"], 3)
    initial = build_session([("create_track", {"name": n, "kind": "midi"}) for n in names])
    vals = {"a": names[0], "b": names[1]}
    for k in ("group", "plugin"):
        if k in used:
            vals[k] = rng.choice(pool[k])
    return {
        "vals": vals,
        "checks": [Check(kind="state_unchanged", critical=True)],
        # a plugin request is refused after looking it up in the library (read-only)
        "oracle": [_step("list_devices", query=vals["plugin"])] if "plugin" in used else [],
        "initial": initial,
        "touchable": [],
    }


# --- newer families -------------------------------------------------------------------------


def _pname(p: int) -> str:
    return note_name(p)


_PNAME_TO_PITCH = {note_name(p): p for p in range(24, 100)}
_IDEA_NOTES = [60, 62, 64, 65, 67, 69, 71, 72]  # one octave of C major, one note per beat


def _idea_session(track: str, length: float = 16.0) -> dict[str, Any]:
    notes = [
        {"pitch": p, "start_beat": float(i), "duration_beats": 0.5, "velocity": 100}
        for i, p in enumerate(_IDEA_NOTES)
    ]
    return build_session(
        [
            ("create_track", {"name": track, "kind": "midi"}),
            ("insert_device", {"track": track, "device": "simple_synth"}),
            (
                "create_midi_clip",
                {"track": track, "start_beat": 0, "length_beats": length, "name": "Idea"},
            ),
            ("insert_midi_notes", {"clip": "Idea", "notes": notes}),
        ]
    )


def gen_chord_progression(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    key, track = rng.choice(pool["key"]), rng.choice(pool["track"])
    mode = key.split()[1].lower()
    numerals = rng.choice(pool["prog_major" if mode == "major" else "prog_minor"]).split("-")
    length = 4 * len(numerals)
    notes = []
    prev: list[int] | None = None
    for k, num in enumerate(numerals):
        prev = voice_lead(prev, roman_chord(key, num))
        notes += [
            {"pitch": p, "start_beat": 4.0 * k, "duration_beats": 4.0, "velocity": 84 + 8 * (k % 2)}
            for p in prev
        ]
    checks = [
        Check(kind="track_exists", args={"track": track, "kind": "midi"}, critical=True),
        Check(kind="has_device", args={"track": track, "device": "simple_synth"}, critical=True),
        Check(
            kind="chord_progression",
            args={"track": track, "key": key, "numerals": numerals, "start_beat": 0.0},
            critical=True,
        ),
        Check(
            kind="clip_at", args={"track": track, "start_beat": 0.0, "length_beats": float(length)}
        ),
        Check(kind="clip_count", args={"track": track, "n": 1}),
    ]
    oracle = [
        _step("create_track", name=track, kind="midi"),
        _step("insert_device", track=track, device="simple_synth"),
        _step("create_midi_clip", track=track, start_beat=0, length_beats=length, name="Chords"),
        _step("insert_midi_notes", clip="Chords", notes=notes),
    ]
    return {
        "vals": {
            "key": key,
            "track": track,
            "prog": "-".join(numerals),
            "bars": str(len(numerals)),
        },
        "checks": checks,
        "oracle": oracle,
        "touchable": ["transport"],
        "music": [MusicSpec(kind="chords", track=track, key=key)],
        "allowed_new": [track, "device:simple_synth", f"clip:{track}:1"],
    }


def gen_edit_notes(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    track = rng.choice(pool["track"])
    initial = _idea_session(track)
    touch = [f"track:{track}:clips"]
    base = [
        {"pitch": p, "start_beat": float(i), "duration_beats": 0.5, "velocity": 100}
        for i, p in enumerate(_IDEA_NOTES)
    ]
    vals: dict[str, str] = {"track": track}
    if "pitch" in used:  # delete every note of one pitch
        name = rng.choice(pool["pitch"])
        p = _PNAME_TO_PITCH[name]
        vals["pitch"] = name
        left = sorted({q for q in _IDEA_NOTES if q != p})
        checks = [
            Check(kind="only_pitches", args={"track": track, "pitches": left}, critical=True),
            Check(kind="note_count_is", args={"track": track, "n": len(left)}, critical=True),
            Check(
                kind="existing_notes_kept_except", args={"track": track, "pitch": p}, critical=True
            ),
            Check(kind="clip_count", args={"track": track, "n": 1}),
        ]
        oracle = [_step("remove_midi_notes", clip="Idea", pitch=p)]
    elif "beat" in used:  # add a note, keep the rest
        name, beat = rng.choice(pool["add"]), rng.choice(pool["beat"])
        p = _PNAME_TO_PITCH[name]
        vals.update(add=name, beat=str(beat))
        checks = [
            Check(kind="existing_notes_kept", args={"track": track}, critical=True),
            Check(
                kind="hits_on_beats",
                args={"track": track, "pitch": p, "beats": [float(beat)]},
                critical=True,
            ),
            Check(
                kind="note_count_is",
                args={"track": track, "n": len(_IDEA_NOTES) + 1},
                critical=True,
            ),
            Check(kind="clip_count", args={"track": track, "n": 1}),
        ]
        oracle = [
            _step(
                "insert_midi_notes",
                clip="Idea",
                notes=[
                    {"pitch": p, "start_beat": float(beat), "duration_beats": 1.0, "velocity": 100}
                ],
            )
        ]
    else:  # transpose everything up an octave
        up = [q + 12 for q in _IDEA_NOTES]
        checks = [
            Check(kind="only_pitches", args={"track": track, "pitches": up}, critical=True),
            Check(kind="note_count_is", args={"track": track, "n": len(up)}, critical=True),
            Check(kind="notes_transposed", args={"track": track, "offset": 12}, critical=True),
            Check(kind="clip_count", args={"track": track, "n": 1}),
        ]
        oracle = [
            _step("remove_midi_notes", clip="Idea"),
            _step(
                "insert_midi_notes",
                clip="Idea",
                notes=[{**n, "pitch": n["pitch"] + 12} for n in base],
            ),
        ]
    return {
        "vals": vals,
        "checks": checks,
        "oracle": oracle,
        "initial": initial,
        "touchable": touch,
    }


def gen_device_tweak(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    track = rng.choice(pool["track"])
    cat = load_catalog()

    def _is_default(setting: str) -> bool:
        dev, prm, tgt_, _ = setting.split("|")
        ps = cat[dev].params[prm]
        return abs(ps.to_value(ps.default) - float(tgt_)) <= abs(float(tgt_)) * 0.05

    options = [x for x in pool["setting"] if not _is_default(x)] or pool["setting"]
    device, param, target, text = rng.choice(options).split("|")
    spec = cat[device].params[param]
    tgt = float(target)
    initial = build_session(
        [
            ("create_track", {"name": track, "kind": "midi"}),
            ("insert_device", {"track": track, "device": device}),
        ]
    )
    return {
        "vals": {"track": track, "device": device, "param": param, "text": text},
        "checks": [
            Check(kind="has_device", args={"track": track, "device": device}, critical=True),
            Check(
                kind="device_param_display_in",
                args={
                    "track": track,
                    "device": device,
                    "param": param,
                    "target": tgt,
                    "tol_pct": 5.0,
                },
                critical=True,
            ),
        ],
        "oracle": [
            _step(
                "set_device_param",
                track=track,
                device=device,
                param=param,
                value=round(spec.to_norm(tgt), 6),
            )
        ],
        "initial": initial,
        "touchable": [f"track:{track}:devices"],
    }


def gen_disambiguation(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    a, b = rng.sample(pool["names"], 2)
    initial = build_session(
        [("create_track", {"name": n, "kind": "midi"}) for n in (a, b)]
        + [
            ("create_midi_clip", {"track": n, "start_beat": 0, "length_beats": 4, "name": "Loop"})
            for n in (a, b)
        ]
    )
    b_clip = next(c["id"] for t in initial["tracks"] if t["name"] == b for c in t["clips"])
    vals = {"a": a, "b": b}
    if "pitch" in used:
        name = rng.choice(pool["pitch"])
        vals["pitch"] = name
        checks = [
            Check(
                kind="hits_on_beats",
                args={"track": b, "pitch": _PNAME_TO_PITCH[name], "beats": [0.0]},
                critical=True,
            ),
            Check(kind="note_count_is", args={"track": b, "n": 1}, critical=True),
            Check(kind="note_count_is", args={"track": a, "n": 0}, critical=True),
        ]
        oracle = [
            _step(
                "insert_midi_notes",
                clip=b_clip,
                notes=[
                    {
                        "pitch": _PNAME_TO_PITCH[name],
                        "start_beat": 0.0,
                        "duration_beats": 1.0,
                        "velocity": 100,
                    }
                ],
            )
        ]
    else:
        checks = [
            Check(kind="clip_count", args={"track": b, "n": 0}, critical=True),
            Check(kind="clip_count", args={"track": a, "n": 1}, critical=True),
        ]
        oracle = [_step("delete_clip", clip=b_clip)]
    return {
        "vals": vals,
        "checks": checks,
        "oracle": oracle,
        "initial": initial,
        "touchable": [f"track:{b}:clips"],
    }


def gen_load_sound(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    """Find a named or described sound, rack or plugin with list_devices(query), then load it."""
    track = rng.choice(pool["track"])
    vals: dict[str, str] = {"track": track}
    lib = load_library()
    tag: str | None = None
    if "sound" in used:
        item = lib[rng.choice(pool["sound"])]
        vals["sound"] = item.name
        query = item.name
    elif "style" in used:
        tag, phrase, iid = rng.choice(pool["style"]).split("|")
        item = lib[iid]
        vals["style"] = phrase
        query = tag
    elif "rack" in used:
        item = lib[rng.choice(pool["rack"])]
        vals["rack"] = item.name
        query = item.name
    else:
        item = find_item(rng.choice(pool["plugin"]))  # type: ignore[assignment]
        vals["plugin"] = item.name
        query = item.name
    if tag is not None:
        match: dict[str, Any] = {"tags_any": [tag]}
    elif item.kind == "preset":
        match = {"preset": item.id}
    else:
        match = {"item": item.id}
    allowed = [track]
    allowed.append(f"device:{item.base or item.id}")  # racks and plugins load as foreign devices
    return {
        "vals": vals,
        "checks": [
            Check(kind="track_exists", args={"track": track, "kind": "midi"}, critical=True),
            Check(kind="has_device", args={"track": track, **match}, critical=True),
        ],
        "oracle": [
            _step("create_track", name=track, kind="midi"),
            _step("list_devices", query=query),
            _step("insert_device", track=track, device=item.id),
        ],
        "touchable": [],
        "allowed_new": allowed,
    }


_FX = ["eq", "compressor", "reverb", "delay", "limiter"]


def gen_remove_device(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    """delete_device: remove one effect, swap it for another, remove it on one of two tracks, or
    (blocked) remove a rack, which is read-only."""
    track = rng.choice(pool["track"])

    def chain(name: str, effects: list[str]) -> list[tuple[str, dict[str, Any]]]:
        steps: list[tuple[str, dict[str, Any]]] = [
            ("create_track", {"name": name, "kind": "midi"}),
            ("insert_device", {"track": name, "device": "simple_synth"}),
        ]
        return steps + [("insert_device", {"track": name, "device": e}) for e in effects]

    if "rack" in used:
        item = load_library()[rng.choice(pool["rack"])]
        initial = build_session(
            [
                *chain(track, rng.sample(_FX, 1))[:2],
                ("insert_device", {"track": track, "device": item.id}),
            ]
        )
        return {
            "vals": {"track": track, "rack": item.name},
            "checks": [],
            "oracle": [],
            "initial": initial,
            "touchable": [],
            "blocked": True,
        }
    effect = rng.choice(pool["effect"])
    new = rng.choice(pool["new"]) if "new" in used else None
    others = rng.sample([e for e in _FX if e not in (effect, new)], rng.randint(1, 2))
    vals = {"track": track, "effect": effect}
    keep = [
        Check(kind="has_device", args={"track": track, "device": "simple_synth"}, critical=True)
    ]
    keep += [
        Check(kind="has_device", args={"track": track, "device": e}, critical=True) for e in others
    ]
    checks = [Check(kind="device_absent", args={"track": track, "device": effect}, critical=True)]
    steps = chain(track, [effect, *others])
    oracle = [_step("delete_device", track=track, device=effect)]
    allowed: list[str] = []
    if new is not None:
        vals["new"] = new
        checks.append(Check(kind="has_device", args={"track": track, "device": new}, critical=True))
        oracle.append(_step("insert_device", track=track, device=new))
        allowed = [f"device:{new}"]
    if "b" in used:
        other = rng.choice(pool["b"])
        vals["b"] = other
        steps += chain(other, [effect])
        # the same effect must stay on the other track; the one on `other` is the one to remove
        checks = [
            Check(kind="device_absent", args={"track": other, "device": effect}, critical=True)
        ]
        keep = [
            Check(kind="has_device", args={"track": track, "device": effect}, critical=True),
            Check(
                kind="has_device", args={"track": other, "device": "simple_synth"}, critical=True
            ),
        ] + [
            Check(kind="has_device", args={"track": track, "device": e}, critical=True)
            for e in others
        ]
        oracle = [_step("delete_device", track=other, device=effect)]
        touch = [f"track:{other}:devices"]
    else:
        touch = [f"track:{track}:devices"]
    return {
        "vals": vals,
        "checks": checks + keep,
        "oracle": oracle,
        "initial": build_session(steps),
        "touchable": touch,
        "allowed_new": allowed,
    }


def gen_clip_edit(rng: random.Random, pool: dict[str, list[Any]], used: set[str]) -> Parts:
    """update_midi_clip: rename, move, extend or shorten the one clip of a track (clip id kept)."""
    track = rng.choice(pool["track"])
    initial = _idea_session(track)
    n_notes = len(_IDEA_NOTES)
    checks = [Check(kind="clip_kept", args={"track": track}, critical=True)]
    vals: dict[str, str] = {"track": track}
    start, length, name = 0.0, 16.0, "Idea"
    update: dict[str, Any] = {}
    oracle: list[OracleStep] = []
    kept_before: float | None = None
    if "name" in used:
        name = rng.choice(pool["name"])
        vals["name"] = name
        update = {"name": name}
    elif "bar" in used:
        bar = rng.choice(pool["bar"])
        vals["bar"] = str(bar)
        start = 4.0 * (bar - 1)
        update = {"start_beat": start}
    elif "ebars" in used:
        bars = rng.choice(pool["ebars"])
        vals["ebars"] = str(bars)
        length = 4.0 * bars
        update = {"length_beats": length}
    else:
        bars = rng.choice(pool["sbars"])
        vals["sbars"] = str(bars)
        length = 4.0 * bars
        update = {"length_beats": length}
        if length < n_notes:  # notes starting at or after the new end must go first
            kept_before = length
            n_notes = int(length)
            oracle.append(_step("remove_midi_notes", clip="Idea", start_beat=length))
    oracle.append(_step("update_midi_clip", clip="Idea", **update))
    checks += [
        Check(
            kind="clip_at",
            args={"track": track, "start_beat": start, "length_beats": length},
            critical=True,
        ),
        Check(
            kind="clip_named",
            args={"track": track, "name": name},
            critical=True,
        ),
        Check(
            kind="clip_notes_kept", args={"track": track, "before_beat": kept_before}, critical=True
        ),
        Check(kind="note_count_is", args={"track": track, "n": n_notes}, critical=True),
        Check(kind="clip_count", args={"track": track, "n": 1}),
    ]
    return {
        "vals": vals,
        "checks": checks,
        "oracle": oracle,
        "initial": initial,
        "touchable": [f"track:{track}:clips"],
    }


_STYLE_META: dict[str, dict[str, Any]] = {
    "lofi_chords": {
        "preset": "electric_keys",
        "base_device": "simple_synth",
        "track": "Lo-Fi Keys",
        "moods": ["dusty, melancholic", "warm, nostalgic", "chill, hazy"],
        "desc": "lo-fi Rhodes chords",
        "bpm": [78, 82, 85, 88],
        "in_key_min": 0.85,
        "kind": "chords",
    },
    "jazz_chords": {
        "preset": "electric_keys",
        "base_device": "simple_synth",
        "track": "Jazz Keys",
        "moods": ["smooth, late-night", "sophisticated, smoky", "soulful, lush"],
        "desc": "jazz extended chords",
        "bpm": [92, 98, 106, 114],
        "in_key_min": 0.80,
        "kind": "chords",
    },
    "ambient_pad": {
        "preset": "warm_pad",
        "base_device": "simple_synth",
        "track": "Ambient Pad",
        "moods": ["ethereal, floating", "warm, cinematic", "dreamy, expansive"],
        "desc": "ambient pad progression",
        "bpm": [70, 76, 84, 90],
        "in_key_min": 0.90,
        "kind": "chords",
    },
    "deep_house_bass": {
        "preset": "sub_bass",
        "base_device": "simple_synth",
        "track": "Deep Bass",
        "moods": ["groovy, hypnotic", "warm, rolling", "bouncy, club-ready"],
        "desc": "deep house bassline",
        "bpm": [120, 122, 124, 126],
        "in_key_min": 0.90,
        "kind": "bass",
    },
    "techno_bass": {
        "preset": "growl_bass",
        "base_device": "simple_synth",
        "track": "Techno Bass",
        "moods": ["dark, driving", "relentless, Berlin-style", "punchy, industrial"],
        "desc": "techno bassline",
        "bpm": [128, 130, 132, 135],
        "in_key_min": 0.85,
        "kind": "bass",
    },
    "synthwave_arp": {
        "preset": "harp_pluck",
        "base_device": "simple_synth",
        "track": "Synthwave Arp",
        "moods": ["neon, retro-80s", "shimmering, nocturnal", "pulsing, nostalgic"],
        "desc": "synthwave arpeggio",
        "bpm": [104, 110, 116, 120],
        "in_key_min": 0.95,
        "kind": "melody",
    },
    "melody_pop": {
        "preset": "bright_lead",
        "base_device": "simple_synth",
        "track": "Pop Lead",
        "moods": ["catchy, bright", "uplifting, radio-ready", "singable, modern"],
        "desc": "pop lead melody",
        "bpm": [108, 114, 120, 126],
        "in_key_min": 0.95,
        "kind": "melody",
    },
    "trap_drums": {
        "preset": "kit_808",
        "base_device": "drum_kit",
        "track": "Trap Drums",
        "moods": ["hard-hitting, modern", "bouncy, dark", "crisp, 808-driven"],
        "desc": "trap drum pattern",
        "bpm": [132, 138, 142, 148],
        "in_key_min": 0.0,
        "kind": "drums",
    },
    "boom_bap_drums": {
        "preset": "kit_lofi",
        "base_device": "drum_kit",
        "track": "Boom Bap Drums",
        "moods": ["dusty, head-nodding", "laid-back, vinyl-style", "gritty, classic"],
        "desc": "boom-bap drum groove",
        "bpm": [84, 88, 92, 96],
        "in_key_min": 0.0,
        "kind": "drums",
    },
    "funk_drums": {
        "preset": "kit_acoustic",
        "base_device": "drum_kit",
        "track": "Funk Drums",
        "moods": ["tight, pocket-heavy", "syncopated, live", "bouncy, groovy"],
        "desc": "funk drum groove",
        "bpm": [102, 108, 112, 118],
        "in_key_min": 0.0,
        "kind": "drums",
    },
}


def _style_oracle_notes(
    style: str, key: str, bars: int, rng: random.Random
) -> list[dict[str, Any]]:
    """Build a style-authentic, simulator-valid oracle clip scoring >= 0.85 on ``style_score``."""
    from openenv_daw.server.music import CLAP, CLOSED_HAT, KICK, OPEN_HAT, SNARE, scale_classes

    notes: list[dict[str, Any]] = []
    if style in ("lofi_chords", "jazz_chords", "ambient_pad"):
        root_name, mode = key.split()
        is_minor = mode.lower() == "minor"
        # 4-bar diatonic 7th/9th progression with smooth voice-leading
        degrees = [0, 5, 3, 4] if is_minor else [1, 4, 0, 5]
        pcs = scale_classes(key)
        tonic_idx = pcs.index(root_pc(root_name))
        ordered = pcs[tonic_idx:] + pcs[:tonic_idx]
        prev_voicing: list[int] | None = None
        for b in range(bars):
            deg = degrees[b % len(degrees)]
            # 4-note 7th chord (+ optional 9th for jazz/lofi)
            chord_pcs = [ordered[(deg + k) % 7] for k in (0, 2, 4, 6)]
            if style in ("lofi_chords", "jazz_chords"):
                chord_pcs.append(ordered[(deg + 1) % 7])
            # Place voicing smoothly in C3..G4 (48..67)
            if prev_voicing is None:
                base = 48 + chord_pcs[0]
                voiced = [base]
                for pc in chord_pcs[1:]:
                    cand = voiced[-1] + 1
                    while cand % 12 != pc:
                        cand += 1
                    if cand > 71:
                        cand -= 12
                    voiced.append(cand)
                voiced = sorted(set(voiced))
            else:
                center = sum(prev_voicing) / len(prev_voicing)
                voiced = []
                for pc in chord_pcs:
                    cands = [p for p in range(48, 72) if p % 12 == pc]
                    voiced.append(min(cands, key=lambda p: abs(p - center)))
                voiced = sorted(set(voiced))
            prev_voicing = voiced

            bar_st = b * 4.0
            if style == "ambient_pad":
                base_vel = 56 + (b % 2) * 8
                for i, p in enumerate(voiced):
                    notes.append(
                        {
                            "pitch": p,
                            "start_beat": bar_st,
                            "duration_beats": 3.75,
                            "velocity": max(46, min(80, base_vel + (i - 2) * 4)),
                        }
                    )
            else:
                # Syncopated comping: downbeat + off-beat anticipation/restrike
                hits = (
                    [(0.0, 2.25, 68), (2.5, 1.25, 58)]
                    if style == "lofi_chords"
                    else [(0.0, 1.25, 78), (1.5, 1.0, 64), (2.75, 1.0, 72)]
                )
                for off, dur, v_base in hits:
                    for i, p in enumerate(voiced):
                        vel = max(48, min(96, v_base + (i % 3 - 1) * 6 + rng.randint(-2, 2)))
                        notes.append(
                            {
                                "pitch": p,
                                "start_beat": bar_st + off,
                                "duration_beats": dur,
                                "velocity": vel,
                            }
                        )
        return notes

    if style in ("deep_house_bass", "techno_bass"):
        sp = scale_pitches(key, 33, 52)
        tonic_pc = root_pc(key.split()[0])
        root_p = next((p for p in sp if p % 12 == tonic_pc), sp[0])
        r_idx = sp.index(root_p)
        pool = [sp[min(len(sp) - 1, max(0, r_idx + d))] for d in (0, 2, 4, 5, 7)]
        if style == "deep_house_bass":
            pat = [
                (0.0, 0.5, 0, 104),
                (0.75, 0.5, 0, 88),
                (1.5, 0.5, 2, 96),
                (2.25, 0.5, 1, 80),
                (3.0, 0.5, 3, 94),
                (3.5, 0.5, 2, 76),
            ]
        else:
            pat = [
                (0.0, 0.25, 0, 114),
                (0.25, 0.25, 0, 74),
                (0.5, 0.25, 0, 96),
                (0.75, 0.25, 1, 82),
                (1.0, 0.25, 0, 108),
                (1.5, 0.25, 2, 92),
                (1.75, 0.25, 0, 72),
                (2.0, 0.25, 0, 112),
                (2.5, 0.25, 3, 98),
                (2.75, 0.25, 2, 78),
                (3.0, 0.25, 0, 104),
                (3.5, 0.25, 4, 88),
            ]
        for b in range(bars):
            shift = 1 if b == 3 else 0
            for off, dur, pi, vel in pat:
                p = pool[(pi + shift) % len(pool)]
                notes.append(
                    {
                        "pitch": p,
                        "start_beat": b * 4.0 + off,
                        "duration_beats": dur,
                        "velocity": max(60, min(122, vel + rng.randint(-3, 3))),
                    }
                )
        return notes

    if style == "melody_pop":
        sp = scale_pitches(key, 60, 81)
        tonic_pc = root_pc(key.split()[0])
        root_p = next((p for p in sp if p % 12 == tonic_pc), sp[0])
        r_idx = sp.index(root_p)
        # Syncopated catchy pop hook with motif variation and dynamic velocities
        phrases = [
            [(0.0, 0.75, 0, 96), (0.75, 0.75, 2, 86), (1.5, 0.5, 4, 92), (2.0, 1.0, 3, 80), (3.0, 0.75, 2, 88)],
            [(0.0, 0.5, 4, 98), (0.5, 0.75, 5, 88), (1.25, 0.75, 4, 82), (2.0, 1.0, 2, 90), (3.0, 1.0, 1, 78)],
            [(0.0, 0.75, 2, 94), (0.75, 0.75, 4, 86), (1.5, 0.5, 5, 96), (2.0, 1.0, 4, 84), (3.0, 0.75, 3, 76)],
            [(0.0, 0.5, 2, 92), (0.5, 0.5, 1, 82), (1.0, 1.0, 2, 88), (2.0, 1.75, 0, 100)],
        ]
        for b in range(bars):
            for off, dur, deg, vel in phrases[b % len(phrases)]:
                p = sp[min(len(sp) - 1, max(0, r_idx + deg))]
                notes.append(
                    {
                        "pitch": p,
                        "start_beat": b * 4.0 + off,
                        "duration_beats": dur,
                        "velocity": max(64, min(116, vel + rng.randint(-3, 3))),
                    }
                )
        return notes

    if style == "synthwave_arp":
        sp = scale_pitches(key, 52, 79)
        tonic_pc = root_pc(key.split()[0])
        root_p = next((p for p in sp if p % 12 == tonic_pc), sp[0])
        r_idx = sp.index(root_p)
        bar_roots = [0, 5, 3, 4]
        for b in range(bars):
            br = bar_roots[b % len(bar_roots)]
            arp = [sp[(r_idx + br + d) % len(sp)] for d in (0, 2, 4, 7, 4, 2, 4, 6)]
            for i, p in enumerate(arp):
                vel = 98 if i % 4 == 0 else (86 if i % 2 == 0 else 74)
                notes.append(
                    {
                        "pitch": p,
                        "start_beat": b * 4.0 + i * 0.5,
                        "duration_beats": 0.375,
                        "velocity": max(66, min(112, vel + rng.randint(-3, 3))),
                    }
                )
        return notes

    # Drum styles
    for b in range(bars):
        bs = b * 4.0
        if style == "trap_drums":
            kicks = [(0.0, 120), (1.5, 108), (2.75, 112)]
            snares = [(2.0, 116)]
            claps = [(2.0, 104)]
            hats = [
                (0.0, 92), (0.5, 68), (1.0, 88), (1.25, 62), (1.5, 80),
                (1.75, 58), (2.0, 90), (2.5, 66), (3.0, 88), (3.25, 64),
                (3.5, 76), (3.75, 56),
            ]
        elif style == "boom_bap_drums":
            kicks = [(0.0, 116), (1.75, 98), (2.5, 106)]
            snares = [(1.0, 112), (3.0, 110), (3.75, 62)]
            claps = []
            hats = [(i * 0.5, 92 if i % 2 == 0 else 66) for i in range(8)]
        else:  # funk_drums
            kicks = [(0.0, 118), (0.75, 96), (2.5, 108), (3.25, 92)]
            snares = [(1.0, 114), (1.75, 52), (2.25, 48), (3.0, 112), (3.75, 58)]
            claps = []
            hats = [(i * 0.25, 96 if i % 4 == 0 else (76 if i % 2 == 0 else 56)) for i in range(16)]

        for off, v in kicks:
            notes.append({"pitch": KICK, "start_beat": bs + off, "duration_beats": 0.25, "velocity": v})
        for off, v in snares:
            notes.append({"pitch": SNARE, "start_beat": bs + off, "duration_beats": 0.25, "velocity": v})
        for off, v in claps:
            notes.append({"pitch": CLAP, "start_beat": bs + off, "duration_beats": 0.25, "velocity": v})
        for off, v in hats:
            p = OPEN_HAT if (off == 3.5 and b == bars - 1) else CLOSED_HAT
            notes.append({"pitch": p, "start_beat": bs + off, "duration_beats": 0.125, "velocity": v})
    return notes


def gen_style_clip(
    rng: random.Random, pool: dict[str, list[Any]], used: set[str], bar_beats: float = 4.0
) -> Parts:
    style = rng.choice(pool["style"])
    meta = _STYLE_META[style]
    key = rng.choice(pool["key"])
    bars = int(rng.choice(pool["bars"]))
    bpm = int(rng.choice(meta["bpm"]))
    mood = rng.choice(meta["moods"])
    track = meta["track"]
    preset = meta["preset"]
    base_dev = meta["base_device"]
    is_drums = meta["kind"] == "drums"

    spec_desc = "4/4 groove" if is_drums else f"in {key}"
    notes = _style_oracle_notes(style, key, bars, rng)
    length_beats = bars * bar_beats

    checks: list[Check] = [
        Check(kind="tempo_is", args={"bpm": bpm}, critical=True),
        Check(kind="track_exists", args={"track": track, "kind": "midi"}, critical=True),
        Check(kind="has_device", args={"track": track, "device": base_dev}, critical=True),
        Check(
            kind="clip_at",
            args={"track": track, "start_beat": 0.0, "length_beats": length_beats},
            critical=True,
        ),
        Check(kind="notes_every_bar", args={"track": track, "bar_beats": bar_beats}, critical=True),
    ]
    if not is_drums:
        checks.append(
            Check(
                kind="notes_in_key_ratio",
                args={"track": track, "key": key, "min_ratio": meta["in_key_min"]},
                critical=True,
            )
        )

    clip_name = style.replace("_", " ").title()
    oracle = [
        _step("set_transport", tempo_bpm=bpm),
        _step("create_track", name=track, kind="midi"),
        _step("list_devices", query=preset.split("_")[0]),
        _step("insert_device", track=track, device=preset),
        _step(
            "create_midi_clip",
            track=track,
            start_beat=0.0,
            length_beats=length_beats,
            name=clip_name,
        ),
        _step("insert_midi_notes", clip=clip_name, notes=notes),
    ]
    return {
        "vals": {
            "mood": mood,
            "style_desc": meta["desc"],
            "track": track,
            "spec_desc": spec_desc,
            "bars": str(bars),
            "bpm": str(bpm),
        },
        "checks": checks,
        "oracle": oracle,
        "touchable": ["transport"],
        "music": [
            MusicSpec(
                kind="style",
                track=track,
                key=None if is_drums else key,
                bar_beats=bar_beats,
                style=style,
                min_in_key=None if is_drums else meta["in_key_min"],
            )
        ],
        "allowed_new": [track, f"device:{base_dev}", f"clip:{track}:1"],
    }


# --- vague mood and style families ----------------------------------------------------------
# The request names a feel ("a lofi beat", "something dark") instead of values. The checks
# measure the feel (tempo band, groove, mode, density, sound tags) with bands calibrated on human
# clips (mood_profiles.yaml); the model names its own tracks, so checks use role selectors
# (@new.drums, @new.tonal, @new.bass) and the task caps tracks and clips instead of listing names.

Clip = dict[str, Any]
Note = dict[str, Any]
_MAJOR_KEYS = ["C major", "G major", "D major", "A major", "F major", "Bb major", "Eb major"]
_MINOR_KEYS = ["A minor", "E minor", "D minor", "G minor", "C minor", "F# minor", "B minor"]
_PROGS = {
    "major": ["I-V-vi-IV", "I-IV-V-I", "I-vi-IV-V", "IV-I-V-vi"],
    "minor": [
        "i-iv-v-i",
        "i-iv-VII-i",
        "i-v-iv-i",
        "i-iv-i-v",
    ],  # tonic-heavy: Aeolian loops read as major
}
_PART_TEXT = {
    "drums": {"train": ["a drum part", "a beat"], "heldout": ["some drums", "a groove"]},
    "bass": {"train": ["a bass line", "some bass"], "heldout": ["a bassline", "low end"]},
    "chords": {"train": ["chords", "a chord backing"], "heldout": ["harmony", "a keys part"]},
}
_FILL = (3.5, 3.75)


def _styles() -> dict[str, dict[str, Any]]:
    return mood_profiles()["styles"]  # type: ignore[no-any-return]


def _emotions() -> dict[str, dict[str, Any]]:
    return mood_profiles()["emotions"]  # type: ignore[no-any-return]


def _bpm_in(r: random.Random, band: list[float]) -> int:
    return r.choice(list(range(int(band[0]), int(band[1]) + 1, 5)))


def _widen(band: list[float], f: float = 0.2) -> tuple[float, float]:
    return round(band[0] * (1 - f), 2), round(band[1] * (1 + f), 2)


def _hit(r: random.Random, pitch: int, beat: float, vel: int, dur: float = 0.25) -> Note:
    return {
        "pitch": pitch,
        "start_beat": beat,
        "duration_beats": dur,
        "velocity": max(1, min(127, vel + r.randint(-4, 4))),
    }


# (kick variants, snare beats, ghost snares, hat beats, hat pitch for the off-beats, velocities)
# Written by hand to sit inside the Groove bands of mood_profiles.yaml; checked by tests.
def drum_part(r: random.Random, style: str, bars: int) -> list[Note]:
    """A procedural drum part of ``bars`` bars in ``style``: a one-bar groove repeated, with a
    variation every other bar and a fill on the last bar. Used when there is no human clip."""
    eighths = [k * 0.5 for k in range(8)]
    kicks: list[list[float]]
    notes: list[Note] = []
    for bar in range(bars):
        o = 4.0 * bar
        var = bar % 2
        last = bar == bars - 1 and bars > 1
        if style == "house_dance":
            notes += [_hit(r, KICK, o + b, 112 if b == 0 else 104) for b in (0.0, 1.0, 2.0, 3.0)]
            notes += [_hit(r, CLAP, o + b, 96) for b in (1.0, 3.0)]
            notes += [_hit(r, OPEN_HAT, o + b + 0.5, 84) for b in range(4)]
            notes += [_hit(r, CLOSED_HAT, o + b + 0.25, 66) for b in range(4)]
            continue
        if style == "jazz_chill":
            notes += [_hit(r, KICK, o + b, 70) for b in ([0.0] if var else [0.0, 2.5])]
            notes += [
                _hit(r, CLOSED_HAT, o + b, 74 if b % 1 == 0 else 54) for b in (0, 1, 1.5, 2, 3, 3.5)
            ]
            notes += [_hit(r, SNARE, o + b, 46) for b in ([1.75] if var else [3.25])]
            continue
        if style == "cinematic_ambient":
            notes += [_hit(r, KICK, o, 84), _hit(r, KICK, o + 2.0, 66)]
            notes += [_hit(r, CLOSED_HAT, o + b, 42) for b in (1.0, 3.0)]
            notes += [_hit(r, SNARE, o + 3.5, 46)]
            continue
        if style == "lofi_hiphop":
            kicks = [[0.0, 1.75, 2.5], [0.0, 0.75, 2.5]]
            snare = [(1.0, 96), (3.0, 96)]
            ghost: list[float] = []
            hats = [(b, 80 if b % 1 == 0 else 60) for b in eighths]
        elif style == "funk_soul":
            kicks = [[0.0, 0.75, 2.0, 2.5], [0.0, 1.5, 2.25, 3.5]]
            snare = [(1.0, 100), (3.0, 100)]
            ghost = [1.75, 2.75]
            hats = [(b, 82 if b % 1 == 0 else 62) for b in eighths]
        else:  # rock_pop
            kicks = [[0.0, 2.0], [0.0, 2.0, 2.5]]
            snare = [(1.0, 100), (3.0, 100)]
            ghost = []
            hats = [(b, 86 if b % 1 == 0 else 72) for b in eighths]
        notes += [_hit(r, KICK, o + b, 110 if b == 0 else 94) for b in kicks[var]]
        notes += [_hit(r, SNARE, o + b, v) for b, v in snare]
        notes += [_hit(r, SNARE, o + b, 44) for b in ghost]
        notes += [_hit(r, CLOSED_HAT, o + b, v) for b, v in hats]
        if last and r.random() < 0.5:
            notes += [_hit(r, SNARE, o + b, 84) for b in _FILL]
    return _dedupe(notes)


def _dedupe(notes: list[Note]) -> list[Note]:
    """One note per (start, pitch): a fill must not double a ghost note."""
    seen: dict[tuple[float, int], Note] = {}
    for n in notes:
        seen[(n["start_beat"], n["pitch"])] = n
    return sorted(seen.values(), key=lambda n: (n["start_beat"], n["pitch"]))


def _chord_part(key: str, numerals: list[str], bars: int, vel: int) -> list[Note]:
    notes: list[Note] = []
    prev: list[int] | None = None
    for k in range(bars):
        prev = voice_lead(prev, roman_chord(key, numerals[k % len(numerals)]))
        notes += [
            {
                "pitch": p,
                "start_beat": 4.0 * k,
                "duration_beats": 4.0,
                "velocity": vel + 4 * (k % 2),
            }
            for p in prev
        ]
    return notes


def _pick_numerals(r: random.Random, mode: str, key: str, bars: int) -> list[str]:
    """The progression of the mode whose voice-led triads score best, so the oracle keeps the
    musicality bonus whatever the key and length (ties: the seeded order)."""
    from openenv_daw.server.rewards.musicality import chords_score

    pool = list(_PROGS[mode])
    r.shuffle(pool)

    def score(prog: str) -> float:
        notes = _chord_part(key, prog.split("-"), bars, 80)
        return chords_score(
            [(n["start_beat"], n["pitch"], n["duration_beats"], n["velocity"]) for n in notes]
        )[0]

    return max(pool, key=score).split("-")


def _bass_part(key: str, numerals: list[str], bars: int, vel: int, feel: str) -> list[Note]:
    """Chord roots in 36..47: ``quarters`` (a pulse), ``roots`` (beats 1 and 3) or ``whole``."""
    notes: list[Note] = []
    for k in range(bars):
        pc = roman_chord(key, numerals[k % len(numerals)])[0]
        p = 36 + (pc - 36) % 12
        spots = {
            "quarters": [(b, 0.75) for b in (0.0, 1.0, 2.0, 3.0)],
            "roots": [(0.0, 1.5), (2.0, 1.5)],
            "whole": [(0.0, 4.0)],
        }[feel]
        notes += [
            {
                "pitch": p,
                "start_beat": 4.0 * k + b,
                "duration_beats": d,
                "velocity": vel + (6 if b == 0 else 0),
            }
            for b, d in spots
        ]
    return notes


def _tune(r: random.Random, key: str, bars: int, vel: int) -> list[Note]:
    """``compose_melody`` with its velocities moved around ``vel``."""
    return [
        {**n, "velocity": max(1, min(127, n["velocity"] - 94 + vel))}
        for n in compose_melody(r, key, bars)
    ]


def _clip_notes(clip: Clip, role: str) -> list[Note]:
    return [dict(n) for n in clip["tracks"][role]]


def _track_steps(
    name: str, device: str, notes: list[Note], bars: int, clip: str
) -> list[OracleStep]:
    return [
        _step("create_track", name=name, kind="midi"),
        _step("insert_device", track=name, device=device),
        _step("create_midi_clip", track=name, start_beat=0, length_beats=bars * 4, name=clip),
        _step("insert_midi_notes", clip=clip, notes=notes),
    ]


def _bank_clips(r: random.Random, kind: str, n: int = 4, **labels: Any) -> list[Clip]:
    found = clip_bank.clips_for(kind, **labels)
    r.shuffle(found)
    return found[:n]


def _style_checks(style: str, bars: int, track: str, *, tempo: bool) -> list[Check]:
    p = _styles()[style]
    lo, hi = _widen(p["drums"]["density"])
    vlo, vhi = _widen(p["drums"]["vel_mean"], 0.1)
    checks = [
        Check(kind="note_count_at_least", args={"track": track, "n": bars * 4}, critical=True),
        Check(
            kind="drum_groove",
            args={"track": track, "pattern": p["pattern"], "min_share": 0.5},
            critical=True,
        ),
        Check(kind="note_density_in", args={"track": track, "min": lo, "max": hi}, critical=True),
        Check(
            kind="clip_at",
            args={"track": track, "start_beat": 0.0, "length_beats": bars * 4.0},
            critical=True,
        ),
        Check(kind="velocity_mean_in", args={"track": track, "min": vlo, "max": vhi}),
        Check(
            kind="has_device",
            args={"track": track, "device": "drum_kit", "tags_any": p["kit_tags"]},
        ),
    ]
    if tempo:
        checks.append(
            Check(kind="tempo_in", args={"min": p["bpm"][0], "max": p["bpm"][1]}, critical=True)
        )
    return checks


def _bank_beat(r: random.Random, style: str, bars: int, clip: Clip | None) -> list[Note]:
    return _clip_notes(clip, "drums") if clip else drum_part(r, style, bars)


def gen_vague_beat(
    rng: random.Random, pool: dict[str, list[Any]], used: set[str], clip: Clip | None = None
) -> Parts:
    split = pool["split"][0]
    style, bars = rng.choice(pool["style"]), rng.choice(pool["bars"])
    word = rng.choice(_styles()[style]["words"][split])
    salt = rng.getrandbits(32)
    if clip is not None:
        style, bars = clip["archetype"], clip["bars"]

    def assemble(c: Clip | None) -> Parts:
        r = random.Random(salt)
        p = _styles()[style]
        bpm = (
            _bpm_in(r, p["bpm"]) if c is None else int(min(max(c["bpm"], p["bpm"][0]), p["bpm"][1]))
        )
        name = r.choice(["Drums", "Beat", "Rhythm"])
        oracle = [
            _step("set_transport", tempo_bpm=bpm),
            *_track_steps(name, p["sounds"]["kit"], _bank_beat(r, style, bars, c), bars, "Beat"),
        ]
        return {
            "vals": {"vibe": word, "bars": str(bars)},
            "checks": _style_checks(style, bars, "@new.drums", tempo=True),
            "oracle": oracle,
            "touchable": ["transport"],
            "music": [
                MusicSpec(kind="drums", track="@new.drums"),
                MusicSpec(kind="style", track="@new.drums", style=style),
            ],
            "allowed_new": ["tracks:1", "clips_per_track:1", "device:drum_kit"],
        }

    parts = assemble(clip)
    if clip is None and clip_bank.bank_path():
        parts["alts"] = [
            assemble(c)
            for c in _bank_clips(random.Random(salt), "drums", archetype=style, bars=bars)
        ]
    return parts


def _tonal_oracle(
    r: random.Random, emotion: str, key: str, bars: int, clip: Clip | None
) -> tuple[list[OracleStep], list[str]]:
    e = _emotions()[emotion]
    target = round(sum(e["tonal"]["vel_mean"]) / 2)
    preset = e["preset"]
    if clip is not None:
        steps: list[OracleStep] = []
        if "melody" in clip["tracks"]:
            steps += _track_steps("Lead", preset, _clip_notes(clip, "melody"), bars, "Lead")
        harmony_notes: list[Note] = []
        for role in ("chords", "bass"):
            if role in clip["tracks"]:
                harmony_notes += _clip_notes(clip, role)
        if harmony_notes:
            steps += _track_steps("Harmony", preset, _dedupe(harmony_notes), bars, "Harmony")
        return steps, ["tracks:2"]
    numerals = _pick_numerals(r, e["mode"], key, bars)
    feel = "whole" if e["bpm"][1] <= 95 else "quarters"
    harmony = _chord_part(key, numerals, bars, target - 6) + _bass_part(
        key, numerals, bars, target - 4, feel
    )
    steps = _track_steps("Lead", preset, _tune(r, key, bars, target), bars, "Tune")
    steps += _track_steps("Harmony", preset, harmony, bars, "Harmony")
    return steps, ["tracks:2"]


def gen_vague_tonal(
    rng: random.Random, pool: dict[str, list[Any]], used: set[str], clip: Clip | None = None
) -> Parts:
    split = pool["split"][0]
    emotion, bars = rng.choice(pool["emotion"]), rng.choice(pool["bars"])
    word = rng.choice(_emotions()[emotion]["words"][split])
    salt = rng.getrandbits(32)
    if clip is not None:
        emotion, bars = clip["mood"], clip["bars"]

    def assemble(c: Clip | None) -> Parts:
        r = random.Random(salt)
        e = _emotions()[emotion]
        key = (
            r.choice(_MAJOR_KEYS if e["mode"] == "major" else _MINOR_KEYS)
            if c is None
            else c["key"]
        )
        bpm = _bpm_in(r, e["bpm"])
        steps, budget = _tonal_oracle(r, emotion, key, bars, c)
        t = e["tonal"]
        lo, hi = _widen(t["density"])
        vlo, vhi = _widen(t["vel_mean"], 0.1)
        sel = "@new.tonal"
        checks = [
            Check(kind="note_count_at_least", args={"track": sel, "n": bars * 6}, critical=True),
            Check(kind="distinct_pitches_at_least", args={"track": sel, "n": 5}, critical=True),
            # coherence is a gate; the mode is a prior (EMOPIA+ sad pieces are major 30% of the time)
            Check(kind="notes_in_any_key", args={"track": sel, "min_share": 0.95}, critical=True),
            Check(
                kind="notes_in_any_key",
                args={"track": sel, "modes": [e["mode"]], "min_share": 0.95},
            ),
            Check(kind="note_density_in", args={"track": sel, "min": lo, "max": hi}, critical=True),
            Check(kind="tempo_in", args={"min": e["bpm"][0], "max": e["bpm"][1]}, critical=True),
            Check(
                kind="clip_at",
                args={"track": sel, "start_beat": 0.0, "length_beats": bars * 4.0},
                critical=True,
            ),
            Check(kind="notes_every_bar", args={"track": sel, "bar_beats": 4.0}, critical=True),
            Check(kind="velocity_mean_in", args={"track": sel, "min": vlo, "max": vhi}),
            Check(
                kind="has_device",
                args={"track": sel, "device": "simple_synth", "tags_any": e["tags"]},
            ),
        ]
        return {
            "vals": {"vibe": word, "bars": str(bars)},
            "checks": checks,
            "oracle": [_step("set_transport", tempo_bpm=bpm), *steps],
            "touchable": ["transport"],
            "music": [MusicSpec(kind="mood", track=sel, mood=emotion)],
            "allowed_new": [*budget, "clips_per_track:1", "device:simple_synth"],
        }

    parts = assemble(clip)
    if clip is None and clip_bank.bank_path():
        mood = emotion
        parts["alts"] = [
            assemble(c)
            for c in _bank_clips(random.Random(salt), "tonal", bars=bars, mood=mood)
            if _mode_of(c) == _emotions()[emotion]["mode"]
        ]
    return parts


def _mode_of(clip: Clip) -> str:
    return str(clip["key"].split()[1])


def gen_vague_sketch(
    rng: random.Random, pool: dict[str, list[Any]], used: set[str], clip: Clip | None = None
) -> Parts:
    split = pool["split"][0]
    style, bars = rng.choice(pool["style"]), rng.choice(pool["bars"])
    word = rng.choice(_styles()[style]["words"][split])
    salt = rng.getrandbits(32)
    if clip is not None:
        style, bars = clip["archetype"], clip["bars"]

    def assemble(c: Clip | None) -> Parts:
        r = random.Random(salt)
        p = _styles()[style]
        key = r.choice(_MAJOR_KEYS if p["mode"] == "major" else _MINOR_KEYS)
        numerals = p["numerals"]
        bpm = (
            _bpm_in(r, p["bpm"])
            if c is None
            else int(min(max(c["bpm"], p["bpm"][0]), p["bpm"][1]))
        )
        feel = {
            "house_dance": "quarters",
            "funk_soul": "quarters",
            "cinematic_ambient": "whole",
        }.get(style, "roots")
        chord_vel = 70 if style in ("lofi_hiphop", "jazz_chill", "cinematic_ambient") else 84
        oracle = [
            _step("set_transport", tempo_bpm=bpm),
            *_track_steps(
                "Drums", p["sounds"]["kit"], _bank_beat(r, style, bars, c), bars, "Beat"
            ),
            *_track_steps(
                "Bass",
                p["sounds"]["bass"],
                _bass_part(key, numerals, bars, 84, feel),
                bars,
                "Bass",
            ),
            *_track_steps(
                "Chords",
                p["sounds"]["keys"],
                _chord_part(key, numerals, bars, chord_vel),
                bars,
                "Chords",
            ),
        ]
        checks = _style_checks(style, bars, "@new.drums", tempo=True)
        checks += [
            Check(
                kind="note_count_at_least", args={"track": "@new.bass", "n": bars}, critical=True
            ),
            Check(
                kind="notes_every_bar",
                args={"track": "@new.bass", "bar_beats": 4.0},
                critical=True,
            ),
            Check(
                kind="note_count_at_least",
                args={"track": "@new.tonal", "n": bars * 4},
                critical=True,
            ),
            Check(
                kind="notes_every_bar",
                args={"track": "@new.chords", "bar_beats": 4.0},
                critical=True,
            ),
            Check(
                kind="notes_in_any_key",
                args={"track": "@new.tonal", "min_share": 0.95},
                critical=True,
            ),
            Check(
                kind="distinct_pitches_at_least",
                args={"track": "@new.tonal", "n": 4},
                critical=True,
            ),
            Check(
                kind="has_device",
                args={
                    "track": "@new.bass",
                    "device": "simple_synth",
                    "tags_any": p["bass_tags"],
                },
            ),
        ]
        return {
            "vals": {"vibe": word, "bars": str(bars)},
            "checks": checks,
            "oracle": oracle,
            "touchable": ["transport"],
            "music": [
                MusicSpec(kind="drums", track="@new.drums"),
                MusicSpec(kind="style", track="@new.drums", style=style),
                MusicSpec(kind="bass", track="@new.bass", key=key),
                MusicSpec(kind="chords", track="@new.chords", key=key),
                MusicSpec(kind="arrangement", track="@new.tonal", key=key),
            ],
            "allowed_new": [
                "tracks:3",
                "clips_per_track:1",
                "device:drum_kit",
                "device:simple_synth",
            ],
        }

    parts = assemble(clip)
    if clip is None and clip_bank.bank_path():
        parts["alts"] = [
            assemble(c)
            for c in _bank_clips(random.Random(salt), "drums", archetype=style, bars=bars)
        ]
    return parts


def _melody_session(track: str, key: str, bars: int, bpm: int, notes: list[Note]) -> dict[str, Any]:
    return build_session(
        [
            ("set_transport", {"tempo_bpm": bpm}),
            ("create_track", {"name": track, "kind": "midi"}),
            ("insert_device", {"track": track, "device": "simple_synth"}),
            (
                "create_midi_clip",
                {"track": track, "start_beat": 0, "length_beats": bars * 4, "name": "Tune"},
            ),
            ("insert_midi_notes", {"clip": "Tune", "notes": notes}),
        ]
    )


def gen_accompany_clip(
    rng: random.Random, pool: dict[str, list[Any]], used: set[str], clip: Clip | None = None
) -> Parts:
    split = pool["split"][0]
    style, bars = rng.choice(pool["style"]), rng.choice(pool["bars"])
    part = rng.choice(pool["part"])
    track = rng.choice(pool["track"])
    word = rng.choice(_styles()[style]["words"][split])
    part_text = rng.choice(_PART_TEXT[part][split])
    salt = rng.getrandbits(32)
    if clip is not None:
        bars = clip["bars"]

    def assemble(c: Clip | None) -> Parts:
        r = random.Random(salt)
        p = _styles()[style]
        key = r.choice(_MAJOR_KEYS if p["mode"] == "major" else _MINOR_KEYS)
        bpm = _bpm_in(r, p["bpm"])
        tune = _tune(r, key, bars, 90)
        if c is not None:  # a human tune: its key is the clip's, and the project plays at its tempo
            key, tune, bpm = c["key"], _clip_notes(c, "melody"), int(min(max(c["bpm"], 60), 180))
        numerals = _pick_numerals(r, key.split()[1], key, bars)
        initial = _melody_session(track, key, bars, bpm, tune)
        kept = Check(kind="existing_notes_kept", args={"track": track}, critical=True)
        if part == "drums":
            checks = _style_checks(style, bars, "@new.drums", tempo=False) + [kept]
            steps = _track_steps(
                "Drums", p["sounds"]["kit"], drum_part(r, style, bars), bars, "Beat"
            )
            music = [MusicSpec(kind="drums", track="@new.drums")]
            allowed = ["tracks:1", "clips_per_track:1", "device:drum_kit"]
        elif part == "bass":
            sel = "@new.bass"
            checks = [
                kept,
                Check(kind="notes_in_key", args={"track": sel, "key": key}, critical=True),
                Check(kind="note_count_at_least", args={"track": sel, "n": bars}, critical=True),
                Check(
                    kind="clip_at",
                    args={"track": sel, "start_beat": 0.0, "length_beats": bars * 4.0},
                    critical=True,
                ),
                Check(
                    kind="has_device",
                    args={"track": sel, "device": "simple_synth", "tags_any": p["bass_tags"]},
                ),
            ]
            steps = _track_steps(
                "Bass",
                p["sounds"]["bass"],
                _bass_part(key, numerals, bars, 88, "roots"),
                bars,
                "Bass",
            )
            music = [
                MusicSpec(kind="bass", track="@new.bass", key=key),
                MusicSpec(kind="arrangement", track="@tonal", key=key),
            ]
            allowed = ["tracks:1", "clips_per_track:1", "device:simple_synth"]
        else:
            sel = "@new.tonal"
            checks = [
                kept,
                Check(kind="notes_in_key", args={"track": sel, "key": key}, critical=True),
                Check(
                    kind="note_count_at_least", args={"track": sel, "n": bars * 3}, critical=True
                ),
                Check(
                    kind="clip_at",
                    args={"track": sel, "start_beat": 0.0, "length_beats": bars * 4.0},
                    critical=True,
                ),
                Check(
                    kind="has_device",
                    args={"track": sel, "device": "simple_synth", "tags_any": p["keys_tags"]},
                ),
            ]
            steps = _track_steps(
                "Chords", p["sounds"]["keys"], _chord_part(key, numerals, bars, 80), bars, "Chords"
            )
            music = [
                MusicSpec(kind="chords", track=sel, key=key),
                MusicSpec(kind="arrangement", track="@tonal", key=key),
            ]
            allowed = ["tracks:1", "clips_per_track:1", "device:simple_synth"]
        return {
            "vals": {"vibe": word, "part_text": part_text, "track": track},
            "initial": initial,
            "checks": checks,
            "oracle": steps,
            "touchable": [],
            "music": music,
            "allowed_new": allowed,
        }

    parts = assemble(clip)
    if clip is None and clip_bank.bank_path():
        parts["alts"] = [
            assemble(c)
            for c in _bank_clips(random.Random(salt), "tonal", bars=bars)
            if "melody" in c["tracks"]
        ]
    return parts


VAGUE_FAMILIES = ("vague_beat", "vague_tonal", "vague_sketch", "accompany_clip")


GENERATORS: dict[str, Callable[..., Parts]] = {
    "session_setup": gen_session_setup,
    "melody_in_key": gen_melody_in_key,
    "four_on_floor_beat": gen_four_on_floor,
    "reverb_send": gen_reverb_send,
    "mix_balance": gen_mix_balance,
    "near_miss": gen_near_miss,
    "infeasible": gen_infeasible,
    "chord_progression": gen_chord_progression,
    "edit_notes": gen_edit_notes,
    "device_tweak": gen_device_tweak,
    "disambiguation": gen_disambiguation,
    "load_sound": gen_load_sound,
    "remove_device": gen_remove_device,
    "clip_edit": gen_clip_edit,
    "vague_beat": gen_vague_beat,
    "vague_tonal": gen_vague_tonal,
    "vague_sketch": gen_vague_sketch,
    "accompany_clip": gen_accompany_clip,
    "style_clip": gen_style_clip,
}


def _oracle_reward(task: Task) -> float:
    """Reward of running the task's oracle (0 when a call fails)."""
    from openenv_daw.server.rewards.score import score_episode
    from openenv_daw.server.sim.session import Session

    initial = Session.restore(task.initial_state) if task.initial_state else Session()
    backend = SimBackend(Session.restore(initial.snapshot()))  # the backend edits its session
    for step in task.oracle:
        if step.tool != "submit" and not backend.call(step.tool, step.args)["ok"]:
            return 0.0
    return score_episode(task, initial, backend.session, "done", 0, False).reward


def _build_task(
    family: str, split: Literal["train", "heldout"], seed: int, tpl: dict[str, Any], parts: Parts
) -> Task:
    intent = tpl["text"].format(**parts["vals"])
    promoted = set(tpl.get("critical", []))  # wording the template promises, enforced hard
    for c in parts["checks"]:
        if c.kind in promoted:
            c.critical = True
    oracle = parts["oracle"] + [SUBMIT_DONE]
    if family == "infeasible":
        oracle = parts["oracle"] + [SUBMIT_BLOCKED_STEP]
    task = Task(
        task_id=f"{family}-{split}-{seed}",
        family=family,
        intent=intent,
        split=split,
        initial_state=parts.get("initial"),
        checks=parts["checks"],
        touchable=parts["touchable"],
        allowed_new=parts.get("allowed_new", []),
        oracle=oracle,
        music=parts.get("music", []),
        tags=[difficulty(len(oracle) - 1)] + (["blocked"] if family == "infeasible" else []),
        expected_status="blocked" if family == "infeasible" else "done",
    )
    return blocked_form(task) if parts.get("blocked") else task


def generate(
    family: str,
    seed: int,
    split: Literal["train", "heldout"] = "train",
    clip: dict[str, Any] | None = None,
) -> Task:
    """Deterministically build a task from (family, split, seed). The vague families take a
    human ``clip`` of the local bank to build the task around (see ``build_bench``); without one
    they use a bank clip for the oracle (and the starting melody) only when the bank is present
    and the oracle still earns full reward with it, else procedural material."""
    if family == "compositional":
        return _generate_compositional(seed, split)
    data = load_family(family)
    rng = random.Random(f"{family}:{split}:{seed}")
    templates = [t for t in data["templates"] if t["split"] == split]
    tpl = rng.choice(templates)
    used = set(PLACEHOLDER.findall(tpl["text"]))
    pool = {k: v[split] for k, v in data["slots"].items()}
    if family in VAGUE_FAMILIES:
        parts = GENERATORS[family](rng, pool, used, clip=clip)
    else:
        parts = GENERATORS[family](rng, pool, used)
    task = _build_task(family, split, seed, tpl, parts)
    for alt in parts.get("alts", []):
        candidate = _build_task(family, split, seed, tpl, {**parts, **alt})
        if _oracle_reward(candidate) >= 0.999:
            return candidate
    return task


def build_bench(clips: list[dict[str, Any]]) -> list[Task]:
    """The mood/style bench: one task per held-out (bench split) human clip, phrased with
    heldout wording. Drum clips become ``vague_beat`` tasks whose oracle is the human clip,
    emotion-labelled tonal clips ``vague_tonal`` tasks (oracle: the human clip), and every
    melody a ``accompany_clip`` task that starts from the human tune. The human oracle may not
    earn full reward: its reward is the reference a model is read against."""
    out: list[Task] = []
    for n, c in enumerate(sorted(clips, key=lambda c: c["id"])):
        fams = (
            ["vague_beat"]
            if c["kind"] == "drums"
            else (["vague_tonal"] if "mood" in c else [])
            + (["accompany_clip"] if "melody" in c["tracks"] else [])
        )
        for fam in fams:
            task = generate(fam, n, "heldout", clip=c)
            out.append(
                task.model_copy(
                    update={
                        "task_id": f"bench-{fam}-{c['id'].replace(':', '-')}",
                        "tags": [*task.tags, "bench", c["source"]],
                    }
                )
            )
    return out


def difficulty(n_calls: int, parts: int = 1) -> str:
    """L1: up to 3 oracle calls, L2: up to 6, else L3; compositions are always L3."""
    return "L3" if parts > 1 or n_calls > 6 else "L2" if n_calls > 3 else "L1"


_SIMPLE = ("session_setup", "melody_in_key", "four_on_floor_beat")  # need no initial session


_METERED = ("melody_in_key", "four_on_floor_beat")  # generators that take the bar length


def _bar_beats(parts_list: list[Parts]) -> float:
    """Beats per bar after the time signature the parts so far set (4/4 when none)."""
    bar = 4.0
    for p in parts_list:
        for o in p["oracle"]:
            if o.tool == "set_transport" and "time_signature" in o.args:
                num, den = o.args["time_signature"]
                bar = num * 4.0 / den
    return bar


def _name_conflict(parts_list: list[Parts]) -> bool:
    """Same track created twice, or two tempo/time-signature settings."""
    seen: set[str] = set()
    singles: set[str] = set()
    for p in parts_list:
        for o in p["oracle"]:
            if o.tool == "create_track":
                n = o.args["name"].lower()
                if n in seen:
                    return True
                seen.add(n)
            if o.tool == "set_transport":
                for k in o.args:
                    if k in singles:
                        return True
                    singles.add(k)
    return False


def _generate_compositional(seed: int, split: Literal["train", "heldout"]) -> Task:
    """Chain 2-3 simple families into one request. A part that is infeasible (``infeasible``)
    makes the whole task blocked: no changes and ``submit("blocked")``."""
    data = load_family("compositional")
    rng = random.Random(f"compositional:{split}:{seed}")
    combo: list[str] = rng.choice(data["combos"][split])
    for attempt in range(200):
        sub = random.Random(f"compositional:{split}:{seed}:{attempt}")
        picked: list[tuple[str, dict[str, Any], Parts]] = []
        parts_list: list[Parts] = []
        for fam in combo:
            fdata = load_family(fam)
            tpl = sub.choice([t for t in fdata["templates"] if t["split"] == split])
            used = set(PLACEHOLDER.findall(tpl["text"]))
            pool = {k: v[split] for k, v in fdata["slots"].items()}
            bar_beats = _bar_beats(parts_list)
            if fam in _METERED:
                if fam == "four_on_floor_beat" and bar_beats % 1:
                    break  # a quarter-note kick does not divide this bar: draw again
                parts = GENERATORS[fam](sub, pool, used, bar_beats=bar_beats)  # type: ignore[call-arg]
            else:
                parts = GENERATORS[fam](sub, pool, used)
            picked.append((fam, tpl, parts))
            parts_list.append(parts)
        else:
            if not _name_conflict(parts_list):
                break
    else:
        raise RuntimeError(f"no conflict-free composition for seed {seed}")
    intent = " ".join(t["text"].format(**p["vals"]) for _, t, p in picked)
    checks: list[Check] = []
    oracle: list[OracleStep] = []
    touch: list[str] = []
    allowed: list[str] = []
    initial = None
    for _fam, _tpl, p in picked:
        checks += [c for c in p["checks"] if c.kind != "track_count"]  # counts are per family
        oracle += p["oracle"]
        touch += p["touchable"]
        allowed += p.get("allowed_new", [])
        initial = initial or p.get("initial")
    oracle.append(SUBMIT_DONE)
    tags = ["compositional", f"parts{len(combo)}", "L3"]
    task = Task(
        task_id=f"compositional-{split}-{seed}",
        family="compositional",
        intent=intent,
        split=split,
        initial_state=initial,
        checks=checks,
        touchable=touch,
        allowed_new=allowed,
        oracle=oracle,
        music=[m for _f, _t, p in picked for m in p.get("music", [])],
        tags=tags,
    )
    return blocked_form(task) if "infeasible" in combo else task
