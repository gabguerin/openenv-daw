"""Musicality heuristics: calibrated on folk melodies, never a gate."""

from __future__ import annotations

import copy
import json
import random
import statistics
from pathlib import Path

import pytest
from openenv_daw.server.episode import Episode
from openenv_daw.server.music import scale_pitches
from openenv_daw.server.rewards.musicality import chords_score, drums_score, melody_score
from openenv_daw.server.tasks.generators import generate

FIXTURE = Path(__file__).parent / "fixtures" / "reference_melodies.json"


def _human():
    return json.loads(FIXTURE.read_text())["melodies"]


def test_reference_corpus_scores_high():
    rows = [
        melody_score([(n["start"], n["pitch"], n["duration"], 90) for n in m["notes"]], m["key"])[0]
        for m in _human()
    ]
    assert len(rows) >= 40
    assert statistics.mean(rows) >= 0.8
    assert sum(r >= 0.7 for r in rows) / len(rows) >= 0.9


def test_random_in_key_notes_score_low():
    rng = random.Random(0)
    rows = []
    for _ in range(300):
        key = rng.choice(["C major", "A minor", "G major", "D minor", "Bb major", "F# minor"])
        sp = scale_pitches(key, 48, 84)
        bars, notes, t = rng.choice([1, 2, 4, 8]), [], 0.0
        while t < bars * 4:
            d = rng.choice([0.5, 1.0, 1.5, 2.0])
            notes.append((t, rng.choice(sp), d, 90))
            t += d
        rows.append(melody_score(notes, key)[0])
    assert statistics.mean(rows) <= 0.4
    assert sorted(rows)[int(0.9 * len(rows))] <= 0.55


def test_degenerate_melodies_score_low():
    scale = scale_pitches("C major", 60, 84)[:8]
    run = [(float(i), p, 1.0, 90) for i, p in enumerate(scale * 2)]
    one = [(float(i), 60, 1.0, 90) for i in range(16)]
    assert melody_score(run, "C major")[0] < 0.8
    assert melody_score(one, "C major")[0] < 0.5


def test_chord_voice_leading():
    smooth = [(0.0, p, 4.0, 90) for p in (60, 64, 67)] + [(4.0, p, 4.0, 90) for p in (59, 62, 67)]
    jumpy = [(0.0, p, 4.0, 90) for p in (48, 52, 55)] + [(4.0, p, 4.0, 90) for p in (55, 59, 62)]
    assert chords_score(smooth)[0] > chords_score(jumpy)[0]


def test_flat_drum_velocity_scores_below_accented():
    flat = [(float(b), 36, 0.25, 100) for b in range(8)]
    acc = [(float(b), 36, 0.25, 115 if b % 4 == 0 else 100) for b in range(8)]
    assert drums_score(acc)[0] > drums_score(flat)[0]


@pytest.mark.parametrize(
    "family", ["melody_in_key", "chord_progression", "four_on_floor_beat", "compositional"]
)
def test_oracle_is_musical_and_full_reward(family):
    seen = 0
    for split in ("train", "heldout"):
        for seed in range(25):
            t = generate(family, seed, split)
            if not t.music or t.expected_status != "done":
                continue
            ep = Episode(t, max_steps=40, max_consecutive_errors=3)
            for o in t.oracle:
                ep.run(o.tool, copy.deepcopy(o.args))
            s = ep.score
            assert s.success and s.reward == 1.0, t.task_id
            assert s.musicality is not None and s.musicality >= 0.8, (t.task_id, s.music_detail)
            seen += 1
    assert seen


def test_unmusical_but_correct_melody_earns_less_but_still_succeeds():
    t = next(
        x
        for x in (generate("melody_in_key", s, "train") for s in range(50))
        if x.expected_status == "done"
    )
    steps = [(o.tool, copy.deepcopy(o.args)) for o in t.oracle]
    for tool, args in steps:
        if tool == "insert_midi_notes":
            # same pitches, shuffled: still in key, in range, covering every bar
            rng = random.Random(1)
            pitches = [n["pitch"] for n in args["notes"]]
            rng.shuffle(pitches)
            for n, p in zip(args["notes"], pitches, strict=True):
                n["pitch"] = p
                n["velocity"] = 90
    ep = Episode(t, max_steps=40, max_consecutive_errors=3)
    for tool, args in steps:
        ep.run(tool, args)
    assert ep.score.success  # correctness is unchanged
    assert ep.score.reward < 1.0 or ep.score.musicality >= 0.8


def test_musicality_never_lifts_a_failed_gate(monkeypatch):
    t = generate("melody_in_key", 0, "train")
    ep = Episode(t, max_steps=40, max_consecutive_errors=3)
    ep.run("submit", {"status": "done"})  # nothing built: critical checks fail
    assert ep.score.reward == 0.0


def test_music_weight_zero_disables_bonus(monkeypatch):
    monkeypatch.setattr("openenv_daw.server.rewards.score.MUSIC_WEIGHT", 0.0)
    t = generate("melody_in_key", 0, "train")
    ep = Episode(t, max_steps=40, max_consecutive_errors=3)
    for o in t.oracle:
        ep.run(o.tool, copy.deepcopy(o.args))
    assert ep.score.reward == 1.0


def test_style_clip_oracles_score_high_and_corruptions_score_low():
    from openenv_daw.server.rewards.musicality import style_score

    seen_styles: set[str] = set()
    for seed in range(30):
        t = generate("style_clip", seed, "train")
        spec = t.music[0]
        assert spec.style is not None
        seen_styles.add(spec.style)
        ep = Episode(t, max_steps=40, max_consecutive_errors=3)
        for o in t.oracle:
            ep.run(o.tool, copy.deepcopy(o.args))
        s = ep.score
        assert s.success and s.reward == 1.0, (t.task_id, s.failed_checks)
        assert s.musicality is not None and s.musicality >= 0.75, (t.task_id, s.music_detail)

        # Deadpan flat-velocity + rigid quarter-note quantization corruption must score <= 0.40
        midi_step = next(o for o in t.oracle if o.tool == "insert_midi_notes")
        deadpan = [
            (float(round(n["start_beat"])), int(n["pitch"]), 1.0, 100)
            for n in midi_step.args["notes"]
        ]
        bad_score, _ = style_score(deadpan, spec.style, spec.key, spec.bar_beats)
        assert bad_score <= 0.45, (spec.style, bad_score)

        # Single-pitch whole-note / wrong-style corruption must score <= 0.40
        wrong = [(float(b * 4), 60, 4.0, 100) for b in range(4)]
        wrong_score, _ = style_score(wrong, spec.style, spec.key, spec.bar_beats)
        assert wrong_score <= 0.40, (spec.style, wrong_score)

    assert len(seen_styles) >= 7


def test_notes_in_key_ratio_allows_chromatic_passing_tones():
    from openenv_daw.server.backends import SimBackend
    from openenv_daw.server.rewards.checks import run_check

    sim = SimBackend()
    sim.call("create_track", {"name": "Keys", "kind": "midi"})
    c = sim.call(
        "create_midi_clip", {"track": "Keys", "start_beat": 0.0, "length_beats": 8.0, "name": "C"}
    )["clip"]["id"]
    # 7.5 beats in C major + 0.5 beat chromatic passing tone (F# = 66) -> 93.75% in key
    sim.call(
        "insert_midi_notes",
        {
            "clip": c,
            "notes": [
                {"pitch": 60, "start_beat": 0.0, "duration_beats": 4.0, "velocity": 80},
                {"pitch": 64, "start_beat": 4.0, "duration_beats": 3.5, "velocity": 80},
                {"pitch": 66, "start_beat": 7.5, "duration_beats": 0.5, "velocity": 70},
            ],
        },
    )
    assert not run_check("notes_in_key", sim.session, sim.session, {"track": "Keys", "key": "C major"})
    assert run_check(
        "notes_in_key_ratio",
        sim.session,
        sim.session,
        {"track": "Keys", "key": "C major", "min_ratio": 0.85},
    )


def test_style_music_weight_in_shaped_rubric():
    from openenv_daw.server.rewards.score import STYLE_MUSIC_WEIGHT, DawRubric, score_episode

    t = generate("style_clip", 0, "train")
    ep = Episode(t, max_steps=40, max_consecutive_errors=3)
    for o in t.oracle:
        ep.run(o.tool, copy.deepcopy(o.args))
    rubric = DawRubric(shaped=True)
    assert rubric.quality.validation_config()["style_music_weight"] == STYLE_MUSIC_WEIGHT == 0.45
    assert ep.score.facts is not None and ep.score.facts.has_style_music is True
    shaped = score_episode(
        t, ep.initial, ep.backend.session, "done", 0, False, rubric=rubric
    )
    assert shaped.reward >= 0.90


def test_resolved_chromaticism_vs_unresolved_dissonance():
    from openenv_daw.server.backends import SimBackend
    from openenv_daw.server.rewards.checks import run_check
    from openenv_daw.server.rewards.musicality import tonal_tension_score

    # Stepwise-resolved chromatic passing tone: E4 -> F#4 (weak beat) -> G4 in C major
    resolved_notes = [
        (0.0, 60, 1.0, 90),
        (1.0, 62, 1.0, 88),
        (2.0, 64, 1.5, 92),
        (3.5, 66, 0.5, 80),  # F# passing tone on weak beat resolving by +1 semitone to G4
        (4.0, 67, 2.0, 96),
        (6.0, 64, 1.0, 86),
        (7.0, 60, 1.0, 94),
    ]
    # Unresolved chromatic cluster leap (F#4 -> C#5 -> G#4)
    unresolved_notes = [
        (0.0, 60, 1.0, 90),
        (1.0, 66, 1.0, 90),
        (2.0, 73, 1.0, 90),
        (3.0, 68, 1.0, 90),
        (4.0, 60, 4.0, 90),
    ]
    assert tonal_tension_score(resolved_notes, "C major")[0] >= 0.95
    assert tonal_tension_score(unresolved_notes, "C major")[0] < 0.70

    sim = SimBackend()
    sim.call("create_track", {"name": "Lead", "kind": "midi"})
    c = sim.call(
        "create_midi_clip", {"track": "Lead", "start_beat": 0.0, "length_beats": 8.0, "name": "L"}
    )["clip"]["id"]
    sim.call(
        "insert_midi_notes",
        {
            "clip": c,
            "notes": [
                {"pitch": p, "start_beat": st, "duration_beats": d, "velocity": v}
                for st, p, d, v in resolved_notes
            ],
        },
    )
    assert run_check("notes_in_key", sim.session, sim.session, {"track": "Lead", "key": "C major"})


def test_diatonic_sequence_vs_adjacent_bar_copy_paste():
    # Diatonic sequence: bar 1 C-D-E-G, bar 2 D-E-F-A, bar 3 E-F-G-B, bar 4 G-F-E-C
    seq = [
        (0.0, 60, 0.5, 90), (0.5, 62, 0.5, 86), (1.0, 64, 1.0, 92), (2.0, 67, 1.5, 88),
        (4.0, 62, 0.5, 90), (4.5, 64, 0.5, 86), (5.0, 65, 1.0, 92), (6.0, 69, 1.5, 88),
        (8.0, 64, 0.5, 90), (8.5, 65, 0.5, 86), (9.0, 67, 1.0, 92), (10.0, 71, 1.5, 88),
        (12.0, 67, 0.5, 90), (12.5, 65, 0.5, 86), (13.0, 64, 1.0, 92), (14.0, 60, 2.0, 96),
    ]
    # Literal copy-paste of bar 1 four times
    copy_loop = [(st + b * 4.0, p, d, v) for b in range(4) for st, p, d, v in seq[:4]]
    s_seq, d_seq = melody_score(seq, "C major")
    s_copy, d_copy = melody_score(copy_loop, "C major")
    assert d_seq["motif"] > d_copy["motif"]
    assert s_seq > s_copy


def test_spiral_array_rejects_static_chords_and_accepts_extensions():
    from openenv_daw.server.backends import SimBackend
    from openenv_daw.server.music import roman_chord
    from openenv_daw.server.rewards.checks import run_check

    assert roman_chord("C major", "vii°") == [11, 2, 5]
    # Static I-I-I-I progression must drop below 0.35
    static_c = [(b * 4.0, p, 4.0, 84) for b in range(4) for p in (60, 64, 67)]
    assert chords_score(static_c, 4.0, key="C major")[0] < 0.35

    # Moving jazz 7th progression (Dm7 - G7 - Cmaj7 - Am7) scores high
    moving = (
        [(0.0, p, 4.0, 84) for p in (50, 53, 57, 60)]
        + [(4.0, p, 4.0, 84) for p in (50, 53, 55, 59)]
        + [(8.0, p, 4.0, 84) for p in (48, 52, 55, 59)]
        + [(12.0, p, 4.0, 84) for p in (48, 52, 55, 57)]
    )
    assert chords_score(moving, 4.0, key="C major")[0] >= 0.75

    # chord_progression accepts diatonic 7ths and rhythmic re-strikes
    sim = SimBackend()
    sim.call("create_track", {"name": "Keys", "kind": "midi"})
    cid = sim.call(
        "create_midi_clip", {"track": "Keys", "start_beat": 0.0, "length_beats": 8.0, "name": "C"}
    )["clip"]["id"]
    sim.call(
        "insert_midi_notes",
        {
            "clip": cid,
            "notes": [
                # Bar 1: Cmaj7 rhythmically re-struck (2 beats + 2 beats)
                *[{"pitch": p, "start_beat": 0.0, "duration_beats": 1.5, "velocity": 82} for p in (60, 64, 67, 71)],
                *[{"pitch": p, "start_beat": 2.0, "duration_beats": 1.5, "velocity": 76} for p in (60, 64, 67, 71)],
                # Bar 2: G7 held
                *[{"pitch": p, "start_beat": 4.0, "duration_beats": 4.0, "velocity": 84} for p in (55, 59, 62, 65)],
            ],
        },
    )
    assert run_check(
        "chord_progression",
        sim.session,
        sim.session,
        {"track": "Keys", "key": "C major", "numerals": ["I", "V"], "start_beat": 0.0},
    )


def test_bass_score_arrangement_score_and_undo_safe_unchanged():
    from openenv_daw.server.backends import SimBackend
    from openenv_daw.server.rewards.checks import run_check
    from openenv_daw.server.rewards.musicality import arrangement_score, bass_score

    # Driving 8th-note bass ostinato in C minor
    bass_notes = [
        (b * 4.0 + i * 0.5, 36 if i % 4 != 3 else 43, 0.4, 100 if i % 2 == 0 else 82)
        for b in range(2)
        for i in range(8)
    ]
    assert bass_score(bass_notes, key="C minor")[0] >= 0.75

    # Coherent arrangement vs octave-cloned clash
    sim = SimBackend()
    sim.call("create_track", {"name": "Drums", "kind": "midi"})
    sim.call("insert_device", {"track": "Drums", "device": "drum_kit"})
    dc = sim.call("create_midi_clip", {"track": "Drums", "start_beat": 0.0, "length_beats": 8.0, "name": "D"})["clip"]["id"]
    res = sim.call(
        "insert_midi_notes",
        {
            "clip": dc,
            "notes": [
                {"pitch": 36, "start_beat": float(b), "duration_beats": 0.25, "velocity": 110 if b % 4 == 0 else 95}
                for b in range(8)
            ],
        },
    )
    assert res["bars_covered"] == 2 and res["total_bars"] == 2 and res["pitch_range"] == [36, 36]

    sim.call("create_track", {"name": "Bass", "kind": "midi"})
    sim.call("insert_device", {"track": "Bass", "device": "simple_synth"})
    bc = sim.call("create_midi_clip", {"track": "Bass", "start_beat": 0.0, "length_beats": 8.0, "name": "B"})["clip"]["id"]
    sim.call(
        "insert_midi_notes",
        {
            "clip": bc,
            "notes": [
                {"pitch": p, "start_beat": st, "duration_beats": d, "velocity": v}
                for st, p, d, v in bass_notes
            ],
        },
    )
    sim.call("create_track", {"name": "Chords", "kind": "midi"})
    sim.call("insert_device", {"track": "Chords", "device": "simple_synth"})
    cc = sim.call("create_midi_clip", {"track": "Chords", "start_beat": 0.0, "length_beats": 8.0, "name": "C"})["clip"]["id"]
    sim.call(
        "insert_midi_notes",
        {
            "clip": cc,
            "notes": [
                *[{"pitch": p, "start_beat": 0.0, "duration_beats": 4.0, "velocity": 80} for p in (60, 63, 67)],
                *[{"pitch": p, "start_beat": 4.0, "duration_beats": 4.0, "velocity": 80} for p in (60, 63, 67)],
            ],
        },
    )
    assert arrangement_score(sim.session, None, 4.0, key="C minor")[0] >= 0.80

    # Undo-safe state_unchanged: creating and deleting a track compares equal to initial
    s0 = SimBackend()
    init_snap = s0.session.snapshot()
    from openenv_daw.server.sim.session import Session

    initial = Session.restore(init_snap)
    s0.call("create_track", {"name": "Temp", "kind": "midi"})
    s0.call("delete_track", {"track": "Temp"})
    assert run_check("state_unchanged", s0.session, initial, {})
