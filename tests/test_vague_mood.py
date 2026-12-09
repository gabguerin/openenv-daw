"""Vague mood and style requests: the role-selector checks, the calibrated scores, the four task
families, the optional human clip bank and the clip-cleaning script. None of it needs the bank
(it is forced off), so CI runs it from a clean checkout."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest
from openenv_daw.server.backends import SimBackend
from openenv_daw.server.music import CLOSED_HAT, KICK, SNARE, mood_profiles
from openenv_daw.server.rewards.checks import resolve, run_check
from openenv_daw.server.rewards.damage import extraneous_violations
from openenv_daw.server.rewards.musicality import drums_score, mood_alignment_score
from openenv_daw.server.rewards.score import score_episode
from openenv_daw.server.sim.session import Session
from openenv_daw.server.tasks import clips
from openenv_daw.server.tasks.generators import (
    VAGUE_FAMILIES,
    build_bench,
    drum_part,
    generate,
    load_family,
)
from openenv_daw.server.tasks.model import Task

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_human_clips.py"


@pytest.fixture(autouse=True)
def no_bank(monkeypatch):
    monkeypatch.setenv(clips.ENV_VAR, "/dev/null")


def load_script():
    spec = importlib.util.spec_from_file_location("build_human_clips", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def play(task: Task) -> tuple[Session, Session]:
    initial = Session.restore(task.initial_state) if task.initial_state else Session()
    b = SimBackend(Session.restore(initial.snapshot()))
    for step in task.oracle:
        if step.tool != "submit":
            assert b.call(step.tool, step.args)["ok"], (task.task_id, step)
    return initial, b.session


def notes(task: Task, pitch_ok=lambda p: True):
    return [
        n
        for s in task.oracle
        if s.tool == "insert_midi_notes"
        for n in s.args["notes"]
        if pitch_ok(n["pitch"])
    ]


def session_with(
    *tracks: tuple[str, str, list[tuple[int, float, int]], int], base: Session | None = None
) -> Session:
    """``base`` plus (name, device, [(pitch, start, velocity)], bars) per midi track."""
    steps = []
    for name, device, ns, bars in tracks:
        steps += [
            ("create_track", {"name": name, "kind": "midi"}),
            ("insert_device", {"track": name, "device": device}),
            (
                "create_midi_clip",
                {"track": name, "start_beat": 0, "length_beats": bars * 4, "name": name + "c"},
            ),
            (
                "insert_midi_notes",
                {
                    "clip": name + "c",
                    "notes": [
                        {"pitch": p, "start_beat": s, "duration_beats": 0.25, "velocity": v}
                        for p, s, v in ns
                    ],
                },
            ),
        ]
    b = SimBackend(Session.restore(base.snapshot()) if base else None)
    for tool, args in steps:
        assert b.call(tool, args)["ok"], (tool, args)
    return b.session


# --- selectors and checks -------------------------------------------------------------------


def test_role_selectors_find_tracks_whatever_they_are_called():
    initial = session_with(("High", "simple_synth", [(72, 0, 90)], 1))
    s = session_with(
        ("Anything", "drum_kit", [(36, 0, 100)], 1),
        ("Low", "simple_synth", [(40, 0, 90), (43, 1, 90)], 1),
        base=initial,
    )
    names = lambda ref, i=None: [t.name for t in resolve(s, i, ref)]  # noqa: E731
    assert names("@drums") == ["Anything"]
    assert names("@tonal") == ["High", "Low"]
    assert names("@bass") == ["Low"]
    assert names("Low") == ["Low"]
    assert names("@new.tonal", initial) == ["Low"]  # High pre-existed; Anything is a drum track


def test_groove_check_tells_backbeat_from_four_on_the_floor_and_noise():
    def bar(kicks, snares):
        return [(KICK, k, 100) for k in kicks] + [(SNARE, s, 100) for s in snares]

    backbeat = session_with(("D", "drum_kit", bar([0, 2.5], [1, 3]), 1))
    floor = session_with(("D", "drum_kit", bar([0, 1, 2, 3], []), 1))
    noise = session_with(("D", "drum_kit", [(CLOSED_HAT, 0.5, 90)], 1))
    run = lambda s, p: run_check(  # noqa: E731
        "drum_groove", s, Session(), {"track": "@drums", "pattern": p}
    )
    assert run(backbeat, "backbeat") and not run(backbeat, "fourfloor")
    assert run(floor, "fourfloor") and not run(floor, "backbeat")
    assert not run(noise, "backbeat") and not run(noise, "any")


def test_band_checks_and_tempo():
    s = session_with(("T", "simple_synth", [(60 + i, i * 0.25, 70) for i in range(8)], 1))
    args = {"track": "@tonal"}
    assert run_check("note_density_in", s, Session(), {**args, "min": 6, "max": 10})
    assert not run_check("note_density_in", s, Session(), {**args, "min": 12, "max": 20})
    assert run_check("velocity_mean_in", s, Session(), {**args, "min": 60, "max": 80})
    assert not run_check("velocity_mean_in", s, Session(), {**args, "min": 90, "max": 120})
    assert run_check("tempo_in", s, Session(), {"min": 100, "max": 140})  # default 120
    assert not run_check("tempo_in", s, Session(), {"min": 60, "max": 90})


def test_any_key_check_reads_the_mode_with_a_tie_margin():
    a_minor = [(57, 0, 100), (60, 1, 90), (64, 2, 90), (57, 3, 100), (62, 3.5, 80), (53, 4, 90)]
    s = session_with(("K", "simple_synth", a_minor, 2))
    args = {"track": "@tonal"}
    assert run_check("notes_in_any_key", s, Session(), args)
    assert run_check("notes_in_any_key", s, Session(), {**args, "modes": ["minor"]})
    chromatic = session_with(("K", "simple_synth", [(60 + i, i * 0.25, 90) for i in range(12)], 1))
    assert not run_check("notes_in_any_key", chromatic, Session(), args)


def test_track_and_clip_budgets_replace_names():
    task = Task(
        task_id="x",
        family="vague_beat",
        intent="",
        allowed_new=["tracks:1", "clips_per_track:1", "device:drum_kit"],
    )
    two = session_with(("A", "drum_kit", [(36, 0, 90)], 1), ("B", "drum_kit", [(36, 0, 90)], 1))
    assert extraneous_violations(Session(), two, task) == ["extra track B"]
    assert (
        extraneous_violations(Session(), session_with(("A", "drum_kit", [(36, 0, 90)], 1)), task)
        == []
    )


# --- calibrated scores ----------------------------------------------------------------------


@pytest.mark.parametrize("style", list(mood_profiles()["styles"]))
def test_procedural_drums_score_well_in_their_own_style_and_random_does_not(style):
    r = random.Random(0)
    part = [(n["start_beat"], n["pitch"], 0.25, n["velocity"]) for n in drum_part(r, style, 4)]
    assert drums_score(part)[0] >= 0.8
    assert mood_alignment_score(part, 4, style=style)[0] >= 0.8
    noise = [(r.randrange(0, 64) / 4, r.choice([36, 38, 42, 46, 39]), 0.25, 100) for _ in range(30)]
    assert drums_score(noise)[0] <= 0.4


def test_mood_alignment_prefers_the_right_emotion():
    task = generate("vague_tonal", 3, "train")
    emotion = next(m.mood for m in task.music)
    _, final = play(task)
    pooled = [
        (b + n.start_beat, n.pitch, n.duration_beats, n.velocity)
        for t in final.tracks
        for c in t.clips
        for n in c.notes
        for b in [c.start_beat]
    ]
    own = mood_alignment_score(pooled, 4 * int(task.checks[0].args["n"] / 6), mood=emotion)[0]
    others = [
        mood_alignment_score(pooled, 4 * int(task.checks[0].args["n"] / 6), mood=m)[0]
        for m in mood_profiles()["emotions"]
        if m != emotion
    ]
    assert own >= 0.8 and own > min(others)


def test_profiles_are_complete_and_vocabularies_disjoint():
    prof = mood_profiles()
    for kind in ("emotions", "styles"):
        for name, p in prof[kind].items():
            assert set(p["words"]) == {"train", "heldout"}
            assert not set(p["words"]["train"]) & set(p["words"]["heldout"]), name
            assert p["mode"] in ("major", "minor")
    assert {"kit", "bass", "keys"} <= set(next(iter(prof["styles"].values()))["sounds"])


# --- families -------------------------------------------------------------------------------


@pytest.mark.parametrize("family", VAGUE_FAMILIES)
@pytest.mark.parametrize("split", ["train", "heldout"])
def test_oracle_earns_full_reward_and_nothing_is_free(family, split):
    for seed in range(12):
        task = generate(family, seed, split)
        initial, final = play(task)
        sc = score_episode(task, initial, final, "done", 0, False)
        assert sc.reward == 1.0 and sc.success, (task.task_id, sc.failed_checks, sc.extraneous)
        for kind in ("noop", "blocked"):
            sc = score_episode(
                task, initial, initial, "blocked" if kind == "blocked" else "done", 0, False
            )
            assert not sc.success
        assert all(
            not run_check(c.kind, initial, initial, c.args)
            for c in task.checks
            if c.kind
            not in ("existing_notes_kept", "state_unchanged", "tempo_in")  # 120 BPM is a default
        ), (task.task_id, "a check passes on the untouched project")


@pytest.mark.parametrize("family", VAGUE_FAMILIES)
def test_vague_tasks_do_not_name_tracks_or_values(family):
    for seed in range(8):
        task = generate(family, seed, "train")
        assert task.intent and "{" not in task.intent
        assert any(a.startswith("tracks:") for a in task.allowed_new)
        if family != "accompany_clip":
            assert "BPM" not in task.intent and "bpm" not in task.intent
        assert any(c.critical for c in task.checks)


def test_generation_is_deterministic_without_the_bank():
    for family in VAGUE_FAMILIES:
        assert generate(family, 5, "train") == generate(family, 5, "train")


def test_heldout_phrasing_uses_unseen_words_and_the_public_file_holds_every_family():
    for family in VAGUE_FAMILIES:
        data = load_family(family)
        train = {t["text"] for t in data["templates"] if t["split"] == "train"}
        held = {t["text"] for t in data["templates"] if t["split"] == "heldout"}
        assert train and held and not train & held
    from openenv_daw.server.tasks.store import load_heldout

    held = load_heldout()
    for family in VAGUE_FAMILIES:
        assert sum(t.family == family for t in held) >= 15


def test_accompany_clip_starts_from_a_tune_the_part_must_leave_alone():
    for seed in range(6):
        task = generate("accompany_clip", seed, "train")
        initial = Session.restore(task.initial_state)
        assert len(initial.tracks) == 1 and initial.tracks[0].clips[0].notes
        assert any(c.kind == "existing_notes_kept" and c.critical for c in task.checks)
        assert task.touchable == []  # the tempo and the tune are off limits


# --- the human clip bank --------------------------------------------------------------------


def fake_bank(tmp_path: Path) -> Path:
    drums = []
    for bar in range(4):
        o = bar * 4.0
        drums += [(36, o + 0.0, 100), (36, o + 2.0, 92), (38, o + 1.0, 96), (38, o + 3.0, 96)]
        drums += [(42, o + k * 0.5, 80 if k % 2 == 0 else 58) for k in range(8)]
    drums = [
        {"pitch": p, "start_beat": b, "duration_beats": 0.25, "velocity": v + (bar_ % 3)}
        for bar_, (p, b, v) in enumerate(drums)
    ]
    clip = {
        "id": "groove:test:b4",
        "source": "groove",
        "split": "train",
        "kind": "drums",
        "bars": 4,
        "length_beats": 16.0,
        "bpm": 95,
        "group": "g",
        "style": "hiphop",
        "archetype": "lofi_hiphop",
        "pattern": "backbeat",
        "tracks": {"drums": drums},
        "stats": {},
    }
    path = tmp_path / "bank.jsonl"
    path.write_text(json.dumps(clip) + "\n")
    return path


def test_bank_is_opt_in_and_only_changes_oracle_material(tmp_path, monkeypatch):
    seeds = [s for s in range(60) if generate("vague_beat", s, "train").intent]
    plain = {s: generate("vague_beat", s, "train") for s in seeds}
    monkeypatch.setenv(clips.ENV_VAR, str(fake_bank(tmp_path)))
    assert len(clips.load_bank()) == 1
    changed = 0
    for s in seeds:
        t = generate("vague_beat", s, "train")
        assert t.intent == plain[s].intent and t.checks == plain[s].checks
        changed += t.oracle != plain[s].oracle
        initial, final = play(t)
        assert score_episode(t, initial, final, "done", 0, False).reward >= 0.999
    assert changed >= 1  # at least one lofi 4-bar draw used the human clip


def test_bench_builds_one_task_per_bench_clip_with_heldout_phrasing(tmp_path, monkeypatch):
    clip = json.loads(fake_bank(tmp_path).read_text())
    tasks = build_bench([clip])
    assert [t.family for t in tasks] == ["vague_beat"]
    t = tasks[0]
    assert (
        t.task_id == "bench-vague_beat-groove-test-b4"
        and "bench" in t.tags
        and t.split == "heldout"
    )
    assert len(notes(t)) == 48  # the human clip is the oracle


# --- the clip script ------------------------------------------------------------------------


def test_script_cleaning_rules():
    m = load_script()
    # same pitch must not overlap, and the grid is quarter beats
    raw = [(0.02, 60, 1.5, 90), (1.0, 60, 1.0, 80), (1.26, 64, 0.1, 70)]
    clip = m.clean(raw, 4.0, 0.25, 10)
    assert [(n["pitch"], n["start_beat"], n["duration_beats"]) for n in clip] == [
        (60, 0.0, 1.0),
        (60, 1.0, 1.0),
        (64, 1.25, 0.25),
    ]
    assert m.clean(raw * 5, 4.0, 0.25, 2) is None  # over the budget: rejected, not thinned


def test_script_drum_remap_and_bar_phase():
    m = load_script()
    raw = []
    for bar in range(4):  # a take that starts on beat 3 of the first bar
        o = bar * 4 + 2
        raw += [(o, 36, 0.1, 100), (o + 1, 38, 0.1, 100), (o + 2, 40, 0.1, 100)]
        raw += [(o + k * 0.5, 22, 0.1, 80) for k in range(8)]  # TD-11 closed hat edge
    mapped = m.remap_drums(raw + [(0, 48, 0.1, 80)])  # a tom is dropped
    assert {p for _, p, _, _ in mapped} == {36, 38, 42}
    assert m.bar_phase(mapped) == 2


def test_script_key_detection_and_labels():
    m = load_script()
    scale = [(60 + s, 1.0) for s in (0, 2, 4, 5, 7, 9, 11)] + [(60, 4.0), (67, 2.0)]
    key, corr = m.detect_key([(0.0, p, d, 80) for p, d in scale])
    assert key == "C major" and corr > 0.8
    assert m.in_key_share([(0.0, p, d, 80) for p, d in scale], "C major") == 1.0
    assert m.human_key("C#") == "C# major" and m.human_key("f#") == "F# minor"


def test_script_curation_is_stable_and_capped():
    m = load_script()
    items = [
        {"id": f"c{i}", "archetype": "jazz_chill", "bars": 4, "split": "train", "source": "groove"}
        for i in range(50)
    ]
    kept = m.curate(items, {"train": 10, "bench": 4})
    assert len(kept) == 10 and kept == m.curate(list(reversed(items)), {"train": 10, "bench": 4})
    assert m.bench_group("a") in (True, False)


def test_manifest_keeps_non_commercial_data_out_of_the_distribution():
    import yaml

    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "server/tasks/clip_manifest.yaml").read_text()
    )
    assert cfg["sources"]["groove"]["redistribute"] is True
    assert cfg["sources"]["emopia_plus"]["redistribute"] is False
    assert cfg["sources"]["pop909"]["redistribute"] is False
    gitignore = (Path(__file__).parents[1] / ".gitignore").read_text()
    assert "outputs" in gitignore
