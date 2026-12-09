"""Declarative state checks over a Session (ported in spirit from ableton-sidekick checkers,
re-keyed from scene slots to timeline clips). Tracks are referenced by name or id."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

from openenv_daw.server.music import (
    CLAP,
    KICK,
    SNARE,
    in_key_share,
    plausible_keys,
    roman_chord,
    scale_classes,
)
from openenv_daw.server.sim.catalog import load_library
from openenv_daw.server.sim.session import Session, Track

CheckFn = Callable[[Session, Session, dict[str, Any]], bool]
CHECKS: dict[str, CheckFn] = {}


def check(fn: CheckFn) -> CheckFn:
    """Register a built-in check under its function name."""
    CHECKS[fn.__name__] = fn
    return fn


def register_check(name: str) -> Callable[[CheckFn], CheckFn]:
    """Register a third-party check. ``name`` must be namespaced (``"pkg.name"``) and unique."""

    def deco(fn: CheckFn) -> CheckFn:
        if "." not in name:
            raise ValueError(f"check name {name!r} must be namespaced, e.g. 'mypkg.{name}'")
        if name in CHECKS:
            raise ValueError(f"check {name!r} is already registered")
        CHECKS[name] = fn
        return fn

    return deco


_DRUM_NAME = re.compile(r"drum|beat|kit|perc|rhythm", re.I)


def is_drum_track(t: Track) -> bool:
    """A MIDI track played by a drum kit (the ``drum_kit`` device, an empty drum rack) or, for a
    track with no instrument yet, named like one."""
    if t.kind != "midi":
        return False
    if any(d.device == "drum_kit" for d in t.devices) or any(
        f.item == "drum_rack_empty" for f in t.foreign_devices
    ):
        return True
    return not t.devices and not t.foreign_devices and bool(_DRUM_NAME.search(t.name))


def resolve(s: Session, i: Session | None, ref: str) -> list[Track]:
    """Tracks a check refers to. A name or id is that track; a role selector is every track of
    the role, so a vague request ("a beat", "something dark") is checked whatever the model
    named its tracks: ``@drums``, ``@tonal`` (all non-drum MIDI tracks with notes), ``@bass``
    (tonal tracks whose median pitch is below G3), and ``@chords`` (non-bass tonal tracks when
    both bass and upper tonal tracks exist). ``@new.<role>`` leaves out tracks of the initial
    session."""
    ref = str(ref)
    if not ref.startswith("@"):
        t = next((t for t in s.tracks if t.id == ref or t.name.lower() == ref.lower()), None)
        return [t] if t else []
    role = ref[1:].removeprefix("new.")
    is_new = ref.startswith("@new.")
    old = {t.id for t in i.tracks} if i is not None and is_new else set()
    cands = [t for t in s.tracks if t.id not in old and t.kind == "midi"]
    if role == "drums":
        return [t for t in cands if is_drum_track(t)]
    non_drum = [(t, sorted(n.pitch for n in _notes(t))) for t in cands if not is_drum_track(t)]
    with_notes = [(t, ps) for t, ps in non_drum if ps]
    if role == "bass":
        return [t for t, ps in with_notes if ps[len(ps) // 2] < 55]
    if role == "chords":
        if len(with_notes) >= 2:
            lowest_id = min(with_notes, key=lambda x: x[1][len(x[1]) // 2])[0].id
            return [t for t, _ in with_notes if t.id != lowest_id]
        return [t for t, ps in with_notes if ps[len(ps) // 2] >= 55]
    if role == "tonal":
        return [t for t, _ in with_notes]
    return []


def _track(s: Session, ref: str, i: Session | None = None) -> Track | None:
    found = resolve(s, i, ref)
    return found[0] if found else None


def _notes(t: Track) -> list[Any]:
    return [n for c in t.clips for n in c.notes]


def _scoped(t: Track | None, a: dict[str, Any]) -> list[Any]:
    """Notes of the clip starting at ``a["start_beat"]`` when given, else of the whole track."""
    if t is None:
        return []
    if "start_beat" not in a:
        return _notes(t)
    return [n for c in t.clips if abs(c.start_beat - a["start_beat"]) < 1e-6 for n in c.notes]


def _abs_notes(t: Track) -> list[tuple[float, Any]]:
    return [(c.start_beat + n.start_beat, n) for c in t.clips for n in c.notes]


@check
def tempo_is(s, i, a):
    return abs(s.tempo_bpm - a["bpm"]) <= a.get("tol", 0.5)


@check
def time_signature_is(s, i, a):
    return tuple(s.time_signature) == (a["numerator"], a["denominator"])


@check
def track_exists(s, i, a):
    t = _track(s, a["track"])
    return t is not None and (a.get("kind") is None or t.kind == a["kind"])


@check
def track_absent(s, i, a):
    return _track(s, a["track"]) is None


@check
def track_count(s, i, a):
    kind = a.get("kind")
    return sum(1 for t in s.tracks if kind is None or t.kind == kind) == a["n"]


@check
def has_device(s, i, a):
    """The track holds a device matching every given argument: ``device`` (catalog id),
    ``preset`` or ``item`` (library id of a preset, or of a rack/plugin) and ``tags_any`` (the
    loaded library item carries at least one of these tags)."""
    t = _track(s, a["track"], i)
    if t is None:
        return False
    lib = load_library()
    tags = set(a.get("tags_any", ()))
    loaded = [(d.device, d.preset, None) for d in t.devices] + [
        (None, None, d.item) for d in t.foreign_devices
    ]

    def matches(device: str | None, preset: str | None, item: str | None) -> bool:
        if "device" in a and device != a["device"]:
            return False
        if "preset" in a and preset != a["preset"]:
            return False
        if "item" in a and item != a["item"]:
            return False
        if tags:
            lib_id = preset or item
            return lib_id in lib and bool(tags & set(lib[lib_id].tags))
        return True

    return any(matches(*c) for c in loaded)


@check
def device_param_in(s, i, a):
    t = _track(s, a["track"])
    if t is None:
        return False
    return any(
        d.device == a["device"] and a["min"] <= d.params.get(a["param"], -1) <= a["max"]
        for d in t.devices
    )


@check
def device_param_display_in(s, i, a):
    """The parameter's display value (Hz, ms, dB, ...) is within ``tol_pct`` percent of
    ``target``."""
    from openenv_daw.server.sim.catalog import load_catalog

    t = _track(s, a["track"])
    if t is None:
        return False
    spec = load_catalog().get(a["device"])
    for d in t.devices:
        if d.device == a["device"] and spec and a["param"] in spec.params:
            ps = spec.params[a["param"]]
            v = ps.to_value(d.params.get(a["param"], ps.default))
            return abs(v - a["target"]) <= abs(a["target"]) * a.get("tol_pct", 5.0) / 100
    return False


@check
def clip_count(s, i, a):
    t = _track(s, a["track"])
    return t is not None and len(t.clips) == a["n"]


@check
def clip_at(s, i, a):
    t = _track(s, a["track"], i)
    if t is None:
        return False
    return any(
        abs(c.start_beat - a["start_beat"]) < 1e-6
        and (a.get("length_beats") is None or abs(c.length_beats - a["length_beats"]) < 1e-6)
        for c in t.clips
    )


def _pooled(s: Session, i: Session, a: dict[str, Any]) -> list[Any]:
    """Notes of the track, or of every track a role selector matches (scoped to ``start_beat``)."""
    return [n for t in resolve(s, i, a["track"]) for n in _scoped(t, a)]


@check
def note_count_at_least(s, i, a):
    return len(_pooled(s, i, a)) >= a["n"]


@check
def note_count_is(s, i, a):
    t = _track(s, a["track"])
    return t is not None and len(_notes(t)) == a["n"]


@check
def notes_in_key(s, i, a):
    tracks = resolve(s, i, a["track"])
    ns = [n for t in tracks for n in _notes(t)]
    if not ns:
        return False
    ok = set(scale_classes(a["key"]))
    if all(n.pitch % 12 in ok for n in ns):
        return True
    if not a.get("allow_resolved_chromatic", True):
        return False
    # Accept >= 0.85 diatonic duration when every non-diatonic note is a stepwise-resolved
    # passing/neighbor/blue/harmonic-minor tone or secondary-dominant chord tone.
    if _in_key_duration_ratio(s, a, i) < 0.85 - 1e-6:
        return False
    from .musicality import _note_tonal_justifications, track_notes

    abs_notes = sorted(n for t in tracks for n in track_notes(t))
    pairs = _note_tonal_justifications(abs_notes, a["key"], a.get("bar_beats", 4.0))
    return bool(pairs) and all(score >= 0.90 - 1e-6 for _, score in pairs)


def _in_key_duration_ratio(
    s: Session, a: dict[str, Any], i: Session | None = None
) -> float:
    ns = [n for t in resolve(s, i, a["track"]) for n in _notes(t)]
    if not ns:
        return 0.0
    ok = set(scale_classes(a["key"]))
    total = sum(max(0.05, n.duration_beats) for n in ns)
    good = sum(max(0.05, n.duration_beats) for n in ns if n.pitch % 12 in ok)
    return good / total if total > 1e-9 else 0.0


@check
def notes_in_key_ratio(s, i, a):
    """Duration-weighted share of notes in ``key`` is at least ``min_ratio`` (default 0.85),
    allowing chromatic passing tones, 9th/11th extensions, and borrowed jazz/lo-fi voicings."""
    min_ratio = float(a.get("min_ratio", 0.85))
    return _in_key_duration_ratio(s, a, i) >= min_ratio - 1e-6


@check
def notes_pitch_range(s, i, a):
    t = _track(s, a["track"])
    ns = _scoped(t, a)
    return bool(ns) and all(a["min"] <= n.pitch <= a["max"] for n in ns)


@check
def notes_monophonic(s, i, a):
    t = _track(s, a["track"])
    ns = sorted(_abs_notes(t) if t else [], key=lambda x: x[0])
    if not ns:
        return False
    return all(
        ns[k][0] + ns[k][1].duration_beats <= ns[k + 1][0] + 1e-6 for k in range(len(ns) - 1)
    )


@check
def hits_on_beats(s, i, a):
    """Every listed absolute beat has a note of ``pitch`` starting within ``tol`` of it."""
    t = _track(s, a["track"])
    if t is None:
        return False
    starts = [b for b, n in _abs_notes(t) if n.pitch == a["pitch"]]
    tol = a.get("tol", 1e-6)
    return all(any(abs(b - x) <= tol for x in starts) for b in a["beats"])


@check
def no_notes_of_pitch_off_beats(s, i, a):
    """Notes of ``pitch`` only start on the listed beats."""
    t = _track(s, a["track"])
    if t is None:
        return False
    return all(
        any(abs(b - x) <= 1e-6 for x in a["beats"])
        for b, n in _abs_notes(t)
        if n.pitch == a["pitch"]
    )


@check
def hits_only_on(s, i, a):
    """Notes of ``pitch`` start only on the listed absolute beats (alias of the older check)."""
    return no_notes_of_pitch_off_beats(s, i, a)


@check
def only_pitches(s, i, a):
    """The track holds notes, and every one uses a pitch from ``pitches``."""
    t = _track(s, a["track"])
    ns = _notes(t) if t else []
    return bool(ns) and all(n.pitch in set(a["pitches"]) for n in ns)


@check
def distinct_pitches_at_least(s, i, a):
    return len({n.pitch for t in resolve(s, i, a["track"]) for n in _notes(t)}) >= a["n"]


@check
def notes_span(s, i, a):
    """Notes reach the last bar of every clip on the track(s) (``bar_beats`` = beats per bar)."""
    tracks = resolve(s, i, a["track"])
    clips = [c for t in tracks for c in t.clips]
    if not clips:
        return False
    bar = a.get("bar_beats", 4.0)
    return all(any(n.start_beat >= c.length_beats - bar - 1e-6 for n in c.notes) for c in clips)


@check
def pitch_classes_within(s, i, a):
    """The track holds notes and every note's pitch class is in ``classes``."""
    t = _track(s, a["track"])
    ns = _scoped(t, a)
    return bool(ns) and all(n.pitch % 12 in set(a["classes"]) for n in ns)


@check
def existing_notes_kept(s, i, a):
    """Every note the track had initially is still there (same pitch, start, duration)."""
    t, t0 = _track(s, a["track"]), _track(i, a["track"])
    if t is None or t0 is None:
        return False
    now = {
        (c.start_beat, n.pitch, n.start_beat, n.duration_beats) for c in t.clips for n in c.notes
    }
    return all(
        (c.start_beat, n.pitch, n.start_beat, n.duration_beats) in now
        for c in t0.clips
        for n in c.notes
    )


@check
def clip_named(s, i, a):
    t = _track(s, a["track"])
    return t is not None and any(
        (a.get("start_beat") is None or abs(c.start_beat - a["start_beat"]) < 1e-6)
        and c.name.lower() == a["name"].lower()
        for c in t.clips
    )


def chord_pitch_classes(key: str, numeral: str) -> set[int]:
    """Triad (pitch classes) for a roman numeral in ``key``: the degree comes from the numeral,
    the quality from its case (upper = major, lower = minor)."""
    return set(roman_chord(key, numeral))


def _bar_matches_numeral(
    win: list[tuple[float, Any]], key: str, num: str, bar: float, spread: float
) -> bool:
    """True when ``win`` sounds the numeral's triad (allowing diatonic 7th/9th/6th/add9
    extensions and rhythmic re-strikes within the bar, while rejecting staggered arpeggios
    and short stabs)."""
    if len(win) < 3:
        return False
    triad_pcs = chord_pitch_classes(key, num)
    allowed_pcs = triad_pcs | set(scale_classes(key))
    bar_pcs = {n.pitch % 12 for _, n in win}
    if not (triad_pcs <= bar_pcs <= allowed_pcs):
        return False
    # Group notes into simultaneous strike clusters within ``spread`` beats
    ordered = sorted(win, key=lambda x: x[0])
    clusters: list[list[tuple[float, Any]]] = []
    for item in ordered:
        if not clusters or item[0] - clusters[-1][0][0] > spread + 1e-6:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    # Require at least one simultaneous cluster containing the full triad (rejects arpeggios)
    triad_clusters = [c for c in clusters if triad_pcs <= {n.pitch % 12 for _, n in c}]
    if not triad_clusters:
        return False
    # Sustain check: single held chord >= bar/2, or rhythmic re-strikes (each >= 0.5 beats)
    # totaling >= bar/2 beats of chord sound.
    if any(all(n.duration_beats >= bar / 2 - 1e-6 for _, n in c) for c in triad_clusters):
        return True
    sustained = sum(
        min(n.duration_beats for _, n in c)
        for c in triad_clusters
        if min(n.duration_beats for _, n in c) >= 0.5 - 1e-6
    )
    return sustained >= bar / 2 - 1e-6


@check
def chord_progression(s, i, a):
    """One chord per bar: the notes starting in bar k contain the k-th numeral's triad (plus
    optional diatonic extensions) struck together (within ``spread`` beats) and sustained for at
    least half a bar (either held or rhythmically re-struck)."""
    t = _track(s, a["track"], i)
    if t is None:
        return False
    bar = a.get("bar_beats", 4.0)
    spread = a.get("spread", 0.25)
    notes = [(b, n) for b, n in _abs_notes(t)]
    base = a.get("start_beat", min((c.start_beat for c in t.clips), default=0.0))
    for k, num in enumerate(a["numerals"]):
        lo, hi = base + k * bar - 1e-6, base + (k + 1) * bar - 1e-6
        win = [(b, n) for b, n in notes if lo <= b < hi]
        if not _bar_matches_numeral(win, a["key"], num, bar, spread):
            return False
    return True


@check
def notes_every_bar(s, i, a):
    """Every bar of every clip on the track(s) has at least one note starting in it."""
    tracks = resolve(s, i, a["track"])
    clips = [c for t in tracks for c in t.clips]
    if not clips:
        return False
    bar = a.get("bar_beats", 4.0)
    for c in clips:
        for k in range(int(round(c.length_beats / bar))):
            if not any(k * bar - 1e-6 <= n.start_beat < (k + 1) * bar - 1e-6 for n in c.notes):
                return False
    return True


def _note_keys(t: Track) -> list[tuple[float, int, float, float]]:
    return [
        (c.start_beat, n.pitch, n.start_beat, n.duration_beats) for c in t.clips for n in c.notes
    ]


@check
def notes_transposed(s, i, a):
    """The track holds exactly its initial notes shifted by ``offset`` semitones, with the same
    starts and durations."""
    t, t0 = _track(s, a["track"]), _track(i, a["track"])
    if t is None or t0 is None:
        return False
    want = sorted((c, p + a["offset"], st, d) for c, p, st, d in _note_keys(t0))
    return sorted(_note_keys(t)) == want


@check
def existing_notes_kept_except(s, i, a):
    """Every initial note that is not of ``pitch`` is unchanged, and no note of ``pitch`` is
    left; nothing else was added."""
    t, t0 = _track(s, a["track"]), _track(i, a["track"])
    if t is None or t0 is None:
        return False
    want = sorted(k for k in _note_keys(t0) if k[1] != a["pitch"])
    return sorted(_note_keys(t)) == want


@check
def device_absent(s, i, a):
    """The track exists and holds no device with catalog id ``device``."""
    t = _track(s, a["track"])
    return t is not None and all(d.device != a["device"] for d in t.devices)


@check
def clip_kept(s, i, a):
    """Every clip the track had initially still exists under the same id (it was edited with
    update_midi_clip, not deleted and recreated)."""
    t, t0 = _track(s, a["track"]), _track(i, a["track"])
    if t is None or t0 is None:
        return False
    return {c.id for c in t0.clips} <= {c.id for c in t.clips}


@check
def clip_notes_kept(s, i, a):
    """Each initial clip holds exactly its initial notes (clip-relative), restricted to notes
    starting before ``before_beat`` when given: nothing lost, nothing added."""
    t, t0 = _track(s, a["track"]), _track(i, a["track"])
    if t is None or t0 is None:
        return False
    limit = a.get("before_beat")
    now = {c.id: c for c in t.clips}
    for c0 in t0.clips:
        c = now.get(c0.id)
        if c is None:
            return False
        want = sorted(
            (n.pitch, n.start_beat, n.duration_beats, n.velocity)
            for n in c0.notes
            if limit is None or n.start_beat < limit
        )
        if sorted((n.pitch, n.start_beat, n.duration_beats, n.velocity) for n in c.notes) != want:
            return False
    return True


@check
def volume_in(s, i, a):
    t = _track(s, a["track"])
    return t is not None and a["min"] <= t.volume_db <= a["max"]


@check
def pan_in(s, i, a):
    t = _track(s, a["track"])
    return t is not None and a["min"] <= t.pan <= a["max"]


@check
def mute_is(s, i, a):
    t = _track(s, a["track"])
    return t is not None and t.mute == a["value"]


@check
def solo_is(s, i, a):
    t = _track(s, a["track"])
    return t is not None and t.solo == a["value"]


@check
def louder_than(s, i, a):
    t, o = _track(s, a["track"]), _track(s, a["other"])
    return t is not None and o is not None and t.volume_db >= o.volume_db + a.get("margin_db", 0.1)


@check
def no_fader_above(s, i, a):
    return all(t.volume_db <= a["db"] for t in s.tracks)


@check
def send_in(s, i, a):
    t, r = _track(s, a["track"]), _track(s, a["return_track"])
    if t is None or r is None:
        return False
    return a["min"] <= t.sends.get(r.id, -70.0) <= a["max"]


# --- mood and style checks (for vague requests; ``track`` may be a role selector) -----------


def _role(s: Session, i: Session, a: dict[str, Any]) -> list[Track]:
    return resolve(s, i, a["track"])


def _role_abs(tracks: list[Track]) -> list[tuple[float, Any]]:
    return [x for t in tracks for x in _abs_notes(t)]


def _bar_indices(tracks: list[Track], bar: float) -> set[int]:
    """Bars (counted from beat 0) that a clip of one of the tracks covers."""
    out: set[int] = set()
    for t in tracks:
        for c in t.clips:
            out.update(range(int(c.start_beat / bar + 1e-6), math.ceil(c.end_beat / bar - 1e-6)))
    return out


def _band_progress(x: float, lo: float, hi: float) -> float:
    """1 inside [lo, hi]; outside, the ratio of the nearer bound to ``x`` (so 0 for no signal)."""
    if lo <= x <= hi:
        return 1.0
    if x < lo:
        return max(x, 0.0) / lo if lo > 0 else 0.0
    return hi / x if x > 0 else 0.0


@check
def tempo_in(s, i, a):
    return a["min"] <= s.tempo_bpm <= a["max"]


def _key_fit(s: Session, i: Session, a: dict[str, Any]) -> float:
    """Share of the notes' duration justified in the best plausible key of one of ``modes``
    (default both). Plausible keys are the Krumhansl-Schmuckler fits within a near tie of the
    best one (``music.KEY_TIE``). Halved when no plausible key has an allowed mode."""
    tracks = _role(s, i, a)
    abs_raw = _role_abs(tracks)
    if not abs_raw:
        return 0.0
    pairs = [(n.pitch, n.duration_beats) for _, n in abs_raw]
    abs_notes = sorted((b, n.pitch, n.duration_beats, n.velocity) for b, n in abs_raw)
    keys = plausible_keys(pairs)
    modes = a.get("modes", ("major", "minor"))
    ok = [k for k in keys if k.split()[1] in modes]
    from .musicality import justified_tonal_share

    def _fit(k: str) -> float:
        raw = in_key_share(pairs, k)
        if raw >= 0.85 - 1e-6:
            return max(raw, justified_tonal_share(abs_notes, k))
        return raw

    return max(_fit(k) for k in ok) if ok else _fit(keys[0]) * 0.5


@check
def notes_in_any_key(s, i, a):
    """The selected tracks hold notes, nearly all in one key (``min_share``, default 0.95) of one
    of ``modes`` (``"major"``, ``"minor"``)."""
    return _key_fit(s, i, a) >= a.get("min_share", 0.95)


def _density(s: Session, i: Session, a: dict[str, Any]) -> float:
    tracks = _role(s, i, a)
    bars = _bar_indices(tracks, a.get("bar_beats", 4.0))
    return len(_role_abs(tracks)) / len(bars) if bars else 0.0


@check
def note_density_in(s, i, a):
    """Notes per bar over the selected tracks (all their clips) lie in [min, max]."""
    return a["min"] <= _density(s, i, a) <= a["max"]


def _velocity(s: Session, i: Session, a: dict[str, Any]) -> float:
    vel = [n.velocity for _, n in _role_abs(_role(s, i, a))]
    return sum(vel) / len(vel) if vel else 0.0


@check
def velocity_mean_in(s, i, a):
    return a["min"] <= _velocity(s, i, a) <= a["max"]


def _groove_share(s: Session, i: Session, a: dict[str, Any]) -> float:
    """Share of the covered bars that show the drum ``pattern``: ``backbeat`` (kick on 1, snare
    or clap on 2 and 4), ``halftime`` (kick on 1, snare or clap on 3), ``fourfloor`` (kick on
    every beat) or ``any`` (a kick and one more piece)."""
    tracks = _role(s, i, a)
    bar = a.get("bar_beats", 4.0)
    bars = _bar_indices(tracks, bar)
    if not bars:
        return 0.0
    hits: dict[int, dict[int, set[float]]] = {b: {} for b in bars}
    for beat, n in _role_abs(tracks):
        k = int(beat / bar + 1e-6)
        if k in hits:
            hits[k].setdefault(n.pitch, set()).add(round(beat - k * bar, 3))
    pattern, good = a.get("pattern", "backbeat"), 0
    for h in hits.values():
        kick = h.get(KICK, set())
        back = h.get(SNARE, set()) | h.get(CLAP, set())
        if pattern == "backbeat":
            ok = 0.0 in kick and {1.0, 3.0} <= back
        elif pattern == "halftime":
            ok = 0.0 in kick and 2.0 in back
        elif pattern == "fourfloor":
            ok = {0.0, 1.0, 2.0, 3.0} <= kick
        else:
            ok = bool(kick) and len(h) >= 2
        good += ok
    return good / len(bars)


@check
def drum_groove(s, i, a):
    return _groove_share(s, i, a) >= a.get("min_share", 0.75)


def _comparable(s: Session) -> dict[str, Any]:
    """A snapshot without internal ID counters or read-only foreign-device params, so creating
    and cleanly deleting/undoing an object still compares equal to the initial session."""
    snap = s.snapshot()
    snap.pop("counters", None)
    for t in snap.get("tracks", []):
        for d in t.get("foreign_devices", []):
            d["params"] = []
    return snap


@check
def state_unchanged(s, i, a):
    return _comparable(s) == _comparable(i)


def _close_progress(val: float, target: float, scale: float) -> float:
    if scale <= 0:
        return 0.0
    return max(0.0, 1.0 - abs(val - target) / scale)


def _range_progress(val: float, lo: float, hi: float, scale: float) -> float:
    if lo <= val <= hi:
        return 1.0
    dist = (lo - val) if val < lo else (val - hi)
    return max(0.0, 1.0 - dist / max(scale, 1e-6))


def _progress_notes_in_key(s: Session, a: dict[str, Any], i: Session | None = None) -> float:
    tracks = resolve(s, i, a["track"])
    ns = [n for t in tracks for n in _notes(t)]
    if not ns:
        return 0.0
    ok = set(scale_classes(a["key"]))
    raw = sum(n.pitch % 12 in ok for n in ns) / len(ns)
    if a.get("allow_resolved_chromatic", True):
        from .musicality import justified_tonal_share, track_notes

        abs_notes = sorted(n for t in tracks for n in track_notes(t))
        return max(raw, justified_tonal_share(abs_notes, a["key"], a.get("bar_beats", 4.0)))
    return raw


def _progress_hits_on_beats(s: Session, i: Session, a: dict[str, Any]) -> float:
    tracks = resolve(s, i, a["track"])
    if not tracks or not a["beats"]:
        return 0.0
    starts = [b for t in tracks for b, n in _abs_notes(t) if n.pitch == a["pitch"]]
    tol = a.get("tol", 1e-6)
    return sum(any(abs(b - x) <= tol for x in starts) for b in a["beats"]) / len(a["beats"])


def _progress_chord_progression(s: Session, i: Session, a: dict[str, Any]) -> float:
    """Share of bars whose notes satisfy the numeral's triad (with extensions/re-strikes)."""
    t = _track(s, a["track"], i)
    if t is None or not a["numerals"]:
        return 0.0
    bar, spread = a.get("bar_beats", 4.0), a.get("spread", 0.25)
    notes = _abs_notes(t)
    base = a.get("start_beat", min((c.start_beat for c in t.clips), default=0.0))
    good = 0
    for k, num in enumerate(a["numerals"]):
        lo, hi = base + k * bar - 1e-6, base + (k + 1) * bar - 1e-6
        win = [(b, n) for b, n in notes if lo <= b < hi]
        good += int(_bar_matches_numeral(win, a["key"], num, bar, spread))
    return good / len(a["numerals"])


def _progress_distinct_pitches(s: Session, i: Session, a: dict[str, Any]) -> float:
    tracks = resolve(s, i, a["track"])
    if not tracks or not a["n"]:
        return 0.0
    return min(1.0, len({n.pitch for t in tracks for n in _notes(t)}) / a["n"])


def _progress_note_count(s: Session, i: Session, a: dict[str, Any]) -> float:
    tracks = resolve(s, i, a["track"])
    if not tracks or not a["n"]:
        return 0.0
    return min(1.0, sum(len(_scoped(t, a)) for t in tracks) / a["n"])


def _progress_notes_every_bar(s: Session, i: Session, a: dict[str, Any]) -> float:
    tracks = resolve(s, i, a["track"])
    clips = [c for t in tracks for c in t.clips]
    if not clips:
        return 0.0
    bar = a.get("bar_beats", 4.0)
    bars = [
        any(k * bar - 1e-6 <= n.start_beat < (k + 1) * bar - 1e-6 for n in c.notes)
        for c in clips
        for k in range(int(round(c.length_beats / bar)))
    ]
    return sum(bars) / len(bars) if bars else 0.0


def _progress_notes_in_key_ratio(
    s: Session, a: dict[str, Any], i: Session | None = None
) -> float:
    min_ratio = float(a.get("min_ratio", 0.85))
    if min_ratio <= 0:
        return 1.0
    return min(1.0, _in_key_duration_ratio(s, a, i) / min_ratio)


def _progress_notes_span(s: Session, i: Session, a: dict[str, Any]) -> float:
    tracks = resolve(s, i, a["track"])
    clips = [c for t in tracks for c in t.clips if c.length_beats > 0]
    if not clips:
        return 0.0
    bar = a.get("bar_beats", 4.0)
    ratios = []
    for c in clips:
        if not c.notes:
            ratios.append(0.0)
        else:
            target = max(c.length_beats - bar, 1e-6)
            ratios.append(min(1.0, max(n.start_beat for n in c.notes) / target))
    return sum(ratios) / len(ratios)


def _progress_notes_pitch_range(s: Session, i: Session, a: dict[str, Any]) -> float:
    tracks = resolve(s, i, a["track"])
    ns = [n for t in tracks for n in _scoped(t, a)]
    if not ns:
        return 0.0
    return sum(a["min"] <= n.pitch <= a["max"] for n in ns) / len(ns)


def _progress_notes_monophonic(s: Session, i: Session, a: dict[str, Any]) -> float:
    t = _track(s, a["track"], i)
    ns = sorted(_abs_notes(t) if t else [], key=lambda x: x[0])
    if len(ns) < 2:
        return 1.0 if ns else 0.0
    ok = sum(
        ns[k][0] + ns[k][1].duration_beats <= ns[k + 1][0] + 1e-6 for k in range(len(ns) - 1)
    )
    return ok / (len(ns) - 1)


def _progress_notes_transposed(s: Session, i: Session, a: dict[str, Any]) -> float:
    t, t0 = _track(s, a["track"], i), _track(i, a["track"])
    if t is None or t0 is None:
        return 0.0
    want = {(c, p + a["offset"], st, d) for c, p, st, d in _note_keys(t0)}
    if not want:
        return 1.0
    got = set(_note_keys(t))
    union = len(want | got)
    return len(want & got) / union if union else 1.0


def _progress_existing_notes_kept(s: Session, i: Session, a: dict[str, Any]) -> float:
    t, t0 = _track(s, a["track"], i), _track(i, a["track"])
    if t is None or t0 is None:
        return 0.0
    want = set(_note_keys(t0))
    if not want:
        return 1.0
    got = set(_note_keys(t))
    return len(want & got) / len(want)


def _progress_existing_notes_kept_except(s: Session, i: Session, a: dict[str, Any]) -> float:
    t, t0 = _track(s, a["track"], i), _track(i, a["track"])
    if t is None or t0 is None:
        return 0.0
    want = {k for k in _note_keys(t0) if k[1] != a["pitch"]}
    got = set(_note_keys(t))
    union = len(want | got)
    return len(want & got) / union if union else 1.0


def _progress_clip_notes_kept(s: Session, i: Session, a: dict[str, Any]) -> float:
    t, t0 = _track(s, a["track"], i), _track(i, a["track"])
    if t is None or t0 is None or not t0.clips:
        return 0.0
    limit = a.get("before_beat")
    now = {c.id: c for c in t.clips}
    scores: list[float] = []
    for c0 in t0.clips:
        c = now.get(c0.id)
        if c is None:
            scores.append(0.0)
            continue
        want = {
            (n.pitch, n.start_beat, n.duration_beats, n.velocity)
            for n in c0.notes
            if limit is None or n.start_beat < limit
        }
        got = {(n.pitch, n.start_beat, n.duration_beats, n.velocity) for n in c.notes}
        union = len(want | got)
        scores.append(len(want & got) / union if union else 1.0)
    return sum(scores) / len(scores)


def _progress_clip_at(s: Session, i: Session, a: dict[str, Any]) -> float:
    t = _track(s, a["track"], i)
    if t is None or not t.clips:
        return 0.0
    best = 0.0
    for c in t.clips:
        start_ok = 1.0 if abs(c.start_beat - a["start_beat"]) < 1e-6 else 0.5
        if a.get("length_beats") is None:
            best = max(best, start_ok)
        else:
            len_ratio = min(c.length_beats, a["length_beats"]) / max(
                c.length_beats, a["length_beats"], 1e-6
            )
            best = max(best, 0.5 * start_ok + 0.5 * len_ratio)
    return best


def _progress_has_device(s: Session, i: Session, a: dict[str, Any]) -> float:
    t = _track(s, a["track"], i)
    if t is None:
        return 0.0
    if "device" in a and any(d.device == a["device"] for d in t.devices):
        return 0.6  # right device loaded, preset/tags not matched yet
    return 0.2 if (t.devices or t.foreign_devices) else 0.0


def _progress_device_param_in(s: Session, i: Session, a: dict[str, Any]) -> float:
    t = _track(s, a["track"], i)
    if t is None:
        return 0.0
    best = 0.0
    for d in t.devices:
        if d.device == a["device"]:
            v = float(d.params.get(a["param"], -1.0))
            best = max(best, _range_progress(v, float(a["min"]), float(a["max"]), 0.5))
    return best


def _progress_device_param_display_in(s: Session, i: Session, a: dict[str, Any]) -> float:
    from openenv_daw.server.sim.catalog import load_catalog

    t = _track(s, a["track"], i)
    if t is None:
        return 0.0
    spec = load_catalog().get(a["device"])
    if not spec or a["param"] not in spec.params:
        return 0.0
    ps = spec.params[a["param"]]
    target = float(a["target"])
    best = 0.0
    for d in t.devices:
        if d.device == a["device"]:
            v = float(ps.to_value(d.params.get(a["param"], ps.default)))
            if ps.scale == "log" and v > 0 and target > 0:
                dist = abs(math.log(v) - math.log(target))
                best = max(best, max(0.0, 1.0 - dist / 2.0))
            else:
                span = max(abs(ps.to_value(1.0) - ps.to_value(0.0)) * 0.5, abs(target), 1.0)
                best = max(best, _close_progress(v, target, span))
    return best


def _progress_tempo_is(s: Session, i: Session, a: dict[str, Any]) -> float:
    return _close_progress(float(s.tempo_bpm), float(a["bpm"]), 40.0)


def _progress_tempo_in(s: Session, i: Session, a: dict[str, Any]) -> float:
    return _range_progress(float(s.tempo_bpm), float(a["min"]), float(a["max"]), 40.0)


def _progress_volume_in(s: Session, i: Session, a: dict[str, Any]) -> float:
    t = _track(s, a["track"], i)
    return _range_progress(float(t.volume_db), float(a["min"]), float(a["max"]), 18.0) if t else 0.0


def _progress_pan_in(s: Session, i: Session, a: dict[str, Any]) -> float:
    t = _track(s, a["track"], i)
    return _range_progress(float(t.pan), float(a["min"]), float(a["max"]), 1.0) if t else 0.0


def _progress_send_in(s: Session, i: Session, a: dict[str, Any]) -> float:
    t, r = _track(s, a["track"], i), _track(s, a["return_track"], i)
    if t is None or r is None:
        return 0.0
    v = float(t.sends.get(r.id, -70.0))
    return _range_progress(v, float(a["min"]), float(a["max"]), 30.0)


def _progress_louder_than(s: Session, i: Session, a: dict[str, Any]) -> float:
    t, o = _track(s, a["track"], i), _track(s, a["other"], i)
    if t is None or o is None:
        return 0.0
    diff = float(t.volume_db - o.volume_db)
    margin = float(a.get("margin_db", 0.1))
    return 1.0 if diff >= margin else max(0.0, 1.0 - (margin - diff) / 18.0)


# Progress of these is only credited in proportion to the notes in key on the same track, so
# padding a clip with out-of-key notes earns no partial credit.
IN_KEY_GATED = ("distinct_pitches_at_least", "notes_every_bar", "note_count_at_least", "notes_span")

PROGRESS: dict[str, Callable[[Session, dict[str, Any]], float]] = {}

# Graded forms that receive (session, initial, args) so role selectors & edit checks work cleanly.
PROGRESS_WITH_INITIAL: dict[str, Callable[[Session, Session, dict[str, Any]], float]] = {
    "distinct_pitches_at_least": _progress_distinct_pitches,
    "notes_every_bar": _progress_notes_every_bar,
    "note_count_at_least": _progress_note_count,
    "notes_in_key": lambda s, i, a: _progress_notes_in_key(s, a, i),
    "hits_on_beats": _progress_hits_on_beats,
    "chord_progression": _progress_chord_progression,
    "notes_in_any_key": _key_fit,
    "notes_in_key_ratio": lambda s, i, a: _progress_notes_in_key_ratio(s, a, i),
    "note_density_in": lambda s, i, a: _band_progress(_density(s, i, a), a["min"], a["max"]),
    "velocity_mean_in": lambda s, i, a: _band_progress(_velocity(s, i, a), a["min"], a["max"]),
    "drum_groove": _groove_share,
    "notes_span": _progress_notes_span,
    "notes_pitch_range": _progress_notes_pitch_range,
    "notes_monophonic": _progress_notes_monophonic,
    "notes_transposed": _progress_notes_transposed,
    "existing_notes_kept": _progress_existing_notes_kept,
    "existing_notes_kept_except": _progress_existing_notes_kept_except,
    "clip_notes_kept": _progress_clip_notes_kept,
    "clip_at": _progress_clip_at,
    "has_device": _progress_has_device,
    "device_param_in": _progress_device_param_in,
    "device_param_display_in": _progress_device_param_display_in,
    "tempo_is": _progress_tempo_is,
    "tempo_in": _progress_tempo_in,
    "volume_in": _progress_volume_in,
    "pan_in": _progress_pan_in,
    "send_in": _progress_send_in,
    "louder_than": _progress_louder_than,
}


def check_progress(
    kind: str,
    session: Session,
    initial: Session,
    args: dict[str, Any],
    in_key: dict[str, float] | None = None,
) -> float:
    """1.0 for a passing check; for a failing one, a share in [0, 1) when the check has a graded
    form, else 0.0. ``in_key`` maps a track/role to its share of notes in key, which scales
    ``IN_KEY_GATED`` kinds on that track (so out-of-key padding earns nothing)."""
    gate = 1.0
    if kind in IN_KEY_GATED and in_key:
        track = args.get("track")
        if isinstance(track, str):
            gate = in_key.get(track, 1.0)
    if run_check(kind, session, initial, args):
        return 1.0 if gate >= 1.0 else min(gate, 0.999)
    if kind in PROGRESS_WITH_INITIAL:
        return min(PROGRESS_WITH_INITIAL[kind](session, initial, args) * gate, 0.999)
    fn = PROGRESS.get(kind)
    return min(fn(session, args) * gate, 0.999) if fn else 0.0


def run_check(kind: str, session: Session, initial: Session, args: dict[str, Any]) -> bool:
    fn = CHECKS.get(kind)
    if fn is None:
        raise KeyError(f"unknown check kind {kind!r}")
    return bool(fn(session, initial, args))
