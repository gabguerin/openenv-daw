"""Originality-preserving symbolic musicality rubrics in [0, 1].

Pure Python (<2 ms per episode, zero external dependencies) using flat-top trapezoidal sweet-spot
bands so diverse valid musical choices experience zero homogenizing gradient inside the band.
Musicality is never a gate: ``score_episode`` blends it into the reward only after every hard gate
passes (see ``score.MUSIC_WEIGHT`` / ``score.STYLE_MUSIC_WEIGHT``).

Calibrated on ``tests/fixtures/reference_melodies.json`` (folk tunes: mean >= 0.80, >= 90% above
0.70; random in-key notes: mean <= 0.40, p90 <= 0.55) and Groove / EMOPIA+ clips."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from openenv_daw.server.music import (
    CLAP,
    GM_BACKBEAT,
    GM_HATS_RIDE,
    GM_KICK,
    KICK,
    SNARE,
    detect_key,
    mood_profiles,
    plausible_keys,
    root_pc,
    scale_classes,
)
from openenv_daw.server.sim.session import Session, Track

AbsNote = tuple[float, int, float, int]  # start, pitch, duration, velocity
STYLE_FINGERPRINTS_PATH = Path(__file__).with_name("style_fingerprints.json")

# Witek / Longuet-Higgins 16-step metrical salience weights (4/4 bar, 16th-note grid)
_METRIC_WEIGHTS_16 = (4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0)

# Chew's Spiral Array geometry constants (r = 1.0, h = sqrt(2/15))
_SPIRAL_H = math.sqrt(2.0 / 15.0)

# Recognized consonant / extended chord interval templates (relative to root, mod 12)
_CHORD_TEMPLATES: tuple[frozenset[int], ...] = (
    frozenset({0, 4, 7}),  # major
    frozenset({0, 3, 7}),  # minor
    frozenset({0, 3, 6}),  # dim
    frozenset({0, 4, 8}),  # aug
    frozenset({0, 2, 7}),  # sus2
    frozenset({0, 5, 7}),  # sus4
    frozenset({0, 4, 7, 11}),  # maj7
    frozenset({0, 4, 7, 10}),  # dom7
    frozenset({0, 3, 7, 10}),  # min7
    frozenset({0, 3, 6, 10}),  # m7b5
    frozenset({0, 3, 6, 9}),  # dim7
    frozenset({0, 4, 7, 9}),  # maj6
    frozenset({0, 3, 7, 9}),  # min6
    frozenset({0, 2, 4, 7}),  # add9
    frozenset({0, 2, 3, 7}),  # madd9
    frozenset({0, 2, 4, 7, 11}),  # maj9
    frozenset({0, 2, 4, 7, 10}),  # dom9
    frozenset({0, 2, 3, 7, 10}),  # min9
    frozenset({0, 4, 7, 10, 5}),  # 11 / sus
    frozenset({0, 5, 7, 10}),  # 7sus4
)
_SHELL_INTERVALS = frozenset({3, 4, 7, 10, 11})  # 2-note shell voicings (3rd/5th/7th)


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def _trapezoid(
    x: float,
    zero_lo: float,
    one_lo: float,
    one_hi: float,
    zero_hi: float,
    floor: float = 0.0,
) -> float:
    """``floor`` outside ``[zero_lo, zero_hi]``, rising linearly to 1 at ``one_lo``, flat to
    ``one_hi``, falling linearly back to ``floor`` at ``zero_hi``."""
    if x <= zero_lo or x >= zero_hi:
        return floor
    if x < one_lo:
        t = (x - zero_lo) / max(one_lo - zero_lo, 1e-9)
        return floor + (1.0 - floor) * t
    if x > one_hi:
        t = (zero_hi - x) / max(zero_hi - one_hi, 1e-9)
        return floor + (1.0 - floor) * t
    return 1.0


def track_notes(t: Track | None) -> list[AbsNote]:
    if t is None:
        return []
    out = [
        (c.start_beat + n.start_beat, n.pitch, n.duration_beats, n.velocity)
        for c in t.clips
        for n in c.notes
    ]
    return sorted(out)


def _line(notes: list[AbsNote]) -> list[AbsNote]:
    """One note per onset (the top note), so chords do not count as leaps."""
    top: dict[float, AbsNote] = {}
    for n in notes:
        k = round(n[0], 3)
        if k not in top or n[1] > top[k][1]:
            top[k] = n
    return [top[k] for k in sorted(top)]


def _expected_bars(tracks: list[Track], bar: float) -> int | None:
    spans = [
        int(round((c.start_beat + c.length_beats) / bar))
        for t in tracks
        for c in t.clips
        if c.length_beats > 0
    ]
    return max(spans) if spans else None


# --- contextual tonal tension & resolution (Lerdahl TPS) ------------------------------------


def _key_diatonic_and_borrowed(key: str) -> tuple[int, str, set[int], set[int], set[int]]:
    """Return ``(tonic, mode, diatonic_pcs, harmonic_minor_pcs, blue_pcs)``."""
    root, mode_raw = key.split()
    tonic = root_pc(root)
    mode = mode_raw.lower()
    diatonic = set(scale_classes(key))
    # Harmonic/melodic minor raised 6th and 7th are standard diatonic minor-key tones
    harm_minor = (
        diatonic | {(tonic + 9) % 12, (tonic + 11) % 12} if mode == "minor" else set(diatonic)
    )
    blue = {(tonic + 3) % 12, (tonic + 6) % 12, (tonic + 10) % 12}
    return tonic, mode, diatonic, harm_minor, blue


def _is_tertian_secondary_or_borrowed(
    window_pcs: set[int], tonic: int, diatonic: set[int]
) -> bool:
    """True if ``window_pcs`` (>= 3 pcs) forms a clean major/minor/dom7/dim triad or 7th whose
    root is a diatonic or standard modal-interchange degree (bIII, bVI, bVII, IV/iv, V/x)."""
    if len(window_pcs) < 3 or len(window_pcs) > 5:
        return False
    allowed_roots = diatonic | {
        (tonic + 3) % 12,
        (tonic + 5) % 12,
        (tonic + 8) % 12,
        (tonic + 10) % 12,
    }
    for r in window_pcs:
        if r not in allowed_roots:
            continue
        rel = frozenset((pc - r) % 12 for pc in window_pcs)
        if rel in _CHORD_TEMPLATES:
            return True
    return False


def _note_tonal_justifications(
    notes: list[AbsNote], key: str, bar: float = 4.0
) -> list[tuple[float, float]]:
    """Return ``[(duration_weight, score)]`` per note under Lerdahl tension-resolution rules."""
    if not notes:
        return []
    tonic, _mode, diatonic, harm_minor, blue = _key_diatonic_and_borrowed(key)
    # Build 2-beat window PC sets for local secondary-dominant / modal-interchange recognition
    win_size = max(bar / 2.0, 1.0)
    win_pcs: dict[int, set[int]] = {}
    for st, p, dur, _v in notes:
        lo_w = int(st // win_size + 1e-6)
        hi_w = int(max(st, st + dur - 1e-6) // win_size + 1e-6)
        for w in range(lo_w, hi_w + 1):
            win_pcs.setdefault(w, set()).add(p % 12)
    borrowed_wins = {
        w for w, pcs in win_pcs.items() if _is_tertian_secondary_or_borrowed(pcs, tonic, diatonic)
    }

    ordered = sorted(notes, key=lambda n: (n[0], n[1]))
    out: list[tuple[float, float]] = []
    for idx, (st, p, dur, _v) in enumerate(ordered):
        w_dur = max(0.05, dur)
        pc = p % 12
        if pc in harm_minor:
            out.append((w_dur, 1.0))
            continue
        w = int(st // win_size + 1e-6)
        if w in borrowed_wins:
            out.append((w_dur, 0.95))
            continue
        # Check stepwise resolution (1-2 semitones) to a diatonic/harmonic-minor note within 2 beats
        resolved = False
        for nxt_st, nxt_p, _nd, _nv in ordered[idx + 1 :]:
            dt = nxt_st - st
            if dt <= 1e-6:
                continue
            if dt > 2.0 + 1e-6:
                break
            if nxt_p % 12 in harm_minor and 1 <= abs(nxt_p - p) <= 2:
                resolved = True
                break
        if not resolved:
            out.append((w_dur, 0.0))
            continue
        # Metrical salience: beats 0 and 2 of a 4/4 bar are strong
        in_bar = st % bar
        strong = abs(in_bar) < 0.125 or abs(in_bar - bar / 2.0) < 0.125
        if not strong:
            out.append((w_dur, 1.0))  # weak-beat passing / neighbor / approach tone
        elif pc in blue:
            out.append((w_dur, 0.90))  # strong-beat resolved blue note
        else:
            out.append((w_dur, 0.90))  # strong-beat resolved appoggiatura
    return out


def justified_tonal_share(notes: list[AbsNote], key: str, bar: float = 4.0) -> float:
    """Duration-weighted share of tones that are diatonic or harmonically/melodically justified."""
    pairs = _note_tonal_justifications(notes, key, bar)
    total = sum(w for w, _ in pairs)
    return sum(w * s for w, s in pairs) / total if total > 1e-9 else 0.0


def tonal_tension_score(
    notes: list[AbsNote], key: str, bar: float = 4.0
) -> tuple[float, dict[str, float]]:
    """Lerdahl tonal tension-resolution score in [0, 1]."""
    if not notes:
        return 0.0, {}
    _, _, diatonic, _, _ = _key_diatonic_and_borrowed(key)
    total = sum(max(0.05, n[2]) for n in notes)
    raw_diatonic = sum(max(0.05, n[2]) for n in notes if n[1] % 12 in diatonic) / max(total, 1e-9)
    justified = justified_tonal_share(notes, key, bar)
    return _clamp(justified), {"justified_tonal": justified, "diatonic_share": raw_diatonic}


# --- melody (Narmour contour + Berlyne complexity + flexible cadences) ----------------------


def _contour_class(iv: int) -> int:
    if iv == 0:
        return 0
    if 1 <= iv <= 2:
        return 1
    if -2 <= iv <= -1:
        return -1
    return 2 if iv > 2 else -2


def _shannon_entropy(counts: Counter[Any]) -> float:
    total = sum(counts.values())
    if total <= 1:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def _diatonic_triads(key: str) -> list[frozenset[int]]:
    pcs = scale_classes(key)
    return [frozenset({pcs[i], pcs[(i + 2) % 7], pcs[(i + 4) % 7]}) for i in range(7)]


def _melody_complexity_subscore(line: list[AbsNote]) -> float:
    """Berlyne Wundt sweet-spot: pitch-class Shannon entropy + online 1st-order Markov IC
    over signed intervals, penalizing both degenerate 2-3 note seesaws and random wide jumps."""
    if len(line) < 4:
        return 0.7
    pc_ent = _shannon_entropy(Counter(n[1] % 12 for n in line))
    ent_score = _trapezoid(pc_ent, 1.0, 1.85, 2.75, 3.30)
    # 1st-order transition diversity over (interval_step, quantized_ioi)
    tokens: list[tuple[int, int]] = []
    ivs: list[int] = []
    for a, b in zip(line, line[1:], strict=False):
        iv = b[1] - a[1]
        ivs.append(abs(iv))
        iv_b = max(-7, min(7, iv))
        ioi_q = min(8, max(1, int(round((b[0] - a[0]) * 4.0))))
        tokens.append((iv_b, ioi_q))
    if len(tokens) < 4:
        return ent_score
    # Mean interval size: folk/pop melodies average 1.5..4.5 semitones; random leaps > 7 semitones
    mean_iv = sum(ivs) / len(ivs)
    iv_band = _trapezoid(mean_iv, 0.4, 1.3, 4.5, 8.0)
    trans = Counter(zip(tokens, tokens[1:], strict=False))
    prev_counts = Counter(tokens[:-1])
    total_tr = len(tokens) - 1
    cond_h = 0.0
    for (prev, _nxt), c in trans.items():
        p_joint = c / total_tr
        p_cond = c / prev_counts[prev]
        cond_h -= p_joint * math.log2(p_cond)
    # Seesaw / mechanical scale runs have cond_h ~ 0..0.3; coherent melodies sit in [0.55, 2.1]
    ic_score = _trapezoid(cond_h, 0.18, 0.55, 2.15, 2.90)
    return 0.35 * ent_score + 0.35 * ic_score + 0.30 * iv_band


def melody_subscores(
    notes: list[AbsNote], key: str, bar: float = 4.0
) -> dict[str, float]:
    line = _line(notes)
    if len(line) < 3:
        return {}
    pitches = [n[1] for n in line]
    ivs = [b - a for a, b in zip(pitches, pitches[1:], strict=False)]
    step_ratio = sum(1 for i in ivs if 0 < abs(i) <= 2) / len(ivs)

    # Arpeggio-aware leap recovery: classical opposite-step recovery OR 3-note tertian arpeggio
    triads = _diatonic_triads(key)
    leaps = [k for k, i in enumerate(ivs) if abs(i) >= 5]
    scored = [k for k in leaps if k + 1 < len(ivs)]
    recovered = 0
    for k in scored:
        classical = ivs[k + 1] * ivs[k] < 0 and abs(ivs[k + 1]) <= 2
        pa, pb, pc = pitches[k] % 12, pitches[k + 1] % 12, pitches[k + 2] % 12
        arp = (
            abs(ivs[k]) in (5, 7, 8, 9, 12)
            and abs(ivs[k + 1]) in (3, 4, 5, 7, 8, 9)
            and any({pa, pb, pc} <= tr for tr in triads)
        )
        if classical or arp:
            recovered += 1
    leap_recovery = (recovered / len(scored)) if scored else 1.0

    # Flexible cadences: allow pickup starts and loopable half-cadence (V) endings
    tonic = root_pc(key.split()[0])
    mode = key.split()[1].lower()
    triad = {tonic, (tonic + (4 if mode == "major" else 3)) % 12, (tonic + 7) % 12}
    dominant = (tonic + 7) % 12
    first_strong = next((n for n in line[:3] if abs(n[0] % bar) < 0.125), line[0])
    start_ok = 1.0 if (pitches[0] % 12 in triad or first_strong[1] % 12 in triad) else 0.0
    end_pc = pitches[-1] % 12
    if end_pc == tonic:
        end_ok = 1.0
    elif end_pc == dominant and start_ok > 0:
        end_ok = 0.80  # loopable half-cadence turnaround back to bar-1 tonic/triad
    elif end_pc in triad:
        end_ok = 0.75
    else:
        end_ok = 0.0
    cadence = 0.35 * start_ok + 0.65 * end_ok
    if line[-1][2] < 1.5 - 1e-6 and end_ok > 0:
        cadence *= 0.85

    gaps = {round(b[0] - a[0], 3) for a, b in zip(line, line[1:], strict=False)}
    durs = {round(n[2], 3) for n in line}
    kinds = len(gaps | durs)
    rhythm = 0.0 if kinds <= 1 else 0.75 if kinds == 2 else 1.0
    if kinds > 7:
        rhythm = 0.6

    # Motivic development: Narmour/Schellenberg contour + inversion (requiring at least one
    # stepwise interval so random leap-zigzags do not count as motifs) + rhythmic IOI 3-grams,
    # penalized by adjacent-bar literal copy-paste loops.
    motif: float | None = None
    if len(ivs) >= 7:
        contours = [_contour_class(i) for i in ivs]
        c_grams = [tuple(contours[k : k + 3]) for k in range(len(contours) - 2)]
        canon_c = Counter(min(g, tuple(-x for x in g)) for g in c_grams)
        rep_c = (
            sum(
                1
                for g in c_grams
                if any(abs(x) == 1 for x in g) and canon_c[min(g, tuple(-x for x in g))] > 1
            )
            / len(c_grams)
        )

        rgaps = [round(b[0] - a[0], 3) for a, b in zip(line, line[1:], strict=False)]
        rgrams = [tuple(rgaps[k : k + 3]) for k in range(len(rgaps) - 2)]
        rc = Counter(rgrams)
        rep_r = sum(1 for g in rgrams if rc[g] > 1) / len(rgrams) if rgrams else 0.0

        nbars = int(max(n[0] for n in line) // bar) + 1
        if nbars >= 2:
            bar_exact = [
                {(int(round((n[0] % bar) * 4.0)), n[1]) for n in line if int(n[0] // bar) == b}
                for b in range(nbars)
            ]
            adj_copies = sum(
                1
                for a, b in zip(bar_exact, bar_exact[1:], strict=False)
                if a and b and (len(a & b) / len(a | b)) >= 0.95
            )
            adj_copy_loop = adj_copies / max(1, nbars - 1)
        else:
            adj_copy_loop = 0.0
        raw_motif = _clamp((0.60 * rep_c + 0.40 * rep_r) / 0.50)
        motif = _clamp(raw_motif * (1.0 - 0.80 * adj_copy_loop))

    span = max(pitches) - min(pitches)
    range_score = _trapezoid(span, 2, 5, 19, 31)

    run = best = 1
    for a, b in zip(pitches, pitches[1:], strict=False):
        run = run + 1 if a == b else 1
        best = max(best, run)
    repeats = _clamp(1 - (best - 3) / 5) if best > 3 else 1.0

    step_score = _trapezoid(step_ratio, 0.15, 0.50, 0.85, 1.0)
    complexity = _melody_complexity_subscore(line)

    subs: dict[str, float | None] = {
        "stepwise": step_score,
        "leap_recovery": leap_recovery,
        "cadence": cadence,
        "rhythm": rhythm,
        "motif": motif,
        "range": range_score,
        "repeats": repeats,
        "complexity": complexity,
    }
    return {k: v for k, v in subs.items() if v is not None}


MELODY_WEIGHTS = {
    "stepwise": 1.6,
    "leap_recovery": 1.2,
    "cadence": 1.2,
    "rhythm": 0.8,
    "motif": 1.1,
    "range": 1.2,
    "repeats": 0.6,
    "complexity": 1.1,
}


def melody_score(
    notes: list[AbsNote],
    key: str,
    bar: float = 4.0,
    expected_bars: int | None = None,
) -> tuple[float, dict[str, float]]:
    subs = melody_subscores(notes, key, bar)
    if not subs:
        return 0.0, {}
    total = sum(MELODY_WEIGHTS[k] for k in subs)
    score = sum(MELODY_WEIGHTS[k] * v for k, v in subs.items()) / total
    # Melodic coherence factor: pure random leaps (stepwise near 0) cannot score high via
    # rhythm/repeats alone, while coherent arpeggios/melodies (>= 0.25 stepwise or high leap
    # recovery) are untouched.
    coherence = min(1.0, 0.45 + 0.55 * max(subs["stepwise"], subs["leap_recovery"]))
    score *= coherence
    if expected_bars and expected_bars > 0:
        covered = len({int(n[0] // bar + 1e-6) for n in notes})
        cov_ratio = min(1.0, covered / expected_bars)
        subs["coverage"] = cov_ratio
        score *= cov_ratio
    return _clamp(score), subs


# --- harmony (Chew 3D Spiral Array + voicing clarity) ---------------------------------------


def _spiral_point(pc: int, tonic: int = 0) -> tuple[float, float, float]:
    """Chew's 3D Spiral Array coordinate for pitch class ``pc`` centered around ``tonic``."""
    # Map pc to signed fifths index k in [-5, 6] relative to tonic
    rel = (pc - tonic) % 12
    k = ((7 * rel + 5) % 12) - 5
    angle = k * (math.pi / 2.0)
    return (math.sin(angle), math.cos(angle), _SPIRAL_H * k)


def _spiral_ce(pcs: list[int], tonic: int = 0) -> tuple[float, float, float]:
    pts = [_spiral_point(pc, tonic) for pc in pcs]
    n = max(len(pts), 1)
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def _euclid3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _sounding_windows(notes: list[AbsNote], win: float) -> list[list[int]]:
    """Sorted unique MIDI pitches sounding in each ``win``-beat window (handles anticipations)."""
    if not notes:
        return []
    max_end = max(n[0] + max(n[2], 0.25) for n in notes)
    n_wins = max(1, int(math.ceil(max_end / win - 1e-6)))
    out: list[list[int]] = []
    for k in range(n_wins):
        lo, hi = k * win, (k + 1) * win
        # Allow up to 0.25-beat anticipation into the window if note sustains across the boundary
        pitches = sorted(
            {
                n[1]
                for n in notes
                if (n[0] < hi - 1e-6 and n[0] + max(n[2], 0.125) > lo + 1e-6)
                or (lo - 0.25 - 1e-6 <= n[0] < lo and n[0] + n[2] >= lo + 0.25)
            }
        )
        if pitches:
            out.append(pitches)
    return out


def _voicing_clarity(pitches: list[int]) -> float:
    """1.0 for triads/7ths/9ths/6ths/add9/sus, 0.85 for 2-note shells; penalize low mud & clusters."""
    pcs = sorted({p % 12 for p in pitches})
    if len(pcs) < 2:
        return 0.0
    # 3-semitone chromatic cluster penalty ({p, p+1, p+2})
    pc_set = set(pcs)
    has_cluster = any(((pc + 1) % 12 in pc_set and (pc + 2) % 12 in pc_set) for pc in pcs)
    # Low-register mud: adjacent pitches < 5 semitones apart below C3 (48)
    sp = sorted(set(pitches))
    has_low_mud = any(b - a < 5 and b < 48 for a, b in zip(sp, sp[1:], strict=False))

    if len(pcs) == 2:
        iv = (pcs[1] - pcs[0]) % 12
        base = 0.85 if (iv in _SHELL_INTERVALS or (12 - iv) in _SHELL_INTERVALS) else 0.35
    else:
        matched = False
        for r in pcs:
            rel = frozenset((pc - r) % 12 for pc in pcs)
            if rel in _CHORD_TEMPLATES:
                matched = True
                break
        base = 1.0 if matched else (0.75 if len(pcs) >= 3 and not has_cluster else 0.35)

    if has_cluster:
        base *= 0.35
    if has_low_mud:
        base *= 0.65
    return _clamp(base)


def chords_score(
    notes: list[AbsNote], bar: float = 4.0, key: str | None = None
) -> tuple[float, dict[str, float]]:
    """Chew Spiral Array harmonic motion + voicing clarity + smooth voice leading."""
    if not notes:
        return 0.0, {}
    win = max(bar / 2.0, 2.0)
    windows = _sounding_windows(notes, win)
    poly_wins = [w for w in windows if len(set(p % 12 for p in w)) >= 2]
    if len(poly_wins) < 2:
        return 0.0, {}

    tonic = root_pc(key.split()[0]) if key else root_pc(detect_key([(n[1], n[2]) for n in notes])[0].split()[0])

    # Spiral Array center-of-effect trajectory across half-bar windows
    ces = [_spiral_ce([p % 12 for p in w], tonic) for w in poly_wins]
    step_dists = [_euclid3(a, b) for a, b in zip(ces, ces[1:], strict=False)]
    motion_rate = sum(1 for d in step_dists if d > 0.15) / len(step_dists)
    motion = _trapezoid(motion_rate, 0.02, 0.20, 0.85, 1.05)

    # Tensile-strain variance (distance from key center)
    origin = _spiral_point(tonic, tonic)
    strains = [_euclid3(ce, origin) for ce in ces]
    strain_std = statistics.pstdev(strains) if len(strains) > 1 else 0.0
    tension_var = _trapezoid(strain_std, 0.01, 0.08, 0.80, 1.40)

    # Voicing clarity across all polyphonic windows
    voicing = sum(_voicing_clarity(w) for w in poly_wins) / len(poly_wins)

    # Deduplicate consecutive identical chords for voice-leading measurement
    distinct_seq: list[list[int]] = [poly_wins[0]]
    for w in poly_wins[1:]:
        if {p % 12 for p in w} != {p % 12 for p in distinct_seq[-1]}:
            distinct_seq.append(w)

    if len(distinct_seq) < 2:
        # Static harmony (e.g. I-I-I-I): motion is 0 -> clamp total well below 0.35
        subs = {
            "motion": 0.0,
            "tension_var": 0.0,
            "voicing": voicing,
            "smoothness": 0.0,
            "common_tones": 0.0,
            "no_parallels": 1.0,
        }
        return _clamp(0.30 * voicing), subs

    moves, common, parallel_pen, pairs = [], [], 0.0, 0
    for a, b in zip(distinct_seq, distinct_seq[1:], strict=False):
        n = min(len(a), len(b))
        moves.append(sum(abs(x - y) for x, y in zip(a[:n], b[:n], strict=True)) / n)
        common.append(len({p % 12 for p in a} & {p % 12 for p in b}) / max(len(a), len(b)))
        lo_iv, hi_iv = (a[-1] - a[0]) % 12, (b[-1] - b[0]) % 12
        same_dir = (b[0] - a[0]) * (b[-1] - a[-1]) > 0
        if lo_iv in (0, 7) and hi_iv == lo_iv and same_dir:
            # Soften parallel-fifth penalty on >=4-note jazz/house voicings
            parallel_pen += 0.5 if (len(a) >= 4 and len(b) >= 4) else 1.0
        pairs += 1

    smooth = _clamp(1.0 - (sum(moves) / len(moves) - 2.0) / 5.0)
    held = _clamp(sum(common) / len(common) / 0.34)
    no_parallel = _clamp(1.0 - parallel_pen / max(pairs, 1))

    subs = {
        "motion": motion,
        "tension_var": tension_var,
        "voicing": voicing,
        "smoothness": smooth,
        "common_tones": held,
        "no_parallels": no_parallel,
    }
    raw = (
        0.25 * motion
        + 0.10 * tension_var
        + 0.20 * voicing
        + 0.25 * smooth
        + 0.05 * held
        + 0.15 * no_parallel
    )
    return _clamp(raw), subs


# --- drums & bass (Witek syncopation + GM role separation) ----------------------------------


def _witek_syncopation_per_bar(notes: list[AbsNote], bar: float = 4.0) -> float:
    """Witek / Longuet-Higgins syncopation index per bar on a 16th-note grid.

    An onset at weak position ``i`` followed by a rest at stronger position ``j`` contributes
    ``(weight[j] - weight[i])``."""
    if not notes:
        return 0.0
    nbars = int(max(n[0] for n in notes) // bar) + 1
    total_sync = 0.0
    for b in range(nbars):
        steps = {
            int(round(((n[0] - b * bar) / bar) * 16.0)) % 16
            for n in notes
            if int(n[0] // bar) == b
        }
        if not steps:
            continue
        bar_sync = 0.0
        for s in steps:
            nxt = (s + 1) % 16
            if nxt not in steps and _METRIC_WEIGHTS_16[nxt] > _METRIC_WEIGHTS_16[s]:
                bar_sync += _METRIC_WEIGHTS_16[nxt] - _METRIC_WEIGHTS_16[s]
        total_sync += bar_sync
    return total_sync / max(nbars, 1)


def drums_score(
    notes: list[AbsNote], bar: float = 4.0, expected_bars: int | None = None
) -> tuple[float, dict[str, float]]:
    """Dynamics, anchoring, Witek syncopation and groove consistency of a drum part."""
    if not notes:
        return 0.0, {}
    vels = [float(n[3]) for n in notes]
    vel_std = statistics.pstdev(vels) if len(vels) > 1 else 0.0
    varied = _trapezoid(vel_std, 0.5, 4.0, 28.0, 45.0) if len(set(vels)) >= 2 else 0.0

    kicks = [n for n in notes if n[1] in GM_KICK]
    backs = [n for n in notes if n[1] in GM_BACKBEAT]
    hats = [n for n in notes if n[1] in GM_HATS_RIDE]

    def louder(a: list[AbsNote], b: list[AbsNote], margin: float) -> float | None:
        if not a or not b:
            return None
        diff = sum(n[3] for n in a) / len(a) - sum(n[3] for n in b) / len(b)
        return 1.0 if diff >= margin else 0.3 if diff > 0 else 0.0

    down = [n for n in kicks if abs(n[0] % bar) < 1e-6]
    other = [n for n in kicks if abs(n[0] % bar) >= 1e-6]
    on = [n for n in hats if abs(n[0] % 1) < 1e-6]
    off = [n for n in hats if abs(n[0] % 1) >= 1e-6]
    signals = [
        x
        for x in (louder(down, other, 5), louder(backs, hats, 5), louder(on, off, 8))
        if x is not None
    ]
    accent = max(signals) if signals else 0.5

    nbars = int(max(n[0] for n in notes) // bar) + 1
    eff_bars = max(nbars, expected_bars or nbars)
    anchor = len({int(n[0] // bar) for n in down}) / max(eff_bars, 1)
    pieces = len({n[1] for n in notes})
    voices = 1.0 if pieces >= 2 else 0.5

    # Witek 16th-grid syncopation inverted-U (floor 0.70 so straight four-on-the-floor still shines)
    sync_idx = _witek_syncopation_per_bar(notes, bar)
    sync_score = _trapezoid(sync_idx, 0.0, 1.5, 10.0, 18.0, floor=0.70)

    # Bar-to-bar groove consistency (protect final-bar turnaround fill when nbars >= 4)
    bars_ = [
        {(round(n[0] % bar, 3), n[1]) for n in notes if int(n[0] // bar) == k}
        for k in range(nbars)
    ]
    core_indices = list(range(nbars - 1)) if nbars >= 4 else list(range(nbars))
    sims = [
        max(
            (len(bars_[k] & b) / len(bars_[k] | b) for j, b in enumerate(bars_) if j != k and (bars_[k] or b)),
            default=0.0,
        )
        for k in core_indices
    ]

    subs: dict[str, float] = {
        "varied": varied,
        "accent": accent,
        "anchor": anchor,
        "voices": voices,
        "syncopation": sync_score,
    }
    if nbars > 1 and sims:
        subs["repeat"] = _clamp(sum(sims) / len(sims) / 0.6)
    weights = {
        "varied": 0.15,
        "accent": 0.15,
        "anchor": 0.22,
        "voices": 0.10,
        "syncopation": 0.10,
        "repeat": 0.28,
    }
    score = sum(weights[k] * v for k, v in subs.items()) / sum(weights[k] for k in subs)
    if expected_bars and expected_bars > 0:
        cov = min(1.0, len({int(n[0] // bar + 1e-6) for n in notes}) / expected_bars)
        subs["coverage"] = cov
        score *= cov
    return _clamp(score), subs


def bass_score(
    notes: list[AbsNote],
    key: str | None = None,
    bar: float = 4.0,
    expected_bars: int | None = None,
) -> tuple[float, dict[str, float]]:
    """Bassline rubric: register grounding, Witek pocket syncopation, root/5th anchoring +
    approach tones, while permitting driving 8th/16th pedal-point ostinatos."""
    if len(notes) < 2:
        return 0.0, {}
    line = _line(notes)
    pitches = [n[1] for n in line]
    mean_pitch = sum(pitches) / len(pitches)
    register = _trapezoid(mean_pitch, 24.0, 32.0, 58.0, 67.0)

    # Witek pocket syncopation (floor 0.75 so driving straight 8th/16th ostinatos pass)
    sync_idx = _witek_syncopation_per_bar(line, bar)
    pocket = _trapezoid(sync_idx, 0.0, 1.0, 9.0, 16.0, floor=0.75)

    # Strong-beat root/fifth/triad stability + weak-beat approach steps
    if key:
        tonic = root_pc(key.split()[0])
        scale = set(scale_classes(key))
    else:
        det_k, _ = detect_key([(n[1], n[2]) for n in line])
        tonic = root_pc(det_k.split()[0])
        scale = set(scale_classes(det_k))
    anchors = {tonic, (tonic + 7) % 12, (tonic + 5) % 12, (tonic + 3) % 12, (tonic + 4) % 12}

    strong_notes = [n for n in line if abs(n[0] % bar) < 0.125 or abs((n[0] % bar) - bar / 2.0) < 0.125]
    if strong_notes:
        anchor_hit = sum(1 for n in strong_notes if n[1] % 12 in anchors) / len(strong_notes)
    else:
        anchor_hit = 0.5
    # Weak-beat approach / scale tones
    tonal_fit = justified_tonal_share(line, key, bar) if key else (
        sum(1 for n in line if n[1] % 12 in scale) / len(line)
    )

    # Velocity & anti-dead-single-note-whole-bar check (driving 8th/16th ostinato is allowed)
    vels = [float(n[3]) for n in line]
    vel_std = statistics.pstdev(vels) if len(vels) > 1 else 0.0
    dynamics = _trapezoid(vel_std, 0.0, 3.0, 25.0, 42.0, floor=0.45)

    nbars = max(1, int(max(n[0] for n in line) // bar) + 1)
    density = len(line) / nbars
    groove_density = _trapezoid(density, 0.5, 2.0, 16.0, 24.0)

    subs = {
        "register": register,
        "pocket": pocket,
        "anchor": _clamp(anchor_hit),
        "tonal_fit": _clamp(tonal_fit),
        "dynamics": dynamics,
        "density": groove_density,
    }
    score = (
        0.25 * register
        + 0.15 * pocket
        + 0.20 * subs["anchor"]
        + 0.20 * subs["tonal_fit"]
        + 0.10 * dynamics
        + 0.10 * groove_density
    )
    if expected_bars and expected_bars > 0:
        cov = min(1.0, len({int(n[0] // bar + 1e-6) for n in line}) / expected_bars)
        subs["coverage"] = cov
        score *= cov
    return _clamp(score), subs


# --- cross-track arrangement ----------------------------------------------------------------


def arrangement_score(
    session: Session,
    initial: Session | None = None,
    bar: float = 4.0,
    key: str | None = None,
) -> tuple[float, dict[str, float]]:
    """Multi-track coherence across ``@drums``, ``@bass``, and ``@tonal``:
    1) bass-chord harmonic lock on strong beats (penalizing minor-9th clashes),
    2) kick-bass 16th-grid pocket lock, and
    3) register stratification + anti-octave-clone penalty."""
    from .checks import resolve

    drums_tr = resolve(session, initial, "@drums")
    bass_tr = resolve(session, initial, "@bass")
    tonal_tr = resolve(session, initial, "@tonal")
    # Separate lowest-register harmonic anchor from upper tonal tracks (works for bass+chords
    # AND for chords+melody accompany_clip tasks without a sub-55 bass track).
    if bass_tr:
        bass_ids = {t.id for t in bass_tr}
        upper_tr = [t for t in tonal_tr if t.id not in bass_ids]
    elif len(tonal_tr) >= 2:
        by_pitch = sorted(
            tonal_tr,
            key=lambda t: sum(n[1] for n in track_notes(t)) / max(len(track_notes(t)), 1),
        )
        bass_tr = [by_pitch[0]]
        upper_tr = by_pitch[1:]
    else:
        upper_tr = tonal_tr

    drum_notes = sorted(n for t in drums_tr for n in track_notes(t))
    bass_notes = sorted(n for t in bass_tr for n in track_notes(t))
    upper_notes = sorted(n for t in upper_tr for n in track_notes(t))

    subs: dict[str, float] = {}
    weights: dict[str, float] = {}

    # 1. Bass-chord harmonic lock & minor-9th clash avoidance
    if bass_notes and upper_notes and bass_tr and upper_tr and {t.id for t in bass_tr} != {t.id for t in upper_tr}:
        win = max(bar / 2.0, 2.0)
        max_end = max(
            max(n[0] + n[2] for n in bass_notes),
            max(n[0] + n[2] for n in upper_notes),
        )
        n_wins = max(1, int(math.ceil(max_end / win - 1e-6)))
        aligned, clashes, active = 0, 0, 0
        for k in range(n_wins):
            lo, hi = k * win, (k + 1) * win
            b_pcs = {n[1] % 12 for n in bass_notes if n[0] < hi - 1e-6 and n[0] + n[2] > lo + 1e-6}
            u_pcs = {n[1] % 12 for n in upper_notes if n[0] < hi - 1e-6 and n[0] + n[2] > lo + 1e-6}
            if not b_pcs or not u_pcs:
                continue
            active += 1
            if b_pcs & u_pcs or any(((u - b) % 12 in (3, 4, 7, 10, 11)) for b in b_pcs for u in u_pcs):
                aligned += 1
            # Minor-9th / minor-2nd clash on strong beat (chord tone 1 semitone above bass)
            if any(((u - b) % 12 == 1) for b in b_pcs for u in u_pcs):
                clashes += 1
        if active > 0:
            subs["bass_chord_lock"] = _clamp((aligned / active) * (1.0 - 0.65 * (clashes / active)))
            weights["bass_chord_lock"] = 0.40

        # 3. Register stratification + anti-octave-clone penalty
        mean_b = sum(n[1] for n in bass_notes) / len(bass_notes)
        mean_u = sum(n[1] for n in upper_notes) / len(upper_notes)
        gap = mean_u - mean_b
        strat = _trapezoid(gap, 2.0, 8.0, 36.0, 48.0)
        b_grid = {(int(round(n[0] * 4.0)), n[1] % 12) for n in bass_notes}
        u_grid = {(int(round(n[0] * 4.0)), n[1] % 12) for n in upper_notes}
        clone_jacc = len(b_grid & u_grid) / max(len(b_grid | u_grid), 1)
        anti_clone = 1.0 if clone_jacc <= 0.85 else _clamp(1.0 - (clone_jacc - 0.85) / 0.15)
        subs["register_strat"] = _clamp(strat * anti_clone)
        weights["register_strat"] = 0.30

    # 2. Kick-bass 16th-grid pocket lock
    kicks = [n for n in drum_notes if n[1] in GM_KICK]
    if kicks and bass_notes:
        k_steps = {int(round(n[0] * 4.0)) for n in kicks}
        b_steps = {int(round(n[0] * 4.0)) for n in bass_notes}
        lock_ratio = len(k_steps & b_steps) / max(min(len(k_steps), len(b_steps)), 1)
        subs["kick_bass_lock"] = _trapezoid(lock_ratio, 0.05, 0.30, 0.92, 1.05, floor=0.35)
        weights["kick_bass_lock"] = 0.30

    if not subs:
        return 0.0, {}
    total_w = sum(weights.values())
    return _clamp(sum(weights[k] * subs[k] for k in subs) / total_w), subs


# --- mood and style -------------------------------------------------------------------------


def _band(x: float, lo: float, hi: float) -> float:
    """1 inside the band, falling to 0 a quarter band-width (or a tenth of the bound) outside it."""
    slack = max((hi - lo) / 4, lo / 10, 1e-6)
    return _trapezoid(x, lo - slack, lo, hi, hi + slack)


def mood_alignment_score(
    notes: list[AbsNote], bars: float, mood: str | None = None, style: str | None = None
) -> tuple[float, dict[str, float]]:
    """How closely the notes' statistics match a profile of ``tasks/mood_profiles.yaml``."""
    prof = mood_profiles()
    n = len(notes)
    if not notes or bars <= 0:
        return 0.0, {}
    vel = sum(x[3] for x in notes) / n
    if mood is not None:
        p = prof["emotions"][mood]
        t = p["tonal"]
        subs = {
            "density": _band(n / bars, *t["density"]),
            "velocity": _band(vel, *t["vel_mean"]),
            "duration": _band(sum(x[2] for x in notes) / n, *t["dur_mean"]),
            "register": _band(sum(x[1] for x in notes) / n, *t["pitch_mean"]),
        }
        keys = plausible_keys([(x[1], x[2]) for x in notes])
        if any(k.split()[1] == p["mode"] for k in keys):
            subs["mode"] = 1.0
        else:
            # Soften binary mode when tonal tension is clean in the detected key
            best_k = keys[0] if keys else detect_key([(x[1], x[2]) for x in notes])[0]
            ts = justified_tonal_share(notes, best_k)
            subs["mode"] = 0.40 if ts >= 0.85 else 0.0
        weights = {"density": 1, "velocity": 2, "duration": 2, "register": 1, "mode": 3}
    else:
        assert style is not None
        p = prof["styles"][style]
        d = p["drums"]
        hat = sum(1 for x in notes if x[1] not in (KICK, SNARE, CLAP)) / bars
        subs = {
            "density": _band(n / bars, *d["density"]),
            "velocity": _band(vel, *d["vel_mean"]),
            "hats": _band(hat, *d["hat_per_bar"]),
        }
        weights = {"density": 1, "velocity": 1, "hats": 1}
    total = sum(weights.values())
    return sum(weights[k] * v for k, v in subs.items()) / total, subs


# --- style fingerprint oracle (1D Wasserstein + quantile trapezoid + theory invariants) ------


@lru_cache(maxsize=1)
def load_style_fingerprints() -> dict[str, dict[str, Any]]:
    """Load the static ``style_fingerprints.json`` fixture (zero external dependencies)."""
    return json.loads(STYLE_FINGERPRINTS_PATH.read_text(encoding="utf-8"))


def _interp_quantile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def wasserstein_1d(emp_values: list[float], ref_quantiles: list[float]) -> float:
    """Pure-Python 1D Wasserstein-1 distance between an empirical sample and reference quantile
    knots (equally spaced from p05..p95)."""
    if not emp_values or not ref_quantiles:
        return 1e6
    sv = sorted(float(v) for v in emp_values)
    m = len(ref_quantiles)
    if m == 1:
        return abs(statistics.mean(sv) - float(ref_quantiles[0]))
    qs = [0.05 + 0.90 * i / (m - 1) for i in range(m)]
    return sum(
        abs(_interp_quantile(sv, q) - float(rq)) for q, rq in zip(qs, ref_quantiles, strict=True)
    ) / m


def w1_similarity(emp_values: list[float], ref_quantiles: list[float], alpha: float) -> float:
    """Bounded similarity in (0, 1]: ``exp(-alpha * W1(emp, ref))``."""
    if not emp_values or not ref_quantiles:
        return 0.0
    return math.exp(-alpha * wasserstein_1d(emp_values, ref_quantiles))


def _band_score(val: float, band: list[float]) -> float:
    p05, p20, p80, p95 = (float(x) for x in band)
    if p20 <= p05:
        p05 = p20 - 1e-4
    if p95 <= p80:
        p95 = p80 + 1e-4
    return _trapezoid(val, p05, p20, p80, p95)


def style_score(
    notes: list[AbsNote],
    style: str,
    key: str | None = None,
    bar: float = 4.0,
) -> tuple[float, dict[str, float]]:
    """Continuous style-fingerprint + theory-invariant score in [0, 1] for RLVR GRPO & DPO."""
    fps = load_style_fingerprints()
    fp = fps.get(style)
    if fp is None:
        raise ValueError(f"unknown style fingerprint {style!r}")
    if len(notes) < 3:
        return 0.0, {}

    max_end = max(n[0] + n[2] for n in notes)
    bars = max(1, int(math.ceil(max_end / bar - 1e-6)))
    pitches = [n[1] for n in notes]
    vels = [float(n[3]) for n in notes]

    onset_groups: dict[float, list[AbsNote]] = {}
    for n in notes:
        bucket = round(n[0] * 16.0) / 16.0
        onset_groups.setdefault(bucket, []).append(n)
    sorted_onsets = sorted(onset_groups.keys())
    iois = [
        sorted_onsets[i + 1] - sorted_onsets[i]
        for i in range(len(sorted_onsets) - 1)
        if sorted_onsets[i + 1] - sorted_onsets[i] > 1e-6
    ]

    notes_per_bar = len(notes) / bars
    avg_poly = sum(len(onset_groups[t]) for t in sorted_onsets) / max(1, len(sorted_onsets))
    off_beat = sum(1 for t in sorted_onsets if abs(t - round(t)) > 0.08)
    sync_ratio = off_beat / max(1, len(sorted_onsets))
    vel_std = statistics.pstdev(vels) if len(vels) > 1 else 0.0
    pitch_span = float(max(pitches) - min(pitches))

    ioi_w1 = w1_similarity(iois, fp["ioi_quantiles"], float(fp["w1_ioi_alpha"]))
    vel_w1 = w1_similarity(vels, fp["vel_quantiles"], float(fp["w1_vel_alpha"]))
    density = _band_score(notes_per_bar, fp["notes_per_bar"])
    poly = _band_score(avg_poly, fp["avg_polyphony"])
    sync = _band_score(sync_ratio, fp["syncopation"])
    dyn = _band_score(vel_std, fp["vel_std"])
    span = _band_score(pitch_span, fp["pitch_span"])

    subs: dict[str, float] = {
        "ioi_w1": ioi_w1,
        "vel_w1": vel_w1,
        "density": density,
        "polyphony": poly,
        "syncopation": sync,
        "vel_std": dyn,
        "pitch_span": span,
    }
    weights: dict[str, float] = {
        "ioi_w1": 2.0,
        "vel_w1": 1.5,
        "density": 1.0,
        "polyphony": 1.2,
        "syncopation": 1.5,
        "vel_std": 1.8,
        "pitch_span": 1.0,
    }

    kind = fp.get("kind", "chords")
    if key and kind != "drums":
        ratio = justified_tonal_share(notes, key, bar)
        min_req = float(fp.get("in_key_min", 0.85))
        subs["in_key"] = _clamp(ratio / max(min_req, 1e-6))
        weights["in_key"] = 1.5

    if kind == "chords":
        vl, _ = chords_score(notes, bar, key=key)
        subs["voice_leading"] = vl
        weights["voice_leading"] = 2.0
        ext_min = float(fp.get("extension_min", 0.0))
        if ext_min > 0:
            by_bar_pcs: dict[int, set[int]] = {}
            for st, p, _d, _v in notes:
                by_bar_pcs.setdefault(int(st // bar + 1e-6), set()).add(p % 12)
            ext_frac = sum(1 for pcs in by_bar_pcs.values() if len(pcs) >= 4) / max(
                1, len(by_bar_pcs)
            )
            subs["extensions"] = _clamp(ext_frac / ext_min)
            weights["extensions"] = 1.5
    elif kind == "drums":
        dr, _ = drums_score(notes, bar)
        subs["groove_accents"] = dr
        weights["groove_accents"] = 1.5
    elif kind == "bass":
        bs, _ = bass_score(notes, key=key, bar=bar)
        subs["bass_groove"] = bs
        weights["bass_groove"] = 2.0
    else:
        # Melody / arp: Berlyne complexity + distinct pitch-class guard against 2-note octave toggles
        line = _line(notes)
        comp = _melody_complexity_subscore(line)
        n_pcs = len({n[1] % 12 for n in line})
        pc_var = _clamp((n_pcs - 1) / 3.0)
        subs["melodic_structure"] = _clamp(0.65 * comp + 0.35 * pc_var)
        weights["melodic_structure"] = 1.8

    total_w = sum(weights[k] for k in subs)
    score = sum(weights[k] * subs[k] for k in subs) / total_w
    if vel_std < 1.0:
        score *= 0.55
    return _clamp(score), subs


# --- task level -----------------------------------------------------------------------------


def _tracks(s: Session, initial: Session | None, ref: str) -> list[Track]:
    from .checks import resolve

    return resolve(s, initial, ref)


def covered_bars(tracks: list[Track], bar: float) -> int:
    """Number of bars a clip of one of the tracks covers."""
    from .checks import _bar_indices

    return len(_bar_indices(tracks, bar))


def is_fingerprint_style(style: str | None) -> bool:
    """True when ``style`` names a Wasserstein fingerprint in ``style_fingerprints.json``."""
    return bool(style) and style in load_style_fingerprints()


def score_spec(
    spec: Any, session: Session, initial: Session | None = None
) -> tuple[float, dict[str, float]]:
    """Score one spec on the final ``session``; ``initial`` lets ``@new.`` selectors leave out
    the tracks the task started with."""
    if spec.kind == "arrangement":
        return arrangement_score(session, initial, spec.bar_beats, spec.key)
    tracks = _tracks(session, initial, spec.track)
    notes = sorted(n for t in tracks for n in track_notes(t))
    exp_bars = _expected_bars(tracks, spec.bar_beats)
    if spec.kind == "melody":
        return melody_score(notes, spec.key, spec.bar_beats, expected_bars=exp_bars)
    if spec.kind == "chords":
        return chords_score(notes, spec.bar_beats, key=spec.key)
    if spec.kind == "drums":
        return drums_score(notes, spec.bar_beats, expected_bars=exp_bars)
    if spec.kind == "bass":
        return bass_score(notes, key=spec.key, bar=spec.bar_beats, expected_bars=exp_bars)
    if spec.kind == "style" and is_fingerprint_style(getattr(spec, "style", None)):
        return style_score(notes, spec.style, spec.key, spec.bar_beats)
    if spec.kind in ("mood", "style"):
        return mood_alignment_score(
            notes,
            covered_bars(tracks, spec.bar_beats),
            spec.mood if spec.kind == "mood" else None,
            spec.style if spec.kind == "style" else None,
        )
    raise ValueError(f"unknown music spec kind {spec.kind!r}")


def musicality(
    specs: list[Any], session: Session, initial: Session | None = None
) -> tuple[float | None, dict[str, Any]]:
    """Mean score over the task's music specs (``None`` when the task has none) and per-spec
    sub-scores."""
    if not specs:
        return None, {}
    scores, detail = [], {}
    for sp in specs:
        s, subs = score_spec(sp, session, initial)
        scores.append(s)
        label = (
            f"{sp.style}:{sp.track}" if getattr(sp, "style", None) else f"{sp.kind}:{sp.track}"
        )
        detail[label] = {
            "score": round(s, 4),
            **{k: round(v, 3) for k, v in subs.items()},
        }
    return sum(scores) / len(scores), detail


__all__ = [
    "arrangement_score",
    "bass_score",
    "chords_score",
    "drums_score",
    "justified_tonal_share",
    "load_style_fingerprints",
    "melody_score",
    "mood_alignment_score",
    "musicality",
    "scale_classes",
    "style_score",
    "tonal_tension_score",
    "track_notes",
    "w1_similarity",
    "wasserstein_1d",
]
