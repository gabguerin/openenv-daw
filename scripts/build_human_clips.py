"""Build the human clip bank: 4 and 8 bar clips of human-played drums (Groove MIDI Dataset) and
emotion-labelled pop piano (EMOPIA+, optionally POP909), cleaned to what the simulator accepts.

uv run --extra corpus python scripts/build_human_clips.py [--include-pop909] [--write-manifest]
                                                          [--bench] [--out outputs/corpora]

Downloads (checked against server/tasks/clip_manifest.yaml) go to ``<out>/cache``. Everything under
``outputs/`` is gitignored: the clips carry the licences of their sources (see the manifest) and are
never committed. Output: ``<out>/human_clips.jsonl``, one clip per line:

    {"id", "source", "split" (train|bench), "kind" (drums|tonal), "bars", "length_beats", "bpm",
     "group" (song or session: a group never straddles train and bench), "tracks": {role: [note]},
     "stats", plus "style"/"archetype"/"pattern" (drums) or "key"/"mood"/"quadrant" (tonal)}

A note is ``{"pitch", "start_beat", "duration_beats", "velocity"}`` relative to the clip, on a
quarter-beat grid, with no same-pitch overlaps, so ``insert_midi_notes`` always accepts it.
Cleaning: 4/4 only; drums remapped from the Roland TD-11 to the kit's General MIDI pitches and
placed on the bar by finding the downbeat; tonal clips keep a window only when its key is
confirmed (human key labels where EMOPIA+ has them, key-profile correlation otherwise)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

PKG = Path(__file__).resolve().parents[1]
MANIFEST = PKG / "server" / "tasks" / "clip_manifest.yaml"
BAR = 4.0
KICK, SNARE, CLAP, CLOSED_HAT, OPEN_HAT = 36, 38, 39, 42, 46

# Roland TD-11 (and General MIDI) drum pitches -> the five pieces of the simulator's drum_kit.
SNARES = {38: SNARE, 40: SNARE, 37: SNARE}
HATS = {42: CLOSED_HAT, 22: CLOSED_HAT, 44: CLOSED_HAT, 46: OPEN_HAT, 26: OPEN_HAT}
RIDES = {51: CLOSED_HAT, 59: CLOSED_HAT, 53: CLOSED_HAT}  # folded in only when the clip has no hats
KICKS = {36: KICK, 35: KICK}

PCS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
# Krumhansl-Schmuckler key profiles
KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

Note = dict[str, Any]
Raw = tuple[float, int, float, int]  # start beat, pitch, duration in beats, velocity


# --- reading MIDI ----------------------------------------------------------------------------


def read_midi(data: bytes) -> dict[str, Any]:
    """Notes per track in beats (ticks / ticks_per_beat), the time signatures and tempos seen."""
    import mido

    mid = mido.MidiFile(file=io.BytesIO(data))
    tracks: dict[str, list[Raw]] = {}
    sigs: set[tuple[int, int]] = set()
    tempos: list[float] = []
    for i, tr in enumerate(mid.tracks):
        name, t = tr.name or f"track{i}", 0
        open_: dict[tuple[int, int], tuple[int, int]] = {}
        out: list[Raw] = []
        for m in tr:
            t += m.time
            if m.type == "time_signature":
                sigs.add((m.numerator, m.denominator))
            elif m.type == "set_tempo":
                tempos.append(mido.tempo2bpm(m.tempo))
            elif m.type == "note_on" and m.velocity > 0:
                open_[(m.channel, m.note)] = (t, m.velocity)
            elif m.type in ("note_off", "note_on") and (m.channel, m.note) in open_:
                t0, vel = open_.pop((m.channel, m.note))
                tpb = mid.ticks_per_beat
                out.append((t0 / tpb, m.note, max(t - t0, 1) / tpb, vel))
        if out:
            tracks.setdefault(name, []).extend(out)
    return {"tracks": tracks, "time_sigs": sigs, "tempos": tempos}


# --- cleaning (pure) -------------------------------------------------------------------------


def snap(x: float, grid: float) -> float:
    return round(x / grid) * grid


def window(notes: list[Raw], start: float, bars: int) -> list[Raw]:
    """Notes starting inside ``bars`` bars from ``start``, clip-relative, cut at the clip end."""
    end = start + bars * BAR
    return [
        (s - start, p, min(d, end - s), v) for s, p, d, v in notes if start - 1e-6 <= s < end - 1e-6
    ]


def clean(notes: list[Raw], length: float, grid: float, max_notes: int, fixed: float | None = None):
    """Quantized, overlap-free notes as insertable dicts, or None when the window is unusable (no
    notes, or more than ``max_notes``: a clip is rejected rather than thinned)."""
    best: dict[tuple[float, int], int] = {}
    dur: dict[tuple[float, int], float] = {}
    for s, p, d, v in notes:
        st = snap(s, grid)
        if not 0 <= st < length - 1e-9 or not 0 <= p <= 127:
            continue
        k = (st, p)
        best[k] = max(best.get(k, 0), max(1, min(127, int(v))))
        dur[k] = max(dur.get(k, 0.0), max(grid, snap(d, grid)))
    by_pitch: dict[int, list[float]] = defaultdict(list)
    for st, p in best:
        by_pitch[p].append(st)
    out: list[Note] = []
    for p, starts in by_pitch.items():
        starts.sort()
        for i, st in enumerate(starts):
            nxt = starts[i + 1] if i + 1 < len(starts) else length
            d = fixed if fixed is not None else dur[(st, p)]
            d = min(d, nxt - st, length - st)
            if d < grid - 1e-9:
                continue
            out.append(
                {"pitch": p, "start_beat": st, "duration_beats": d, "velocity": best[(st, p)]}
            )
    out.sort(key=lambda n: (n["start_beat"], n["pitch"]))
    return out if 0 < len(out) <= max_notes else None


def off_grid_share(notes: list[Raw], grid: float = 0.25, tol: float = 0.1) -> float:
    return sum(abs(s - snap(s, grid)) > tol for s, *_ in notes) / max(len(notes), 1)


def remap_drums(notes: list[Raw]) -> list[Raw]:
    """Roland TD-11 pitches to kick, snare, closed and open hat (toms and cymbals are dropped;
    ride cymbals become the hat when the clip has none, as in jazz)."""
    has_hat = any(p in HATS for _, p, _, _ in notes)
    table = {**KICKS, **SNARES, **HATS, 39: CLAP, **({} if has_hat else RIDES)}
    return [(s, table[p], d, v) for s, p, d, v in notes if p in table]


def _near(pos: float, beat: float) -> bool:
    return min(abs(pos - beat), BAR - abs(pos - beat)) < 0.15


def _near(pos: float, beat: float) -> bool:
    return min(abs(pos - beat), BAR - abs(pos - beat)) < 0.15


def bar_phase(notes: list[Raw]) -> int:
    """Which beat (0..3) of the recording is beat 1 of a bar: kick on the downbeat and snare on 2
    and 4 are the evidence. Clips do not start on a bar line (the first hit of a take is often on
    beat 3)."""
    best, phase = -1.0, 0
    for ph in range(4):
        score = 0.0
        for s, p, _, _ in notes:
            pos = (s - ph) % BAR
            if p == KICK and _near(pos, 0):
                score += 1
            elif p in (SNARE, CLAP) and (_near(pos, 1) or _near(pos, 3)):
                score += 1
        if score > best:
            best, phase = score, ph
    return phase


def groove_pattern(clip: list[Note], bars: int) -> tuple[str, float]:
    """``backbeat`` (snare or clap on beats 2 and 4), ``halftime`` (on beat 3) or ``open``, with
    the share of bars that show it."""

    def share(beats: tuple[float, ...]) -> float:
        hit = 0
        for b in range(bars):
            pos = {
                n["start_beat"] - b * BAR
                for n in clip
                if n["pitch"] in (SNARE, CLAP) and b * BAR <= n["start_beat"] < (b + 1) * BAR
            }
            hit += any(abs(p - x) < 1e-6 for p in pos for x in beats)
        return hit / bars

    back, half = share((1.0, 3.0)), share((2.0,))
    if back >= half and back >= 0.5:
        return "backbeat", back
    if half >= 0.5:
        return "halftime", half
    return "open", max(back, half)


def drum_stats(clip: list[Note], bars: int) -> dict[str, Any]:
    vel = [n["velocity"] for n in clip]
    pieces = Counter(n["pitch"] for n in clip)
    return {
        "density": round(len(clip) / bars, 2),
        "vel_mean": round(statistics.fmean(vel), 1),
        "voices": len(pieces),
        "kick_bars": sum(
            any(n["pitch"] == KICK and b * BAR <= n["start_beat"] < (b + 1) * BAR for n in clip)
            for b in range(bars)
        )
        / bars,
        "hat_per_bar": round((pieces[CLOSED_HAT] + pieces[OPEN_HAT]) / bars, 2),
    }


def pc_hist(notes: list[Raw] | list[Note]) -> list[float]:
    h = [0.0] * 12
    for n in notes:
        if isinstance(n, dict):
            h[n["pitch"] % 12] += n["duration_beats"]
        else:
            h[n[1] % 12] += n[2]
    return h


def _corr(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / 12, sum(b) / 12
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else 0.0


def detect_key(notes: list[Raw] | list[Note]) -> tuple[str, float]:
    """The Krumhansl-Schmuckler key (``"F# minor"``) and its profile correlation."""
    hist = pc_hist(notes)
    best = ("C major", -2.0)
    for root in range(12):
        rot = hist[root:] + hist[:root]
        for mode, prof in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            c = _corr(rot, prof)
            if c > best[1]:
                best = (f"{PCS[root]} {mode}", c)
    return best


def in_key_share(notes: list[Raw] | list[Note], key: str) -> float:
    root, mode = key.split()
    r = PCS.index(root)
    ok = {(r + s) % 12 for s in (MAJOR if mode == "major" else MINOR)}
    hist = pc_hist(notes)
    total = sum(hist)
    return sum(h for pc, h in enumerate(hist) if pc in ok) / total if total else 0.0


def human_key(label: str) -> str:
    """EMOPIA+ key labels: upper case major (``"C#"``), lower case minor (``"f#"``)."""
    return f"{label[0].upper()}{label[1:]} {'major' if label[0].isupper() else 'minor'}"


def track_stats(clip: list[Note], bars: int) -> dict[str, float]:
    return {
        "density": round(len(clip) / bars, 2),
        "vel_mean": round(statistics.fmean(n["velocity"] for n in clip), 1),
        "dur_mean": round(statistics.fmean(n["duration_beats"] for n in clip), 2),
        "pitch_mean": round(statistics.fmean(n["pitch"] for n in clip), 1),
    }


def chord_phase(chords: list[Raw]) -> int:
    """Beat (0..3) at which chords change most often: the bar line."""
    starts = Counter(round(s) % 4 for s, *_ in chords if abs(s - round(s)) < 0.15)
    return max(range(4), key=lambda ph: starts.get(ph, 0))


def pick(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """The first ``n`` items in a stable pseudo-random order (the same archive gives the same clips)."""
    return sorted(items, key=lambda c: hashlib.sha1(c["id"].encode()).hexdigest())[:n]


def bench_group(group: str) -> bool:
    return int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) % 4 == 0


# --- sources ---------------------------------------------------------------------------------


def fetch(name: str, spec: dict[str, Any], cache: Path) -> zipfile.ZipFile:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.zip"
    if not path.exists():
        print(f"downloading {spec['url']}", file=sys.stderr)
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "openenv-daw-corpus"})
        path.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    raw = path.read_bytes()
    for algo in ("sha256", "md5"):
        if algo in spec and hashlib.new(algo, raw).hexdigest() != spec[algo]:
            path.unlink()
            raise SystemExit(f"{name}: {algo} mismatch; deleted {path}")
    return zipfile.ZipFile(io.BytesIO(raw))


def groove_clips(zf: zipfile.ZipFile, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    sel, grid = cfg["selection"], cfg["selection"]["grid"]
    g = sel["groove"]
    root = next(n for n in zf.namelist() if n.endswith("info.csv")).rsplit("info.csv", 1)[0]
    rows = list(csv.DictReader(io.StringIO(zf.read(root + "info.csv").decode())))
    out = []
    for r in rows:
        style = r["style"].split("/")[0].split("-")[0]
        arche = cfg["groove_styles"].get(style)
        bpm = int(r["bpm"])
        if (
            arche is None
            or r["beat_type"] != g["beat_type"]
            or r["time_signature"] != g["time_signature"]
            or not g["bpm"][0] <= bpm <= g["bpm"][1]
        ):
            continue
        midi = read_midi(zf.read(root + r["midi_filename"]))
        raw = remap_drums([n for ns in midi["tracks"].values() for n in ns])
        if (
            len(midi["time_sigs"] - {(4, 4)})
            or not raw
            or off_grid_share(raw) > g["max_off_grid_share"]
        ):
            continue
        phase, end = bar_phase(raw), max(s for s, *_ in raw)
        for bars in sel["bars"]:
            starts = [phase + k * bars * BAR for k in range(int((end - phase) // (bars * BAR)))]
            mid_ = end / 2
            for st in sorted(starts, key=lambda x: abs(x + bars * BAR / 2 - mid_)):
                length = bars * BAR
                clip = clean(
                    window(raw, st, bars), length, grid, sel["max_notes"][bars], fixed=grid
                )
                if clip is None or len({n["pitch"] for n in clip}) < 2:
                    continue
                pattern, share = groove_pattern(clip, bars)
                if pattern == "open" and arche != "jazz_chill":
                    continue
                stats = drum_stats(clip, bars)
                if stats["kick_bars"] < 0.5 or any(
                    not any(b * BAR <= n["start_beat"] < (b + 1) * BAR for n in clip)
                    for b in range(bars)
                ):
                    continue
                out.append(
                    {
                        "id": f"groove:{r['id'].replace('/', '_')}:b{bars}",
                        "source": "groove",
                        "split": "bench" if r["split"] in ("test", "validation") else "train",
                        "kind": "drums",
                        "bars": bars,
                        "length_beats": length,
                        "bpm": bpm,
                        "group": r["session"],
                        "style": style,
                        "archetype": arche,
                        "pattern": pattern,
                        "tracks": {"drums": clip},
                        "stats": {**stats, "backbeat_share": round(share, 2)},
                    }
                )
                break
    return out


def _tonal_clip(
    cid: str,
    source: str,
    group: str,
    tracks: dict[str, list[Raw]],
    bpm: int,
    key: str | None,
    sel: dict[str, Any],
    extra: dict[str, Any],
) -> list[dict[str, Any]]:
    """One 4-bar and one 8-bar window of a clip's roles, when the key holds up."""
    grid, out = sel["grid"], []
    anchor = tracks.get("chords") or tracks.get("melody") or []
    if not anchor:
        return out
    phase = chord_phase(anchor)
    end = max(s for ns in tracks.values() for s, *_ in ns)
    for bars in sel["bars"]:
        length = bars * BAR
        for k in range(int((end - phase) // length)):
            st = phase + k * length
            roles: dict[str, list[Note]] = {}
            for role, ns in tracks.items():
                c = clean(window(ns, st, bars), length, grid, sel["max_notes"][bars])
                if c is not None and len(c) >= bars:
                    roles[role] = c
            if not {"melody", "chords"} <= set(roles):
                continue
            allnotes = [n for ns in roles.values() for n in ns]
            use, corr = key, 1.0
            if use is None:
                use, corr = detect_key(allnotes)
                if corr < sel["tonal"]["min_corr"]:
                    continue
            if in_key_share(allnotes, use) < sel["tonal"]["min_in_key"]:
                continue
            out.append(
                {
                    "id": f"{cid}:b{bars}",
                    "source": source,
                    "split": "bench" if bench_group(group) else "train",
                    "kind": "tonal",
                    "bars": bars,
                    "length_beats": length,
                    "bpm": bpm,
                    "group": group,
                    "key": use,
                    "key_source": "human" if key else f"profile r={corr:.2f}",
                    "tracks": roles,
                    "stats": {r: track_stats(ns, bars) for r, ns in roles.items()},
                    **extra,
                }
            )
            break
    return out


def emopia_clips(zf: zipfile.ZipFile, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    sel = cfg["selection"]
    root = next(n for n in zf.namelist() if n.endswith("adjust_keyname.json")).rsplit(
        "adjust_keyname.json", 1
    )[0]
    keys = json.loads(zf.read(root + "adjust_keyname.json"))
    roles = sel["tonal"]["roles"]
    out = []
    for name in sorted(
        n for n in zf.namelist() if n.startswith(root + "midis/") and n.endswith(".mid")
    ):
        stem = Path(name).stem  # Q1_<youtube id>_<segment>
        quad, rest = stem.split("_", 1)
        song = rest.rsplit("_", 1)[0]
        midi = read_midi(zf.read(name))
        if midi["time_sigs"] - {(4, 4)} or quad not in cfg["quadrants"]:
            continue
        tracks = {roles[k]: v for k, v in midi["tracks"].items() if k in roles}
        bpm = int(round(statistics.median(midi["tempos"]))) if midi["tempos"] else 100
        label = keys.get(stem)
        out += _tonal_clip(
            f"emopia:{stem}",
            "emopia+",
            f"emopia:{song}",
            tracks,
            bpm,
            human_key(label) if label else None,
            sel,
            {"quadrant": quad, "mood": cfg["quadrants"][quad]},
        )
    return out


POP_KEYS = {"b": -1, "#": 1}


def pop909_clips(zf: zipfile.ZipFile, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Melody and accompaniment of single-key, constant-tempo, 4/4 songs (no mood label). The
    arrangements are on a constant MIDI tempo, so ticks are already on the beat grid."""
    sel = cfg["selection"]
    out = []
    for name in sorted(zf.namelist()):
        parts = name.split("/")
        if len(parts) != 4 or parts[1] != "POP909" or not name.endswith(f"{parts[2]}.mid"):
            continue
        song = parts[2]
        midi = read_midi(zf.read(name))
        keyfile = name.rsplit("/", 1)[0] + "/key_audio.txt"
        segs = [ln.split() for ln in zf.read(keyfile).decode().splitlines() if ln.strip()]
        if midi["time_sigs"] != {(4, 4)} or len(set(midi["tempos"])) != 1 or len(segs) != 1:
            continue
        tonic, mode = segs[0][2].split(":")
        if mode not in ("maj", "min"):
            continue
        pc = PCS.index(tonic[0]) + sum(POP_KEYS[c] for c in tonic[1:])
        key = f"{PCS[pc % 12]} {'major' if mode == 'maj' else 'minor'}"
        tr = midi["tracks"]
        tracks = {"melody": tr.get("MELODY", []), "chords": tr.get("PIANO", [])}
        out += _tonal_clip(
            f"pop909:{song}",
            "pop909",
            f"pop909:{song}",
            tracks,
            int(round(midi["tempos"][0])),
            key,
            sel,
            {},
        )
    return out


# --- curation --------------------------------------------------------------------------------


def curate(clips: list[dict[str, Any]], per_bucket: dict[str, int]) -> list[dict[str, Any]]:
    """At most ``per_bucket[split]`` clips per (archetype or quadrant, bars): half as many for
    8-bar clips; sources without a label (POP909) are bucketed by source."""
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for c in clips:
        label = c.get("archetype") or c.get("quadrant") or c["source"]
        buckets[(label, c["bars"], c["split"])].append(c)
    kept = []
    for (_, bars, split), items in sorted(buckets.items(), key=str):
        kept += pick(items, max(per_bucket[split] // (1 if bars == 4 else 2), 1))
    return sorted(kept, key=lambda c: c["id"])


def summarize(clips: list[dict[str, Any]]) -> str:
    c = Counter((x["source"], x["split"], x["bars"]) for x in clips)
    return "\n".join(f"  {k}: {v}" for k, v in sorted(c.items()))


def manifest_entry(c: dict[str, Any]) -> dict[str, Any]:
    keep = ("id", "source", "split", "bars", "bpm", "key", "archetype", "style", "quadrant", "mood")
    return {k: c[k] for k in keep if k in c}


def write_manifest(clips: list[dict[str, Any]]) -> None:
    text = MANIFEST.read_text()
    head = text[: text.index("clips: []") if "clips: []" in text else text.index("\nclips:\n") + 1]
    body = yaml.safe_dump({"clips": [manifest_entry(c) for c in clips]}, sort_keys=False, width=200)
    MANIFEST.write_text(head + body)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("outputs/corpora"))
    ap.add_argument("--include-pop909", action="store_true")
    ap.add_argument(
        "--write-manifest", action="store_true", help="record the clip ids in the manifest"
    )
    ap.add_argument(
        "--bench", action="store_true", help="also build outputs/bench/mood_style_bench.jsonl"
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(MANIFEST.read_text())
    cache = args.out / "cache"
    clips = groove_clips(fetch("groove", cfg["sources"]["groove"], cache), cfg)
    clips += emopia_clips(fetch("emopia_plus", cfg["sources"]["emopia_plus"], cache), cfg)
    if args.include_pop909:
        clips += pop909_clips(fetch("pop909", cfg["sources"]["pop909"], cache), cfg)
    kept = curate(clips, cfg["selection"]["per_bucket"])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "human_clips.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in kept))
    print(f"{len(clips)} clean clips, kept {len(kept)} -> {path}\n{summarize(kept)}")
    if args.write_manifest:
        write_manifest(kept)
        print(f"clip ids -> {MANIFEST}")
    if args.bench:
        from openenv_daw.server.tasks.generators import build_bench

        bench = args.out.parent / "bench" / "mood_style_bench.jsonl"
        bench.parent.mkdir(parents=True, exist_ok=True)
        tasks = build_bench([c for c in kept if c["split"] == "bench"])
        bench.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
        print(f"{len(tasks)} bench tasks -> {bench}")


if __name__ == "__main__":
    main()
