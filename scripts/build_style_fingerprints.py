"""Build ``openenv-daw/server/rewards/style_fingerprints.json`` from ingested MIDI clips.

Usage:
    python packages/openenv-daw/scripts/build_style_fingerprints.py \\
        --corpus outputs/midi_corpus.jsonl \\
        --out packages/openenv-daw/server/rewards/style_fingerprints.json

When ``--corpus`` is omitted (or a style cluster has fewer than ``--min-clips`` examples),
empirically calibrated priors are emitted so ``openenv-daw`` stays self-contained and zero-dep.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_OUT = (
    Path(__file__).resolve().parents[1] / "server" / "rewards" / "style_fingerprints.json"
)

# Empirically calibrated baseline style fingerprints (quantiles over 4-bar clips).
# Each trapezoid band is [p05, p20, p80, p95]; ioi_quantiles & vel_quantiles are 11-point
# sorted quantile curves (p05, p10, p20, p30, p40, p50, p60, p70, p80, p90, p95).
BASELINE_FINGERPRINTS: dict[str, dict[str, Any]] = {
    "lofi_chords": {
        "kind": "chords",
        "preset": "electric_keys",
        "in_key_min": 0.85,
        "notes_per_bar": [3.0, 4.0, 12.0, 18.0],
        "avg_polyphony": [2.5, 3.2, 5.0, 6.0],
        "syncopation": [0.05, 0.18, 0.65, 0.85],
        "vel_std": [2.5, 5.0, 16.0, 24.0],
        "pitch_span": [7.0, 12.0, 24.0, 32.0],
        "extension_min": 0.25,
        "ioi_quantiles": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.0],
        "vel_quantiles": [50, 54, 58, 61, 64, 67, 70, 73, 76, 80, 84],
        "w1_ioi_alpha": 0.65,
        "w1_vel_alpha": 0.045,
    },
    "jazz_chords": {
        "kind": "chords",
        "preset": "electric_keys",
        "in_key_min": 0.80,
        "notes_per_bar": [4.0, 6.0, 16.0, 24.0],
        "avg_polyphony": [3.0, 3.8, 5.5, 6.5],
        "syncopation": [0.15, 0.30, 0.75, 0.90],
        "vel_std": [3.0, 6.0, 18.0, 26.0],
        "pitch_span": [9.0, 14.0, 26.0, 36.0],
        "extension_min": 0.50,
        "ioi_quantiles": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        "vel_quantiles": [54, 58, 63, 68, 72, 76, 80, 84, 88, 93, 98],
        "w1_ioi_alpha": 0.65,
        "w1_vel_alpha": 0.04,
    },
    "ambient_pad": {
        "kind": "chords",
        "preset": "warm_pad",
        "in_key_min": 0.90,
        "notes_per_bar": [2.0, 3.0, 6.0, 10.0],
        "avg_polyphony": [2.5, 3.0, 5.0, 6.0],
        "syncopation": [0.0, 0.0, 0.35, 0.60],
        "vel_std": [2.0, 4.0, 14.0, 22.0],
        "pitch_span": [7.0, 12.0, 26.0, 36.0],
        "extension_min": 0.20,
        "ioi_quantiles": [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        "vel_quantiles": [44, 48, 52, 56, 60, 63, 66, 70, 74, 78, 82],
        "w1_ioi_alpha": 0.55,
        "w1_vel_alpha": 0.045,
    },
    "deep_house_bass": {
        "kind": "bass",
        "preset": "sub_bass",
        "in_key_min": 0.90,
        "notes_per_bar": [3.0, 5.0, 10.0, 14.0],
        "avg_polyphony": [0.9, 1.0, 1.15, 1.5],
        "syncopation": [0.20, 0.35, 0.78, 0.92],
        "vel_std": [3.0, 6.0, 16.0, 24.0],
        "pitch_span": [3.0, 5.0, 14.0, 20.0],
        "ioi_quantiles": [0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.25, 1.5, 2.0],
        "vel_quantiles": [68, 72, 78, 84, 88, 92, 96, 100, 104, 108, 112],
        "w1_ioi_alpha": 1.1,
        "w1_vel_alpha": 0.045,
    },
    "techno_bass": {
        "kind": "bass",
        "preset": "growl_bass",
        "in_key_min": 0.85,
        "notes_per_bar": [6.0, 8.0, 16.0, 20.0],
        "avg_polyphony": [0.9, 1.0, 1.1, 1.4],
        "syncopation": [0.30, 0.45, 0.80, 0.95],
        "vel_std": [4.0, 8.0, 22.0, 32.0],
        "pitch_span": [2.0, 5.0, 14.0, 24.0],
        "ioi_quantiles": [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.75, 0.75, 1.0],
        "vel_quantiles": [62, 68, 74, 80, 86, 94, 100, 106, 112, 116, 120],
        "w1_ioi_alpha": 1.3,
        "w1_vel_alpha": 0.04,
    },
    "synthwave_arp": {
        "kind": "melody",
        "preset": "harp_pluck",
        "in_key_min": 0.95,
        "notes_per_bar": [6.0, 8.0, 16.0, 20.0],
        "avg_polyphony": [0.9, 1.0, 1.2, 1.6],
        "syncopation": [0.25, 0.45, 0.75, 0.90],
        "vel_std": [3.0, 6.0, 18.0, 26.0],
        "pitch_span": [7.0, 12.0, 22.0, 30.0],
        "ioi_quantiles": [0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75, 1.0],
        "vel_quantiles": [68, 74, 78, 82, 86, 90, 94, 98, 102, 106, 110],
        "w1_ioi_alpha": 1.2,
        "w1_vel_alpha": 0.045,
    },
    "melody_pop": {
        "kind": "melody",
        "preset": "bright_lead",
        "in_key_min": 0.95,
        "notes_per_bar": [3.0, 4.0, 10.0, 14.0],
        "avg_polyphony": [0.9, 1.0, 1.15, 1.5],
        "syncopation": [0.10, 0.25, 0.65, 0.85],
        "vel_std": [3.0, 6.0, 16.0, 24.0],
        "pitch_span": [5.0, 7.0, 17.0, 24.0],
        "ioi_quantiles": [0.25, 0.5, 0.5, 0.5, 0.75, 1.0, 1.0, 1.25, 1.5, 2.0, 2.5],
        "vel_quantiles": [72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112],
        "w1_ioi_alpha": 0.9,
        "w1_vel_alpha": 0.045,
    },
    "trap_drums": {
        "kind": "drums",
        "preset": "kit_808",
        "in_key_min": 0.0,
        "notes_per_bar": [10.0, 14.0, 28.0, 40.0],
        "avg_polyphony": [1.0, 1.15, 1.8, 2.5],
        "syncopation": [0.35, 0.50, 0.85, 0.95],
        "vel_std": [6.0, 10.0, 26.0, 36.0],
        "pitch_span": [4.0, 6.0, 18.0, 28.0],
        "ioi_quantiles": [0.125, 0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.75, 1.0],
        "vel_quantiles": [48, 56, 64, 72, 80, 88, 96, 104, 112, 118, 124],
        "w1_ioi_alpha": 1.4,
        "w1_vel_alpha": 0.035,
    },
    "boom_bap_drums": {
        "kind": "drums",
        "preset": "kit_lofi",
        "in_key_min": 0.0,
        "notes_per_bar": [8.0, 11.0, 20.0, 28.0],
        "avg_polyphony": [1.0, 1.2, 1.9, 2.6],
        "syncopation": [0.25, 0.40, 0.75, 0.90],
        "vel_std": [6.0, 10.0, 24.0, 34.0],
        "pitch_span": [4.0, 6.0, 16.0, 24.0],
        "ioi_quantiles": [0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0],
        "vel_quantiles": [50, 58, 66, 74, 82, 90, 98, 106, 112, 118, 122],
        "w1_ioi_alpha": 1.2,
        "w1_vel_alpha": 0.035,
    },
    "funk_drums": {
        "kind": "drums",
        "preset": "kit_acoustic",
        "in_key_min": 0.0,
        "notes_per_bar": [12.0, 16.0, 30.0, 42.0],
        "avg_polyphony": [1.0, 1.25, 2.0, 2.8],
        "syncopation": [0.35, 0.50, 0.85, 0.95],
        "vel_std": [8.0, 12.0, 28.0, 38.0],
        "pitch_span": [4.0, 6.0, 18.0, 28.0],
        "ioi_quantiles": [0.25, 0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.75, 1.0],
        "vel_quantiles": [40, 50, 60, 70, 80, 90, 98, 106, 114, 120, 125],
        "w1_ioi_alpha": 1.3,
        "w1_vel_alpha": 0.035,
    },
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 4)


def _band(vals: list[float]) -> list[float]:
    sv = sorted(vals)
    return [_quantile(sv, q) for q in (0.05, 0.20, 0.80, 0.95)]


def _curve(vals: list[float]) -> list[float]:
    sv = sorted(vals)
    qs = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
    return [_quantile(sv, q) for q in qs]


def build_fingerprints(
    corpus_path: Path | None = None, *, min_clips: int = 5
) -> dict[str, dict[str, Any]]:
    """Merge empirical quantiles from ``corpus_path`` over ``BASELINE_FINGERPRINTS``."""
    out = json.loads(json.dumps(BASELINE_FINGERPRINTS))
    if corpus_path is None or not corpus_path.is_file():
        return out

    by_style: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_style[row["style"]].append(row)

    for style, rows in by_style.items():
        if len(rows) < min_clips:
            continue
        base = dict(out.get(style, BASELINE_FINGERPRINTS["lofi_chords"]))
        metas = [r["metadata"] for r in rows]
        base["notes_per_bar"] = _band([float(m["notes_per_bar"]) for m in metas])
        base["avg_polyphony"] = _band([float(m["avg_polyphony"]) for m in metas])
        base["syncopation"] = _band([float(m["syncopation_ratio"]) for m in metas])
        base["vel_std"] = _band([float(m["vel_std"]) for m in metas])
        base["pitch_span"] = _band([float(m["voicing_hi"] - m["voicing_lo"]) for m in metas])
        all_iois = [float(x) for m in metas for x in m.get("iois", []) if float(x) > 0]
        all_vels = [float(n["velocity"]) for r in rows for n in r.get("notes", [])]
        if len(all_iois) >= 10:
            base["ioi_quantiles"] = _curve(all_iois)
        if len(all_vels) >= 10:
            base["vel_quantiles"] = _curve(all_vels)
        out[style] = base
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build style_fingerprints.json for openenv-daw.")
    parser.add_argument("--corpus", type=Path, default=None, help="Ingested MidiClipRecord JSONL")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path")
    parser.add_argument("--min-clips", type=int, default=5, help="Min clips to override a cluster")
    args = parser.parse_args()

    fps = build_fingerprints(args.corpus, min_clips=args.min_clips)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fps, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(fps)} style fingerprints -> {args.out}")


if __name__ == "__main__":
    main()
