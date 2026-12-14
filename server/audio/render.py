"""Session mixer and library audition renderer (pure NumPy, int16 stereo PCM for Gradio Audio)."""

from __future__ import annotations

import math

import numpy as np
from openenv_daw.server.sim.catalog import load_catalog, load_library
from openenv_daw.server.sim.session import Clip, Device, Note, Session, Track

from .synth import apply_fx, db_to_gain, drum_hit, synth_note

DEFAULT_SAMPLE_RATE = 22050
MAX_RENDER_SECONDS = 30.0


def session_duration_seconds(session: Session, max_seconds: float = MAX_RENDER_SECONDS) -> float:
    """Compute arrangement length in seconds (with a short tail for reverb/release)."""
    beats_per_bar = session.time_signature[0] * 4.0 / session.time_signature[1]
    end_beat = max(
        [c.start_beat + c.length_beats for t in session.tracks for c in t.clips]
        + [beats_per_bar],
    )
    sec_per_beat = 60.0 / max(session.tempo_bpm, 20.0)
    return min(end_beat * sec_per_beat + 1.2, max_seconds)


def _track_instrument(track: Track) -> tuple[str, dict[str, float], str | None]:
    """Return ``(kind, params, preset_or_item)`` for a MIDI track's instrument."""
    for d in track.devices:
        if d.role == "instrument":
            return d.device, d.params, d.preset
    for fd in track.foreign_devices:
        if fd.role == "instrument" or fd.item in (
            "serum",
            "vital",
            "pigments",
            "instrument_rack",
            "drum_rack_empty",
        ):
            kind = "drum_kit" if fd.item == "drum_rack_empty" else "simple_synth"
            return kind, {}, fd.item
    return "simple_synth", {}, None


def _render_track_dry(
    track: Track,
    tempo_bpm: float,
    total_samples: int,
    sr: int,
) -> np.ndarray:
    buf = np.zeros((total_samples, 2), dtype=np.float32)
    if track.kind != "midi" or not track.clips:
        return buf

    inst_kind, inst_params, preset = _track_instrument(track)
    sec_per_beat = 60.0 / max(tempo_bpm, 20.0)

    for clip in track.clips:
        for note in clip.notes:
            start_s = (clip.start_beat + note.start_beat) * sec_per_beat
            start_idx = int(start_s * sr)
            if start_idx >= total_samples or start_idx < 0:
                continue
            dur_s = max(note.duration_beats * sec_per_beat, 0.02)
            if inst_kind == "drum_kit":
                chunk = drum_hit(note.pitch, note.velocity, sr, inst_params, preset=preset)
            else:
                chunk = synth_note(
                    note.pitch, dur_s, note.velocity, sr, inst_params, preset=preset
                )
            end_idx = min(start_idx + chunk.shape[0], total_samples)
            buf[start_idx:end_idx] += chunk[: end_idx - start_idx]

    # Apply insert FX chain in order
    for d in track.devices:
        if d.role == "audio_fx":
            buf = apply_fx(buf, sr, d.device, d.params)
    for fd in track.foreign_devices:
        if fd.role == "audio_fx" or fd.item in (
            "valhalla_room",
            "pro_q",
            "audio_effect_rack",
            "mixing_chain",
        ):
            buf = apply_fx(buf, sr, fd.item or fd.name.lower(), None)

    return buf


def _apply_pan_and_volume(stereo: np.ndarray, volume_db: float, pan: float) -> np.ndarray:
    gain = db_to_gain(volume_db)
    if gain == 0.0:
        return np.zeros_like(stereo)
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * 0.25 * math.pi  # constant-power pan law
    l_gain = math.cos(angle) * math.sqrt(2.0) * gain
    r_gain = math.sin(angle) * math.sqrt(2.0) * gain
    out = stereo.copy()
    out[:, 0] *= l_gain
    out[:, 1] *= r_gain
    return out


def _float_to_int16(stereo: np.ndarray) -> np.ndarray:
    if stereo.size == 0:
        return np.zeros((1, 2), dtype=np.int16)
    # Master soft-limit so mixes never clip harshly
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.95:
        stereo = np.tanh(stereo * 0.95)
    clipped = np.clip(stereo, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def render_session(
    session: Session,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    max_seconds: float = MAX_RENDER_SECONDS,
    solo_track_id: str | None = None,
) -> tuple[int, np.ndarray]:
    """Render a ``Session`` to ``(sample_rate, int16_stereo)`` for ``gr.Audio``."""
    dur_s = session_duration_seconds(session, max_seconds=max_seconds)
    total_samples = max(int(dur_s * sample_rate), int(0.5 * sample_rate))

    mix = np.zeros((total_samples, 2), dtype=np.float32)
    return_tracks = {t.id: t for t in session.tracks if t.kind == "return"}
    return_buses: dict[str, np.ndarray] = {
        tid: np.zeros((total_samples, 2), dtype=np.float32) for tid in return_tracks
    }

    any_solo = any(t.solo for t in session.tracks if t.kind != "return")
    for track in session.tracks:
        if track.kind != "midi":
            continue
        if solo_track_id is not None:
            if track.id != solo_track_id:
                continue
        else:
            if track.mute:
                continue
            if any_solo and not track.solo:
                continue

        dry = _render_track_dry(track, session.tempo_bpm, total_samples, sample_rate)
        faded = _apply_pan_and_volume(dry, track.volume_db, track.pan)
        mix += faded

        for ret_id, send_db in track.sends.items():
            if ret_id in return_buses:
                send_gain = db_to_gain(send_db)
                if send_gain > 0.0:
                    return_buses[ret_id] += faded * send_gain

    # Process return buses through their FX chains and add to master mix
    for ret_id, ret_track in return_tracks.items():
        if ret_track.mute:
            continue
        bus = return_buses[ret_id]
        if float(np.max(np.abs(bus))) < 1e-6:
            continue
        for d in ret_track.devices:
            if d.role == "audio_fx":
                bus = apply_fx(bus, sample_rate, d.device, d.params)
        for fd in ret_track.foreign_devices:
            if fd.role == "audio_fx" or fd.item in (
                "valhalla_room",
                "pro_q",
                "audio_effect_rack",
                "mixing_chain",
            ):
                bus = apply_fx(bus, sample_rate, fd.item or fd.name.lower(), None)
        mix += _apply_pan_and_volume(bus, ret_track.volume_db, ret_track.pan)

    return sample_rate, _float_to_int16(mix)


# --- Per-library audition helper ------------------------------------------------------------


def _audition_notes_for_synth(item_id: str, tags: tuple[str, ...]) -> list[Note]:
    tag_set = set(tags)
    if "bass" in tag_set or "sub" in item_id:
        # 2-bar groovy bassline in C2
        return [
            Note(pitch=36, start_beat=0.0, duration_beats=0.75, velocity=110),
            Note(pitch=36, start_beat=1.0, duration_beats=0.5, velocity=95),
            Note(pitch=39, start_beat=1.5, duration_beats=0.5, velocity=100),
            Note(pitch=43, start_beat=2.0, duration_beats=0.75, velocity=105),
            Note(pitch=41, start_beat=3.0, duration_beats=0.75, velocity=100),
        ]
    if "pad" in tag_set or "keys" in tag_set or "chords" in tag_set:
        # Warm C minor 9 -> F minor 7 chord progression
        chords = [(0.0, [48, 55, 58, 63, 67]), (2.0, [53, 56, 60, 63, 67])]
        return [
            Note(pitch=p, start_beat=sb, duration_beats=1.8, velocity=92)
            for sb, pitches in chords
            for p in pitches
        ]
    # Melodic riff in C minor (leads, plucks, synths)
    melody = [(60, 0.0, 0.5), (63, 0.5, 0.5), (67, 1.0, 0.75), (65, 2.0, 0.5), (63, 2.5, 0.5), (60, 3.0, 1.0)]
    return [Note(pitch=p, start_beat=sb, duration_beats=dur, velocity=105) for p, sb, dur in melody]


def _audition_notes_for_drums() -> list[Note]:
    # 1-bar classic groove (kick, snare, clap, closed hat, open hat)
    notes = [
        Note(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=118),
        Note(pitch=36, start_beat=2.5, duration_beats=0.25, velocity=105),
        Note(pitch=38, start_beat=1.0, duration_beats=0.25, velocity=112),
        Note(pitch=38, start_beat=3.0, duration_beats=0.25, velocity=115),
        Note(pitch=39, start_beat=3.0, duration_beats=0.25, velocity=90),
    ]
    for step in range(8):
        beat = step * 0.5
        pitch = 46 if step == 7 else 42
        vel = 96 if step % 2 == 0 else 72
        notes.append(Note(pitch=pitch, start_beat=beat, duration_beats=0.25, velocity=vel))
    return notes


def audition_item(item_id: str, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> tuple[int, np.ndarray]:
    """Render a short stereo demo clip for any catalog device or ``library.yaml`` item."""
    cat = load_catalog()
    lib = load_library()

    s = Session(tempo_bpm=116.0, time_signature=(4, 4))

    if item_id in lib:
        item = lib[item_id]
        if item.role == "instrument":
            if item.kind == "preset" and item.base is not None:
                defaults = {k: p.default for k, p in cat[item.base].params.items()}
                defaults.update(item.overrides)
                dev = Device(
                    id="dev_1",
                    device=item.base,
                    name=item.name,
                    role="instrument",
                    params=defaults,
                    preset=item.id,
                )
                notes = (
                    _audition_notes_for_drums()
                    if item.base == "drum_kit"
                    else _audition_notes_for_synth(item.id, item.tags)
                )
                s.tracks.append(
                    Track(
                        id="trk_1",
                        name=item.name,
                        kind="midi",
                        devices=[dev],
                        clips=[Clip(id="clp_1", name="Demo", start_beat=0.0, length_beats=4.0, notes=notes)],
                    )
                )
            else:
                # Read-only instrument rack / plugin
                from openenv_daw.server.sim.session import ForeignDevice

                fd = ForeignDevice(id="dev_1", name=item.name, item=item.id, role="instrument")
                if item.id == "drum_rack_empty":
                    # Minimal 2-hit test pulse so an empty drum rack is distinguishable from full kits
                    notes = [
                        Note(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=110),
                        Note(pitch=42, start_beat=1.0, duration_beats=0.25, velocity=96),
                    ]
                else:
                    notes = _audition_notes_for_synth(item.id, item.tags)
                s.tracks.append(
                    Track(
                        id="trk_1",
                        name=item.name,
                        kind="midi",
                        foreign_devices=[fd],
                        clips=[Clip(id="clp_1", name="Demo", start_beat=0.0, length_beats=4.0, notes=notes)],
                    )
                )
            return render_session(s, sample_rate=sample_rate, max_seconds=6.0)

        # Audio FX preset, rack, or plugin: render a short dry -> wet A/B phrase so the FX is clear
        use_drums = any(t in item.tags for t in ("drums", "glue", "punch", "master"))
        src_dev_id = "drum_kit" if use_drums else "simple_synth"
        src_defaults = {k: p.default for k, p in cat[src_dev_id].params.items()}
        src_dev = Device(id="dev_1", device=src_dev_id, name=src_dev_id, role="instrument", params=src_defaults)
        notes = _audition_notes_for_drums() if use_drums else _audition_notes_for_synth("electric_keys", ("keys",))

        dry_session = Session(tempo_bpm=116.0, time_signature=(4, 4))
        dry_session.tracks.append(
            Track(
                id="trk_dry",
                name="Dry",
                kind="midi",
                devices=[src_dev],
                clips=[Clip(id="clp_dry", name="Dry", start_beat=0.0, length_beats=2.0, notes=[n for n in notes if n.start_beat < 2.0])],
            )
        )
        _, dry_pcm = render_session(dry_session, sample_rate=sample_rate, max_seconds=2.0)

        devices: list[Device] = [src_dev]
        foreign_devices = []
        if item.kind == "preset" and item.base is not None:
            fx_params = {k: p.default for k, p in cat[item.base].params.items()}
            fx_params.update(item.overrides)
            devices.append(
                Device(
                    id="dev_2",
                    device=item.base,
                    name=item.name,
                    role="audio_fx",
                    params=fx_params,
                    preset=item.id,
                )
            )
        else:
            from openenv_daw.server.sim.session import ForeignDevice

            foreign_devices.append(
                ForeignDevice(id="dev_2", name=item.name, item=item.id, role="audio_fx")
            )

        s.tracks.append(
            Track(
                id="trk_1",
                name=item.name,
                kind="midi",
                devices=devices,
                foreign_devices=foreign_devices,
                clips=[Clip(id="clp_1", name="Demo", start_beat=0.0, length_beats=4.0, notes=notes)],
            )
        )
        _, wet_pcm = render_session(s, sample_rate=sample_rate, max_seconds=4.5)
        gap = np.zeros((int(0.15 * sample_rate), 2), dtype=np.int16)
        return sample_rate, np.concatenate([dry_pcm, gap, wet_pcm], axis=0)

    if item_id in cat:
        spec = cat[item_id]
        defaults = {k: p.default for k, p in spec.params.items()}
        if spec.role == "instrument":
            dev = Device(id="dev_1", device=spec.id, name=spec.id, role="instrument", params=defaults)
            notes = _audition_notes_for_drums() if spec.id == "drum_kit" else _audition_notes_for_synth(spec.id, ())
            s.tracks.append(
                Track(
                    id="trk_1",
                    name=spec.id,
                    kind="midi",
                    devices=[dev],
                    clips=[Clip(id="clp_1", name="Demo", start_beat=0.0, length_beats=4.0, notes=notes)],
                )
            )
        else:
            src_defaults = {k: p.default for k, p in cat["simple_synth"].params.items()}
            s.tracks.append(
                Track(
                    id="trk_1",
                    name=spec.id,
                    kind="midi",
                    devices=[
                        Device(id="dev_1", device="simple_synth", name="simple_synth", role="instrument", params=src_defaults),
                        Device(id="dev_2", device=spec.id, name=spec.id, role="audio_fx", params=defaults),
                    ],
                    clips=[
                        Clip(
                            id="clp_1",
                            name="Demo",
                            start_beat=0.0,
                            length_beats=4.0,
                            notes=_audition_notes_for_synth("electric_keys", ("keys",)),
                        )
                    ],
                )
            )
        return render_session(s, sample_rate=sample_rate, max_seconds=6.0)

    raise KeyError(f"Unknown device or library item: {item_id!r}")
