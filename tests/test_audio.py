"""Tests for the pure-NumPy audio synth, session mixer, and per-library auditioner."""

from __future__ import annotations

import numpy as np
import pytest
from openenv_daw.server.audio import DEFAULT_SAMPLE_RATE, audition_item, render_session
from openenv_daw.server.sim import ops
from openenv_daw.server.sim.catalog import load_catalog, load_library
from openenv_daw.server.sim.session import Session
from openenv_daw.server.ui.studio import STARTER_TEMPLATES, make_starter_session

ALL_LIBRARY_IDS = sorted(load_library().keys())
ALL_CATALOG_IDS = sorted(load_catalog().keys())


@pytest.mark.parametrize("item_id", ALL_LIBRARY_IDS)
def test_audition_every_library_item_emits_sound(item_id: str):
    sr, pcm = audition_item(item_id, sample_rate=8000)
    assert sr == 8000
    assert pcm.dtype == np.int16
    assert pcm.ndim == 2 and pcm.shape[1] == 2
    assert pcm.shape[0] > sr // 2
    f = pcm.astype(np.float64) / 32767.0
    rms = float(np.sqrt(np.mean(f * f)))
    peak = float(np.max(np.abs(f)))
    min_rms = 0.015 if item_id == "drum_rack_empty" else 0.025
    assert rms >= min_rms, f"library item {item_id!r} too quiet (rms={rms:.4f}, peak={peak:.3f})"
    assert peak <= 0.99, f"library item {item_id!r} clipping (peak={peak:.3f})"


@pytest.mark.parametrize("device_id", ALL_CATALOG_IDS)
def test_audition_every_catalog_device_emits_sound(device_id: str):
    sr, pcm = audition_item(device_id, sample_rate=8000)
    assert sr == 8000
    assert pcm.dtype == np.int16
    assert pcm.ndim == 2 and pcm.shape[1] == 2
    peak = int(np.max(np.abs(pcm.astype(np.int32))))
    assert peak > 100, f"catalog device {device_id!r} rendered near-silent (peak={peak})"


def test_presets_produce_distinct_timbres():
    _, sub = audition_item("sub_bass", sample_rate=8000)
    _, bell = audition_item("bell_keys", sample_rate=8000)
    n = min(len(sub), len(bell))
    assert not np.array_equal(sub[:n], bell[:n])

    _, k808 = audition_item("kit_808", sample_rate=8000)
    _, kjazz = audition_item("kit_jazz", sample_rate=8000)
    n = min(len(k808), len(kjazz))
    assert not np.array_equal(k808[:n], kjazz[:n])


def test_empty_session_renders_clean_silence():
    sr, pcm = render_session(Session(), sample_rate=DEFAULT_SAMPLE_RATE)
    assert sr == DEFAULT_SAMPLE_RATE
    assert pcm.dtype == np.int16 and pcm.ndim == 2 and pcm.shape[1] == 2
    assert int(np.max(np.abs(pcm))) == 0


def test_mixer_mute_solo_pan_and_sends():
    s = Session(tempo_bpm=120.0)
    ops.create_track(s, "Lead", "midi")
    ops.insert_device(s, "Lead", "bright_lead")
    ops.create_midi_clip(s, "Lead", 0.0, 2.0, "Clip")
    ops.insert_midi_notes(
        s, "Clip", [{"pitch": 60, "start_beat": 0.0, "duration_beats": 1.0, "velocity": 110}]
    )

    # Hard left pan puts energy in left channel only
    ops.set_mixer_channel(s, "Lead", pan=-1.0)
    _, left_pcm = render_session(s, sample_rate=8000)
    l_rms = float(np.sqrt(np.mean(left_pcm[:, 0].astype(np.float64) ** 2)))
    r_rms = float(np.sqrt(np.mean(left_pcm[:, 1].astype(np.float64) ** 2)))
    assert l_rms > 200.0 and r_rms < 1.0

    # Mute silences track
    ops.set_mixer_channel(s, "Lead", mute=True)
    _, muted_pcm = render_session(s, sample_rate=8000)
    assert int(np.max(np.abs(muted_pcm))) == 0

    # Unmute + send to a return track with reverb changes output
    ops.set_mixer_channel(s, "Lead", mute=False, pan=0.0)
    _, dry_pcm = render_session(s, sample_rate=8000)
    ops.create_track(s, "Verb", "return")
    ops.insert_device(s, "Verb", "reverb_hall")
    ops.set_send(s, "Lead", "Verb", 0.0)
    _, wet_pcm = render_session(s, sample_rate=8000)
    assert not np.array_equal(dry_pcm, wet_pcm)


@pytest.mark.parametrize("template", STARTER_TEMPLATES[1:])
def test_starter_templates_render_audible_mixes(template: str):
    s = make_starter_session(template)
    _, pcm = render_session(s, sample_rate=8000)
    assert int(np.max(np.abs(pcm.astype(np.int32)))) > 500
