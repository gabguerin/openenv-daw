"""Basic pure-NumPy synth voices, drum synthesis, and audio FX processors.

Every device in ``devices.yaml`` and every preset, rack and plugin in ``library.yaml`` maps to a
lightweight, deterministic DSP recipe so nothing in the library is silent.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np
from openenv_daw.server.sim.catalog import load_catalog

ArrayF = np.ndarray


def midi_to_hz(pitch: int) -> float:
    return 440.0 * math.pow(2.0, (pitch - 69) / 12.0)


def db_to_gain(db: float) -> float:
    if db <= -70.0:
        return 0.0
    return float(math.pow(10.0, db / 20.0))


def _param_val(device_id: str, param: str, norm: float) -> float:
    cat = load_catalog()
    spec = cat.get(device_id)
    if spec is None or param not in spec.params:
        return norm
    return spec.params[param].to_value(norm)


def _oscillator(phase: ArrayF, waveform: str) -> ArrayF:
    """Basic waveform from phase in radians (0..2*pi cycles)."""
    cyc = (phase / (2.0 * math.pi)) % 1.0
    if waveform == "sine":
        return np.sin(phase)
    if waveform == "triangle":
        return 2.0 * np.abs(2.0 * cyc - 1.0) - 1.0
    if waveform == "square":
        # Soft-clipped sine blend reduces harsh aliasing while staying square-like
        return np.tanh(3.5 * np.sin(phase))
    # saw: band-limited-ish additive approximation (first 6 harmonics) + gentle rolloff
    out = np.zeros_like(phase)
    for k in range(1, 7):
        out += ((-1.0) ** (k + 1)) * np.sin(k * phase) / k
    return out * (2.0 / math.pi)


def _spectral_lowpass(x: ArrayF, sr: int, cutoff_hz: float, resonance: float = 0.0) -> ArrayF:
    """Fast vectorized 2nd-order resonant low-pass filter in the frequency domain."""
    n = x.shape[0]
    if n < 8:
        return x
    fc = float(np.clip(cutoff_hz, 30.0, sr * 0.48))
    q = 0.707 + float(np.clip(resonance, 0.0, 1.0)) * 5.0
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    r = freqs / fc
    mag = 1.0 / np.sqrt((1.0 - r * r) ** 2 + (r / q) ** 2)
    # Cap peak resonance so output stays bounded
    mag = np.minimum(mag, 3.0)
    if x.ndim == 2:
        spec = np.fft.rfft(x, axis=0) * mag[:, None]
        return np.fft.irfft(spec, n=n, axis=0)
    return np.fft.irfft(np.fft.rfft(x) * mag, n=n)


def _spectral_bandpass(x: ArrayF, sr: int, center_hz: float, q: float = 1.5) -> ArrayF:
    n = x.shape[0]
    if n < 8:
        return x
    fc = float(np.clip(center_hz, 40.0, sr * 0.48))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    r = freqs / fc
    num = r / max(q, 0.25)
    mag = num / np.sqrt((1.0 - r * r) ** 2 + num * num)
    return np.fft.irfft(np.fft.rfft(x) * mag, n=n)


def _spectral_highpass(x: ArrayF, sr: int, cutoff_hz: float) -> ArrayF:
    n = x.shape[0]
    if n < 8:
        return x
    fc = float(np.clip(cutoff_hz, 30.0, sr * 0.48))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    r = freqs / fc
    r2 = r * r
    mag = r2 / np.sqrt((1.0 - r2) ** 2 + (r / 0.707) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * mag, n=n)


# --- Preset character profiles (lightweight DSP flavor per library item) --------------------


@dataclass(frozen=True)
class SynthFlavor:
    sub_mix: float = 0.0  # -1 octave sine weight
    fm_ratio: float = 0.0  # FM modulator ratio (0 = off)
    fm_index: float = 0.0  # FM modulation depth
    fm_decay_s: float = 0.25
    drive: float = 0.0  # soft saturation amount
    pluck_decay_s: float = 0.0  # fast filter/amp pluck envelope if > 0
    stereo_detune_cents: float = 0.0  # L/R detune spread
    wobble_hz: float = 0.0  # LFO filter modulation rate
    bit_steps: int = 0  # subtle 8-bit quantization if > 0
    ring_hz: float = 0.0  # subtle ring modulation
    harmonic_shimmer: float = 0.0  # +12/+19 st glass overtones


SYNTH_FLAVORS: dict[str, SynthFlavor] = {
    "sub_bass": SynthFlavor(sub_mix=0.65, drive=0.25),
    "hip_hop_bass": SynthFlavor(sub_mix=0.45, drive=0.35, pluck_decay_s=0.35),
    "pixel_bass": SynthFlavor(bit_steps=16, drive=0.15),
    "growl_bass": SynthFlavor(drive=1.6, stereo_detune_cents=8.0),
    "robot_lead": SynthFlavor(ring_hz=45.0, drive=0.4),
    "bright_lead": SynthFlavor(stereo_detune_cents=10.0, harmonic_shimmer=0.2),
    "soft_lead": SynthFlavor(stereo_detune_cents=4.0),
    "warm_pad": SynthFlavor(stereo_detune_cents=14.0, sub_mix=0.2),
    "glass_pad": SynthFlavor(stereo_detune_cents=12.0, harmonic_shimmer=0.55),
    "string_pad": SynthFlavor(stereo_detune_cents=18.0, harmonic_shimmer=0.25),
    "perc_pluck": SynthFlavor(pluck_decay_s=0.12, drive=0.2),
    "harp_pluck": SynthFlavor(pluck_decay_s=0.28, harmonic_shimmer=0.3),
    "electric_keys": SynthFlavor(fm_ratio=7.0, fm_index=1.1, fm_decay_s=0.16, stereo_detune_cents=5.0),
    "fuzzy_keys": SynthFlavor(drive=0.85, stereo_detune_cents=9.0),
    "bell_keys": SynthFlavor(fm_ratio=3.5, fm_index=2.2, fm_decay_s=0.45, harmonic_shimmer=0.25),
    "rhythmic_synth": SynthFlavor(drive=0.5, stereo_detune_cents=10.0),
    "wobble_synth": SynthFlavor(wobble_hz=4.0, drive=0.7, sub_mix=0.25),
    "funk_bass": SynthFlavor(pluck_decay_s=0.14, drive=0.6, sub_mix=0.3),
    "dark_pad": SynthFlavor(sub_mix=0.4, stereo_detune_cents=16.0),
    "mellow_keys": SynthFlavor(fm_ratio=2.0, fm_index=0.35, fm_decay_s=0.3, stereo_detune_cents=4.0),
    # Read-only instrument plugins / racks fallbacks
    "serum": SynthFlavor(stereo_detune_cents=14.0, harmonic_shimmer=0.35, drive=0.45),
    "vital": SynthFlavor(stereo_detune_cents=16.0, fm_ratio=2.0, fm_index=0.6, fm_decay_s=0.35),
    "pigments": SynthFlavor(stereo_detune_cents=12.0, harmonic_shimmer=0.4, sub_mix=0.2),
    "instrument_rack": SynthFlavor(stereo_detune_cents=10.0, sub_mix=0.25),
}

_WAVEFORMS = ("saw", "square", "sine", "triangle")


def synth_note(
    pitch: int,
    duration_s: float,
    velocity: int,
    sr: int,
    params: dict[str, float],
    preset: str | None = None,
) -> ArrayF:
    """Render one stereo note ``(n_samples, 2)`` for ``simple_synth`` or a synth preset/plugin."""
    wf_norm = float(params.get("waveform", 0.0))
    wf_idx = min(max(int(wf_norm * len(_WAVEFORMS)), 0), len(_WAVEFORMS) - 1)
    waveform = _WAVEFORMS[wf_idx]

    cutoff_hz = _param_val("simple_synth", "cutoff", float(params.get("cutoff", 0.8)))
    resonance = float(params.get("resonance", 0.1))
    attack_s = _param_val("simple_synth", "attack", float(params.get("attack", 0.05))) / 1000.0
    release_s = _param_val("simple_synth", "release", float(params.get("release", 0.3))) / 1000.0
    detune_cents = _param_val("simple_synth", "detune", float(params.get("detune", 0.0)))

    flavor = SYNTH_FLAVORS.get(preset or "", SynthFlavor())
    # Clamp release so tails stay tidy in short previews
    release_s = min(max(release_s, 0.015), 1.8)
    attack_s = min(max(attack_s, 0.002), max(duration_s, 0.05))
    total_s = max(duration_s, 0.02) + release_s
    n = max(int(total_s * sr), 8)
    t = np.arange(n, dtype=np.float64) / sr

    f0 = midi_to_hz(pitch)
    # Build stereo L/R phases with detune spread
    spread = max(detune_cents, flavor.stereo_detune_cents)
    ratio_l = math.pow(2.0, -spread / 2400.0)
    ratio_r = math.pow(2.0, spread / 2400.0)

    phase_l = 2.0 * math.pi * f0 * ratio_l * t
    phase_r = 2.0 * math.pi * f0 * ratio_r * t

    if flavor.fm_ratio > 0.0 and flavor.fm_index > 0.0:
        mod_env = np.exp(-t / max(flavor.fm_decay_s, 0.02))
        mod = flavor.fm_index * mod_env * np.sin(2.0 * math.pi * f0 * flavor.fm_ratio * t)
        phase_l = phase_l + mod
        phase_r = phase_r + mod

    sig_l = _oscillator(phase_l, waveform)
    sig_r = _oscillator(phase_r, waveform)

    if detune_cents > 1.0:
        # Add a centered fundamental voice for chorus richness
        center = _oscillator(2.0 * math.pi * f0 * t, waveform)
        sig_l = 0.6 * sig_l + 0.4 * center
        sig_r = 0.6 * sig_r + 0.4 * center

    if flavor.sub_mix > 0.0:
        sub = np.sin(2.0 * math.pi * (f0 * 0.5) * t)
        sig_l = sig_l + flavor.sub_mix * sub
        sig_r = sig_r + flavor.sub_mix * sub

    if flavor.harmonic_shimmer > 0.0:
        shimmer = (
            0.6 * np.sin(2.0 * math.pi * (f0 * 2.0) * t)
            + 0.4 * np.sin(2.0 * math.pi * (f0 * 3.0) * t)
        ) * np.exp(-t * 1.2)
        sig_l = sig_l + flavor.harmonic_shimmer * shimmer
        sig_r = sig_r + flavor.harmonic_shimmer * shimmer

    if flavor.ring_hz > 0.0:
        ring = 0.65 + 0.35 * np.sin(2.0 * math.pi * flavor.ring_hz * t)
        sig_l = sig_l * ring
        sig_r = sig_r * ring

    stereo = np.stack([sig_l, sig_r], axis=1)

    if flavor.bit_steps > 0:
        stereo = np.round(stereo * flavor.bit_steps) / flavor.bit_steps

    if flavor.drive > 0.0:
        stereo = np.tanh(stereo * (1.0 + flavor.drive))

    # Filter (with optional pluck decay or wobble LFO by blending bright + dark passes)
    if flavor.wobble_hz > 0.0:
        dark = _spectral_lowpass(stereo, sr, max(cutoff_hz * 0.4, 120.0), resonance)
        bright = _spectral_lowpass(stereo, sr, min(cutoff_hz * 3.5, sr * 0.42), resonance)
        lfo = 0.5 * (1.0 + np.sin(2.0 * math.pi * flavor.wobble_hz * t))[:, None]
        stereo = dark * (1.0 - lfo) + bright * lfo
    elif flavor.pluck_decay_s > 0.0:
        dark = _spectral_lowpass(stereo, sr, max(cutoff_hz * 0.35, 180.0), resonance * 0.5)
        bright = _spectral_lowpass(stereo, sr, min(cutoff_hz * 2.5, sr * 0.45), resonance)
        fenv = np.exp(-t / flavor.pluck_decay_s)[:, None]
        stereo = dark * (1.0 - fenv) + bright * fenv
    else:
        stereo = _spectral_lowpass(stereo, sr, cutoff_hz, resonance)

    # Amp envelope: linear attack -> sustain (or gentle pluck decay) -> exponential release
    env = np.ones(n, dtype=np.float64)
    atk_n = max(int(attack_s * sr), 1)
    dur_n = min(max(int(duration_s * sr), 1), n)
    env[: min(atk_n, n)] = np.linspace(0.0, 1.0, min(atk_n, n), endpoint=False)
    if flavor.pluck_decay_s > 0.0 and dur_n > atk_n:
        decay_t = np.arange(dur_n - atk_n, dtype=np.float64) / sr
        env[atk_n:dur_n] = 0.25 + 0.75 * np.exp(-decay_t / max(flavor.pluck_decay_s * 1.5, 0.05))
    if dur_n < n:
        rel_n = n - dur_n
        start_lvl = env[dur_n - 1]
        env[dur_n:] = start_lvl * np.exp(-np.linspace(0.0, 6.0, rel_n))

    vel_gain = (max(1, min(127, velocity)) / 127.0) * 0.32
    return (stereo * env[:, None] * vel_gain).astype(np.float32)


# --- Drum kit synthesis ---------------------------------------------------------------------


@dataclass(frozen=True)
class DrumFlavor:
    kick_start_hz: float = 140.0
    kick_end_hz: float = 48.0
    kick_decay_scale: float = 1.0
    snare_tone_hz: float = 190.0
    snare_noise_hz: float = 2400.0
    hat_hp_hz: float = 6500.0
    lofi_cutoff_hz: float = 0.0  # >0 applies warm lofi low-pass
    soft_brush: bool = False


DRUM_FLAVORS: dict[str, DrumFlavor] = {
    "kit_808": DrumFlavor(kick_start_hz=135.0, kick_end_hz=40.0, kick_decay_scale=1.6, snare_tone_hz=185.0, snare_noise_hz=3200.0),
    "kit_acoustic": DrumFlavor(kick_start_hz=130.0, kick_end_hz=56.0, kick_decay_scale=0.85, snare_tone_hz=205.0, snare_noise_hz=2600.0),
    "kit_thicket": DrumFlavor(kick_start_hz=165.0, kick_end_hz=52.0, kick_decay_scale=0.7, snare_tone_hz=230.0, snare_noise_hz=3600.0),
    "kit_lofi": DrumFlavor(kick_start_hz=120.0, kick_end_hz=50.0, kick_decay_scale=0.9, snare_tone_hz=170.0, snare_noise_hz=1900.0, lofi_cutoff_hz=4200.0),
    "kit_funk": DrumFlavor(kick_start_hz=150.0, kick_end_hz=58.0, kick_decay_scale=0.65, snare_tone_hz=240.0, snare_noise_hz=3400.0),
    "kit_jazz": DrumFlavor(kick_start_hz=110.0, kick_end_hz=60.0, kick_decay_scale=0.8, snare_tone_hz=195.0, snare_noise_hz=2200.0, hat_hp_hz=5200.0, soft_brush=True),
    "kit_house": DrumFlavor(kick_start_hz=175.0, kick_end_hz=46.0, kick_decay_scale=0.95, snare_tone_hz=210.0, snare_noise_hz=3800.0, hat_hp_hz=7200.0),
    "drum_rack_empty": DrumFlavor(),
}


def _drum_level_gain(norm: float) -> float:
    """Perceptual drum-pad gain from normalized 0..1 level so soft kits (e.g. kit_jazz at 0.45)
    stay clearly audible against synths while 0.0 still mutes cleanly."""
    n = float(np.clip(norm, 0.0, 1.0))
    if n <= 1e-4:
        return 0.0
    # Smooth power curve: 1.0 -> 1.0, 0.8 -> 0.72, 0.5 -> 0.35, 0.45 -> 0.30
    return float(math.pow(n, 1.5))


def drum_hit(
    pitch: int,
    velocity: int,
    sr: int,
    params: dict[str, float],
    preset: str | None = None,
) -> ArrayF:
    """Render one stereo drum hit ``(n_samples, 2)`` for GM drum pitches (36/38/39/42/46/...)."""
    kick_gain = _drum_level_gain(float(params.get("kick_level", 0.8)))
    snare_gain = _drum_level_gain(float(params.get("snare_level", 0.8)))
    hat_gain = _drum_level_gain(float(params.get("hat_level", 0.7)))
    decay_s = _param_val("drum_kit", "decay", float(params.get("decay", 0.5))) / 1000.0
    decay_s = float(np.clip(decay_s, 0.06, 1.5))

    fl = DRUM_FLAVORS.get(preset or "", DrumFlavor())
    preset_hash = zlib.crc32((preset or "drum_kit").encode("utf-8")) & 0xFFFF
    rng = np.random.default_rng(seed=pitch * 997 + preset_hash)
    vel = (max(1, min(127, velocity)) / 127.0) * 0.82

    if pitch in (35, 36):  # Kick
        dur = min(decay_s * fl.kick_decay_scale, 1.2)
        n = max(int(dur * sr), 64)
        t = np.arange(n, dtype=np.float64) / sr
        freq = fl.kick_end_hz + (fl.kick_start_hz - fl.kick_end_hz) * np.exp(-t / 0.035)
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        body = np.sin(phase) * np.exp(-t / max(dur * 0.38, 0.04))
        click = np.sin(2.0 * math.pi * 1200.0 * t) * np.exp(-t / 0.004) * 0.25
        mono = np.tanh((body + click) * 1.3) * kick_gain
    elif pitch in (38, 40):  # Snare
        dur = min(decay_s * 0.7, 0.7)
        n = max(int(dur * sr), 64)
        t = np.arange(n, dtype=np.float64) / sr
        noise = rng.standard_normal(n)
        snare_noise = _spectral_bandpass(noise, sr, fl.snare_noise_hz, q=0.9)
        if fl.soft_brush:
            env_n = (1.0 - np.exp(-t / 0.015)) * np.exp(-t / max(dur * 0.45, 0.05))
            warm_body = np.sin(2.0 * math.pi * fl.snare_tone_hz * t) * np.exp(-t / 0.05) * 0.25
            mono = warm_body + snare_noise * env_n * 1.25
        else:
            body = np.sin(2.0 * math.pi * fl.snare_tone_hz * t) * np.exp(-t / 0.06)
            mono = 0.45 * body + 0.75 * snare_noise * np.exp(-t / max(dur * 0.28, 0.04))
        mono = mono * snare_gain
    elif pitch == 39:  # Clap
        dur = min(decay_s * 0.65, 0.6)
        n = max(int(dur * sr), 64)
        t = np.arange(n, dtype=np.float64) / sr
        noise = _spectral_bandpass(rng.standard_normal(n), sr, 1400.0, q=1.1)
        env = np.zeros(n, dtype=np.float64)
        for offset_ms in (0.0, 11.0, 22.0):
            s0 = int(offset_ms * sr / 1000.0)
            if s0 < n:
                env[s0:] += np.exp(-(t[: n - s0]) / 0.012) * 0.5
        env += np.exp(-t / max(dur * 0.22, 0.04)) * 0.7
        mono = noise * env * snare_gain
    elif pitch in (42, 44):  # Closed hat
        dur = min(decay_s * 0.25, 0.18)
        n = max(int(dur * sr), 64)
        t = np.arange(n, dtype=np.float64) / sr
        noise = _spectral_highpass(rng.standard_normal(n), sr, fl.hat_hp_hz)
        mono = noise * np.exp(-t / max(dur * 0.25, 0.018)) * 0.55 * hat_gain
    elif pitch in (46, 49, 51):  # Open hat / cymbal
        dur = min(decay_s * 0.9, 0.9)
        n = max(int(dur * sr), 64)
        t = np.arange(n, dtype=np.float64) / sr
        noise = _spectral_highpass(rng.standard_normal(n), sr, fl.hat_hp_hz * 0.85)
        mono = noise * np.exp(-t / max(dur * 0.35, 0.06)) * 0.5 * hat_gain
    else:  # Toms / generic percussion fallback
        dur = min(decay_s * 0.6, 0.5)
        n = max(int(dur * sr), 64)
        t = np.arange(n, dtype=np.float64) / sr
        base_hz = float(np.clip(midi_to_hz(pitch), 65.0, 420.0))
        freq = base_hz * (1.0 + 0.6 * np.exp(-t / 0.03))
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        mono = np.sin(phase) * np.exp(-t / max(dur * 0.35, 0.05)) * 0.65

    if fl.lofi_cutoff_hz > 0.0:
        mono = _spectral_lowpass(mono, sr, fl.lofi_cutoff_hz, 0.0)
        mono = np.round(mono * 64.0) / 64.0

    # Slight stereo micro-offset for hats/snare width
    if pitch in (38, 39, 40, 42, 44, 46, 49, 51):
        stereo = np.stack([mono, np.roll(mono, 3)], axis=1)
    else:
        stereo = np.stack([mono, mono], axis=1)
    return (stereo * vel).astype(np.float32)


# --- Audio FX chain -------------------------------------------------------------------------


def apply_eq(stereo: ArrayF, sr: int, params: dict[str, float]) -> ArrayF:
    n = stereo.shape[0]
    if n < 8:
        return stereo
    low_db = _param_val("eq", "low_gain", float(params.get("low_gain", 0.5)))
    mid_db = _param_val("eq", "mid_gain", float(params.get("mid_gain", 0.5)))
    mid_hz = _param_val("eq", "mid_freq", float(params.get("mid_freq", 0.5)))
    high_db = _param_val("eq", "high_gain", float(params.get("high_gain", 0.5)))

    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    # Smooth shelf & bell weights in log-frequency
    low_w = 1.0 / (1.0 + (freqs / 180.0) ** 2)
    high_w = 1.0 / (1.0 + (3500.0 / np.maximum(freqs, 1.0)) ** 2)
    mid_w = np.exp(-0.5 * (np.log2(np.maximum(freqs, 1.0) / max(mid_hz, 40.0)) / 0.7) ** 2)
    gain_db = low_db * low_w + mid_db * mid_w + high_db * high_w
    gain_lin = np.power(10.0, gain_db / 20.0)[:, None]
    spec = np.fft.rfft(stereo.astype(np.float64), axis=0) * gain_lin
    return np.fft.irfft(spec, n=n, axis=0).astype(np.float32)


def apply_delay(stereo: ArrayF, sr: int, params: dict[str, float]) -> ArrayF:
    time_ms = _param_val("delay", "time", float(params.get("time", 0.5)))
    feedback = float(np.clip(params.get("feedback", 0.3), 0.0, 0.9))
    mix = float(np.clip(params.get("mix", 0.3), 0.0, 1.0))
    delay_samples = max(int(time_ms * sr / 1000.0), 1)
    n = stereo.shape[0]
    wet = np.zeros_like(stereo, dtype=np.float64)
    gain = 1.0
    # Vectorized multi-tap echo loop (max 10 audible taps)
    for tap in range(1, 11):
        gain *= feedback if tap > 1 else 1.0
        if gain < 0.01:
            break
        off = delay_samples * tap
        if off >= n:
            break
        # Slight stereo ping-pong swap on alternating taps
        src = stereo[: n - off] if tap % 2 == 1 else stereo[: n - off, ::-1]
        wet[off:] += src * gain
    return ((1.0 - mix) * stereo + mix * wet).astype(np.float32)


def apply_reverb(stereo: ArrayF, sr: int, params: dict[str, float]) -> ArrayF:
    size = float(np.clip(params.get("size", 0.5), 0.0, 1.0))
    decay_s = _param_val("reverb", "decay", float(params.get("decay", 0.4)))
    mix = float(np.clip(params.get("mix", 0.3), 0.0, 1.0))
    predelay_ms = _param_val("reverb", "predelay", float(params.get("predelay", 0.1)))

    rt60 = float(np.clip(decay_s * (0.5 + 0.7 * size), 0.12, 3.5))
    ir_len = min(int(rt60 * sr), int(2.5 * sr))
    if ir_len < 32 or stereo.shape[0] < 8:
        return stereo

    rng = np.random.default_rng(seed=104729 + int(size * 1000))
    t = np.arange(ir_len, dtype=np.float64) / sr
    env = np.exp(-6.9 * t / rt60)
    ir = rng.standard_normal((ir_len, 2)) * env[:, None]
    # Darken tail slightly for natural room tone
    ir = _spectral_lowpass(ir, sr, 4200.0 + 3000.0 * (1.0 - size), 0.0)
    ir /= np.sqrt(np.sum(ir * ir, axis=0, keepdims=True)) + 1e-8

    pre_n = min(int(predelay_ms * sr / 1000.0), stereo.shape[0] // 2)
    n = stereo.shape[0]
    fft_n = 1 << (n + ir_len - 1).bit_length()
    dry = stereo.astype(np.float64)
    wet_full = np.fft.irfft(
        np.fft.rfft(dry, n=fft_n, axis=0) * np.fft.rfft(ir, n=fft_n, axis=0),
        n=fft_n,
        axis=0,
    )[:n]
    if pre_n > 0:
        wet_shifted = np.zeros_like(wet_full)
        wet_shifted[pre_n:] = wet_full[: n - pre_n]
        wet_full = wet_shifted
    return ((1.0 - mix) * dry + mix * wet_full).astype(np.float32)


def apply_compressor(stereo: ArrayF, sr: int, params: dict[str, float]) -> ArrayF:
    thresh_db = _param_val("compressor", "threshold", float(params.get("threshold", 0.7)))
    ratio = max(_param_val("compressor", "ratio", float(params.get("ratio", 0.2))), 1.0)
    makeup_db = _param_val("compressor", "makeup", float(params.get("makeup", 0.0)))
    # Fast block-RMS envelope follower (~5ms blocks)
    block = max(int(0.005 * sr), 16)
    n = stereo.shape[0]
    mono = np.mean(np.abs(stereo.astype(np.float64)), axis=1)
    pad = (-n) % block
    if pad:
        mono_p = np.pad(mono, (0, pad))
    else:
        mono_p = mono
    rms = np.sqrt(np.mean(mono_p.reshape(-1, block) ** 2, axis=1) + 1e-10)
    lvl_db = 20.0 * np.log10(rms)
    over_db = np.maximum(lvl_db - thresh_db, 0.0)
    red_db = over_db * (1.0 - 1.0 / ratio)
    gain_blocks = np.power(10.0, (-red_db + makeup_db) / 20.0)
    gain = np.repeat(gain_blocks, block)[:n, None]
    return (stereo * gain).astype(np.float32)


def apply_limiter(stereo: ArrayF, sr: int, params: dict[str, float]) -> ArrayF:
    ceiling_db = _param_val("limiter", "ceiling", float(params.get("ceiling", 0.9)))
    gain_db = _param_val("limiter", "gain", float(params.get("gain", 0.0)))
    ceiling = max(db_to_gain(ceiling_db), 0.05)
    driven = stereo.astype(np.float64) * db_to_gain(gain_db)
    # Soft brickwall clip scaled to ceiling
    out = ceiling * np.tanh(driven / ceiling)
    return out.astype(np.float32)


def apply_fx(
    stereo: ArrayF, sr: int, device_id: str, params: dict[str, float] | None = None
) -> ArrayF:
    """Apply a catalog audio_fx device or read-only FX plugin/rack fallback."""
    p = params or {}
    if device_id in ("eq", "pro_q"):
        return apply_eq(stereo, sr, p or {"low_gain": 0.55, "mid_gain": 0.5, "mid_freq": 0.5, "high_gain": 0.6})
    if device_id == "delay":
        return apply_delay(stereo, sr, p)
    if device_id in ("reverb", "valhalla_room"):
        return apply_reverb(stereo, sr, p or {"size": 0.65, "decay": 0.55, "mix": 0.35, "predelay": 0.1})
    if device_id == "compressor":
        return apply_compressor(stereo, sr, p)
    if device_id == "limiter":
        return apply_limiter(stereo, sr, p)
    if device_id == "audio_effect_rack":
        return apply_reverb(stereo, sr, {"size": 0.3, "decay": 0.25, "mix": 0.22, "predelay": 0.05})
    if device_id == "mixing_chain":
        out = apply_compressor(stereo, sr, {"threshold": 0.72, "ratio": 0.2, "makeup": 0.12})
        return apply_limiter(out, sr, {"ceiling": 0.95, "gain": 0.08})
    return stereo
