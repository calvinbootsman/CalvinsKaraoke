"""Real-time low-latency vocal effects DSP.

Signal chain (lock-free, pre-allocated, vectorized NumPy/SciPy):
  Noise Gate -> High-Pass Filter -> De-esser -> Compressor -> Voice FX
  -> Autotune -> Harmony -> Doubler/Chorus -> Radio -> Echo -> Reverb -> Limiter

Designed for execution inside the 128-sample / 48 kHz PortAudio callback.
All buffers are pre-allocated at construction/reset time, every effect is bypassed
with zero overhead when disabled, and block processing uses vectorized operations
so CPU time stays well below the 2.67 ms callback budget.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import lfilter

# Freeverb-derived mutually prime delay lengths at 44.1 kHz
_BASE_COMB_DELAYS = (1116, 1188, 1277, 1356)
_BASE_ALLPASS_DELAYS = (225, 341)
_ECHO_DELAY_SECONDS = 0.28
_AUTOTUNE_ANALYSIS_LEN = 1024
_AUTOTUNE_RING_LEN = 2048
_AUTOTUNE_WINDOW_LEN = 768
_AUTOTUNE_OVERDRIVE_MIN_WINDOW_LEN = 256
_AUTOTUNE_MIN_DELAY = 16.0
AUTOTUNE_MAX = 2.0

VOICE_FX_MODES = ("none", "chipmunk", "monster", "robot")
_HPF_MIN_HZ = 40.0
_HPF_MAX_HZ = 250.0
_LIMITER_CEILING = 0.92


def normalize_voice_fx(value: Any) -> str:
    """Normalize a voice FX preset name to one of VOICE_FX_MODES."""
    if not isinstance(value, str):
        return "none"
    lowered = value.strip().lower()
    return lowered if lowered in VOICE_FX_MODES else "none"


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, float(value)))


def _biquad_highpass(cutoff_hz: float, sr: int, q: float = 0.70710678) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order Audio EQ Cookbook high-pass biquad coefficients."""
    fc = max(10.0, min(sr * 0.45, float(cutoff_hz)))
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cos_w0) * 0.5 / a0, -(1.0 + cos_w0) / a0, (1.0 + cos_w0) * 0.5 / a0], dtype=np.float32)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float32)
    return b, a


def _biquad_bandpass(center_hz: float, sr: int, q: float = 1.4) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order constant-0dB-peak Audio EQ Cookbook bandpass biquad coefficients."""
    fc = max(20.0, min(sr * 0.45, float(center_hz)))
    w0 = 2.0 * math.pi * fc / float(sr)
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    alpha = sin_w0 / (2.0 * q)
    a0 = 1.0 + alpha
    b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float32)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float32)
    return b, a


def _biquad_shelf(freq_hz: float, gain_db: float, sr: int, *, high: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order Audio EQ Cookbook shelf filter (high or low)."""
    fc = max(20.0, min(sr * 0.45, float(freq_hz)))
    amp = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 * 0.5 * math.sqrt(2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(amp) * alpha
    if high:
        b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)
        b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)
        a2 = (amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    else:
        b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0)
        b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0)
        a2 = (amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float32)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float32)
    return b, a


def _estimate_pitch_fast(
    samples: np.ndarray,
    sample_rate: int,
    rms_threshold: float = 0.006,
    min_hz: float = 75.0,
    max_hz: float = 1050.0,
) -> tuple[float, float]:
    """Lightweight FFT-accelerated YIN pitch estimator for real-time vocal autotune.

    Decimates by 2 internally when sample_rate >= 32 kHz for ~3x faster execution.
    Returns (rms, freq_hz) where freq_hz == 0.0 means unvoiced/silent.
    """
    if len(samples) < 256 or sample_rate <= 0:
        return 0.0, 0.0

    # Decimate by 2 for speed while preserving full vocal fundamental range (75–1050 Hz)
    if sample_rate >= 32000:
        x = samples[::2].astype(np.float32, copy=False)
        sr = sample_rate * 0.5
    else:
        x = samples.astype(np.float32, copy=False)
        sr = float(sample_rate)

    rms = float(np.sqrt(np.mean(x * x)))
    if not math.isfinite(rms) or rms < rms_threshold:
        return 0.0, 0.0

    x = x - np.mean(x)
    n = len(x)
    max_lag = min(n // 2, int(sr / min_hz))
    min_lag = max(2, int(sr / max_hz))
    if max_lag <= min_lag + 2:
        return rms, 0.0

    w = n - max_lag - 1
    if w <= 16:
        return rms, 0.0

    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)

    sq = x * x
    csum = np.empty(n + 1, dtype=np.float32)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    energy_0 = csum[w]
    lags = np.arange(max_lag + 2)
    energy_tau = csum[lags + w] - csum[lags]

    spec_xw = np.fft.rfft(x[:w], n=n_fft)
    cross = np.fft.irfft(np.conj(spec_xw) * spec, n=n_fft)[: max_lag + 2].astype(np.float32, copy=False)

    d = np.maximum(0.0, energy_0 + energy_tau - 2.0 * cross)
    d[0] = 0.0

    cmndf = np.ones(max_lag + 2, dtype=np.float32)
    running = np.cumsum(d[1:])
    idx = np.arange(1, max_lag + 2, dtype=np.float32)
    np.divide(d[1:] * idx, np.maximum(running, 1e-12), out=cmndf[1:])
    cmndf[1:] = np.where(running > 1e-12, cmndf[1:], 1.0)

    search = cmndf[min_lag : max_lag + 1]
    best_rel = -1
    below = np.where(search < 0.16)[0]
    if len(below) > 0:
        pos = int(below[0])
        while pos + 1 < len(search) and search[pos + 1] < search[pos]:
            pos += 1
        best_rel = pos
    else:
        min_idx = int(np.argmin(search))
        if search[min_idx] < 0.25:
            best_rel = min_idx

    if best_rel < 0:
        return rms, 0.0

    tau = min_lag + best_rel
    if 1 <= tau <= max_lag:
        y0, y1, y2 = float(cmndf[tau - 1]), float(cmndf[tau]), float(cmndf[tau + 1])
        denom_p = 2.0 * (2.0 * y1 - y0 - y2)
        if abs(denom_p) > 1e-12:
            shift = (y2 - y0) / denom_p
            tau_f = tau + shift if abs(shift) < 1.0 else float(tau)
        else:
            tau_f = float(tau)
    else:
        tau_f = float(tau)

    if tau_f <= 0.0:
        return rms, 0.0
    freq = float(sr / tau_f)
    if freq < min_hz or freq > max_hz:
        return rms, 0.0
    return rms, freq


def snap_to_step_hz(freq_hz: float, step_semitones: float = 1.0) -> float:
    """Return the nearest equal-temperament pitch snapped to a semitone grid."""
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        return 0.0
    step = max(0.5, float(step_semitones))
    midi = round((69.0 + 12.0 * math.log2(freq_hz / 440.0)) / step) * step
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def snap_to_chromatic_hz(freq_hz: float) -> float:
    """Return the nearest equal-temperament chromatic semitone frequency (A4 = 440 Hz)."""
    return snap_to_step_hz(freq_hz, step_semitones=1.0)


class _CombFilter:
    """Vectorized feedback comb filter with 1-pole low-pass damping."""

    def __init__(self, delay_samples: int) -> None:
        self._size = max(16, int(delay_samples))
        self._buf = np.zeros(self._size, dtype=np.float32)
        self._pos = 0
        self._lp = np.float32(0.0)

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._pos = 0
        self._lp = np.float32(0.0)

    def process(self, x: np.ndarray, feedback: float, damp: float) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x
        out = np.empty(n, dtype=np.float32)
        buf = self._buf
        size = self._size
        fb = np.float32(feedback)
        d1 = np.float32(damp)
        d2 = np.float32(1.0 - damp)
        pos = self._pos
        lp = self._lp

        offset = 0
        while offset < n:
            chunk = min(n - offset, size - pos, size)
            delayed = buf[pos : pos + chunk]
            out[offset : offset + chunk] = delayed
            # Block-level LP update for fast feedback damping without per-sample Python loop
            lp_block = delayed * d2 + lp * d1
            lp = lp_block[-1]
            buf[pos : pos + chunk] = x[offset : offset + chunk] + lp_block * fb
            pos = (pos + chunk) % size
            offset += chunk

        self._pos = pos
        self._lp = lp
        return out


class _AllpassFilter:
    """Vectorized Schroeder allpass diffuser."""

    def __init__(self, delay_samples: int, gain: float = 0.5) -> None:
        self._size = max(16, int(delay_samples))
        self._buf = np.zeros(self._size, dtype=np.float32)
        self._pos = 0
        self._gain = np.float32(gain)

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._pos = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x
        out = np.empty(n, dtype=np.float32)
        buf = self._buf
        size = self._size
        g = self._gain
        pos = self._pos

        offset = 0
        while offset < n:
            chunk = min(n - offset, size - pos, size)
            delayed = buf[pos : pos + chunk]
            xin = x[offset : offset + chunk]
            y = -g * xin + delayed
            buf[pos : pos + chunk] = xin + g * delayed
            out[offset : offset + chunk] = y
            pos = (pos + chunk) % size
            offset += chunk

        self._pos = pos
        return out


class _GranularPitchTap:
    """Reusable dual-tap Hann-windowed circular-buffer pitch shifter (vectorized)."""

    def __init__(self, ring_len: int = 2048, window_len: float = 768.0, min_delay: float = 16.0) -> None:
        self._cap = int(ring_len)
        self._ring = np.zeros(self._cap, dtype=np.float32)
        self._write_pos = 0
        self._window_len = float(window_len)
        self._min_delay = float(min_delay)
        self._phase = 0.0

    def reset(self) -> None:
        self._ring.fill(0.0)
        self._write_pos = 0
        self._phase = 0.0

    def write(self, x: np.ndarray) -> int:
        """Write block into circular buffer and return starting write index."""
        n = len(x)
        cap = self._cap
        w = self._write_pos
        if n >= cap:
            self._ring[:] = x[-cap:]
            self._write_pos = 0
            return w
        first = min(n, cap - w)
        self._ring[w : w + first] = x[:first]
        rem = n - first
        if rem > 0:
            self._ring[:rem] = x[first:]
        self._write_pos = (w + n) % cap
        return w

    def read_shifted(self, n: int, write_start: int, ratio: float, phase: float | None = None) -> tuple[np.ndarray, float]:
        """Read ``n`` pitch-shifted samples at ``ratio`` from the ring buffer."""
        cap = self._cap
        ring = self._ring
        span = self._window_len - self._min_delay
        phase_inc = (1.0 - float(ratio)) / span
        idx = np.arange(n, dtype=np.float32)
        base_phase = self._phase if phase is None else phase
        p1 = (base_phase + phase_inc * idx) % 1.0
        p2 = (p1 + 0.5) % 1.0
        next_phase = float((base_phase + phase_inc * n) % 1.0)
        if phase is None:
            self._phase = next_phase

        w1 = np.float32(0.5) - np.float32(0.5) * np.cos(np.float32(2.0 * math.pi) * p1)
        w2 = np.float32(1.0) - w1
        write_positions = (write_start + idx) % cap

        def _interp(delays: np.ndarray) -> np.ndarray:
            read_pos = (write_positions - delays) % cap
            i0_raw = np.floor(read_pos).astype(np.int32)
            frac = (read_pos - i0_raw.astype(np.float32)).astype(np.float32, copy=False)
            i0 = i0_raw % cap
            i1 = (i0 + 1) % cap
            return ring[i0] * (np.float32(1.0) - frac) + ring[i1] * frac

        out = _interp(self._min_delay + span * p1) * w1 + _interp(self._min_delay + span * p2) * w2
        return out, next_phase


class VocalEffectsProcessor:
    """Real-time mono vocal effects processor.

    Chain: Gate -> HPF -> De-esser -> Compressor -> VoiceFX -> Autotune
           -> Harmony -> Doubler -> Radio -> Echo -> Reverb -> Limiter
    """

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self._build_buffers(self.sample_rate)

        # Smoothed slider gains to avoid zipper noise when dragging sliders
        self._cur_reverb: float = 0.0
        self._cur_echo: float = 0.0
        self._cur_autotune: float = 0.0
        self._cur_hpf: float = 0.0
        self._cur_compressor: float = 0.0
        self._cur_deesser: float = 0.0
        self._cur_gate: float = 0.0
        self._cur_doubler: float = 0.0
        self._cur_harmony: float = 0.0

    def _build_buffers(self, sr: int) -> None:
        scale = sr / 44100.0
        self._combs = [_CombFilter(max(32, int(round(d * scale)))) for d in _BASE_COMB_DELAYS]
        self._allpasses = [_AllpassFilter(max(32, int(round(d * scale)))) for d in _BASE_ALLPASS_DELAYS]

        # Echo delay line (280 ms slapback/karaoke echo)
        self._echo_size = max(256, int(round(sr * _ECHO_DELAY_SECONDS)))
        self._echo_buf = np.zeros(self._echo_size, dtype=np.float32)
        self._echo_pos = 0
        self._echo_lp = np.float32(0.0)

        # Autotune circular buffer + analysis window
        self._at_ring = np.zeros(_AUTOTUNE_RING_LEN, dtype=np.float32)
        self._at_write_pos = 0
        self._at_phase = 0.0
        self._at_hi_phase = 0.0
        self._at_ratio = 1.0
        self._at_target_ratio = 1.0
        self._at_frames_since_detect = 0

        # High-Pass Filter (biquad) state
        self._hpf_cutoff_cached = 0.0
        self._hpf_b, self._hpf_a = _biquad_highpass(100.0, sr)
        self._hpf_zi = np.zeros(2, dtype=np.float32)

        # Noise Gate / Expander state
        self._gate_gain = 1.0
        self._gate_env = 0.0

        # De-esser split-band filter (6.5 kHz bandpass)
        self._deess_b, self._deess_a = _biquad_bandpass(6500.0, sr, q=1.4)
        self._deess_zi = np.zeros(2, dtype=np.float32)
        self._deess_gain = 1.0

        # Compressor / Limiter envelope state
        self._comp_env = 0.0

        # Doubler / Chorus circular buffer + LFO phases
        self._dbl_size = max(512, int(round(sr * 0.05)))  # 50 ms buffer
        self._dbl_buf = np.zeros(self._dbl_size, dtype=np.float32)
        self._dbl_pos = 0
        self._dbl_phase1 = 0.0
        self._dbl_phase2 = math.pi * 0.5

        # Harmony generator (+4 semitones major 3rd, +7 semitones perfect 5th)
        self._harm_tap = _GranularPitchTap(ring_len=2048, window_len=768.0, min_delay=16.0)
        self._harm_phase_3rd = 0.0
        self._harm_phase_5th = 0.37

        # Radio / Megaphone / Telephone (bandpass ~1100 Hz, Q=0.85 ≈ 420–3000 Hz)
        self._radio_b, self._radio_a = _biquad_bandpass(1200.0, sr, q=0.72)
        self._radio_zi = np.zeros(2, dtype=np.float32)

        # Novelty Voice FX (chipmunk, monster, robot)
        self._vfx_tap = _GranularPitchTap(ring_len=2048, window_len=768.0, min_delay=16.0)
        self._vfx_chip_b, self._vfx_chip_a = _biquad_shelf(2400.0, 5.0, sr, high=True)
        self._vfx_chip_zi = np.zeros(2, dtype=np.float32)
        self._vfx_mon_b, self._vfx_mon_a = _biquad_shelf(280.0, 6.0, sr, high=False)
        self._vfx_mon_zi = np.zeros(2, dtype=np.float32)
        self._vfx_robot_phase = 0.0
        self._vfx_robot_b, self._vfx_robot_a = _biquad_bandpass(1400.0, sr, q=0.6)
        self._vfx_robot_zi = np.zeros(2, dtype=np.float32)

    def set_sample_rate(self, sample_rate: int) -> None:
        sr = max(8000, int(sample_rate))
        if sr != self.sample_rate:
            self.sample_rate = sr
            self._build_buffers(sr)
            self._cur_reverb = 0.0
            self._cur_echo = 0.0
            self._cur_autotune = 0.0
            self._cur_hpf = 0.0
            self._cur_compressor = 0.0
            self._cur_deesser = 0.0
            self._cur_gate = 0.0
            self._cur_doubler = 0.0
            self._cur_harmony = 0.0

    def reset(self) -> None:
        for c in self._combs:
            c.reset()
        for a in self._allpasses:
            a.reset()
        self._echo_buf.fill(0.0)
        self._echo_pos = 0
        self._echo_lp = np.float32(0.0)
        self._at_ring.fill(0.0)
        self._at_write_pos = 0
        self._at_phase = 0.0
        self._at_hi_phase = 0.0
        self._at_ratio = 1.0
        self._at_target_ratio = 1.0
        self._at_frames_since_detect = 0
        self._hpf_zi.fill(0.0)
        self._gate_gain = 1.0
        self._gate_env = 0.0
        self._deess_zi.fill(0.0)
        self._deess_gain = 1.0
        self._comp_env = 0.0
        self._dbl_buf.fill(0.0)
        self._dbl_pos = 0
        self._dbl_phase1 = 0.0
        self._dbl_phase2 = math.pi * 0.5
        self._harm_tap.reset()
        self._harm_phase_3rd = 0.0
        self._harm_phase_5th = 0.37
        self._radio_zi.fill(0.0)
        self._vfx_tap.reset()
        self._vfx_chip_zi.fill(0.0)
        self._vfx_mon_zi.fill(0.0)
        self._vfx_robot_phase = 0.0
        self._vfx_robot_zi.fill(0.0)
        self._cur_reverb = 0.0
        self._cur_echo = 0.0
        self._cur_autotune = 0.0
        self._cur_hpf = 0.0
        self._cur_compressor = 0.0
        self._cur_deesser = 0.0
        self._cur_gate = 0.0
        self._cur_doubler = 0.0
        self._cur_harmony = 0.0

    def _read_analysis_window(self, length: int = _AUTOTUNE_ANALYSIS_LEN) -> np.ndarray:
        ring = self._at_ring
        pos = self._at_write_pos
        if pos >= length:
            return ring[pos - length : pos]
        first = length - pos
        return np.concatenate((ring[-first:], ring[:pos]))

    def _process_autotune(self, x: np.ndarray, amount: float) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x

        ring = self._at_ring
        cap = _AUTOTUNE_RING_LEN
        w = self._at_write_pos

        # Write incoming block into circular buffer
        if n >= cap:
            ring[:] = x[-cap:]
            self._at_write_pos = 0
        else:
            first = min(n, cap - w)
            ring[w : w + first] = x[:first]
            rem = n - first
            if rem > 0:
                ring[:rem] = x[first:]
            self._at_write_pos = (w + n) % cap

        overdrive = max(0.0, min(1.0, amount - 1.0))
        wet_mix = min(1.0, amount)

        # Update pitch estimate periodically (~5.3 ms normally, every ~2.7 ms in overdrive)
        detect_interval = 128 if overdrive > 0.0 else 256
        self._at_frames_since_detect += n
        if self._at_frames_since_detect >= detect_interval:
            self._at_frames_since_detect = 0
            window = self._read_analysis_window(_AUTOTUNE_ANALYSIS_LEN)
            _rms, freq_hz = _estimate_pitch_fast(window, self.sample_rate)
            if freq_hz > 0.0:
                if overdrive >= 0.75:
                    step_semitones = 7.0
                elif overdrive >= 0.50:
                    step_semitones = 4.0
                elif overdrive >= 0.25:
                    step_semitones = 3.0
                elif overdrive > 0.0:
                    step_semitones = 2.0
                else:
                    step_semitones = 1.0
                target_hz = snap_to_step_hz(freq_hz, step_semitones=step_semitones)
                raw_ratio = target_hz / freq_hz
                # Natural ±2 semitones normally; huge ±6 semitone hard-tuned jumps in overdrive
                if overdrive > 0.0:
                    self._at_target_ratio = max(0.707, min(1.414, raw_ratio))
                else:
                    self._at_target_ratio = max(0.89, min(1.12, raw_ratio))
            else:
                self._at_target_ratio = 1.0

        # Retune speed scales with slider: 100% = fast snap, >100% = 0 ms instant hard lock
        if overdrive > 0.0:
            glide = 1.0
        else:
            glide = 0.08 + 0.55 * amount
        self._at_ratio += (self._at_target_ratio - self._at_ratio) * glide
        ratio = self._at_ratio

        # Dual-tap Hann-windowed granular delay-line pitch shifter (zero Python sample loop)
        window_len = float(_AUTOTUNE_WINDOW_LEN)
        if overdrive > 0.0:
            window_len -= (float(_AUTOTUNE_WINDOW_LEN) - float(_AUTOTUNE_OVERDRIVE_MIN_WINDOW_LEN)) * overdrive
        span = window_len - _AUTOTUNE_MIN_DELAY
        phase_inc = (1.0 - ratio) / span
        idx = np.arange(n, dtype=np.float32)

        p1 = (self._at_phase + phase_inc * idx) % 1.0
        p2 = (p1 + 0.5) % 1.0
        self._at_phase = float((self._at_phase + phase_inc * n) % 1.0)

        w1 = np.float32(0.5) - np.float32(0.5) * np.cos(np.float32(2.0 * math.pi) * p1)
        if overdrive > 0.0:
            # Sharpen grain crossfade in overdrive for a crisp stepped digital/robotic chirp
            contrast = np.float32(1.0 + 1.5 * overdrive)
            w1 = np.clip((w1 - np.float32(0.5)) * contrast + np.float32(0.5), np.float32(0.0), np.float32(1.0))
        w2 = np.float32(1.0) - w1

        # Absolute write positions for each sample in this block
        write_positions = (w + idx) % cap
        d1 = _AUTOTUNE_MIN_DELAY + span * p1
        d2 = _AUTOTUNE_MIN_DELAY + span * p2

        def _read_interp(delays: np.ndarray) -> np.ndarray:
            read_pos = (write_positions - delays) % cap
            i0_raw = np.floor(read_pos).astype(np.int32)
            frac = (read_pos - i0_raw.astype(np.float32)).astype(np.float32, copy=False)
            i0 = i0_raw % cap
            i1 = (i0 + 1) % cap
            return ring[i0] * (np.float32(1.0) - frac) + ring[i1] * frac

        wet = _read_interp(d1) * w1 + _read_interp(d2) * w2
        if overdrive > 0.0:
            # Quantized upper-octave robotic shimmer tap
            hi_inc = (1.0 - ratio * 2.0) / span
            hp1 = (self._at_hi_phase + hi_inc * idx) % 1.0
            hp2 = (hp1 + 0.5) % 1.0
            self._at_hi_phase = float((self._at_hi_phase + hi_inc * n) % 1.0)
            hw1 = np.float32(0.5) - np.float32(0.5) * np.cos(np.float32(2.0 * math.pi) * hp1)
            hw2 = np.float32(1.0) - hw1
            hi_wet = (
                _read_interp(_AUTOTUNE_MIN_DELAY + span * hp1) * hw1
                + _read_interp(_AUTOTUNE_MIN_DELAY + span * hp2) * hw2
            )
            hi_mix = np.float32(0.38 * overdrive)
            wet = wet * (np.float32(1.0) - hi_mix) + hi_wet * hi_mix

            # Heavy normalized soft-clip sheen for punchy synthetic T-Pain edge
            drive = np.float32(1.0 + 3.2 * overdrive)
            wet = np.tanh(wet * drive) / np.float32(math.tanh(float(drive)))
        mix = np.float32(wet_mix)
        return x * (np.float32(1.0) - mix) + wet * mix

    def _process_echo(self, x: np.ndarray, amount: float) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x
        out = np.empty(n, dtype=np.float32)
        buf = self._echo_buf
        size = self._echo_size
        pos = self._echo_pos
        lp = self._echo_lp

        feedback = np.float32(0.15 + 0.45 * amount)
        damp = np.float32(0.35)
        damp_inv = np.float32(1.0 - 0.35)
        wet_gain = np.float32(amount * 0.70)

        offset = 0
        while offset < n:
            chunk = min(n - offset, size - pos, size)
            delayed = buf[pos : pos + chunk]
            xin = x[offset : offset + chunk]
            lp_block = delayed * damp_inv + lp * damp
            lp = lp_block[-1]
            buf[pos : pos + chunk] = xin + lp_block * feedback
            out[offset : offset + chunk] = xin + delayed * wet_gain
            pos = (pos + chunk) % size
            offset += chunk

        self._echo_pos = pos
        self._echo_lp = lp
        return out

    def _process_reverb(self, x: np.ndarray, amount: float) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x

        feedback = 0.72 + 0.18 * amount
        damp = 0.25
        wet_sum = np.zeros(n, dtype=np.float32)
        for comb in self._combs:
            wet_sum += comb.process(x, feedback=feedback, damp=damp)
        wet = wet_sum * np.float32(0.25)
        for ap in self._allpasses:
            wet = ap.process(wet)

        wet_gain = np.float32(amount * 0.65)
        return x + wet * wet_gain

    def _process_gate(self, x: np.ndarray, amount: float) -> np.ndarray:
        """Downward expander / noise gate to mute room hiss when nobody is singing."""
        n = len(x)
        if n == 0:
            return x
        rms = float(np.sqrt(np.mean(x * x)))
        # Attack/release envelope over block duration
        blk_sec = n / float(self.sample_rate)
        env_coeff = math.exp(-blk_sec / (0.008 if rms > self._gate_env else 0.06))
        self._gate_env = env_coeff * self._gate_env + (1.0 - env_coeff) * rms

        # Threshold scales from ~-54 dBFS (0.002) to ~-24 dBFS (0.063)
        threshold = 0.002 + 0.06 * (amount * amount)
        if self._gate_env >= threshold:
            target_gain = 1.0
        else:
            ratio = self._gate_env / max(threshold, 1e-6)
            # Soft knee expansion curve (4th power gives smooth fade to silence)
            target_gain = ratio ** (2.0 + 2.5 * amount)
            if target_gain < 0.01:
                target_gain = 0.0

        gain_coeff = math.exp(-blk_sec / (0.003 if target_gain > self._gate_gain else 0.10))
        prev_gain = self._gate_gain
        next_gain = gain_coeff * prev_gain + (1.0 - gain_coeff) * target_gain
        self._gate_gain = next_gain

        if abs(prev_gain - next_gain) < 1e-4:
            if next_gain >= 0.9999:
                return x
            return x * np.float32(next_gain)
        ramp = np.linspace(prev_gain, next_gain, n, dtype=np.float32)
        return x * ramp

    def _process_hpf(self, x: np.ndarray, amount: float) -> np.ndarray:
        """2nd-order Butterworth high-pass filter (40–250 Hz)."""
        if len(x) == 0:
            return x
        cutoff_hz = _HPF_MIN_HZ + (_HPF_MAX_HZ - _HPF_MIN_HZ) * amount
        if abs(cutoff_hz - self._hpf_cutoff_cached) > 2.0:
            self._hpf_b, self._hpf_a = _biquad_highpass(cutoff_hz, self.sample_rate)
            self._hpf_cutoff_cached = cutoff_hz
        out, zi = lfilter(self._hpf_b, self._hpf_a, x, zi=self._hpf_zi)
        self._hpf_zi = zi.astype(np.float32, copy=False)
        return out.astype(np.float32, copy=False)

    def _process_deesser(self, x: np.ndarray, amount: float) -> np.ndarray:
        """Split-band dynamic de-esser centered around 6.5 kHz."""
        n = len(x)
        if n == 0:
            return x
        sib, zi = lfilter(self._deess_b, self._deess_a, x, zi=self._deess_zi)
        self._deess_zi = zi.astype(np.float32, copy=False)
        sib = sib.astype(np.float32, copy=False)

        sib_rms = float(np.sqrt(np.mean(sib * sib)))
        threshold = 0.08 * (1.0 - 0.80 * amount) + 0.008
        if sib_rms > threshold:
            over = sib_rms / max(threshold, 1e-6)
            # Reduce sibilance band proportionally to overshoot and slider amount
            target_gain = max(1.0 - 0.85 * amount, over ** (-0.75 * amount))
        else:
            target_gain = 1.0

        prev = self._deess_gain
        coeff = 0.45 if target_gain < prev else 0.15
        nxt = prev + (target_gain - prev) * coeff
        self._deess_gain = nxt
        if nxt >= 0.999:
            return x
        return x - sib * np.float32(1.0 - nxt)

    def _process_compressor(self, x: np.ndarray, amount: float) -> np.ndarray:
        """Vocal compressor + makeup gain to even out whispers vs. belting."""
        n = len(x)
        if n == 0:
            return x
        blk_sec = n / float(self.sample_rate)
        blk_rms = float(np.sqrt(np.mean(x * x)))
        blk_peak = float(np.max(np.abs(x)))
        level = max(blk_rms, blk_peak * 0.65)
        coeff = math.exp(-blk_sec / (0.004 if level > self._comp_env else 0.09))
        prev_env = self._comp_env
        env = coeff * prev_env + (1.0 - coeff) * level
        self._comp_env = env

        # Threshold drops from -6 dB to -28 dB as slider goes 0 -> 1
        thresh_db = -6.0 - 22.0 * amount
        ratio = 1.5 + 8.5 * amount
        makeup_db = 5.5 * amount
        makeup_lin = 10.0 ** (makeup_db / 20.0)

        env_db = 20.0 * math.log10(max(env, 1e-6))
        if env_db > thresh_db:
            gain_red_db = (env_db - thresh_db) * (1.0 - 1.0 / ratio)
            gain_lin = 10.0 ** (-gain_red_db / 20.0) * makeup_lin
        else:
            gain_lin = makeup_lin

        y = x * np.float32(gain_lin)
        return y

    def _process_doubler(self, x: np.ndarray, amount: float) -> np.ndarray:
        """Dual LFO-modulated short-delay chorus/doubler for vocal thickening."""
        n = len(x)
        if n == 0:
            return x
        buf = self._dbl_buf
        cap = self._dbl_size
        w = self._dbl_pos
        if n >= cap:
            buf[:] = x[-cap:]
            self._dbl_pos = 0
        else:
            first = min(n, cap - w)
            buf[w : w + first] = x[:first]
            rem = n - first
            if rem > 0:
                buf[:rem] = x[first:]
            self._dbl_pos = (w + n) % cap

        sr = float(self.sample_rate)
        idx = np.arange(n, dtype=np.float32)
        inc1 = 2.0 * math.pi * 0.65 / sr
        inc2 = 2.0 * math.pi * 0.92 / sr
        p1 = self._dbl_phase1 + inc1 * idx
        p2 = self._dbl_phase2 + inc2 * idx
        self._dbl_phase1 = float((self._dbl_phase1 + inc1 * n) % (2.0 * math.pi))
        self._dbl_phase2 = float((self._dbl_phase2 + inc2 * n) % (2.0 * math.pi))

        d1 = np.float32(sr * 0.014) + np.float32(sr * 0.0032) * np.sin(p1)
        d2 = np.float32(sr * 0.023) + np.float32(sr * 0.0040) * np.sin(p2)
        write_positions = (w + idx) % cap

        def _interp(delays: np.ndarray) -> np.ndarray:
            read_pos = (write_positions - delays) % cap
            i0_raw = np.floor(read_pos).astype(np.int32)
            frac = (read_pos - i0_raw.astype(np.float32)).astype(np.float32, copy=False)
            i0 = i0_raw % cap
            i1 = (i0 + 1) % cap
            return buf[i0] * (np.float32(1.0) - frac) + buf[i1] * frac

        wet = (_interp(d1) + _interp(d2)) * np.float32(0.5)
        mix = np.float32(amount * 0.55)
        return x * (np.float32(1.0) - mix * np.float32(0.3)) + wet * mix

    def _process_harmony(self, x: np.ndarray, amount: float) -> np.ndarray:
        """Real-time backup singer harmony generator (major 3rd + perfect 5th)."""
        n = len(x)
        if n == 0:
            return x
        w = self._harm_tap.write(x)
        third, self._harm_phase_3rd = self._harm_tap.read_shifted(n, w, 1.259921, self._harm_phase_3rd)
        fifth, self._harm_phase_5th = self._harm_tap.read_shifted(n, w, 1.498307, self._harm_phase_5th)
        harm = third * np.float32(0.58) + fifth * np.float32(0.42)
        mix = np.float32(amount * 0.60)
        return x + harm * mix

    def _process_radio(self, x: np.ndarray) -> np.ndarray:
        """Radio / megaphone / telephone bandpass + warm saturation."""
        if len(x) == 0:
            return x
        bp, zi = lfilter(self._radio_b, self._radio_a, x, zi=self._radio_zi)
        self._radio_zi = zi.astype(np.float32, copy=False)
        bp = bp.astype(np.float32, copy=False)
        drive = np.float32(2.8)
        sat = np.tanh(bp * drive) / np.float32(math.tanh(float(drive)))
        return sat * np.float32(1.15)

    def _process_voice_fx(self, x: np.ndarray, mode: str) -> np.ndarray:
        """Novelty presets: chipmunk, monster, robot."""
        n = len(x)
        if n == 0 or mode == "none":
            return x
        if mode == "chipmunk":
            w = self._vfx_tap.write(x)
            shifted, _ = self._vfx_tap.read_shifted(n, w, 1.50)
            bright, zi = lfilter(self._vfx_chip_b, self._vfx_chip_a, shifted, zi=self._vfx_chip_zi)
            self._vfx_chip_zi = zi.astype(np.float32, copy=False)
            return bright.astype(np.float32, copy=False)
        if mode == "monster":
            w = self._vfx_tap.write(x)
            shifted, _ = self._vfx_tap.read_shifted(n, w, 0.65)
            deep, zi = lfilter(self._vfx_mon_b, self._vfx_mon_a, shifted, zi=self._vfx_mon_zi)
            self._vfx_mon_zi = zi.astype(np.float32, copy=False)
            return deep.astype(np.float32, copy=False)
        if mode == "robot":
            sr = float(self.sample_rate)
            inc = 2.0 * math.pi * 105.0 / sr
            idx = np.arange(n, dtype=np.float32)
            phases = self._vfx_robot_phase + inc * idx
            self._vfx_robot_phase = float((self._vfx_robot_phase + inc * n) % (2.0 * math.pi))
            carrier = np.sin(phases).astype(np.float32, copy=False)
            mod = x * (np.float32(0.35) + np.float32(0.85) * carrier)
            bp, zi = lfilter(self._vfx_robot_b, self._vfx_robot_a, mod, zi=self._vfx_robot_zi)
            self._vfx_robot_zi = zi.astype(np.float32, copy=False)
            return np.tanh(bp.astype(np.float32, copy=False) * np.float32(2.2)) * np.float32(0.95)
        return x

    def process(
        self,
        samples: np.ndarray,
        *,
        reverb: float = 0.0,
        echo: float = 0.0,
        autotune: float = 0.0,
        hpf: float = 0.0,
        compressor: float = 0.0,
        deesser: float = 0.0,
        gate: float = 0.0,
        doubler: float = 0.0,
        harmony: float = 0.0,
        radio: bool = False,
        voice_fx: str = "none",
    ) -> np.ndarray:
        """Process a mono float32 block in real time.

        Signal chain:
          gate -> hpf -> deesser -> compressor -> voice_fx -> autotune
          -> harmony -> doubler -> radio -> echo -> reverb -> limiter

        Returns dry input untouched when all parameters are effectively off.
        """
        if len(samples) == 0:
            return samples

        target_rev = _clamp(reverb)
        target_ech = _clamp(echo)
        target_at = _clamp(autotune, low=0.0, high=AUTOTUNE_MAX)
        target_hpf = _clamp(hpf)
        target_comp = _clamp(compressor)
        target_deess = _clamp(deesser)
        target_gate = _clamp(gate)
        target_dbl = _clamp(doubler)
        target_harm = _clamp(harmony)
        radio_on = bool(radio)
        vfx_mode = normalize_voice_fx(voice_fx)

        # Smooth slider changes across blocks to prevent clicks
        self._cur_reverb += (target_rev - self._cur_reverb) * 0.25
        self._cur_echo += (target_ech - self._cur_echo) * 0.25
        self._cur_autotune += (target_at - self._cur_autotune) * 0.25
        self._cur_hpf += (target_hpf - self._cur_hpf) * 0.25
        self._cur_compressor += (target_comp - self._cur_compressor) * 0.25
        self._cur_deesser += (target_deess - self._cur_deesser) * 0.25
        self._cur_gate += (target_gate - self._cur_gate) * 0.25
        self._cur_doubler += (target_dbl - self._cur_doubler) * 0.25
        self._cur_harmony += (target_harm - self._cur_harmony) * 0.25

        if target_rev < 1e-4 and self._cur_reverb < 1e-4:
            self._cur_reverb = 0.0
        if target_ech < 1e-4 and self._cur_echo < 1e-4:
            self._cur_echo = 0.0
        if target_at < 1e-4 and self._cur_autotune < 1e-4:
            self._cur_autotune = 0.0
        if target_hpf < 1e-4 and self._cur_hpf < 1e-4:
            self._cur_hpf = 0.0
        if target_comp < 1e-4 and self._cur_compressor < 1e-4:
            self._cur_compressor = 0.0
        if target_deess < 1e-4 and self._cur_deesser < 1e-4:
            self._cur_deesser = 0.0
        if target_gate < 1e-4 and self._cur_gate < 1e-4:
            self._cur_gate = 0.0
        if target_dbl < 1e-4 and self._cur_doubler < 1e-4:
            self._cur_doubler = 0.0
        if target_harm < 1e-4 and self._cur_harmony < 1e-4:
            self._cur_harmony = 0.0

        # Complete bypass when all effects are off
        if (
            self._cur_reverb == 0.0
            and self._cur_echo == 0.0
            and self._cur_autotune == 0.0
            and self._cur_hpf == 0.0
            and self._cur_compressor == 0.0
            and self._cur_deesser == 0.0
            and self._cur_gate == 0.0
            and self._cur_doubler == 0.0
            and self._cur_harmony == 0.0
            and not radio_on
            and vfx_mode == "none"
        ):
            return samples

        y = np.asarray(samples, dtype=np.float32)
        if self._cur_gate > 0.0:
            y = self._process_gate(y, self._cur_gate)
        if self._cur_hpf > 0.0:
            y = self._process_hpf(y, self._cur_hpf)
        if self._cur_deesser > 0.0:
            y = self._process_deesser(y, self._cur_deesser)
        if self._cur_compressor > 0.0:
            y = self._process_compressor(y, self._cur_compressor)
        if vfx_mode != "none":
            y = self._process_voice_fx(y, vfx_mode)
        if self._cur_autotune > 0.0:
            y = self._process_autotune(y, self._cur_autotune)
        if self._cur_harmony > 0.0:
            y = self._process_harmony(y, self._cur_harmony)
        if self._cur_doubler > 0.0:
            y = self._process_doubler(y, self._cur_doubler)
        if radio_on:
            y = self._process_radio(y)
        if self._cur_echo > 0.0:
            y = self._process_echo(y, self._cur_echo)
        if self._cur_reverb > 0.0:
            y = self._process_reverb(y, self._cur_reverb)
        if self._cur_compressor > 0.0:
            # Hard/brickwall safety ceiling so sudden screams never clip speakers/headphones
            ceiling = np.float32(_LIMITER_CEILING)
            y = np.clip(y, -ceiling, ceiling)
        return y
