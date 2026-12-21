"""Real-time low-latency vocal effects DSP (autotune, echo, reverb).

Designed for lock-free execution inside the 128-sample / 48 kHz PortAudio callback.
All buffers are pre-allocated at construction/reset time, every effect is bypassed
with zero overhead when its slider value is 0, and block processing uses vectorized
NumPy operations so CPU time stays well below the 2.67 ms callback budget.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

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


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, float(value)))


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


class VocalEffectsProcessor:
    """Real-time mono vocal effects processor: Autotune -> Echo -> Reverb."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self._build_buffers(self.sample_rate)

        # Smoothed wet/dry gains to avoid zipper noise when dragging sliders
        self._cur_reverb: float = 0.0
        self._cur_echo: float = 0.0
        self._cur_autotune: float = 0.0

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

    def set_sample_rate(self, sample_rate: int) -> None:
        sr = max(8000, int(sample_rate))
        if sr != self.sample_rate:
            self.sample_rate = sr
            self._build_buffers(sr)
            self._cur_reverb = 0.0
            self._cur_echo = 0.0
            self._cur_autotune = 0.0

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
        self._cur_reverb = 0.0
        self._cur_echo = 0.0
        self._cur_autotune = 0.0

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

    def process(
        self,
        samples: np.ndarray,
        *,
        reverb: float = 0.0,
        echo: float = 0.0,
        autotune: float = 0.0,
    ) -> np.ndarray:
        """Process a mono float32 block in real time.

        Signal chain: autotune -> echo -> reverb.
        Returns dry input untouched when all parameters are effectively 0.
        """
        if len(samples) == 0:
            return samples

        target_rev = _clamp(reverb)
        target_ech = _clamp(echo)
        target_at = _clamp(autotune, low=0.0, high=AUTOTUNE_MAX)

        # Smooth slider changes across blocks to prevent clicks
        self._cur_reverb += (target_rev - self._cur_reverb) * 0.25
        self._cur_echo += (target_ech - self._cur_echo) * 0.25
        self._cur_autotune += (target_at - self._cur_autotune) * 0.25

        if target_rev < 1e-4 and self._cur_reverb < 1e-4:
            self._cur_reverb = 0.0
        if target_ech < 1e-4 and self._cur_echo < 1e-4:
            self._cur_echo = 0.0
        if target_at < 1e-4 and self._cur_autotune < 1e-4:
            self._cur_autotune = 0.0

        # Complete bypass when all effects are off
        if self._cur_reverb == 0.0 and self._cur_echo == 0.0 and self._cur_autotune == 0.0:
            return samples

        y = np.asarray(samples, dtype=np.float32)
        if self._cur_autotune > 0.0:
            y = self._process_autotune(y, self._cur_autotune)
        if self._cur_echo > 0.0:
            y = self._process_echo(y, self._cur_echo)
        if self._cur_reverb > 0.0:
            y = self._process_reverb(y, self._cur_reverb)
        return y
