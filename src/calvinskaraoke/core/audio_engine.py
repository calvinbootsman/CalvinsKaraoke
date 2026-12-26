from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import lfilter

from core.sync_state import _UNSET, PayloadBuilder, PlaybackSyncState
from core.vocal_fx import VocalEffectsProcessor

if sys.platform.startswith("linux"):
    os.environ.setdefault("PIPEWIRE_LATENCY", "128/48000")

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_SQRT_HALF = np.float32(0.70710678)
_MIC_RING_SIZE = 4096
_BRIDGE_RING_SIZE = 32768
_PITCH_WINDOW = 2048
_MIC_HP_B = np.array([1.0, -1.0], dtype=np.float32)
_MIC_HP_A = np.array([1.0, -0.995], dtype=np.float32)
_WASAPI_SHARED_BLOCKS = (512, 1024, 2048)
_HEALTH_CHECK_INTERVAL = 1.0
_HEALTH_STARTUP_GRACE = 2.0
_HEALTH_DROPOUT_THRESHOLD = 3
_HEALTH_BAD_WINDOWS = 2


def _try_import_sounddevice() -> Any | None:
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
        return sd
    except Exception:
        return None


def decode_and_resample_stem(path: Path, target_sr: int) -> np.ndarray:
    """Decode an audio file to stereo float32 PCM at ``target_sr`` Hz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    data, src_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]

    src_sr_int = int(src_sr)
    target_sr_int = int(target_sr)
    if src_sr_int > 0 and target_sr_int > 0 and src_sr_int != target_sr_int:
        g = math.gcd(target_sr_int, src_sr_int)
        data = resample_poly(data, target_sr_int // g, src_sr_int // g, axis=0).astype(
            np.float32,
            copy=False,
        )
    else:
        data = np.ascontiguousarray(data, dtype=np.float32)

    if not data.flags["C_CONTIGUOUS"]:
        data = np.ascontiguousarray(data, dtype=np.float32)
    return data


def soft_limit(buf: np.ndarray) -> np.ndarray:
    """Smoothly soft-limit audio above 0.85 so output stays strictly within (-1, 1)."""
    threshold = np.float32(0.85)
    headroom = np.float32(0.149)
    abs_buf = np.abs(buf)
    if not np.any(abs_buf > threshold):
        return buf
    over = abs_buf > threshold
    limited = buf.copy()
    excess = (abs_buf[over] - threshold) / headroom
    limited[over] = np.sign(buf[over]) * (threshold + headroom * np.tanh(excess))
    return limited


def frequency_to_note(frequency_hz: float) -> str:
    freq = float(frequency_hz or 0.0)
    if not math.isfinite(freq) or freq <= 0.0:
        return ""
    midi = int(round(69.0 + 12.0 * math.log2(freq / 440.0)))
    octave = (midi // 12) - 1
    note_name = NOTE_NAMES[midi % 12]
    return f"{note_name}{octave}"


def detect_pitch_hz(
    samples: np.ndarray,
    sample_rate: int,
    rms_threshold: float = 0.005,
    min_hz: float = 65.0,
    max_hz: float = 1100.0,
) -> tuple[float, float, str]:
    """Estimate pitch via FFT-accelerated YIN/CMNDF. Returns (rms, freq_hz, note_name)."""
    if samples is None or len(samples) == 0 or sample_rate <= 0:
        return 0.0, 0.0, ""

    x = np.asarray(samples, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    if not math.isfinite(rms) or rms < rms_threshold:
        return max(0.0, rms if math.isfinite(rms) else 0.0), 0.0, ""

    # Remove DC offset
    x = x - np.mean(x)
    n = len(x)
    max_lag = min(n // 2, int(sample_rate / max(1.0, min_hz)))
    min_lag = max(2, int(sample_rate / max(1.0, max_hz)))
    if max_lag <= min_lag + 2:
        return rms, 0.0, ""

    # Autocorrelation via zero-padded FFT
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 2]

    # YIN squared difference function: d(tau) = sum_{i=0}^{W-1} (x[i] - x[i+tau])^2
    # using fixed window W = n - max_lag - 1 so all lags compare equal sample counts
    w = n - max_lag - 1
    if w <= 16:
        return rms, 0.0, ""

    # Recompute exact windowed energy terms via cumulative sum
    sq = x * x
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    energy_0 = csum[w]
    lags = np.arange(max_lag + 2)
    energy_tau = csum[lags + w] - csum[lags]

    # Cross-term computed with exact window W
    x_w = x[:w]
    spec_xw = np.fft.rfft(x_w, n=n_fft)
    cross = np.fft.irfft(np.conj(spec_xw) * spec, n=n_fft)[: max_lag + 2]

    d = energy_0 + energy_tau - 2.0 * cross
    d[0] = 0.0
    np.maximum(d, 0.0, out=d)

    # Cumulative mean normalized difference function (CMNDF)
    cmndf = np.ones(max_lag + 2, dtype=np.float64)
    running = np.cumsum(d[1:])
    denom = np.where(running > 1e-12, running, 1.0)
    idx = np.arange(1, max_lag + 2, dtype=np.float64)
    cmndf[1:] = np.where(running > 1e-12, d[1:] * idx / denom, 1.0)

    # Absolute threshold search (first local minimum below 0.15, else global min below 0.25)
    search = cmndf[min_lag : max_lag + 1]
    best_rel = -1
    threshold = 0.15
    below = np.where(search < threshold)[0]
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
        return rms, 0.0, ""

    tau = min_lag + best_rel
    # Parabolic interpolation for sub-sample precision
    if 1 <= tau <= max_lag:
        y0, y1, y2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
        denom_p = 2.0 * (2.0 * y1 - y0 - y2)
        if abs(denom_p) > 1e-12:
            shift = (y2 - y0) / denom_p
            if abs(shift) < 1.0:
                tau_f = tau + shift
            else:
                tau_f = float(tau)
        else:
            tau_f = float(tau)
    else:
        tau_f = float(tau)

    if tau_f <= 0.0:
        return rms, 0.0, ""
    freq = float(sample_rate / tau_f)
    if freq < min_hz or freq > max_hz:
        return rms, 0.0, ""
    return rms, freq, frequency_to_note(freq)


def _device_list(sd: Any) -> list[dict[str, Any]]:
    return [dict(dev) for dev in sd.query_devices()]


def _hostapi_list(sd: Any) -> list[dict[str, Any]]:
    return [dict(api) for api in sd.query_hostapis()]


def _is_linux_preferred_device(name: str) -> int:
    lower = name.lower()
    if "pipewire" in lower:
        return 0
    if lower == "default" or lower.startswith("default"):
        return 1
    if "pulse" in lower:
        return 2
    if "hw:" in lower:
        return 5
    return 3


def select_preferred_host_api(sd: Any, platform: str | None = None) -> tuple[int, dict[str, Any]] | tuple[None, None]:
    """Select the best PortAudio host API index and info dict for the current OS."""
    plat = sys.platform if platform is None else platform
    try:
        hostapis = _hostapi_list(sd)
        devices = _device_list(sd)
    except Exception:
        return None, None

    if not hostapis:
        return None, None

    def _has_output(api_idx: int) -> bool:
        return any(
            int(d.get("hostapi", -1)) == api_idx and int(d.get("max_output_channels", 0)) > 0
            for d in devices
        )

    if plat == "win32":
        preferences = ("Windows WASAPI", "ASIO", "Windows DirectSound", "MME")
    elif plat.startswith("linux"):
        preferences = ("JACK Audio Connection Kit", "ALSA", "OSS")
    elif plat == "darwin":
        preferences = ("Core Audio",)
    else:
        preferences = ()

    for pref in preferences:
        for idx, api in enumerate(hostapis):
            if str(api.get("name", "")) == pref and _has_output(idx):
                return idx, api

    for idx, api in enumerate(hostapis):
        if _has_output(idx):
            return idx, api
    return 0, hostapis[0]


def _hostapi_short_label(api_name: str, *, exclusive: bool = False) -> str:
    if api_name == "Windows WASAPI":
        return "WASAPI Excl" if exclusive else "WASAPI Shared"
    if api_name == "JACK Audio Connection Kit":
        return "PipeWire/JACK"
    if api_name == "ALSA":
        return "ALSA"
    if api_name == "Core Audio":
        return "Core Audio"
    if api_name == "ASIO":
        return "ASIO"
    return api_name or "Native"


@dataclass
class _LoadedTrack:
    song_id: str
    song_version: int
    sample_rate: int
    instrumental: np.ndarray
    vocals: np.ndarray | None
    length: int
    duration: float


class _MicBridgeRing:
    """Primed, EMA-smoothed drift-compensating SPSC ring buffer for split WASAPI streams."""

    def __init__(self, capacity: int = _BRIDGE_RING_SIZE, target_fill: int = 512) -> None:
        self._cap = int(capacity)
        self._buf = np.zeros(self._cap, dtype=np.float32)
        self._write_idx: int = 0
        self._read_idx: int = 0
        self._target_fill: int = max(128, int(target_fill))
        self._primed: bool = False
        self._avg_avail: float = float(self._target_fill)
        self._interp_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.underflows: int = 0
        self.overflows: int = 0

    def reset(self, target_fill: int | None = None) -> None:
        self._write_idx = 0
        self._read_idx = 0
        self._primed = False
        self.underflows = 0
        self.overflows = 0
        if target_fill is not None:
            self._target_fill = max(128, int(target_fill))
        self._avg_avail = float(self._target_fill)
        self._buf.fill(0.0)

    def push(self, mono: np.ndarray) -> None:
        n = len(mono)
        if n == 0:
            return
        cap = self._cap
        w = self._write_idx
        if n >= cap:
            self._buf[:] = mono[-cap:]
            self._write_idx = w + n
            return
        pos = w % cap
        first = min(n, cap - pos)
        self._buf[pos : pos + first] = mono[:first]
        rem = n - first
        if rem > 0:
            self._buf[:rem] = mono[first:]
        self._write_idx = w + n

    def _read_raw(self, r: int, n: int) -> np.ndarray:
        cap = self._cap
        pos = r % cap
        first = min(n, cap - pos)
        if first == n:
            return self._buf[pos : pos + n].copy()
        out = np.empty(n, dtype=np.float32)
        out[:first] = self._buf[pos : pos + first]
        out[first:] = self._buf[: n - first]
        return out

    def pop(self, frames: int) -> np.ndarray:
        if frames <= 0:
            return np.zeros(0, dtype=np.float32)
        w = self._write_idx
        r = self._read_idx
        avail = w - r

        if not self._primed:
            if avail < self._target_fill:
                return np.zeros(frames, dtype=np.float32)
            self._primed = True
            r = w - self._target_fill
            self._read_idx = r
            avail = self._target_fill
            self._avg_avail = float(self._target_fill)

        self._avg_avail = 0.99 * self._avg_avail + 0.01 * float(avail)

        # Overflow guard for extreme clock drift or scheduling stalls
        max_buffered = min(self._cap, max(self._target_fill * 3, 1024))
        if avail > max_buffered:
            self.overflows += 1
            r = w - self._target_fill
            avail = self._target_fill
            self._avg_avail = float(self._target_fill)

        # Underflow guard: fade out any remaining samples to avoid clicks and re-prime
        if avail < frames:
            self.underflows += 1
            out = np.zeros(frames, dtype=np.float32)
            if avail > 0:
                tail = self._read_raw(r, avail)
                out[:avail] = tail * np.linspace(1.0, 0.0, avail, dtype=np.float32)
            self._read_idx = w
            # Refill the cushion after ANY starvation, not just an empty read.
            self._primed = False
            return out

        # Click-free EMA drift servo: add/drop at most 1 sample per block outside deadband
        err = self._avg_avail - self._target_fill
        deadband = max(frames, 48)
        consume = frames
        if err > deadband and avail >= frames + 1:
            consume = frames + 1
        elif err < -deadband and frames > 2:
            consume = frames - 1

        raw = self._read_raw(r, consume)
        self._read_idx = r + consume
        if consume == frames:
            return raw
        key = (consume, frames)
        grids = self._interp_cache.get(key)
        if grids is None:
            grids = (
                np.linspace(0.0, 1.0, consume, dtype=np.float32),
                np.linspace(0.0, 1.0, frames, dtype=np.float32),
            )
            self._interp_cache[key] = grids
        return np.interp(grids[1], grids[0], raw).astype(np.float32)


class NativeAudioEngine:
    """Unified low-latency song playback + microphone monitor engine via PortAudio/sounddevice."""

    def __init__(
        self,
        *,
        music_dir: Path,
        sync_state: PlaybackSyncState,
        payload_builder: PayloadBuilder | None = None,
        sd_module: Any | None = _UNSET,
        use_subprocess: bool = False,
    ) -> None:
        self.music_dir = Path(music_dir)
        self.sync_state = sync_state
        self._payload_builder = payload_builder
        self._use_subprocess = bool(use_subprocess) and (sd_module is _UNSET)
        self._sd: Any | None = None if self._use_subprocess else (_try_import_sounddevice() if sd_module is _UNSET else sd_module)

        # Subprocess IPC state (used when use_subprocess=True)
        self._proc: subprocess.Popen[bytes] | None = None
        self._ipc_listener: Listener | None = None
        self._ipc_conn: Any | None = None
        self._ipc_send_lock = threading.Lock()
        self._ipc_recv_thread: threading.Thread | None = None
        self._ipc_pending: dict[str, tuple[threading.Event, list[Any]]] = {}
        self._ipc_pending_lock = threading.Lock()
        self._ipc_active: bool = False
        self._last_worker_health: dict[str, Any] = {
            "inXruns": 0,
            "outXruns": 0,
            "bridgeUnderflows": 0,
            "bridgeOverflows": 0,
            "micPeak": 0.0,
        }
        self._last_worker_position: float | None = None
        self._last_worker_devices: dict[str, Any] | None = None

        self._stream_lock = threading.Lock()
        self._stream: Any | None = None
        self._input_stream: Any | None = None
        self._closed = threading.Event()
        self._load_event = threading.Event()

        # Active stream metadata
        self._hostapi_index: int | None = None
        self._hostapi_name: str = "Browser"
        self._sample_rate: int = 48000
        self._blocksize: int = 128
        self._out_channels: int = 2
        self._has_input: bool = False
        self._exclusive_active: bool = False
        self._latency_ms: float | None = None
        self._backend_label: str = "Browser"
        self._last_error: str | None = None

        # Desired state mirrored from PlaybackSyncState (atomic primitive attrs for lock-free callback)
        self._desired_song_version: int = 0
        self._desired_seek_version: int = -1
        self._desired_song_id: str | None = None
        self._desired_seek_seconds: float = 0.0
        self._playing: bool = False
        self._target_inst_vol: float = 1.0
        self._target_voc_vol: float = 1.0
        self._target_mic_vol: float = 1.5
        self._target_mic_reverb: float = 0.0
        self._target_mic_echo: float = 0.0
        self._target_mic_autotune: float = 0.0
        self._target_mic_hpf: float = 0.0
        self._target_mic_compressor: float = 0.0
        self._target_mic_deesser: float = 0.0
        self._target_mic_gate: float = 0.0
        self._target_mic_doubler: float = 0.0
        self._target_mic_harmony: float = 0.0
        self._target_mic_radio: bool = False
        self._target_mic_voice_fx: str = "none"
        self._mic_enabled: bool = False
        self._input_device: int | None = None
        self._output_device: int | None = None
        self._prefer_exclusive: bool = False
        self._wasapi_buffer_level: int = 0
        self._wasapi_force_shared: bool = False
        self._health_next_check: float = 0.0
        self._health_counts: tuple[int, ...] | None = None
        self._health_bad_windows: int = 0
        self._health_recovery_exhausted: bool = False

        # Real-time DSP state (mutated only in callback except atomic _track / _pending_seek_frame)
        self._track: _LoadedTrack | None = None
        self._playhead: int = 0
        self._pending_seek_frame: int | None = None
        self._cur_inst_gain: float = 1.0
        self._cur_voc_gain: float = 1.0
        self._cur_mic_gain: float = 0.0
        self._ended_song_version: int = -1
        self._last_reported_ended_version: int = -1
        self._loaded_song_version: int = -1
        self._loaded_sample_rate: int = 0

        # Pre-allocated circular buffers for lock-free mic pitch telemetry and split WASAPI monitoring
        self._mic_ring = np.zeros(_MIC_RING_SIZE, dtype=np.float32)
        self._mic_ring_pos: int = 0
        self._bridge_ring = _MicBridgeRing(capacity=_BRIDGE_RING_SIZE)
        self._mic_hp_zi = np.zeros(1, dtype=np.float32)
        self._vocal_fx = VocalEffectsProcessor(sample_rate=self._sample_rate)
        self._in_xruns: int = 0
        self._out_xruns: int = 0
        self._mic_peak: float = 0.0

        self._loader_thread: threading.Thread | None = None
        self._telemetry_thread: threading.Thread | None = None
        self._started: bool = False

    def get_health(self) -> dict[str, Any]:
        if self._ipc_active:
            return dict(self._last_worker_health)
        return {
            "inXruns": self._in_xruns,
            "outXruns": self._out_xruns,
            "bridgeUnderflows": self._bridge_ring.underflows,
            "bridgeOverflows": self._bridge_ring.overflows,
            "micPeak": round(float(self._mic_peak), 5),
        }

    def set_payload_builder(self, payload_builder: PayloadBuilder) -> None:
        self._payload_builder = payload_builder

    # ------------------------------------------------------------------
    # Device discovery
    # ------------------------------------------------------------------

    def list_devices(self) -> dict[str, Any]:
        if self._ipc_active:
            resp = self._ipc_request({"type": "list_devices"}, timeout=3.0)
            if isinstance(resp, dict):
                self._last_worker_devices = resp
                return resp
            if self._last_worker_devices is not None:
                return self._last_worker_devices
        plat = sys.platform
        if self._sd is None:
            return {
                "hostApi": "Browser",
                "platform": plat,
                "exclusiveSupported": False,
                "inputs": [],
                "outputs": [],
            }

        api_idx, api_info = select_preferred_host_api(self._sd, platform=plat)
        if api_idx is None or api_info is None:
            return {
                "hostApi": "Unavailable",
                "platform": plat,
                "exclusiveSupported": False,
                "inputs": [],
                "outputs": [],
            }

        api_name = str(api_info.get("name", ""))
        default_in = int(api_info.get("default_input_device", -1))
        default_out = int(api_info.get("default_output_device", -1))

        inputs: list[dict[str, Any]] = []
        outputs: list[dict[str, Any]] = []
        try:
            devices = _device_list(self._sd)
        except Exception:
            devices = []

        for idx, dev in enumerate(devices):
            if int(dev.get("hostapi", -1)) != api_idx:
                continue
            name = str(dev.get("name", f"Device {idx}"))
            sr = float(dev.get("default_samplerate", 48000.0))
            in_ch = int(dev.get("max_input_channels", 0))
            out_ch = int(dev.get("max_output_channels", 0))
            if in_ch > 0:
                inputs.append({
                    "id": idx,
                    "name": name,
                    "channels": in_ch,
                    "defaultSamplerate": sr,
                    "isDefault": idx == default_in,
                })
            if out_ch > 0:
                outputs.append({
                    "id": idx,
                    "name": name,
                    "channels": out_ch,
                    "defaultSamplerate": sr,
                    "isDefault": idx == default_out,
                })

        if plat.startswith("linux") and api_name == "ALSA":
            inputs.sort(key=lambda d: (_is_linux_preferred_device(d["name"]), d["id"]))
            outputs.sort(key=lambda d: (_is_linux_preferred_device(d["name"]), d["id"]))
            if inputs and not any(d["isDefault"] for d in inputs):
                inputs[0]["isDefault"] = True
            if outputs and not any(d["isDefault"] for d in outputs):
                outputs[0]["isDefault"] = True

        return {
            "hostApi": api_name,
            "platform": plat,
            "exclusiveSupported": plat == "win32" and api_name == "Windows WASAPI",
            "inputs": inputs,
            "outputs": outputs,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Subprocess IPC proxy helpers
    # ------------------------------------------------------------------

    def _ipc_send(self, msg: dict[str, Any]) -> bool:
        conn = self._ipc_conn
        if conn is None:
            return False
        try:
            with self._ipc_send_lock:
                conn.send(msg)
            return True
        except (EOFError, OSError, BrokenPipeError):
            return False

    def _ipc_request(self, msg: dict[str, Any], timeout: float = 4.0) -> Any | None:
        req_id = uuid.uuid4().hex
        evt = threading.Event()
        slot: list[Any] = []
        with self._ipc_pending_lock:
            self._ipc_pending[req_id] = (evt, slot)
        payload = dict(msg)
        payload["req_id"] = req_id
        if not self._ipc_send(payload):
            with self._ipc_pending_lock:
                self._ipc_pending.pop(req_id, None)
            return None
        evt.wait(timeout=timeout)
        with self._ipc_pending_lock:
            self._ipc_pending.pop(req_id, None)
        return slot[0] if slot else None

    def _start_subprocess(self) -> bool:
        worker_script = Path(__file__).resolve().parent / "audio_worker.py"
        if not worker_script.exists():
            return False
        authkey = os.urandom(16)
        listener: Listener | None = None
        proc: subprocess.Popen[bytes] | None = None
        try:
            listener = Listener(("127.0.0.1", 0), authkey=authkey)
            port = listener.address[1]
            # NumPy/SciPy imports can take several seconds on Windows. Keep a
            # bound without needlessly falling back to the GIL-contended parent.
            listener._listener._socket.settimeout(15.0)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(worker_script),
                    str(port),
                    authkey.hex(),
                    str(self.music_dir),
                ],
                stdin=subprocess.DEVNULL,
                close_fds=True,
            )
            conn = listener.accept()
            self._ipc_listener = listener
            self._proc = proc
            self._ipc_conn = conn
            self._ipc_active = True
            self._ipc_recv_thread = threading.Thread(target=self._ipc_recv_loop, daemon=True)
            self._ipc_recv_thread.start()

            # Send initial state snapshot so worker opens the right devices/settings
            snapshot = self.sync_state.get_snapshot()
            self._ipc_send({"type": "state", "snapshot": snapshot})
            self._ipc_send({
                "type": "start",
                "snapshot": snapshot,
            })
            return True
        except Exception:
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            if listener is not None:
                try:
                    listener.close()
                except Exception:
                    pass
            self._ipc_active = False
            self._ipc_conn = None
            self._ipc_listener = None
            self._proc = None
            return False

    def _ipc_recv_loop(self) -> None:
        conn = self._ipc_conn
        while not self._closed.is_set() and conn is not None:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            if not isinstance(msg, dict):
                continue
            mtype = msg.get("type")
            req_id = msg.get("req_id")
            if req_id is not None:
                with self._ipc_pending_lock:
                    entry = self._ipc_pending.get(str(req_id))
                if entry is not None:
                    evt, slot = entry
                    slot.append(msg.get("data"))
                    evt.set()
                continue

            if mtype == "status":
                st = msg.get("status") or {}
                self._has_input = bool(st.get("hasInput", False))
                self._sample_rate = int(st.get("sampleRate", self._sample_rate))
                self.sync_state.set_audio_engine_status(
                    mode=st.get("mode", "browser"),
                    backend=st.get("backend", "Browser"),
                    latency_ms=st.get("latencyMs"),
                    exclusive_active=bool(st.get("exclusiveActive", False)),
                    has_input=bool(st.get("hasInput", False)),
                    error=st.get("error"),
                )
            elif mtype == "time":
                pos = float(msg.get("position", 0.0))
                self._last_worker_position = pos
                self.sync_state.report_audio_time(
                    position=pos,
                    duration=msg.get("duration"),
                    is_playing=msg.get("isPlaying"),
                )
            elif mtype == "ended":
                self.sync_state.song_ended(payload_builder=self._payload_builder)
            elif mtype == "mic_window":
                raw = msg.get("samples")
                sr = int(msg.get("sample_rate", self._sample_rate))
                peak = float(msg.get("peak", 0.0))
                health = msg.get("health")
                if isinstance(health, dict):
                    self._last_worker_health = health
                if raw:
                    window = np.frombuffer(raw, dtype=np.float32)
                    rms, freq, note = detect_pitch_hz(window, sr)
                    self.sync_state.broadcast_mic_telemetry(
                        rms=rms,
                        frequency_hz=freq,
                        note=note,
                        peak=peak,
                        health=self._last_worker_health,
                    )

        self._ipc_active = False

    def _stop_subprocess(self) -> None:
        if self._ipc_conn is not None:
            try:
                self._ipc_send({"type": "shutdown"})
            except Exception:
                pass
            try:
                self._ipc_conn.close()
            except Exception:
                pass
            self._ipc_conn = None
        if self._ipc_recv_thread is not None:
            self._ipc_recv_thread.join(timeout=1.5)
            self._ipc_recv_thread = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
            self._proc = None
        if self._ipc_listener is not None:
            try:
                self._ipc_listener.close()
            except Exception:
                pass
            self._ipc_listener = None
        self._ipc_active = False

    def start(self) -> bool:
        if self._started:
            return self._ipc_active or self._stream is not None
        self._started = True
        self._closed.clear()

        if self._use_subprocess:
            if self._start_subprocess():
                return True
            # Graceful fallback to in-process if subprocess could not start
            self._sd = _try_import_sounddevice()

        snapshot = self.sync_state.get_snapshot()
        self._prefer_exclusive = bool(snapshot.get("micExclusive", False))
        self._input_device = snapshot.get("micInputDevice")
        self._output_device = snapshot.get("micOutputDevice")
        self._mic_enabled = bool(snapshot.get("micEnabled", False))
        self._target_mic_vol = float(snapshot.get("micVolume", 1.5))
        self._target_mic_reverb = float(snapshot.get("micReverb", 0.0))
        self._target_mic_echo = float(snapshot.get("micEcho", 0.0))
        self._target_mic_autotune = float(snapshot.get("micAutotune", 0.0))
        self._target_mic_hpf = float(snapshot.get("micHpf", 0.0))
        self._target_mic_compressor = float(snapshot.get("micCompressor", 0.0))
        self._target_mic_deesser = float(snapshot.get("micDeesser", 0.0))
        self._target_mic_gate = float(snapshot.get("micGate", 0.0))
        self._target_mic_doubler = float(snapshot.get("micDoubler", 0.0))
        self._target_mic_harmony = float(snapshot.get("micHarmony", 0.0))
        self._target_mic_radio = bool(snapshot.get("micRadio", False))
        self._target_mic_voice_fx = str(snapshot.get("micVoiceFx", "none"))
        self._target_inst_vol = float(snapshot.get("instrumentalVolume", 1.0))
        self._target_voc_vol = float(snapshot.get("vocalsVolume", 1.0))
        self.on_state_change(snapshot)

        if self._sd is None:
            self.sync_state.set_audio_engine_status(
                mode="browser",
                backend="Browser",
                latency_ms=None,
                exclusive_active=False,
                has_input=False,
                error="sounddevice/PortAudio not available; using browser audio.",
            )
            return False

        opened = self._open_stream_locked()
        self._publish_status()
        if not opened:
            return False

        self._loader_thread = threading.Thread(target=self._loader_loop, daemon=True)
        self._loader_thread.start()
        self._telemetry_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
        self._telemetry_thread.start()
        if self._desired_song_id:
            self._load_event.set()
        return True

    def close(self) -> None:
        self._closed.set()
        self._load_event.set()
        if self._ipc_conn is not None or self._proc is not None:
            self._stop_subprocess()
        with self._stream_lock:
            self._close_stream_locked()
        if self._loader_thread is not None:
            self._loader_thread.join(timeout=1.5)
            self._loader_thread = None
        if self._telemetry_thread is not None:
            self._telemetry_thread.join(timeout=1.5)
            self._telemetry_thread = None
        self._started = False

    def get_position(self) -> float | None:
        if self._ipc_active:
            pos = self._ipc_request({"type": "get_position"}, timeout=0.5)
            if isinstance(pos, (int, float)):
                return float(pos)
            return self._last_worker_position
        track = self._track
        if track is None or self._sample_rate <= 0:
            return None
        return max(0.0, min(track.duration, self._playhead / float(self._sample_rate)))

    def _publish_status(self) -> None:
        if self._stream is not None:
            self.sync_state.set_audio_engine_status(
                mode="native",
                backend=self._backend_label,
                latency_ms=self._latency_ms,
                exclusive_active=self._exclusive_active,
                has_input=self._has_input,
                error=self._last_error,
            )
        else:
            self.sync_state.set_audio_engine_status(
                mode="browser",
                backend="Browser",
                latency_ms=None,
                exclusive_active=False,
                has_input=False,
                error=self._last_error or "Could not open native audio device.",
            )

    def _close_stream_locked(self) -> None:
        in_stream = self._input_stream
        self._input_stream = None
        if in_stream is not None:
            try:
                in_stream.stop()
            except Exception:
                pass
            try:
                in_stream.close()
            except Exception:
                pass
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        self._bridge_ring.reset()
        self._mic_hp_zi = np.zeros(1, dtype=np.float32)
        self._vocal_fx.reset()
        self._in_xruns = 0
        self._out_xruns = 0
        self._has_input = False

    def _resolve_device_id(
        self,
        requested: int | None,
        api_idx: int,
        api_info: dict[str, Any],
        devices: list[dict[str, Any]],
        *,
        is_input: bool,
        plat: str,
    ) -> int | None:
        ch_key = "max_input_channels" if is_input else "max_output_channels"
        default_key = "default_input_device" if is_input else "default_output_device"
        api_name = str(api_info.get("name", ""))

        if requested is not None and 0 <= requested < len(devices):
            dev = devices[requested]
            if int(dev.get(ch_key, 0)) > 0:
                return requested

        candidates = [
            idx
            for idx, dev in enumerate(devices)
            if int(dev.get("hostapi", -1)) == api_idx and int(dev.get(ch_key, 0)) > 0
        ]
        if not candidates:
            return None

        if plat.startswith("linux") and api_name == "ALSA":
            candidates.sort(key=lambda idx: (_is_linux_preferred_device(str(devices[idx].get("name", ""))), idx))
            return candidates[0]

        default_id = int(api_info.get(default_key, -1))
        if default_id in candidates:
            return default_id
        return candidates[0]

    def _build_wasapi_settings(self, *, exclusive: bool, auto_convert: bool = False) -> Any | None:
        wasapi_cls = getattr(self._sd, "WasapiSettings", None)
        if wasapi_cls is None:
            return None
        try:
            if exclusive:
                return wasapi_cls(exclusive=True)
            return wasapi_cls(exclusive=False, auto_convert=auto_convert)
        except TypeError:
            try:
                return wasapi_cls(exclusive=exclusive)
            except Exception:
                return None

    def _record_opened_stream(
        self,
        stream: Any,
        *,
        api_idx: int,
        api_name: str,
        samplerate: int,
        blocksize: int,
        out_channels: int,
        has_input: bool,
        exclusive_active: bool,
        error_note: str | None,
    ) -> None:
        self._stream = stream
        self._hostapi_index = api_idx
        self._hostapi_name = api_name
        self._sample_rate = samplerate
        self._vocal_fx.set_sample_rate(samplerate)
        self._blocksize = blocksize
        self._out_channels = out_channels
        self._has_input = has_input
        self._exclusive_active = exclusive_active
        self._backend_label = _hostapi_short_label(api_name, exclusive=exclusive_active)
        self._last_error = error_note
        self._health_next_check = time.monotonic() + _HEALTH_STARTUP_GRACE
        self._health_counts = None
        self._health_bad_windows = 0
        self._health_recovery_exhausted = False
        if api_name == "Windows WASAPI" and not exclusive_active:
            self._wasapi_buffer_level = _WASAPI_SHARED_BLOCKS.index(blocksize)

        raw_lat = getattr(stream, "latency", None)
        if isinstance(raw_lat, (tuple, list)) and len(raw_lat) >= 2:
            self._latency_ms = round((float(raw_lat[0]) + float(raw_lat[1])) * 1000.0, 1)
        elif isinstance(raw_lat, (int, float)):
            self._latency_ms = round(float(raw_lat) * 1000.0, 1)
        else:
            self._latency_ms = round((blocksize * (2 if has_input else 1) / float(samplerate)) * 1000.0, 1)

    def _open_stream_locked(self, *, preferred_rate: int | None = None) -> bool:
        self._close_stream_locked()
        sd = self._sd
        if sd is None:
            self._last_error = "sounddevice is not installed."
            return False

        plat = sys.platform
        api_idx, api_info = select_preferred_host_api(sd, platform=plat)
        if api_idx is None or api_info is None:
            self._last_error = "No usable audio host API found."
            return False

        api_name = str(api_info.get("name", ""))
        try:
            devices = _device_list(sd)
        except Exception as exc:
            self._last_error = f"Failed to query audio devices: {exc}"
            return False

        out_dev = self._resolve_device_id(
            self._output_device, api_idx, api_info, devices, is_input=False, plat=plat
        )
        if out_dev is None:
            self._last_error = f"No output audio device found on {api_name}."
            return False

        in_dev = self._resolve_device_id(
            self._input_device, api_idx, api_info, devices, is_input=True, plat=plat
        )

        out_info = devices[out_dev]
        out_sr = int(round(float(out_info.get("default_samplerate", 48000.0))))
        out_ch = max(1, min(2, int(out_info.get("max_output_channels", 2))))

        in_max_ch = int(devices[in_dev].get("max_input_channels", 0)) if in_dev is not None else 0
        in_ch_options = [1, 2] if in_max_ch >= 2 else ([1] if in_max_ch == 1 else [])

        def _unique_rates(rates: list[int]) -> list[int]:
            seen: set[int] = set()
            result: list[int] = []
            for r in rates:
                if r > 0 and r not in seen:
                    seen.add(r)
                    result.append(r)
            return result

        attempts: list[tuple[str, bool, bool, int, int, int | None, Any]] = []
        # tuple: (kind, exclusive, auto_convert, samplerate, blocksize, in_ch, extra)
        is_wasapi = plat == "win32" and api_name == "Windows WASAPI"
        fallback_note: str | None = None

        if is_wasapi:
            wasapi_rates = _unique_rates([preferred_rate or out_sr, out_sr, 48000, 44100])
            try_exclusive = self._prefer_exclusive and not self._wasapi_force_shared
            shared_blocks = _WASAPI_SHARED_BLOCKS[self._wasapi_buffer_level:]
            if try_exclusive and in_dev is not None and in_ch_options:
                extra_excl = self._build_wasapi_settings(exclusive=True)
                for sr in wasapi_rates:
                    for bs in (128, 64):
                        for in_ch in in_ch_options:
                            attempts.append(("split", True, False, sr, bs, in_ch, extra_excl))
            if in_dev is not None and in_ch_options:
                extra_shared = self._build_wasapi_settings(exclusive=False, auto_convert=True)
                for sr in wasapi_rates:
                    for bs in shared_blocks:
                        for in_ch in in_ch_options:
                            attempts.append(("split", False, True, sr, bs, in_ch, extra_shared))
            if try_exclusive:
                extra_excl = self._build_wasapi_settings(exclusive=True)
                for sr in wasapi_rates:
                    attempts.append(("output", True, False, sr, 128, None, extra_excl))
            extra_shared = self._build_wasapi_settings(exclusive=False, auto_convert=True)
            for sr in wasapi_rates:
                for bs in shared_blocks:
                    attempts.append(("output", False, True, sr, bs, None, extra_shared))
        else:
            rates = _unique_rates([48000, out_sr, 44100])
            if in_dev is not None and in_ch_options:
                for sr in rates:
                    for bs in (128, 256):
                        attempts.append(("duplex", False, False, sr, bs, in_ch_options[0], None))
            for sr in rates:
                attempts.append(("output", False, False, sr, 128, None, None))

        errors: list[str] = []
        for kind, exclusive, _auto_conv, sr, bs, in_ch, extra in attempts:
            try:
                if kind == "split" and in_dev is not None and in_ch is not None:
                    # Shared-mode devices often deliver input in batches larger than
                    # a callback block. Leave room for both batching and scheduling jitter.
                    target_fill = max(bs * 4, 448) if exclusive else max(bs * 3, int(sr * 0.02))
                    target_fill = min(target_fill, _BRIDGE_RING_SIZE // 2)
                    self._bridge_ring.reset(target_fill=target_fill)
                    self._mic_hp_zi = np.zeros(1, dtype=np.float32)
                    self._in_xruns = 0
                    self._out_xruns = 0
                    latency = "low" if exclusive else max(0.02, bs * 2 / float(sr))
                    in_kwargs: dict[str, Any] = {
                        "samplerate": sr,
                        "blocksize": bs,
                        "device": in_dev,
                        "channels": in_ch,
                        "dtype": "float32",
                        "latency": latency,
                        "callback": self._input_only_callback,
                    }
                    out_kwargs: dict[str, Any] = {
                        "samplerate": sr,
                        "blocksize": bs,
                        "device": out_dev,
                        "channels": out_ch,
                        "dtype": "float32",
                        "latency": latency,
                        "callback": self._split_output_callback,
                    }
                    if extra is not None:
                        in_kwargs["extra_settings"] = extra
                        out_kwargs["extra_settings"] = extra
                    in_stream = None
                    out_stream = None
                    try:
                        in_stream = sd.InputStream(**in_kwargs)
                        out_stream = sd.OutputStream(**out_kwargs)
                        in_stream.start()
                        out_stream.start()
                    except Exception:
                        for s_obj in (in_stream, out_stream):
                            if s_obj is not None:
                                try:
                                    s_obj.stop()
                                except Exception:
                                    pass
                                try:
                                    s_obj.close()
                                except Exception:
                                    pass
                        raise

                    if is_wasapi and try_exclusive and not exclusive:
                        fallback_note = "Exclusive mode unavailable; fell back to WASAPI Shared."
                    self._input_stream = in_stream
                    self._record_opened_stream(
                        out_stream,
                        api_idx=api_idx,
                        api_name=api_name,
                        samplerate=sr,
                        blocksize=bs,
                        out_channels=out_ch,
                        has_input=True,
                        exclusive_active=exclusive,
                        error_note=fallback_note,
                    )
                    in_lat = getattr(in_stream, "latency", None)
                    out_lat = getattr(out_stream, "latency", None)
                    if isinstance(in_lat, (int, float)) and isinstance(out_lat, (int, float)):
                        cushion_sec = target_fill / float(sr)
                        self._latency_ms = round((float(in_lat) + float(out_lat) + cushion_sec) * 1000.0, 1)
                    return True
                elif kind == "duplex" and in_dev is not None and in_ch is not None:
                    kwargs: dict[str, Any] = {
                        "samplerate": sr,
                        "blocksize": bs,
                        "device": (in_dev, out_dev),
                        "channels": (in_ch, out_ch),
                        "dtype": "float32",
                        "latency": "low",
                        "callback": self._duplex_callback,
                    }
                    if extra is not None:
                        kwargs["extra_settings"] = extra
                    stream = sd.Stream(**kwargs)
                    stream.start()
                    if is_wasapi and self._prefer_exclusive and not exclusive:
                        fallback_note = "Exclusive mode unavailable; fell back to WASAPI Shared."
                    self._record_opened_stream(
                        stream,
                        api_idx=api_idx,
                        api_name=api_name,
                        samplerate=sr,
                        blocksize=bs,
                        out_channels=out_ch,
                        has_input=True,
                        exclusive_active=exclusive,
                        error_note=fallback_note,
                    )
                    return True
                else:
                    latency = max(0.02, bs * 2 / float(sr)) if is_wasapi and not exclusive else "low"
                    kwargs = {
                        "samplerate": sr,
                        "blocksize": bs,
                        "device": out_dev,
                        "channels": out_ch,
                        "dtype": "float32",
                        "latency": latency,
                        "callback": self._output_callback,
                    }
                    if extra is not None:
                        kwargs["extra_settings"] = extra
                    stream = sd.OutputStream(**kwargs)
                    stream.start()
                    note = "No microphone input opened; using output-only native playback."
                    if is_wasapi and self._prefer_exclusive and not exclusive:
                        note = "Exclusive duplex unavailable; using WASAPI Shared output-only."
                    self._record_opened_stream(
                        stream,
                        api_idx=api_idx,
                        api_name=api_name,
                        samplerate=sr,
                        blocksize=bs,
                        out_channels=out_ch,
                        has_input=False,
                        exclusive_active=exclusive,
                        error_note=note,
                    )
                    return True
            except Exception as exc:
                errors.append(f"{kind}/{sr}/{bs}/excl={exclusive}: {exc}")
                continue

        self._last_error = errors[0] if errors else "Failed to open audio stream."
        return False

    def _reset_buffer_recovery_locked(self) -> None:
        """An explicit device/mode change allows trying the requested mode again."""
        self._wasapi_buffer_level = 0
        self._wasapi_force_shared = False

    def _reopen_stream_locked(self, *, preserve_rate: bool = False) -> bool:
        previous_rate = self._sample_rate
        position = self.get_position()
        if self._pending_seek_frame is not None:
            position = self._pending_seek_frame / float(previous_rate)
        if position is None:
            position = self._desired_seek_seconds
        opened = self._open_stream_locked(preferred_rate=previous_rate if preserve_rate else None)
        if opened and self._desired_song_id and self._sample_rate != previous_rate:
            # Never play old-rate samples through the new stream while stems reload.
            self._track = None
            self._pending_seek_frame = None
            self._desired_seek_seconds = position
            self._loaded_sample_rate = 0
            self._load_event.set()
        return opened

    def _check_stream_health(self, now: float) -> bool:
        """Recover sustained WASAPI dropouts off the audio thread; return status changed.

        Ignore startup transients and isolated glitches. Escalation is one-way until
        an explicit reconfiguration, so a struggling device cannot cause a restart loop.
        Called by both the in-process and subprocess telemetry loops.
        """
        if now < self._health_next_check:
            return False
        with self._stream_lock:
            if (
                self._closed.is_set() or self._stream is None
                or self._hostapi_name != "Windows WASAPI"
                or self._health_recovery_exhausted or now < self._health_next_check
            ):
                return False
            self._health_next_check = now + _HEALTH_CHECK_INTERVAL
            counts = (self._in_xruns, self._out_xruns,
                      self._bridge_ring.underflows, self._bridge_ring.overflows)
            previous = self._health_counts
            self._health_counts = counts
            if previous is None:
                return False
            dropouts = sum(max(0, current - old) for current, old in zip(counts, previous))
            if dropouts < _HEALTH_DROPOUT_THRESHOLD:
                self._health_bad_windows = 0
                return False
            self._health_bad_windows += 1
            if self._health_bad_windows < _HEALTH_BAD_WINDOWS:
                return False

            if self._exclusive_active:
                self._wasapi_force_shared = True
            elif self._wasapi_buffer_level < len(_WASAPI_SHARED_BLOCKS) - 1:
                self._wasapi_buffer_level += 1
                self._wasapi_force_shared = True
            else:
                self._health_recovery_exhausted = True
                self._last_error = (
                    "Audio dropouts persist at the safest buffer setting. "
                    "Try another input/output device or close other audio-heavy applications."
                )
                return True

            if self._reopen_stream_locked(preserve_rate=True):
                stream_note = self._last_error
                self._last_error = (
                    "Audio dropouts detected; switched to WASAPI Shared with "
                    f"{self._blocksize}-sample buffers (increased latency for stability)."
                )
                if stream_note:
                    self._last_error += f" {stream_note}"
            else:
                self._last_error = f"Audio dropout recovery failed: {self._last_error}"
            return True

    def reconfigure(
        self,
        *,
        input_device: Any = _UNSET,
        output_device: Any = _UNSET,
        exclusive: bool | None = None,
    ) -> dict[str, Any]:
        """Reopen the native audio stream with updated device/exclusive settings."""
        if self._ipc_active:
            payload: dict[str, Any] = {"type": "reconfigure"}
            if input_device is not _UNSET:
                payload["input_device"] = None if input_device is None else int(input_device)
            if output_device is not _UNSET:
                payload["output_device"] = None if output_device is None else int(output_device)
            if exclusive is not None:
                payload["exclusive"] = bool(exclusive)
            resp = self._ipc_request(payload, timeout=6.0)
            if isinstance(resp, dict):
                self._has_input = bool(resp.get("hasInput", False))
                self._sample_rate = int(resp.get("sampleRate", self._sample_rate))
                self.sync_state.set_audio_engine_status(
                    mode=resp.get("mode", "browser"),
                    backend=resp.get("backend", "Browser"),
                    latency_ms=resp.get("latencyMs"),
                    exclusive_active=bool(resp.get("exclusiveActive", False)),
                    has_input=bool(resp.get("hasInput", False)),
                    error=resp.get("error"),
                )
            return self.sync_state.get_snapshot()

        with self._stream_lock:
            if input_device is not _UNSET:
                self._input_device = None if input_device is None else int(input_device)
            if output_device is not _UNSET:
                self._output_device = None if output_device is None else int(output_device)
            if exclusive is not None:
                self._prefer_exclusive = bool(exclusive)
            self._reset_buffer_recovery_locked()
            if self._sd is None:
                self._publish_status()
                return self.sync_state.get_snapshot()
            opened = self._reopen_stream_locked()
            self._publish_status()

        if opened:
            if self._loader_thread is None:
                self._closed.clear()
                self._loader_thread = threading.Thread(target=self._loader_loop, daemon=True)
                self._loader_thread.start()
            if self._telemetry_thread is None:
                self._telemetry_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
                self._telemetry_thread.start()

        return self.sync_state.get_snapshot()

    # ------------------------------------------------------------------
    # State listener (non-blocking)
    # ------------------------------------------------------------------

    def on_state_change(self, snapshot: dict[str, Any]) -> None:
        """Mirror PlaybackSyncState snapshots into lock-free target attributes or forward to worker."""
        if self._ipc_active:
            self._ipc_send({"type": "state", "snapshot": snapshot})
            return
        self._target_inst_vol = float(snapshot.get("instrumentalVolume", 1.0))
        self._target_voc_vol = float(snapshot.get("vocalsVolume", 1.0))
        self._target_mic_vol = float(snapshot.get("micVolume", 1.5))
        self._target_mic_reverb = float(snapshot.get("micReverb", 0.0))
        self._target_mic_echo = float(snapshot.get("micEcho", 0.0))
        self._target_mic_autotune = float(snapshot.get("micAutotune", 0.0))
        self._target_mic_hpf = float(snapshot.get("micHpf", 0.0))
        self._target_mic_compressor = float(snapshot.get("micCompressor", 0.0))
        self._target_mic_deesser = float(snapshot.get("micDeesser", 0.0))
        self._target_mic_gate = float(snapshot.get("micGate", 0.0))
        self._target_mic_doubler = float(snapshot.get("micDoubler", 0.0))
        self._target_mic_harmony = float(snapshot.get("micHarmony", 0.0))
        self._target_mic_radio = bool(snapshot.get("micRadio", False))
        self._target_mic_voice_fx = str(snapshot.get("micVoiceFx", "none"))
        self._mic_enabled = bool(snapshot.get("micEnabled", False))

        song_id = snapshot.get("songId")
        song_version = int(snapshot.get("songVersion", 0))
        seek_version = int(snapshot.get("seekVersion", 0))
        status = str(snapshot.get("status", "idle"))
        position = max(0.0, float(snapshot.get("position", 0.0)))

        self._playing = status == "playing" and song_id is not None

        if song_version != self._desired_song_version or song_id != self._desired_song_id:
            self._desired_song_version = song_version
            self._desired_song_id = None if song_id is None else str(song_id)
            self._desired_seek_seconds = position
            self._desired_seek_version = seek_version
            if song_id is None:
                self._track = None
                self._playhead = 0
                self._pending_seek_frame = 0
            else:
                self._load_event.set()
            return

        if seek_version != self._desired_seek_version:
            self._desired_seek_version = seek_version
            self._desired_seek_seconds = position
            self._ended_song_version = -1
            self._last_reported_ended_version = -1
            track = self._track
            if track is not None and track.song_version == song_version:
                target_frame = max(0, min(track.length, int(position * track.sample_rate)))
                self._pending_seek_frame = target_frame

    # ------------------------------------------------------------------
    # Real-time audio callback (lock-free, no I/O)
    # ------------------------------------------------------------------

    def _write_telemetry_ring(self, mic_mono: np.ndarray) -> None:
        ring = self._mic_ring
        ring_pos = self._mic_ring_pos
        n_in = len(mic_mono)
        if n_in >= _MIC_RING_SIZE:
            ring[:] = mic_mono[-_MIC_RING_SIZE:]
            self._mic_ring_pos = 0
        else:
            first = min(n_in, _MIC_RING_SIZE - ring_pos)
            ring[ring_pos : ring_pos + first] = mic_mono[:first]
            rem = n_in - first
            if rem > 0:
                ring[:rem] = mic_mono[first:]
            self._mic_ring_pos = (ring_pos + n_in) % _MIC_RING_SIZE

    def filter_mic_dc(self, mic_mono: np.ndarray) -> np.ndarray:
        """Remove sub-38 Hz DC offset/rumble from raw mic input using a 1-pole high-pass filter."""
        if len(mic_mono) == 0:
            return mic_mono
        out, zi = lfilter(_MIC_HP_B, _MIC_HP_A, mic_mono, zi=self._mic_hp_zi)
        self._mic_hp_zi = zi.astype(np.float32, copy=False)
        return out.astype(np.float32, copy=False)

    def _input_only_callback(
        self,
        indata: np.ndarray,
        _frames: int,
        _time_info: Any,
        status: Any,
    ) -> None:
        if status:
            self._in_xruns += 1
        if indata.shape[1] == 1:
            mic_mono = indata[:, 0]
        else:
            mic_mono = (indata[:, 0] + indata[:, 1]) * _SQRT_HALF
        mic_clean = self.filter_mic_dc(mic_mono)
        if len(mic_clean) > 0:
            blk_peak = float(np.max(np.abs(mic_clean)))
            self._mic_peak = blk_peak if blk_peak > self._mic_peak else self._mic_peak * 0.96
        self._write_telemetry_ring(mic_clean)
        self._bridge_ring.push(mic_clean)

    def _split_output_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: Any,
        status: Any,
    ) -> None:
        if status:
            self._out_xruns += 1
        mic_mono = self._bridge_ring.pop(frames)
        self._process_block(mic_mono[:, None], outdata, frames, write_telemetry_ring=False)

    def _duplex_callback(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        _time_info: Any,
        status: Any,
    ) -> None:
        if status:
            self._in_xruns += 1
            self._out_xruns += 1
        self._process_block(indata, outdata, frames)

    def _output_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: Any,
        status: Any,
    ) -> None:
        if status:
            self._out_xruns += 1
        self._process_block(None, outdata, frames)

    def _process_block(
        self,
        indata: np.ndarray | None,
        outdata: np.ndarray,
        frames: int,
        *,
        write_telemetry_ring: bool = True,
    ) -> None:
        pending_seek = self._pending_seek_frame
        if pending_seek is not None:
            self._playhead = pending_seek
            self._pending_seek_frame = None

        out_ch = outdata.shape[1]
        mix = np.zeros((frames, out_ch), dtype=np.float32)

        track = self._track
        playing = self._playing
        desired_sv = self._desired_song_version
        target_inst = self._target_inst_vol
        target_voc = self._target_voc_vol

        if playing and track is not None and track.song_version == desired_sv:
            pos = self._playhead
            avail = min(frames, track.length - pos)
            if avail > 0:
                if abs(self._cur_inst_gain - target_inst) > 1e-4:
                    inst_ramp = np.linspace(self._cur_inst_gain, target_inst, avail, dtype=np.float32)[:, None]
                else:
                    inst_ramp = np.float32(target_inst)
                mix[:avail] += track.instrumental[pos : pos + avail, :out_ch] * inst_ramp
                self._cur_inst_gain = target_inst

                if track.vocals is not None:
                    if abs(self._cur_voc_gain - target_voc) > 1e-4:
                        voc_ramp = np.linspace(self._cur_voc_gain, target_voc, avail, dtype=np.float32)[:, None]
                    else:
                        voc_ramp = np.float32(target_voc)
                    mix[:avail] += track.vocals[pos : pos + avail, :out_ch] * voc_ramp
                    self._cur_voc_gain = target_voc

                self._playhead = pos + avail

            if self._playhead >= track.length:
                self._ended_song_version = track.song_version
        else:
            self._cur_inst_gain = target_inst
            self._cur_voc_gain = target_voc

        if indata is not None:
            if indata.shape[1] == 1:
                mic_mono = indata[:, 0]
            else:
                mic_mono = (indata[:, 0] + indata[:, 1]) * _SQRT_HALF

            if write_telemetry_ring:
                mic_mono = self.filter_mic_dc(mic_mono)
                if len(mic_mono) > 0:
                    blk_peak = float(np.max(np.abs(mic_mono)))
                    self._mic_peak = blk_peak if blk_peak > self._mic_peak else self._mic_peak * 0.96
                self._write_telemetry_ring(mic_mono)

            target_mic = self._target_mic_vol if self._mic_enabled else 0.0
            cur_mic = self._cur_mic_gain
            if cur_mic > 1e-5 or target_mic > 1e-5:
                mic_fx = self._vocal_fx.process(
                    mic_mono,
                    reverb=self._target_mic_reverb,
                    echo=self._target_mic_echo,
                    autotune=self._target_mic_autotune,
                    hpf=self._target_mic_hpf,
                    compressor=self._target_mic_compressor,
                    deesser=self._target_mic_deesser,
                    gate=self._target_mic_gate,
                    doubler=self._target_mic_doubler,
                    harmony=self._target_mic_harmony,
                    radio=self._target_mic_radio,
                    voice_fx=self._target_mic_voice_fx,
                )
                if abs(cur_mic - target_mic) > 1e-4:
                    mic_ramp = np.linspace(cur_mic, target_mic, frames, dtype=np.float32)
                    mix += (mic_fx * mic_ramp)[:, None]
                else:
                    mix += (mic_fx * np.float32(target_mic))[:, None]
                self._cur_mic_gain = target_mic
                if target_mic <= 1e-5:
                    self._vocal_fx.reset()
                    self._cur_mic_gain = 0.0

        outdata[:] = soft_limit(mix)

    # ------------------------------------------------------------------
    # Background threads
    # ------------------------------------------------------------------

    def _loader_loop(self) -> None:
        while not self._closed.is_set():
            self._load_event.wait(timeout=0.5)
            self._load_event.clear()
            if self._closed.is_set():
                break

            song_id = self._desired_song_id
            song_version = self._desired_song_version
            target_sr = self._sample_rate
            if not song_id:
                continue
            if song_version == self._loaded_song_version and target_sr == self._loaded_sample_rate:
                continue

            song_dir = self.music_dir / song_id
            inst_path = song_dir / "no_vocals.mp3"
            if not inst_path.exists():
                continue

            try:
                inst = decode_and_resample_stem(inst_path, target_sr)
                vocals_path = song_dir / "vocals.mp3"
                vocals: np.ndarray | None = None
                if vocals_path.exists():
                    voc = decode_and_resample_stem(vocals_path, target_sr)
                    if len(voc) < len(inst):
                        pad = np.zeros((len(inst) - len(voc), voc.shape[1]), dtype=np.float32)
                        voc = np.vstack((voc, pad))
                    elif len(voc) > len(inst):
                        voc = voc[: len(inst)]
                    vocals = np.ascontiguousarray(voc, dtype=np.float32)

                # Drop stale decode if user already switched songs
                if song_version != self._desired_song_version or self._closed.is_set():
                    continue

                length = len(inst)
                duration = length / float(target_sr)
                seek_sec = max(0.0, min(duration, self._desired_seek_seconds))
                seek_frame = max(0, min(length, int(seek_sec * target_sr)))

                self._loaded_song_version = song_version
                self._loaded_sample_rate = target_sr
                self._pending_seek_frame = seek_frame
                self._playhead = seek_frame
                self._track = _LoadedTrack(
                    song_id=song_id,
                    song_version=song_version,
                    sample_rate=target_sr,
                    instrumental=inst,
                    vocals=vocals,
                    length=length,
                    duration=duration,
                )
                self.sync_state.report_audio_time(
                    position=seek_sec,
                    duration=duration,
                    is_playing=self._playing,
                )
            except Exception as exc:
                self._last_error = f"Failed to decode '{song_id}': {exc}"
                self._publish_status()

    def _read_latest_mic_window(self, window: int = _PITCH_WINDOW) -> np.ndarray:
        ring = self._mic_ring
        pos = self._mic_ring_pos
        if pos >= window:
            return ring[pos - window : pos].copy()
        first = window - pos
        return np.concatenate((ring[-first:], ring[:pos]))

    def _telemetry_loop(self) -> None:
        last_time_report = 0.0
        while not self._closed.is_set():
            now = time.monotonic()

            if self._check_stream_health(now):
                self._publish_status()

            if self._has_input:
                window = self._read_latest_mic_window(_PITCH_WINDOW)
                rms, freq, note = detect_pitch_hz(window, self._sample_rate)
                self.sync_state.broadcast_mic_telemetry(
                    rms=rms,
                    frequency_hz=freq,
                    note=note,
                    peak=self._mic_peak,
                    health=self.get_health(),
                )

            track = self._track
            if track is not None and track.song_version == self._desired_song_version:
                if (
                    self._ended_song_version == self._desired_song_version
                    and self._ended_song_version != self._last_reported_ended_version
                ):
                    self._last_reported_ended_version = self._ended_song_version
                    self._playing = False
                    self.sync_state.song_ended(payload_builder=self._payload_builder)
                elif self._playing and (now - last_time_report) >= 0.3:
                    last_time_report = now
                    pos_sec = min(track.duration, self._playhead / float(track.sample_rate))
                    self.sync_state.report_audio_time(
                        position=pos_sec,
                        duration=track.duration,
                        is_playing=True,
                    )

            time.sleep(0.03)
