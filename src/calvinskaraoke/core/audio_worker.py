"""Dedicated real-time audio subprocess worker isolated from Streamlit/HTTP GIL contention."""
from __future__ import annotations

import os
import sys
import threading
import time
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any

# Set Linux PipeWire low-latency hint before importing sounddevice/PortAudio
if sys.platform.startswith("linux"):
    os.environ.setdefault("PIPEWIRE_LATENCY", "128/48000")

# Ensure src/calvinskaraoke is importable regardless of cwd or PYTHONPATH
_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _elevate_process_priority() -> None:
    """Best-effort real-time friendliness on Windows (no admin rights required)."""
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            HIGH_PRIORITY_CLASS = 0x00000080
            kernel32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS)
        except Exception:
            pass


def _status_payload(engine: Any) -> dict[str, Any]:
    if engine._stream is not None:
        return {
            "mode": "native",
            "backend": engine._backend_label,
            "latencyMs": engine._latency_ms,
            "exclusiveActive": engine._exclusive_active,
            "hasInput": engine._has_input,
            "sampleRate": engine._sample_rate,
            "error": engine._last_error,
        }
    return {
        "mode": "browser",
        "backend": "Browser",
        "latencyMs": None,
        "exclusiveActive": False,
        "hasInput": False,
        "sampleRate": engine._sample_rate,
        "error": engine._last_error or "Could not open native audio device.",
    }


def run_worker(port: int, authkey_hex: str, music_dir_str: str) -> int:
    _elevate_process_priority()

    from core.audio_engine import _PITCH_WINDOW, _UNSET, NativeAudioEngine
    from core.sync_state import PlaybackSyncState

    music_dir = Path(music_dir_str)
    conn = Client(("127.0.0.1", int(port)), authkey=bytes.fromhex(authkey_hex))
    send_lock = threading.Lock()
    stop_event = threading.Event()

    def _send(msg: dict[str, Any]) -> bool:
        try:
            with send_lock:
                conn.send(msg)
            return True
        except (EOFError, OSError, BrokenPipeError):
            stop_event.set()
            return False

    local_state = PlaybackSyncState()
    engine = NativeAudioEngine(
        music_dir=music_dir,
        sync_state=local_state,
        use_subprocess=False,
    )

    # Lightweight telemetry thread: sends raw mic PCM bytes (NO FFT in the audio worker!)
    def _worker_telemetry() -> None:
        last_time_report = 0.0
        last_mic_send = 0.0
        last_pos_sent = -1.0
        while not stop_event.is_set():
            now = time.monotonic()

            if engine._has_input and (now - last_mic_send) >= 0.06:
                last_mic_send = now
                win = engine._read_latest_mic_window(_PITCH_WINDOW)
                _send({
                    "type": "mic_window",
                    "samples": win.astype("float32", copy=False).tobytes(),
                    "sample_rate": engine._sample_rate,
                    "peak": round(float(engine._mic_peak), 5),
                    "health": engine.get_health(),
                })

            track = engine._track
            if track is not None and track.song_version == engine._desired_song_version:
                if (
                    engine._ended_song_version == engine._desired_song_version
                    and engine._ended_song_version != engine._last_reported_ended_version
                ):
                    engine._last_reported_ended_version = engine._ended_song_version
                    engine._playing = False
                    _send({"type": "ended", "song_version": engine._ended_song_version})
                elif (engine._playing and (now - last_time_report) >= 0.3) or (
                    last_pos_sent < 0.0
                ):
                    last_time_report = now
                    pos_sec = min(track.duration, engine._playhead / float(track.sample_rate))
                    last_pos_sent = pos_sec
                    _send({
                        "type": "time",
                        "position": pos_sec,
                        "duration": track.duration,
                        "isPlaying": bool(engine._playing),
                    })
            else:
                last_pos_sent = -1.0

            time.sleep(0.025)

    def _start_worker_telemetry() -> None:
        nonlocal telem_thread
        if telem_thread is None or not telem_thread.is_alive():
            telem_thread = threading.Thread(target=_worker_telemetry, daemon=True)
            telem_thread.start()

    telem_thread: threading.Thread | None = None

    try:
        while not stop_event.is_set():
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            if not isinstance(msg, dict):
                continue

            mtype = msg.get("type")
            req_id = msg.get("req_id")

            if mtype == "shutdown":
                break
            elif mtype == "start":
                snapshot = msg.get("snapshot")
                if isinstance(snapshot, dict):
                    engine._prefer_exclusive = bool(snapshot.get("micExclusive", sys.platform == "win32"))
                    engine._input_device = snapshot.get("micInputDevice")
                    engine._output_device = snapshot.get("micOutputDevice")
                    engine._mic_enabled = bool(snapshot.get("micEnabled", False))
                    engine._target_mic_vol = float(snapshot.get("micVolume", 1.5))
                    engine._target_mic_reverb = float(snapshot.get("micReverb", 0.0))
                    engine._target_mic_echo = float(snapshot.get("micEcho", 0.0))
                    engine._target_mic_autotune = float(snapshot.get("micAutotune", 0.0))
                    engine._target_mic_hpf = float(snapshot.get("micHpf", 0.0))
                    engine._target_mic_compressor = float(snapshot.get("micCompressor", 0.0))
                    engine._target_mic_deesser = float(snapshot.get("micDeesser", 0.0))
                    engine._target_mic_gate = float(snapshot.get("micGate", 0.0))
                    engine._target_mic_doubler = float(snapshot.get("micDoubler", 0.0))
                    engine._target_mic_harmony = float(snapshot.get("micHarmony", 0.0))
                    engine._target_mic_radio = bool(snapshot.get("micRadio", False))
                    engine._target_mic_voice_fx = str(snapshot.get("micVoiceFx", "none"))
                    engine._target_inst_vol = float(snapshot.get("instrumentalVolume", 1.0))
                    engine._target_voc_vol = float(snapshot.get("vocalsVolume", 1.0))
                    engine.on_state_change(snapshot)
                engine._started = True
                engine._closed.clear()
                if engine._sd is not None:
                    opened = engine._open_stream_locked()
                    if opened:
                        engine._loader_thread = threading.Thread(target=engine._loader_loop, daemon=True)
                        engine._loader_thread.start()
                        _start_worker_telemetry()
                        if engine._desired_song_id:
                            engine._load_event.set()
                else:
                    engine._last_error = "sounddevice/PortAudio not available; using browser audio."
                _send({"type": "status", "status": _status_payload(engine)})
            elif mtype == "state":
                snapshot = msg.get("snapshot")
                if isinstance(snapshot, dict):
                    engine.on_state_change(snapshot)
            elif mtype == "reconfigure":
                in_dev = msg["input_device"] if "input_device" in msg else _UNSET
                out_dev = msg["output_device"] if "output_device" in msg else _UNSET
                excl = msg.get("exclusive") if "exclusive" in msg else None
                prev_sr = engine._sample_rate
                preserved_pos = engine.get_position() or engine._desired_seek_seconds
                if in_dev is not _UNSET:
                    engine._input_device = None if in_dev is None else int(in_dev)
                if out_dev is not _UNSET:
                    engine._output_device = None if out_dev is None else int(out_dev)
                if excl is not None:
                    engine._prefer_exclusive = bool(excl)
                with engine._stream_lock:
                    opened = engine._open_stream_locked() if engine._sd is not None else False
                if opened:
                    if engine._desired_song_id and engine._sample_rate != prev_sr:
                        engine._desired_seek_seconds = preserved_pos
                        engine._loaded_sample_rate = 0
                        engine._load_event.set()
                    if engine._loader_thread is None or not engine._loader_thread.is_alive():
                        engine._closed.clear()
                        engine._loader_thread = threading.Thread(target=engine._loader_loop, daemon=True)
                        engine._loader_thread.start()
                    _start_worker_telemetry()
                status = _status_payload(engine)
                if req_id is not None:
                    _send({"req_id": req_id, "data": status})
                else:
                    _send({"type": "status", "status": status})
            elif mtype == "list_devices":
                data = engine.list_devices()
                if req_id is not None:
                    _send({"req_id": req_id, "data": data})
            elif mtype == "get_position":
                pos = engine.get_position()
                if req_id is not None:
                    _send({"req_id": req_id, "data": pos})
    finally:
        stop_event.set()
        try:
            engine.close()
        except Exception:
            pass
        if telem_thread is not None:
            telem_thread.join(timeout=1.0)
        try:
            local_state.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
    return 0


def main() -> int:
    if len(sys.argv) < 4:
        return 2
    return run_worker(int(sys.argv[1]), sys.argv[2], sys.argv[3])


if __name__ == "__main__":
    raise SystemExit(main())
