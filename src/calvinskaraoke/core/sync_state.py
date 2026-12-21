from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Any, Callable

PayloadBuilder = Callable[[str], tuple[dict[str, Any] | None, str | None]]

_VALID_STATUSES = ("idle", "playing", "paused", "stopped")
_VIEWER_HEARTBEAT_TIMEOUT_SECONDS = 8.0
_UNSET: Any = object()


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return default
    return parsed


class PlaybackSyncState:
    """Thread-safe authoritative state machine shared between Control Panel and Viewer."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._lock = threading.RLock()
        self._clock = clock or time.monotonic
        self._closed = False

        # Monotonic versions
        self.version: int = 0
        self.song_version: int = 0
        self.lyrics_version: int = 0
        self.seek_version: int = 0
        self.queue_version: int = 0

        # Playback state
        self.status: str = "idle"
        self.song_id: str | None = None
        self.song_payload: dict[str, Any] | None = None
        self.position: float = 0.0
        self.duration: float = 0.0
        self.updated_at: float = self._clock()

        # Audio / visual controls
        self.confidence_threshold: float = 0.5
        self.instrumental_volume: float = 1.0
        self.vocals_volume: float = 1.0

        # Native audio engine & microphone monitor settings/status
        self.audio_mode: str = "browser"
        self.mic_enabled: bool = False
        self.mic_volume: float = 1.5
        self.mic_reverb: float = 0.0
        self.mic_echo: float = 0.0
        self.mic_autotune: float = 0.0
        self.mic_hpf: float = 0.0
        self.mic_compressor: float = 0.0
        self.mic_deesser: float = 0.0
        self.mic_gate: float = 0.0
        self.mic_doubler: float = 0.0
        self.mic_harmony: float = 0.0
        self.mic_radio: bool = False
        self.mic_voice_fx: str = "none"
        self.mic_exclusive: bool = sys.platform == "win32"
        self.mic_input_device: int | None = None
        self.mic_output_device: int | None = None
        self.audio_backend: str = "Browser"
        self.audio_latency_ms: float | None = None
        self.audio_exclusive_active: bool = False
        self.audio_has_input: bool = False
        self.audio_error: str | None = None

        # Queue
        self.queue: list[str] = []

        # Viewer health & ack tracking
        self.viewer_sse_count: int = 0
        self.viewer_last_seen: float = 0.0
        self.viewer_ack_version: int = 0

        # Safety / diagnostics
        self.audio_blocked: bool = False
        self.last_error: str | None = None

        # SSE subscribers: id -> (client_type, queue)
        self._next_sub_id: int = 1
        self._subscribers: dict[int, tuple[str, queue.Queue[tuple[str, dict[str, Any]] | None]]] = {}
        # Non-blocking state change listeners (must not call back synchronously into PlaybackSyncState)
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    # ------------------------------------------------------------------
    # Time & snapshot helpers
    # ------------------------------------------------------------------

    def effective_position(self, now: float | None = None) -> float:
        with self._lock:
            return self._effective_position_locked(now)

    def _effective_position_locked(self, now: float | None = None) -> float:
        pos = max(0.0, self.position)
        if self.status == "playing":
            current_now = self._clock() if now is None else now
            elapsed = max(0.0, current_now - self.updated_at)
            pos += elapsed
        if self.duration > 0.0:
            pos = min(pos, self.duration)
        return pos

    def _viewer_connected_locked(self, now: float | None = None) -> bool:
        if self.viewer_sse_count > 0:
            return True
        if self.viewer_last_seen <= 0.0:
            return False
        current_now = self._clock() if now is None else now
        return (current_now - self.viewer_last_seen) < _VIEWER_HEARTBEAT_TIMEOUT_SECONDS

    def get_snapshot(self, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(now)

    def _snapshot_locked(self, now: float | None = None) -> dict[str, Any]:
        current_now = self._clock() if now is None else now
        eff_pos = self._effective_position_locked(current_now)
        return {
            "version": self.version,
            "songVersion": self.song_version,
            "lyricsVersion": self.lyrics_version,
            "seekVersion": self.seek_version,
            "queueVersion": self.queue_version,
            "status": self.status,
            "isPlaying": self.status == "playing",
            "songId": self.song_id,
            "song": self.song_payload,
            "position": round(self.position, 4),
            "effectivePosition": round(eff_pos, 4),
            "duration": round(self.duration, 4),
            "confidenceThreshold": round(self.confidence_threshold, 4),
            "instrumentalVolume": round(self.instrumental_volume, 4),
            "vocalsVolume": round(self.vocals_volume, 4),
            "audioMode": self.audio_mode,
            "micEnabled": self.mic_enabled,
            "micVolume": round(self.mic_volume, 4),
            "micReverb": round(self.mic_reverb, 4),
            "micEcho": round(self.mic_echo, 4),
            "micAutotune": round(self.mic_autotune, 4),
            "micHpf": round(self.mic_hpf, 4),
            "micCompressor": round(self.mic_compressor, 4),
            "micDeesser": round(self.mic_deesser, 4),
            "micGate": round(self.mic_gate, 4),
            "micDoubler": round(self.mic_doubler, 4),
            "micHarmony": round(self.mic_harmony, 4),
            "micRadio": self.mic_radio,
            "micVoiceFx": self.mic_voice_fx,
            "micExclusive": self.mic_exclusive,
            "micInputDevice": self.mic_input_device,
            "micOutputDevice": self.mic_output_device,
            "audioBackend": self.audio_backend,
            "audioLatencyMs": None if self.audio_latency_ms is None else round(self.audio_latency_ms, 1),
            "audioExclusiveActive": self.audio_exclusive_active,
            "audioHasInput": self.audio_has_input,
            "audioError": self.audio_error,
            "queue": list(self.queue),
            "viewerConnected": self._viewer_connected_locked(current_now),
            "viewerAckVersion": self.viewer_ack_version,
            "audioBlocked": self.audio_blocked,
            "lastError": self.last_error,
            "serverTs": time.time(),
        }

    # ------------------------------------------------------------------
    # SSE pub/sub
    # ------------------------------------------------------------------

    def subscribe(self, client_type: str = "control") -> tuple[int, queue.Queue[tuple[str, dict[str, Any]] | None]]:
        normalized_type = "viewer" if client_type == "viewer" else "control"
        sub_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=64)
        with self._lock:
            sub_id = self._next_sub_id
            self._next_sub_id += 1
            self._subscribers[sub_id] = (normalized_type, sub_queue)
            if normalized_type == "viewer":
                self.viewer_sse_count += 1
                self.viewer_last_seen = self._clock()
                self.version += 1
                snapshot = self._snapshot_locked()
                self._broadcast_locked("state", snapshot)
        return sub_id, sub_queue

    def unsubscribe(self, sub_id: int) -> None:
        with self._lock:
            entry = self._subscribers.pop(sub_id, None)
            if entry is None:
                return
            client_type, _ = entry
            if client_type == "viewer":
                self.viewer_sse_count = max(0, self.viewer_sse_count - 1)
                if self.viewer_sse_count == 0:
                    self.viewer_last_seen = 0.0
                self.version += 1
                snapshot = self._snapshot_locked()
                self._broadcast_locked("state", snapshot)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for _, sub_queue in list(self._subscribers.values()):
                try:
                    sub_queue.put_nowait(None)
                except queue.Full:
                    try:
                        sub_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        sub_queue.put_nowait(None)
                    except queue.Full:
                        pass
            self._subscribers.clear()
            self.viewer_sse_count = 0

    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def _broadcast_locked(self, event_type: str, data: dict[str, Any]) -> None:
        for _, sub_queue in list(self._subscribers.values()):
            try:
                sub_queue.put_nowait((event_type, data))
            except queue.Full:
                # Drop oldest message so slow clients never stall producers
                try:
                    sub_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    sub_queue.put_nowait((event_type, data))
                except queue.Full:
                    pass

    def add_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register a non-blocking state listener. Listeners must not synchronously call back into PlaybackSyncState."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners = [cb for cb in self._listeners if cb is not callback]

    def _commit_and_broadcast_locked(self, bump_version: bool = True) -> dict[str, Any]:
        if bump_version:
            self.version += 1
        snapshot = self._snapshot_locked()
        self._broadcast_locked("state", snapshot)
        for listener in list(self._listeners):
            try:
                listener(snapshot)
            except Exception:
                pass
        return snapshot

    # ------------------------------------------------------------------
    # Queue operations
    # ------------------------------------------------------------------

    def add_to_queue(
        self,
        song_title: str,
        payload_builder: PayloadBuilder | None = None,
    ) -> tuple[bool, str]:
        title = str(song_title).strip()
        if not title:
            return False, "Empty song title."

        with self._lock:
            if title in self.queue:
                return False, f"'{title}' is already in the queue."

            # If nothing is loaded yet and we can build the payload, load immediately in ready (paused) state
            if self.song_id is None and payload_builder is not None:
                payload, error = payload_builder(title)
                if error or not payload:
                    self.last_error = error or f"Could not load '{title}'."
                    self._commit_and_broadcast_locked(bump_version=True)
                    return False, self.last_error
                self._load_song_locked(title, payload, auto_play=False)
                return True, f"Loaded '{title}' (ready to play)."

            self.queue.append(title)
            self.queue_version += 1
            self.last_error = None
            self._commit_and_broadcast_locked(bump_version=True)
            return True, f"Added '{title}' to the queue."

    def set_queue(self, new_queue: list[str]) -> dict[str, Any]:
        with self._lock:
            normalized = [str(item) for item in new_queue if str(item).strip()]
            if normalized != self.queue:
                self.queue = normalized
                self.queue_version += 1
                return self._commit_and_broadcast_locked(bump_version=True)
            return self._snapshot_locked()

    def remove_from_queue(self, song_title: str) -> dict[str, Any]:
        with self._lock:
            updated = [item for item in self.queue if item != song_title]
            if updated != self.queue:
                self.queue = updated
                self.queue_version += 1
                return self._commit_and_broadcast_locked(bump_version=True)
            return self._snapshot_locked()

    def move_queue_item(self, from_index: int, to_index: int) -> dict[str, Any]:
        with self._lock:
            if from_index < 0 or from_index >= len(self.queue):
                return self._snapshot_locked()
            if to_index < 0 or to_index >= len(self.queue):
                return self._snapshot_locked()
            if from_index == to_index:
                return self._snapshot_locked()
            updated = list(self.queue)
            item = updated.pop(from_index)
            updated.insert(to_index, item)
            self.queue = updated
            self.queue_version += 1
            return self._commit_and_broadcast_locked(bump_version=True)

    # ------------------------------------------------------------------
    # Playback commands
    # ------------------------------------------------------------------

    def _load_song_locked(self, song_title: str, payload: dict[str, Any], auto_play: bool = False) -> dict[str, Any]:
        self.song_id = str(song_title)
        self.song_payload = payload
        self.song_version += 1
        self.lyrics_version += 1
        self.seek_version += 1
        self.position = 0.0
        self.duration = max(0.0, _safe_float(payload.get("duration"), 0.0)) if isinstance(payload, dict) else 0.0
        self.updated_at = self._clock()
        self.status = "playing" if auto_play else "paused"
        self.audio_blocked = False
        self.last_error = None
        return self._commit_and_broadcast_locked(bump_version=True)

    def load_song(self, song_title: str, payload: dict[str, Any], auto_play: bool = False) -> dict[str, Any]:
        with self._lock:
            return self._load_song_locked(song_title, payload, auto_play=auto_play)

    def update_song_lyrics(
        self,
        song_title: str,
        lyrics: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Update lyrics for the currently loaded song without reloading audio or resetting position."""
        with self._lock:
            if self.song_id != str(song_title) or not isinstance(self.song_payload, dict):
                return self._snapshot_locked()
            self.song_payload = {
                **self.song_payload,
                "lyrics": list(lyrics),
            }
            self.lyrics_version += 1
            return self._commit_and_broadcast_locked(bump_version=True)

    def _pop_and_load_next_locked(
        self,
        payload_builder: PayloadBuilder | None,
        auto_play: bool,
    ) -> tuple[bool, dict[str, Any]]:
        if not self.queue:
            return False, self._snapshot_locked()
        if payload_builder is None:
            self.last_error = "No payload builder available to load queued song."
            return False, self._commit_and_broadcast_locked(bump_version=True)

        next_title = self.queue[0]
        payload, error = payload_builder(next_title)
        if error or not payload:
            self.last_error = error or f"Could not load '{next_title}'."
            return False, self._commit_and_broadcast_locked(bump_version=True)

        self.queue.pop(0)
        self.queue_version += 1
        return True, self._load_song_locked(next_title, payload, auto_play=auto_play)

    def play(self, payload_builder: PayloadBuilder | None = None) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            if self.song_id is not None:
                if self.status == "playing" and not self.audio_blocked:
                    return self._snapshot_locked(now)
                if self.status == "stopped":
                    self.position = 0.0
                    self.seek_version += 1
                else:
                    self.position = self._effective_position_locked(now)
                self.status = "playing"
                self.updated_at = now
                self.audio_blocked = False
                self.last_error = None
                return self._commit_and_broadcast_locked(bump_version=True)

            if self.queue:
                _, snapshot = self._pop_and_load_next_locked(payload_builder, auto_play=True)
                return snapshot

            self.last_error = "Queue is empty. Add songs first."
            return self._commit_and_broadcast_locked(bump_version=True)

    def pause(self, position: float | None = None) -> dict[str, Any]:
        with self._lock:
            if self.song_id is None:
                return self._snapshot_locked()
            now = self._clock()
            if position is not None:
                target = max(0.0, _safe_float(position, self._effective_position_locked(now)))
                if self.duration > 0.0:
                    target = min(target, self.duration)
                self.position = target
            else:
                self.position = self._effective_position_locked(now)
            self.updated_at = now
            self.status = "paused"
            self.audio_blocked = False
            return self._commit_and_broadcast_locked(bump_version=True)

    def toggle_play_pause(self, payload_builder: PayloadBuilder | None = None) -> dict[str, Any]:
        with self._lock:
            if self.status == "playing":
                return self.pause()
            return self.play(payload_builder=payload_builder)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self.song_id is None:
                return self._snapshot_locked()
            self.status = "stopped"
            self.position = 0.0
            self.updated_at = self._clock()
            self.seek_version += 1
            self.audio_blocked = False
            return self._commit_and_broadcast_locked(bump_version=True)

    def seek(self, position: float) -> dict[str, Any]:
        with self._lock:
            if self.song_id is None:
                return self._snapshot_locked()
            target = max(0.0, _safe_float(position, self.position))
            if self.duration > 0.0:
                target = min(target, self.duration)
            self.position = target
            self.updated_at = self._clock()
            self.seek_version += 1
            if self.status == "stopped":
                self.status = "paused"
            return self._commit_and_broadcast_locked(bump_version=True)

    def next_song(self, payload_builder: PayloadBuilder | None, auto_play: bool = True) -> dict[str, Any]:
        with self._lock:
            if not self.queue:
                return self._snapshot_locked()
            _, snapshot = self._pop_and_load_next_locked(payload_builder, auto_play=auto_play)
            return snapshot

    def song_ended(self, payload_builder: PayloadBuilder | None) -> dict[str, Any]:
        with self._lock:
            if self.queue:
                loaded, snapshot = self._pop_and_load_next_locked(payload_builder, auto_play=True)
                if loaded:
                    return snapshot
            if self.song_id is None:
                return self._snapshot_locked()
            self.status = "stopped"
            self.position = 0.0
            self.updated_at = self._clock()
            self.seek_version += 1
            self.audio_blocked = False
            return self._commit_and_broadcast_locked(bump_version=True)

    def report_audio_time(
        self,
        position: float,
        duration: float | None = None,
        is_playing: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.song_id is None:
                return self._snapshot_locked()
            now = self._clock()
            if duration is not None:
                parsed_dur = _safe_float(duration, self.duration)
                if parsed_dur > 0.0:
                    self.duration = parsed_dur
            target = max(0.0, _safe_float(position, self.position))
            if self.duration > 0.0:
                target = min(target, self.duration)
            self.position = target
            self.updated_at = now
            # Broadcast lightweight tick without bumping seek_version or song_version
            snapshot = self._snapshot_locked(now)
            if is_playing is not None:
                snapshot["reportedIsPlaying"] = bool(is_playing)
            self._broadcast_locked("tick", snapshot)
            return snapshot

    def report_audio_blocked(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            if self.status == "playing":
                self.position = self._effective_position_locked(now)
                self.updated_at = now
                self.status = "paused"
            self.audio_blocked = True
            return self._commit_and_broadcast_locked(bump_version=True)

    # ------------------------------------------------------------------
    # Control sliders
    # ------------------------------------------------------------------

    def set_confidence_threshold(self, value: float) -> dict[str, Any]:
        with self._lock:
            self.confidence_threshold = _clamp(_safe_float(value, self.confidence_threshold))
            return self._commit_and_broadcast_locked(bump_version=True)

    def set_volumes(
        self,
        instrumental: float | None = None,
        vocals: float | None = None,
        mic: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if instrumental is not None:
                self.instrumental_volume = _clamp(_safe_float(instrumental, self.instrumental_volume))
            if vocals is not None:
                self.vocals_volume = _clamp(_safe_float(vocals, self.vocals_volume))
            if mic is not None:
                self.mic_volume = _clamp(_safe_float(mic, self.mic_volume), low=0.0, high=4.0)
            return self._commit_and_broadcast_locked(bump_version=True)

    def set_mic_settings(
        self,
        *,
        enabled: bool | None = None,
        volume: float | None = None,
        reverb: float | None = None,
        echo: float | None = None,
        autotune: float | None = None,
        hpf: float | None = None,
        compressor: float | None = None,
        deesser: float | None = None,
        gate: float | None = None,
        doubler: float | None = None,
        harmony: float | None = None,
        radio: bool | None = None,
        voice_fx: str | None = None,
        exclusive: bool | None = None,
        input_device: Any = _UNSET,
        output_device: Any = _UNSET,
    ) -> dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self.mic_enabled = bool(enabled)
            if volume is not None:
                self.mic_volume = _clamp(_safe_float(volume, self.mic_volume), low=0.0, high=4.0)
            if reverb is not None:
                self.mic_reverb = _clamp(_safe_float(reverb, self.mic_reverb), low=0.0, high=1.0)
            if echo is not None:
                self.mic_echo = _clamp(_safe_float(echo, self.mic_echo), low=0.0, high=1.0)
            if autotune is not None:
                self.mic_autotune = _clamp(_safe_float(autotune, self.mic_autotune), low=0.0, high=2.0)
            if hpf is not None:
                self.mic_hpf = _clamp(_safe_float(hpf, self.mic_hpf), low=0.0, high=1.0)
            if compressor is not None:
                self.mic_compressor = _clamp(_safe_float(compressor, self.mic_compressor), low=0.0, high=1.0)
            if deesser is not None:
                self.mic_deesser = _clamp(_safe_float(deesser, self.mic_deesser), low=0.0, high=1.0)
            if gate is not None:
                self.mic_gate = _clamp(_safe_float(gate, self.mic_gate), low=0.0, high=1.0)
            if doubler is not None:
                self.mic_doubler = _clamp(_safe_float(doubler, self.mic_doubler), low=0.0, high=1.0)
            if harmony is not None:
                self.mic_harmony = _clamp(_safe_float(harmony, self.mic_harmony), low=0.0, high=1.0)
            if radio is not None:
                self.mic_radio = bool(radio)
            if voice_fx is not None:
                mode = str(voice_fx).strip().lower()
                self.mic_voice_fx = mode if mode in ("none", "chipmunk", "monster", "robot") else "none"
            if exclusive is not None:
                self.mic_exclusive = bool(exclusive)
            if input_device is not _UNSET:
                self.mic_input_device = None if input_device is None else int(input_device)
            if output_device is not _UNSET:
                self.mic_output_device = None if output_device is None else int(output_device)
            return self._commit_and_broadcast_locked(bump_version=True)

    def set_audio_engine_status(
        self,
        *,
        mode: str | None = None,
        backend: str | None = None,
        latency_ms: Any = _UNSET,
        exclusive_active: bool | None = None,
        has_input: bool | None = None,
        error: Any = _UNSET,
    ) -> dict[str, Any]:
        with self._lock:
            if mode is not None and mode in ("native", "browser"):
                self.audio_mode = mode
            if backend is not None:
                self.audio_backend = str(backend)
            if latency_ms is not _UNSET:
                self.audio_latency_ms = None if latency_ms is None else _safe_float(latency_ms, 0.0)
            if exclusive_active is not None:
                self.audio_exclusive_active = bool(exclusive_active)
            if has_input is not None:
                self.audio_has_input = bool(has_input)
            if error is not _UNSET:
                self.audio_error = None if error is None else str(error)
            return self._commit_and_broadcast_locked(bump_version=True)

    def broadcast_mic_telemetry(
        self,
        *,
        rms: float,
        frequency_hz: float,
        note: str,
        peak: float | None = None,
        health: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if not self._subscribers:
                return
            payload: dict[str, Any] = {
                "rms": round(max(0.0, _safe_float(rms, 0.0)), 5),
                "frequencyHz": round(max(0.0, _safe_float(frequency_hz, 0.0)), 2),
                "note": str(note or ""),
            }
            if peak is not None:
                payload["peak"] = round(max(0.0, _safe_float(peak, 0.0)), 5)
            if isinstance(health, dict):
                payload["health"] = dict(health)
            self._broadcast_locked("mic", payload)

    # ------------------------------------------------------------------
    # Viewer acknowledgements & health
    # ------------------------------------------------------------------

    def viewer_ack(self, ack_version: int) -> dict[str, Any]:
        with self._lock:
            parsed = max(0, int(_safe_float(ack_version, 0)))
            self.viewer_last_seen = self._clock()
            if parsed > self.viewer_ack_version:
                self.viewer_ack_version = parsed
                snapshot = self._snapshot_locked()
                self._broadcast_locked("ack", snapshot)
                return snapshot
            return self._snapshot_locked()

    def viewer_heartbeat(self, ack_version: int | None = None) -> dict[str, Any]:
        with self._lock:
            was_connected = self._viewer_connected_locked()
            self.viewer_last_seen = self._clock()
            changed = not was_connected
            if ack_version is not None:
                parsed = max(0, int(_safe_float(ack_version, 0)))
                if parsed > self.viewer_ack_version:
                    self.viewer_ack_version = parsed
                    changed = True
            if changed:
                return self._commit_and_broadcast_locked(bump_version=True)
            return self._snapshot_locked()

    def viewer_closed(self) -> dict[str, Any]:
        with self._lock:
            was_connected = self._viewer_connected_locked()
            self.viewer_last_seen = 0.0
            # Keep sse_count honest only if SSE has actually exited; force-reset if beacon arrived first
            if was_connected:
                self.viewer_sse_count = 0
                return self._commit_and_broadcast_locked(bump_version=True)
            return self._snapshot_locked()


_GLOBAL_SYNC_STATE: PlaybackSyncState | None = None
_GLOBAL_LOCK = threading.Lock()


def get_sync_state() -> PlaybackSyncState:
    global _GLOBAL_SYNC_STATE
    with _GLOBAL_LOCK:
        if _GLOBAL_SYNC_STATE is None:
            _GLOBAL_SYNC_STATE = PlaybackSyncState()
        return _GLOBAL_SYNC_STATE
