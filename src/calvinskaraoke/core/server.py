from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from config import DEBUG_ENABLED, MUSIC_DIR
from core.file_utils import (
    apply_offset_to_lrc,
    find_downloaded_audio,
    is_youtube_url,
    list_saved_music,
    search_alternative_lyrics,
)
from core.sync_state import _UNSET, PayloadBuilder, PlaybackSyncState, get_sync_state

_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
_STATIC_DIR = Path(__file__).resolve().parent.parent.parent.parent / "static"

_MEDIA_SERVER: KaraokeMediaServer | None = None
_MEDIA_SERVER_THREAD: threading.Thread | None = None
_SERVER_LOCK = threading.Lock()
_TASKS_LOCK = threading.Lock()
_BG_TASKS: dict[str, dict[str, Any]] = {}
_DURATION_CACHE: dict[tuple[str, float], float | None] = {}
_DURATION_LOCK = threading.Lock()


def _probe_duration_seconds(audio_path: Path | None) -> float | None:
    if audio_path is None or not audio_path.exists():
        return None
    try:
        mtime = audio_path.stat().st_mtime
    except OSError:
        return None
    cache_key = (str(audio_path), mtime)
    with _DURATION_LOCK:
        if cache_key in _DURATION_CACHE:
            return _DURATION_CACHE[cache_key]

    duration: float | None = None
    try:
        import mutagen
        mf = mutagen.File(str(audio_path))
        if mf is not None and getattr(mf, "info", None) is not None:
            length = getattr(mf.info, "length", None)
            if length is not None and length > 0:
                duration = round(float(length), 2)
    except Exception:
        duration = None

    if duration is None:
        try:
            import soundfile as sf
            info = sf.info(str(audio_path))
            if info.duration and info.duration > 0:
                duration = round(float(info.duration), 2)
        except Exception:
            duration = None

    with _DURATION_LOCK:
        _DURATION_CACHE[cache_key] = duration
    return duration


def _get_song_duration(song_dir: Path) -> float | None:
    for name in ("no_vocals.mp3", "vocals.mp3"):
        candidate = song_dir / name
        if candidate.exists():
            dur = _probe_duration_seconds(candidate)
            if dur is not None:
                return dur
    return _probe_duration_seconds(find_downloaded_audio(song_dir))

_TITLE_NOISE_RE = re.compile(
    r"\s*[\(\[]\s*(?:"
    r"official\s+(?:music\s+)?video|official\s+audio|official\s+lyric\s+video|official\s+visualizer|"
    r"music\s+video|lyric\s+video|lyrics?|audio|visualizer|visual|mv|hd|hq|4k|4k\s+remaster|remastered|"
    r"remaster|live\s+performance|explicit|clean|version|video\s+official"
    r")\s*[\)\]]\s*",
    re.IGNORECASE,
)


def clean_song_metadata(raw_title: str) -> dict[str, str]:
    """Return display-friendly title and optional artist without altering the directory name."""
    cleaned = _TITLE_NOISE_RE.sub(" ", str(raw_title or "")).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -–—")
    if not cleaned:
        cleaned = str(raw_title or "").strip()

    for sep in (" - ", " – ", " — "):
        if sep in cleaned:
            artist_part, title_part = cleaned.split(sep, 1)
            artist_part = artist_part.strip()
            title_part = title_part.strip()
            if artist_part and title_part:
                return {"title": title_part, "artist": artist_part, "display": f"{artist_part} — {title_part}"}

    return {"title": cleaned, "artist": "", "display": cleaned}


def _list_songs_metadata(music_dir: Path, base_url: str) -> list[dict[str, Any]]:
    songs: list[dict[str, Any]] = []
    for song_dir in list_saved_music(Path(music_dir)):
        raw_name = song_dir.name
        meta = clean_song_metadata(raw_name)
        encoded = quote(raw_name, safe="")
        has_vocals = (song_dir / "vocals.mp3").exists()
        has_inst = (song_dir / "no_vocals.mp3").exists()
        has_pitch = (song_dir / "pitch.csv").exists()
        has_lyrics = (song_dir / "song.lrc").exists()
        orig_audio = find_downloaded_audio(song_dir)
        duration = _get_song_duration(song_dir)
        songs.append({
            "id": raw_name,
            "title": meta["title"],
            "artist": meta["artist"],
            "display": meta["display"],
            "duration": duration,
            "hasStems": has_vocals and has_inst,
            "hasPitch": has_pitch,
            "hasLyrics": has_lyrics,
            "hasSourceAudio": orig_audio is not None,
            "sourceAudioUrl": f"{base_url}/{encoded}/{quote(orig_audio.name, safe='')}" if orig_audio else None,
            "instrumentalUrl": f"{base_url}/{encoded}/no_vocals.mp3" if has_inst else None,
            "vocalsUrl": f"{base_url}/{encoded}/vocals.mp3" if has_vocals else None,
        })
    return songs


def _get_tasks_snapshot() -> list[dict[str, Any]]:
    with _TASKS_LOCK:
        return [dict(task) for task in _BG_TASKS.values()]


def _set_task(task_id: str, **fields: Any) -> None:
    with _TASKS_LOCK:
        existing = _BG_TASKS.get(task_id, {"id": task_id})
        existing.update(fields)
        _BG_TASKS[task_id] = existing


def _remove_task(task_id: str) -> None:
    with _TASKS_LOCK:
        _BG_TASKS.pop(task_id, None)


def _start_process_song_task(music_dir: Path, url: str) -> str:
    import time as _time
    from core.processing import (
        download_audio,
        extract_audio_torchcrepe,
        get_lyrics,
        get_song_title,
        separate_audio_into_stems,
    )

    fallback_id = f"fetch_{int(_time.time() * 1000)}"
    _set_task(
        fallback_id,
        id=fallback_id,
        title="Fetching YouTube metadata...",
        state="running",
        msg="Fetching YouTube metadata...",
        progress=0.05,
        kind="process",
        ts=_time.time(),
    )

    def worker() -> None:
        task_id = fallback_id
        try:
            song_title = get_song_title(url)
            meta = clean_song_metadata(song_title)
            _remove_task(fallback_id)
            task_id = f"process::{song_title}"
            _set_task(
                task_id,
                id=task_id,
                songId=song_title,
                title=meta["title"],
                state="running",
                msg="Preparing track...",
                progress=0.1,
                kind="process",
                ts=_time.time(),
            )

            def prog_cb(msg: str, progress: float | None = None) -> None:
                fields: dict[str, Any] = {"msg": str(msg)}
                if progress is not None:
                    fields["progress"] = max(0.0, min(1.0, float(progress)))
                _set_task(task_id, **fields)

            song_dir = Path(music_dir) / song_title
            song_dir.mkdir(parents=True, exist_ok=True)

            audio_path = find_downloaded_audio(song_dir)
            if audio_path is None:
                _set_task(task_id, msg="Downloading audio...", progress=0.15)
                audio_path = download_audio(url, song_dir, progress_cb=prog_cb)
            else:
                _set_task(task_id, msg="Audio ready, validating...", progress=0.25)

            vocals_path = song_dir / "vocals.mp3"
            no_vocals_path = song_dir / "no_vocals.mp3"
            if not vocals_path.exists() or not no_vocals_path.exists():
                _set_task(task_id, msg="Separating vocals & instrumental...", progress=0.35)
                separate_audio_into_stems(audio_path, song_dir, progress_cb=prog_cb)

            notes_path = song_dir / "pitch.csv"
            if not notes_path.exists():
                _set_task(task_id, msg="Extracting pitch guide...", progress=0.7)
                extract_audio_torchcrepe(vocals_path, song_dir, progress_cb=prog_cb)

            if not (song_dir / "song.lrc").exists():
                _set_task(task_id, msg="Fetching synced lyrics...", progress=0.9)
                get_lyrics(song_dir, song_title, progress_cb=prog_cb)

            _set_task(task_id, state="done", msg="Ready to sing!", progress=1.0, ts=_time.time())
        except Exception as exc:
            _set_task(task_id, state="error", msg=str(exc), ts=_time.time())

    threading.Thread(target=worker, daemon=True).start()
    return fallback_id


def _start_reprocess_task(
    music_dir: Path,
    song_id: str,
    target: str,
    lrc_text: str | None = None,
) -> str:
    import time as _time
    from core.processing import (
        extract_audio_torchcrepe,
        get_lyrics,
        resync_lyrics_with_ai,
        separate_audio_into_stems,
    )

    song_dir = Path(music_dir) / song_id
    meta = clean_song_metadata(song_id)
    task_id = f"{target}::{song_id}"
    labels = {
        "stems": "Separating audio stems...",
        "pitch": "Extracting pitch guide...",
        "lyrics": "Fetching synced lyrics...",
        "ai-sync": "Aligning lyrics with AI...",
    }
    _set_task(
        task_id,
        id=task_id,
        songId=song_id,
        title=f"{meta['title']} ({target})",
        state="running",
        msg=labels.get(target, "Processing..."),
        progress=0.05,
        kind=target,
        ts=_time.time(),
    )

    def worker() -> None:
        def prog_cb(msg: str, progress: float | None = None) -> None:
            fields: dict[str, Any] = {"msg": str(msg)}
            if progress is not None:
                fields["progress"] = max(0.0, min(1.0, float(progress)))
            _set_task(task_id, **fields)

        try:
            if target == "stems":
                orig_audio = find_downloaded_audio(song_dir)
                if orig_audio is None:
                    raise RuntimeError("No source audio file found.")
                separate_audio_into_stems(orig_audio, song_dir, progress_cb=prog_cb)
            elif target == "pitch":
                vocals_path = song_dir / "vocals.mp3"
                if not vocals_path.exists():
                    raise RuntimeError("vocals.mp3 is missing. Separate stems first.")
                extract_audio_torchcrepe(vocals_path, song_dir, progress_cb=prog_cb)
            elif target == "lyrics":
                get_lyrics(song_dir, song_id, progress_cb=prog_cb)
            elif target == "ai-sync":
                text = lrc_text
                if text is None:
                    lrc_path = song_dir / "song.lrc"
                    text = lrc_path.read_text(encoding="utf-8", errors="ignore") if lrc_path.exists() else ""
                resync_lyrics_with_ai(song_dir, raw_lyrics_text=text, progress_cb=prog_cb)
            else:
                raise RuntimeError(f"Unknown reprocess target: {target}")
            _set_task(task_id, state="done", msg="Complete", progress=1.0, ts=_time.time())
        except Exception as exc:
            _set_task(task_id, state="error", msg=str(exc), ts=_time.time())

    threading.Thread(target=worker, daemon=True).start()
    return task_id


def parse_lrc_file_local(lrc_path: Path) -> list[dict[str, float | str]]:
    if not lrc_path.exists():
        return []

    parsed: list[dict[str, float | str]] = []
    for raw_line in lrc_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        matches = re.findall(r"\[(\d+):(\d+(?:\.\d+)?)\]", raw_line)
        lyric = re.sub(r"\[(\d+):(\d+(?:\.\d+)?)\]", "", raw_line).strip()
        if not matches or not lyric:
            continue
        for minute_text, second_text in matches:
            total_seconds = (int(minute_text) * 60) + float(second_text)
            parsed.append({"time": total_seconds, "text": lyric})
    return sorted(parsed, key=lambda item: float(item["time"]))


def build_song_payload_for_dir(
    music_dir: Path,
    base_url: str,
    song_title: str,
) -> tuple[dict[str, Any] | None, str | None]:
    song_dir = Path(music_dir) / song_title
    no_vocals_path = song_dir / "no_vocals.mp3"
    if not no_vocals_path.exists():
        return None, f"Missing instrumental file for '{song_title}': no_vocals.mp3"

    encoded_song_title = quote(song_title, safe="")
    instrumental_url = f"{base_url}/{encoded_song_title}/no_vocals.mp3"

    vocals_path = song_dir / "vocals.mp3"
    vocals_url = f"{base_url}/{encoded_song_title}/vocals.mp3" if vocals_path.exists() else None

    pitch_path = song_dir / "pitch.csv"
    pitch_url = f"{base_url}/{encoded_song_title}/pitch.csv" if pitch_path.exists() else None

    lyrics = parse_lrc_file_local(song_dir / "song.lrc")
    duration = _get_song_duration(song_dir)

    return {
        "title": song_title,
        "audioUrl": instrumental_url,
        "instrumentalUrl": instrumental_url,
        "vocalsUrl": vocals_url,
        "lyrics": lyrics,
        "pitchUrl": pitch_url,
        "duration": duration,
    }, None


def _read_template(name: str) -> str:
    return (_TEMPLATES_DIR / name).read_text(encoding="utf-8")


def _read_static(rel_path: str) -> str:
    return (_STATIC_DIR / rel_path).read_text(encoding="utf-8")


class KaraokeMediaServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[SimpleHTTPRequestHandler],
        sync_state: PlaybackSyncState,
        music_dir: Path,
        payload_builder: PayloadBuilder | None = None,
        debug_enabled: bool = DEBUG_ENABLED,
        audio_engine: Any | None = None,
    ) -> None:
        self.sync_state = sync_state
        self.music_dir = Path(music_dir)
        self.debug_enabled = debug_enabled
        self.audio_engine = audio_engine
        super().__init__(server_address, handler_cls)
        self.base_url = f"http://127.0.0.1:{self.server_port}"
        if payload_builder is None:
            self.payload_builder: PayloadBuilder = partial(
                build_song_payload_for_dir,
                self.music_dir,
                self.base_url,
            )
        else:
            self.payload_builder = payload_builder

        if self.audio_engine is not None:
            if hasattr(self.audio_engine, "set_payload_builder"):
                self.audio_engine.set_payload_builder(self.payload_builder)
            self.sync_state.add_listener(self.audio_engine.on_state_change)
            self.audio_engine.start()

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (10053, 10054):
            return
        super().handle_error(request, client_address)

    def shutdown_and_close(self) -> None:
        if self.audio_engine is not None:
            self.sync_state.remove_listener(self.audio_engine.on_state_change)
            try:
                self.audio_engine.close()
            except Exception:
                pass
        self.sync_state.close()
        self.shutdown()
        self.server_close()


class QuietMediaRequestHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True
        except OSError as exc:
            if getattr(exc, "winerror", None) in (10053, 10054):
                self.close_connection = True
                return
            raise

    @property
    def karaoke_server(self) -> KaraokeMediaServer:
        return self.server  # type: ignore[return-value]

    def _add_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def end_headers(self) -> None:
        self._add_cors_headers()
        super().end_headers()

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status_code: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            return None, "Invalid Content-Length"
        if length <= 0:
            return {}, None
        raw_body = self.rfile.read(length)
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"Invalid JSON: {exc}"
        if not isinstance(parsed, dict):
            return None, "JSON body must be an object"
        return parsed, None

    def _render_app_html(self) -> str:
        app_html = _read_template("app.html")
        control_sync_js = _read_static("js/control_sync.js")
        return (
            app_html
            .replace("__DEBUG_ENABLED__", str(bool(self.karaoke_server.debug_enabled)).lower())
            .replace("__CONTROL_SYNC_JS__", control_sync_js)
        )

    def _render_control_html(self) -> str:
        control_html = _read_template("control.html")
        control_sync_js = _read_static("js/control_sync.js")
        return (
            control_html
            .replace("__DEBUG_ENABLED__", str(bool(self.karaoke_server.debug_enabled)).lower())
            .replace("__CONTROL_SYNC_JS__", control_sync_js)
        )

    def _render_player_html(self) -> str:
        player_html = _read_template("player.html")
        shared_lyrics_js = _read_static("js/shared_lyrics.js")
        viewer_sync_js = _read_static("js/viewer_sync.js")
        return (
            player_html
            .replace("__DEBUG_ENABLED__", str(bool(self.karaoke_server.debug_enabled)).lower())
            .replace("__SHARED_LYRICS_JS__", shared_lyrics_js)
            .replace("__VIEWER_SYNC_JS__", viewer_sync_js)
        )

    def _handle_sse(self, query_params: dict[str, list[str]]) -> None:
        client_type = (query_params.get("client") or ["control"])[0]
        sync_state = self.karaoke_server.sync_state

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        sub_id, sub_queue = sync_state.subscribe(client_type)
        try:
            initial = sync_state.get_snapshot()
            initial_msg = f"event: state\ndata: {json.dumps(initial)}\n\n".encode("utf-8")
            self.wfile.write(initial_msg)
            self.wfile.flush()

            while not sync_state.is_closed():
                try:
                    event = sub_queue.get(timeout=5.0)
                except queue.Empty:
                    if sync_state.is_closed():
                        break
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue

                if event is None:
                    break
                event_type, data = event
                encoded = f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                self.wfile.write(encoded)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            sync_state.unsubscribe(sub_id)
            self.close_connection = True

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        query_params = parse_qs(parsed.query)

        if route in ("/", "/app"):
            self._send_html(200, self._render_app_html())
            return

        if route == "/control":
            self._send_html(200, self._render_control_html())
            return

        if route == "/api/songs":
            songs = _list_songs_metadata(self.karaoke_server.music_dir, self.karaoke_server.base_url)
            self._send_json(200, {"songs": songs})
            return

        if route == "/api/songs/details":
            song_id = (query_params.get("song") or [""])[0]
            if not song_id:
                self._send_json(400, {"error": "Missing 'song' query parameter"})
                return
            song_dir = (self.karaoke_server.music_dir / song_id).resolve()
            music_root = self.karaoke_server.music_dir.resolve()
            if music_root not in song_dir.parents or not song_dir.exists():
                self._send_json(404, {"error": "Song not found"})
                return
            meta = clean_song_metadata(song_dir.name)
            lrc_path = song_dir / "song.lrc"
            raw_lrc = lrc_path.read_text(encoding="utf-8", errors="ignore") if lrc_path.exists() else ""
            orig_audio = find_downloaded_audio(song_dir)
            encoded = quote(song_dir.name, safe="")
            self._send_json(200, {
                "id": song_dir.name,
                "title": meta["title"],
                "artist": meta["artist"],
                "display": meta["display"],
                "rawLrc": raw_lrc,
                "lyrics": parse_lrc_file_local(lrc_path),
                "hasStems": (song_dir / "vocals.mp3").exists() and (song_dir / "no_vocals.mp3").exists(),
                "hasPitch": (song_dir / "pitch.csv").exists(),
                "hasLyrics": lrc_path.exists(),
                "hasSourceAudio": orig_audio is not None,
                "sourceAudioUrl": f"{self.karaoke_server.base_url}/{encoded}/{quote(orig_audio.name, safe='')}" if orig_audio else None,
            })
            return

        if route == "/api/tasks":
            self._send_json(200, {"tasks": _get_tasks_snapshot()})
            return

        if route in ("/player", "/_karaoke_player.html"):
            self._send_html(200, self._render_player_html())
            return

        if route == "/api/state":
            self._send_json(200, self.karaoke_server.sync_state.get_snapshot())
            return

        if route == "/api/audio/devices":
            engine = self.karaoke_server.audio_engine
            if engine is not None:
                self._send_json(200, engine.list_devices())
            else:
                self._send_json(200, {
                    "hostApi": "Browser",
                    "platform": sys.platform,
                    "exclusiveSupported": False,
                    "inputs": [],
                    "outputs": [],
                })
            return

        if route == "/api/events":
            self._handle_sse(query_params)
            return

        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        sync_state = self.karaoke_server.sync_state
        payload_builder = self.karaoke_server.payload_builder

        body, err = self._read_json_body()
        if err is not None or body is None:
            self._send_json(400, {"error": err or "Invalid request body"})
            return

        if route == "/api/command":
            command = body.get("command")
            if not isinstance(command, str) or not command:
                self._send_json(400, {"error": "Missing 'command' string"})
                return

            if command == "play":
                snapshot = sync_state.play(payload_builder=payload_builder)
            elif command == "pause":
                pos = body.get("position")
                engine = self.karaoke_server.audio_engine
                if (
                    pos is None
                    and engine is not None
                    and sync_state.get_snapshot().get("audioMode") == "native"
                ):
                    pos = engine.get_position()
                snapshot = sync_state.pause(position=pos)
            elif command == "toggle":
                snapshot = sync_state.toggle_play_pause(payload_builder=payload_builder)
            elif command == "stop":
                snapshot = sync_state.stop()
            elif command == "seek":
                if "position" not in body:
                    self._send_json(400, {"error": "Missing 'position' for seek"})
                    return
                snapshot = sync_state.seek(body["position"])
            elif command == "next":
                auto_play = bool(body.get("autoPlay", True))
                snapshot = sync_state.next_song(payload_builder=payload_builder, auto_play=auto_play)
            elif command == "ended":
                snapshot = sync_state.song_ended(payload_builder=payload_builder)
            elif command == "load":
                song_title = body.get("songTitle") or body.get("songId")
                if not song_title:
                    self._send_json(400, {"error": "Missing 'songTitle' for load"})
                    return
                song_payload = body.get("song")
                if not isinstance(song_payload, dict):
                    song_payload, build_err = payload_builder(str(song_title))
                    if build_err or not song_payload:
                        self._send_json(400, {"error": build_err or f"Could not load '{song_title}'"})
                        return
                auto_play = bool(body.get("autoPlay", False))
                snapshot = sync_state.load_song(str(song_title), song_payload, auto_play=auto_play)
            elif command == "enqueue":
                song_title = body.get("songTitle") or body.get("songId")
                if not song_title:
                    self._send_json(400, {"error": "Missing 'songTitle' for enqueue"})
                    return
                ok, msg = sync_state.add_to_queue(str(song_title), payload_builder=payload_builder)
                snapshot = sync_state.get_snapshot()
                snapshot["ok"] = ok
                snapshot["message"] = msg
            elif command == "set_queue":
                new_queue = body.get("queue")
                if not isinstance(new_queue, list):
                    self._send_json(400, {"error": "Missing 'queue' list for set_queue"})
                    return
                snapshot = sync_state.set_queue([str(x) for x in new_queue])
            elif command == "remove_from_queue":
                song_title = body.get("songTitle") or body.get("songId")
                if not song_title:
                    self._send_json(400, {"error": "Missing 'songTitle' for remove_from_queue"})
                    return
                snapshot = sync_state.remove_from_queue(str(song_title))
            elif command == "set_confidence":
                if "value" not in body:
                    self._send_json(400, {"error": "Missing 'value' for set_confidence"})
                    return
                snapshot = sync_state.set_confidence_threshold(body["value"])
            elif command == "set_volumes":
                snapshot = sync_state.set_volumes(
                    instrumental=body.get("instrumental"),
                    vocals=body.get("vocals"),
                    mic=body.get("mic"),
                )
            elif command == "set_mic":
                in_dev = body["inputDevice"] if "inputDevice" in body else _UNSET
                out_dev = body["outputDevice"] if "outputDevice" in body else _UNSET
                if in_dev == "" or in_dev == "default":
                    in_dev = None
                if out_dev == "" or out_dev == "default":
                    out_dev = None
                exclusive_val = body.get("exclusive")
                snapshot = sync_state.set_mic_settings(
                    enabled=body.get("enabled"),
                    volume=body.get("volume"),
                    reverb=body.get("reverb"),
                    echo=body.get("echo"),
                    autotune=body.get("autotune"),
                    hpf=body.get("hpf"),
                    compressor=body.get("compressor"),
                    deesser=body.get("deesser"),
                    gate=body.get("gate"),
                    doubler=body.get("doubler"),
                    harmony=body.get("harmony"),
                    radio=body.get("radio"),
                    voice_fx=body.get("voiceFx"),
                    exclusive=exclusive_val,
                    input_device=in_dev,
                    output_device=out_dev,
                )
                engine = self.karaoke_server.audio_engine
                if engine is not None and (
                    "exclusive" in body or "inputDevice" in body or "outputDevice" in body
                ):
                    snapshot = engine.reconfigure(
                        input_device=in_dev,
                        output_device=out_dev,
                        exclusive=exclusive_val,
                    )
            elif command == "set_audio_mode":
                requested_mode = str(body.get("mode", "")).strip().lower()
                if requested_mode not in ("native", "browser"):
                    self._send_json(400, {"error": "mode must be 'native' or 'browser'"})
                    return
                engine = self.karaoke_server.audio_engine
                if requested_mode == "browser":
                    if engine is not None:
                        engine.close()
                    snapshot = sync_state.set_audio_engine_status(
                        mode="browser",
                        backend="Browser",
                        latency_ms=None,
                        exclusive_active=False,
                        has_input=False,
                        error=None,
                    )
                else:
                    if engine is None:
                        snapshot = sync_state.set_audio_engine_status(
                            mode="browser",
                            backend="Browser",
                            latency_ms=None,
                            exclusive_active=False,
                            has_input=False,
                            error="Native audio engine is unavailable.",
                        )
                    else:
                        snapshot = engine.reconfigure()
            elif command == "audio_blocked":
                snapshot = sync_state.report_audio_blocked()
            else:
                self._send_json(400, {"error": f"Unknown command: {command}"})
                return

            self._send_json(200, snapshot)
            return

        if route == "/api/songs/process":
            url = str(body.get("url") or "").strip()
            if not url:
                self._send_json(400, {"error": "Please enter a YouTube URL."})
                return
            if not is_youtube_url(url):
                self._send_json(400, {"error": "Please enter a valid YouTube video URL."})
                return
            task_id = _start_process_song_task(self.karaoke_server.music_dir, url)
            self._send_json(200, {"ok": True, "taskId": task_id, "tasks": _get_tasks_snapshot()})
            return

        if route == "/api/songs/reprocess":
            song_id = str(body.get("songId") or "").strip()
            target = str(body.get("target") or "").strip()
            if not song_id or target not in ("stems", "pitch", "lyrics", "ai-sync"):
                self._send_json(400, {"error": "Invalid songId or target"})
                return
            song_dir = (self.karaoke_server.music_dir / song_id).resolve()
            if self.karaoke_server.music_dir.resolve() not in song_dir.parents or not song_dir.exists():
                self._send_json(404, {"error": "Song not found"})
                return
            lrc_text = body.get("lrcText")
            task_id = _start_reprocess_task(
                self.karaoke_server.music_dir,
                song_id,
                target,
                lrc_text=str(lrc_text) if isinstance(lrc_text, str) else None,
            )
            self._send_json(200, {"ok": True, "taskId": task_id, "tasks": _get_tasks_snapshot()})
            return

        if route == "/api/songs/rename":
            song_id = str(body.get("songId") or "").strip()
            new_title = str(body.get("newTitle") or "").strip()
            if not song_id or not new_title:
                self._send_json(400, {"error": "Missing songId or newTitle"})
                return
            music_root = self.karaoke_server.music_dir.resolve()
            old_dir = (music_root / song_id).resolve()
            new_dir = (music_root / new_title).resolve()
            if music_root not in old_dir.parents or not old_dir.exists():
                self._send_json(404, {"error": "Song not found"})
                return
            if music_root not in new_dir.parents:
                self._send_json(400, {"error": "Invalid new title"})
                return
            if new_dir.exists() and new_dir != old_dir:
                self._send_json(409, {"error": "A song with that title already exists"})
                return
            try:
                old_dir.rename(new_dir)
                self._send_json(200, {"ok": True, "id": new_dir.name, "meta": clean_song_metadata(new_dir.name)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if route == "/api/songs/lyrics/search":
            query = str(body.get("query") or "").strip()
            if not query:
                self._send_json(400, {"error": "Missing search query"})
                return
            results = search_alternative_lyrics(query)
            self._send_json(200, {"results": results})
            return

        if route == "/api/songs/lyrics/save":
            song_id = str(body.get("songId") or "").strip()
            lrc_text = str(body.get("lrcText") or "")
            try:
                offset_seconds = float(body.get("offsetSeconds") or 0.0)
            except (TypeError, ValueError):
                offset_seconds = 0.0
            if not song_id:
                self._send_json(400, {"error": "Missing songId"})
                return
            song_dir = (self.karaoke_server.music_dir / song_id).resolve()
            if self.karaoke_server.music_dir.resolve() not in song_dir.parents or not song_dir.exists():
                self._send_json(404, {"error": "Song not found"})
                return
            adjusted = apply_offset_to_lrc(lrc_text, offset_seconds)
            lrc_path = song_dir / "song.lrc"
            lrc_path.write_text(adjusted, encoding="utf-8")
            parsed = parse_lrc_file_local(lrc_path)
            sync_state.update_song_lyrics(song_dir.name, parsed)
            self._send_json(200, {"ok": True, "rawLrc": adjusted, "lyrics": parsed})
            return

        if route == "/api/tasks/dismiss":
            task_id = str(body.get("taskId") or "").strip()
            if task_id:
                _remove_task(task_id)
            self._send_json(200, {"ok": True, "tasks": _get_tasks_snapshot()})
            return

        if route == "/api/sync_time":
            snapshot = sync_state.report_audio_time(
                position=body.get("position", 0.0),
                duration=body.get("duration"),
                is_playing=body.get("isPlaying"),
            )
            self._send_json(200, snapshot)
            return

        if route == "/api/viewer/ack":
            snapshot = sync_state.viewer_ack(body.get("version", 0))
            self._send_json(200, snapshot)
            return

        if route == "/api/viewer/heartbeat":
            snapshot = sync_state.viewer_heartbeat(ack_version=body.get("version"))
            self._send_json(200, snapshot)
            return

        if route == "/api/viewer/closed":
            snapshot = sync_state.viewer_closed()
            self._send_json(200, snapshot)
            return

        self._send_json(404, {"error": f"Unknown endpoint: {route}"})

    def send_head(self):
        path = self.translate_path(self.path)
        f = None
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None

        ctype = self.guess_type(path)
        fs = os.fstat(f.fileno())
        size = int(fs.st_size)

        range_header = self.headers.get("Range", "")
        if range_header.startswith("bytes="):
            ranges = range_header.replace("bytes=", "").split("-")
            start = int(ranges[0]) if ranges[0] else 0
            end = int(ranges[1]) if len(ranges) > 1 and ranges[1] else size - 1
            start = max(0, min(start, max(0, size - 1)))
            end = max(start, min(end, max(0, size - 1)))
            length = max(0, end - start + 1)

            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()

            f.seek(start)
            self.range_limit = length
            return f

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
        self.end_headers()
        self.range_limit = size
        return f

    def copyfile(self, source, outputfile) -> None:
        try:
            if hasattr(self, "range_limit"):
                left = self.range_limit
                while left > 0:
                    chunk_size = min(64 * 1024, left)
                    buf = source.read(chunk_size)
                    if not buf:
                        break
                    outputfile.write(buf)
                    left -= len(buf)
            else:
                super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def log_message(self, format: str, *args: object) -> None:
        pass

    def log_error(self, format: str, *args: object) -> None:
        pass


def create_media_server(
    music_dir: Path,
    sync_state: PlaybackSyncState,
    payload_builder: PayloadBuilder | None = None,
    port: int = 0,
    debug_enabled: bool = DEBUG_ENABLED,
    audio_engine: Any | None = None,
) -> KaraokeMediaServer:
    resolved_dir = Path(music_dir).resolve()
    handler_cls = partial(QuietMediaRequestHandler, directory=str(resolved_dir))
    return KaraokeMediaServer(
        ("127.0.0.1", port),
        handler_cls,
        sync_state=sync_state,
        music_dir=resolved_dir,
        payload_builder=payload_builder,
        debug_enabled=debug_enabled,
        audio_engine=audio_engine,
    )


def ensure_media_server() -> str:
    global _MEDIA_SERVER, _MEDIA_SERVER_THREAD

    with _SERVER_LOCK:
        if _MEDIA_SERVER is None:
            sync_state = get_sync_state()
            audio_engine: Any | None = None
            try:
                from core.audio_engine import NativeAudioEngine
                audio_engine = NativeAudioEngine(
                    music_dir=MUSIC_DIR,
                    sync_state=sync_state,
                    use_subprocess=True,
                )
            except Exception:
                audio_engine = None

            _MEDIA_SERVER = create_media_server(
                music_dir=MUSIC_DIR,
                sync_state=sync_state,
                port=0,
                debug_enabled=DEBUG_ENABLED,
                audio_engine=audio_engine,
            )
            _MEDIA_SERVER_THREAD = threading.Thread(target=_MEDIA_SERVER.serve_forever, daemon=True)
            _MEDIA_SERVER_THREAD.start()

    return _MEDIA_SERVER.base_url
