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
from core.sync_state import _UNSET, PayloadBuilder, PlaybackSyncState, get_sync_state

_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
_STATIC_DIR = Path(__file__).resolve().parent.parent.parent.parent / "static"

_MEDIA_SERVER: KaraokeMediaServer | None = None
_MEDIA_SERVER_THREAD: threading.Thread | None = None
_SERVER_LOCK = threading.Lock()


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

    return {
        "title": song_title,
        "audioUrl": instrumental_url,
        "instrumentalUrl": instrumental_url,
        "vocalsUrl": vocals_url,
        "lyrics": lyrics,
        "pitchUrl": pitch_url,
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

        if route == "/control":
            self._send_html(200, self._render_control_html())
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
