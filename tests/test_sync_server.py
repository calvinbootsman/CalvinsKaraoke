import contextlib
import io
import json
import re
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "calvinskaraoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.server import create_media_server
from core.sync_state import PlaybackSyncState


def _http_get(url: str, headers: dict[str, str] | None = None):
    req = Request(url, headers=headers or {})
    return urlopen(req, timeout=5)


def _http_post_json(url: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class _SseReader:
    def __init__(self, url: str) -> None:
        self.url = url
        self.events: list[tuple[str, dict]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._resp = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            self._resp = _http_get(self.url)
            event_type = "message"
            data_lines: list[str] = []
            while not self._stop.is_set():
                raw = self._resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="ignore").rstrip("\r\n")
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
                elif line == "":
                    if data_lines:
                        try:
                            payload = json.loads("\n".join(data_lines))
                            with self._lock:
                                self.events.append((event_type, payload))
                        except json.JSONDecodeError:
                            pass
                    event_type = "message"
                    data_lines = []
        except Exception:
            pass

    def wait_for(self, predicate, timeout: float = 3.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                for evt in self.events:
                    if predicate(evt):
                        return evt
            time.sleep(0.02)
        return None

    def close(self) -> None:
        self._stop.set()
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
        self._thread.join(timeout=2.0)


class TestSyncServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.music_dir = Path(self.tmp_dir.name)

        for song in ("Song One", "Song Two"):
            sdir = self.music_dir / song
            sdir.mkdir(parents=True)
            (sdir / "no_vocals.mp3").write_bytes(b"FAKE_INST_" * 20)
            (sdir / "vocals.mp3").write_bytes(b"FAKE_VOC_" * 20)
            (sdir / "song.lrc").write_text("[00:00.00]Hello\n[00:05.00]World\n", encoding="utf-8")
            (sdir / "pitch.csv").write_text("time,frequency,confidence\n0.0,440.0,0.9\n1.0,493.88,0.95\n", encoding="utf-8")

        self.sync_state = PlaybackSyncState()
        self.server = create_media_server(
            music_dir=self.music_dir,
            sync_state=self.sync_state,
            port=0,
            debug_enabled=False,
        )
        self.base_url = self.server.base_url
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown_and_close()
        self.server_thread.join(timeout=2.0)
        self.tmp_dir.cleanup()

    def test_control_and_player_html_have_no_unreplaced_tokens(self) -> None:
        for route in ("/control", "/player"):
            with _http_get(f"{self.base_url}{route}") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("<!doctype html>", html.lower())
                unreplaced = re.findall(r"__[A-Z0-9_]+__", html)
                self.assertEqual(unreplaced, [], f"Unreplaced tokens in {route}: {unreplaced}")

    def test_range_media_serving_with_cors(self) -> None:
        url = f"{self.base_url}/Song%20One/no_vocals.mp3"
        with _http_get(url, headers={"Range": "bytes=0-15"}) as resp:
            self.assertEqual(resp.status, 206)
            self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")
            self.assertEqual(resp.headers.get("Accept-Ranges"), "bytes")
            data = resp.read()
            self.assertEqual(len(data), 16)
            self.assertEqual(data, b"FAKE_INST_FAKE_I")

    def test_command_lifecycle_over_http(self) -> None:
        with _http_get(f"{self.base_url}/api/state") as resp:
            initial = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(initial["status"], "idle")

        status, s1 = _http_post_json(f"{self.base_url}/api/command", {"command": "enqueue", "songTitle": "Song One"})
        self.assertEqual(status, 200)
        self.assertEqual(s1["songId"], "Song One")
        self.assertEqual(s1["status"], "paused")

        _, s2 = _http_post_json(f"{self.base_url}/api/command", {"command": "enqueue", "songTitle": "Song Two"})
        self.assertEqual(s2["queue"], ["Song Two"])

        _, s3 = _http_post_json(f"{self.base_url}/api/command", {"command": "play"})
        self.assertEqual(s3["status"], "playing")

        _, s4 = _http_post_json(f"{self.base_url}/api/command", {"command": "seek", "position": 33.5})
        self.assertEqual(s4["status"], "playing")
        self.assertAlmostEqual(s4["position"], 33.5, places=2)

        _, s5 = _http_post_json(f"{self.base_url}/api/command", {"command": "pause"})
        self.assertEqual(s5["status"], "paused")

        _, s6 = _http_post_json(f"{self.base_url}/api/command", {"command": "set_confidence", "value": 0.75})
        self.assertAlmostEqual(s6["confidenceThreshold"], 0.75, places=2)

        _, s7 = _http_post_json(f"{self.base_url}/api/command", {"command": "set_volumes", "instrumental": 0.8, "vocals": 0.4})
        self.assertAlmostEqual(s7["instrumentalVolume"], 0.8, places=2)
        self.assertAlmostEqual(s7["vocalsVolume"], 0.4, places=2)

        _, s8 = _http_post_json(f"{self.base_url}/api/command", {"command": "next", "autoPlay": True})
        self.assertEqual(s8["songId"], "Song Two")
        self.assertEqual(s8["queue"], [])

        _, s9 = _http_post_json(f"{self.base_url}/api/command", {"command": "ended"})
        self.assertEqual(s9["status"], "stopped")
        self.assertEqual(s9["position"], 0.0)

    def test_sse_sync_viewer_connect_command_ack_disconnect_and_reopen(self) -> None:
        control_sse = _SseReader(f"{self.base_url}/api/events?client=control")
        control_sse.start()
        self.assertIsNotNone(control_sse.wait_for(lambda e: e[0] == "state"))

        viewer_sse = _SseReader(f"{self.base_url}/api/events?client=viewer")
        viewer_sse.start()
        self.assertIsNotNone(control_sse.wait_for(lambda e: e[0] == "state" and e[1].get("viewerConnected") is True))

        _, loaded = _http_post_json(f"{self.base_url}/api/command", {"command": "enqueue", "songTitle": "Song One"})
        _, playing = _http_post_json(f"{self.base_url}/api/command", {"command": "play"})
        evt = viewer_sse.wait_for(lambda e: e[0] == "state" and e[1].get("version") == playing["version"])
        self.assertIsNotNone(evt)
        self.assertEqual(evt[1]["songId"], "Song One")
        self.assertEqual(evt[1]["status"], "playing")

        _http_post_json(f"{self.base_url}/api/viewer/ack", {"version": playing["version"]})
        ack_evt = control_sse.wait_for(lambda e: e[1].get("viewerAckVersion") == playing["version"])
        self.assertIsNotNone(ack_evt)

        _http_post_json(f"{self.base_url}/api/command", {"command": "seek", "position": 22.0})
        _http_post_json(f"{self.base_url}/api/command", {"command": "set_confidence", "value": 0.65})

        # Updating lyrics for the currently loaded song pushes updated timings over SSE
        shifted = [{"time": 3.5, "text": "Hello"}, {"time": 8.5, "text": "World"}]
        lyrics_snap = self.sync_state.update_song_lyrics("Song One", shifted)
        lyrics_evt = viewer_sse.wait_for(
            lambda e: e[0] == "state" and e[1].get("lyricsVersion") == lyrics_snap["lyricsVersion"]
        )
        self.assertIsNotNone(lyrics_evt)
        self.assertEqual(lyrics_evt[1]["song"]["lyrics"], shifted)

        # Disconnect viewer -> control notified
        viewer_sse.close()
        _http_post_json(f"{self.base_url}/api/viewer/closed", {})
        disc_evt = control_sse.wait_for(lambda e: e[0] == "state" and e[1].get("viewerConnected") is False)
        self.assertIsNotNone(disc_evt)

        # Late-joining / reopened viewer receives full hydrated state immediately
        reopened = _SseReader(f"{self.base_url}/api/events?client=viewer")
        reopened.start()
        init_evt = reopened.wait_for(lambda e: e[0] == "state")
        self.assertIsNotNone(init_evt)
        self.assertEqual(init_evt[1]["songId"], "Song One")
        self.assertEqual(init_evt[1]["status"], "playing")
        self.assertGreaterEqual(init_evt[1]["effectivePosition"], 22.0)
        self.assertAlmostEqual(init_evt[1]["confidenceThreshold"], 0.65, places=2)

        reopened.close()
        control_sse.close()

    def test_abrupt_client_disconnect_produces_no_stderr_traceback(self) -> None:
        buf = io.StringIO()
        port = self.server.server_port
        with contextlib.redirect_stderr(buf):
            for _ in range(3):
                sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                sock.sendall(b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n")
                sock.recv(4096)
                # Force TCP RST (simulates WinError 10054 when browser closes keep-alive tab)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                sock.close()
            time.sleep(0.15)
        self.assertEqual(buf.getvalue(), "", f"Unexpected stderr output: {buf.getvalue()}")


if __name__ == "__main__":
    unittest.main()
