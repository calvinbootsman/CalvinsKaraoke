import sys
import threading
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "calvinskaraoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.file_utils import apply_offset_to_lrc
from core.sync_state import PlaybackSyncState


def _fake_payload_builder(title: str):
    return {
        "title": title,
        "audioUrl": f"http://127.0.0.1:9999/{title}/no_vocals.mp3",
        "instrumentalUrl": f"http://127.0.0.1:9999/{title}/no_vocals.mp3",
        "vocalsUrl": f"http://127.0.0.1:9999/{title}/vocals.mp3",
        "pitchUrl": f"http://127.0.0.1:9999/{title}/pitch.csv",
        "lyrics": [{"time": 0.0, "text": f"Lyrics for {title}"}],
        "duration": 180.0,
    }, None


class FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestPlaybackSyncState(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(1000.0)
        self.state = PlaybackSyncState(clock=self.clock)

    def test_initial_idle_snapshot(self) -> None:
        snap = self.state.get_snapshot()
        self.assertEqual(snap["version"], 0)
        self.assertEqual(snap["songVersion"], 0)
        self.assertEqual(snap["seekVersion"], 0)
        self.assertEqual(snap["status"], "idle")
        self.assertFalse(snap["isPlaying"])
        self.assertIsNone(snap["songId"])
        self.assertIsNone(snap["song"])
        self.assertEqual(snap["position"], 0.0)
        self.assertEqual(snap["effectivePosition"], 0.0)
        self.assertEqual(snap["queue"], [])
        self.assertFalse(snap["viewerConnected"])
        self.assertEqual(snap["viewerAckVersion"], 0)
        self.assertFalse(snap["audioBlocked"])
        self.assertEqual(snap["confidenceThreshold"], 0.5)

    def test_add_to_queue_loads_first_song_paused_and_queues_second(self) -> None:
        ok, msg = self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        self.assertTrue(ok)
        self.assertIn("Song A", msg)
        snap = self.state.get_snapshot()
        self.assertEqual(snap["songId"], "Song A")
        self.assertEqual(snap["status"], "paused")
        self.assertFalse(snap["isPlaying"])
        self.assertEqual(snap["position"], 0.0)
        self.assertEqual(snap["songVersion"], 1)
        self.assertEqual(snap["queue"], [])

        ok2, _ = self.state.add_to_queue("Song B", payload_builder=_fake_payload_builder)
        self.assertTrue(ok2)
        snap2 = self.state.get_snapshot()
        self.assertEqual(snap2["songId"], "Song A")
        self.assertEqual(snap2["songVersion"], 1)
        self.assertEqual(snap2["queue"], ["Song B"])

        # Duplicates ignored
        ok_dup, _ = self.state.add_to_queue("Song B", payload_builder=_fake_payload_builder)
        self.assertFalse(ok_dup)
        self.assertEqual(self.state.get_snapshot()["queue"], ["Song B"])

    def test_play_pause_toggle_regression(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        snap = self.state.toggle_play_pause(payload_builder=_fake_payload_builder)
        self.assertEqual(snap["status"], "playing")
        self.assertTrue(snap["isPlaying"])

        self.clock.advance(5.5)
        self.assertAlmostEqual(self.state.effective_position(), 5.5, places=3)

        # Toggle pauses and commits effective position (old bug flipped is_playing before calling pause_action!)
        snap_paused = self.state.toggle_play_pause(payload_builder=_fake_payload_builder)
        self.assertEqual(snap_paused["status"], "paused")
        self.assertFalse(snap_paused["isPlaying"])
        self.assertAlmostEqual(snap_paused["position"], 5.5, places=3)

        # Time does not advance while paused
        self.clock.advance(10.0)
        self.assertAlmostEqual(self.state.effective_position(), 5.5, places=3)

        # Resume continues from 5.5
        snap_resumed = self.state.toggle_play_pause(payload_builder=_fake_payload_builder)
        self.assertEqual(snap_resumed["status"], "playing")
        self.assertAlmostEqual(snap_resumed["position"], 5.5, places=3)
        self.clock.advance(2.0)
        self.assertAlmostEqual(self.state.effective_position(), 7.5, places=3)

    def test_stop_resets_position_and_bumps_seek_version(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        self.state.play(payload_builder=_fake_payload_builder)
        self.clock.advance(12.0)
        before_seek = self.state.get_snapshot()["seekVersion"]
        before_song = self.state.get_snapshot()["songVersion"]

        stopped = self.state.stop()
        self.assertEqual(stopped["status"], "stopped")
        self.assertFalse(stopped["isPlaying"])
        self.assertEqual(stopped["position"], 0.0)
        self.assertEqual(stopped["songId"], "Song A")
        self.assertEqual(stopped["songVersion"], before_song)
        self.assertEqual(stopped["seekVersion"], before_seek + 1)

    def test_seek_preserves_play_pause_and_clamps(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        before_song = self.state.get_snapshot()["songVersion"]
        before_seek = self.state.get_snapshot()["seekVersion"]

        # Seek while paused stays paused
        s1 = self.state.seek(42.5)
        self.assertEqual(s1["status"], "paused")
        self.assertAlmostEqual(s1["position"], 42.5, places=3)
        self.assertEqual(s1["seekVersion"], before_seek + 1)
        self.assertEqual(s1["songVersion"], before_song)

        # Seek while playing stays playing
        self.state.play()
        s2 = self.state.seek(90.0)
        self.assertEqual(s2["status"], "playing")
        self.assertAlmostEqual(s2["position"], 90.0, places=3)
        self.clock.advance(3.0)
        self.assertAlmostEqual(self.state.effective_position(), 93.0, places=3)

        # Clamps negative and > duration
        s3 = self.state.seek(-15.0)
        self.assertEqual(s3["position"], 0.0)
        s4 = self.state.seek(999.0)
        self.assertEqual(s4["position"], 180.0)

        # Seek while stopped becomes paused at target
        self.state.stop()
        s5 = self.state.seek(25.0)
        self.assertEqual(s5["status"], "paused")
        self.assertAlmostEqual(s5["position"], 25.0, places=3)

    def test_next_song_and_song_ended(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        self.state.add_to_queue("Song B", payload_builder=_fake_payload_builder)
        self.state.play()

        snap = self.state.next_song(payload_builder=_fake_payload_builder, auto_play=True)
        self.assertEqual(snap["songId"], "Song B")
        self.assertEqual(snap["status"], "playing")
        self.assertEqual(snap["queue"], [])

        # Queue empty: next_song is a safe no-op
        same = self.state.next_song(payload_builder=_fake_payload_builder, auto_play=True)
        self.assertEqual(same["songId"], "Song B")

        # Song ended with empty queue stops cleanly at 0.0
        ended = self.state.song_ended(payload_builder=_fake_payload_builder)
        self.assertEqual(ended["status"], "stopped")
        self.assertEqual(ended["position"], 0.0)
        self.assertEqual(ended["songId"], "Song B")

    def test_audio_blocked_reverts_to_paused_and_clears_on_play(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        self.state.play()
        self.clock.advance(1.5)

        blocked = self.state.report_audio_blocked()
        self.assertEqual(blocked["status"], "paused")
        self.assertFalse(blocked["isPlaying"])
        self.assertTrue(blocked["audioBlocked"])
        self.assertAlmostEqual(blocked["position"], 1.5, places=3)

        recovered = self.state.play()
        self.assertEqual(recovered["status"], "playing")
        self.assertFalse(recovered["audioBlocked"])

    def test_confidence_and_volumes_do_not_bump_song_or_seek_version(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        before = self.state.get_snapshot()

        c = self.state.set_confidence_threshold(1.8)
        self.assertEqual(c["confidenceThreshold"], 1.0)
        self.assertEqual(c["songVersion"], before["songVersion"])
        self.assertEqual(c["seekVersion"], before["seekVersion"])

        v = self.state.set_volumes(instrumental=-0.2, vocals=0.65)
        self.assertEqual(v["instrumentalVolume"], 0.0)
        self.assertEqual(v["vocalsVolume"], 0.65)
        self.assertEqual(v["songVersion"], before["songVersion"])
        self.assertEqual(v["seekVersion"], before["seekVersion"])

    def test_viewer_lifecycle_and_ack(self) -> None:
        sub_id, q = self.state.subscribe("viewer")
        snap = self.state.get_snapshot()
        self.assertTrue(snap["viewerConnected"])
        evt_type, evt_data = q.get_nowait()
        self.assertEqual(evt_type, "state")
        self.assertTrue(evt_data["viewerConnected"])

        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        target_v = self.state.get_snapshot()["version"]
        acked = self.state.viewer_ack(target_v)
        self.assertEqual(acked["viewerAckVersion"], target_v)

        # Older ack does not regress ack version
        acked_old = self.state.viewer_ack(1)
        self.assertEqual(acked_old["viewerAckVersion"], target_v)

        self.state.unsubscribe(sub_id)
        self.assertFalse(self.state.get_snapshot()["viewerConnected"])

        # Heartbeat revives viewerConnected; explicit close clears it immediately
        self.state.viewer_heartbeat()
        self.assertTrue(self.state.get_snapshot()["viewerConnected"])
        self.state.viewer_closed()
        self.assertFalse(self.state.get_snapshot()["viewerConnected"])

    def test_update_song_lyrics_updates_loaded_song_without_reloading(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        self.state.play()
        self.clock.advance(12.5)
        before = self.state.get_snapshot()

        # Different song title is a safe no-op
        unchanged = self.state.update_song_lyrics("Song B", [{"time": 99.0, "text": "Wrong song"}])
        self.assertEqual(unchanged["version"], before["version"])
        self.assertEqual(unchanged["lyricsVersion"], before["lyricsVersion"])
        self.assertEqual(unchanged["song"]["lyrics"], before["song"]["lyrics"])

        # Loaded song updates lyrics and bumps lyricsVersion without bumping songVersion/seekVersion
        new_lyrics = [{"time": 2.5, "text": "Shifted line"}]
        updated = self.state.update_song_lyrics("Song A", new_lyrics)
        self.assertEqual(updated["song"]["lyrics"], new_lyrics)
        self.assertEqual(updated["lyricsVersion"], before["lyricsVersion"] + 1)
        self.assertEqual(updated["version"], before["version"] + 1)
        self.assertEqual(updated["songVersion"], before["songVersion"])
        self.assertEqual(updated["seekVersion"], before["seekVersion"])
        self.assertEqual(updated["status"], "playing")
        self.assertGreaterEqual(updated["effectivePosition"], 12.5)

    def test_apply_offset_to_lrc(self) -> None:
        self.assertEqual(apply_offset_to_lrc("[00:10.00] Hello", 0.0), "[00:10.00] Hello")
        self.assertEqual(apply_offset_to_lrc("[00:10.00] Hello\n[1:05.50] World", 2.5), "[00:12.50] Hello\n[01:08.00] World")
        # Negative offset clamps at 00:00.00
        self.assertEqual(apply_offset_to_lrc("[00:03.00] Early\n[00:10.00] Later", -5.0), "[00:00.00] Early\n[00:05.00] Later")
        # Rounding across minute boundary never produces [00:60.00]
        self.assertEqual(apply_offset_to_lrc("[00:59.999] Edge", 0.001), "[01:00.00] Edge")
        self.assertEqual(apply_offset_to_lrc("[00:59.499] Edge", 0.5), "[01:00.00] Edge")

    def test_concurrent_mutations_are_thread_safe(self) -> None:
        self.state.add_to_queue("Song A", payload_builder=_fake_payload_builder)
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                for i in range(50):
                    if idx % 3 == 0:
                        self.state.toggle_play_pause()
                    elif idx % 3 == 1:
                        self.state.seek(float(i))
                    else:
                        self.state.set_confidence_threshold((i % 10) / 10.0)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        snap = self.state.get_snapshot()
        self.assertIn(snap["status"], ("playing", "paused"))
        self.assertGreater(snap["version"], 100)


if __name__ == "__main__":
    unittest.main()
