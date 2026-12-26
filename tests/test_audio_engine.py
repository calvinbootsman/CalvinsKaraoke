import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.request import Request, urlopen

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "calvinskaraoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.audio_engine import (
    NativeAudioEngine,
    _LoadedTrack,
    _MicBridgeRing,
    detect_pitch_hz,
    frequency_to_note,
    select_preferred_host_api,
    soft_limit,
)
from core.server import create_media_server
from core.sync_state import PlaybackSyncState


class _FakeStream:
    def __init__(self, *, latency, **kwargs):
        self.latency = latency
        self.kwargs = kwargs
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


class _FakeWasapiSettings:
    def __init__(self, exclusive=False, auto_convert=False):
        self.exclusive = exclusive
        self.auto_convert = auto_convert


class _FakeSoundDevice:
    WasapiSettings = _FakeWasapiSettings

    def __init__(self, hostapis, devices, fail_exclusive=False, fail_duplex=False,
                 rejected_blocks=(), reject_mono=False):
        self._hostapis = hostapis
        self._devices = devices
        self._fail_exclusive = fail_exclusive
        self._fail_duplex = fail_duplex
        self._rejected_blocks = rejected_blocks
        self._reject_mono = reject_mono
        self.open_attempts = []
        self.requests = []

    def query_hostapis(self):
        return self._hostapis

    def query_devices(self):
        return self._devices

    def Stream(self, **kwargs):
        self.requests.append(("duplex", dict(kwargs)))
        extra = kwargs.get("extra_settings")
        excl = bool(getattr(extra, "exclusive", False))
        self.open_attempts.append(("duplex", excl, kwargs.get("samplerate"), kwargs.get("blocksize")))
        if self._fail_duplex:
            raise RuntimeError("duplex failed")
        if excl and self._fail_exclusive:
            raise RuntimeError("exclusive mode rejected")
        kwargs.pop("latency", None)
        return _FakeStream(latency=(0.003, 0.004) if excl else (0.010, 0.012), **kwargs)

    def InputStream(self, **kwargs):
        self.requests.append(("input", dict(kwargs)))
        extra = kwargs.get("extra_settings")
        excl = bool(getattr(extra, "exclusive", False))
        self.open_attempts.append(("input", excl, kwargs.get("samplerate"), kwargs.get("blocksize")))
        if self._fail_duplex:
            raise RuntimeError("input failed")
        if excl and self._fail_exclusive:
            raise RuntimeError("exclusive input rejected")
        if kwargs.get("blocksize") in self._rejected_blocks:
            raise RuntimeError("buffer size rejected")
        if self._reject_mono and kwargs.get("channels") == 1:
            raise RuntimeError("device requires stereo input")
        kwargs.pop("latency", None)
        return _FakeStream(latency=0.003 if excl else 0.010, **kwargs)

    def OutputStream(self, **kwargs):
        self.requests.append(("output", dict(kwargs)))
        extra = kwargs.get("extra_settings")
        excl = bool(getattr(extra, "exclusive", False))
        self.open_attempts.append(("output", excl, kwargs.get("samplerate"), kwargs.get("blocksize")))
        if excl and self._fail_exclusive:
            raise RuntimeError("exclusive output rejected")
        if kwargs.get("blocksize") in self._rejected_blocks:
            raise RuntimeError("buffer size rejected")
        kwargs.pop("latency", None)
        return _FakeStream(latency=0.004 if excl else 0.012, **kwargs)


def _http_get_json(url: str):
    with urlopen(Request(url), timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict):
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestAudioDsp(unittest.TestCase):
    def test_soft_limit_linear_and_clamped(self) -> None:
        quiet = np.array([-0.5, 0.0, 0.5, 0.84], dtype=np.float32)
        np.testing.assert_allclose(soft_limit(quiet), quiet, atol=1e-6)

        loud = np.array([-5.0, -1.5, 1.5, 5.0], dtype=np.float32)
        out = soft_limit(loud)
        self.assertTrue(np.all(np.abs(out) < 1.0))
        self.assertTrue(np.all(np.abs(out) > 0.85))
        np.testing.assert_allclose(out[:2], -out[3:1:-1], atol=1e-6)

    def test_detect_pitch_and_note(self) -> None:
        sr = 48000
        t = np.arange(2048, dtype=np.float32) / sr

        rms, freq, note = detect_pitch_hz(np.zeros(2048, dtype=np.float32), sr)
        self.assertEqual(rms, 0.0)
        self.assertEqual(freq, 0.0)
        self.assertEqual(note, "")

        a4 = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        rms, freq, note = detect_pitch_hz(a4, sr)
        self.assertGreater(rms, 0.1)
        self.assertAlmostEqual(freq, 440.0, delta=3.0)
        self.assertEqual(note, "A4")

        c4 = 0.2 * np.sin(2.0 * np.pi * 261.63 * t).astype(np.float32)
        _, freq_c4, note_c4 = detect_pitch_hz(c4, sr)
        self.assertAlmostEqual(freq_c4, 261.63, delta=3.0)
        self.assertEqual(note_c4, "C4")
        self.assertEqual(frequency_to_note(0.0), "")


class TestNativeAudioEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.music_dir = Path(self.tmp_dir.name)
        self.sync_state = PlaybackSyncState()

    def tearDown(self) -> None:
        self.sync_state.close()
        self.tmp_dir.cleanup()

    def test_dc_blocker_removes_dc_and_preserves_voice(self) -> None:
        engine = NativeAudioEngine(
            music_dir=self.music_dir,
            sync_state=self.sync_state,
            sd_module=None,
        )
        sr = 48000
        # Feed constant 0.05 DC offset -> should decay well below 0.005 after ~2000 samples
        dc_in = np.full(2048, 0.05, dtype=np.float32)
        dc_out = engine.filter_mic_dc(dc_in)
        self.assertLess(abs(float(np.mean(dc_out[-256:]))), 0.002)

        # Reset filter state and feed 440 Hz tone -> should preserve >95% amplitude
        engine._mic_hp_zi = np.zeros(1, dtype=np.float32)
        t = np.arange(4096, dtype=np.float32) / sr
        tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        tone_out = engine.filter_mic_dc(tone)
        in_rms = float(np.sqrt(np.mean(tone[-2048:] ** 2)))
        out_rms = float(np.sqrt(np.mean(tone_out[-2048:] ** 2)))
        self.assertGreater(out_rms / in_rms, 0.95)

    def test_mic_bridge_ring_push_pop_and_drift_clamp(self) -> None:
        # Priming returns zeros until target_fill samples are buffered
        ring = _MicBridgeRing(capacity=1024, target_fill=128)
        ring.push(np.arange(1, 65, dtype=np.float32))
        np.testing.assert_allclose(ring.pop(64), np.zeros(64, dtype=np.float32))
        self.assertFalse(ring._primed)

        # Once primed, steady-state FIFO reads cleanly with 0 underflows/overflows
        ring.push(np.arange(65, 193, dtype=np.float32))  # total 192 >= target 128 -> starts at 192-128+1 = 65
        first = ring.pop(64)
        np.testing.assert_allclose(first, np.arange(65, 129, dtype=np.float32))
        self.assertTrue(ring._primed)
        self.assertEqual(ring.underflows, 0)
        self.assertEqual(ring.overflows, 0)

        # Wrap-around FIFO ordering across ring capacity
        ring = _MicBridgeRing(capacity=256, target_fill=128)
        ring.push(np.arange(1, 129, dtype=np.float32))
        np.testing.assert_allclose(ring.pop(64), np.arange(1, 65, dtype=np.float32))
        ring.push(np.arange(129, 321, dtype=np.float32))  # wraps past 256
        popped_wrap = ring.pop(64)
        np.testing.assert_allclose(popped_wrap, np.arange(65, 129, dtype=np.float32))
        self.assertEqual(ring.underflows, 0)

        # Partial underflow fades out remaining samples gently and pads zeros
        ring = _MicBridgeRing(capacity=1024, target_fill=128)
        ring.push(np.ones(128, dtype=np.float32))
        _ = ring.pop(64)
        _ = ring.pop(48)  # 16 samples left
        uf_out = ring.pop(64)
        self.assertEqual(ring.underflows, 1)
        self.assertAlmostEqual(float(uf_out[0]), 1.0, places=4)
        self.assertAlmostEqual(float(uf_out[15]), 0.0, places=4)
        np.testing.assert_allclose(uf_out[16:], 0.0, atol=1e-6)
        # Even a partial underflow re-primes, so small batches do not keep stuttering.
        self.assertFalse(ring._primed)
        ring.push(np.ones(64, dtype=np.float32))
        _ = ring.pop(64)
        self.assertEqual(ring.underflows, 1)
        self.assertFalse(ring._primed)
        ring.push(np.ones(64, dtype=np.float32))
        np.testing.assert_allclose(ring.pop(64), 1.0, atol=1e-6)
        self.assertTrue(ring._primed)

        # Overflow guard clamps extreme excess back to target_fill
        ring = _MicBridgeRing(capacity=4096, target_fill=128)
        ring.push(np.arange(1, 2001, dtype=np.float32))
        _ = ring.pop(64)  # primes to target_fill=128
        ring.push(np.arange(2001, 3501, dtype=np.float32))  # avail > 1024 -> overflow clamp
        _ = ring.pop(64)
        self.assertEqual(ring.overflows, 1)
        self.assertLessEqual(ring._write_idx - ring._read_idx, 256)

        # EMA drift servo gently consumes frames+1 when avg fill sits above target+deadband
        ring = _MicBridgeRing(capacity=2048, target_fill=128)
        ring.push(np.linspace(0.0, 1.0, 128, dtype=np.float32))
        _ = ring.pop(64)
        ring.push(np.linspace(0.0, 1.0, 400, dtype=np.float32))
        ring._avg_avail = 300.0
        before_r = ring._read_idx
        out = ring.pop(64)
        self.assertEqual(len(out), 64)
        self.assertEqual(ring._read_idx - before_r, 65)

    def test_callback_mixing_mute_seek_and_mono_centering(self) -> None:
        engine = NativeAudioEngine(
            music_dir=self.music_dir,
            sync_state=self.sync_state,
            sd_module=None,
        )
        frames = 128
        inst = np.full((256, 2), 0.2, dtype=np.float32)
        voc = np.full((256, 2), 0.1, dtype=np.float32)
        engine._track = _LoadedTrack(
            song_id="Song A",
            song_version=1,
            sample_rate=48000,
            instrumental=inst,
            vocals=voc,
            length=256,
            duration=256 / 48000.0,
        )
        engine._desired_song_version = 1
        engine._desired_song_id = "Song A"
        engine._playing = True
        engine._target_inst_vol = 0.5
        engine._cur_inst_gain = 0.5
        engine._target_voc_vol = 1.0
        engine._cur_voc_gain = 1.0
        engine._mic_enabled = False
        engine._target_mic_vol = 1.0
        engine._cur_mic_gain = 0.0

        # Stereo input where mic is only on channel 0 (typical XLR interface)
        indata = np.zeros((frames, 2), dtype=np.float32)
        indata[:, 0] = 0.2
        outdata = np.zeros((frames, 2), dtype=np.float32)

        # Muted mic -> only instrumental (0.2*0.5=0.1) + vocals (0.1*1.0=0.1) = 0.2
        engine._process_block(indata, outdata, frames, write_telemetry_ring=False)
        np.testing.assert_allclose(outdata, 0.2, atol=1e-5)
        self.assertEqual(engine._playhead, frames)

        # Unmuted mic -> centered mono adds 0.2 * sqrt(0.5) * 1.0 to BOTH L and R
        engine._mic_enabled = True
        engine._cur_mic_gain = 1.0
        engine._process_block(indata, outdata, frames, write_telemetry_ring=False)
        expected = 0.2 + 0.2 * 0.70710678
        np.testing.assert_allclose(outdata[:, 0], expected, atol=1e-4)
        np.testing.assert_allclose(outdata[:, 1], expected, atol=1e-4)
        self.assertEqual(engine._ended_song_version, 1)

        # Pending seek resets playhead cleanly
        engine._pending_seek_frame = 32
        engine._playing = False
        engine._process_block(None, outdata, frames)
        self.assertEqual(engine._playhead, 32)
        np.testing.assert_allclose(outdata, 0.0, atol=1e-6)

    def test_windows_wasapi_exclusive_and_fallback_to_shared(self) -> None:
        hostapis = [
            {"name": "MME", "default_input_device": -1, "default_output_device": -1},
            {"name": "Windows WASAPI", "default_input_device": 0, "default_output_device": 1},
        ]
        devices = [
            {"name": "USB Mic", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000.0},
            {"name": "Headphones", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        ]
        with mock.patch.object(sys, "platform", "win32"):
            fake_ok = _FakeSoundDevice(hostapis, devices, fail_exclusive=False)
            self.sync_state.set_mic_settings(exclusive=True)
            eng_ok = NativeAudioEngine(music_dir=self.music_dir, sync_state=self.sync_state, sd_module=fake_ok)
            self.assertTrue(eng_ok.start())
            snap_ok = self.sync_state.get_snapshot()
            self.assertEqual(snap_ok["audioMode"], "native")
            self.assertEqual(snap_ok["audioBackend"], "WASAPI Excl")
            self.assertTrue(snap_ok["audioExclusiveActive"])
            self.assertTrue(snap_ok["audioHasInput"])
            # 3 ms in + 4 ms out + 512/48000 (10.67 ms) bridge cushion at bs=128 = 17.7 ms
            self.assertAlmostEqual(snap_ok["audioLatencyMs"], 17.7, places=1)
            eng_ok.close()

            fake_fb = _FakeSoundDevice(hostapis, devices, fail_exclusive=True)
            eng_fb = NativeAudioEngine(music_dir=self.music_dir, sync_state=self.sync_state, sd_module=fake_fb)
            self.assertTrue(eng_fb.start())
            snap_fb = self.sync_state.get_snapshot()
            self.assertEqual(snap_fb["audioMode"], "native")
            self.assertEqual(snap_fb["audioBackend"], "WASAPI Shared")
            self.assertFalse(snap_fb["audioExclusiveActive"])
            self.assertIn("Exclusive mode unavailable", snap_fb["audioError"])
            self.assertEqual(eng_fb._blocksize, 512)
            eng_fb.close()

    def _open_windows_engine(self, *, exclusive=False, rejected_blocks=(), reject_mono=False):
        self.enterContext(mock.patch.object(sys, "platform", "win32"))
        hostapis = [{"name": "Windows WASAPI", "default_input_device": 0, "default_output_device": 1}]
        devices = [
            {"name": "USB Mic", "hostapi": 0, "max_input_channels": 2,
             "max_output_channels": 0, "default_samplerate": 48000.0},
            {"name": "Headphones", "hostapi": 0, "max_input_channels": 0,
             "max_output_channels": 2, "default_samplerate": 48000.0},
        ]
        fake = _FakeSoundDevice(hostapis, devices, rejected_blocks=rejected_blocks, reject_mono=reject_mono)
        engine = NativeAudioEngine(music_dir=self.music_dir, sync_state=self.sync_state, sd_module=fake)
        engine._prefer_exclusive = exclusive
        with mock.patch("core.audio_engine.time.monotonic", return_value=0.0):
            self.assertTrue(engine._open_stream_locked())
        self.addCleanup(engine.close)
        return engine, fake

    def _check_health_at(self, engine, now):
        with mock.patch("core.audio_engine.time.monotonic", return_value=now):
            return engine._check_stream_health(now)

    def _trigger_dropouts(self, engine, start):
        # Baseline after startup grace, then two consecutive bad observation windows.
        self.assertFalse(self._check_health_at(engine, start))
        engine._in_xruns += 4
        self.assertFalse(self._check_health_at(engine, start + 1.0))
        engine._in_xruns += 4
        return self._check_health_at(engine, start + 2.0)

    def test_windows_defaults_to_stable_shared_buffers(self) -> None:
        engine, fake = self._open_windows_engine()
        self.assertFalse(self.sync_state.get_snapshot()["micExclusive"])
        self.assertFalse(engine._exclusive_active)
        self.assertEqual(engine._blocksize, 512)
        self.assertGreaterEqual(engine._bridge_ring._target_fill, 1536)
        self.assertAlmostEqual(engine._latency_ms, 54.0, places=1)
        self.assertTrue(all(not attempt[1] for attempt in fake.open_attempts))
        for _, kwargs in fake.requests:
            self.assertEqual(kwargs["blocksize"], 512)
            self.assertGreaterEqual(kwargs["latency"], 0.02)
            self.assertTrue(kwargs["extra_settings"].auto_convert)

    def test_windows_shared_open_falls_back_to_larger_buffer_and_stereo(self) -> None:
        engine, _ = self._open_windows_engine(rejected_blocks=(512,), reject_mono=True)
        self.assertTrue(engine._has_input)
        self.assertEqual(engine._blocksize, 1024)
        self.assertEqual(engine._wasapi_buffer_level, 1)
        self.assertEqual(engine._input_stream.kwargs["channels"], 2)

    def test_windows_health_ignores_startup_and_isolated_glitches(self) -> None:
        engine, fake = self._open_windows_engine()
        engine._in_xruns = 100
        self.assertFalse(self._check_health_at(engine, 1.0))
        self.assertFalse(self._check_health_at(engine, 2.0))
        attempts = len(fake.open_attempts)
        for now, count in ((3, 104), (4, 104), (5, 108), (6, 108), (7, 109)):
            engine._in_xruns = count
            self.assertFalse(self._check_health_at(engine, float(now)))
        self.assertEqual(len(fake.open_attempts), attempts)

    def test_windows_sustained_dropouts_increase_buffers_without_restart_loop(self) -> None:
        engine, fake = self._open_windows_engine()
        first_in, first_out = engine._input_stream, engine._stream
        engine._playhead = 12345
        engine._mic_enabled = True
        engine._target_mic_vol = 0.8
        self.assertTrue(self._trigger_dropouts(engine, 2.0))
        self.assertTrue(first_in.closed)
        self.assertTrue(first_out.closed)
        self.assertEqual(engine._blocksize, 1024)
        self.assertEqual(engine._playhead, 12345)
        self.assertTrue(engine._mic_enabled)
        self.assertEqual(engine._target_mic_vol, 0.8)
        self.assertEqual(engine.get_health()["inXruns"], 0)
        engine._publish_status()
        snapshot = self.sync_state.get_snapshot()
        self.assertEqual(snapshot["audioBackend"], "WASAPI Shared")
        self.assertIn("1024-sample", snapshot["audioError"])
        self.assertTrue(self._trigger_dropouts(engine, 6.0))
        self.assertEqual(engine._blocksize, 2048)
        attempts = len(fake.open_attempts)
        self.assertTrue(self._trigger_dropouts(engine, 10.0))
        self.assertIn("safest buffer", engine._last_error)
        for now in range(13, 20):
            engine._in_xruns += 10
            self.assertFalse(self._check_health_at(engine, float(now)))
        self.assertEqual(len(fake.open_attempts), attempts)

    def test_windows_exclusive_dropouts_fall_back_to_shared(self) -> None:
        engine, _ = self._open_windows_engine(exclusive=True)
        self.assertTrue(engine._exclusive_active)
        self.assertTrue(self._trigger_dropouts(engine, 2.0))
        self.assertFalse(engine._exclusive_active)
        self.assertTrue(engine._prefer_exclusive)  # Preserve the user's requested setting.
        self.assertEqual(engine._blocksize, 512)
        self.assertTrue(engine._wasapi_force_shared)

    def test_windows_bridge_underflows_also_trigger_recovery(self) -> None:
        engine, _ = self._open_windows_engine()
        self.assertFalse(self._check_health_at(engine, 2.0))
        engine._bridge_ring.underflows = 4
        self.assertFalse(self._check_health_at(engine, 3.0))
        engine._bridge_ring.underflows = 8
        self.assertTrue(self._check_health_at(engine, 4.0))
        self.assertEqual(engine._blocksize, 1024)

    def test_shared_bridge_handles_batched_capture_without_dropouts(self) -> None:
        engine, _ = self._open_windows_engine()
        ring = engine._bridge_ring
        sr = 48000
        tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr + 960) / sr)).astype(np.float32)
        events = [(t, 0) for t in range(0, sr, 960)]
        events += [(t, 1) for t in range(0, sr, 512)]
        heard = []
        for t, kind in sorted(events):
            if kind == 0:
                ring.push(tone[t:t + 960])
            else:
                out = ring.pop(512)
                if ring._primed:
                    heard.append(out)
        self.assertGreater(len(heard), 80)
        self.assertEqual(ring.underflows, 0)
        self.assertEqual(ring.overflows, 0)
        _, frequency, _ = detect_pitch_hz(np.concatenate(heard)[-2048:], sr)
        self.assertAlmostEqual(frequency, 440.0, delta=3.0)

    def test_windows_recovery_preserves_playing_track_and_pending_seek(self) -> None:
        engine, _ = self._open_windows_engine()
        track = _LoadedTrack(
            song_id="Song A", song_version=1, sample_rate=48000,
            instrumental=np.zeros((48000, 2), dtype=np.float32), vocals=None,
            length=48000, duration=1.0,
        )
        engine._track = track
        engine._desired_song_id = "Song A"
        engine._desired_song_version = 1
        engine._playing = True
        engine._playhead = 12000
        engine._pending_seek_frame = 24000
        self.assertTrue(self._trigger_dropouts(engine, 2.0))
        self.assertIs(engine._track, track)
        self.assertEqual(engine.get_position(), 0.25)
        self.assertEqual(engine._pending_seek_frame, 24000)
        self.assertTrue(engine._playing)

    def test_windows_recovery_reloads_stems_if_sample_rate_must_change(self) -> None:
        engine, fake = self._open_windows_engine()
        engine._track = _LoadedTrack(
            song_id="Song A", song_version=1, sample_rate=48000,
            instrumental=np.zeros((48000, 2), dtype=np.float32), vocals=None,
            length=48000, duration=1.0,
        )
        engine._desired_song_id = "Song A"
        engine._desired_song_version = 1
        engine._playing = True
        engine._playhead = 12000
        engine._pending_seek_frame = 24000
        original_input = fake.InputStream

        def input_at_new_rate(**kwargs):
            if kwargs["samplerate"] == 48000:
                raise RuntimeError("old sample rate no longer available")
            return original_input(**kwargs)

        with mock.patch.object(fake, "InputStream", side_effect=input_at_new_rate):
            self.assertTrue(self._trigger_dropouts(engine, 2.0))
        self.assertEqual(engine._sample_rate, 44100)
        self.assertIsNone(engine._track)
        self.assertEqual(engine._desired_seek_seconds, 0.5)
        self.assertEqual(engine._loaded_sample_rate, 0)
        self.assertTrue(engine._load_event.is_set())
        self.assertTrue(engine._playing)

    def test_windows_recovery_retains_output_only_warning(self) -> None:
        engine, fake = self._open_windows_engine()
        fake._fail_duplex = True
        self.assertTrue(self._trigger_dropouts(engine, 2.0))
        self.assertIsNotNone(engine._stream)
        self.assertFalse(engine._has_input)
        self.assertIn("output-only", engine._last_error)

    def test_non_wasapi_streams_do_not_use_windows_recovery(self) -> None:
        engine, fake = self._open_windows_engine()
        engine._hostapi_name = "JACK Audio Connection Kit"
        attempts = len(fake.open_attempts)
        for now in (2.0, 3.0, 4.0, 5.0):
            engine._out_xruns += 10
            self.assertFalse(self._check_health_at(engine, now))
        self.assertEqual(len(fake.open_attempts), attempts)

    def test_worker_telemetry_recovers_and_forwards_status(self) -> None:
        from core import audio_worker

        engine, _ = self._open_windows_engine()
        recovered = threading.Event()
        messages = []
        connection = mock.Mock()

        def send(message):
            messages.append(message)
            if message.get("type") == "mic_window":
                engine._in_xruns += 4
                engine._health_next_check = 0.0  # Advance the watchdog without wall-clock waits.
            elif message.get("type") == "status":
                if "1024-sample" in (message["status"].get("error") or ""):
                    recovered.set()

        def shutdown_after_recovery():
            recovered.wait(timeout=3.0)
            return {"type": "shutdown"}

        connection.send.side_effect = send
        received_start = False

        def receive():
            nonlocal received_start
            if not received_start:
                received_start = True
                return {"type": "start", "snapshot": self.sync_state.get_snapshot()}
            return shutdown_after_recovery()

        connection.recv.side_effect = receive
        with (mock.patch.object(audio_worker, "Client", return_value=connection),
              mock.patch.object(audio_worker, "_elevate_process_priority"),
              mock.patch("core.audio_engine.NativeAudioEngine", return_value=engine)):
            self.assertEqual(audio_worker.run_worker(12345, "00", str(self.music_dir)), 0)
        self.assertTrue(recovered.is_set(), "worker must run recovery and send the new status")
        self.assertTrue(any(m.get("type") == "mic_window" for m in messages))
        self.assertIsNone(engine._stream)

    def test_worker_startup_timeout_cleans_up_child(self) -> None:
        engine = NativeAudioEngine(music_dir=self.music_dir, sync_state=self.sync_state, sd_module=None)
        listener, process = mock.MagicMock(), mock.MagicMock()
        listener.address = ("127.0.0.1", 12345)
        listener.accept.side_effect = TimeoutError("worker did not connect")
        with (mock.patch("core.audio_engine.Listener", return_value=listener),
              mock.patch("core.audio_engine.subprocess.Popen", return_value=process)):
            self.assertFalse(engine._start_subprocess())
        listener._listener._socket.settimeout.assert_called_once_with(15.0)
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=1.0)
        listener.close.assert_called_once()
        self.assertIsNone(engine._proc)
        self.assertFalse(engine._ipc_active)

    def test_windows_recovery_failure_reports_browser_fallback_without_retry_loop(self) -> None:
        engine, fake = self._open_windows_engine()
        fake._rejected_blocks = (512, 1024, 2048)
        self.assertTrue(self._trigger_dropouts(engine, 2.0))
        self.assertIsNone(engine._stream)
        self.assertIsNone(engine._input_stream)
        self.assertFalse(engine._has_input)
        engine._publish_status()
        snapshot = self.sync_state.get_snapshot()
        self.assertEqual(snapshot["audioMode"], "browser")
        self.assertIn("recovery failed", snapshot["audioError"])
        attempts = len(fake.open_attempts)
        self.assertFalse(self._check_health_at(engine, 10.0))
        self.assertEqual(len(fake.open_attempts), attempts)

    def test_windows_explicit_reconfigure_resets_recovery(self) -> None:
        engine, _ = self._open_windows_engine()
        self.assertTrue(self._trigger_dropouts(engine, 2.0))
        # Avoid background threads in this deterministic lifecycle test.
        with mock.patch("core.audio_engine.threading.Thread"):
            snapshot = engine.reconfigure(exclusive=True)
        self.assertTrue(snapshot["audioExclusiveActive"])
        self.assertFalse(engine._wasapi_force_shared)
        self.assertEqual(engine._wasapi_buffer_level, 0)

    def test_windows_health_does_not_reopen_after_close(self) -> None:
        engine, fake = self._open_windows_engine()
        self.assertFalse(self._check_health_at(engine, 2.0))
        engine._in_xruns = 4
        self.assertFalse(self._check_health_at(engine, 3.0))
        engine.close()
        attempts = len(fake.open_attempts)
        engine._in_xruns = 10
        self.assertFalse(self._check_health_at(engine, 4.0))
        self.assertEqual(len(fake.open_attempts), attempts)

    def test_linux_pipewire_jack_and_alsa_selection(self) -> None:
        # JACK preferred on Linux
        jack_apis = [
            {"name": "ALSA", "default_input_device": 0, "default_output_device": 1},
            {"name": "JACK Audio Connection Kit", "default_input_device": 2, "default_output_device": 3},
        ]
        jack_devs = [
            {"name": "hw:0,0", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000.0},
            {"name": "hw:0,0", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
            {"name": "PipeWire Mic", "hostapi": 1, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 48000.0},
            {"name": "PipeWire Out", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        ]
        with mock.patch.object(sys, "platform", "linux"):
            idx, api = select_preferred_host_api(_FakeSoundDevice(jack_apis, jack_devs), platform="linux")
            self.assertEqual(idx, 1)
            self.assertEqual(api["name"], "JACK Audio Connection Kit")

            # When only ALSA exists, prefer 'pipewire' over 'hw:'
            alsa_only = [{"name": "ALSA", "default_input_device": 0, "default_output_device": 1}]
            alsa_devs = [
                {"name": "hw:0,0", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 48000.0},
                {"name": "pipewire", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 48000.0},
            ]
            eng = NativeAudioEngine(
                music_dir=self.music_dir,
                sync_state=self.sync_state,
                sd_module=_FakeSoundDevice(alsa_only, alsa_devs),
            )
            listing = eng.list_devices()
            self.assertEqual(listing["hostApi"], "ALSA")
            self.assertFalse(listing["exclusiveSupported"])
            self.assertEqual(listing["inputs"][0]["name"], "pipewire")
            self.assertEqual(listing["outputs"][0]["name"], "pipewire")

    def test_http_audio_devices_set_mic_and_mic_sse(self) -> None:
        hostapis = [{"name": "Windows WASAPI", "default_input_device": 0, "default_output_device": 1}]
        devices = [
            {"name": "Fake Mic", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 48000.0},
            {"name": "Fake Out", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        ]
        with mock.patch.object(sys, "platform", "win32"):
            engine = NativeAudioEngine(
                music_dir=self.music_dir,
                sync_state=self.sync_state,
                sd_module=_FakeSoundDevice(hostapis, devices),
            )
            server = create_media_server(
                music_dir=self.music_dir,
                sync_state=self.sync_state,
                port=0,
                audio_engine=engine,
            )
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                status, dev_resp = _http_get_json(f"{server.base_url}/api/audio/devices")
                self.assertEqual(status, 200)
                self.assertEqual(dev_resp["hostApi"], "Windows WASAPI")
                self.assertEqual(len(dev_resp["inputs"]), 1)
                self.assertEqual(len(dev_resp["outputs"]), 1)

                _, mic_resp = _http_post_json(
                    f"{server.base_url}/api/command",
                    {"command": "set_mic", "enabled": True, "volume": 1.35, "exclusive": False},
                )
                self.assertTrue(mic_resp["micEnabled"])
                self.assertAlmostEqual(mic_resp["micVolume"], 1.35, places=2)
                self.assertFalse(mic_resp["micExclusive"])
                self.assertFalse(mic_resp["audioExclusiveActive"])

                # Verify SSE delivers `event: mic` telemetry
                received = []
                stop_evt = threading.Event()

                def _read_sse():
                    with urlopen(f"{server.base_url}/api/events?client=viewer", timeout=5) as resp:
                        evt_type = ""
                        while not stop_evt.is_set():
                            line = resp.readline().decode("utf-8", errors="ignore").strip()
                            if line.startswith("event:"):
                                evt_type = line[6:].strip()
                            elif line.startswith("data:") and evt_type == "mic":
                                payload = json.loads(line[5:].strip())
                                if payload.get("note") == "A4":
                                    received.append(payload)
                                    break

                reader = threading.Thread(target=_read_sse, daemon=True)
                reader.start()
                deadline = time.time() + 2.0
                while time.time() < deadline and not received:
                    self.sync_state.broadcast_mic_telemetry(rms=0.123, frequency_hz=440.0, note="A4")
                    time.sleep(0.05)
                stop_evt.set()
                reader.join(timeout=1.5)
                self.assertTrue(received, "Expected at least one mic SSE event")
                self.assertEqual(received[0]["note"], "A4")
                self.assertAlmostEqual(received[0]["frequencyHz"], 440.0, places=1)
            finally:
                server.shutdown_and_close()
                t.join(timeout=2.0)

    def test_mic_volume_clamp_health_and_telemetry_fields(self) -> None:
        snap = self.sync_state.set_mic_settings(volume=12.0)
        self.assertEqual(snap["micVolume"], 4.0)

        engine = NativeAudioEngine(
            music_dir=self.music_dir,
            sync_state=self.sync_state,
            sd_module=None,
        )
        self.sync_state.add_listener(engine.on_state_change)
        indata = np.full((128, 1), 0.1, dtype=np.float32)
        out_zero = np.zeros((128, 2), dtype=np.float32)
        out_high = np.zeros((128, 2), dtype=np.float32)
        self.sync_state.set_mic_settings(enabled=True, volume=0.0)
        engine._process_block(indata, out_zero, 128, write_telemetry_ring=False)
        engine._process_block(indata, out_zero, 128, write_telemetry_ring=False)
        np.testing.assert_allclose(out_zero, 0.0, atol=1e-6)
        self.sync_state.set_mic_settings(enabled=True, volume=4.0)
        engine._process_block(indata, out_high, 128, write_telemetry_ring=False)
        engine._process_block(indata, out_high, 128, write_telemetry_ring=False)
        np.testing.assert_allclose(out_high, 0.4 * 1.0, atol=1e-5)

        engine._in_xruns = 2
        engine._out_xruns = 1
        engine._mic_peak = 0.25
        health = engine.get_health()
        self.assertEqual(health["inXruns"], 2)
        self.assertEqual(health["outXruns"], 1)
        self.assertAlmostEqual(health["micPeak"], 0.25, places=3)

        _, q = self.sync_state.subscribe("control")
        # Drain initial state event if any
        self.sync_state.broadcast_mic_telemetry(
            rms=0.1, frequency_hz=440.0, note="A4", peak=0.25, health=health
        )
        evt_type, payload = q.get_nowait()
        self.assertEqual(evt_type, "mic")
        self.assertAlmostEqual(payload["peak"], 0.25, places=3)
        self.assertEqual(payload["health"]["inXruns"], 2)

    def test_subprocess_worker_lifecycle_and_ipc(self) -> None:
        engine = NativeAudioEngine(
            music_dir=self.music_dir,
            sync_state=self.sync_state,
            use_subprocess=True,
        )
        started = engine._start_subprocess()
        self.assertTrue(started, "audio_worker.py subprocess should start and connect over IPC")
        try:
            self.assertIsNotNone(engine._proc)
            proc = engine._proc
            devices = engine.list_devices()
            self.assertIsInstance(devices, dict)
            self.assertIn("inputs", devices)
            self.assertIn("outputs", devices)
            self.assertIn("hostApi", devices)
            # Wait briefly for status message from worker
            deadline = time.time() + 3.0
            while time.time() < deadline and self.sync_state.get_snapshot()["audioBackend"] == "Browser":
                if self.sync_state.get_snapshot()["audioError"]:
                    break
                time.sleep(0.05)
        finally:
            proc = engine._proc
            engine.close()
        self.assertIsNotNone(proc)
        self.assertIsNotNone(proc.poll(), "audio_worker.py process must exit cleanly on close()")


if __name__ == "__main__":
    unittest.main()
