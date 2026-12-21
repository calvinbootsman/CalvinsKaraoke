import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "calvinskaraoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.audio_engine import NativeAudioEngine
from core.server import create_media_server
from core.sync_state import PlaybackSyncState
from core.vocal_fx import VocalEffectsProcessor, snap_to_chromatic_hz, snap_to_step_hz


def _http_post_json(url: str, payload: dict):
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestVocalEffects(unittest.TestCase):
    def test_bypass_returns_exact_input(self) -> None:
        fx = VocalEffectsProcessor(sample_rate=48000)
        x = np.sin(2.0 * np.pi * 440.0 * np.arange(128) / 48000.0).astype(np.float32) * 0.3
        y = fx.process(x, reverb=0.0, echo=0.0, autotune=0.0)
        np.testing.assert_array_equal(y, x)

    def test_echo_produces_delayed_repeat(self) -> None:
        sr = 48000
        fx = VocalEffectsProcessor(sample_rate=sr)
        block = 128
        # Send an impulse in the first block, then silence
        impulse = np.zeros(block, dtype=np.float32)
        impulse[0] = 0.8
        fx.process(impulse, echo=0.7)

        total_blocks = int(sr * 0.40) // block
        outputs = []
        silence = np.zeros(block, dtype=np.float32)
        for _ in range(total_blocks):
            outputs.append(fx.process(silence, echo=0.7))
        tail = np.concatenate(outputs)

        # Delay is 280 ms => ~13440 samples total => ~13312 after first block
        peak_idx = int(np.argmax(np.abs(tail)))
        expected_idx = int(round(sr * 0.28)) - block
        self.assertLess(abs(peak_idx - expected_idx), 16)
        self.assertGreater(abs(tail[peak_idx]), 0.1)

    def test_reverb_produces_decaying_tail(self) -> None:
        sr = 48000
        fx = VocalEffectsProcessor(sample_rate=sr)
        block = 128
        burst = np.sin(2.0 * np.pi * 440.0 * np.arange(block) / sr).astype(np.float32) * 0.5
        fx.process(burst, reverb=0.8)

        silence = np.zeros(block, dtype=np.float32)
        outputs = [fx.process(silence, reverb=0.8) for _ in range(60)]
        tail = np.concatenate(outputs)
        self.assertTrue(np.all(np.isfinite(tail)))
        self.assertGreater(float(np.max(np.abs(tail))), 0.02)

    def test_snap_to_chromatic_hz(self) -> None:
        self.assertAlmostEqual(snap_to_chromatic_hz(440.0), 440.0, places=3)
        # Slightly sharp A4 (~447 Hz) snaps back to A4 (440 Hz)
        self.assertAlmostEqual(snap_to_chromatic_hz(447.0), 440.0, places=3)
        # Near C4 (~264 Hz) snaps to C4 (~261.63 Hz)
        self.assertAlmostEqual(snap_to_chromatic_hz(264.0), 261.6256, places=2)
        # Whole-tone (2-semitone) quantization anchors on even MIDI notes (e.g., A#4 = 466.16 Hz)
        self.assertAlmostEqual(snap_to_step_hz(456.0, step_semitones=2.0), 466.1638, places=2)
        # 3-semitone quantization snaps near F4 (349.23 Hz) to Eb4 (311.13 Hz) or F#4 (369.99 Hz)
        snapped_3 = snap_to_step_hz(349.23, step_semitones=3.0)
        self.assertIn(round(snapped_3, 1), (311.1, 370.0))

    def test_autotune_overdrive_hard_snaps_and_stays_bounded(self) -> None:
        sr = 48000
        fx = VocalEffectsProcessor(sample_rate=sr)
        block = 128
        # Tone between grid steps: 472 Hz (~A#4 + 22 cents)
        t = np.arange(block * 40, dtype=np.float32) / sr
        tone = (np.sin(2.0 * np.pi * 472.0 * t) * 0.4).astype(np.float32)

        for i in range(40):
            y = fx.process(tone[i * block : (i + 1) * block], autotune=2.0)
            self.assertEqual(y.shape, (block,))
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertLessEqual(float(np.max(np.abs(y))), 1.0)

        self.assertAlmostEqual(fx._cur_autotune, 2.0, places=2)
        # Hard-snap overdrive should lock tightly onto its quantized target ratio (glide=1.0)
        self.assertAlmostEqual(fx._at_ratio, fx._at_target_ratio, places=4)
        self.assertNotAlmostEqual(fx._at_ratio, 1.0, places=2)

    def test_autotune_overdrive_realtime_budget(self) -> None:
        sr = 48000
        fx = VocalEffectsProcessor(sample_rate=sr)
        block = 128
        t = np.arange(block, dtype=np.float32) / sr
        sig = (np.sin(2.0 * np.pi * 335.0 * t) * 0.35).astype(np.float32)

        for _ in range(10):
            fx.process(sig, reverb=0.6, echo=0.5, autotune=2.0)

        n_iters = 200
        start = time.perf_counter()
        for _ in range(n_iters):
            fx.process(sig, reverb=0.6, echo=0.5, autotune=2.0)
        avg_ms = (time.perf_counter() - start) * 1000.0 / n_iters
        self.assertLess(avg_ms, 1.5, f"Average overdrive DSP time {avg_ms:.3f} ms exceeds budget")

    def test_autotune_runs_clean_and_shifts_off_pitch_tone(self) -> None:
        sr = 48000
        fx = VocalEffectsProcessor(sample_rate=sr)
        block = 128
        # Generate a sharp A4 (452 Hz, ~46 cents sharp)
        t = np.arange(block * 40, dtype=np.float32) / sr
        tone = (np.sin(2.0 * np.pi * 452.0 * t) * 0.4).astype(np.float32)

        for i in range(40):
            y = fx.process(tone[i * block : (i + 1) * block], autotune=1.0)
            self.assertEqual(y.shape, (block,))
            self.assertTrue(np.all(np.isfinite(y)))

        # Ratio should have moved downward toward 440 / 452 (~0.973)
        self.assertLess(fx._at_ratio, 0.99)
        self.assertGreater(fx._at_ratio, 0.95)

    def test_autotune_wraparound_boundary_never_indexes_out_of_bounds(self) -> None:
        sr = 48000
        fx = VocalEffectsProcessor(sample_rate=sr)
        block = 128
        sig = (np.sin(2.0 * np.pi * 445.0 * np.arange(block, dtype=np.float32) / sr) * 0.4).astype(np.float32)
        # Force write position right near ring wrap and phase right at tiny negative wrap
        fx._at_write_pos = 16
        fx._at_phase = 1e-7
        fx._at_ratio = 1.0000001
        fx._at_target_ratio = 1.0000001
        for _ in range(200):
            y = fx.process(sig, autotune=1.0)
            self.assertEqual(y.shape, (block,))
            self.assertTrue(np.all(np.isfinite(y)))

    def test_realtime_budget_all_effects_enabled(self) -> None:
        sr = 48000
        fx = VocalEffectsProcessor(sample_rate=sr)
        block = 128
        t = np.arange(block, dtype=np.float32) / sr
        sig = (np.sin(2.0 * np.pi * 335.0 * t) * 0.35).astype(np.float32)

        # Warm up
        for _ in range(10):
            fx.process(sig, reverb=0.6, echo=0.5, autotune=0.8)

        n_iters = 200
        start = time.perf_counter()
        for _ in range(n_iters):
            fx.process(sig, reverb=0.6, echo=0.5, autotune=0.8)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        avg_ms = elapsed_ms / n_iters
        # 128 samples at 48 kHz = 2.67 ms budget; effects should stay well under that
        self.assertLess(avg_ms, 1.5, f"Average DSP time {avg_ms:.3f} ms exceeds budget")

    def test_sync_state_and_server_fx_controls(self) -> None:
        sync_state = PlaybackSyncState()
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = NativeAudioEngine(
                music_dir=Path(tmpdir),
                sync_state=sync_state,
                sd_module=None,
            )
            server = create_media_server(
                music_dir=Path(tmpdir),
                sync_state=sync_state,
                port=0,
                audio_engine=engine,
            )
            try:
                import threading

                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                status, snap = _http_post_json(
                    f"{server.base_url}/api/command",
                    {
                        "command": "set_mic",
                        "enabled": True,
                        "reverb": 0.45,
                        "echo": 1.5,  # should clamp to 1.0
                        "autotune": -0.2,  # should clamp to 0.0
                    },
                )
                self.assertEqual(status, 200)
                self.assertAlmostEqual(snap["micReverb"], 0.45, places=4)
                self.assertAlmostEqual(snap["micEcho"], 1.0, places=4)
                self.assertAlmostEqual(snap["micAutotune"], 0.0, places=4)
                self.assertAlmostEqual(engine._target_mic_reverb, 0.45, places=4)
                self.assertAlmostEqual(engine._target_mic_echo, 1.0, places=4)
                self.assertAlmostEqual(engine._target_mic_autotune, 0.0, places=4)

                # Verify autotune overdrive up to 2.0 (200%) is accepted and clamped at 2.0
                status, snap = _http_post_json(
                    f"{server.base_url}/api/command",
                    {
                        "command": "set_mic",
                        "autotune": 2.5,  # should clamp to 2.0
                    },
                )
                self.assertEqual(status, 200)
                self.assertAlmostEqual(snap["micAutotune"], 2.0, places=4)
                self.assertAlmostEqual(engine._target_mic_autotune, 2.0, places=4)

                # Verify _process_block applies effects without error
                indata = np.full((128, 1), 0.25, dtype=np.float32)
                outdata = np.zeros((128, 2), dtype=np.float32)
                engine._process_block(indata, outdata, 128)
                self.assertTrue(np.all(np.isfinite(outdata)))
                self.assertGreater(float(np.max(np.abs(outdata))), 0.0)
            finally:
                server.shutdown_and_close()


if __name__ == "__main__":
    unittest.main()
