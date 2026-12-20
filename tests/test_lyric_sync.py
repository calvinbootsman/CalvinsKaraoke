import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "calvinskaraoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.lyric_sync import (
    build_alignment_windows,
    clean_lrc_lines,
    extract_aligned_lrc,
    extract_transcript_words,
    find_lyric_anchors,
    format_lrc_timestamp,
    normalize_for_similarity,
    parse_timed_lrc_lines,
    repair_outlier_lines,
    score_lyrics_against_transcript,
)


def _fake_word(prob):
    return SimpleNamespace(probability=prob)


def _fake_segment(start, text, probs=()):
    return SimpleNamespace(start=start, text=text, words=[_fake_word(p) for p in probs])


class TestLyricSyncHelpers(unittest.TestCase):
    def test_format_lrc_timestamp(self) -> None:
        self.assertEqual(format_lrc_timestamp(-2.0), "[00:00.00]")
        self.assertEqual(format_lrc_timestamp(0.0), "[00:00.00]")
        self.assertEqual(format_lrc_timestamp(12.346), "[00:12.35]")
        self.assertEqual(format_lrc_timestamp(59.999), "[01:00.00]")
        self.assertEqual(format_lrc_timestamp(125.05), "[02:05.05]")

    def test_clean_lrc_lines(self) -> None:
        raw = "\n".join(
            [
                "[ar:Some Artist]",
                "[ti:Some Title]",
                "[offset:500]",
                "[00:01.00] [Intro]",
                "[00:02.00]",
                "[00:05.50] First line here",
                "[00:08.00] (Chorus)",
                "[00:09.25] <00:09.25>Second <00:09.80>line",
                "[Verse 1]",
                "Plain unsynced third line",
            ]
        )
        self.assertEqual(
            clean_lrc_lines(raw),
            [
                "First line here",
                "Second line",
                "Plain unsynced third line",
            ],
        )

    def test_normalize_and_score_unicode_and_dutch(self) -> None:
        self.assertEqual(normalize_for_similarity("Café, één & twee!"), "café één twee")

        exact = score_lyrics_against_transcript(
            "[00:01.00] Vlieg met me mee naar de regenboog\n[00:05.00] Ik denk alleen aan jou",
            "vlieg met me mee naar de regenboog ik denk alleen aan jou",
        )
        wrong = score_lyrics_against_transcript(
            "[00:01.00] Completely different English lyrics here",
            "vlieg met me mee naar de regenboog ik denk alleen aan jou",
        )
        self.assertGreater(exact, 0.99)
        self.assertLess(wrong, 0.25)
        self.assertEqual(score_lyrics_against_transcript("", "hello"), 0.0)
        self.assertEqual(score_lyrics_against_transcript("[00:01.00] hello", ""), 0.0)

    def test_extract_aligned_lrc_monotonic_and_confidence(self) -> None:
        lines = ["Line one", "Line two", "Line three"]
        segs = [
            _fake_segment(10.0, "line one", probs=(0.8, 1.0)),
            _fake_segment(9.5, "line two", probs=(0.6, None)),  # regressed start should clamp
            _fake_segment(59.999, "line three", probs=(0.4,)),
        ]
        lrc, conf = extract_aligned_lrc(lines, segs)
        self.assertEqual(
            lrc,
            "[00:10.00] Line one\n[00:10.00] Line two\n[01:00.00] Line three\n",
        )
        self.assertAlmostEqual(conf, 0.7, places=4)

    def test_extract_aligned_lrc_segment_count_mismatch_and_empty(self) -> None:
        self.assertEqual(extract_aligned_lrc(["a"], []), ("", 0.0))
        lrc, conf = extract_aligned_lrc(
            ["orig 1", "orig 2"],
            [_fake_segment(4.2, "Merged line", probs=(0.5,))],
        )
        self.assertEqual(lrc, "[00:04.20] Merged line\n")
        self.assertAlmostEqual(conf, 0.5, places=4)

    def test_parse_timed_lrc_lines(self) -> None:
        raw = "[ar:Artist]\n[00:12.50] First line\n[Intro]\nPlain line\n[01:02.00] Third line\n"
        lines, times = parse_timed_lrc_lines(raw)
        self.assertEqual(lines, ["First line", "Plain line", "Third line"])
        self.assertEqual(times, [12.5, None, 62.0])

    def test_find_lyric_anchors_ignores_intro_noise_and_matches_monotonically(self) -> None:
        lines = [
            "I need love but loves a lost art",
            "Cause loves cardiac arrest it breaks hearts",
            "They say how you love is shaped when you start",
        ]
        # Background vocal noise at 1s-10s that doesn't match lyrics, real rap at 38s+
        fake_result = SimpleNamespace(
            segments=[
                SimpleNamespace(
                    words=[
                        SimpleNamespace(word="ooh", start=1.0, end=2.0),
                        SimpleNamespace(word="yeah", start=5.0, end=6.0),
                        SimpleNamespace(word="I", start=38.0, end=38.2),
                        SimpleNamespace(word="need", start=38.2, end=38.5),
                        SimpleNamespace(word="love,", start=38.5, end=38.9),
                        SimpleNamespace(word="but", start=39.0, end=39.2),
                        SimpleNamespace(word="loves", start=39.2, end=39.5),
                        SimpleNamespace(word="they", start=43.0, end=43.2),
                        SimpleNamespace(word="say", start=43.2, end=43.4),
                        SimpleNamespace(word="how", start=43.4, end=43.6),
                        SimpleNamespace(word="you", start=43.6, end=43.8),
                        SimpleNamespace(word="love", start=43.8, end=44.1),
                    ]
                )
            ]
        )
        words = extract_transcript_words(fake_result)
        anchors = find_lyric_anchors(lines, words)
        self.assertIn(0, anchors)
        self.assertNotIn(1, anchors)
        self.assertIn(2, anchors)
        self.assertGreaterEqual(anchors[0][0], 37.0)
        self.assertGreater(anchors[2][0], anchors[0][0])

    def test_build_alignment_windows_skips_intro_and_splits_large_break(self) -> None:
        lines = [f"Line {i}" for i in range(6)]
        anchors = {
            0: (38.0, 40.0),
            1: (40.5, 42.5),
            2: (43.0, 45.0),
            3: (103.0, 105.0),
            4: (105.5, 107.5),
            5: (108.0, 110.0),
        }
        windows = build_alignment_windows(lines, anchors, audio_duration=180.0)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0][0], [0, 1, 2])
        self.assertGreaterEqual(windows[0][1], 35.0)
        self.assertLessEqual(windows[0][2], 48.5)
        self.assertEqual(windows[1][0], [3, 4, 5])
        self.assertGreaterEqual(windows[1][1], 100.0)

    def test_repair_outlier_lines_fixes_intro_latch_and_snaps_on_low_conf(self) -> None:
        entries = [
            {"text": "Intro false 1", "start": 1.0, "end": 3.0, "confidence": 0.25},
            {"text": "Intro false 2", "start": 7.8, "end": 9.5, "confidence": 0.30},
            {"text": "Real verse 3", "start": 43.0, "end": 45.0, "confidence": 0.90},
            {"text": "Real verse 4", "start": 45.4, "end": 47.4, "confidence": 0.92},
        ]
        orig_times = [38.0, 40.5, 43.0, 45.4]

        # Re-align returns good confident timings for lines 0-1 in the tight window
        def good_slice(sub_lines, win_start, win_end):
            self.assertEqual(len(sub_lines), 2)
            self.assertGreater(win_start, 30.0)
            self.assertLessEqual(win_end, 43.0)
            return [
                {"text": sub_lines[0], "start": 38.1, "end": 40.2, "confidence": 0.85},
                {"text": sub_lines[1], "start": 40.6, "end": 42.8, "confidence": 0.88},
            ]

        repaired = repair_outlier_lines(entries, orig_times, align_slice_fn=good_slice, audio_duration=100.0)
        self.assertAlmostEqual(repaired[0]["start"], 38.1, places=2)
        self.assertAlmostEqual(repaired[1]["start"], 40.6, places=2)
        self.assertAlmostEqual(repaired[2]["start"], 43.0, places=2)

        # Low-confidence re-align falls back to snapping to expected offset
        def bad_slice(sub_lines, win_start, win_end):
            return [
                {"text": sub_lines[0], "start": 36.0, "end": 37.0, "confidence": 0.10},
                {"text": sub_lines[1], "start": 37.0, "end": 38.0, "confidence": 0.10},
            ]

        snapped = repair_outlier_lines(entries, orig_times, align_slice_fn=bad_slice, audio_duration=100.0)
        self.assertAlmostEqual(snapped[0]["start"], 38.0, places=2)
        self.assertAlmostEqual(snapped[1]["start"], 40.5, places=2)

    def test_repair_outlier_lines_pass2_plain_lyrics(self) -> None:
        entries = [
            {"text": "False chorus 1", "start": 83.2, "end": 84.5, "confidence": 0.22},
            {"text": "False chorus 2", "start": 86.3, "end": 87.5, "confidence": 0.28},
            {"text": "Real verse", "start": 103.0, "end": 105.0, "confidence": 0.88},
        ]

        def slice_fn(sub_lines, win_start, win_end):
            self.assertEqual(sub_lines, ["False chorus 1", "False chorus 2"])
            self.assertAlmostEqual(win_end, 103.0, places=2)
            return [
                {"text": "False chorus 1", "start": 98.5, "end": 100.5, "confidence": 0.80},
                {"text": "False chorus 2", "start": 100.7, "end": 102.8, "confidence": 0.82},
            ]

        repaired = repair_outlier_lines(entries, [None, None, None], align_slice_fn=slice_fn, audio_duration=180.0)
        self.assertAlmostEqual(repaired[0]["start"], 98.5, places=2)
        self.assertAlmostEqual(repaired[1]["start"], 100.7, places=2)


class TestProcessingLyricIntegration(unittest.TestCase):
    def test_get_lyrics_accepts_plain_and_falls_back_on_low_confidence(self) -> None:
        import core.processing as processing
        import libs.syncedlyrics.syncedlyrics.providers as providers_mod

        class FakeProviderA:
            def get_lrc(self, title):
                # Best text score, plain unsynced lyrics, but alignment returns low confidence
                return "Hello world singing along\nSecond line of song"

        class FakeProviderB:
            def get_lrc(self, title):
                # Slightly lower text match, high alignment confidence
                return "[00:01.00] Hello world singing\n[00:05.00] Second line"

        class EmptyProvider:
            def get_lrc(self, title):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "My Song"
            song_dir.mkdir(parents=True)
            (song_dir / "vocals.mp3").write_bytes(b"fake")

            fake_model = object()
            with (
                patch.object(providers_mod, "Musixmatch", FakeProviderA),
                patch.object(providers_mod, "Lrclib", FakeProviderB),
                patch.object(providers_mod, "NetEase", EmptyProvider),
                patch.object(providers_mod, "Megalobiz", EmptyProvider),
                patch.object(providers_mod, "Genius", EmptyProvider),
                patch.object(
                    processing,
                    "transcribe_vocals_with_words",
                    return_value=("hello world singing along second line of song", "en", [], fake_model),
                ),
                patch.object(
                    processing,
                    "align_lyrics_to_vocals",
                    side_effect=[
                        ("[00:01.00] Hello world singing along\n[00:05.00] Second line of song\n", 0.20),
                        ("[00:02.00] Hello world singing\n[00:06.00] Second line\n", 0.82),
                    ],
                ) as mock_align,
            ):
                processing.get_lyrics(song_dir, "My Song")

            self.assertEqual(mock_align.call_count, 2)
            saved = (song_dir / "song.lrc").read_text(encoding="utf-8")
            self.assertEqual(saved, "[00:02.00] Hello world singing\n[00:06.00] Second line\n")

    def test_resync_lyrics_with_ai_writes_file_and_updates_sync_state(self) -> None:
        import core.processing as processing

        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "Live Song"
            song_dir.mkdir(parents=True)

            # Missing vocals.mp3 raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                processing.resync_lyrics_with_ai(song_dir, raw_lyrics_text="Hello")

            (song_dir / "vocals.mp3").write_bytes(b"fake")
            mock_sync_state = MagicMock()
            fake_model = object()
            aligned_text = "[00:03.50] Hello\n[00:07.25] World\n"

            fake_words = [("hello", 3.5, 4.0), ("world", 7.25, 7.8)]
            with (
                patch.object(processing, "load_alignment_model", return_value=fake_model),
                patch.object(
                    processing,
                    "transcribe_vocals_with_words",
                    return_value=("hello world", "nl", fake_words, fake_model),
                ),
                patch.object(processing, "align_lyrics_to_vocals", return_value=(aligned_text, 0.78)) as mock_align,
                patch.object(processing, "get_sync_state", return_value=mock_sync_state),
            ):
                out_lrc, conf = processing.resync_lyrics_with_ai(song_dir, raw_lyrics_text="Hello\nWorld")

            self.assertEqual(out_lrc, aligned_text)
            self.assertAlmostEqual(conf, 0.78)
            self.assertEqual((song_dir / "song.lrc").read_text(encoding="utf-8"), aligned_text)
            mock_align.assert_called_once_with(
                song_dir / "vocals.mp3",
                "Hello\nWorld",
                language="nl",
                model=fake_model,
                transcript_words=fake_words,
            )
            mock_sync_state.update_song_lyrics.assert_called_once_with(
                "Live Song",
                [{"time": 3.5, "text": "Hello"}, {"time": 7.25, "text": "World"}],
            )


if __name__ == "__main__":
    unittest.main()
