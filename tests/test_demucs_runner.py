import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "calvinskaraoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.demucs_runner import run_demucs


class TestDemucsRunner(unittest.TestCase):
    def run_script(self, script, progress_cb=None):
        run_demucs([sys.executable, "-u", "-c", script], progress_cb)

    def test_failure_includes_stdout_and_stderr_without_callback(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_script(
                "import sys; print('Loading model'); "
                "print('RuntimeError: audio backend unavailable', file=sys.stderr); "
                "sys.exit(1)"
            )
        self.assertIn("return code 1", str(caught.exception))
        self.assertIn("Loading model", str(caught.exception))
        self.assertIn("RuntimeError: audio backend unavailable", str(caught.exception))

    def test_failure_without_output_has_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "no diagnostic output"):
            self.run_script("raise SystemExit(2)")

    def test_missing_ffmpeg_includes_configuration_hint(self):
        with self.assertRaisesRegex(RuntimeError, "CALVINSKARAOKE_FFMPEG_LOCATION"):
            self.run_script("print('FFmpeg is not installed.'); raise SystemExit(1)")

    def test_invalid_utf8_does_not_hide_original_error(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_script(
                "import sys; sys.stderr.buffer.write(b'bad byte: \\xff\\nActual failure\\n'); "
                "sys.exit(1)"
            )
        self.assertIn("Actual failure", str(caught.exception))
        self.assertIn("\ufffd", str(caught.exception))

    def test_failure_output_is_bounded_and_retains_final_error(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_script(
                "print('discarded first line'); "
                "[print('x' * 3000) for _ in range(100)]; "
                "print('Final error'); raise SystemExit(1)"
            )
        message = str(caught.exception)
        self.assertNotIn("discarded first line", message)
        self.assertTrue(message.endswith("Final error"))
        self.assertLess(len(message), 8200)

    def test_progress_uses_model_count_from_stdout_and_stderr_percentages(self):
        updates = []
        self.run_script(
            "import sys; print('Selected model is a bag of 2 models.'); "
            "[print(p, file=sys.stderr) for p in ['50%', '100%', '0%', '50%', '100%']]",
            lambda message, pct: updates.append((message, pct)),
        )
        self.assertEqual([pct for _, pct in updates], [0.25, 0.5, 0.5, 0.75, 1.0])
        self.assertIn("pass 2/2", updates[-1][0])

    def test_success_without_callback(self):
        self.run_script("print('Finished')")


if __name__ == "__main__":
    unittest.main()
