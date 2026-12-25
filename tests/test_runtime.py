import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "calvinskaraoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.runtime import configure_ffmpeg, configure_model_cache


class TestRuntime(unittest.TestCase):
    def test_existing_path_is_preserved(self):
        with patch.dict(os.environ, {"PATH": "existing"}, clear=True):
            with patch("core.runtime.shutil.which", return_value="available"):
                configure_ffmpeg()
            self.assertEqual(os.environ["PATH"], "existing")

    def test_explicit_directory_and_executable_are_supported_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
            executable.touch()
            for location in (tmp, str(executable)):
                with self.subTest(location=location), patch.dict(
                    os.environ, {"PATH": "existing", "CALVINSKARAOKE_FFMPEG_LOCATION": location}, clear=True
                ), patch("core.runtime.shutil.which", return_value=str(executable)):
                    configure_ffmpeg()
                    configure_ffmpeg()
                    self.assertEqual(os.environ["PATH"], str(Path(tmp).resolve()) + os.pathsep + "existing")

    def test_invalid_override_is_actionable(self):
        with patch.dict(os.environ, {"CALVINSKARAOKE_FFMPEG_LOCATION": "missing"}, clear=True):
            with patch("core.runtime.shutil.which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "both FFmpeg and FFprobe"):
                    configure_ffmpeg()

    @unittest.skipUnless(os.name == "nt", "WinGet discovery is Windows-specific")
    def test_winget_discovery_skips_incomplete_installs_and_is_inherited(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            packages = Path(tmp) / "Microsoft" / "WinGet" / "Packages"
            complete = packages / "Gyan.FFmpeg_test" / "ffmpeg-9.1-full_build" / "bin"
            incomplete = packages / "Gyan.FFmpeg_zzz" / "ffmpeg-99-full_build" / "bin"
            for directory in (complete, incomplete):
                directory.mkdir(parents=True)
                (directory / "ffmpeg.exe").touch()
            (complete / "ffprobe.exe").touch()
            with patch.dict(os.environ, {"LOCALAPPDATA": tmp, "PATH": ""}, clear=True):
                configure_ffmpeg()
                configure_ffmpeg()
                self.assertEqual(os.environ["PATH"], str(complete.resolve()))
                output = subprocess.check_output(
                    [sys.executable, "-c", "import os; print(os.environ['PATH'])"], text=True
                )
                self.assertEqual(output.strip(), str(complete.resolve()))

    def test_missing_ffmpeg_leaves_path_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"LOCALAPPDATA": tmp, "PATH": "existing"}, clear=True):
                with patch("core.runtime.shutil.which", return_value=None):
                    configure_ffmpeg()
                self.assertEqual(os.environ["PATH"], "existing")

    def test_default_cache_is_inside_project_and_does_not_download(self):
        with patch.dict(os.environ, {}, clear=True):
            root = configure_model_cache()
            self.assertEqual(root, SRC_DIR.parent.parent / "data" / "models")
            self.assertEqual(os.environ["HF_HOME"], str(root / "huggingface"))
            self.assertEqual(os.environ["TORCH_HOME"], str(root / "torch"))

    def test_custom_cache_preserves_explicit_library_settings(self):
        with patch.dict(os.environ, {
            "CALVINSKARAOKE_MODEL_DIR": "custom-models",
            "HF_HOME": "hf-home", "HF_HUB_CACHE": "hf-hub", "TORCH_HOME": "torch-home",
        }, clear=True):
            root = configure_model_cache()
            self.assertEqual(root, Path("custom-models").resolve())
            self.assertEqual(os.environ["HF_HOME"], "hf-home")
            self.assertEqual(os.environ["HF_HUB_CACHE"], "hf-hub")
            self.assertEqual(os.environ["TORCH_HOME"], "torch-home")

    def test_whisper_uses_persistent_download_root(self):
        import config
        from core.lyric_sync import load_alignment_model
        from types import SimpleNamespace

        with patch.dict(sys.modules, {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
            "stable_whisper": SimpleNamespace(load_model=lambda *args, **kwargs: (args, kwargs)),
        }):
            args, kwargs = load_alignment_model("small")
        self.assertEqual(args, ("small",))
        self.assertEqual(kwargs, {"device": "cpu", "download_root": str(config.WHISPER_MODEL_DIR)})


if __name__ == "__main__":
    unittest.main()
