"""Configure external audio tools and persistent model caches before use."""

import os
from pathlib import Path
import shutil


def configure_ffmpeg() -> None:
    """Make FFmpeg and FFprobe available to this process and its children."""
    location = os.environ.get("CALVINSKARAOKE_FFMPEG_LOCATION")
    if location:
        candidate = Path(location).expanduser()
        directory = candidate.parent if candidate.is_file() else candidate
        if not all(shutil.which(tool, path=str(directory)) for tool in ("ffmpeg", "ffprobe")):
            raise RuntimeError(
                "CALVINSKARAOKE_FFMPEG_LOCATION must point to an FFmpeg executable "
                "or a directory containing both FFmpeg and FFprobe."
            )
    elif all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        return
    else:
        # VS Code may still have the PATH from before a WinGet installation.
        local_app_data = os.environ.get("LOCALAPPDATA")
        if os.name != "nt" or not local_app_data:
            return
        packages = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        candidates = sorted(
            packages.glob("Gyan.FFmpeg_*/ffmpeg-*/bin"), reverse=True
        )
        directory = next(
            (path for path in candidates
             if (path / "ffmpeg.exe").is_file() and (path / "ffprobe.exe").is_file()),
            None,
        )
        if directory is None:
            return

    resolved = str(directory.resolve())
    old_entries = os.environ.get("PATH", "").split(os.pathsep)
    # An explicit override is checked on every run; don't keep growing PATH.
    remaining = [entry for entry in old_entries
                 if entry and os.path.normcase(os.path.abspath(entry)) != os.path.normcase(resolved)]
    os.environ["PATH"] = os.pathsep.join([resolved, *remaining])


def configure_model_cache() -> Path:
    """Set defaults without overriding explicitly configured library caches."""
    default_root = Path(__file__).resolve().parents[3] / "data" / "models"
    root = Path(os.environ.get("CALVINSKARAOKE_MODEL_DIR", str(default_root))).expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(root / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(root / "torch"))
    return root
