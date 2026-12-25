from pathlib import Path

from core.runtime import configure_ffmpeg, configure_model_cache

# Configure these before processing imports Demucs/Hugging Face/PyTorch.
MODEL_CACHE_DIR = configure_model_cache()
WHISPER_MODEL_DIR = MODEL_CACHE_DIR / "whisper"
configure_ffmpeg()

MUSIC_DIR = Path("./data/music")
DEMUX_MODEL = "mdx_extra"
DEMUX_OUTPUT_ROOT = Path("./data/separated") / DEMUX_MODEL
VALID_AUDIO_EXTENSIONS = {".mp3", ".m4a", ".webm", ".wav", ".flac", ".ogg", ".aac"}
MAX_DEBUG_EVENTS = 40
DEBUG_ENABLED = False
