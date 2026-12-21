import shutil
import subprocess
import sys
import re
from pathlib import Path
from typing import Callable, Optional

import demucs.separate
from libs.syncedlyrics.syncedlyrics import search
import torch
import yt_dlp

from config import DEMUX_MODEL, DEMUX_OUTPUT_ROOT
from core.file_utils import find_downloaded_audio, parse_lrc_file, sanitize_title
from core.lyric_sync import (
    align_lyrics_to_vocals,
    load_alignment_model,
    score_lyrics_against_transcript,
    transcribe_vocals_with_words,
)
from core.sync_state import get_sync_state

import librosa
import numpy as np
from scipy.signal import medfilt
import pandas as pd
import torchcrepe

_COOKIE_BROWSERS = ("firefox", "chrome", "edge", "brave", "opera", "vivaldi", "chromium", "safari")
_COOKIE_FILE_CANDIDATES = (Path("./data/cookies.txt"), Path("./cookies.txt"))


class _SilentLogger:
    def debug(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        pass


def _run_yt_dlp_with_cookie_retry(
    ydl_opts: dict,
    action: Callable[[yt_dlp.YoutubeDL], object],
    progress_cb: Optional[Callable[[str, Optional[float]], None]] = None,
):
    silent_logger = _SilentLogger()
    attempt_opts = dict(ydl_opts)
    attempt_opts.setdefault("logger", silent_logger)

    try:
        with yt_dlp.YoutubeDL(attempt_opts) as ydl:
            return action(ydl)
    except yt_dlp.utils.YoutubeDLError as first_error:
        retry_errors: list[str] = []

        for cookie_file in _COOKIE_FILE_CANDIDATES:
            if cookie_file.is_file():
                if progress_cb:
                    progress_cb(f"Retrying with {cookie_file.name}...", None)
                retry_opts = dict(attempt_opts)
                retry_opts["cookiefile"] = str(cookie_file)
                try:
                    with yt_dlp.YoutubeDL(retry_opts) as ydl:
                        return action(ydl)
                except (yt_dlp.utils.YoutubeDLError, OSError, ValueError) as exc:
                    retry_errors.append(f"{cookie_file}: {exc}")

        for browser in _COOKIE_BROWSERS:
            if progress_cb:
                progress_cb(f"Retrying with {browser} cookies...", None)
            retry_opts = dict(attempt_opts)
            retry_opts["cookiesfrombrowser"] = (browser,)
            try:
                with yt_dlp.YoutubeDL(retry_opts) as ydl:
                    return action(ydl)
            except FileNotFoundError:
                continue
            except (yt_dlp.utils.YoutubeDLError, OSError, ValueError) as exc:
                msg = str(exc)
                if "could not find" not in msg.lower() and "unsupported platform" not in msg.lower():
                    retry_errors.append(f"{browser}: {msg}")

        if retry_errors:
            details = "; ".join(retry_errors)
            raise yt_dlp.utils.DownloadError(
                f"{first_error}\nCookie retry also failed ({details}). "
                "Close Chrome/Edge so yt-dlp can read cookies, use Firefox, or save exported cookies to data/cookies.txt."
            ) from first_error
        raise first_error


def get_song_title(url: str) -> str:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "js_runtimes": {"node": {}},
        "remote_components": {"ejs:github"},
    }
    info = _run_yt_dlp_with_cookie_retry(
        ydl_opts,
        lambda ydl: ydl.extract_info(url, download=False),
    )
    return sanitize_title(info.get("title", "Unknown title"))


def download_audio(url: str, song_dir: Path, progress_cb: Optional[Callable[[str, Optional[float]], None]] = None) -> Path:
    def hook(d):
        if progress_cb and d['status'] == 'downloading':
            try:
                downloaded = d.get('downloaded_bytes', 0)
                total = d.get('total_bytes') or d.get('total_bytes_estimate', 0)
                if total > 0:
                    pct = downloaded / total
                    progress_cb(f"Downloading... {d.get('_percent_str', '').strip()}", pct)
            except Exception:
                pass

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(song_dir / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"node": {}},
        "remote_components": {"ejs:github"},
        "progress_hooks": [hook] if progress_cb else [],
    }

    _run_yt_dlp_with_cookie_retry(
        ydl_opts,
        lambda ydl: ydl.download([url]),
        progress_cb=progress_cb,
    )

    downloaded_audio = find_downloaded_audio(song_dir)
    if downloaded_audio is None:
        raise FileNotFoundError("No audio file found after download.")
    return downloaded_audio


def separate_audio_into_stems(audio_path: Path, song_dir: Path, progress_cb: Optional[Callable[[str, Optional[float]], None]] = None) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    demucs_base_output_dir = DEMUX_OUTPUT_ROOT.parent
    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "--device",
        device,
        "--out",
        str(demucs_base_output_dir),
        "--mp3",
        "--two-stems",
        "vocals",
        "-n",
        DEMUX_MODEL,
        str(audio_path),
    ]

    if progress_cb:
        progress_cb("Starting stem separation...", 0.0)

    process = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    if process.stderr:
        expected_passes = 1
        current_pass = 0
        last_pct = 0.0

        for line in process.stderr:
            if progress_cb:
                m_bag = re.search(r'bag of (\d+) models', line)
                if m_bag:
                    expected_passes = int(m_bag.group(1))

                match = re.search(r'(\d+)%', line)
                if match:
                    pct = int(match.group(1)) / 100.0

                    if pct < last_pct and last_pct > 0.8:
                        current_pass += 1
                    last_pct = pct

                    actual_expected = max(expected_passes, current_pass + 1)
                    overall_progress = min(1.0, (current_pass + pct) / actual_expected)

                    progress_cb(
                        f"Separating stems (pass {current_pass+1}/{actual_expected})... {match.group(1)}%",
                        overall_progress
                    )

    process.wait()
    if process.returncode != 0:
        raise RuntimeError(f"Demucs process failed with return code {process.returncode}")

    candidate_dirs = [
        DEMUX_OUTPUT_ROOT / audio_path.stem,
        Path("separated") / DEMUX_MODEL / audio_path.stem,  # Legacy/default Demucs output path.
    ]
    vocals_src = None
    no_vocals_src = None

    for candidate_dir in candidate_dirs:
        candidate_vocals = candidate_dir / "vocals.mp3"
        candidate_no_vocals = candidate_dir / "no_vocals.mp3"
        if candidate_vocals.exists() and candidate_no_vocals.exists():
            vocals_src = candidate_vocals
            no_vocals_src = candidate_no_vocals
            break

    if vocals_src is None or no_vocals_src is None:
        searched = "\n".join(str(path) for path in candidate_dirs)
        raise FileNotFoundError(
            "Demucs did not generate expected stem files. Searched:\n"
            f"{searched}"
        )

    shutil.copy2(vocals_src, song_dir / "vocals.mp3")
    shutil.copy2(no_vocals_src, song_dir / "no_vocals.mp3")


def get_lyrics(song_dir: Path, song_title: str, progress_cb: Optional[Callable[[str, Optional[float]], None]] = None) -> None:
    song_path = song_dir / "song.lrc"
    if song_path.exists():
        return

    vocals_path = song_dir / "vocals.mp3"
    transcript = ""
    detected_lang: Optional[str] = None
    transcript_words: list[tuple[str, float, float]] = []
    model = None

    if vocals_path.exists():
        if progress_cb:
            progress_cb("Loading Whisper model & transcribing vocals...", 0.15)
        transcript, detected_lang, transcript_words, model = transcribe_vocals_with_words(vocals_path)

    from libs.syncedlyrics.syncedlyrics.providers import Musixmatch, Lrclib, NetEase, Megalobiz, Genius
    from libs.syncedlyrics.syncedlyrics.utils import TargetType

    providers = [Musixmatch(), Lrclib(), NetEase(), Megalobiz(), Genius()]
    candidates: list[tuple[float, str, str]] = []

    for i, provider in enumerate(providers):
        provider_name = provider.__class__.__name__
        if progress_cb:
            progress_cb(f"Checking provider {provider_name}...", 0.35 + (0.06 * min(i, 4)))

        try:
            lrc_result = provider.get_lrc(song_title)
            if not lrc_result:
                continue

            lrc_text = str(lrc_result)
            if hasattr(lrc_result, "to_str"):
                lrc_text = lrc_result.to_str(TargetType.PREFER_SYNCED)
            elif isinstance(lrc_result, str):
                lrc_text = lrc_result

            if not lrc_text or not lrc_text.strip():
                continue

            if not vocals_path.exists():
                song_path.write_text(lrc_text, encoding="utf-8")
                return

            score = score_lyrics_against_transcript(lrc_text, transcript) if transcript else 0.0
            candidates.append((score, provider_name, lrc_text))
        except Exception:
            continue

    if not candidates:
        return

    # Try up to top 3 candidates ordered by transcript similarity
    candidates.sort(key=lambda item: item[0], reverse=True)
    top_candidates = candidates[:3]

    best_aligned_lrc: Optional[str] = None
    best_confidence = -1.0

    for idx, (_text_score, provider_name, cand_text) in enumerate(top_candidates):
        if progress_cb:
            progress_cb(
                f"Aligning lyrics from {provider_name} ({idx + 1}/{len(top_candidates)})...",
                0.65 + (0.1 * idx),
            )
        aligned_lrc, confidence = align_lyrics_to_vocals(
            vocals_path,
            cand_text,
            language=detected_lang,
            model=model,
            transcript_words=transcript_words,
        )
        if aligned_lrc and confidence > best_confidence:
            best_confidence = confidence
            best_aligned_lrc = aligned_lrc

        if confidence >= 0.55:
            break
        if confidence >= 0.35 and idx == len(top_candidates) - 1:
            break

    if best_aligned_lrc:
        song_path.write_text(best_aligned_lrc, encoding="utf-8")


def resync_lyrics_with_ai(
    song_dir: Path,
    raw_lyrics_text: Optional[str] = None,
    progress_cb: Optional[Callable[[str, Optional[float]], None]] = None,
) -> tuple[str, float]:
    """Force-align existing or provided lyrics line-by-line to vocals.mp3 and push live to the viewer."""
    vocals_path = song_dir / "vocals.mp3"
    if not vocals_path.exists():
        raise FileNotFoundError("vocals.mp3 not found; separate stems first.")

    song_path = song_dir / "song.lrc"
    if raw_lyrics_text is None:
        if not song_path.exists():
            raise ValueError("No lyrics text available to sync.")
        raw_lyrics_text = song_path.read_text(encoding="utf-8", errors="ignore")

    if not raw_lyrics_text or not raw_lyrics_text.strip():
        raise ValueError("No lyrics text available to sync.")

    if progress_cb:
        progress_cb("Loading Whisper model...", 0.15)
    model = load_alignment_model()

    if progress_cb:
        progress_cb("Transcribing vocals to find anchors...", 0.35)
    _, lang, transcript_words, model = transcribe_vocals_with_words(vocals_path, model=model)

    if progress_cb:
        progress_cb(f"Aligning lyrics to vocals ({lang or 'auto'})...", 0.55)
    aligned_lrc, confidence = align_lyrics_to_vocals(
        vocals_path,
        raw_lyrics_text,
        language=lang,
        model=model,
        transcript_words=transcript_words,
    )

    song_path.write_text(aligned_lrc, encoding="utf-8")
    get_sync_state().update_song_lyrics(song_dir.name, parse_lrc_file(song_path))

    if progress_cb:
        progress_cb(f"Synced (confidence {confidence:.0%})", 1.0)
    return aligned_lrc, confidence

def extract_audio_torchcrepe(audio_path: Path, song_dir: Path, progress_cb: Optional[Callable[[str, Optional[float]], None]] = None):
    if progress_cb:
        progress_cb("Loading audio (CREPE models)...", 0.05)
    # 1. Load Audio (CREPE models expect exactly 16kHz)
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    # Convert numpy array to PyTorch tensor and add a batch dimension: shape (1, T)
    audio_tensor = torch.tensor(y).unsqueeze(0)
    
    # Automatically use GPU if available, otherwise CPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if progress_cb:
        progress_cb("Extracting pitch using torchcrepe...", 0.3)
    # 2. Extract Pitch using Torchcrepe
    # 10ms step size at 16kHz = 160 samples per hop
    hop_length = int(16000 / 100) 
    fmin = librosa.note_to_hz('E2')
    fmax = librosa.note_to_hz('G5')
    
    # Torchcrepe uses Viterbi decoding by default to prevent octave drops
    pitch, periodicity = torchcrepe.predict(
        audio_tensor,
        sample_rate=16000,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        model='full', # Use 'tiny' if 'full' is too slow
        batch_size=2048,
        device=device,
        return_periodicity=True # This gives us the confidence score
    )
    
    # Generator chunks for memory and progress? For now, we just pass since predicting takes the bulk, 
    # but since it's viterbi decoding it doesn't give a callback easily. We just output a mid-point task update.
    
    # Move tensors back to CPU, remove batch dimension, convert to numpy
    f0 = pitch.squeeze().cpu().numpy()
    confidence = periodicity.squeeze().cpu().numpy()
    
    # Generate time stamps
    times = librosa.frames_to_time(np.arange(len(f0)), sr=16000, hop_length=hop_length)
    
    if progress_cb:
        progress_cb("Filtering unvoiced frames...", 0.8)
    # 3. Filter out unvoiced frames based on confidence
    confidence_threshold = 0.5 
    f0_filtered = np.where(confidence > confidence_threshold, f0, np.nan)
    
    if progress_cb:
        progress_cb("Applying safe smoothing...", 0.85)
    # 4. Safe Smoothing
    f0_series = pd.Series(f0_filtered)
    smoothed_f0 = f0_series.rolling(window=15, min_periods=1, center=True).median().values
    
    # 5. Safe Quantization
    if progress_cb:
        progress_cb("Applying safe quantization...", 0.90)
    quantized_f0 = np.full_like(smoothed_f0, np.nan)
    valid_idx = ~np.isnan(smoothed_f0) 
    
    if np.any(valid_idx):
        midi_continuous = librosa.hz_to_midi(smoothed_f0[valid_idx])
        midi_quantized = np.round(midi_continuous)
        quantized_f0[valid_idx] = librosa.midi_to_hz(midi_quantized)
    
    # 6. Save Data
    if progress_cb:
        progress_cb("Saving pitch data...", 0.95)
    combined = np.column_stack((times, quantized_f0, confidence))
    np.savetxt(
        song_dir / "pitch.csv", 
        combined, 
        delimiter=",", 
        header="time,frequency,confidence", 
        comments="",
        fmt='%f' 
    )
