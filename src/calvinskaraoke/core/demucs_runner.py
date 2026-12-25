"""Stream Demucs progress without discarding subprocess diagnostics."""

from collections import deque
import re
import subprocess
from typing import Callable, Optional

from core.runtime import configure_ffmpeg


def run_demucs(
    command: list[str],
    progress_cb: Optional[Callable[[str, Optional[float]], None]] = None,
) -> None:
    configure_ffmpeg()
    # Demucs uses stdout for model information and stderr for tqdm/tracebacks.
    # Drain them together so neither pipe can fill and block the subprocess.
    output_tail: deque[str] = deque(maxlen=40)
    expected_passes = 1
    current_pass = 0
    last_pct = 0.0

    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        if process.stdout is not None:
            for line in process.stdout:
                if line.strip():
                    output_tail.append(line.rstrip()[-2000:])

                if progress_cb:
                    bag = re.search(r"bag of (\d+) models", line)
                    if bag:
                        expected_passes = max(1, int(bag.group(1)))

                    match = re.search(r"(\d+)%", line)
                    if match:
                        pct = int(match.group(1)) / 100.0
                        if pct < last_pct and last_pct > 0.8:
                            current_pass += 1
                        last_pct = pct
                        actual_expected = max(expected_passes, current_pass + 1)
                        overall_progress = min(1.0, (current_pass + pct) / actual_expected)
                        progress_cb(
                            f"Separating stems (pass {current_pass + 1}/{actual_expected})... {match.group(1)}%",
                            overall_progress,
                        )

        returncode = process.wait()

    if returncode != 0:
        details = "\n".join(output_tail)[-8000:] or "Demucs produced no diagnostic output."
        hint = ""
        if "FFmpeg is not installed" in details:
            hint = (
                "\nRestart VS Code/the app after changing PATH, or set "
                "CALVINSKARAOKE_FFMPEG_LOCATION to the directory containing "
                "both FFmpeg and FFprobe."
            )
        raise RuntimeError(
            f"Demucs process failed with return code {returncode}.\n"
            f"Demucs output (last messages):\n{details}{hint}"
        )
