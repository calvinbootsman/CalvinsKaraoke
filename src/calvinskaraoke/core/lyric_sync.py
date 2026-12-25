from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any, Callable, Sequence

DEFAULT_WHISPER_MODEL = "small"

_TIMESTAMP_RE = re.compile(r"[\[<]\d+:\d+(?:\.\d+)?[\]>]")
_FIRST_TIMESTAMP_RE = re.compile(r"[\[<](\d+):(\d+(?:\.\d+)?)[\]>]")
_METADATA_LINE_RE = re.compile(
    r"^\s*\[(?:ar|ti|al|by|offset|length|re|ve|au|id)\s*:.*\]\s*$",
    re.IGNORECASE,
)
_SECTION_LABEL_RE = re.compile(
    r"^\s*[\[(]\s*(?:intro|outro|verse|chorus|pre-?chorus|post-?chorus|bridge|hook|refrain|interlude|solo|instrumental|break|breakdown|rap|drop|skit)"
    r"(?:\s+\d+|\s*[:\-].*?)?\s*[\])]\s*$",
    re.IGNORECASE,
)
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_SAMPLE_RATE = 16000


def format_lrc_timestamp(seconds: float) -> str:
    """Format seconds as a valid LRC timestamp [mm:ss.xx] without 60s rollover."""
    clamped = max(0.0, float(seconds))
    centiseconds = int(round(clamped * 100))
    minutes, rem_centiseconds = divmod(centiseconds, 6000)
    return f"[{minutes:02d}:{rem_centiseconds / 100.0:05.2f}]"


def parse_timed_lrc_lines(lrc_text: str) -> tuple[list[str], list[float | None]]:
    """Strip LRC metadata/headers/blank lines while preserving the first timestamp per line."""
    if not lrc_text:
        return [], []

    lines: list[str] = []
    times: list[float | None] = []
    for raw_line in lrc_text.splitlines():
        if _METADATA_LINE_RE.match(raw_line):
            continue
        ts_match = _FIRST_TIMESTAMP_RE.search(raw_line)
        without_ts = _TIMESTAMP_RE.sub("", raw_line).strip()
        if not without_ts:
            continue
        if _SECTION_LABEL_RE.match(without_ts):
            continue
        lines.append(without_ts)
        if ts_match:
            times.append(int(ts_match.group(1)) * 60 + float(ts_match.group(2)))
        else:
            times.append(None)
    return lines, times


def clean_lrc_lines(lrc_text: str) -> list[str]:
    """Strip LRC timestamps, metadata tags, blank lines, and pure section headers."""
    lines, _ = parse_timed_lrc_lines(lrc_text)
    return lines


def normalize_for_similarity(text: str) -> str:
    """Normalize text for fuzzy matching while preserving Unicode word characters."""
    if not text:
        return ""
    lowered = text.lower()
    stripped = _NON_WORD_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def score_lyrics_against_transcript(lrc_text: str, transcript: str) -> float:
    """Score candidate lyrics against an STT transcript using sequence similarity + token F1."""
    lrc_plain = " ".join(clean_lrc_lines(lrc_text))
    lrc_norm = normalize_for_similarity(lrc_plain)
    transcript_norm = normalize_for_similarity(transcript)
    if not lrc_norm or not transcript_norm:
        return 0.0

    seq_ratio = SequenceMatcher(None, lrc_norm, transcript_norm).ratio()

    lrc_tokens = set(lrc_norm.split())
    transcript_tokens = set(transcript_norm.split())
    overlap = len(lrc_tokens & transcript_tokens)
    if overlap == 0:
        token_f1 = 0.0
    else:
        precision = overlap / len(lrc_tokens)
        recall = overlap / len(transcript_tokens)
        token_f1 = 2.0 * precision * recall / (precision + recall)

    return 0.5 * seq_ratio + 0.5 * token_f1


def extract_transcript_words(result: Any) -> list[tuple[str, float, float]]:
    """Extract normalized (token, start, end) tuples from a Whisper/stable-ts result."""
    words_out: list[tuple[str, float, float]] = []
    for seg in getattr(result, "segments", None) or ():
        for word in getattr(seg, "words", None) or ():
            raw_text = str(getattr(word, "word", "") or getattr(word, "text", "") or "")
            norm = normalize_for_similarity(raw_text)
            if not norm:
                continue
            start = max(0.0, float(getattr(word, "start", 0.0) or 0.0))
            end = max(start, float(getattr(word, "end", start) or start))
            tokens = norm.split()
            for token in tokens:
                words_out.append((token, start, end))
    return words_out


def find_lyric_anchors(
    lines: list[str],
    transcript_words: list[tuple[str, float, float]],
) -> dict[int, tuple[float, float]]:
    """Monotonically match lyric lines to transcript words to produce (est_start, est_end) anchors."""
    if not lines or not transcript_words:
        return {}

    lyric_flat: list[tuple[int, int, str]] = []
    line_lengths: dict[int, int] = {}
    for line_idx, line in enumerate(lines):
        tokens = normalize_for_similarity(line).split()
        line_lengths[line_idx] = len(tokens)
        for pos, tok in enumerate(tokens):
            lyric_flat.append((line_idx, pos, tok))

    if not lyric_flat:
        return {}

    lyric_tokens = [item[2] for item in lyric_flat]
    trans_tokens = [item[0] for item in transcript_words]

    matcher = SequenceMatcher(None, lyric_tokens, trans_tokens, autojunk=False)
    per_line_matches: dict[int, list[tuple[int, float, float]]] = {}

    for a_idx, b_idx, size in matcher.get_matching_blocks():
        if size <= 0:
            continue
        for k in range(size):
            line_idx, word_pos, _ = lyric_flat[a_idx + k]
            line_len = line_lengths[line_idx]
            if size >= 2 or line_len <= 2:
                _, t_start, t_end = transcript_words[b_idx + k]
                per_line_matches.setdefault(line_idx, []).append((word_pos, t_start, t_end))

    anchors: dict[int, tuple[float, float]] = {}
    prev_start = -1.0
    for line_idx in sorted(per_line_matches):
        matches = sorted(per_line_matches[line_idx], key=lambda item: item[0])
        line_len = line_lengths[line_idx]
        min_needed = 2 if line_len > 3 else max(1, (line_len + 1) // 2)
        if len(matches) < min_needed:
            continue

        first_pos, first_t_start, _ = matches[0]
        _, _, last_t_end = matches[-1]
        est_start = max(0.0, first_t_start - 0.25 * first_pos)
        est_end = max(est_start, last_t_end)
        if est_start < prev_start:
            continue
        prev_start = est_start
        anchors[line_idx] = (est_start, est_end)

    return anchors


def build_alignment_windows(
    lines: list[str],
    anchors: dict[int, tuple[float, float]],
    audio_duration: float,
    orig_times: list[float | None] | None = None,
    gap_split_seconds: float = 10.0,
) -> list[tuple[list[int], float, float]]:
    """Group lyric lines into contiguous audio windows anchored to high-confidence matches."""
    if not lines:
        return []
    safe_dur = max(0.0, float(audio_duration))
    if len(anchors) < 2:
        return [(list(range(len(lines))), 0.0, safe_dur)]

    sorted_anchor_idxs = sorted(anchors)
    clusters: list[list[int]] = [[sorted_anchor_idxs[0]]]

    for idx in sorted_anchor_idxs[1:]:
        prev_idx = clusters[-1][-1]
        _, prev_end = anchors[prev_idx]
        curr_start, _ = anchors[idx]
        unanchored_between = max(0, idx - prev_idx - 1)
        if curr_start - prev_end > gap_split_seconds + 3.0 * unanchored_between:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)

    # Track assigned line indices per cluster
    cluster_lines: list[list[int]] = [list(range(c[0], c[-1] + 1)) for c in clusters]

    # Leading unanchored lines join the first cluster
    first_anchor = clusters[0][0]
    if first_anchor > 0:
        cluster_lines[0] = list(range(0, first_anchor)) + cluster_lines[0]

    # Trailing unanchored lines join the last cluster
    last_anchor = clusters[-1][-1]
    if last_anchor < len(lines) - 1:
        cluster_lines[-1] = cluster_lines[-1] + list(range(last_anchor + 1, len(lines)))

    # Assign unanchored lines strictly between consecutive clusters
    for c_idx in range(len(clusters) - 1):
        left_end = clusters[c_idx][-1]
        right_start = clusters[c_idx + 1][0]
        between = list(range(left_end + 1, right_start))
        if not between:
            continue

        left_assign: list[int] = []
        right_assign: list[int] = []

        use_orig = (
            orig_times is not None
            and len(orig_times) == len(lines)
            and orig_times[left_end] is not None
            and orig_times[right_start] is not None
            and all(orig_times[i] is not None for i in between)
        )
        if use_orig:
            assert orig_times is not None
            t_left = float(orig_times[left_end])  # type: ignore[arg-type]
            t_right = float(orig_times[right_start])  # type: ignore[arg-type]
            for i in between:
                ti = float(orig_times[i])  # type: ignore[arg-type]
                if abs(ti - t_left) <= abs(t_right - ti):
                    left_assign.append(i)
                else:
                    right_assign.append(i)
        elif len(between) > 4:
            mid = len(between) // 2
            left_assign = between[:mid]
            right_assign = between[mid:]
        else:
            right_assign = between

        cluster_lines[c_idx].extend(left_assign)
        cluster_lines[c_idx + 1] = right_assign + cluster_lines[c_idx + 1]

    # Compute audio window boundaries for each cluster
    raw_windows: list[tuple[list[int], float, float]] = []
    for c_idx, c_anchors in enumerate(clusters):
        assigned = sorted(cluster_lines[c_idx])
        first_a = c_anchors[0]
        last_a = c_anchors[-1]
        leading_unanchored = sum(1 for i in assigned if i < first_a)
        trailing_unanchored = sum(1 for i in assigned if i > last_a)

        win_start = max(0.0, anchors[first_a][0] - leading_unanchored * 3.5 - 3.0)
        win_end = min(safe_dur, anchors[last_a][1] + trailing_unanchored * 3.5 + 3.0)
        if win_end < win_start:
            win_end = win_start
        raw_windows.append((assigned, win_start, win_end))

    # Resolve overlapping consecutive windows cleanly (merge or split at midpoint)
    windows: list[tuple[list[int], float, float]] = []
    for assigned, win_start, win_end in raw_windows:
        if windows and win_start < windows[-1][2]:
            prev_assigned, prev_start, prev_end = windows[-1]
            # Split at midpoint when anchors themselves do not overlap; otherwise merge
            if win_end > prev_start and (prev_end - win_start) < 20.0:
                midpoint = 0.5 * (prev_end + win_start)
                midpoint = max(prev_start, min(win_end, midpoint))
                windows[-1] = (prev_assigned, prev_start, midpoint)
                win_start = midpoint
            else:
                merged = sorted(prev_assigned + assigned)
                windows[-1] = (merged, prev_start, max(prev_end, win_end))
                continue
        windows.append((assigned, win_start, win_end))

    return windows


def _collect_contiguous_runs(indices: set[int]) -> list[tuple[int, int]]:
    if not indices:
        return []
    sorted_idxs = sorted(indices)
    runs: list[tuple[int, int]] = []
    start = prev = sorted_idxs[0]
    for idx in sorted_idxs[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            runs.append((start, prev))
            start = prev = idx
    runs.append((start, prev))
    return runs


def repair_outlier_lines(
    entries: list[dict[str, Any]],
    orig_times: list[float | None],
    align_slice_fn: Callable[[list[str], float, float], list[dict[str, Any]]] | None = None,
    audio_duration: float = 0.0,
) -> list[dict[str, Any]]:
    """Detect and repair false-latch outlier lines using original LRC spacing and confidence."""
    n = len(entries)
    if n < 2:
        return entries

    updated = [dict(e) for e in entries]
    has_orig = len(orig_times) == n and any(t is not None for t in orig_times)
    safe_dur = max(float(audio_duration or 0.0), max((float(e.get("end", e.get("start", 0.0))) for e in updated), default=0.0))

    # Pass 1: Compare aligned gaps against original LRC spacing
    if has_orig:
        flagged: set[int] = set()
        for i in range(n):
            ot_i = orig_times[i]
            if ot_i is None:
                continue
            conf_i = float(updated[i].get("confidence", 0.0))

            if i + 1 < n and orig_times[i + 1] is not None:
                aligned_gap = float(updated[i + 1]["start"]) - float(updated[i]["start"])
                orig_gap = float(orig_times[i + 1]) - float(ot_i)  # type: ignore[arg-type]
                conf_next = float(updated[i + 1].get("confidence", 0.0))
                if abs(aligned_gap - orig_gap) > 6.0 and (conf_i < conf_next or conf_i < 0.55):
                    flagged.add(i)

            if i - 1 >= 0 and orig_times[i - 1] is not None:
                aligned_gap = float(updated[i]["start"]) - float(updated[i - 1]["start"])
                orig_gap = float(ot_i) - float(orig_times[i - 1])  # type: ignore[arg-type]
                conf_prev = float(updated[i - 1].get("confidence", 0.0))
                if abs(aligned_gap - orig_gap) > 6.0 and (conf_i < conf_prev or conf_i < 0.55):
                    flagged.add(i)

        # Propagate flagging into adjacent low-confidence lines shifted together with a flagged gap
        # (e.g., an intro pair both latched early where only the last line shows the large jump).
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if i in flagged or orig_times[i] is None:
                    continue
                conf_i = float(updated[i].get("confidence", 0.0))
                if conf_i >= 0.55:
                    continue
                if i + 1 < n and (i + 1) in flagged:
                    next_anchor = next(
                        (
                            idx
                            for idx in range(i + 1, n)
                            if idx not in flagged
                            and orig_times[idx] is not None
                            and float(updated[idx].get("confidence", 0.0)) >= 0.50
                        ),
                        None,
                    )
                    if next_anchor is not None:
                        exp_i = float(updated[next_anchor]["start"]) + (
                            float(orig_times[i]) - float(orig_times[next_anchor])  # type: ignore[arg-type]
                        )
                        if abs(float(updated[i]["start"]) - exp_i) > 6.0:
                            flagged.add(i)
                            changed = True
                            continue
                if i - 1 >= 0 and (i - 1) in flagged:
                    prev_anchor = next(
                        (
                            idx
                            for idx in range(i - 1, -1, -1)
                            if idx not in flagged
                            and orig_times[idx] is not None
                            and float(updated[idx].get("confidence", 0.0)) >= 0.50
                        ),
                        None,
                    )
                    if prev_anchor is not None:
                        exp_i = float(updated[prev_anchor]["start"]) + (
                            float(orig_times[i]) - float(orig_times[prev_anchor])  # type: ignore[arg-type]
                        )
                        if abs(float(updated[i]["start"]) - exp_i) > 6.0:
                            flagged.add(i)
                            changed = True

        for a, b in _collect_contiguous_runs(flagged):
            prev_ok = next((idx for idx in range(a - 1, -1, -1) if idx not in flagged and orig_times[idx] is not None), None)
            next_ok = next((idx for idx in range(b + 1, n) if idx not in flagged and orig_times[idx] is not None), None)
            if prev_ok is None and next_ok is None:
                continue

            expected: dict[int, float] = {}
            for i in range(a, b + 1):
                ot_i = orig_times[i]
                if ot_i is None:
                    continue
                if prev_ok is not None and next_ok is not None:
                    # Anchor to whichever neighbor has higher confidence (tie -> closer in index)
                    if float(updated[next_ok].get("confidence", 0.0)) > float(updated[prev_ok].get("confidence", 0.0)):
                        anchor_idx = next_ok
                    elif float(updated[prev_ok].get("confidence", 0.0)) > float(updated[next_ok].get("confidence", 0.0)):
                        anchor_idx = prev_ok
                    else:
                        anchor_idx = prev_ok if (i - prev_ok) <= (next_ok - i) else next_ok
                else:
                    anchor_idx = prev_ok if prev_ok is not None else next_ok  # type: ignore[assignment]
                exp_t = float(updated[anchor_idx]["start"]) + (float(ot_i) - float(orig_times[anchor_idx]))  # type: ignore[arg-type]
                expected[i] = max(0.0, exp_t)

            if not expected:
                continue

            prev_bound = float(updated[prev_ok]["start"]) if prev_ok is not None else 0.0
            next_bound = float(updated[next_ok]["start"]) if next_ok is not None else safe_dur
            if next_bound < prev_bound:
                next_bound = prev_bound

            min_exp = min(expected.values())
            max_exp = max(expected.values())
            win_start = max(prev_bound, min_exp - 2.5)
            win_end = min(next_bound, max_exp + 2.5)

            realigned: list[dict[str, Any]] = []
            sub_lines = [str(updated[i]["text"]) for i in range(a, b + 1)]
            if align_slice_fn is not None and (win_end - win_start) >= 0.5:
                try:
                    realigned = align_slice_fn(sub_lines, win_start, win_end)
                except Exception:
                    realigned = []

            use_realigned = len(realigned) == len(sub_lines)
            for offset_idx, i in enumerate(range(a, b + 1)):
                exp_t = max(prev_bound, min(next_bound, expected.get(i, updated[i]["start"])))
                if use_realigned:
                    cand = realigned[offset_idx]
                    cand_conf = float(cand.get("confidence", 0.0))
                    cand_start = float(cand.get("start", exp_t))
                    if cand_conf >= 0.25 and abs(cand_start - exp_t) <= 4.0:
                        updated[i] = dict(cand)
                        continue
                updated[i]["start"] = exp_t
                updated[i]["end"] = max(exp_t, float(updated[i].get("end", exp_t)))

    # Pass 2: Plain-lyrics / large-gap leading false-latch repair
    if align_slice_fn is not None:
        i = 0
        while i < n - 1:
            # Look for a run of 1-2 low-confidence lines followed by a >12s gap to a confident line
            if float(updated[i].get("confidence", 0.0)) < 0.35:
                run_end = i
                if (
                    i + 1 < n - 1
                    and float(updated[i + 1].get("confidence", 0.0)) < 0.35
                    and (float(updated[i + 1]["start"]) - float(updated[i]["start"])) <= 10.0
                ):
                    run_end = i + 1
                next_ok = run_end + 1
                if (
                    next_ok < n
                    and float(updated[next_ok].get("confidence", 0.0)) >= 0.50
                    and (float(updated[next_ok]["start"]) - float(updated[run_end]["start"])) > 12.0
                ):
                    prev_bound = float(updated[i - 1]["end"]) if i > 0 else 0.0
                    next_start = float(updated[next_ok]["start"])
                    run_len = run_end - i + 1
                    win_start = max(prev_bound, next_start - run_len * 3.5 - 2.5)
                    win_end = next_start
                    if (win_end - win_start) >= 0.5:
                        sub_lines = [str(updated[k]["text"]) for k in range(i, run_end + 1)]
                        try:
                            realigned = align_slice_fn(sub_lines, win_start, win_end)
                        except Exception:
                            realigned = []
                        if len(realigned) == run_len:
                            for offset_idx, k in enumerate(range(i, run_end + 1)):
                                updated[k] = dict(realigned[offset_idx])
                    i = next_ok
                    continue
            i += 1

    # Re-enforce monotonic non-decreasing timestamps
    prev_start = 0.0
    for entry in updated:
        start = max(prev_start, max(0.0, float(entry.get("start", 0.0))))
        entry["start"] = start
        entry["end"] = max(start, float(entry.get("end", start)))
        prev_start = start

    return updated


def extract_aligned_lrc(lines: list[str], segments: Sequence[Any]) -> tuple[str, float]:
    """Convert aligned stable-ts segments into monotonic LRC text plus mean word confidence."""
    if not segments:
        return "", 0.0

    use_original_lines = len(segments) == len(lines)
    lrc_lines: list[str] = []
    all_probs: list[float] = []
    prev_start = 0.0

    for idx, seg in enumerate(segments):
        text = lines[idx] if use_original_lines else str(getattr(seg, "text", "")).strip()
        if not text:
            continue

        raw_start = float(getattr(seg, "start", 0.0) or 0.0)
        start = max(prev_start, max(0.0, raw_start))
        prev_start = start

        for word in getattr(seg, "words", None) or ():
            prob = getattr(word, "probability", None)
            if prob is not None:
                all_probs.append(float(prob))

        lrc_lines.append(f"{format_lrc_timestamp(start)} {text}")

    mean_confidence = sum(all_probs) / len(all_probs) if all_probs else 0.0
    return ("\n".join(lrc_lines) + "\n") if lrc_lines else "", mean_confidence


def load_alignment_model(model_name: str = DEFAULT_WHISPER_MODEL) -> Any:
    """Load a stable-ts Whisper model on CUDA if available, otherwise CPU."""
    from config import WHISPER_MODEL_DIR

    import stable_whisper
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return stable_whisper.load_model(model_name, device=device, download_root=str(WHISPER_MODEL_DIR))


def detect_vocal_language(vocals_path: Path, model: Any) -> str:
    """Detect vocal language using the highest-energy 30s window to avoid instrumental intros."""
    import numpy as np
    import whisper

    try:
        audio = whisper.load_audio(str(vocals_path))
        window_size = 480_000  # 30s at 16 kHz
        step_size = 240_000  # 15s stride

        if len(audio) <= window_size:
            chunk = audio
        else:
            best_start = 0
            best_rms = -1.0
            for start in range(0, len(audio) - window_size + 1, step_size):
                candidate = audio[start : start + window_size]
                rms = float(np.sqrt(np.mean(candidate * candidate)))
                if rms > best_rms:
                    best_rms = rms
                    best_start = start
            chunk = audio[best_start : best_start + window_size]

        chunk = whisper.pad_or_trim(chunk)
        mel = whisper.log_mel_spectrogram(chunk, n_mels=model.dims.n_mels).to(model.device)
        _, probs = model.detect_language(mel)
        if probs:
            return max(probs, key=probs.get)
    except Exception:
        pass
    return "en"


def transcribe_vocals_with_words(
    vocals_path: Path,
    model: Any = None,
    model_name: str = DEFAULT_WHISPER_MODEL,
) -> tuple[str, str | None, list[tuple[str, float, float]], Any]:
    """Transcribe isolated vocals with automatic language detection and word timestamps."""
    if model is None:
        model = load_alignment_model(model_name)

    result = model.transcribe(str(vocals_path), language=None, suppress_silence=True)
    transcript = str(getattr(result, "text", "") or "").strip()
    detected_lang = getattr(result, "language", None)
    words = extract_transcript_words(result)
    return transcript, detected_lang, words, model


def transcribe_vocals(
    vocals_path: Path,
    model: Any = None,
    model_name: str = DEFAULT_WHISPER_MODEL,
) -> tuple[str, str | None, Any]:
    """Transcribe isolated vocals with automatic language detection."""
    transcript, detected_lang, _words, model = transcribe_vocals_with_words(
        vocals_path,
        model=model,
        model_name=model_name,
    )
    return transcript, detected_lang, model


def align_lyrics_to_vocals(
    vocals_path: Path,
    raw_lyrics_text: str,
    language: str | None = None,
    model: Any = None,
    model_name: str = DEFAULT_WHISPER_MODEL,
    transcript_words: list[tuple[str, float, float]] | None = None,
) -> tuple[str, float]:
    """Force-align known lyrics line-by-line using anchor-guided windows and outlier repair."""
    import whisper

    lines, orig_times = parse_timed_lrc_lines(raw_lyrics_text)
    if not lines:
        return raw_lyrics_text, 0.0

    if model is None:
        model = load_alignment_model(model_name)

    if transcript_words is None:
        _, detected_lang, transcript_words, model = transcribe_vocals_with_words(
            vocals_path,
            model=model,
            model_name=model_name,
        )
        if not language and detected_lang:
            language = detected_lang

    if not language:
        language = detect_vocal_language(vocals_path, model)

    audio = whisper.load_audio(str(vocals_path))
    audio_duration = len(audio) / float(_SAMPLE_RATE)

    anchors = find_lyric_anchors(lines, transcript_words)
    windows = build_alignment_windows(lines, anchors, audio_duration, orig_times=orig_times)

    def align_slice(sub_lines: list[str], win_start: float, win_end: float) -> list[dict[str, Any]]:
        if not sub_lines or (win_end - win_start) < 0.5:
            return []
        s_idx = max(0, int(win_start * _SAMPLE_RATE))
        e_idx = min(len(audio), int(win_end * _SAMPLE_RATE))
        audio_slice = audio[s_idx:e_idx]
        if len(audio_slice) < int(0.5 * _SAMPLE_RATE):
            return []

        result = model.align(
            audio_slice,
            "\n".join(sub_lines),
            language=language,
            original_split=True,
            suppress_silence=True,
        )
        if result is None:
            return []

        segments = list(result.segments)
        use_original = len(segments) == len(sub_lines)
        out: list[dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            text = sub_lines[idx] if use_original else str(getattr(seg, "text", "")).strip()
            start = max(0.0, float(getattr(seg, "start", 0.0) or 0.0) + win_start)
            end = max(start, float(getattr(seg, "end", start - win_start) or 0.0) + win_start)
            probs = [
                float(getattr(w, "probability"))
                for w in (getattr(seg, "words", None) or ())
                if getattr(w, "probability", None) is not None
            ]
            conf = sum(probs) / len(probs) if probs else 0.0
            out.append({"text": text, "start": start, "end": end, "confidence": conf, "probs": probs})
        return out

    entries_by_idx: dict[int, dict[str, Any]] = {}
    fallback_entries: list[dict[str, Any]] = []
    exact_match = True

    for line_indices, win_start, win_end in windows:
        sub_lines = [lines[i] for i in line_indices]
        aligned = align_slice(sub_lines, win_start, win_end)
        if len(aligned) == len(line_indices):
            for i, entry in zip(line_indices, aligned):
                entries_by_idx[i] = entry
        else:
            exact_match = False
            fallback_entries.extend(aligned)

    if exact_match and len(entries_by_idx) == len(lines):
        entries = [entries_by_idx[i] for i in range(len(lines))]
        entries = repair_outlier_lines(
            entries,
            orig_times,
            align_slice_fn=align_slice,
            audio_duration=audio_duration,
        )
    else:
        entries = fallback_entries or [entries_by_idx[i] for i in sorted(entries_by_idx)]
        entries = repair_outlier_lines(
            entries,
            [None] * len(entries),
            align_slice_fn=align_slice,
            audio_duration=audio_duration,
        )

    if not entries:
        return "", 0.0

    lrc_lines: list[str] = []
    all_probs: list[float] = []
    prev_start = 0.0
    for entry in entries:
        text = str(entry.get("text", "")).strip()
        if not text:
            continue
        start = max(prev_start, max(0.0, float(entry.get("start", 0.0))))
        prev_start = start
        lrc_lines.append(f"{format_lrc_timestamp(start)} {text}")
        probs = entry.get("probs") or []
        if probs:
            all_probs.extend(float(p) for p in probs)
        elif entry.get("confidence") is not None:
            all_probs.append(float(entry["confidence"]))

    mean_confidence = sum(all_probs) / len(all_probs) if all_probs else 0.0
    return ("\n".join(lrc_lines) + "\n") if lrc_lines else "", mean_confidence
