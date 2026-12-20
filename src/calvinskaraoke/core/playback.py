from __future__ import annotations

from typing import Any

import streamlit as st

from config import MUSIC_DIR
from core.server import build_song_payload_for_dir, ensure_media_server
from core.sync_state import get_sync_state
from state.session import log_debug_event


def _sync_streamlit_mirror(snapshot: dict[str, Any]) -> None:
    """Keep legacy session_state keys mirrored from the authoritative sync state."""
    st.session_state["queue"] = list(snapshot.get("queue", []))
    st.session_state["current_song"] = snapshot.get("songId")
    st.session_state["is_playing"] = bool(snapshot.get("isPlaying", False))
    st.session_state["current_time"] = float(snapshot.get("effectivePosition", 0.0))


def get_effective_current_time() -> float:
    return get_sync_state().effective_position()


def refresh_playback_time() -> float:
    effective_time = get_effective_current_time()
    st.session_state["current_time"] = effective_time
    return effective_time


def build_song_payload(song_title: str) -> tuple[dict[str, object] | None, str | None]:
    media_server_base_url = ensure_media_server()
    return build_song_payload_for_dir(MUSIC_DIR, media_server_base_url, song_title)


def play_song_at_index(index: int) -> None:
    sync_state = get_sync_state()
    queue = sync_state.get_snapshot().get("queue", [])
    if index < 0 or index >= len(queue):
        st.warning("No song available at that queue position.")
        log_debug_event("play_song_at_index_invalid", index=index, queue_size=len(queue))
        return

    song_title = queue[index]
    payload, error = build_song_payload(song_title)
    if error or not payload:
        st.error(error or f"Could not load '{song_title}'.")
        log_debug_event("play_song_at_index_payload_error", index=index, song_title=song_title, error=error)
        return

    new_queue = [s for i, s in enumerate(queue) if i != index]
    sync_state.set_queue(new_queue)
    snapshot = sync_state.load_song(song_title, payload, auto_play=True)
    _sync_streamlit_mirror(snapshot)
    log_debug_event("play_song_at_index", index=index, song_title=song_title, removed_from_queue=True)


def play_action() -> None:
    sync_state = get_sync_state()
    snapshot = sync_state.play(payload_builder=build_song_payload)
    _sync_streamlit_mirror(snapshot)
    if snapshot.get("lastError"):
        st.warning(str(snapshot["lastError"]))
    log_debug_event("play_action", status=snapshot.get("status"), song=snapshot.get("songId"))


def pause_action() -> None:
    sync_state = get_sync_state()
    snapshot = sync_state.pause()
    _sync_streamlit_mirror(snapshot)
    log_debug_event("pause_action", song=snapshot.get("songId"), position=snapshot.get("position"))


def stop_action() -> None:
    sync_state = get_sync_state()
    snapshot = sync_state.stop()
    _sync_streamlit_mirror(snapshot)
    log_debug_event("stop_action", song=snapshot.get("songId"))


def toggle_play_pause_action() -> None:
    sync_state = get_sync_state()
    snapshot = sync_state.toggle_play_pause(payload_builder=build_song_payload)
    _sync_streamlit_mirror(snapshot)
    log_debug_event("toggle_play_pause_action", status=snapshot.get("status"), song=snapshot.get("songId"))


def next_action() -> None:
    sync_state = get_sync_state()
    queue = sync_state.get_snapshot().get("queue", [])
    if not queue:
        st.warning("Queue is empty. Add songs first.")
        log_debug_event("next_action_empty_queue")
        return

    snapshot = sync_state.next_song(payload_builder=build_song_payload, auto_play=True)
    _sync_streamlit_mirror(snapshot)
    if snapshot.get("lastError"):
        st.error(str(snapshot["lastError"]))
    log_debug_event("next_action", song=snapshot.get("songId"), queue_size=len(snapshot.get("queue", [])))


def add_song_to_queue(song_title: str) -> None:
    sync_state = get_sync_state()
    ok, msg = sync_state.add_to_queue(song_title, payload_builder=build_song_payload)
    snapshot = sync_state.get_snapshot()
    _sync_streamlit_mirror(snapshot)
    if ok:
        st.toast(msg)
    else:
        st.toast(msg)
    log_debug_event("add_song_to_queue", song_title=song_title, ok=ok, message=msg)


def move_queue_item(queue: list[str], from_index: int, to_index: int) -> list[str]:
    updated = queue.copy()
    item = updated.pop(from_index)
    updated.insert(to_index, item)
    get_sync_state().set_queue(updated)
    return updated
