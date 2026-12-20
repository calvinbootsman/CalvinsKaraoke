import streamlit as st

from core.server import ensure_media_server


def render_overview_player() -> None:
    """Render the single, never-reloading Control Panel iframe backed by the HTTP/SSE sync hub."""
    st.subheader("Playback controls")
    media_url = ensure_media_server()
    st.iframe(f"{media_url}/control", height=295)
