import streamlit as st
from config import MUSIC_DIR
from core.server import ensure_media_server
from state.playback import sync_playback_with_queue
from state.session import (
    hydrate_session_from_runtime_state,
    initialize_playback_state,
    initialize_queue_state,
    persist_runtime_state,
)

st.set_page_config(
    layout="wide",
    page_title="Calvin's Karaoke",
    initial_sidebar_state="collapsed",
)

MUSIC_DIR.mkdir(exist_ok=True)
MEDIA_URL = ensure_media_server()
hydrate_session_from_runtime_state()
initialize_queue_state()
initialize_playback_state()
sync_playback_with_queue()
persist_runtime_state()

# Hide Streamlit chrome and mount the full-viewport consumer music app shell seamlessly.
st.markdown(
    f"""
    <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background: #0A0A0F !important;
            overflow: hidden !important;
            margin: 0 !important;
            padding: 0 !important;
            height: 100vh !important;
            width: 100vw !important;
        }}
        header[data-testid="stHeader"],
        footer,
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stSidebar"] {{
            display: none !important;
        }}
        .block-container {{
            padding: 0 !important;
            margin: 0 !important;
            max-width: 100vw !important;
        }}
        .calvins-app-frame {{
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            border: none;
            margin: 0;
            padding: 0;
            background: #0A0A0F;
            z-index: 999999;
        }}
    </style>
    <iframe
        class="calvins-app-frame"
        src="{MEDIA_URL}/app"
        allow="autoplay; microphone; clipboard-read; clipboard-write"
        title="Calvin's Karaoke"
    ></iframe>
    """,
    unsafe_allow_html=True,
)
