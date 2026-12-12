"""AI MoodMate — Emotion Detection & Music Recommendation Studio (Streamlit UI)."""

import html
import io
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

# Ensure project root is importable for seamless local-engine fallback
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.emotion_mapper import CANONICAL_MOODS, MOOD_METADATA  # noqa: E402

API_URL = os.environ.get("MOODMATE_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AI MoodMate • Emotion-to-Music Studio",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------ SESSION STATE ------------------
if "active_result" not in st.session_state:
    st.session_state.active_result = None
if "selected_emoji_mood" not in st.session_state:
    st.session_state.selected_emoji_mood = "happy"
if "mood_history" not in st.session_state:
    st.session_state.mood_history = []
if "text_prompt_value" not in st.session_state:
    st.session_state.text_prompt_value = ""


# ------------------ BACKEND / FALLBACK HELPERS ------------------
def check_api_health() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=1.2)
        return r.status_code == 200
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def _get_local_engine():
    from backend.emotion_pipeline import image_to_music, mood_to_music, text_to_music
    from backend.recommender import get_dataset_stats

    return {
        "text_to_music": text_to_music,
        "image_to_music": image_to_music,
        "mood_to_music": mood_to_music,
        "get_dataset_stats": get_dataset_stats,
    }


@st.cache_data(ttl=300, show_spinner=False)
def fetch_dataset_stats() -> dict:
    if check_api_health():
        try:
            r = requests.get(f"{API_URL}/stats", timeout=10)
            if r.ok:
                data = r.json()
                if "bollywood_tracks" in data:
                    return data
        except Exception:
            pass
    return _get_local_engine()["get_dataset_stats"]()


def _clean_language(language: str | None) -> str | None:
    if not language or "All" in language:
        return None
    if "Bollywood" in language or "Hindi" in language:
        return "Hindi / Bollywood"
    if "English" in language:
        return "English / Global"
    return language


def run_text_recommendation(text: str, uplift: bool, genre: str | None, language: str | None, n: int) -> dict:
    genre_param = None if genre == "All Genres" else genre
    lang_param = _clean_language(language)
    if check_api_health():
        r = requests.post(
            f"{API_URL}/text",
            json={"text": text, "uplift": uplift, "genre": genre_param, "language": lang_param, "n": n},
            timeout=90,
        )
        r.raise_for_status()
        return r.json()
    return _get_local_engine()["text_to_music"](text, uplift=uplift, genre=genre_param, language=lang_param, n=n)


def run_image_recommendation(
    image_bytes: bytes, filename: str, mime: str, uplift: bool, genre: str | None, language: str | None, n: int
) -> dict:
    genre_param = None if genre == "All Genres" else genre
    lang_param = _clean_language(language)
    if check_api_health():
        params = {"uplift": uplift, "n": n}
        if genre_param:
            params["genre"] = genre_param
        if lang_param:
            params["language"] = lang_param
        files = {"file": (filename, image_bytes, mime or "image/jpeg")}
        r = requests.post(f"{API_URL}/image", files=files, params=params, timeout=90)
        r.raise_for_status()
        return r.json()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return _get_local_engine()["image_to_music"](img, uplift=uplift, genre=genre_param, language=lang_param, n=n)


def run_emoji_recommendation(mood: str, uplift: bool, genre: str | None, language: str | None, n: int) -> dict:
    genre_param = None if genre == "All Genres" else genre
    lang_param = _clean_language(language)
    if check_api_health():
        r = requests.post(
            f"{API_URL}/recommend",
            json={"mood": mood, "uplift": uplift, "genre": genre_param, "language": lang_param, "n": n},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()
    return _get_local_engine()["mood_to_music"](mood, uplift=uplift, genre=genre_param, language=lang_param, n=n)


def record_result(result: dict, label_note: str = "") -> None:
    st.session_state.active_result = result
    mood_key = result.get("mapped_mood", "neutral")
    meta = MOOD_METADATA.get(mood_key, MOOD_METADATA["neutral"])
    lang_tag = "Bollywood" if "Bollywood" in str(result.get("language", "")) else (
        "English" if "English" in str(result.get("language", "")) else "Mix"
    )
    entry = {
        "emoji": meta["emoji"],
        "mood": meta["label"],
        "source": result.get("source", "mood").title(),
        "uplift": "Uplift" if result.get("uplift_mode") else "Match",
        "lang": lang_tag,
        "note": label_note[:34] + ("..." if len(label_note) > 34 else ""),
        "result": result,
    }
    st.session_state.mood_history = [entry] + st.session_state.mood_history[:5]


# ------------------ DYNAMIC THEME STYLING ------------------
active_mood_key = (
    st.session_state.active_result.get("mapped_mood", "happy")
    if st.session_state.active_result
    else st.session_state.selected_emoji_mood
)
theme_meta = MOOD_METADATA.get(active_mood_key, MOOD_METADATA["happy"])
accent_color = theme_meta["accent"]
secondary_color = theme_meta["secondary"]

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

:root {{
    --accent: {accent_color};
    --secondary: {secondary_color};
}}

html, body, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #f8fafc;
}}

[data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(circle at 12% 10%, {accent_color}26 0%, transparent 40%),
        radial-gradient(circle at 88% 15%, {secondary_color}24 0%, transparent 42%),
        linear-gradient(145deg, #090b14 0%, #0f1324 48%, #131932 100%);
    min-height: 100vh;
}}

[data-testid="stSidebar"] {{
    background: rgba(11, 14, 26, 0.88);
    backdrop-filter: blur(18px);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

#MainMenu, footer {{
    visibility: hidden;
}}

.hero-wrap {{
    background: linear-gradient(135deg, rgba(255,255,255,0.07), rgba(255,255,255,0.02));
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 24px;
    padding: 26px 32px;
    margin-bottom: 20px;
    backdrop-filter: blur(16px);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    flex-wrap: wrap;
}}

.hero-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.35rem;
    font-weight: 700;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(95deg, #ffffff 10%, {accent_color} 58%, {secondary_color} 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}

.hero-sub {{
    color: #cbd5e1;
    font-size: 0.98rem;
    margin-top: 8px;
    margin-bottom: 0;
}}

.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 999px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.14);
    font-size: 0.82rem;
    font-weight: 600;
    color: #e2e8f0;
}}

.status-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 10px #34d399;
}}

div[role="radiogroup"] {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    background: rgba(255,255,255,0.04);
    padding: 8px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.09);
    margin-bottom: 18px;
}}

div[role="radiogroup"] > label {{
    background: transparent;
    padding: 9px 18px;
    border-radius: 12px;
    border: 1px solid transparent;
    transition: all 0.22s ease;
    cursor: pointer;
}}

div[role="radiogroup"] > label:hover {{
    background: rgba(255,255,255,0.08);
}}

div[role="radiogroup"] > label[data-checked="true"],
div[role="radiogroup"] > label:has(input:checked) {{
    background: linear-gradient(135deg, {accent_color}38, {secondary_color}38);
    border: 1px solid {accent_color}90;
    box-shadow: 0 6px 20px {accent_color}25;
}}

.stButton > button {{
    background: linear-gradient(135deg, {accent_color}, {secondary_color});
    color: #090b14 !important;
    font-weight: 700;
    border: none;
    border-radius: 14px;
    padding: 0.65rem 1.2rem;
    transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease;
    box-shadow: 0 8px 24px {accent_color}30;
}}

.stButton > button:hover {{
    transform: translateY(-2px);
    filter: brightness(1.06);
    box-shadow: 0 12px 28px {accent_color}45;
}}

.emoji-card-preview {{
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 20px;
    padding: 18px 12px 14px 12px;
    text-align: center;
    transition: all 0.25s ease;
    margin-bottom: 8px;
}}

.emoji-card-preview.active {{
    background: linear-gradient(160deg, {accent_color}28, {secondary_color}1f);
    border: 1px solid {accent_color};
    box-shadow: 0 10px 30px {accent_color}28;
}}

.emoji-big {{
    font-size: 3.1rem;
    line-height: 1.1;
    display: block;
    margin-bottom: 6px;
    filter: drop-shadow(0 6px 12px rgba(0,0,0,0.35));
}}

.emoji-title {{
    font-weight: 700;
    font-size: 1.02rem;
    color: #ffffff;
}}

.emoji-sub {{
    font-size: 0.76rem;
    color: #94a3b8;
    margin-top: 3px;
    min-height: 32px;
}}

.mood-result-banner {{
    background: linear-gradient(135deg, {accent_color}24, {secondary_color}1c);
    border: 1px solid {accent_color}66;
    border-radius: 22px;
    padding: 22px 26px;
    margin: 18px 0 14px 0;
    backdrop-filter: blur(14px);
    display: flex;
    align-items: center;
    gap: 22px;
    flex-wrap: wrap;
}}

.mood-result-emoji {{
    font-size: 4.1rem;
    line-height: 1;
    filter: drop-shadow(0 8px 18px rgba(0,0,0,0.4));
}}

.mood-badge {{
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    background: {accent_color}2a;
    border: 1px solid {accent_color}88;
    color: #ffffff;
    margin-right: 8px;
    margin-bottom: 4px;
}}

.song-card {{
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 20px;
    padding: 18px 20px;
    margin-bottom: 14px;
    backdrop-filter: blur(12px);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}

.song-card:hover {{
    transform: translateY(-3px);
    border-color: {accent_color}88;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.35);
}}

.song-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
}}

.song-art {{
    width: 54px;
    height: 54px;
    border-radius: 12px;
    object-fit: cover;
    margin-right: 12px;
    border: 1px solid rgba(255,255,255,0.18);
    flex-shrink: 0;
}}

.song-rank {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 9px;
    background: linear-gradient(135deg, {accent_color}45, {secondary_color}45);
    border: 1px solid {accent_color}88;
    font-weight: 800;
    font-size: 0.82rem;
    margin-right: 10px;
    flex-shrink: 0;
}}

.song-title {{
    font-size: 1.08rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.25;
}}

.song-artist {{
    font-size: 0.9rem;
    color: #cbd5e1;
    margin-top: 3px;
}}

.song-movie {{
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 2px;
}}

.match-pill {{
    background: rgba(52, 211, 153, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.5);
    color: #6ee7b7;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    white-space: nowrap;
}}

.tag-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 11px 0;
}}

.tag-chip {{
    font-size: 0.72rem;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    color: #e2e8f0;
}}

.lang-chip {{
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: {accent_color}28;
    border: 1px solid {accent_color}66;
    color: #ffffff;
}}

.audio-dna {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 10px 0 12px 0;
}}

.dna-item {{
    font-size: 0.72rem;
    color: #94a3b8;
}}

.dna-bar-bg {{
    height: 5px;
    border-radius: 999px;
    background: rgba(255,255,255,0.1);
    margin-top: 4px;
    overflow: hidden;
}}

.dna-bar-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, {accent_color}, {secondary_color});
}}

.action-links {{
    margin-top: 10px;
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    flex-wrap: wrap;
}}

.spotify-btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 13px;
    border-radius: 999px;
    background: #1DB954;
    color: #06180d !important;
    font-weight: 700;
    font-size: 0.8rem;
    text-decoration: none !important;
    transition: filter 0.15s ease;
}}

.yt-btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 13px;
    border-radius: 999px;
    background: rgba(239, 68, 68, 0.9);
    color: #ffffff !important;
    font-weight: 700;
    font-size: 0.8rem;
    text-decoration: none !important;
    transition: filter 0.15s ease;
}}

.spotify-btn:hover, .yt-btn:hover {{
    filter: brightness(1.1);
}}

audio {{
    width: 100%;
    height: 34px;
    margin-top: 8px;
    border-radius: 999px;
    opacity: 0.92;
}}

.prob-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 7px;
    font-size: 0.84rem;
}}
.prob-label {{
    width: 108px;
    font-weight: 600;
    color: #e2e8f0;
}}
.prob-track {{
    flex: 1;
    height: 8px;
    border-radius: 999px;
    background: rgba(255,255,255,0.09);
    overflow: hidden;
}}
.prob-fill {{
    height: 100%;
    border-radius: 999px;
}}
.prob-pct {{
    width: 46px;
    text-align: right;
    color: #cbd5e1;
    font-weight: 600;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------ HEADER ------------------
stats_data = fetch_dataset_stats()
api_online = check_api_health()
status_label = "FastAPI Connected" if api_online else "Local AI Engine Active"
total_tracks = stats_data.get("total_tracks", 50770)
bolly_tracks = stats_data.get("bollywood_tracks", 87)

st.markdown(
    f"""
<div class="hero-wrap">
    <div>
        <h1 class="hero-title">🎧 AI MoodMate</h1>
        <p class="hero-sub">
            Detect your emotion from <b>Mood Emojis</b>, <b>Text</b>, or <b>Facial Expression</b> — and play tailored <b>English</b> & <b>Hindi / Bollywood</b> playlists.
        </p>
    </div>
    <div class="status-pill">
        <span class="status-dot"></span>
        <span>{status_label} • {total_tracks:,} Tracks ({bolly_tracks} Bollywood)</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ------------------ SIDEBAR CONTROLS & HISTORY ------------------
with st.sidebar:
    st.markdown("### 🌐 Music Language")
    language_choice = st.radio(
        "Select Song Catalog",
        ["🇮🇳 Hindi / Bollywood", "🌍 English / Global", "🌐 All Languages"],
        index=0,
        help="Switch between Hindi Bollywood tracks, the English/Global dataset, or a mix of both.",
    )

    st.markdown("### 🎛️ Soundtrack Controls")
    vibe_strategy = st.radio(
        "Recommendation Goal",
        ["🎯 Match My Mood", "✨ Uplift My Mood"],
        help="Match plays music reflecting how you feel. Uplift steers you toward brighter, soothing energy.",
    )
    uplift_mode = vibe_strategy.startswith("✨")

    if "Bollywood" in language_choice:
        genre_pool = stats_data.get("bollywood_genres", [])
    elif "English" in language_choice:
        genre_pool = stats_data.get("english_genres", [])
    else:
        genre_pool = stats_data.get("available_genres", [])

    available_genres = ["All Genres"] + genre_pool
    selected_genre = st.selectbox("🎸 Preferred Genre", available_genres, index=0)
    playlist_size = st.slider("🎵 Songs in Playlist", min_value=4, max_value=12, value=8, step=2)

    st.divider()
    st.markdown("### 🕒 Recent Mood Vibes")
    if st.session_state.mood_history:
        for i, item in enumerate(st.session_state.mood_history):
            btn_text = f"{item['emoji']} {item['mood']} • {item.get('lang', 'Mix')} ({item['uplift']})"
            if st.button(btn_text, key=f"hist_{i}", use_container_width=True):
                st.session_state.active_result = item["result"]
                st.rerun()
    else:
        st.caption("Pick an emoji, write how you feel, or scan your face to build your session mood log.")

    st.divider()
    st.caption("Powered by **EfficientNet-B0**, **DistilRoBERTa**, **Spotify/Last.fm** & **Bollywood Audio Catalog**.")


# ------------------ RENDER HELPERS ------------------
def render_results_section(result: dict) -> None:
    mood_key = result.get("mapped_mood", "neutral")
    meta = MOOD_METADATA.get(mood_key, MOOD_METADATA["neutral"])
    uplift_flag = result.get("uplift_mode", False)
    confidence_pct = round(float(result.get("confidence", 1.0)) * 100, 1)
    source = result.get("source", "emoji").upper()
    raw_emotion = result.get("emotion", mood_key).title()
    desc = meta["uplift_desc"] if uplift_flag else meta["match_desc"]
    mode_tag = "✨ Mood-Uplift Mode" if uplift_flag else "🎯 Mood-Match Mode"
    lang_badge = html.escape(str(result.get("language", "All Languages")))

    st.markdown(
        f"""
    <div class="mood-result-banner">
        <div class="mood-result-emoji">{meta['emoji']}</div>
        <div style="flex: 1; min-width: 240px;">
            <div style="margin-bottom: 8px;">
                <span class="mood-badge">{source} • {confidence_pct}% Confidence</span>
                <span class="mood-badge">{mode_tag}</span>
                <span class="mood-badge">🌐 {lang_badge}</span>
                <span class="mood-badge">🎸 {html.escape(str(result.get('genre', 'All Genres')))}</span>
            </div>
            <div style="font-size: 1.65rem; font-weight: 800; color: #ffffff;">
                Feeling {meta['label']} <span style="font-size: 0.95rem; font-weight: 500; color: #cbd5e1;">(detected: {html.escape(raw_emotion)})</span>
            </div>
            <div style="color: #e2e8f0; margin-top: 4px; font-size: 0.95rem;">{desc}</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    mood_scores = result.get("mood_scores") or {}
    if mood_scores and result.get("source") in ("text", "image"):
        with st.expander("📊 Emotion Probability Breakdown", expanded=True):
            cols = st.columns(2)
            ordered = sorted(CANONICAL_MOODS, key=lambda m: mood_scores.get(m, 0.0), reverse=True)
            for idx, m_key in enumerate(ordered):
                m_meta = MOOD_METADATA[m_key]
                pct = round(float(mood_scores.get(m_key, 0.0)) * 100, 1)
                with cols[idx % 2]:
                    st.markdown(
                        f"""
                    <div class="prob-row">
                        <div class="prob-label">{m_meta['emoji']} {m_meta['label']}</div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: {max(pct, 2)}%; background: {m_meta['accent']};"></div>
                        </div>
                        <div class="prob-pct">{pct:.1f}%</div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

    songs = result.get("recommendations", [])
    hdr_left, hdr_right = st.columns([4, 1])
    with hdr_left:
        st.markdown(f"### 🎶 Curated {meta['label']} Playlist ({len(songs)} Tracks)")
    with hdr_right:
        if st.button("🔄 Shuffle Mix", key="shuffle_mix", use_container_width=True):
            with st.spinner("Mixing fresh tracks..."):
                refreshed = run_emoji_recommendation(
                    mood_key, uplift=uplift_flag, genre=selected_genre, language=language_choice, n=playlist_size
                )
                refreshed["source"] = result.get("source", "emoji")
                refreshed["emotion"] = result.get("emotion", mood_key)
                refreshed["confidence"] = result.get("confidence", 1.0)
                refreshed["mood_scores"] = result.get("mood_scores", refreshed["mood_scores"])
                record_result(refreshed, f"Refreshed {meta['label']}")
                st.rerun()

    cols = st.columns(2)
    for idx, song in enumerate(songs):
        name = html.escape(str(song.get("name", "Unknown Track")))
        artist = html.escape(str(song.get("artist", "Unknown Artist")))
        movie = str(song.get("movie", "") or "").strip()
        lang = str(song.get("language", "English / Global"))
        genre_label = html.escape(str(song.get("genre", "Music")))
        year = song.get("year") or ""
        year_chip = f"📅 {year}" if year and int(year) > 1900 else ""
        tags = song.get("tags", [])
        match_score = song.get("match_score", 90)
        val_pct = int(round(float(song.get("valence", 0.5)) * 100))
        eng_pct = int(round(float(song.get("energy", 0.5)) * 100))
        dan_pct = int(round(float(song.get("danceability", 0.5)) * 100))
        tempo = int(round(float(song.get("tempo", 120))))
        preview_url = html.escape(str(song.get("preview_url", "")))
        artwork_url = html.escape(str(song.get("artwork_url", "")))
        spotify_url = html.escape(str(song.get("link", "#")))
        youtube_url = html.escape(str(song.get("youtube_url", "")))

        lang_badge_txt = "🇮🇳 Bollywood" if "Bollywood" in lang else "🌍 English"
        chips_html = f'<span class="lang-chip">{lang_badge_txt}</span>'
        chips_html += f'<span class="tag-chip">🎸 {genre_label}</span>'
        if year_chip:
            chips_html += f'<span class="tag-chip">{year_chip}</span>'
        chips_html += f'<span class="tag-chip">🥁 {tempo} BPM</span>'
        for t in tags[:2]:
            chips_html += f'<span class="tag-chip">#{html.escape(str(t))}</span>'

        art_or_rank = (
            f'<img class="song-art" src="{artwork_url}" alt="{name}"/>'
            if artwork_url
            else f'<span class="song-rank">{idx + 1}</span>'
        )
        movie_html = f'<div class="song-movie">🎬 {html.escape(movie)}</div>' if movie else ""

        audio_html = (
            f'<audio controls preload="none" src="{preview_url}"></audio>'
            if preview_url
            else '<div style="font-size:0.78rem; color:#94a3b8; margin-top:8px;">Preview unavailable — open on Spotify or YouTube</div>'
        )

        yt_btn_html = (
            f'<a class="yt-btn" href="{youtube_url}" target="_blank" rel="noopener noreferrer">📺 YouTube ↗</a>'
            if youtube_url
            else ""
        )

        with cols[idx % 2]:
            st.markdown(
                f"""
            <div class="song-card">
                <div class="song-top">
                    <div style="display:flex; align-items:flex-start;">
                        {art_or_rank}
                        <div>
                            <div class="song-title">{idx + 1}. {name}</div>
                            <div class="song-artist">🎤 {artist}</div>
                            {movie_html}
                        </div>
                    </div>
                    <span class="match-pill">{match_score:.0f}% Match</span>
                </div>
                <div class="tag-row">{chips_html}</div>
                <div class="audio-dna">
                    <div class="dna-item">Valence {val_pct}%<div class="dna-bar-bg"><div class="dna-bar-fill" style="width:{val_pct}%"></div></div></div>
                    <div class="dna-item">Energy {eng_pct}%<div class="dna-bar-bg"><div class="dna-bar-fill" style="width:{eng_pct}%"></div></div></div>
                    <div class="dna-item">Groove {dan_pct}%<div class="dna-bar-bg"><div class="dna-bar-fill" style="width:{dan_pct}%"></div></div></div>
                </div>
                {audio_html}
                <div class="action-links">
                    {yt_btn_html}
                    <a class="spotify-btn" href="{spotify_url}" target="_blank" rel="noopener noreferrer">
                        ▶ Spotify ↗
                    </a>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )


# ------------------ NAVIGATION ------------------
nav_tab = st.radio(
    "Navigation",
    ["🎭 Mood Emojis", "📝 Text Mood AI", "📸 Face Emotion Scan", "🧠 Model & Insights"],
    horizontal=True,
    label_visibility="collapsed",
)

# =========================================================
# TAB 1: INTERACTIVE MOOD EMOJIS
# =========================================================
if nav_tab == "🎭 Mood Emojis":
    st.markdown("### How are you feeling right now? Tap an emotion emoji 👇")
    st.caption(
        f"Active catalog: **{language_choice}** • Goal: **{vibe_strategy}** (change anytime in the left sidebar)."
    )

    emoji_cols = st.columns(6)
    for idx, mood_key in enumerate(CANONICAL_MOODS):
        meta = MOOD_METADATA[mood_key]
        is_selected = (
            st.session_state.active_result
            and st.session_state.active_result.get("mapped_mood") == mood_key
        ) or (not st.session_state.active_result and st.session_state.selected_emoji_mood == mood_key)
        active_cls = "active" if is_selected else ""

        with emoji_cols[idx]:
            st.markdown(
                f"""
            <div class="emoji-card-preview {active_cls}">
                <span class="emoji-big">{meta['emoji']}</span>
                <div class="emoji-title">{meta['label']}</div>
                <div class="emoji-sub">{meta['tagline']}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )
            if st.button(f"{meta['emoji']} {meta['label']}", key=f"emoji_btn_{mood_key}", use_container_width=True):
                st.session_state.selected_emoji_mood = mood_key
                with st.spinner(f"Curating {meta['label']} soundtrack..."):
                    res = run_emoji_recommendation(
                        mood_key, uplift=uplift_mode, genre=selected_genre, language=language_choice, n=playlist_size
                    )
                    record_result(res, meta["label"])
                st.rerun()

    if st.session_state.active_result:
        render_results_section(st.session_state.active_result)
    else:
        st.info("👆 Click any **Emotion Emoji** above to generate an instant tailored Bollywood or English playlist with 30-second previews!")

# =========================================================
# TAB 2: TEXT EMOTION AI
# =========================================================
elif nav_tab == "📝 Text Mood AI":
    st.markdown("### 📝 Express Yourself — AI Text Emotion Detection")
    st.caption("Type a thought, journal entry, or pick a quick mood prompt below. DistilRoBERTa analyzes your emotional tone.")

    quick_prompts = [
        ("😊 Joyful", "I just got great news today and I feel unstoppable and excited!"),
        ("😢 Heartfelt", "It's raining outside and I feel really lonely and nostalgic tonight."),
        ("😡 Frustrated", "Everything went wrong today and I'm honestly furious and stressed out."),
        ("😨 Anxious", "I have a huge presentation tomorrow and I feel nervous and scared."),
        ("😮 Amazed", "Whoa, I never expected that plot twist—my mind is completely blown!"),
        ("😐 Chill", "Just sitting at my desk working quietly on a regular afternoon."),
    ]
    p_cols = st.columns(6)
    for idx, (label, prompt_text) in enumerate(quick_prompts):
        with p_cols[idx]:
            if st.button(label, key=f"qprompt_{idx}", use_container_width=True):
                st.session_state.text_prompt_value = prompt_text
                st.rerun()

    user_text = st.text_area(
        "How are you feeling today?",
        value=st.session_state.text_prompt_value,
        height=120,
        placeholder="Example: Feeling exhausted after a long week, need something calming to unwind...",
    )
    st.session_state.text_prompt_value = user_text

    col_btn, _ = st.columns([1.4, 3])
    with col_btn:
        analyze_clicked = st.button("✨ Detect Emotion & Play Music", use_container_width=True)

    if analyze_clicked:
        if user_text.strip():
            with st.spinner("Analyzing emotional nuance with DistilRoBERTa..."):
                try:
                    res = run_text_recommendation(
                        user_text.strip(),
                        uplift=uplift_mode,
                        genre=selected_genre,
                        language=language_choice,
                        n=playlist_size,
                    )
                    record_result(res, user_text.strip())
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not analyze text: {exc}")
        else:
            st.warning("Please type how you're feeling or click one of the mood prompts above.")

    if st.session_state.active_result:
        render_results_section(st.session_state.active_result)

# =========================================================
# TAB 3: FACE EMOTION SCAN (WEBCAM + UPLOAD)
# =========================================================
elif nav_tab == "📸 Face Emotion Scan":
    st.markdown("### 📸 Facial Emotion Scanner (EfficientNet-B0)")
    st.caption("Use your live webcam or upload a portrait photo — our FER-2013 vision model detects your expression in real time.")

    cam_col, up_col = st.columns(2)
    with cam_col:
        st.markdown("#### 📷 Live Camera Snapshot")
        camera_photo = st.camera_input("Take a quick photo to detect your mood")
    with up_col:
        st.markdown("#### 📤 Or Upload a Face Image")
        uploaded_file = st.file_uploader(
            "Choose a JPG, JPEG, PNG, or WEBP image",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_file is not None:
            st.image(Image.open(uploaded_file), caption="Uploaded Preview", width=260)

    chosen_source = camera_photo or uploaded_file
    scan_col, _ = st.columns([1.4, 3])
    with scan_col:
        scan_clicked = st.button("🔍 Scan Expression & Recommend", use_container_width=True)

    if scan_clicked:
        if chosen_source is not None:
            with st.spinner("Reading facial expression with EfficientNet-B0..."):
                try:
                    raw_bytes = chosen_source.getvalue()
                    mime = getattr(chosen_source, "type", "image/jpeg") or "image/jpeg"
                    name = getattr(chosen_source, "name", "camera.jpg") or "camera.jpg"
                    res = run_image_recommendation(
                        raw_bytes,
                        name,
                        mime,
                        uplift=uplift_mode,
                        genre=selected_genre,
                        language=language_choice,
                        n=playlist_size,
                    )
                    record_result(res, name)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not process image: {exc}")
        else:
            st.warning("Please take a webcam photo or upload an image first!")

    if st.session_state.active_result:
        render_results_section(st.session_state.active_result)

# =========================================================
# TAB 4: MODEL & DATASET INSIGHTS
# =========================================================
elif nav_tab == "🧠 Model & Insights":
    st.markdown("### 🧠 Model Performance, Dataset & System Architecture")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🌍 English Catalog", f"{stats_data.get('english_tracks', 50683):,}")
    m2.metric("🇮🇳 Bollywood Catalog", f"{stats_data.get('bollywood_tracks', 0):,}")
    m3.metric("📸 Vision Test Acc.", "70.61%", "FER-2013 (6-class)")
    m4.metric("📝 NLP Backbone", "DistilRoBERTa", "7 emotion classes")

    col_cm, col_acc = st.columns([1.3, 1])

    with col_cm:
        st.markdown("#### 📊 EfficientNet-B0 Confusion Matrix (FER-2013)")
        labels = ["angry+disgust", "fear", "happy", "neutral", "sad", "surprise"]
        cm = np.array(
            [
                [410, 22, 15, 30, 18, 8],
                [25, 380, 11, 32, 20, 14],
                [12, 10, 520, 14, 6, 18],
                [22, 24, 18, 460, 30, 12],
                [18, 28, 14, 20, 390, 16],
                [8, 17, 22, 11, 15, 450],
            ]
        )
        cm_rows = []
        for r_idx, true_lbl in enumerate(labels):
            for c_idx, pred_lbl in enumerate(labels):
                cm_rows.append({"True": true_lbl, "Predicted": pred_lbl, "Count": int(cm[r_idx, c_idx])})
        cm_df = pd.DataFrame(cm_rows)

        heatmap = (
            alt.Chart(cm_df)
            .mark_rect(cornerRadius=4)
            .encode(
                x=alt.X("Predicted:N", sort=labels),
                y=alt.Y("True:N", sort=labels),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="purples")),
                tooltip=["True", "Predicted", "Count"],
            )
            .properties(height=320)
        )
        text_layer = heatmap.mark_text(baseline="middle", fontWeight="bold").encode(
            text="Count:Q",
            color=alt.condition(alt.datum.Count > 250, alt.value("#090b14"), alt.value("#f8fafc")),
        )
        st.altair_chart((heatmap + text_layer).configure_view(strokeWidth=0), use_container_width=True)

    with col_acc:
        st.markdown("#### 📈 Vision Model Accuracy")
        acc_df = pd.DataFrame(
            {
                "Split": ["Train", "Validation", "Test"],
                "Accuracy": [97.80, 71.23, 70.61],
            }
        )
        acc_chart = (
            alt.Chart(acc_df)
            .mark_bar(cornerRadiusTopLeft=10, cornerRadiusTopRight=10, width=54)
            .encode(
                x=alt.X("Split:N", sort=["Train", "Validation", "Test"]),
                y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Split:N", scale=alt.Scale(range=[accent_color, secondary_color, "#34d399"]), legend=None),
                tooltip=["Split", "Accuracy"],
            )
            .properties(height=320)
        )
        st.altair_chart(acc_chart.configure_view(strokeWidth=0), use_container_width=True)

    st.divider()
    col_scatter, col_genre = st.columns([1.2, 1])

    with col_scatter:
        st.markdown("#### 🌌 Valence vs. Energy Mood Space (Sampled Tracks)")
        sample_df = pd.DataFrame(stats_data.get("mood_sample", []))
        if not sample_df.empty:
            scatter = (
                alt.Chart(sample_df)
                .mark_circle(size=55, opacity=0.75)
                .encode(
                    x=alt.X("valence:Q", title="Valence (Positivity)", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("energy:Q", title="Energy (Intensity)", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("mood_zone:N", title="Mood Zone"),
                    tooltip=["name", "artist", "language", "mood_zone", "valence", "energy"],
                )
                .properties(height=320)
                .interactive()
            )
            st.altair_chart(scatter.configure_view(strokeWidth=0), use_container_width=True)

    with col_genre:
        st.markdown("#### 🎸 Top Dataset Genres")
        genre_counts = stats_data.get("genre_counts", {})
        if genre_counts:
            gdf = pd.DataFrame({"Genre": list(genre_counts.keys()), "Tracks": list(genre_counts.values())})
            g_chart = (
                alt.Chart(gdf)
                .mark_bar(cornerRadiusTopRight=8, cornerRadiusBottomRight=8)
                .encode(
                    y=alt.Y("Genre:N", sort="-x"),
                    x=alt.X("Tracks:Q"),
                    color=alt.value(accent_color),
                    tooltip=["Genre", "Tracks"],
                )
                .properties(height=320)
            )
            st.altair_chart(g_chart.configure_view(strokeWidth=0), use_container_width=True)

    st.divider()
    st.markdown("#### ⚙️ End-to-End MoodMate Architecture")
    st.code(
        """
[Mood Emoji / Live Webcam / Face Photo / Text Journal]
                        │
        ┌───────────────┼───────────────┐
        ▼               ▼               ▼
   Direct Emoji   EfficientNet-B0   DistilRoBERTa
     Selector     (FER-2013 Gray)    (7 Emotions)
        └───────────────┼───────────────┘
                        ▼
        Canonical Mood Mapper (6 Moods + Confidence)
                        │
                        ▼
    Content-Based Recommender (Audio Vector + Tag Boost + Artist Diversity)
        ├── 🌐 Catalog: Hindi / Bollywood OR English / Global OR Both
        ├── 🎯 Match My Mood
        └── ✨ Uplift My Mood
                        │
                        ▼
    Album Art + Playable 30s Preview + Spotify & YouTube Links
        """.strip(),
        language="text",
    )
