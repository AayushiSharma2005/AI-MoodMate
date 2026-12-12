"""Content-based emotion-to-music recommendation engine (English & Hindi/Bollywood)."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pandas as pd

from backend.emotion_mapper import map_emotion_to_mood

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_PATH = DATA_DIR / "Music Info.csv"
BOLLYWOOD_DATA_PATH = DATA_DIR / "Bollywood Music Info.csv"

# Target audio profiles & tag keywords per (canonical_mood, uplift_mode)
MOOD_PROFILES = {
    ("happy", False): {
        "valence": (0.60, 1.00),
        "energy": (0.50, 1.00),
        "target": (0.80, 0.76, 0.72, 0.15),
        "tags": ("happy", "upbeat", "pop", "dance", "fun", "summer", "party", "feel_good"),
    },
    ("happy", True): {
        "valence": (0.68, 1.00),
        "energy": (0.58, 1.00),
        "target": (0.86, 0.80, 0.76, 0.12),
        "tags": ("happy", "dance", "party", "pop", "funk", "disco", "upbeat"),
    },
    ("sad", False): {
        "valence": (0.00, 0.38),
        "energy": (0.00, 0.52),
        "target": (0.20, 0.30, 0.40, 0.65),
        "tags": ("sad", "melancholy", "acoustic", "piano", "indie", "chill", "ballad", "mellow", "heartbreak"),
    },
    ("sad", True): {
        "valence": (0.60, 1.00),
        "energy": (0.42, 0.78),
        "target": (0.74, 0.60, 0.65, 0.30),
        "tags": ("happy", "uplifting", "indie", "pop", "soul", "feel_good", "sunny", "folk", "hopeful"),
    },
    ("angry", False): {
        "valence": (0.00, 0.45),
        "energy": (0.70, 1.00),
        "target": (0.24, 0.88, 0.48, 0.04),
        "tags": ("metal", "rock", "punk", "hardcore", "angry", "heavy", "intense", "industrial", "rap"),
    },
    ("angry", True): {
        "valence": (0.52, 0.95),
        "energy": (0.15, 0.52),
        "target": (0.68, 0.36, 0.54, 0.58),
        "tags": ("chill", "acoustic", "jazz", "soul", "calm", "relax", "ambient", "lounge", "sufi", "peaceful"),
    },
    ("fear", False): {
        "valence": (0.00, 0.38),
        "energy": (0.52, 0.95),
        "target": (0.20, 0.72, 0.44, 0.15),
        "tags": ("dark", "atmospheric", "electronic", "gothic", "ambient", "cinematic", "trip_hop", "dramatic"),
    },
    ("fear", True): {
        "valence": (0.55, 0.95),
        "energy": (0.20, 0.58),
        "target": (0.70, 0.42, 0.56, 0.55),
        "tags": ("calm", "chillout", "ambient", "acoustic", "soft", "peaceful", "folk", "jazz", "sufi"),
    },
    ("surprise", False): {
        "valence": (0.45, 0.85),
        "energy": (0.62, 1.00),
        "target": (0.65, 0.82, 0.68, 0.12),
        "tags": ("electronic", "dance", "indie", "funk", "synth", "energetic", "alternative", "vibrant"),
    },
    ("surprise", True): {
        "valence": (0.60, 1.00),
        "energy": (0.65, 1.00),
        "target": (0.80, 0.84, 0.74, 0.10),
        "tags": ("dance", "pop", "electronic", "party", "upbeat", "house", "funk", "euphoric"),
    },
    ("neutral", False): {
        "valence": (0.35, 0.65),
        "energy": (0.32, 0.68),
        "target": (0.50, 0.50, 0.55, 0.35),
        "tags": ("chill", "indie", "lo-fi", "jazz", "ambient", "instrumental", "downtempo", "study", "balanced"),
    },
    ("neutral", True): {
        "valence": (0.58, 0.92),
        "energy": (0.50, 0.80),
        "target": (0.72, 0.65, 0.68, 0.22),
        "tags": ("indie", "pop", "groove", "funk", "soul", "upbeat", "electronic", "feel_good"),
    },
}


def _normalize_frame(df: pd.DataFrame, default_language: str) -> pd.DataFrame:
    df = df.dropna(subset=["name", "artist", "valence", "energy"]).copy()
    df["language"] = df.get("language", pd.Series(default_language, index=df.index)).fillna(default_language).astype(str)
    df["movie"] = df.get("movie", pd.Series("", index=df.index)).fillna("").astype(str)
    df["artwork_url"] = df.get("artwork_url", pd.Series("", index=df.index)).fillna("").astype(str)
    df["tags_clean"] = df["tags"].fillna("").astype(str).str.lower()
    df["genre_display"] = df["genre"].fillna("Indie / Alt").astype(str)
    df["genre_lower"] = df["genre"].fillna("").astype(str).str.lower()
    df["preview_url"] = df.get("spotify_preview_url", pd.Series("", index=df.index)).fillna("").astype(str)

    if "spotify_url" in df.columns:
        df["spotify_url"] = df["spotify_url"].fillna("").astype(str)
    elif "spotify_id" in df.columns:
        df["spotify_url"] = "https://open.spotify.com/track/" + df["spotify_id"].astype(str)
    else:
        df["spotify_url"] = [
            f"https://open.spotify.com/search/{quote(f'{n} {a}')}"
            for n, a in zip(df["name"], df["artist"])
        ]

    if "youtube_url" not in df.columns:
        df["youtube_url"] = [
            f"https://www.youtube.com/results?search_query={quote(f'{n} {a}')}"
            for n, a in zip(df["name"], df["artist"])
        ]
    else:
        df["youtube_url"] = df["youtube_url"].fillna("").astype(str)

    if "spotify_id" not in df.columns:
        df["spotify_id"] = df["track_id"].astype(str)

    for col, default_val in (("danceability", 0.5), ("acousticness", 0.25), ("tempo", 120.0), ("year", 0), ("duration_ms", 0)):
        if col not in df.columns:
            df[col] = default_val
        df[col] = df[col].fillna(default_val)

    df["danceability"] = df["danceability"].astype(float)
    df["acousticness"] = df["acousticness"].astype(float)
    df["tempo"] = df["tempo"].astype(float)
    df["year"] = df["year"].astype(int)
    df["duration_ms"] = df["duration_ms"].astype(int)
    return df


@lru_cache(maxsize=1)
def load_music_dataset() -> pd.DataFrame:
    """Load English (Music Info.csv) and Hindi/Bollywood catalogs into one unified DataFrame."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Please place 'Music Info.csv' in the data directory."
        )

    frames = [_normalize_frame(pd.read_csv(DATA_PATH), "English / Global")]
    if BOLLYWOOD_DATA_PATH.exists():
        frames.append(_normalize_frame(pd.read_csv(BOLLYWOOD_DATA_PATH), "Hindi / Bollywood"))

    combined = pd.concat(frames, ignore_index=True)
    return combined.reset_index(drop=True)


def _filter_by_language(df: pd.DataFrame, language: str | None) -> pd.DataFrame:
    if not language:
        return df
    lang = language.strip().lower()
    if lang in ("all", "all languages", "both", "any"):
        return df
    if "hindi" in lang or "bollywood" in lang:
        sub = df[df["language"].str.lower().str.contains("bollywood|hindi", regex=True, na=False)]
        return sub if not sub.empty else df
    if "english" in lang or "global" in lang:
        sub = df[df["language"].str.lower().str.contains("english|global", regex=True, na=False)]
        return sub if not sub.empty else df
    return df


def get_available_genres(language: str | None = None) -> list[str]:
    """Return sorted genres available for filtering in the UI, optionally scoped by language."""
    df = _filter_by_language(load_music_dataset(), language)
    counts = df["genre"].dropna().value_counts()
    return counts.index.tolist()


def get_available_languages() -> list[str]:
    """Return music language options for the UI."""
    df = load_music_dataset()
    langs = df["language"].dropna().unique().tolist()
    ordered = []
    if "Hindi / Bollywood" in langs:
        ordered.append("Hindi / Bollywood")
    if "English / Global" in langs:
        ordered.append("English / Global")
    return ["All Languages"] + ordered


def _filter_by_genre(df: pd.DataFrame, genre: str | None) -> pd.DataFrame:
    if not genre or genre.strip().lower() in ("all", "all genres", "any"):
        return df
    g = genre.strip().lower()
    mask = (df["genre_lower"] == g) | df["tags_clean"].str.contains(g, regex=False, na=False)
    filtered = df[mask]
    return filtered if not filtered.empty else df


def _score_candidates(candidates: pd.DataFrame, profile: dict) -> pd.Series:
    """Compute 0-100 match score combining audio feature proximity and mood tag relevance."""
    t_val, t_eng, t_dan, t_aco = profile["target"]
    dist = np.sqrt(
        1.6 * (candidates["valence"].to_numpy() - t_val) ** 2
        + 1.6 * (candidates["energy"].to_numpy() - t_eng) ** 2
        + 0.7 * (candidates["danceability"].to_numpy() - t_dan) ** 2
        + 0.5 * (candidates["acousticness"].to_numpy() - t_aco) ** 2
    )
    audio_sim = np.clip(1.0 - (dist / 1.45), 0.15, 1.0)

    tag_hits = np.zeros(len(candidates), dtype=float)
    tags_series = candidates["tags_clean"]
    for kw in profile["tags"]:
        tag_hits += tags_series.str.contains(kw, regex=False, na=False).to_numpy(dtype=float)
    tag_bonus = np.clip(tag_hits / 3.0, 0.0, 1.0) * 0.18

    score = np.clip((audio_sim * 0.85 + tag_bonus) * 100.0, 45.0, 99.0)
    return pd.Series(np.round(score, 1), index=candidates.index)


def recommend_songs_by_emotion(
    emotion: str,
    n: int = 8,
    uplift: bool = False,
    genre: str | None = None,
    language: str | None = None,
) -> list[dict]:
    """
    Recommend songs based on emotion using audio-mood proximity and tag matching.
    Supports English/Global, Hindi/Bollywood, or All Languages.
    """
    df = _filter_by_language(load_music_dataset(), language)
    canonical = map_emotion_to_mood(emotion)
    profile = MOOD_PROFILES.get((canonical, bool(uplift)), MOOD_PROFILES[("neutral", False)])

    scoped = _filter_by_genre(df, genre)
    v_lo, v_hi = profile["valence"]
    e_lo, e_hi = profile["energy"]

    recs = scoped[
        scoped["valence"].between(v_lo, v_hi) & scoped["energy"].between(e_lo, e_hi)
    ].copy()

    # Gracefully widen if a smaller catalog/genre has fewer strict matches
    if len(recs) < max(n, 6):
        recs = scoped.copy()

    recs["match_score"] = _score_candidates(recs, profile)

    pool_size = min(len(recs), max(n * 14, 40))
    top_pool = recs.sort_values("match_score", ascending=False).head(pool_size)

    weights = np.maximum(top_pool["match_score"].to_numpy() - 40.0, 1.0)
    weights = weights / weights.sum()
    shuffled_idx = np.random.choice(top_pool.index.to_numpy(), size=len(top_pool), replace=False, p=weights)

    picked_rows = []
    seen_artists = set()
    for idx in shuffled_idx:
        row = top_pool.loc[idx]
        artist_key = str(row["artist"]).split(",")[0].strip().lower()
        if artist_key in seen_artists:
            continue
        seen_artists.add(artist_key)
        picked_rows.append(row)
        if len(picked_rows) >= n:
            break

    if len(picked_rows) < n:
        picked_ids = {r["track_id"] for r in picked_rows}
        for idx in shuffled_idx:
            row = top_pool.loc[idx]
            if row["track_id"] not in picked_ids:
                picked_rows.append(row)
                picked_ids.add(row["track_id"])
            if len(picked_rows) >= n:
                break

    results = []
    for row in picked_rows:
        raw_tags = [t.strip().replace("_", " ").title() for t in str(row.get("tags", "")).split(",") if t.strip()]
        results.append(
            {
                "name": str(row["name"]),
                "artist": str(row["artist"]),
                "movie": str(row.get("movie", "")),
                "language": str(row.get("language", "English / Global")),
                "link": str(row["spotify_url"]),
                "youtube_url": str(row.get("youtube_url", "")),
                "preview_url": str(row["preview_url"]),
                "artwork_url": str(row.get("artwork_url", "")),
                "genre": str(row["genre_display"]),
                "tags": raw_tags[:4],
                "year": int(row["year"]),
                "valence": round(float(row["valence"]), 2),
                "energy": round(float(row["energy"]), 2),
                "danceability": round(float(row["danceability"]), 2),
                "tempo": round(float(row["tempo"]), 0),
                "duration_ms": int(row["duration_ms"]),
                "match_score": float(row["match_score"]),
            }
        )

    results.sort(key=lambda x: x["match_score"], reverse=True)
    return results


@lru_cache(maxsize=1)
def get_dataset_stats() -> dict:
    """Return summary metrics and sampled audio points for the Model & Dataset dashboard."""
    df = load_music_dataset()
    genre_counts = df["genre"].dropna().value_counts().head(10).to_dict()
    bollywood_count = int((df["language"] == "Hindi / Bollywood").sum())
    english_count = int((df["language"] == "English / Global").sum())

    def _quick_mood(row):
        v, e = row["valence"], row["energy"]
        if v >= 0.6 and e >= 0.55:
            return "Happy"
        if v < 0.4 and e < 0.5:
            return "Sad"
        if v < 0.45 and e >= 0.7:
            return "Angry"
        if v < 0.4 and 0.5 <= e < 0.7:
            return "Fearful"
        if v >= 0.55 and e < 0.55:
            return "Calm / Uplift"
        return "Neutral"

    sample = df.sample(min(600, len(df)), random_state=42).copy()
    sample["mood_zone"] = sample.apply(_quick_mood, axis=1)

    return {
        "total_tracks": int(len(df)),
        "english_tracks": english_count,
        "bollywood_tracks": bollywood_count,
        "unique_artists": int(df["artist"].nunique()),
        "genres_count": int(df["genre"].dropna().nunique()),
        "year_min": int(df[df["year"] > 1900]["year"].min()),
        "year_max": int(df["year"].max()),
        "genre_counts": genre_counts,
        "available_genres": get_available_genres(),
        "bollywood_genres": get_available_genres("Hindi / Bollywood"),
        "english_genres": get_available_genres("English / Global"),
        "available_languages": get_available_languages(),
        "mood_sample": sample[["name", "artist", "language", "valence", "energy", "danceability", "mood_zone"]].to_dict(
            orient="records"
        ),
    }
