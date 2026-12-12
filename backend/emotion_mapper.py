"""Maps raw NLP and facial emotion labels to canonical MoodMate moods and UI metadata."""

CANONICAL_MOODS = ("happy", "sad", "angry", "fear", "surprise", "neutral")

EMOTION_TO_MOOD = {
    "happy": "happy",
    "joy": "happy",
    "sad": "sad",
    "sadness": "sad",
    "angry": "angry",
    "anger": "angry",
    "angry+disgust": "angry",
    "disgust": "angry",
    "fear": "fear",
    "fearful": "fear",
    "surprise": "surprise",
    "surprised": "surprise",
    "neutral": "neutral",
}

MOOD_METADATA = {
    "happy": {
        "key": "happy",
        "label": "Happy",
        "emoji": "😊",
        "accent": "#fbbf24",
        "secondary": "#f472b6",
        "tagline": "Bright, upbeat, and full of positive energy",
        "match_desc": "Radiant high-valence tracks to keep your good vibes glowing.",
        "uplift_desc": "Feel-good anthems to amplify and sustain your upbeat mood.",
    },
    "sad": {
        "key": "sad",
        "label": "Sad",
        "emoji": "😢",
        "accent": "#60a5fa",
        "secondary": "#818cf8",
        "tagline": "Reflective, gentle, and deeply emotional",
        "match_desc": "Soulful, tender tracks that sit with you in quiet reflection.",
        "uplift_desc": "Warm, hopeful melodies to gently lift your spirits.",
    },
    "angry": {
        "key": "angry",
        "label": "Angry",
        "emoji": "😡",
        "accent": "#fb7185",
        "secondary": "#f97316",
        "tagline": "Intense, charged, and ready to release tension",
        "match_desc": "High-energy, cathartic tracks to match your raw intensity.",
        "uplift_desc": "Soothing, bright acoustic vibes to cool down and reset.",
    },
    "fear": {
        "key": "fear",
        "label": "Fearful",
        "emoji": "😨",
        "accent": "#a78bfa",
        "secondary": "#38bdf8",
        "tagline": "Tense, uneasy, or seeking comfort and calm",
        "match_desc": "Atmospheric, dramatic soundscapes reflecting high tension.",
        "uplift_desc": "Grounding, comforting tracks to help you breathe and feel safe.",
    },
    "surprise": {
        "key": "surprise",
        "label": "Surprised",
        "emoji": "😮",
        "accent": "#22d3ee",
        "secondary": "#e879f9",
        "tagline": "Electric, curious, and caught in the moment",
        "match_desc": "Dynamic, vibrant songs with unexpected energy and spark.",
        "uplift_desc": "Euphoric, exciting rhythms to ride that wave of wonder.",
    },
    "neutral": {
        "key": "neutral",
        "label": "Neutral",
        "emoji": "😐",
        "accent": "#34d399",
        "secondary": "#60a5fa",
        "tagline": "Calm, balanced, and steady in your zone",
        "match_desc": "Smooth, balanced tracks perfect for focus and chill flow.",
        "uplift_desc": "Fresh, breezy grooves to add a subtle spark to your day.",
    },
}


def map_emotion_to_mood(emotion: str | None) -> str:
    """Map any raw emotion label from vision or NLP models into one of the 6 canonical moods."""
    if not emotion:
        return "neutral"
    return EMOTION_TO_MOOD.get(str(emotion).strip().lower(), "neutral")


def get_mood_metadata(mood: str | None) -> dict:
    """Return display metadata (emoji, colors, descriptions) for a canonical mood."""
    canonical = map_emotion_to_mood(mood)
    return MOOD_METADATA[canonical]


def aggregate_mood_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    """Collapse raw model probabilities into the 6 canonical MoodMate moods."""
    aggregated = {m: 0.0 for m in CANONICAL_MOODS}
    for label, score in raw_scores.items():
        mood = map_emotion_to_mood(label)
        aggregated[mood] += float(score)
    total = sum(aggregated.values())
    if total > 0:
        aggregated = {k: round(v / total, 4) for k, v in aggregated.items()}
    return aggregated
