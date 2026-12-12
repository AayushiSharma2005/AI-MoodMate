"""Unified orchestration pipeline connecting emotion detection, mood mapping, and recommendation."""

from PIL import Image

from backend.emotion_mapper import get_mood_metadata, map_emotion_to_mood
from backend.image_model import predict_image_emotion_detailed
from backend.recommender import recommend_songs_by_emotion
from backend.text_model import predict_text_emotion_detailed


def text_to_music(
    text: str,
    uplift: bool = False,
    genre: str | None = None,
    language: str | None = None,
    n: int = 8,
) -> dict:
    """Detect emotion from text, map to canonical mood, and return tailored songs."""
    pred = predict_text_emotion_detailed(text)
    mapped_mood = map_emotion_to_mood(pred["emotion"])
    mood_info = get_mood_metadata(mapped_mood)
    recommendations = recommend_songs_by_emotion(
        mapped_mood, n=n, uplift=uplift, genre=genre, language=language
    )

    return {
        "source": "text",
        "emotion": pred["emotion"],
        "mapped_mood": mapped_mood,
        "confidence": pred["confidence"],
        "mood_scores": pred["mood_scores"],
        "raw_scores": pred["raw_scores"],
        "mood_info": mood_info,
        "uplift_mode": uplift,
        "genre": genre or "All Genres",
        "language": language or "All Languages",
        "recommendations": recommendations,
    }


def image_to_music(
    image: Image.Image,
    uplift: bool = False,
    genre: str | None = None,
    language: str | None = None,
    n: int = 8,
) -> dict:
    """Detect facial emotion from an image, map to canonical mood, and return tailored songs."""
    pred = predict_image_emotion_detailed(image)
    mapped_mood = map_emotion_to_mood(pred["emotion"])
    mood_info = get_mood_metadata(mapped_mood)
    recommendations = recommend_songs_by_emotion(
        mapped_mood, n=n, uplift=uplift, genre=genre, language=language
    )

    return {
        "source": "image",
        "emotion": pred["emotion"],
        "mapped_mood": mapped_mood,
        "confidence": pred["confidence"],
        "mood_scores": pred["mood_scores"],
        "raw_scores": pred["raw_scores"],
        "mood_info": mood_info,
        "uplift_mode": uplift,
        "genre": genre or "All Genres",
        "language": language or "All Languages",
        "recommendations": recommendations,
    }


def mood_to_music(
    mood: str,
    uplift: bool = False,
    genre: str | None = None,
    language: str | None = None,
    n: int = 8,
) -> dict:
    """Recommend music directly from a user-selected mood emoji."""
    mapped_mood = map_emotion_to_mood(mood)
    mood_info = get_mood_metadata(mapped_mood)
    recommendations = recommend_songs_by_emotion(
        mapped_mood, n=n, uplift=uplift, genre=genre, language=language
    )
    mood_scores = {
        k: (1.0 if k == mapped_mood else 0.0)
        for k in ("happy", "sad", "angry", "fear", "surprise", "neutral")
    }

    return {
        "source": "emoji",
        "emotion": mapped_mood,
        "mapped_mood": mapped_mood,
        "confidence": 1.0,
        "mood_scores": mood_scores,
        "raw_scores": mood_scores,
        "mood_info": mood_info,
        "uplift_mode": uplift,
        "genre": genre or "All Genres",
        "language": language or "All Languages",
        "recommendations": recommendations,
    }
