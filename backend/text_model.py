"""Text emotion recognition using DistilRoBERTa emotion classifier."""

import threading

from backend.emotion_mapper import aggregate_mood_scores

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
_LOAD_LOCK = threading.Lock()
_TEXT_CLASSIFIER = None


def load_text_classifier():
    """Load the DistilRoBERTa text emotion classifier once, preferring the local cache."""
    global _TEXT_CLASSIFIER
    if _TEXT_CLASSIFIER is not None:
        return _TEXT_CLASSIFIER

    with _LOAD_LOCK:
        if _TEXT_CLASSIFIER is not None:
            return _TEXT_CLASSIFIER
        from transformers import pipeline

        try:
            _TEXT_CLASSIFIER = pipeline(
                "text-classification",
                model=MODEL_NAME,
                top_k=None,
                device=-1,
                model_kwargs={"local_files_only": True},
            )
        except Exception:
            _TEXT_CLASSIFIER = pipeline(
                "text-classification",
                model=MODEL_NAME,
                top_k=None,
                device=-1,
            )
        return _TEXT_CLASSIFIER


def predict_text_emotion_detailed(text: str) -> dict:
    """Return top emotion, confidence, and full probability breakdown for input text."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "emotion": "neutral",
            "confidence": 1.0,
            "raw_scores": {"neutral": 1.0},
            "mood_scores": aggregate_mood_scores({"neutral": 1.0}),
        }

    classifier = load_text_classifier()
    outputs = classifier(cleaned, truncation=True, max_length=512)
    items = outputs[0] if outputs and isinstance(outputs[0], list) else outputs
    raw_scores = {item["label"].lower(): round(float(item["score"]), 4) for item in items}
    top_item = max(items, key=lambda x: x["score"])

    return {
        "emotion": top_item["label"].lower(),
        "confidence": round(float(top_item["score"]), 4),
        "raw_scores": raw_scores,
        "mood_scores": aggregate_mood_scores(raw_scores),
    }


def predict_text_emotion(text: str) -> str:
    """Return the top predicted text emotion label."""
    return predict_text_emotion_detailed(text)["emotion"]
