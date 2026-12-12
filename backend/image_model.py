"""Facial emotion recognition using EfficientNet-B0 trained on FER-2013 (6 classes)."""

from functools import lru_cache
from pathlib import Path
import threading
from PIL import Image, ImageOps

from backend.emotion_mapper import aggregate_mood_scores

EMOTIONS = ["angry+disgust", "fear", "happy", "neutral", "sad", "surprise"]
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "effnet_model.pth"
_LOAD_LOCK = threading.Lock()
_EFFNET_MODEL = None


@lru_cache(maxsize=1)
def _get_transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_effnet():
    """Load the EfficientNet-B0 checkpoint once and cache it in memory."""
    global _EFFNET_MODEL
    if _EFFNET_MODEL is not None:
        return _EFFNET_MODEL

    with _LOAD_LOCK:
        if _EFFNET_MODEL is not None:
            return _EFFNET_MODEL
        import torch
        import torch.nn as nn
        import torchvision.models as models

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"EfficientNet weights not found at {MODEL_PATH}")
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(EMOTIONS))
        state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        _EFFNET_MODEL = model
        return _EFFNET_MODEL


def _prepare_face_image(image: Image.Image) -> Image.Image:
    """Fix EXIF orientation, convert to RGB, and center-crop extreme wide/tall frames."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    if w > 0 and h > 0:
        aspect = max(w / h, h / w)
        if aspect > 1.35:
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            image = image.crop((left, top, left + side, top + side))
    return image


def predict_image_emotion_detailed(image: Image.Image) -> dict:
    """Return raw emotion, canonical mood scores, and top confidence for a face image."""
    import torch

    model = load_effnet()
    transform = _get_transform()
    prepared = _prepare_face_image(image)
    tensor = transform(prepared).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()

    raw_scores = {label: round(float(prob), 4) for label, prob in zip(EMOTIONS, probs)}
    top_idx = max(range(len(probs)), key=lambda i: probs[i])
    raw_label = EMOTIONS[top_idx]
    emotion = "angry" if raw_label == "angry+disgust" else raw_label
    mood_scores = aggregate_mood_scores(raw_scores)

    return {
        "emotion": emotion,
        "confidence": round(float(probs[top_idx]), 4),
        "raw_scores": raw_scores,
        "mood_scores": mood_scores,
    }


def predict_image_emotion(image: Image.Image) -> str:
    """Return the top predicted facial emotion label."""
    return predict_image_emotion_detailed(image)["emotion"]
