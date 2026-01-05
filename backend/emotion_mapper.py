# Maps detected emotions to music moods

EMOTION_TO_MOOD = {
    "happy": "happy",
    "joy": "happy",
    "surprise": "happy",
    "sad": "sad",
    "neutral": "neutral",
    "angry": "angry",
    "anger": "angry",
    "disgust": "angry",
    "fear": "fear",
    "fearful": "fear"
}


def map_emotion_to_mood(emotion: str):
    if emotion is None:
        return "neutral"
    return EMOTION_TO_MOOD.get(emotion.lower(), "neutral")
