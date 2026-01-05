from backend.text_model import predict_text_emotion
from backend.image_model import predict_image_emotion

from backend.emotion_mapper import map_emotion_to_mood
from backend.recommender import recommend_songs_by_emotion


def text_to_music(text: str):
    emotion = predict_text_emotion(text)
    mapped_mood = map_emotion_to_mood(emotion)
    recommendations = recommend_songs_by_emotion(mapped_mood)

    return {
        "emotion": emotion,
        "mapped_mood": mapped_mood,
        "recommendations": recommendations
    }


def image_to_music(image):
    emotion = predict_image_emotion(image)
    mapped_mood = map_emotion_to_mood(emotion)
    recommendations = recommend_songs_by_emotion(mapped_mood)

    return {
        "emotion": emotion,
        "mapped_mood": mapped_mood,
        "recommendations": recommendations
    }
