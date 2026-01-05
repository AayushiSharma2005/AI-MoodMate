from transformers import pipeline

# Load text emotion classifier on CPU
text_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=False,
    device=-1  # <- forces CPU
)

def predict_text_emotion(text: str):
    result = text_classifier(text)[0]
    return result["label"].lower()
