from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io

# backend imports
from backend.emotion_pipeline import text_to_music, image_to_music

app = FastAPI(title="Emotion Music API 🚀")


@app.get("/")
def home():
    return {"status": "API is running 🔥"}


@app.post("/text")
def text_emotion_music(text: str):
    """
    Takes text input → predicts emotion → maps mood → returns recommended songs
    """
    result = text_to_music(text)
    return result


@app.post("/image")
async def image_emotion_music(file: UploadFile = File(...)):
    """
    Takes an uploaded image → predicts face emotion → maps mood → recommends songs
    """
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    result = image_to_music(image)
    return result
