"""FastAPI server for AI MoodMate emotion detection & music recommendation."""

from contextlib import asynccontextmanager
import io
import threading
from typing import Optional

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from backend.emotion_mapper import MOOD_METADATA
from backend.emotion_pipeline import image_to_music, mood_to_music, text_to_music
from backend.recommender import get_dataset_stats, load_music_dataset


def _warmup_models() -> None:
    """Preload dataset and ML models in background so endpoints stay responsive."""
    try:
        load_music_dataset()
    except Exception:
        pass
    try:
        from backend.image_model import load_effnet

        load_effnet()
    except Exception:
        pass
    try:
        from backend.text_model import load_text_classifier

        load_text_classifier()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warmup_models, daemon=True).start()
    yield


app = FastAPI(
    title="AI MoodMate API",
    description="Emotion Detection (Face & Text) + Content-Based Music Recommendation Engine (English & Hindi/Bollywood)",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str
    uplift: bool = False
    genre: Optional[str] = None
    language: Optional[str] = None
    n: int = 8


class MoodRequest(BaseModel):
    mood: str
    uplift: bool = False
    genre: Optional[str] = None
    language: Optional[str] = None
    n: int = 8


@app.get("/")
def home():
    return {"status": "AI MoodMate API is running", "version": "2.1.0"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/moods")
def list_moods():
    return {"moods": MOOD_METADATA}


@app.get("/stats")
def dataset_stats():
    return get_dataset_stats()


@app.post("/text")
def text_emotion_music(
    text: Optional[str] = Query(default=None),
    uplift: bool = Query(default=False),
    genre: Optional[str] = Query(default=None),
    language: Optional[str] = Query(default=None),
    n: int = Query(default=8, ge=1, le=25),
    payload: Optional[TextRequest] = Body(default=None),
):
    final_text = payload.text if payload else text
    if not final_text or not final_text.strip():
        raise HTTPException(status_code=400, detail="Text input cannot be empty.")

    final_uplift = payload.uplift if payload else uplift
    final_genre = payload.genre if payload else genre
    final_language = payload.language if payload else language
    final_n = payload.n if payload else n
    return text_to_music(
        final_text,
        uplift=final_uplift,
        genre=final_genre,
        language=final_language,
        n=final_n,
    )


@app.post("/image")
async def image_emotion_music(
    file: UploadFile = File(...),
    uplift: bool = Query(default=False),
    genre: Optional[str] = Query(default=None),
    language: Optional[str] = Query(default=None),
    n: int = Query(default=8, ge=1, le=25),
):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    return image_to_music(image, uplift=uplift, genre=genre, language=language, n=n)


@app.post("/recommend")
def direct_mood_music(
    mood: Optional[str] = Query(default=None),
    uplift: bool = Query(default=False),
    genre: Optional[str] = Query(default=None),
    language: Optional[str] = Query(default=None),
    n: int = Query(default=8, ge=1, le=25),
    payload: Optional[MoodRequest] = Body(default=None),
):
    final_mood = payload.mood if payload else mood
    if not final_mood:
        raise HTTPException(status_code=400, detail="Mood parameter is required.")

    final_uplift = payload.uplift if payload else uplift
    final_genre = payload.genre if payload else genre
    final_language = payload.language if payload else language
    final_n = payload.n if payload else n
    return mood_to_music(
        final_mood,
        uplift=final_uplift,
        genre=final_genre,
        language=final_language,
        n=final_n,
    )
