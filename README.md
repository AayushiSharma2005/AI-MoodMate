# 🎧 AI MoodMate — Emotion Detection & Music Recommendation System

[![Live App](https://img.shields.io/badge/🚀_Live_Demo-Streamlit_Cloud-FF4B4B?style=for-the-badge)](https://ai-moodmate-7h3rl8rmbm5fv3se6t24nx.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

**Live Application:** 👉 **[https://ai-moodmate-7h3rl8rmbm5fv3se6t24nx.streamlit.app/](https://ai-moodmate-7h3rl8rmbm5fv3se6t24nx.streamlit.app/)**

AI MoodMate is an end-to-end multimodal emotion detection and music recommendation application. It detects a user's emotional state from **Mood Emojis**, **Text Input**, or **Facial Expressions (Live Webcam / Image Upload)** and curates tailored **Hindi / Bollywood** and **English / Global** playlists in either **Mood-Match** or **Mood-Uplift** mode.

---

## ✨ Key Features

- **🎭 Interactive Mood Emoji Selector**: One-click emotion cards (`😊 Happy`, `😢 Sad`, `😡 Angry`, `😨 Fearful`, `😮 Surprised`, `😐 Neutral`) with a dynamic mood-reactive UI theme.
- **📝 Text Emotion AI**: Powered by `j-hartmann/emotion-english-distilroberta-base` with full emotion probability breakdown bars and quick mood prompts.
- **📸 Facial Expression Scanner**: Powered by a fine-tuned **EfficientNet-B0** model trained on **FER-2013** (6 classes, `70.61%` test accuracy), supporting both live webcam snapshots and image uploads.
- **🌐 Dual Catalog (Hindi / Bollywood & English / Global)**:
  - **50,683** English/Global tracks (`data/Music Info.csv`)
  - **87** curated Hindi/Bollywood tracks (`data/Bollywood Music Info.csv`) with album artwork and 30-second audio previews
- **🎯 Match vs ✨ Uplift Modes**: Either reflect your current mood or gently steer toward positive, calming, or energizing tracks.
- **🎧 Built-in Audio Previews & Links**: Play 30-second previews directly in the app and jump to **Spotify** or **YouTube**.
- **🧠 Model & Insights Dashboard**: Interactive Altair confusion matrix, accuracy overview, Valence-vs-Energy mood quadrant explorer, and genre distributions.

---

## 🏗️ System Architecture

```text
[Mood Emoji / Live Webcam / Face Photo / Text Journal]
                        │
        ┌───────────────┼───────────────┐
        ▼               ▼               ▼
   Direct Emoji   EfficientNet-B0   DistilRoBERTa
     Selector     (FER-2013 Gray)    (7 Emotions)
        └───────────────┼───────────────┘
                        ▼
        Canonical Mood Mapper (6 Moods + Confidence)
                        │
                        ▼
    Content-Based Recommender (Audio Vector + Tag Boost + Artist Diversity)
        ├── 🌐 Catalog: Hindi / Bollywood OR English / Global OR Both
        ├── 🎯 Match My Mood
        └── ✨ Uplift My Mood
                        │
                        ▼
    Album Art + Playable 30s Preview + Spotify & YouTube Links
```

---

## 📁 Project Structure

```text
AI_Moodmate/
├── backend/
│   ├── main.py               # FastAPI server (/health, /moods, /text, /image, /recommend, /stats)
│   ├── emotion_pipeline.py   # End-to-end orchestration for text, image, and emoji flows
│   ├── emotion_mapper.py     # Canonical 6-mood mapping and UI theme metadata
│   ├── image_model.py        # EfficientNet-B0 FER-2013 facial emotion predictor
│   ├── text_model.py         # DistilRoBERTa text emotion classifier
│   └── recommender.py        # Content-based audio + tag recommender (English & Bollywood)
├── frontend/
│   └── app.py                # Interactive Streamlit UI with automatic local-engine fallback
├── data/
│   ├── Music Info.csv        # 50,683 English/Global tracks with Spotify audio features
│   └── Bollywood Music Info.csv  # 87 Hindi/Bollywood tracks with previews & artwork
├── models/
│   └── effnet_model.pth      # Trained EfficientNet-B0 checkpoint
├── start_moodmate.py         # Single-command launcher for FastAPI + Streamlit
└── requirements.txt
```

---

## 🚀 Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/AayushiSharma2005/AI-MoodMate.git
   cd AI-MoodMate
   ```

2. **Install dependencies (Python 3.11 recommended)**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch both Backend & Frontend**
   ```bash
   python start_moodmate.py
   ```
   Or run Streamlit standalone (uses the built-in local AI engine automatically):
   ```bash
   streamlit run frontend/app.py
   ```

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit, Altair, Custom CSS Glassmorphism
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Deep Learning / NLP:** PyTorch, Torchvision (EfficientNet-B0), Hugging Face Transformers (DistilRoBERTa)
- **Data & Recommendation:** Pandas, NumPy, Content-Based Audio Feature Scoring + Mood Tag Relevance
