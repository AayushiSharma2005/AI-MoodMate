import streamlit as st
import requests
from PIL import Image

st.set_page_config(page_title="Emotion Music 🎧", layout="centered")
st.title("🎵 Emotion Based Music Recommender")

API_URL = "http://127.0.0.1:8000"

# ---------- TEXT ----------
st.header("📝 Text Emotion")
text_input = st.text_area("Type how you feel")

if st.button("Get Music from Text"):
    if text_input.strip():
        try:
            res = requests.post(
                f"{API_URL}/text",
                params={"text": text_input}
            )
            data = res.json()

            st.subheader(f"Detected Emotion: {data['mapped_mood']}")
            for song in data["recommendations"]:
                st.markdown(
                    f"- **{song['name']}** by {song['artist']}  \n🔗 {song['link']}"
                )
        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please enter some text")

# ---------- IMAGE ----------
st.header("📸 Face Emotion")
uploaded_file = st.file_uploader("Upload a face image", type=["jpg", "png"])

if st.button("Get Music from Image"):
    if uploaded_file:
        try:
            # Display image in UI
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image")

            # Convert uploaded file to raw bytes
            file_bytes = uploaded_file.getvalue()

            # Prepare files for FastAPI
            files = {
                "file": (uploaded_file.name, file_bytes, uploaded_file.type)
            }

            # Send request
            res = requests.post(f"{API_URL}/image", files=files)
            data = res.json()

            st.subheader(f"Detected Emotion: {data['mapped_mood']}")
            for song in data["recommendations"]:
                st.markdown(
                    f"- **{song['name']}** by {song['artist']}  \n🔗 {song['link']}"
                )
        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please upload an image")
