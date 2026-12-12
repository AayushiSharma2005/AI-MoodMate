"""Single-command launcher for AI MoodMate (FastAPI backend + Streamlit frontend)."""

import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
API_URL = "http://127.0.0.1:8000"


def main():
    python_exe = sys.executable
    print(f"Using Python: {python_exe}")

    print("Starting FastAPI backend on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT),
    )

    # Wait briefly for FastAPI /health (up to 25s)
    for _ in range(50):
        try:
            if requests.get(f"{API_URL}/health", timeout=0.6).status_code == 200:
                print("FastAPI backend is ready!")
                break
        except Exception:
            pass
        if backend_proc.poll() is not None:
            print("Backend exited unexpectedly.")
            sys.exit(1)
        time.sleep(0.5)

    print("Starting Streamlit UI on http://127.0.0.1:8501 ...")
    frontend_proc = subprocess.Popen(
        [python_exe, "-m", "streamlit", "run", "frontend/app.py", "--server.port", "8501"],
        cwd=str(ROOT),
    )

    try:
        frontend_proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down AI MoodMate...")
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (frontend_proc, backend_proc):
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
