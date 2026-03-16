# ── AIVA Dashboard — Dockerfile ──────────────────────────────────
# Optimised for Google Cloud Run (x86-64, Python 3.11)

FROM python:3.11-slim

# System deps for OpenCV, pyttsx3 (espeak), and sound
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    espeak \
    espeak-ng \
    libespeak-ng1 \
    portaudio19-dev \
    python3-pyaudio \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download YOLO model at build time so container starts fast
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# Copy application
COPY . .

# Cloud Run injects PORT env var (default 8080)
ENV PORT=8080

EXPOSE 8080

# eventlet worker for WebSocket support
CMD ["python", "app.py"]
