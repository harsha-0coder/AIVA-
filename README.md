# AIVA — AI Vision Assistant 👁️

> **Empowering the visually impaired with real-time AI-powered scene understanding**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![Google Gemini](https://img.shields.io/badge/Google-Gemini%20AI-orange.svg)](https://ai.google.dev)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-green.svg)](https://ultralytics.com)
[![Google Cloud Run](https://img.shields.io/badge/Google%20Cloud-Run-blue.svg)](https://cloud.google.com/run)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🌍 The Problem

**2.2 billion people** worldwide live with vision impairment. Simple everyday tasks that sighted people take for granted become major challenges:

- Walking through a room without hitting obstacles
- Finding everyday objects like a phone, keys, or cup
- Reading text on labels, signs, or screens
- Understanding what is happening around them

### Why existing solutions fail:

| Solution | Problem |
|---|---|
| White cane | Only detects ground-level obstacles, no AI understanding |
| Guide dogs | Expensive to train ($50,000+), limited availability |
| Smart glasses (existing) | Cost $2,000–$5,000, complicated setup, not accessible |
| Screen readers | Only work for digital content, not the physical world |

---

## 💡 What is AIVA?

**AIVA (AI Vision Assistant)** is an affordable, open-source AI assistant designed specifically for blind and visually impaired people. It combines real-time object detection with Google Gemini Vision AI to give users a complete understanding of their surroundings — through natural spoken language.

> *"Like having a sighted assistant always by your side — one that never gets tired, never judges, and always describes exactly what you need to know."*

---

## ✨ Features

### 🚨 Automatic Obstacle Detection
- Detects 80+ object types in real time using YOLOv8
- Speaks warnings automatically — no button press needed
- Identifies direction (ahead, left, right) and distance in metres
- Multiple obstacles announced in a single natural sentence
  > *"Caution — chair 0.9 metres ahead, person on your left."*

### 🎤 Voice Question & Answer
- Press Space bar or Ask button to activate
- Ask anything in natural language:
  - *"Where is my phone?"*
  - *"What is in front of me?"*
  - *"Who is in the room?"*
  - *"Read the text on this label"*
  - *"Is the path clear?"*
- Google Gemini Vision AI analyses the live camera frame and responds instantly

### 🖥️ Live Web Dashboard
- Split-screen layout: camera feed (left) + conversation log (right)
- Real-time conversation log — colour coded by speaker
- Browser camera support — works on any device
- Deployed on Google Cloud Run — shareable link for caregivers/doctors

### 🔒 Smart Filtering
- Confidence threshold filtering — ignores uncertain detections
- Indoor false-positive filtering — no random "bear" or "elephant" warnings
- Cooldown system — prevents repetitive announcements

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        AIVA System                       │
├─────────────────┬───────────────────────────────────────┤
│   Input Layer   │  Webcam → YOLOv8 → Scene Detection   │
│                 │  Microphone → Speech Recognition       │
│                 │  Browser → WebRTC Camera               │
├─────────────────┼───────────────────────────────────────┤
│   AI Layer      │  Google Gemini Vision AI               │
│                 │  YOLOv8n Object Detection              │
│                 │  Monocular Distance Estimation         │
├─────────────────┼───────────────────────────────────────┤
│   Output Layer  │  pyttsx3 Text-to-Speech               │
│                 │  Flask-SocketIO Web Dashboard          │
│                 │  Real-time Conversation Log            │
├─────────────────┼───────────────────────────────────────┤
│   Cloud Layer   │  Google Cloud Run (Deployment)        │
│                 │  Google Secret Manager (API Keys)      │
│                 │  Google Cloud Build (CI/CD)            │
└─────────────────┴───────────────────────────────────────┘
```

---

## 🚀 Two Deployment Modes

### Mode 1 — Local (Full Features)
For actual use by visually impaired individuals:
- ✅ Real-time YOLO obstacle detection
- ✅ Automatic spoken warnings
- ✅ Voice input — fully hands-free
- ✅ Google Gemini Vision Q&A
- ✅ Live annotated camera window
- ✅ Works offline for basic obstacle detection

### Mode 2 — Google Cloud Run (Demo & Remote Access)
For judges, caregivers, and remote demonstration:
- ✅ Browser camera via WebRTC
- ✅ Type or speak questions → Gemini answers
- ✅ Real-time conversation log
- ✅ Accessible from anywhere via shareable link
- ✅ No installation needed

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| AI Vision | Google Gemini 2.0 Flash |
| Object Detection | YOLOv8n (Ultralytics) |
| Web Framework | Flask + Flask-SocketIO |
| Speech Recognition | Google Speech Recognition API |
| Text to Speech | pyttsx3 |
| Computer Vision | OpenCV |
| Cloud Deployment | Google Cloud Run |
| Secrets Management | Google Secret Manager |
| Frontend | HTML5 + CSS3 + JavaScript + WebRTC |
| Language | Python 3.11+ |

---

## 📦 Installation

### Prerequisites
- Python 3.11+
- Webcam
- Microphone
- Google Gemini API key

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/AIVA.git
cd AIVA

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create .env file
echo "GEMINI_API_KEY=your_gemini_api_key_here" > .env

# 4. Run AIVA
python app.py

# 5. Open browser
# Go to: http://127.0.0.1:8080
```

### Controls
| Action | How |
|---|---|
| Ask a question | Press **Space bar** or click **Ask AIVA** |
| Quit | Press **Q** in camera window |
| Activate voice | Space bar → speak naturally |

---

## ☁️ Google Cloud Deployment

```bash
# 1. Login to Google Cloud
gcloud auth login

# 2. Set project
gcloud config set project YOUR_PROJECT_ID

# 3. Enable services
gcloud services enable run.googleapis.com cloudbuild.googleapis.com

# 4. Store API key securely
echo -n "your_gemini_key" | gcloud secrets create GEMINI_API_KEY --data-file=-

# 5. Deploy
gcloud run deploy aiva-dashboard \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --port 8080 \
  --set-secrets GEMINI_API_KEY=GEMINI_API_KEY:latest
```

**Live Demo:** `https://aiva-dashboard-xxxxxx-uc.a.run.app`

---

## 📁 Project Structure

```
AIVA/
├── app.py                  # Main Flask + SocketIO server
├── calibrate.py            # Distance calibration tool
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container for Cloud Run
├── .gitignore              # Git ignore rules
├── .env                    # API keys (not uploaded to GitHub)
├── templates/
│   └── dashboard.html      # Web dashboard UI
└── README.md               # This file
```

---

## 🎯 Distance Calibration

For accurate distance readings, run the calibration tool:

```bash
python calibrate.py
```

1. Place any object exactly **1 metre** from camera
2. Press **Space** to capture 5+ samples
3. Copy the `FOCAL_CONSTANT` value into `app.py`

---

## 💬 Example Interactions

```
User:  "What is in front of me?"
AIVA:  "There is a wooden chair about 0.8 metres directly ahead,
        and a table to your right approximately 1.2 metres away."

User:  "Where is my phone?"
AIVA:  "Your phone is at 3 o'clock position, approximately
        0.5 metres to your right on a surface."

User:  "Is it safe to walk forward?"
AIVA:  "The path ahead appears clear for about 2 metres.
        There is a wall further ahead."

AIVA:  "Caution — cup 1.2 metres ahead, person on your left."
        (automatic, no button press needed)
```

---

## 🔭 Future Scope

### 🥽 Smart Goggle Integration (Primary Goal)

The ultimate vision for AIVA is integration with **affordable smart goggles** — making it a truly wearable, hands-free assistive device:

#### Two-Mode Goggle Architecture:

**Mode 1 — Standalone (Basic, Offline)**
- Goggles run AIVA locally on embedded hardware (Raspberry Pi Zero 2W)
- Real-time obstacle avoidance without internet
- Instant spoken warnings — zero latency
- Battery powered, fully portable
- Estimated cost: **under ₹5,000** (vs ₹1,50,000+ for existing solutions)

**Mode 2 — Connected via Bluetooth (Advanced Features)**
- Goggles connect to user's smartphone via Bluetooth
- Phone provides internet connectivity
- Unlocks full Google Gemini Vision AI capabilities
- Advanced scene understanding, text reading, face recognition
- Works anywhere the user has their phone

```
┌─────────────┐    Bluetooth    ┌──────────────┐    Internet    ┌─────────────┐
│   Goggles   │ ◄────────────► │  Smartphone  │ ◄───────────► │ Gemini AI   │
│  (Camera +  │                │  (Hotspot +  │               │  (Google    │
│   Speaker)  │                │   AIVA App)  │               │   Cloud)    │
└─────────────┘                └──────────────┘               └─────────────┘
     ▲
     │ Offline Mode
     ▼
┌─────────────┐
│  Local YOLO │
│  Detection  │
│  (No WiFi)  │
└─────────────┘
```

#### Why this approach?
- **No dependency** on internet for basic safety
- **Affordable** — uses existing smartphone the user already owns
- **Scalable** — basic model works everywhere, advanced features when connected
- **Practical** — goggles look like normal eyewear, no stigma

### 🗺️ Other Planned Features
- **Indoor navigation** — room mapping and turn-by-turn guidance
- **Face recognition** — identify known people (family, friends)
- **Currency detection** — identify and read banknotes
- **Medicine label reading** — prevent wrong medication
- **Emergency SOS** — detect falls, send location to contacts
- **Multi-language support** — Hindi, Tamil, Telugu and more Indian languages
- **Offline Gemini** — on-device AI when internet unavailable

---

## 🏆 Impact

| Metric | Value |
|---|---|
| People with vision impairment globally | 2.2 billion |
| Cost of existing smart glasses | $2,000 — $5,000 |
| Estimated AIVA goggle cost | Under ₹5,000 |
| Objects AIVA can detect | 80+ types |
| Languages supported (planned) | 10+ Indian languages |

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Harsh Chourasia**
- GitHub: [@harsha-0coder](https://github.com/harsha-0coder)
- Built with ❤️ for the visually impaired community

---

## 🙏 Acknowledgements

- [Google Gemini AI](https://ai.google.dev) — for powerful vision understanding
- [Ultralytics YOLOv8](https://ultralytics.com) — for real-time object detection
- [Google Cloud Run](https://cloud.google.com/run) — for scalable deployment
- The 2.2 billion people with vision impairment — the true inspiration for AIVA

---

> *"Technology should be a bridge, not a barrier. AIVA is built on the belief that AI can restore independence and dignity to every person with vision impairment — regardless of where they live or how much they earn."*
