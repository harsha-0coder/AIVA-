from dotenv import load_dotenv
load_dotenv()

import cv2
import threading
import time
import queue
import logging
import os
import io
from datetime import datetime

import numpy as np
from flask import Flask, render_template, Response
from flask_socketio import SocketIO

from PIL import Image
from ultralytics import YOLO
from google import genai
from google.genai import types

try:
    import speech_recognition as sr
    import pyttsx3
    AUDIO_AVAILABLE =True
except Exception:
    AUDIO_AVAILABLE = False
    sr = None
    pyttsx3 = None

IS_CLOUD = os.getenv("K_SERVICE") is not None

GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL     = "models/gemini-flash-latest"
YOLO_MODEL_PATH  = "yolov8n.pt"
CAMERA_INDEX     = int(os.getenv("CAMERA_INDEX", "0"))
MIC_DEVICE_INDEX = None

SAFE_DISTANCE_M  = 2.5
WARNING_COOLDOWN = 5.0
FOCAL_CONSTANT   = int(os.getenv("FOCAL_CONSTANT", "500"))
WARNING_SKIP     = {}
ANNOUNCE_PERSONS = True 

MIN_CONFIDENCE   = 0.55

UNLIKELY_INDOORS = {
    "bear", "elephant", "zebra", "giraffe", "horse",
    "cow", "sheep", "bird", "cat", "dog",
}

PORT             = int(os.getenv("PORT", "8080"))



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(threadName)-12s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("AIVA")



app = Flask(__name__)
app.config["SECRET_KEY"] = "aiva-secret-2024"


socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading",
    logger=False,
    engineio_logger=False,
)


_conv_lock = threading.Lock()
conversation = []


def log_message(role: str, text: str):
    entry = {
        "role": role,
        "text": text,
        "time": datetime.now().strftime("%H:%M:%S"),
    }
    with _conv_lock:
        conversation.append(entry)
    socketio.emit("message", entry)
    log.info("[%s] %s", role.upper(), text)


_gemini = genai.Client(api_key=GEMINI_API_KEY)


def gemini_ask(prompt: str, frame: np.ndarray) -> str:
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
        img_part  = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
        text_part = types.Part.from_text(text=prompt)
        resp = _gemini.models.generate_content(
            model=GEMINI_MODEL,
            contents=[types.Content(role="user", parts=[img_part, text_part])],
        )
        return resp.text.strip()
    except Exception as exc:
        log.error("Gemini error: %s", exc)
        return "Sorry, I could not reach the AI service right now."



log.info("Loading YOLO ...")
_yolo = YOLO(YOLO_MODEL_PATH)
log.info("YOLO ready.")


def _estimate_distance(pixel_height: int) -> float:
    if pixel_height < 8:
        return 99.0
    return round(FOCAL_CONSTANT / pixel_height, 2)


def _direction(cx: int, frame_width: int) -> str:
    t = frame_width / 3
    if cx < t:       return "to your left"
    if cx > 2 * t:   return "to your right"
    return "straight ahead"



_frame_lock  = threading.Lock()
_latest_frame = None

_scene_lock  = threading.Lock()
_scene_objects = []

_warn_lock   = threading.Lock()
_last_warn   = 0.0

_busy        = threading.Event()
_mjpeg_queue = queue.Queue(maxsize=2)


def _set_frame(f):
    global _latest_frame
    with _frame_lock:
        _latest_frame = f.copy()


def _get_frame():
    with _frame_lock:
        return None if _latest_frame is None else _latest_frame.copy()


def _set_scene(objs):
    with _scene_lock:
        _scene_objects.clear()
        _scene_objects.extend(objs)


def _get_scene():
    with _scene_lock:
        return list(_scene_objects)



_tts_queue = queue.Queue()


def _tts_worker():
    engine = None 
    if AUDIO_AVAILABLE and not IS_CLOUD:
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate",160)
        except Exception:
            engine = None

    while True:
        text = _tts_queue.get()
        if text is None:
            break

        if engine:
            engine.say(text)
            engine.runAndWait()

        _tts_queue.task_done()


threading.Thread(target=_tts_worker, name="TTS", daemon=True).start()


def speak(text: str, role: str = "aiva", wait: bool = False):
    log_message(role, text)
    _tts_queue.put(text)
    if wait:
        _tts_queue.join()



def _build_prompt(question: str, scene: list) -> str:
    q = question.lower().strip()

    location_kws = ("where is", "where's", "find my", "locate", "can you see my", "is my", "where are")
    for kw in location_kws:
        if kw in q:
            obj = q.split(kw, 1)[-1].strip().strip("?").strip()
            return (
                f"The user is blind or has very low vision. Look carefully at this image "
                f"and tell them exactly where '{obj}' is. Use clock positions "
                f"(12 o'clock = straight ahead, 3 o'clock = right, 9 o'clock = left) "
                f"and estimate distance in metres. If not visible, say so clearly."
            )

    describe_kws = ("describe", "what do you see", "what's around", "what is around",
                    "what is in front", "what's in front", "surroundings", "tell me about")
    for kw in describe_kws:
        if kw in q:
            return (
                "The user is blind. Act as their eyes. Describe everything in the image: "
                "objects, positions (left/centre/right, near/far), colours, hazards. "
                "Be clear and concise."
            )

    hazard_kws = ("obstacle", "hazard", "safe to walk", "path clear", "can i walk", "blocked")
    for kw in hazard_kws:
        if kw in q:
            return (
                "The user is blind. Analyse this image for obstacles on a walking path. "
                "Describe each obstacle, its clock-position, rough distance. "
                "State clearly if the path is safe or blocked."
            )

    people_kws = ("who is", "is there a person", "how many people", "anyone", "people")
    for kw in people_kws:
        if kw in q:
            return (
                "The user is blind. Describe any people in this image: "
                "how many, clock-position, what they're doing, distance. "
                "If no people, say so."
            )

    scene_summary = (
        "; ".join(f"{o['label']} {o['distance']}m {o['direction']}" for o in scene)
        or "nothing detected"
    )
    return (
        f"The user is blind and asks: '{question}'. "
        f"Object detector sees: {scene_summary}. "
        f"Answer clearly using the image. Be brief."
    )



def process_question(question: str):
    _busy.set()
    try:
        log_message("user", question)
        frame = _get_frame()
        if frame is None:
            speak("The camera is not available right now.", wait=True)
            return
        speak("Let me look ...", wait=False)
        answer = gemini_ask(_build_prompt(question, _get_scene()), frame)
        speak(answer, wait=True)
    finally:
        _busy.clear()



if AUDIO_AVAILABLE and not IS_CLOUD:
    _recognizer = sr.Recognizer()
    _recognizer.energy_threshold = 300
    _recognizer.dynamic_energy_threshold = True
else:
    _recognizer = None

if not IS_CLOUD and AUDIO_AVAILABLE:
    try:
        _mic = sr.Microphone(device_index=MIC_DEVICE_INDEX)
        log.info("Calibrating microphone ...")
        with _mic as _src:
            _recognizer.adjust_for_ambient_noise(_src, duration=1.5)
        log.info("Microphone ready.")
    except Exception as e:
        log.warning("Mic not available: %s", e)
        _mic = None
else:
    _mic = None
    log.info("Microphone disabled in Cloud Run.")


def listen_for_question():
    if _mic is None:
        speak("Voice input is not available in cloud mode.")
        return None

    speak("Yes, go ahead.", wait=True)
    log_message("system", "Listening for question ...")
    socketio.emit("listening", {"active": True})
    try:
        with _mic as source:
            _recognizer.adjust_for_ambient_noise(source, duration=0.3)
            audio = _recognizer.listen(source, timeout=8, phrase_time_limit=10)
        text = _recognizer.recognize_google(audio)
        return text
    except sr.WaitTimeoutError:
        speak("I didn't hear anything. Click Ask AIVA to try again.", wait=True)
    except sr.UnknownValueError:
        speak("I couldn't understand that. Please try again.", wait=True)
    except Exception as exc:
        log.error("Mic error: %s", exc)
        speak("Something went wrong with the microphone.", wait=True)
    finally:
        socketio.emit("listening", {"active": False})
    return None



def _handle_ask():
    _busy.set()
    try:
        question = listen_for_question()
        if question:
            process_question(question)
    finally:
        _busy.clear()



def vision_loop():
    global _last_warn

    if IS_CLOUD:
        log.info("Vision loop disabled in Cloud Run.")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log.error("Cannot open camera.")
        log_message("system", "Camera not available.")
        return

    log_message("system", "Camera opened. Vision loop running.")

    DIR_LABEL = {
        "straight ahead": "ahead",
        "to your left":   "on your left",
        "to your right":  "on your right",
    }
    DIR_ORDER = ["straight ahead", "to your left", "to your right"]

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        _set_frame(frame)

        results  = _yolo(frame, verbose=False)[0]
        h, w, _  = frame.shape
        detected = []

        for box in results.boxes:
            conf           = float(box.conf[0])
            if conf < MIN_CONFIDENCE:
                continue                          # skip low-confidence detections

            cls            = int(box.cls[0])
            label          = _yolo.names[cls]

            if label in UNLIKELY_INDOORS:
                continue                          # skip animal false-positives indoors

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            dist           = _estimate_distance(y2 - y1)
            cx             = (x1 + x2) // 2
            direction      = _direction(cx, w)
            detected.append({"label": label, "distance": dist, "direction": direction})

        _set_scene(detected)

        # Auto obstacle warning
        if not _busy.is_set():
            obstacles, persons = [], []
            seen = set()
            for o in detected:
                if o["distance"] >= SAFE_DISTANCE_M:
                    continue
                lbl = o["label"]
                if lbl == "person":
                    persons.append(o)
                elif lbl not in WARNING_SKIP:
                    key = f"{lbl}_{o['direction']}"
                    if key not in seen:
                        seen.add(key)
                        obstacles.append(o)

            if obstacles or (ANNOUNCE_PERSONS and persons):
                now = time.time()
                with _warn_lock:
                    if now - _last_warn > WARNING_COOLDOWN:
                        _last_warn = now
                        phrases = []
                        obstacles.sort(key=lambda o: (DIR_ORDER.index(o["direction"]), o["distance"]))
                        for o in obstacles:
                            phrases.append(f"{o['label']} {o['distance']}m {DIR_LABEL[o['direction']]}")
                        if ANNOUNCE_PERSONS and persons:
                            nearest_p = min(persons, key=lambda o: o["distance"])
                            count = len(persons)
                            if count == 1:
                                phrases.append(f"a person {nearest_p['distance']}m {DIR_LABEL[nearest_p['direction']]}")
                            else:
                                phrases.append(f"{count} people nearby")
                        if phrases:
                            msg = "Caution — " + ", ".join(phrases) + "."
                            speak(msg)

        # Push annotated frame to MJPEG stream
        annotated = results.plot()
        _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not _mjpeg_queue.full():
            _mjpeg_queue.put(jpeg.tobytes())


def _mjpeg_generator():
    while True:
        try:
            frame_bytes = _mjpeg_queue.get(timeout=1)
        except queue.Empty:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )

def process_question_cloud(question: str, frame_b64: str = None):
    _busy.set()
    try:
        log_message("user", question)
        log_message("aiva", "Let me look ...")

        if frame_b64:
            # Use browser-captured frame
            import base64
            frame_bytes = base64.b64decode(frame_b64)
            try:
                img_part  = types.Part.from_bytes(
                    data=frame_bytes, mime_type="image/jpeg"
                )
                text_part = types.Part.from_text(
                    text=f"The user is blind and asks: '{question}'. "
                         f"Answer clearly using the image."
                )
                resp = _gemini.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=[types.Content(
                        role="user", parts=[img_part, text_part]
                    )]
                )
                answer = resp.text.strip()
            except Exception as e:
                answer = f"Sorry, could not analyse image: {e}"
        else:
            # No frame — text only answer
            try:
                resp = _gemini.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=f"The user is blind and asks: '{question}'. Answer helpfully and briefly."
                )
                answer = resp.text.strip()
            except Exception as e:
                answer = f"Sorry, could not reach AI: {e}"

        log_message("aiva", answer)
    finally:
        _busy.clear()

@app.route("/video_feed")
def video_feed():
    if IS_CLOUD:
        # Return a simple placeholder image on Cloud Run
        return Response(
            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n\r\n",
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )



@socketio.on("connect")
def on_connect():
    log.info("Browser connected via WebSocket.")
    with _conv_lock:
        for entry in conversation:
            socketio.emit("message", entry)
    socketio.emit("status", {"ready": True})


socketio.on("ask")
@socketio.on("ask")
def on_ask(data=None):
    if _busy.is_set():
        socketio.emit("message",{
            "role":"system",
            "text":"Please wait.",
            "time":datetime.now().strftime("%H:%M:%S")}); return

    question = ""
    frame_b64 = None

    if data and isinstance(data, dict):
        question  = data.get("question","").strip()
        frame_b64 = data.get("frame", None)

    if question:
        threading.Thread(
            target=process_question_cloud,
            args=(question, frame_b64),
            daemon=True
        ).start()
    else:
        socketio.emit("message",{
            "role":"system",
            "text":"Please type your question in the box.",
            "time":datetime.now().strftime("%H:%M:%S")})

    # Cloud Run — question comes as text from browser
    if IS_CLOUD and data and data.get("question"):
        question = data["question"]
        threading.Thread(
            target=process_question,
            args=(question,),
            name="Question",
            daemon=True,
        ).start()
    elif not IS_CLOUD:
        threading.Thread(target=_handle_ask, name="Question", daemon=True).start()
    else:
        socketio.emit("message", {
            "role": "system",
            "text": "Type your question in the box and press Ask.",
            "time": datetime.now().strftime("%H:%M:%S"),
        })



@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/health")
def health():

    return {"status": "ok"}, 200


def _startup():
    time.sleep(2)
    if IS_CLOUD:
        log_message("aiva",
            "AIVA is ready on Google Cloud. "
            "Type your question in the box and press Ask AIVA."
        )
    else:
        speak(
            "AIVA is ready. I will warn you automatically if an obstacle is close. "
            "Press the Ask button to ask me a question.",
            wait=True,
        )


if __name__ == "__main__":
    log.info("Starting AIVA Dashboard ...")

    if not IS_CLOUD:
        threading.Thread(target=vision_loop, name="Vision", daemon=True).start()


    threading.Thread(target=_startup,    name="Greeting", daemon=True).start()

    # Use threading mode — no eventlet needed, works on Windows Python 3.12
    socketio.run(app, host="0.0.0.0", port=PORT, debug=False, allow_unsafe_werkzeug=True)