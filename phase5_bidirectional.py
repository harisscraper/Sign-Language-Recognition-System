"""
Sign Language Recognition System
Phase 5: Bidirectional Communication
Compatible with mediapipe 0.10.30+ / TensorFlow 2.x
-----------------------------------------------------
TWO modes in one app:

  MODE A — Sign → Text/Speech  (same as Phase 4)
    Show signs to the camera → words appear + spoken aloud

  MODE B — Text/Speech → Sign  (NEW)
    Type a word or speak it → the app shows a reference
    image/GIF of that sign from an online dictionary,
    or displays a guide card if offline.

Controls:
    TAB        toggle between Mode A and Mode B
    ENTER      (Mode B) submit typed text
    SPACE      (Mode A) pause/resume recognition
    C          clear sentence
    T          speak current sentence (Mode A)
    Q          quit

Requirements:
    pip install tensorflow mediapipe opencv-python numpy pyttsx3 SpeechRecognition pyaudio requests Pillow

Run:
    python phase5_bidirectional.py
"""

import os, sys, time, threading, textwrap, urllib.request, io
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"

import cv2
import numpy as np
from pathlib import Path
from collections import deque

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult,
    PoseLandmarker,  PoseLandmarkerOptions,  PoseLandmarkerResult,
    FaceLandmarker,  FaceLandmarkerOptions,  FaceLandmarkerResult,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat
import tensorflow as tf

# ── Optional imports (graceful fallback) ─────────────────────────────────────
try:
    import pyttsx3
    TTS_OK = True
except ImportError:
    TTS_OK = False
    print("[WARN] pyttsx3 not found — TTS disabled")

try:
    import speech_recognition as sr
    STT_OK = True
except ImportError:
    STT_OK = False
    print("[WARN] SpeechRecognition not found — mic input disabled")

try:
    from PIL import Image as PILImage
    PIL_OK = True
except ImportError:
    PIL_OK = False

print(f"[INFO] TensorFlow {tf.__version__}  |  mediapipe {mp.__version__}")

# ── Config ─────────────────────────────────────────────────────────────────────
MODELS_DIR        = Path("models")
MODEL_PATH        = Path("model/sign_language_model.keras")
LABELS_PATH       = Path("model/labels.npy")
SIGNS_IMG_DIR     = Path("sign_images")
SIGNS_IMG_DIR.mkdir(exist_ok=True)
NUM_FRAMES        = 30
LANDMARK_DIM      = 1662
CONFIDENCE_THRESH = 0.85
COOLDOWN_SECS     = 1.5
WIN_W, WIN_H      = 1280, 720

# ── Load model ─────────────────────────────────────────────────────────────────
if not MODEL_PATH.exists():
    print(f"ERROR: Model not found at {MODEL_PATH}. Run Phase 3 first!")
    sys.exit(1)

print("[INFO] Loading LSTM model...")
model  = tf.keras.models.load_model(str(MODEL_PATH))
labels = np.load(str(LABELS_PATH), allow_pickle=True)
print(f"[INFO] Signs: {list(labels)}")

# ── MediaPipe ──────────────────────────────────────────────────────────────────
latest = {"hand": None, "pose": None, "face": None}
def on_hand(r,i,t): latest["hand"] = r
def on_pose(r,i,t): latest["pose"] = r
def on_face(r,i,t): latest["face"] = r
RunMode = mp_vision.RunningMode

def make_landmarkers():
    h = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS_DIR/"hand_landmarker.task")),
        running_mode=RunMode.LIVE_STREAM, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5, result_callback=on_hand))
    p = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS_DIR/"pose_landmarker_lite.task")),
        running_mode=RunMode.LIVE_STREAM,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5, result_callback=on_pose))
    f = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS_DIR/"face_landmarker.task")),
        running_mode=RunMode.LIVE_STREAM, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5, result_callback=on_face))
    return h, p, f

hand_lmk, pose_lmk, face_lmk = make_landmarkers()

# ── Landmark extractor ─────────────────────────────────────────────────────────
def extract_landmarks():
    pr   = latest["pose"]
    pose = (np.array([[lm.x,lm.y,lm.z,
                        lm.visibility if hasattr(lm,"visibility") else 0.0]
                       for lm in pr.pose_landmarks[0]]).flatten()
            if pr and pr.pose_landmarks else np.zeros(33*4))
    fr   = latest["face"]
    face = (np.array([[lm.x,lm.y,lm.z]
                       for lm in fr.face_landmarks[0]]).flatten()
            if fr and fr.face_landmarks else np.zeros(478*3))
    lh = rh = np.zeros(21*3)
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for i, hlms in enumerate(hr.hand_landmarks):
            arr = np.array([[lm.x,lm.y,lm.z] for lm in hlms]).flatten()
            try:    label = hr.handedness[i][0].display_name
            except: label = "Right"
            if label == "Left": lh = arr
            else:               rh = arr
    return np.concatenate([pose, face, lh, rh])

# ── Skeleton drawing ───────────────────────────────────────────────────────────
HAND_CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
             (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
             (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
POSE_CONN = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24)]

def draw_skeleton(frame):
    h, w = frame.shape[:2]
    def pt(lm): return int(lm.x*w), int(lm.y*h)
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for hlms in hr.hand_landmarks:
            for a,b in HAND_CONN:
                cv2.line(frame, pt(hlms[a]), pt(hlms[b]), (0,200,255), 2)
            for lm in hlms:
                cv2.circle(frame, pt(lm), 4, (0,255,170), -1)
    pr = latest["pose"]
    if pr and pr.pose_landmarks:
        lms = pr.pose_landmarks[0]
        for a,b in POSE_CONN:
            if a<len(lms) and b<len(lms):
                cv2.line(frame, pt(lms[a]), pt(lms[b]), (255,200,50), 1)
        for lm in lms:
            cv2.circle(frame, pt(lm), 3, (255,165,0), -1)

# ── Text-to-speech ─────────────────────────────────────────────────────────────
def speak(text):
    if not TTS_OK or not text: return
    def _speak():
        try:
            e = pyttsx3.init(); e.setProperty("rate",150)
            e.say(text); e.runAndWait()
        except: pass
    threading.Thread(target=_speak, daemon=True).start()

# ── Speech-to-text (single shot, blocking — runs in thread) ───────────────────
stt_result = {"text": "", "status": "idle"}   # idle | listening | done | error

def listen_once():
    if not STT_OK:
        stt_result["status"] = "error"
        stt_result["text"]   = "SpeechRecognition not installed"
        return
    stt_result["status"] = "listening"
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
        text = recognizer.recognize_google(audio)
        stt_result["text"]   = text.lower()
        stt_result["status"] = "done"
    except sr.WaitTimeoutError:
        stt_result["text"]   = ""
        stt_result["status"] = "error"
    except Exception as e:
        stt_result["text"]   = ""
        stt_result["status"] = "error"

# ── Sign reference cards (Mode B) ─────────────────────────────────────────────
# Fetch a sign image from an online ASL dictionary
ASL_IMG_URL = "https://www.signingsavvy.com/images/words/{word}/1.jpg"

def fetch_sign_image(word):
    """Try to download a reference image for the sign. Returns BGR numpy array or None."""
    cache = SIGNS_IMG_DIR / f"{word.lower()}.jpg"
    if cache.exists():
        img = cv2.imread(str(cache))
        if img is not None:
            return img
    try:
        url = f"https://www.lifeprint.com/asl101/gifs-ms/{word.lower()}.gif"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as r:
            data = r.read()
        if PIL_OK:
            pil = PILImage.open(io.BytesIO(data)).convert("RGB")
            arr = np.array(pil)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(cache), bgr)
            return bgr
    except Exception:
        pass
    return None

def make_guide_card(word, canvas_h, canvas_w):
    """
    Fallback: draw a clean guide card when no image is available.
    Shows the word, fingerspelling hint, and a how-to description.
    """
    card = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    card[:] = (30, 30, 40)

    # Title
    cv2.putText(card, word.upper(), (canvas_w//2 - len(word)*22, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0,255,170), 4)
    cv2.putText(card, "ASL Reference", (canvas_w//2 - 110, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160,160,160), 1)

    # Divider
    cv2.line(card, (60, 140), (canvas_w-60, 140), (80,80,80), 1)

    # Fingerspelling row
    cv2.putText(card, "Fingerspell:", (60, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1)
    x = 220
    for ch in word.upper():
        cv2.rectangle(card, (x-2, 158), (x+28, 188), (60,60,80), -1)
        cv2.putText(card, ch, (x+4, 182),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,220,255), 2)
        x += 38

    # Tips per known sign
    TIPS = {
        "hello": ["Flat hand at forehead", "Move hand outward like a salute"],
        "yes":   ["Make a fist", "Nod fist up and down"],
        "no":    ["Extend index + middle fingers", "Tap them to thumb twice"],
        "thanks":["Flat hand at chin", "Move hand forward and down"],
        "iloveyou": ["Extend thumb, index, pinky", "Hold out toward person"],
    }
    tips = TIPS.get(word.lower(), ["Refer to an ASL dictionary for this sign",
                                    "Try aslpro.com or handspeak.com"])
    cv2.putText(card, "How to sign:", (60, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1)
    for i, tip in enumerate(tips):
        cv2.putText(card, f"  {i+1}. {tip}", (60, 275 + i*34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240,240,240), 1)

    # Footer
    cv2.putText(card, "aslpro.com  |  handspeak.com  |  lifeprint.com",
                (60, canvas_h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100,100,100), 1)
    return card

def render_sign_panel(word, panel_h, panel_w):
    """Return a BGR image for the sign reference panel."""
    img = fetch_sign_image(word)
    if img is not None:
        # Resize to fit panel
        scale = min(panel_w / img.shape[1], panel_h / img.shape[0])
        new_w = int(img.shape[1] * scale)
        new_h = int(img.shape[0] * scale)
        img   = cv2.resize(img, (new_w, new_h))
        canvas = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 40)
        y_off = (panel_h - new_h) // 2
        x_off = (panel_w - new_w) // 2
        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = img
        return canvas
    return make_guide_card(word, panel_h, panel_w)

# ── Mode B UI helpers ──────────────────────────────────────────────────────────
def draw_mode_b(canvas, typed_text, sign_word, stt_status):
    """Draw the text-to-sign interface on canvas."""
    h, w = canvas.shape[:2]
    canvas[:] = (20, 20, 28)

    # Header
    cv2.rectangle(canvas, (0,0), (w,60), (30,30,40), -1)
    cv2.putText(canvas, "MODE B — Text / Speech  →  Sign",
                (20,38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,170), 2)
    cv2.putText(canvas, "TAB = switch mode   Q = quit",
                (w-370,38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140,140,140), 1)

    # Input box
    cv2.rectangle(canvas, (20,80), (w-20,130), (45,45,55), -1)
    cv2.rectangle(canvas, (20,80), (w-20,130), (80,80,100), 1)
    cv2.putText(canvas, "Type a word (ENTER to show sign):",
                (32,104), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160,160,160), 1)
    display_text = typed_text + "|"
    cv2.putText(canvas, display_text,
                (32,124), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

    # Mic status
    mic_colors = {"idle":"(140,140,140)", "listening":"(0,200,255)",
                  "done":"(0,255,100)",   "error":"(80,80,255)"}
    mic_labels = {"idle":"M = mic input", "listening":"Listening...",
                  "done":f'Heard: "{stt_result["text"]}"', "error":"Mic error / timeout"}
    try: mc = eval(mic_colors.get(stt_status,"(140,140,140)"))
    except: mc = (140,140,140)
    cv2.putText(canvas, mic_labels.get(stt_status,""),
                (32, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mc, 1)

    # Sign panel
    if sign_word:
        panel = render_sign_panel(sign_word, h-200, w-40)
        canvas[200:200+panel.shape[0], 20:20+panel.shape[1]] = panel
    else:
        cv2.putText(canvas, "Enter a word above to see the sign",
                    (w//2-200, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80,80,80), 1)

    # Controls bar
    cv2.rectangle(canvas, (0,h-40), (w,h), (30,30,40), -1)
    cv2.putText(canvas, "ENTER = show sign   M = microphone   BACKSPACE = delete   TAB = Mode A",
                (20, h-14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140,140,140), 1)

# ── Mode A UI helpers ──────────────────────────────────────────────────────────
def draw_mode_a_hud(frame, prediction, confidence, sentence, fps, buf_pct, paused):
    fh, fw = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar,(0,0),(fw,65),(0,0,0),-1)
    cv2.addWeighted(bar,0.6,frame,0.4,0,frame)

    cv2.putText(frame,f"FPS:{fps:.0f}",(12,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.65,(180,180,180),1)
    cv2.putText(frame,f"Buf:{buf_pct:.0f}%",(12,54),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,200,255) if buf_pct>=100 else (180,180,0),1)

    mode_txt = "MODE A — Sign → Text/Speech"
    if paused: mode_txt += "  [PAUSED]"
    cv2.putText(frame, mode_txt, (fw//2-180,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,170),2)
    cv2.putText(frame,"TAB=switch  SPACE=pause  C=clear  T=speak  Q=quit",
                (fw//2-230,54),cv2.FONT_HERSHEY_SIMPLEX,0.42,(140,140,140),1)

    if prediction:
        color = (0,255,170) if confidence>=CONFIDENCE_THRESH else (100,100,255)
        cv2.putText(frame,f"{prediction.upper()}  {confidence*100:.0f}%",
                    (fw-310,40),cv2.FONT_HERSHEY_SIMPLEX,1.0,color,2)

    sent_bar = frame.copy()
    cv2.rectangle(sent_bar,(0,fh-75),(fw,fh),(0,0,0),-1)
    cv2.addWeighted(sent_bar,0.65,frame,0.35,0,frame)
    sentence_txt = " ".join(sentence) if sentence else "..."
    cv2.putText(frame,"Sentence:",(12,fh-50),cv2.FONT_HERSHEY_SIMPLEX,0.55,(160,160,160),1)
    cv2.putText(frame,sentence_txt,(12,fh-18),cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2)

def draw_confidence_bars(frame, probs, labels):
    x, y = 20, 80
    bw, bh, gap = 150, 16, 5
    for i,(prob,lbl) in enumerate(zip(probs,labels)):
        by    = y + i*(bh+gap)
        color = (0,255,170) if i==np.argmax(probs) else (80,80,80)
        cv2.rectangle(frame,(x,by),(x+bw,by+bh),(40,40,40),-1)
        cv2.rectangle(frame,(x,by),(x+int(prob*bw),by+bh),color,-1)
        cv2.putText(frame,f"{lbl}:{prob*100:.0f}%",
                    (x+bw+6,by+12),cv2.FONT_HERSHEY_SIMPLEX,0.44,(200,200,200),1)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIN_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WIN_H)
    if not cap.isOpened():
        print("ERROR: Camera not found."); return

    mode        = "A"          # "A" = sign→text, "B" = text→sign
    buffer      = deque(maxlen=NUM_FRAMES)
    sentence    = []
    last_word   = ""; last_word_time = 0
    prediction  = ""; confidence = 0.0
    paused      = False
    typed_text  = ""
    sign_word   = ""
    prev_time   = time.time()
    ts_ms       = 0
    probs_cache = np.zeros(len(labels))

    print("Phase 5 running.  TAB to switch mode.  Q to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms += 1
            mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
            hand_lmk.detect_async(mp_img, ts_ms)
            pose_lmk.detect_async(mp_img, ts_ms)
            face_lmk.detect_async(mp_img, ts_ms)

            now  = time.time()
            fps  = 1.0 / (now - prev_time + 1e-9); prev_time = now

            # ── MODE A: Sign recognition ──────────────────────────────────────
            if mode == "A":
                if not paused:
                    lm = extract_landmarks()
                    buffer.append(lm)
                    if len(buffer) == NUM_FRAMES:
                        seq         = np.expand_dims(np.array(buffer),0)
                        probs_cache = model.predict(seq, verbose=0)[0]
                        idx         = int(np.argmax(probs_cache))
                        prediction  = labels[idx]
                        confidence  = float(probs_cache[idx])
                        if (confidence >= CONFIDENCE_THRESH and
                                (prediction != last_word or
                                 now - last_word_time > COOLDOWN_SECS*3)):
                            if now - last_word_time > COOLDOWN_SECS:
                                sentence.append(prediction)
                                speak(prediction)
                                last_word = prediction; last_word_time = now
                                print(f"  Word: {prediction} ({confidence*100:.0f}%) → {' '.join(sentence)}")

                draw_skeleton(frame)
                draw_confidence_bars(frame, probs_cache, labels)
                buf_pct = (len(buffer)/NUM_FRAMES)*100
                draw_mode_a_hud(frame, prediction, confidence, sentence, fps, buf_pct, paused)
                canvas = frame

            # ── MODE B: Text → Sign ───────────────────────────────────────────
            else:
                canvas = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
                draw_mode_b(canvas, typed_text, sign_word, stt_result["status"])
                # Check if STT finished
                if stt_result["status"] == "done" and stt_result["text"]:
                    word = stt_result["text"].strip().split()[0]
                    sign_word  = word
                    typed_text = word
                    stt_result["status"] = "idle"
                    speak(word)

            cv2.imshow("Sign Language System — Phase 5", canvas)
            key = cv2.waitKey(1) & 0xFF

            # ── Global keys ───────────────────────────────────────────────────
            if key == ord('q'):
                break
            elif key == 9:   # TAB
                mode = "B" if mode == "A" else "A"
                print(f"  Switched to Mode {mode}")

            # ── Mode A keys ───────────────────────────────────────────────────
            elif mode == "A":
                if key == ord(' '): paused = not paused
                elif key == ord('c'): sentence.clear(); print("  Sentence cleared")
                elif key == ord('t'):
                    txt = " ".join(sentence)
                    if txt: speak(txt); print(f"  Speaking: {txt}")

            # ── Mode B keys ───────────────────────────────────────────────────
            elif mode == "B":
                if key == 13:  # ENTER
                    if typed_text.strip():
                        word = typed_text.strip().split()[0].lower()
                        sign_word  = word
                        typed_text = word
                        speak(word)
                        print(f"  Showing sign for: {word}")
                elif key == 8:  # BACKSPACE
                    typed_text = typed_text[:-1]
                elif key == ord('m'):
                    if stt_result["status"] not in ("listening",):
                        stt_result["status"] = "idle"
                        threading.Thread(target=listen_once, daemon=True).start()
                elif 32 <= key <= 126:
                    typed_text += chr(key)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        hand_lmk.close(); pose_lmk.close(); face_lmk.close()
        print("\nPhase 5 complete. Your full sign language system is running!")

if __name__ == "__main__":
    main()
