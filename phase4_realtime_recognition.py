"""
Sign Language Recognition System
Phase 4: Real-Time Recognition + Text & Speech Output
Compatible with mediapipe 0.10.30+ / TensorFlow 2.x
------------------------------------------------------
What this does:
  - Loads your trained LSTM model from Phase 3
  - Reads live webcam frames and extracts landmarks
  - Feeds rolling 30-frame windows into the model
  - Displays predicted sign + confidence on screen
  - Builds a sentence word by word
  - Speaks each completed word aloud via text-to-speech

Requirements:
    pip install tensorflow mediapipe opencv-python numpy pyttsx3

Run:
    python phase4_realtime_recognition.py
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"

import cv2
import numpy as np
import time
import threading
from pathlib import Path
from collections import deque

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult,
    PoseLandmarker, PoseLandmarkerOptions, PoseLandmarkerResult,
    FaceLandmarker, FaceLandmarkerOptions, FaceLandmarkerResult,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat

import tensorflow as tf

# Text-to-speech (optional — graceful fallback if not installed)
try:
    import pyttsx3
    tts_engine = pyttsx3.init()
    tts_engine.setProperty("rate", 150)
    TTS_AVAILABLE = True
    print("[INFO] Text-to-speech: enabled")
except Exception:
    TTS_AVAILABLE = False
    print("[WARN] pyttsx3 not found — TTS disabled. Run: pip install pyttsx3")

print(f"[INFO] TensorFlow {tf.__version__}  |  mediapipe {mp.__version__}")

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_DIR       = Path("models")
MODEL_PATH       = Path("model/sign_language_model.keras")
LABELS_PATH      = Path("model/labels.npy")
NUM_FRAMES       = 30
LANDMARK_DIM     = 1662
CONFIDENCE_THRESH = 0.85    # minimum confidence to accept a prediction
COOLDOWN_SECS    = 1.5      # seconds between word additions to sentence

# ── Load model & labels ───────────────────────────────────────────────────────
if not MODEL_PATH.exists():
    print(f"ERROR: Model not found at {MODEL_PATH}")
    print("Run phase3_train_model.py first!")
    exit(1)

print("[INFO] Loading model...")
model  = tf.keras.models.load_model(str(MODEL_PATH))
labels = np.load(str(LABELS_PATH), allow_pickle=True)
print(f"[INFO] Model loaded. Signs: {list(labels)}")

# ── MediaPipe setup ───────────────────────────────────────────────────────────
latest = {"hand": None, "pose": None, "face": None}

def on_hand(r: HandLandmarkerResult, img, ts): latest["hand"] = r
def on_pose(r: PoseLandmarkerResult, img, ts): latest["pose"] = r
def on_face(r: FaceLandmarkerResult, img, ts): latest["face"] = r

RunMode = mp_vision.RunningMode

hand_lmk = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR / "hand_landmarker.task")),
    running_mode=RunMode.LIVE_STREAM, num_hands=2,
    min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5, result_callback=on_hand,
))
pose_lmk = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR / "pose_landmarker_lite.task")),
    running_mode=RunMode.LIVE_STREAM,
    min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5, result_callback=on_pose,
))
face_lmk = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR / "face_landmarker.task")),
    running_mode=RunMode.LIVE_STREAM, num_faces=1,
    min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5, result_callback=on_face,
))

# ── Landmark extractor (same as Phase 1 & 2) ─────────────────────────────────
def extract_landmarks():
    pr = latest["pose"]
    pose = (np.array([[lm.x, lm.y, lm.z,
                        lm.visibility if hasattr(lm, "visibility") else 0.0]
                       for lm in pr.pose_landmarks[0]]).flatten()
            if pr and pr.pose_landmarks else np.zeros(33 * 4))

    fr = latest["face"]
    face = (np.array([[lm.x, lm.y, lm.z]
                       for lm in fr.face_landmarks[0]]).flatten()
            if fr and fr.face_landmarks else np.zeros(478 * 3))

    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for i, hand_lms in enumerate(hr.hand_landmarks):
            arr = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms]).flatten()
            try:
                label = hr.handedness[i][0].display_name
            except Exception:
                label = "Right"
            if label == "Left":
                lh = arr
            else:
                rh = arr

    return np.concatenate([pose, face, lh, rh])


# ── Drawing helpers ───────────────────────────────────────────────────────────
def draw_landmarks(frame):
    h, w = frame.shape[:2]
    def pt(lm): return int(lm.x * w), int(lm.y * h)

    HAND_CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                 (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
                 (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for hand_lms in hr.hand_landmarks:
            for a, b in HAND_CONN:
                cv2.line(frame, pt(hand_lms[a]), pt(hand_lms[b]), (0, 200, 255), 2)
            for lm in hand_lms:
                cv2.circle(frame, pt(lm), 4, (0, 255, 170), -1)

    pr = latest["pose"]
    if pr and pr.pose_landmarks:
        POSE_CONN = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24)]
        lms = pr.pose_landmarks[0]
        for a, b in POSE_CONN:
            if a < len(lms) and b < len(lms):
                cv2.line(frame, pt(lms[a]), pt(lms[b]), (255, 200, 50), 1)
        for lm in lms:
            cv2.circle(frame, pt(lm), 3, (255, 165, 0), -1)


def draw_confidence_bars(frame, probs, labels, x=20, y=80):
    """Draw a small bar chart of per-sign probabilities."""
    bar_max_w = 160
    bar_h     = 18
    gap       = 6
    for i, (prob, label) in enumerate(zip(probs, labels)):
        by    = y + i * (bar_h + gap)
        color = (0, 255, 170) if i == np.argmax(probs) else (100, 100, 100)
        # Background
        cv2.rectangle(frame, (x, by), (x + bar_max_w, by + bar_h), (40, 40, 40), -1)
        # Fill
        fill_w = int(prob * bar_max_w)
        cv2.rectangle(frame, (x, by), (x + fill_w, by + bar_h), color, -1)
        # Label + percent
        cv2.putText(frame, f"{label}: {prob*100:.0f}%",
                    (x + bar_max_w + 8, by + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)


def draw_hud(frame, prediction, confidence, sentence, fps, buf_pct):
    fh, fw = frame.shape[:2]

    # ── Top bar ───────────────────────────────────────────────────────────────
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (fw, 65), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)

    # Buffer fill indicator (shows how full the 30-frame window is)
    buf_label = f"Buffer: {buf_pct:.0f}%"
    buf_color = (0, 255, 170) if buf_pct >= 100 else (200, 200, 0)
    cv2.putText(frame, buf_label,
                (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, buf_color, 1)

    # ── Prediction box (top-right) ────────────────────────────────────────────
    if prediction and confidence >= CONFIDENCE_THRESH:
        pred_color = (0, 255, 170)
        pred_txt   = f"{prediction.upper()}  {confidence*100:.0f}%"
    elif prediction:
        pred_color = (100, 100, 255)
        pred_txt   = f"{prediction}  {confidence*100:.0f}%  (low)"
    else:
        pred_color = (120, 120, 120)
        pred_txt   = "detecting..."

    cv2.putText(frame, pred_txt,
                (fw - 340, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, pred_color, 2)

    # ── Sentence bar (bottom) ─────────────────────────────────────────────────
    sent_bar = frame.copy()
    cv2.rectangle(sent_bar, (0, fh - 80), (fw, fh), (0, 0, 0), -1)
    cv2.addWeighted(sent_bar, 0.65, frame, 0.35, 0, frame)

    sentence_txt = " ".join(sentence) if sentence else "..."
    cv2.putText(frame, "Sentence:", (12, fh - 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
    cv2.putText(frame, sentence_txt, (12, fh - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Controls hint
    cv2.putText(frame,
                "C = clear sentence   T = speak sentence   Q = quit",
                (fw - 430, fh - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1)


# ── TTS (runs in background thread so it doesn't freeze the video) ────────────
def speak(text):
    if not TTS_AVAILABLE or not text:
        return
    def _speak():
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 150)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[TTS error] {e}")
    threading.Thread(target=_speak, daemon=True).start()


# ── Main recognition loop ─────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    if not cap.isOpened():
        print("ERROR: Camera not found.")
        return

    # Rolling buffer — stores last NUM_FRAMES landmark vectors
    buffer        = deque(maxlen=NUM_FRAMES)
    sentence      = []
    last_word     = ""
    last_word_time = 0
    prediction    = ""
    confidence    = 0.0
    prev_time     = time.time()
    ts_ms         = 0

    print("Phase 4 running — make signs in front of the camera!")
    print("Controls:  C = clear sentence   T = speak sentence   Q = quit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            ts_ms += 1
            mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
            hand_lmk.detect_async(mp_img, ts_ms)
            pose_lmk.detect_async(mp_img, ts_ms)
            face_lmk.detect_async(mp_img, ts_ms)

            # Extract landmarks and add to rolling buffer
            lm = extract_landmarks()
            buffer.append(lm)

            # ── Run prediction when buffer is full ────────────────────────────
            if len(buffer) == NUM_FRAMES:
                seq    = np.expand_dims(np.array(buffer), axis=0)  # (1,30,1662)
                probs  = model.predict(seq, verbose=0)[0]
                idx    = int(np.argmax(probs))
                prediction  = labels[idx]
                confidence  = float(probs[idx])

                # Add to sentence if confident + cooldown passed
                now = time.time()
                if (confidence >= CONFIDENCE_THRESH and
                        (prediction != last_word or
                         now - last_word_time > COOLDOWN_SECS * 3)):
                    if now - last_word_time > COOLDOWN_SECS:
                        sentence.append(prediction)
                        speak(prediction)
                        last_word      = prediction
                        last_word_time = now
                        print(f"  Word: {prediction}  ({confidence*100:.0f}%)  →  {' '.join(sentence)}")

                draw_confidence_bars(frame, probs, labels)

            # Draw skeleton + HUD
            draw_landmarks(frame)
            buf_pct = (len(buffer) / NUM_FRAMES) * 100
            now     = time.time()
            fps     = 1.0 / (now - prev_time + 1e-9)
            prev_time = now
            draw_hud(frame, prediction, confidence, sentence, fps, buf_pct)

            cv2.imshow("Sign Language — Phase 4: Real-Time Recognition", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('c'):
                sentence.clear()
                print("  [Sentence cleared]")
            elif key == ord('t'):
                full = " ".join(sentence)
                if full:
                    speak(full)
                    print(f"  [Speaking] {full}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        hand_lmk.close()
        pose_lmk.close()
        face_lmk.close()
        print("\nPhase 4 done.")


if __name__ == "__main__":
    main()
