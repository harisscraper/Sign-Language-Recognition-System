"""
Sign Language Recognition System
Phase 1: Real-time Landmark Detection
Works with mediapipe 0.10.30+ on Windows (no mp.solutions needed)
------------------------------------------------------------------
On first run this script downloads 3 small model files (~15 MB total)
into a 'models/' folder next to this script. Internet required once.

Requirements:
    pip install mediapipe opencv-python numpy requests

Run:
    python phase1_landmark_detection.py
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import time
import urllib.request
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult,
    PoseLandmarker, PoseLandmarkerOptions, PoseLandmarkerResult,
    FaceLandmarker, FaceLandmarkerOptions, FaceLandmarkerResult,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat

print(f"[INFO] mediapipe {mp.__version__}  |  opencv {cv2.__version__}")

# ── Model URLs & local paths ──────────────────────────────────────────────────
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODELS = {
    "hand":  ("hand_landmarker.task",
              "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
    "pose":  ("pose_landmarker_lite.task",
              "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"),
    "face":  ("face_landmarker.task",
              "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"),
}

def download_models():
    for key, (filename, url) in MODELS.items():
        path = MODELS_DIR / filename
        if not path.exists():
            print(f"[DOWNLOAD] {filename} ...")
            try:
                urllib.request.urlretrieve(url, path)
                print(f"[OK] {filename} saved to {path}")
            except Exception as e:
                print(f"[ERROR] Could not download {filename}: {e}")
                print(f"  Try manually downloading from:\n  {url}")
                print(f"  Save it to: {path}")
                raise
        else:
            print(f"[OK] {filename} already exists.")

download_models()

# ── Shared result containers (Tasks API is callback-based) ────────────────────
latest = {"hand": None, "pose": None, "face": None}

def on_hand(result: HandLandmarkerResult, img, ts): latest["hand"] = result
def on_pose(result: PoseLandmarkerResult, img, ts): latest["pose"] = result
def on_face(result: FaceLandmarkerResult, img, ts): latest["face"] = result

# ── Build landmarkers ─────────────────────────────────────────────────────────
RunMode = mp_vision.RunningMode

hand_landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR / MODELS["hand"][0])),
    running_mode=RunMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=on_hand,
))

pose_landmarker = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR / MODELS["pose"][0])),
    running_mode=RunMode.LIVE_STREAM,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=on_pose,
))

face_landmarker = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR / MODELS["face"][0])),
    running_mode=RunMode.LIVE_STREAM,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=on_face,
))

print("[INFO] All models loaded. Starting camera...")

# ── Landmark extractor ────────────────────────────────────────────────────────
def extract_landmarks():
    """
    Flatten all landmark coordinates into one numpy array (1662,).
      Pose:       33 pts x 4  = 132
      Face:      478 pts x 3  = 1434  (Tasks API gives 478, not 468)
      Left hand:  21 pts x 3  =  63
      Right hand: 21 pts x 3  =  63
    """
    # Pose
    pr = latest["pose"]
    if pr and pr.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility if hasattr(lm, 'visibility') else 0.0]
                          for lm in pr.pose_landmarks[0]]).flatten()
    else:
        pose = np.zeros(33 * 4)

    # Face
    fr = latest["face"]
    if fr and fr.face_landmarks:
        face = np.array([[lm.x, lm.y, lm.z]
                          for lm in fr.face_landmarks[0]]).flatten()
    else:
        face = np.zeros(478 * 3)

    # Hands
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for i, hand_lms in enumerate(hr.hand_landmarks):
            arr = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms]).flatten()
            try:
                label = hr.handedness[i][0].display_name   # "Left" or "Right"
            except Exception:
                label = "Right"
            if label == "Left":
                lh = arr
            else:
                rh = arr

    return np.concatenate([pose, face, lh, rh])


# ── Drawing helpers ───────────────────────────────────────────────────────────
def draw_landmarks(frame, h, w):
    """Draw dots and connections manually from Tasks API results."""

    def pt(lm):
        return int(lm.x * w), int(lm.y * h)

    # Hand connections (21 landmarks, MediaPipe hand topology)
    HAND_CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),          # thumb
        (0,5),(5,6),(6,7),(7,8),           # index
        (0,9),(9,10),(10,11),(11,12),      # middle
        (0,13),(13,14),(14,15),(15,16),    # ring
        (0,17),(17,18),(18,19),(19,20),    # pinky
        (5,9),(9,13),(13,17),              # palm
    ]
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for hand_lms in hr.hand_landmarks:
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pt(hand_lms[a]), pt(hand_lms[b]), (0, 200, 255), 2)
            for lm in hand_lms:
                cv2.circle(frame, pt(lm), 4, (0, 255, 170), -1)

    # Pose — draw key upper-body connections only
    POSE_CONNECTIONS = [
        (11,12),(11,13),(13,15),(12,14),(14,16),  # shoulders + arms
        (11,23),(12,24),(23,24),                   # torso
        (0,1),(1,2),(2,3),(3,7),                   # face outline
        (0,4),(4,5),(5,6),(6,8),
    ]
    pr = latest["pose"]
    if pr and pr.pose_landmarks:
        lms = pr.pose_landmarks[0]
        for a, b in POSE_CONNECTIONS:
            if a < len(lms) and b < len(lms):
                cv2.line(frame, pt(lms[a]), pt(lms[b]), (255, 200, 50), 1)
        for lm in lms:
            cv2.circle(frame, pt(lm), 3, (255, 165, 0), -1)

    # Face — just draw dots (478 points, drawing all connections is noisy)
    fr = latest["face"]
    if fr and fr.face_landmarks:
        for lm in fr.face_landmarks[0]:
            x, y = int(lm.x * w), int(lm.y * h)
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(frame, (x, y), 1, (180, 180, 180), -1)


def draw_hud(frame, fps, hands_detected, num_hands, vec_len):
    fh, fw = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (fw, 55), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}",
                (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 170), 2)

    label = f"HANDS: {num_hands} detected" if hands_detected else "HANDS: none"
    color = (0, 255, 170) if hands_detected else (120, 120, 120)
    cv2.putText(frame, label,
                (fw // 2 - 110, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(frame, f"Vec: {vec_len}d",
                (fw - 140, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    cv2.putText(frame, "Q = quit  |  Phase 1: Hand + Pose + Face Landmarks",
                (10, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    if not cap.isOpened():
        print("ERROR: Camera not found. Try VideoCapture(1) instead of VideoCapture(0).")
        return

    prev_time = time.time()
    ts_ms = 0
    print("Camera open. Show your hands to the camera. Press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed — exiting.")
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Tasks API requires monotonically increasing timestamps in ms
            ts_ms += 1
            mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)

            hand_landmarker.detect_async(mp_img, ts_ms)
            pose_landmarker.detect_async(mp_img, ts_ms)
            face_landmarker.detect_async(mp_img, ts_ms)

            draw_landmarks(frame, h, w)

            landmarks      = extract_landmarks()
            hr             = latest["hand"]
            hands_detected = hr is not None and bool(hr.hand_landmarks)
            num_hands      = len(hr.hand_landmarks) if hands_detected else 0

            now       = time.time()
            fps       = 1.0 / (now - prev_time + 1e-9)
            prev_time = now

            draw_hud(frame, fps, hands_detected, num_hands, len(landmarks))

            if hands_detected:
                print(f"\rLandmarks[0:12]: {landmarks[:12].round(4)}", end="", flush=True)

            cv2.imshow("Sign Language — Phase 1", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        hand_landmarker.close()
        pose_landmarker.close()
        face_landmarker.close()
        print("\n\nPhase 1 complete. Ready for Phase 2!")


if __name__ == "__main__":
    main()