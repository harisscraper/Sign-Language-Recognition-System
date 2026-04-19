"""
Sign Language Recognition System
Phase 2: Gesture Data Collection
Works with mediapipe 0.10.30+ on Windows (Tasks API)
------------------------------------------------------
How it works:
  - You define a list of signs to collect (e.g. hello, yes, no, thanks, iloveyou)
  - For each sign, the script records NUM_SEQUENCES sequences
  - Each sequence = NUM_FRAMES consecutive landmark vectors saved as a .npy file
  - Output folder structure:
      data/
        hello/   0.npy  1.npy  ... 29.npy
        yes/     0.npy  1.npy  ... 29.npy
        ...

Requirements:
    pip install mediapipe opencv-python numpy

Run:
    python phase2_data_collection.py 
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import time
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult,
    PoseLandmarker, PoseLandmarkerOptions, PoseLandmarkerResult,
    FaceLandmarker, FaceLandmarkerOptions, FaceLandmarkerResult,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat

# ── CONFIG — edit these to add your own signs ─────────────────────────────────
SIGNS         = ["hello", "yes", "no", "thanks", "iloveyou"]
NUM_SEQUENCES = 30      # number of video clips per sign
NUM_FRAMES    = 30      # frames per clip  (≈1 second at 30fps)
DATA_DIR      = Path("data")
MODELS_DIR    = Path("models")

# ── Create data folders ───────────────────────────────────────────────────────
for sign in SIGNS:
    for seq in range(NUM_SEQUENCES):
        (DATA_DIR / sign / str(seq)).mkdir(parents=True, exist_ok=True)

# ── Load models (same files downloaded in Phase 1) ────────────────────────────
print("[INFO] Loading models...")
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
print("[INFO] Models ready.")

# ── Landmark extractor (same as Phase 1) ─────────────────────────────────────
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

# ── Drawing helper ────────────────────────────────────────────────────────────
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

# ── Status overlay ────────────────────────────────────────────────────────────
def draw_status(frame, sign, seq, frame_num, state):
    fh, fw = frame.shape[:2]

    # Top bar
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (fw, 70), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)

    # Sign name
    cv2.putText(frame, f"Sign: {sign.upper()}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 170), 2)

    # Sequence progress
    cv2.putText(frame, f"Clip {seq + 1}/{NUM_SEQUENCES}",
                (fw // 2 - 70, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Frame progress bar
    bar_w = int((frame_num / NUM_FRAMES) * 300)
    cv2.rectangle(frame, (fw - 320, 15), (fw - 20, 40), (60, 60, 60), -1)
    cv2.rectangle(frame, (fw - 320, 15), (fw - 320 + bar_w, 40), (0, 200, 255), -1)
    cv2.putText(frame, f"Frame {frame_num}/{NUM_FRAMES}",
                (fw - 318, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # State message (centre of screen)
    if state == "WAITING":
        msg   = f"Get ready for: {sign.upper()}"
        color = (0, 220, 255)
        hint  = "Press SPACE to start recording this clip"
    elif state == "RECORDING":
        msg   = "RECORDING..."
        color = (0, 60, 255)
        hint  = "Perform the sign now"
    else:
        msg   = "DONE"
        color = (0, 255, 100)
        hint  = ""

    # Semi-transparent message band
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, fh // 2 - 45), (fw, fh // 2 + 55), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
    cv2.putText(frame, msg,
                (fw // 2 - len(msg) * 10, fh // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    if hint:
        cv2.putText(frame, hint,
                    (fw // 2 - len(hint) * 5, fh // 2 + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Bottom legend
    cv2.putText(frame, "SPACE = record next clip   S = skip sign   Q = quit",
                (10, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

# ── Main collection loop ──────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    if not cap.isOpened():
        print("ERROR: Camera not found.")
        return

    ts_ms = 0
    print(f"\nCollecting data for signs: {SIGNS}")
    print(f"Each sign: {NUM_SEQUENCES} clips x {NUM_FRAMES} frames = {NUM_SEQUENCES * NUM_FRAMES} frames\n")

    try:
        for sign_idx, sign in enumerate(SIGNS):
            seq = 0
            while seq < NUM_SEQUENCES:
                state      = "WAITING"
                frame_num  = 0
                sequence   = []

                # ── WAITING state: show preview until SPACE ───────────────────
                while state == "WAITING":
                    ret, frame = cap.read()
                    if not ret: break
                    frame = cv2.flip(frame, 1)
                    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ts_ms += 1
                    mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
                    hand_lmk.detect_async(mp_img, ts_ms)
                    pose_lmk.detect_async(mp_img, ts_ms)
                    face_lmk.detect_async(mp_img, ts_ms)
                    draw_landmarks(frame)
                    draw_status(frame, sign, seq, 0, "WAITING")
                    cv2.imshow("Phase 2 — Data Collection", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(' '): state = "RECORDING"
                    if key == ord('s'): seq = NUM_SEQUENCES; state = "SKIP"
                    if key == ord('q'): raise KeyboardInterrupt

                if state == "SKIP":
                    break

                # ── RECORDING state: collect NUM_FRAMES ───────────────────────
                while frame_num < NUM_FRAMES:
                    ret, frame = cap.read()
                    if not ret: break
                    frame = cv2.flip(frame, 1)
                    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ts_ms += 1
                    mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
                    hand_lmk.detect_async(mp_img, ts_ms)
                    pose_lmk.detect_async(mp_img, ts_ms)
                    face_lmk.detect_async(mp_img, ts_ms)
                    time.sleep(0.01)   # small delay so callbacks fire

                    lm = extract_landmarks()
                    sequence.append(lm)

                    draw_landmarks(frame)
                    draw_status(frame, sign, seq, frame_num + 1, "RECORDING")
                    cv2.imshow("Phase 2 — Data Collection", frame)
                    cv2.waitKey(1)
                    frame_num += 1

                # Save sequence
                save_path = DATA_DIR / sign / str(seq) / "frames.npy"
                np.save(str(save_path), np.array(sequence))
                print(f"  Saved: {save_path}  shape={np.array(sequence).shape}")
                seq += 1

            print(f"[DONE] '{sign}' — {seq} clips collected.")

        print("\nAll signs collected! Ready for Phase 3: model training.")

    except KeyboardInterrupt:
        print("\nCollection stopped early.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        hand_lmk.close()
        pose_lmk.close()
        face_lmk.close()

if __name__ == "__main__":
    main()
