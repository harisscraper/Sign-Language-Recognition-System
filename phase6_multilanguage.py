"""
Sign Language Recognition System
Phase 6: Multi-Language Support (ASL, BSL, PSL, and more)
Compatible with mediapipe 0.10.30+ / TensorFlow 2.x
----------------------------------------------------------
How it works:
  - Each sign language has its OWN trained model + label set
  - You can train separate models per language using Phase 2 & 3
    (just set LANGUAGE = "BSL" etc. in those scripts first)
  - This app loads all available models and lets you switch
    between languages with L key at runtime

Folder structure expected:
  model/
    ASL/
      sign_language_model.keras
      labels.npy
    BSL/
      sign_language_model.keras
      labels.npy
    PSL/
      sign_language_model.keras
      labels.npy

  If only one language is trained (e.g. ASL), this script
  still works — it just shows that one language.

Controls:
    L          cycle through available languages
    TAB        toggle Mode A (sign→text) / Mode B (text→sign)
    SPACE      pause/resume (Mode A)
    C          clear sentence
    T          speak sentence
    M          microphone input (Mode B)
    ENTER      show sign for typed word (Mode B)
    Q          quit

Requirements:
    pip install tensorflow mediapipe opencv-python numpy pyttsx3
                SpeechRecognition pyaudio Pillow requests
"""

import os, sys, time, threading, urllib.request, io
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"

import cv2
import numpy as np
from pathlib import Path
from collections import deque

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    HandLandmarker,  HandLandmarkerOptions,  HandLandmarkerResult,
    PoseLandmarker,  PoseLandmarkerOptions,  PoseLandmarkerResult,
    FaceLandmarker,  FaceLandmarkerOptions,  FaceLandmarkerResult,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat
import tensorflow as tf

try:
    import pyttsx3;          TTS_OK = True
except ImportError:          TTS_OK = False

try:
    import speech_recognition as sr; STT_OK = True
except ImportError:                   STT_OK = False

try:
    from PIL import Image as PILImage; PIL_OK = True
except ImportError:                    PIL_OK = False

print(f"[INFO] TensorFlow {tf.__version__}  |  mediapipe {mp.__version__}")

# ── Config ─────────────────────────────────────────────────────────────────────
MODELS_DIR        = Path("models")
MODEL_BASE        = Path("model")
SIGNS_IMG_DIR     = Path("sign_images"); SIGNS_IMG_DIR.mkdir(exist_ok=True)
NUM_FRAMES        = 30
LANDMARK_DIM      = 1662
CONFIDENCE_THRESH = 0.85
COOLDOWN_SECS     = 1.5
WIN_W, WIN_H      = 1280, 720

# Supported languages — add more as you train them
SUPPORTED_LANGUAGES = ["ASL", "BSL", "PSL", "LSF", "DGS"]

# Language metadata for UI + guide cards
LANG_META = {
    "ASL": {"full": "American Sign Language",  "country": "USA / Canada",    "color": (0,200,255)},
    "BSL": {"full": "British Sign Language",   "country": "UK",              "color": (255,180,0)},
    "PSL": {"full": "Pakistan Sign Language",  "country": "Pakistan",        "color": (0,200,100)},
    "LSF": {"full": "Langue des Signes Fr.",   "country": "France",          "color": (200,100,255)},
    "DGS": {"full": "Deutsche Gebärdensprache","country": "Germany",         "color": (0,180,255)},
}

# ── Load all available language models ────────────────────────────────────────
def load_all_models():
    """
    Scans model/ for language subfolders. Falls back to model/ root
    (single-language setup from Phase 3) and labels it ASL by default.
    """
    loaded = {}

    # Try multi-language folder structure first
    for lang in SUPPORTED_LANGUAGES:
        mp = MODEL_BASE / lang / "sign_language_model.keras"
        lp = MODEL_BASE / lang / "labels.npy"
        if mp.exists() and lp.exists():
            print(f"[INFO] Loading {lang} model...")
            loaded[lang] = {
                "model":  tf.keras.models.load_model(str(mp)),
                "labels": np.load(str(lp), allow_pickle=True),
            }
            print(f"  {lang}: {list(loaded[lang]['labels'])}")

    # Fallback: root-level model from Phase 3 → treat as ASL
    if not loaded:
        mp = MODEL_BASE / "sign_language_model.keras"
        lp = MODEL_BASE / "labels.npy"
        if mp.exists() and lp.exists():
            print("[INFO] Found single-language model (Phase 3) — loading as ASL")
            loaded["ASL"] = {
                "model":  tf.keras.models.load_model(str(mp)),
                "labels": np.load(str(lp), allow_pickle=True),
            }
            print(f"  ASL: {list(loaded['ASL']['labels'])}")
        else:
            print("ERROR: No trained model found.")
            print("Run phase3_train_model.py first, or place models in model/ASL/ etc.")
            sys.exit(1)

    print(f"[INFO] Languages available: {list(loaded.keys())}")
    return loaded

all_models = load_all_models()
lang_list  = list(all_models.keys())
lang_idx   = 0

def current_lang():  return lang_list[lang_idx]
def current_model(): return all_models[current_lang()]["model"]
def current_labels():return all_models[current_lang()]["labels"]

# ── MediaPipe setup ────────────────────────────────────────────────────────────
latest = {"hand": None, "pose": None, "face": None}
def on_hand(r,i,t): latest["hand"] = r
def on_pose(r,i,t): latest["pose"] = r
def on_face(r,i,t): latest["face"] = r
RunMode = mp_vision.RunningMode

hand_lmk = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR/"hand_landmarker.task")),
    running_mode=RunMode.LIVE_STREAM, num_hands=2,
    min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5, result_callback=on_hand))
pose_lmk = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR/"pose_landmarker_lite.task")),
    running_mode=RunMode.LIVE_STREAM,
    min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5, result_callback=on_pose))
face_lmk = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODELS_DIR/"face_landmarker.task")),
    running_mode=RunMode.LIVE_STREAM, num_faces=1,
    min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5, result_callback=on_face))

# ── Landmark extractor ─────────────────────────────────────────────────────────
def extract_landmarks():
    pr = latest["pose"]
    pose = (np.array([[lm.x,lm.y,lm.z,
                        lm.visibility if hasattr(lm,"visibility") else 0.0]
                       for lm in pr.pose_landmarks[0]]).flatten()
            if pr and pr.pose_landmarks else np.zeros(33*4))
    fr = latest["face"]
    face = (np.array([[lm.x,lm.y,lm.z]
                       for lm in fr.face_landmarks[0]]).flatten()
            if fr and fr.face_landmarks else np.zeros(478*3))
    lh = rh = np.zeros(21*3)
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for i,hlms in enumerate(hr.hand_landmarks):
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
    h,w = frame.shape[:2]
    def pt(lm): return int(lm.x*w),int(lm.y*h)
    hr = latest["hand"]
    if hr and hr.hand_landmarks:
        for hlms in hr.hand_landmarks:
            for a,b in HAND_CONN:
                cv2.line(frame,pt(hlms[a]),pt(hlms[b]),(0,200,255),2)
            for lm in hlms:
                cv2.circle(frame,pt(lm),4,(0,255,170),-1)
    pr = latest["pose"]
    if pr and pr.pose_landmarks:
        lms = pr.pose_landmarks[0]
        for a,b in POSE_CONN:
            if a<len(lms) and b<len(lms):
                cv2.line(frame,pt(lms[a]),pt(lms[b]),(255,200,50),1)
        for lm in lms:
            cv2.circle(frame,pt(lm),3,(255,165,0),-1)

# ── TTS ────────────────────────────────────────────────────────────────────────
def speak(text):
    if not TTS_OK or not text: return
    def _go():
        try:
            e=pyttsx3.init(); e.setProperty("rate",150); e.say(text); e.runAndWait()
        except: pass
    threading.Thread(target=_go,daemon=True).start()

# ── STT ────────────────────────────────────────────────────────────────────────
stt_result = {"text":"","status":"idle"}
def listen_once():
    if not STT_OK: stt_result.update({"status":"error","text":"Not installed"}); return
    stt_result["status"] = "listening"
    rec = sr.Recognizer()
    try:
        with sr.Microphone() as src:
            rec.adjust_for_ambient_noise(src,duration=0.5)
            audio = rec.listen(src,timeout=5,phrase_time_limit=5)
        stt_result.update({"text":rec.recognize_google(audio).lower(),"status":"done"})
    except:
        stt_result.update({"text":"","status":"error"})

# ── Sign reference card ────────────────────────────────────────────────────────
def make_guide_card(word, lang, h, w):
    card = np.zeros((h,w,3),dtype=np.uint8); card[:]=(25,25,35)
    meta  = LANG_META.get(lang,{"full":lang,"country":"","color":(0,200,255)})
    color = meta["color"]

    # Language badge
    cv2.rectangle(card,(0,0),(w,55),tuple(int(c*0.3) for c in color),-1)
    cv2.putText(card,f"{meta['full']}  ({lang})",(20,35),
                cv2.FONT_HERSHEY_SIMPLEX,0.85,color,2)
    cv2.putText(card,meta["country"],(w-200,35),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(180,180,180),1)

    # Word
    cv2.putText(card,word.upper(),(w//2-len(word)*26,130),
                cv2.FONT_HERSHEY_SIMPLEX,2.5,color,4)
    cv2.line(card,(60,155),(w-60,155),(80,80,80),1)

    # Per-language tips
    TIPS = {
        "ASL":{
            "hello":   ["Flat hand at forehead","Sweep outward like a salute"],
            "yes":     ["Make a fist","Nod fist up and down"],
            "no":      ["Extend index + middle finger","Tap them to thumb twice"],
            "thanks":  ["Flat hand at chin","Move forward and down"],
            "iloveyou":["Extend thumb, index, pinky","Hold out toward person"],
        },
        "BSL":{
            "hello":   ["Two-finger salute at temple","Move hand outward"],
            "yes":     ["Fist, nod wrist up/down","BSL same as ASL"],
            "no":      ["Index finger wagging side to side"],
            "thanks":  ["Flat fingers at chin, move forward"],
            "please":  ["Rub flat hand in circle on chest"],
        },
        "PSL":{
            "hello":   ["Wave open hand left to right"],
            "yes":     ["Thumb up, move slightly forward"],
            "no":      ["Index finger, wave side to side"],
            "thanks":  ["Touch chin, move hand forward"],
            "please":  ["Flat hand circles on chest"],
        },
    }
    tips = (TIPS.get(lang,{}).get(word.lower()) or
            [f"Refer to a {lang} dictionary for this sign",
             "Try: handspeak.com  |  aslpro.com  |  signbsl.com"])
    cv2.putText(card,"How to sign:",(60,195),cv2.FONT_HERSHEY_SIMPLEX,0.65,(200,200,200),1)
    for i,tip in enumerate(tips):
        cv2.putText(card,f"  {i+1}. {tip}",(60,230+i*36),
                    cv2.FONT_HERSHEY_SIMPLEX,0.62,(240,240,240),1)

    # Fingerspelling
    cv2.putText(card,"Fingerspell:",(60,h-80),cv2.FONT_HERSHEY_SIMPLEX,0.6,(160,160,160),1)
    x=210
    for ch in word.upper():
        cv2.rectangle(card,(x-2,h-102),(x+30,h-72),tuple(int(c*0.4) for c in color),-1)
        cv2.putText(card,ch,(x+4,h-76),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)
        x+=40

    cv2.putText(card,"handspeak.com  |  signbsl.com  |  spreadthesign.com",
                (60,h-18),cv2.FONT_HERSHEY_SIMPLEX,0.42,(100,100,100),1)
    return card

# ── Confidence bars ────────────────────────────────────────────────────────────
def draw_confidence_bars(frame, probs, labels, lang_color):
    x,y,bw,bh,gap = 20,85,150,16,5
    for i,(p,lbl) in enumerate(zip(probs,labels)):
        by = y+i*(bh+gap)
        color = lang_color if i==np.argmax(probs) else (70,70,70)
        cv2.rectangle(frame,(x,by),(x+bw,by+bh),(35,35,35),-1)
        cv2.rectangle(frame,(x,by),(x+int(p*bw),by+bh),color,-1)
        cv2.putText(frame,f"{lbl}:{p*100:.0f}%",
                    (x+bw+6,by+12),cv2.FONT_HERSHEY_SIMPLEX,0.44,(200,200,200),1)

# ── Language selector bar ──────────────────────────────────────────────────────
def draw_lang_bar(frame, active_lang, available_langs):
    h,w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar,(0,h-42),(w,h),(0,0,0),-1)
    cv2.addWeighted(bar,0.7,frame,0.3,0,frame)

    x = 12
    for lang in available_langs:
        meta  = LANG_META.get(lang,{"color":(160,160,160)})
        color = meta["color"] if lang==active_lang else (80,80,80)
        tw    = len(lang)*11+16
        if lang == active_lang:
            cv2.rectangle(frame,(x-4,h-38),(x+tw,h-10),
                          tuple(int(c*0.25) for c in color),-1)
        cv2.putText(frame,lang,(x,h-16),cv2.FONT_HERSHEY_SIMPLEX,0.65,color,2)
        x += tw+20

    cv2.putText(frame,"L=cycle language  TAB=switch mode  Q=quit",
                (w-370,h-14),cv2.FONT_HERSHEY_SIMPLEX,0.42,(120,120,120),1)

# ── Mode A HUD ─────────────────────────────────────────────────────────────────
def draw_mode_a_hud(frame, pred, conf, sentence, fps, buf_pct, paused, lang):
    fh,fw = frame.shape[:2]
    meta  = LANG_META.get(lang,{"color":(0,200,255),"full":lang})
    color = meta["color"]

    bar=frame.copy(); cv2.rectangle(bar,(0,0),(fw,65),(0,0,0),-1)
    cv2.addWeighted(bar,0.6,frame,0.4,0,frame)

    cv2.putText(frame,f"FPS:{fps:.0f}",(12,30),cv2.FONT_HERSHEY_SIMPLEX,0.65,(160,160,160),1)
    cv2.putText(frame,f"Buf:{buf_pct:.0f}%",(12,52),cv2.FONT_HERSHEY_SIMPLEX,0.6,
                (0,220,255) if buf_pct>=100 else (180,180,0),1)

    header = f"MODE A — {meta['full']}  {'[PAUSED]' if paused else ''}"
    cv2.putText(frame,header,(fw//2-280,36),cv2.FONT_HERSHEY_SIMPLEX,0.75,color,2)

    if pred:
        c = color if conf>=CONFIDENCE_THRESH else (100,100,220)
        cv2.putText(frame,f"{pred.upper()}  {conf*100:.0f}%",
                    (fw-310,40),cv2.FONT_HERSHEY_SIMPLEX,1.0,c,2)

    sent_bar=frame.copy()
    cv2.rectangle(sent_bar,(0,fh-80),(fw,fh-42),(0,0,0),-1)
    cv2.addWeighted(sent_bar,0.65,frame,0.35,0,frame)
    cv2.putText(frame,"Sentence:",(12,fh-58),cv2.FONT_HERSHEY_SIMPLEX,0.52,(140,140,140),1)
    cv2.putText(frame," ".join(sentence) if sentence else "...",(12,fh-46),
                cv2.FONT_HERSHEY_SIMPLEX,0.85,(255,255,255),2)

# ── Mode B UI ──────────────────────────────────────────────────────────────────
def draw_mode_b(canvas, typed, sign_word, lang, stt_status):
    h,w = canvas.shape[:2]
    canvas[:]=(20,20,28)
    meta  = LANG_META.get(lang,{"color":(0,200,255),"full":lang})
    color = meta["color"]

    cv2.rectangle(canvas,(0,0),(w,58),tuple(int(c*0.2) for c in color),-1)
    cv2.putText(canvas,f"MODE B — {meta['full']}  ({lang})  Text/Speech → Sign",
                (16,36),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)
    cv2.putText(canvas,"TAB=Mode A   L=language   Q=quit",
                (w-330,36),cv2.FONT_HERSHEY_SIMPLEX,0.5,(120,120,120),1)

    # Input box
    cv2.rectangle(canvas,(20,75),(w-20,120),(45,45,55),-1)
    cv2.rectangle(canvas,(20,75),(w-20,120),(80,80,100),1)
    cv2.putText(canvas,"Type a word + ENTER  or  press M to speak:",
                (30,97),cv2.FONT_HERSHEY_SIMPLEX,0.58,(150,150,150),1)
    cv2.putText(canvas,typed+"|",(30,115),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)

    mic_labels = {"idle":"M = mic input","listening":"Listening...  (speak now)",
                  "done":f'Heard: "{stt_result["text"]}"',"error":"Mic error / timeout"}
    mic_colors = {"idle":(130,130,130),"listening":(0,200,255),
                  "done":(0,255,100),  "error":(80,80,255)}
    cv2.putText(canvas,mic_labels.get(stt_status,""),
                (30,148),cv2.FONT_HERSHEY_SIMPLEX,0.58,mic_colors.get(stt_status,(130,130,130)),1)

    if sign_word:
        panel = make_guide_card(sign_word,lang,h-185,w-40)
        canvas[185:185+panel.shape[0],20:20+panel.shape[1]] = panel
    else:
        cv2.putText(canvas,"Enter a word above to see the sign",
                    (w//2-220,h//2),cv2.FONT_HERSHEY_SIMPLEX,0.8,(60,60,60),1)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    global lang_idx

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,WIN_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,WIN_H)
    if not cap.isOpened():
        print("ERROR: Camera not found."); return

    mode         = "A"
    buffer       = deque(maxlen=NUM_FRAMES)
    sentence     = []
    last_word    = ""; last_word_time = 0
    prediction   = ""; confidence = 0.0
    paused       = False
    typed_text   = ""
    sign_word    = ""
    prev_time    = time.time()
    ts_ms        = 0
    probs_cache  = np.zeros(len(current_labels()))

    print("Phase 6 running.")
    print(f"Languages loaded: {lang_list}")
    print("L = cycle language   TAB = switch mode   Q = quit\n")

    try:
        while True:
            ret,frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame,1)
            rgb   = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            ts_ms += 1
            mp_img = Image(image_format=ImageFormat.SRGB,data=rgb)
            hand_lmk.detect_async(mp_img,ts_ms)
            pose_lmk.detect_async(mp_img,ts_ms)
            face_lmk.detect_async(mp_img,ts_ms)

            now=time.time(); fps=1.0/(now-prev_time+1e-9); prev_time=now
            lang  = current_lang()
            meta  = LANG_META.get(lang,{"color":(0,200,255)})
            lcolor= meta["color"]

            # ── Mode A ────────────────────────────────────────────────────────
            if mode == "A":
                if not paused:
                    lm = extract_landmarks()
                    buffer.append(lm)
                    if len(buffer)==NUM_FRAMES:
                        seq = np.expand_dims(np.array(buffer),0)
                        probs_cache = current_model().predict(seq,verbose=0)[0]
                        labs = current_labels()
                        idx  = int(np.argmax(probs_cache))
                        prediction  = labs[idx]
                        confidence  = float(probs_cache[idx])
                        if (confidence>=CONFIDENCE_THRESH and
                                (prediction!=last_word or
                                 now-last_word_time>COOLDOWN_SECS*3)):
                            if now-last_word_time>COOLDOWN_SECS:
                                sentence.append(prediction)
                                speak(prediction)
                                last_word=prediction; last_word_time=now
                                print(f"  [{lang}] {prediction} ({confidence*100:.0f}%) → {' '.join(sentence)}")

                draw_skeleton(frame)
                labs = current_labels()
                if len(probs_cache)!=len(labs):
                    probs_cache = np.zeros(len(labs))
                draw_confidence_bars(frame,probs_cache,labs,lcolor)
                draw_mode_a_hud(frame,prediction,confidence,sentence,
                                fps,(len(buffer)/NUM_FRAMES)*100,paused,lang)
                draw_lang_bar(frame,lang,lang_list)
                canvas = frame

            # ── Mode B ────────────────────────────────────────────────────────
            else:
                canvas = np.zeros((WIN_H,WIN_W,3),dtype=np.uint8)
                draw_mode_b(canvas,typed_text,sign_word,lang,stt_result["status"])
                draw_lang_bar(canvas,lang,lang_list)
                if stt_result["status"]=="done" and stt_result["text"]:
                    word=stt_result["text"].strip().split()[0]
                    sign_word=word; typed_text=word
                    stt_result["status"]="idle"
                    speak(word)

            cv2.imshow("Sign Language System — Phase 6",canvas)
            key = cv2.waitKey(1) & 0xFF

            if   key==ord('q'): break
            elif key==9:  # TAB
                mode = "B" if mode=="A" else "A"
                print(f"  Mode → {mode}")
            elif key==ord('l'):
                lang_idx = (lang_idx+1)%len(lang_list)
                probs_cache = np.zeros(len(current_labels()))
                prediction=""; confidence=0.0
                buffer.clear(); sentence.clear()
                print(f"  Language → {current_lang()}")
            elif mode=="A":
                if key==ord(' '): paused=not paused
                elif key==ord('c'): sentence.clear()
                elif key==ord('t'):
                    txt=" ".join(sentence)
                    if txt: speak(txt); print(f"  Speaking: {txt}")
            elif mode=="B":
                if key==13:
                    w2=typed_text.strip().split()
                    if w2: sign_word=w2[0].lower(); speak(sign_word)
                elif key==8:   typed_text=typed_text[:-1]
                elif key==ord('m'):
                    if stt_result["status"]!="listening":
                        stt_result.update({"status":"idle","text":""})
                        threading.Thread(target=listen_once,daemon=True).start()
                elif 32<=key<=126: typed_text+=chr(key)

    finally:
        cap.release(); cv2.destroyAllWindows()
        hand_lmk.close(); pose_lmk.close(); face_lmk.close()
        print("\nPhase 6 complete — your full multi-language sign language system is ready!")

if __name__=="__main__":
    main()
