# Sign Language Recognition System

A real-time sign language recognition system built with Python, MediaPipe, and TensorFlow. Recognises hand gestures via webcam, translates them to text and speech, and supports bidirectional communication across multiple sign languages (ASL, BSL, PSL, and more).

---

## Features

- **Real-time gesture recognition** using webcam
- **Text-to-speech output** — recognised signs are spoken aloud
- **Speech/text to sign** — type or speak a word and see how to sign it
- **Bidirectional communication** — sign ↔ text ↔ speech
- **Multi-language support** — ASL, BSL, PSL, LSF, DGS
- **Transformer-based model** — higher accuracy than standard LSTM
- **Data augmentation** — 5× dataset expansion without extra recordings
- **Per-sign accuracy analysis** — confusion matrix and improvement tips

---

## Project Structure

```
sign-language-system/
│
├── phase1_landmark_detection.py   # Webcam + MediaPipe skeleton overlay
├── phase2_data_collection.py      # Record gesture clips for training
├── phase3_train_model.py          # Train LSTM classifier
├── phase4_realtime_recognition.py # Live sign → text + speech
├── phase5_bidirectional.py        # Text/speech → sign (Mode B added)
├── phase6_multilanguage.py        # Multi-language model switcher
├── phase7_improve_accuracy.py     # Augmentation + Transformer + analysis
├── setup_language_models.py       # Organise models into language folders
│
├── requirements.txt               # All Python dependencies
├── README.md                      # This file
│
├── models/                        # MediaPipe .task model files (auto-downloaded)
│   ├── hand_landmarker.task
│   ├── pose_landmarker_lite.task
│   └── face_landmarker.task
│
├── data/                          # Collected gesture data (created by Phase 2)
│   ├── hello/   0/frames.npy  1/frames.npy  ...
│   ├── yes/     0/frames.npy  ...
│   └── ...
│
├── model/                         # Trained models (created by Phase 3/7)
│   ├── sign_language_model.keras
│   ├── labels.npy
│   ├── phase7_report.png
│   ├── ASL/   sign_language_model.keras   labels.npy
│   ├── BSL/   sign_language_model.keras   labels.npy
│   └── PSL/   sign_language_model.keras   labels.npy
│
└── sign_images/                   # Cached sign reference images (auto-fetched)
```

---

## Installation

### 1. Clone or download the project

```bash
git clone https://github.com/yourusername/sign-language-system.git
cd sign-language-system
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **PyAudio on Windows** (required for microphone input):
> ```bash
> pip install pipwin
> pipwin install pyaudio
> ```

> **PyAudio on macOS:**
> ```bash
> brew install portaudio
> pip install pyaudio
> ```

---

## Quick Start

Run each phase in order. Each builds on the previous one.

### Phase 1 — Test your webcam and landmarks
```bash
python phase1_landmark_detection.py
```
Opens your webcam with skeleton overlay. Press **Q** to quit.  
On first run, downloads 3 MediaPipe model files (~15 MB) into `models/`.

---

### Phase 2 — Collect gesture data
```bash
python phase2_data_collection.py
```
Records 30 video clips per sign. Default signs: `hello, yes, no, thanks, iloveyou`.

**To add your own signs**, edit this line in `phase2_data_collection.py`:
```python
SIGNS = ["hello", "yes", "no", "thanks", "iloveyou"]
```

**Controls during recording:**

| Key | Action |
|-----|--------|
| `SPACE` | Start recording a clip |
| `S` | Skip current sign |
| `Q` | Quit |

---

### Phase 3 — Train the model
```bash
python phase3_train_model.py
```
Trains a 3-layer LSTM on your collected data. Saves:
- `model/sign_language_model.keras`
- `model/labels.npy`
- `model/training_results.png`

Expected accuracy: **90–98%** with clean data and 30 clips per sign.

---

### Phase 4 — Real-time recognition
```bash
python phase4_realtime_recognition.py
```
Shows live predictions with confidence bars and builds a sentence.

| Key | Action |
|-----|--------|
| `C` | Clear sentence |
| `T` | Speak full sentence |
| `Q` | Quit |

---

### Phase 5 — Bidirectional communication
```bash
python phase5_bidirectional.py
```
Two modes in one window:

| Mode | Direction | How |
|------|-----------|-----|
| **Mode A** | Sign → Text/Speech | Show signs to camera |
| **Mode B** | Text/Speech → Sign | Type a word or press M to speak |

| Key | Action |
|-----|--------|
| `TAB` | Switch between Mode A and Mode B |
| `SPACE` | Pause/resume (Mode A) |
| `C` | Clear sentence (Mode A) |
| `T` | Speak sentence (Mode A) |
| `ENTER` | Show sign guide (Mode B) |
| `M` | Microphone input (Mode B) |
| `Q` | Quit |

---

### Phase 6 — Multi-language support
```bash
# Step 1: organise existing model into language folders
python setup_language_models.py

# Step 2: run the multi-language app
python phase6_multilanguage.py
```

Press **L** to cycle through available languages at runtime.

**Adding a new language (e.g. BSL):**
1. Edit `SIGNS` in `phase2_data_collection.py` with BSL vocabulary
2. Collect data: `python phase2_data_collection.py`
3. Train: `python phase3_train_model.py`
4. Copy outputs:
   ```
   model/sign_language_model.keras  →  model/BSL/sign_language_model.keras
   model/labels.npy                 →  model/BSL/labels.npy
   ```
5. Re-run Phase 6 — BSL appears automatically

---

### Phase 7 — Improve accuracy
```bash
python phase7_improve_accuracy.py
```
Runs data augmentation (5× dataset expansion) and trains both LSTM and Transformer models. Saves the better one automatically.

**Augmentation techniques applied:**

| Technique | What it simulates |
|-----------|-------------------|
| Gaussian noise | Natural hand tremor |
| Time scaling | Fast vs slow signers |
| Spatial jitter | Different hand positions |
| Frame dropout | Partial hand occlusion |

Generates `model/phase7_report.png` with full analysis including confusion matrix and per-sign accuracy. Any sign below 85% is flagged with a fix recommendation.

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | 3.10 | 3.11 |
| RAM | 4 GB | 8 GB |
| Webcam | 720p | 1080p |
| GPU | Not required | CUDA GPU for faster training |
| OS | Windows 10 / macOS 12 / Ubuntu 20.04 | Windows 11 |

---

## Landmark Vector Structure

Every frame is converted to a **1662-dimensional feature vector**:

| Component | Points | Values each | Total |
|-----------|--------|-------------|-------|
| Body pose | 33 | x, y, z, visibility | 132 |
| Face mesh | 478 | x, y, z | 1434 |
| Left hand | 21 | x, y, z | 63 |
| Right hand | 21 | x, y, z | 63 |
| **Total** | | | **1662** |

Each gesture clip = **30 frames × 1662 values = shape (30, 1662)**.

---

## Model Architecture

### LSTM (Phase 3)
```
Input (30, 1662)
  → LSTM 128  + BatchNorm + Dropout 0.3
  → LSTM 256  + BatchNorm + Dropout 0.3
  → LSTM 128  + BatchNorm + Dropout 0.3
  → Dense 128 → Dense 64 → Softmax (N signs)
```

### Transformer (Phase 7)
```
Input (30, 1662)
  → Dense 128  (projection)
  → TransformerBlock × 3  (MultiHeadAttention + LayerNorm + FFN)
  → GlobalAveragePooling1D
  → Dense 128 → Dense 64 → Softmax (N signs)
```

---

## Troubleshooting

**`AttributeError: module 'mediapipe' has no attribute 'solutions'`**  
Your mediapipe version does not support the old API. The scripts use the Tasks API automatically. Ensure you are on mediapipe >= 0.10.30.

**Camera not opening**  
Change `VideoCapture(0)` to `VideoCapture(1)` in the script.

**Low FPS**  
Reduce model complexity: in Phase 1, change `model_complexity=1` to `model_complexity=0`.

**pyaudio install fails on Windows**  
```bash
pip install pipwin
pipwin install pyaudio
```

**Low accuracy (below 80%)**  
- Collect more clips: set `NUM_SEQUENCES = 50` in Phase 2
- Ensure good lighting and clear hand visibility
- Run Phase 7 for data augmentation and Transformer model

**oneDNN log messages**  
These are information messages, not errors. They are suppressed automatically by the scripts. To suppress manually:
```bash
set TF_ENABLE_ONEDNN_OPTS=0   # Windows
```

---

## References

- [MediaPipe](https://developers.google.com/mediapipe) — landmark detection
- [TensorFlow](https://www.tensorflow.org) — model training
- [OpenCV](https://opencv.org) — video capture
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer architecture
- [ASL Dictionary](https://www.lifeprint.com) — sign reference
- [HandSpeak](https://www.handspeak.com) — sign reference

---

## Acknowledgements

Built as a university project demonstrating the application of computer vision and deep learning for accessibility technology. The system is designed to assist communication between deaf/hard-of-hearing individuals and the hearing community.

---

## License

MIT License — free to use, modify, and distribute with attribution.
