"""
Sign Language Recognition System
Phase 3: Train LSTM Model
Compatible with mediapipe 0.10.30+ / TensorFlow 2.x
-----------------------------------------------------
What this does:
  - Loads all the .npy sequences collected in Phase 2
  - Builds an LSTM neural network (sequence classifier)
  - Trains it on your gesture data
  - Saves the trained model as  model/sign_language_model.keras
  - Saves label map  as         model/labels.npy
  - Plots training accuracy/loss curves

Requirements:
    pip install tensorflow numpy scikit-learn matplotlib

Run:
    python phase3_train_model.py
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"   # suppress TF info logs

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import confusion_matrix, ConfusionMatrixDisplay
import tensorflow as tf
from tensorflow.keras.models     import Sequential
from tensorflow.keras.layers     import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks  import (EarlyStopping, ReduceLROnPlateau,
                                          ModelCheckpoint)
from tensorflow.keras.utils      import to_categorical

print(f"[INFO] TensorFlow {tf.__version__}")

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR      = Path("data")
MODEL_DIR     = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

NUM_FRAMES    = 30          # must match Phase 2
LANDMARK_DIM  = 1662        # must match Phase 2 extract_landmarks() output
TEST_SIZE     = 0.10        # 10 % held out for final evaluation
VAL_SIZE      = 0.10        # 10 % of training used for validation
EPOCHS        = 100
BATCH_SIZE    = 32
SEED          = 42

# ── 1. Load dataset ───────────────────────────────────────────────────────────
print("\n[1/5] Loading data...")
X, y = [], []
signs = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])

if not signs:
    print("ERROR: No data found in 'data/' folder.")
    print("Run phase2_data_collection.py first!")
    exit(1)

print(f"  Signs found: {signs}")

for sign in signs:
    sign_dir = DATA_DIR / sign
    loaded   = 0
    for seq_dir in sorted(sign_dir.iterdir(), key=lambda p: int(p.name)):
        npy_path = seq_dir / "frames.npy"
        if npy_path.exists():
            seq = np.load(str(npy_path))           # shape (30, 1662)
            if seq.shape == (NUM_FRAMES, LANDMARK_DIM):
                X.append(seq)
                y.append(sign)
                loaded += 1
            else:
                print(f"  [SKIP] {npy_path}  unexpected shape {seq.shape}")
    print(f"  {sign:15s} — {loaded} sequences loaded")

X = np.array(X, dtype=np.float32)   # (N, 30, 1662)
print(f"\n  Total dataset: {X.shape}  —  {len(signs)} classes")

# ── 2. Encode labels ──────────────────────────────────────────────────────────
print("\n[2/5] Encoding labels...")
le      = LabelEncoder()
y_enc   = le.fit_transform(y)                       # integers
y_cat   = to_categorical(y_enc, num_classes=len(signs))  # one-hot
np.save(str(MODEL_DIR / "labels.npy"), le.classes_)
print(f"  Label map saved → model/labels.npy")
print(f"  Classes: {list(le.classes_)}")

# ── 3. Split ──────────────────────────────────────────────────────────────────
print("\n[3/5] Splitting data...")
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y_cat, test_size=TEST_SIZE, stratify=y_enc, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=VAL_SIZE / (1 - TEST_SIZE),
    random_state=SEED)
print(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

# ── 4. Build LSTM model ───────────────────────────────────────────────────────
print("\n[4/5] Building model...")

model = Sequential([
    # Layer 1 — first LSTM extracts short-term temporal patterns
    LSTM(128, return_sequences=True,
         input_shape=(NUM_FRAMES, LANDMARK_DIM),
         activation="tanh"),
    BatchNormalization(),
    Dropout(0.3),

    # Layer 2 — second LSTM captures longer motion arcs
    LSTM(256, return_sequences=True, activation="tanh"),
    BatchNormalization(),
    Dropout(0.3),

    # Layer 3 — final LSTM collapses sequence → single feature vector
    LSTM(128, return_sequences=False, activation="tanh"),
    BatchNormalization(),
    Dropout(0.3),

    # Dense head
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(64,  activation="relu"),
    Dense(len(signs), activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── 5. Train ──────────────────────────────────────────────────────────────────
print("\n[5/5] Training...")

callbacks = [
    EarlyStopping(monitor="val_loss", patience=15,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                      patience=7, min_lr=1e-6, verbose=1),
    ModelCheckpoint(str(MODEL_DIR / "sign_language_model.keras"),
                    monitor="val_accuracy", save_best_only=True, verbose=1),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)

# ── Evaluate on test set ──────────────────────────────────────────────────────
print("\n── Test Set Evaluation ──────────────────────────────────────────────")
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"  Test accuracy : {acc * 100:.2f}%")
print(f"  Test loss     : {loss:.4f}")

# ── Confusion matrix ──────────────────────────────────────────────────────────
y_pred  = np.argmax(model.predict(X_test, verbose=0), axis=1)
y_true  = np.argmax(y_test, axis=1)
cm      = confusion_matrix(y_true, y_pred)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Phase 3 — Training Results", fontsize=14)

# Training curves
ax = axes[0]
ax.plot(history.history["accuracy"],     label="Train acc",  color="#1f77b4")
ax.plot(history.history["val_accuracy"], label="Val acc",    color="#ff7f0e")
ax.plot(history.history["loss"],         label="Train loss", color="#1f77b4", linestyle="--")
ax.plot(history.history["val_loss"],     label="Val loss",   color="#ff7f0e", linestyle="--")
ax.set_title("Accuracy & Loss")
ax.set_xlabel("Epoch")
ax.legend()
ax.grid(alpha=0.3)

# Confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title("Confusion Matrix (test set)")
plt.tight_layout()
plt.savefig(str(MODEL_DIR / "training_results.png"), dpi=120)
plt.show()
print(f"\n  Plot saved → model/training_results.png")
print(f"  Model saved → model/sign_language_model.keras")
print(f"  Labels saved → model/labels.npy")
print("\nPhase 3 complete! Ready for Phase 4: real-time recognition.")