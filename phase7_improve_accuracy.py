"""
Sign Language Recognition System
Phase 7: Improve Accuracy
- Data augmentation  (triples your dataset without new recordings)
- Transformer model  (better than LSTM for long sequences)
- Confusion matrix analyzer  (shows exactly which signs fail)
- Per-sign accuracy report
- Model comparison (LSTM vs Transformer)

Requirements:
    pip install tensorflow numpy scikit-learn matplotlib seaborn

Run:
    python phase7_improve_accuracy.py
"""

import os, time
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import (confusion_matrix, classification_report,
                                      ConfusionMatrixDisplay)
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.models    import Sequential
from tensorflow.keras.layers    import (LSTM, Dense, Dropout, BatchNormalization,
                                         MultiHeadAttention, LayerNormalization,
                                         GlobalAveragePooling1D, Input, Add)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils     import to_categorical

print(f"[INFO] TensorFlow {tf.__version__}  |  NumPy {np.__version__}")

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_DIR     = Path("data")
MODEL_DIR    = Path("model"); MODEL_DIR.mkdir(exist_ok=True)
NUM_FRAMES   = 30
LANDMARK_DIM = 1662
TEST_SIZE    = 0.10
VAL_SIZE     = 0.10
EPOCHS       = 120
BATCH_SIZE   = 32
SEED         = 42

# ── 1. Load dataset ────────────────────────────────────────────────────────────
print("\n[1/6] Loading data...")
X_raw, y_raw = [], []
signs = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
if not signs:
    print("ERROR: No data in data/. Run Phase 2 first!"); exit(1)

print(f"  Signs: {signs}")
for sign in signs:
    count = 0
    for seq_dir in sorted((DATA_DIR/sign).iterdir(), key=lambda p: int(p.name)):
        npy = seq_dir/"frames.npy"
        if npy.exists():
            seq = np.load(str(npy))
            if seq.shape == (NUM_FRAMES, LANDMARK_DIM):
                X_raw.append(seq); y_raw.append(sign); count += 1
    print(f"  {sign:15s}  {count} sequences")

X_raw = np.array(X_raw, dtype=np.float32)
print(f"\n  Raw dataset: {X_raw.shape}")

# ── 2. Data augmentation ───────────────────────────────────────────────────────
print("\n[2/6] Augmenting data...")

def augment_sequence(seq):
    """
    Apply 4 augmentations to one sequence.
    Returns list of augmented copies (each same shape as input).

    Techniques:
      - Gaussian noise      : simulates hand tremor / sensor noise
      - Time scaling        : speeds up or slows down the gesture
      - Spatial jitter      : small random offset to all x,y coords
      - Mirror flip         : flips left/right (swaps hands)
    """
    augmented = []

    # 1. Gaussian noise
    noisy = seq + np.random.normal(0, 0.005, seq.shape).astype(np.float32)
    augmented.append(noisy)

    # 2. Time scaling (stretch/compress then resample back to NUM_FRAMES)
    factor  = np.random.uniform(0.8, 1.2)
    new_len = max(2, int(NUM_FRAMES * factor))
    indices = np.linspace(0, NUM_FRAMES - 1, new_len)
    scaled  = np.array([seq[min(int(i), NUM_FRAMES-1)] for i in indices])
    # Resample back to NUM_FRAMES
    out_idx  = np.linspace(0, len(scaled)-1, NUM_FRAMES)
    resampled = np.array([scaled[min(int(i), len(scaled)-1)] for i in out_idx],
                          dtype=np.float32)
    augmented.append(resampled)

    # 3. Spatial jitter (shift x,y values slightly)
    jittered = seq.copy()
    jittered[:, ::3] += np.random.uniform(-0.02, 0.02)  # x coords
    jittered[:, 1::3]+= np.random.uniform(-0.02, 0.02)  # y coords
    jittered = np.clip(jittered, 0.0, 1.0).astype(np.float32)
    augmented.append(jittered)

    # 4. Random frame dropout (zero out 2-3 frames to simulate occlusion)
    dropped = seq.copy()
    drop_frames = np.random.choice(NUM_FRAMES, size=3, replace=False)
    dropped[drop_frames] = 0.0
    augmented.append(dropped.astype(np.float32))

    return augmented

X_aug, y_aug = list(X_raw), list(y_raw)
for seq, label in zip(X_raw, y_raw):
    for aug_seq in augment_sequence(seq):
        X_aug.append(aug_seq)
        y_aug.append(label)

X_aug = np.array(X_aug, dtype=np.float32)
print(f"  After augmentation: {X_aug.shape}  ({len(X_aug)//len(X_raw)}x original size)")

# ── 3. Encode labels ───────────────────────────────────────────────────────────
print("\n[3/6] Encoding labels...")
le     = LabelEncoder()
y_enc  = le.fit_transform(y_aug)
y_cat  = to_categorical(y_enc, num_classes=len(signs))
np.save(str(MODEL_DIR/"labels.npy"), le.classes_)
print(f"  Classes: {list(le.classes_)}")

# Split
X_tv, X_test, y_tv, y_test = train_test_split(
    X_aug, y_cat, test_size=TEST_SIZE, stratify=y_enc, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_tv, y_tv, test_size=VAL_SIZE/(1-TEST_SIZE), random_state=SEED)
print(f"  Train:{len(X_train)}  Val:{len(X_val)}  Test:{len(X_test)}")

# ── 4. Build models ────────────────────────────────────────────────────────────
print("\n[4/6] Building models...")

# ── 4a. Enhanced LSTM (baseline) ──────────────────────────────────────────────
def build_lstm():
    m = Sequential([
        LSTM(128, return_sequences=True,
             input_shape=(NUM_FRAMES, LANDMARK_DIM), activation="tanh"),
        BatchNormalization(), Dropout(0.3),
        LSTM(256, return_sequences=True, activation="tanh"),
        BatchNormalization(), Dropout(0.3),
        LSTM(128, return_sequences=False, activation="tanh"),
        BatchNormalization(), Dropout(0.3),
        Dense(128, activation="relu"), Dropout(0.3),
        Dense(64,  activation="relu"),
        Dense(len(signs), activation="softmax"),
    ], name="EnhancedLSTM")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])
    return m

# ── 4b. Transformer model (better sequence understanding) ─────────────────────
def transformer_encoder_block(x, num_heads, ff_dim, dropout_rate=0.1):
    """One Transformer encoder block: Multi-Head Attention + Feed Forward."""
    # Multi-head self-attention
    attn_out = MultiHeadAttention(num_heads=num_heads,
                                   key_dim=x.shape[-1]//num_heads)(x, x)
    attn_out = Dropout(dropout_rate)(attn_out)
    x        = LayerNormalization(epsilon=1e-6)(Add()([x, attn_out]))

    # Feed-forward
    ff = Dense(ff_dim, activation="relu")(x)
    ff = Dropout(dropout_rate)(ff)
    ff = Dense(x.shape[-1])(ff)
    x  = LayerNormalization(epsilon=1e-6)(Add()([x, ff]))
    return x

def build_transformer():
    inp = Input(shape=(NUM_FRAMES, LANDMARK_DIM))

    # Project down to manageable embedding size first (LANDMARK_DIM is large)
    x = Dense(128, activation="relu")(inp)    # (batch, 30, 128)
    x = Dropout(0.1)(x)

    # 3 stacked Transformer encoder blocks
    x = transformer_encoder_block(x, num_heads=4, ff_dim=256, dropout_rate=0.1)
    x = transformer_encoder_block(x, num_heads=4, ff_dim=256, dropout_rate=0.1)
    x = transformer_encoder_block(x, num_heads=4, ff_dim=256, dropout_rate=0.1)

    # Pool sequence → single vector
    x = GlobalAveragePooling1D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    x = Dense(64,  activation="relu")(x)
    out = Dense(len(signs), activation="softmax")(x)

    m = Model(inp, out, name="SignTransformer")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])
    return m

lstm_model        = build_lstm()
transformer_model = build_transformer()
print(f"  LSTM params:        {lstm_model.count_params():,}")
print(f"  Transformer params: {transformer_model.count_params():,}")

# ── 5. Train both models ───────────────────────────────────────────────────────
print("\n[5/6] Training...")

def train_model(model, name):
    print(f"\n── Training {name} ────────────────────────────────────")
    cb = [
        EarlyStopping(monitor="val_loss", patience=15,
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=7, min_lr=1e-6, verbose=0),
        ModelCheckpoint(str(MODEL_DIR/f"{name}_best.keras"),
                        monitor="val_accuracy", save_best_only=True, verbose=0),
    ]
    t0 = time.time()
    hist = model.fit(X_train, y_train,
                     validation_data=(X_val, y_val),
                     epochs=EPOCHS, batch_size=BATCH_SIZE,
                     callbacks=cb, verbose=1)
    elapsed = time.time() - t0
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test accuracy: {acc*100:.2f}%  |  time: {elapsed:.0f}s")
    return hist, acc

hist_lstm,        acc_lstm        = train_model(lstm_model,        "LSTM")
hist_transformer, acc_transformer = train_model(transformer_model, "Transformer")

# Save best model
best_model = transformer_model if acc_transformer >= acc_lstm else lstm_model
best_name  = "Transformer" if acc_transformer >= acc_lstm else "LSTM"
best_model.save(str(MODEL_DIR/"sign_language_model.keras"))
print(f"\n  Best model: {best_name} ({max(acc_lstm,acc_transformer)*100:.2f}%)")
print(f"  Saved → model/sign_language_model.keras")

# ── 6. Analysis & visualisation ────────────────────────────────────────────────
print("\n[6/6] Generating analysis report...")

y_pred_lstm = np.argmax(lstm_model.predict(X_test, verbose=0), axis=1)
y_pred_trf  = np.argmax(transformer_model.predict(X_test, verbose=0), axis=1)
y_true      = np.argmax(y_test, axis=1)
cm_lstm     = confusion_matrix(y_true, y_pred_lstm)
cm_trf      = confusion_matrix(y_true, y_pred_trf)

fig = plt.figure(figsize=(18, 14))
fig.suptitle("Phase 7 — Accuracy Improvement Report", fontsize=16, fontweight="bold")
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Training curves — LSTM
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(hist_lstm.history["accuracy"],     color="#7F77DD", label="train")
ax1.plot(hist_lstm.history["val_accuracy"], color="#7F77DD", linestyle="--", label="val")
ax1.set_title("LSTM — accuracy"); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(hist_lstm.history["loss"],     color="#D85A30", label="train")
ax2.plot(hist_lstm.history["val_loss"], color="#D85A30", linestyle="--", label="val")
ax2.set_title("LSTM — loss"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

# Training curves — Transformer
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(hist_transformer.history["accuracy"],     color="#1D9E75", label="train")
ax3.plot(hist_transformer.history["val_accuracy"], color="#1D9E75", linestyle="--", label="val")
ax3.set_title("Transformer — accuracy"); ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(hist_transformer.history["loss"],     color="#BA7517", label="train")
ax4.plot(hist_transformer.history["val_loss"], color="#BA7517", linestyle="--", label="val")
ax4.set_title("Transformer — loss"); ax4.legend(fontsize=8); ax4.grid(alpha=0.3)

# Model comparison bar
ax5 = fig.add_subplot(gs[0:2, 2])
bars = ax5.bar(["LSTM", "Transformer"],
               [acc_lstm*100, acc_transformer*100],
               color=["#7F77DD","#1D9E75"], width=0.4)
ax5.set_ylim(0, 105); ax5.set_ylabel("Test accuracy (%)")
ax5.set_title("Model comparison")
for bar, acc in zip(bars, [acc_lstm, acc_transformer]):
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
             f"{acc*100:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax5.axhline(y=90, color="gray", linestyle="--", alpha=0.5, label="90% target")
ax5.legend(fontsize=8); ax5.grid(alpha=0.2, axis="y")

# Confusion matrices
ax6 = fig.add_subplot(gs[2, 0:2])
sns.heatmap(cm_trf, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_, ax=ax6)
ax6.set_title(f"Transformer confusion matrix (test set)")
ax6.set_xlabel("Predicted"); ax6.set_ylabel("Actual")

# Per-sign accuracy bar
ax7 = fig.add_subplot(gs[2, 2])
per_sign_acc = cm_trf.diagonal() / cm_trf.sum(axis=1)
colors = ["#1D9E75" if a >= 0.9 else "#BA7517" if a >= 0.7 else "#D85A30"
          for a in per_sign_acc]
ax7.barh(le.classes_, per_sign_acc*100, color=colors)
ax7.set_xlim(0, 110); ax7.set_xlabel("Accuracy (%)")
ax7.set_title("Per-sign accuracy")
ax7.axvline(x=90, color="gray", linestyle="--", alpha=0.6)
for i, v in enumerate(per_sign_acc):
    ax7.text(v*100+1, i, f"{v*100:.0f}%", va="center", fontsize=9)
ax7.grid(alpha=0.2, axis="x")

plt.savefig(str(MODEL_DIR/"phase7_report.png"), dpi=130, bbox_inches="tight")
plt.show()

# ── Text report ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("PHASE 7 ACCURACY REPORT")
print("="*60)
print(f"  Dataset size   : {len(X_raw)} raw → {len(X_aug)} after augmentation")
print(f"  Augmentation   : 4x (noise, time-scale, jitter, dropout)")
print(f"  LSTM accuracy  : {acc_lstm*100:.2f}%")
print(f"  Transformer acc: {acc_transformer*100:.2f}%")
print(f"  Best model     : {best_name}")
print()
print("Per-sign breakdown (Transformer):")
report = classification_report(y_true, y_pred_trf,
                                target_names=le.classes_, digits=3)
print(report)

# Highlight weak signs
weak = [(le.classes_[i], per_sign_acc[i])
        for i in range(len(signs)) if per_sign_acc[i] < 0.85]
if weak:
    print("⚠  Signs below 85% accuracy — collect more data for these:")
    for sign, acc in sorted(weak, key=lambda x: x[1]):
        print(f"   {sign:15s}  {acc*100:.1f}%  → aim for 50+ clips in Phase 2")
else:
    print("✅  All signs above 85% — excellent dataset quality!")

print(f"\nReport saved → model/phase7_report.png")
print(f"Model  saved → model/sign_language_model.keras")
print("\nPhase 7 complete! Ready for Phase 8: GUI app / Phase 10: web deployment.")
