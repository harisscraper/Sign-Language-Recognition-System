"""
Setup: Organize models into multi-language folder structure
-----------------------------------------------------------
Run this ONCE after Phase 3 to prepare for Phase 6.
It copies your existing model into model/ASL/ and creates
template folders for BSL, PSL etc.

Run:
    python setup_language_models.py
"""

import shutil
from pathlib import Path

MODEL_BASE = Path("model")
src_model  = MODEL_BASE / "sign_language_model.keras"
src_labels = MODEL_BASE / "labels.npy"

if not src_model.exists():
    print("ERROR: model/sign_language_model.keras not found.")
    print("Run phase3_train_model.py first!")
    exit(1)

# Copy existing model into ASL subfolder
asl_dir = MODEL_BASE / "ASL"
asl_dir.mkdir(exist_ok=True)
shutil.copy(src_model,  asl_dir / "sign_language_model.keras")
shutil.copy(src_labels, asl_dir / "labels.npy")
print(f"[OK] Copied existing model → model/ASL/")

# Create empty placeholder folders for other languages
for lang in ["BSL", "PSL", "LSF", "DGS"]:
    d = MODEL_BASE / lang
    d.mkdir(exist_ok=True)
    readme = d / "README.txt"
    readme.write_text(
        f"To train a {lang} model:\n"
        f"1. Edit SIGNS in phase2_data_collection.py for {lang} vocabulary\n"
        f"2. Collect data: python phase2_data_collection.py\n"
        f"3. Train:        python phase3_train_model.py\n"
        f"4. Copy the output files here:\n"
        f"     model/sign_language_model.keras  →  model/{lang}/sign_language_model.keras\n"
        f"     model/labels.npy                 →  model/{lang}/labels.npy\n"
    )
    print(f"[OK] Created placeholder folder → model/{lang}/  (see README.txt inside)")

print("\nFolder structure is ready:")
print("  model/")
print("    ASL/  sign_language_model.keras  labels.npy  ← your trained model")
print("    BSL/  README.txt                             ← train & copy when ready")
print("    PSL/  README.txt")
print("    LSF/  README.txt")
print("    DGS/  README.txt")
print("\nNow run:  python phase6_multilanguage.py")
