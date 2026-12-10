import os
import sys

# Ensure UTF-8 output encoding on Windows consoles to prevent charmap errors with emojis
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Reliable path resolution relative to project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

# Check for DeepFace dependency
try:
    from deepface import DeepFace
except ImportError as e:
    print(f"[ERROR] Failed to import DeepFace or its backend: {e}")
    print("Please make sure dependencies are installed: pip install -r requirements.txt")
    sys.exit(1)

print(f"Scanning dataset at: {DATASET_PATH}")

if not os.path.exists(DATASET_PATH):
    print(f"[ERROR] Dataset folder does not exist at '{DATASET_PATH}'.")
    print("Please enroll at least one student first using: python add.py")
    sys.exit(1)

all_images = []
for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            all_images.append(os.path.join(root, file))

if not all_images:
    print(f"[ERROR] No face images found in '{DATASET_PATH}'.")
    print("Please enroll at least one student first by running: python add.py")
    sys.exit(1)

print(f"Found {len(all_images)} image(s) across enrolled student(s).")
print("Building ArcFace representation database (this may take a few moments)...")

try:
    # Use the first image found to trigger the scan and cache representations_arcface.pkl
    DeepFace.find(
        img_path=all_images[0],
        db_path=DATASET_PATH,
        model_name="ArcFace",
        detector_backend="opencv",
        enforce_detection=False,
        silent=False
    )
    print("\n[SUCCESS] Face database created successfully!")
    print(f"Trigger image used: {all_images[0]}")
    print("Next step: Run 'python recognize.py' to start live attendance recognition.")

except Exception as e:
    print(f"\n[ERROR] Failed to build face database: {e}")
    print("\nTroubleshooting tips:")
    print(" - If model download failed, verify your internet connection. (ArcFace weights are stored in ~/.deepface/weights/)")
    print(" - If representations file is corrupted, delete any 'representations_*.pkl' in the dataset/ folder and re-run.")
    sys.exit(1)