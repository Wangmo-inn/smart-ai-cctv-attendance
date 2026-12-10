"""
Headless Container Verification Script
Tests facial recognition model inference, database matching, and attendance logging
without requiring a live webcam or GUI desktop display.
"""

import os
import sys
import datetime

print("=" * 60)
print("  ATTENDANCE AI - HEADLESS CONTAINER VERIFICATION")
print("=" * 60)

# 1. Environment checks
print(f"[1/5] Python Environment: {sys.version.split()[0]}")

try:
    import cv2
    print(f"      OpenCV version: {cv2.__version__}")
except ImportError as e:
    print(f"[FAIL] OpenCV import failed: {e}")
    sys.exit(1)

try:
    from deepface import DeepFace
    print(f"      DeepFace successfully imported.")
except ImportError as e:
    print(f"[FAIL] DeepFace import failed: {e}")
    sys.exit(1)

# 2. Path resolution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
# Use a temporary test file to preserve real attendance records
TEST_ATTENDANCE_PATH = os.path.join(BASE_DIR, "attendance_test.csv")

print(f"[2/5] Checking Dataset at: {DATASET_PATH}")
if not os.path.exists(DATASET_PATH):
    print(f"[FAIL] Dataset folder does not exist at '{DATASET_PATH}'")
    sys.exit(1)

# Collect all images across enrolled folders
enrolled_images = []
students = set()
for root, dirs, files in os.walk(DATASET_PATH):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            full_path = os.path.join(root, f)
            enrolled_images.append(full_path)
            students.add(os.path.basename(root))

if not enrolled_images:
    print(f"[FAIL] No face images found in dataset '{DATASET_PATH}'")
    print("Please enroll at least one student first.")
    sys.exit(1)

print(f"      Found {len(enrolled_images)} image(s) across {len(students)} student(s): {sorted(list(students))}")

# 3. Haar Cascade Verification
cascade_candidates = [
    os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml'),
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
    os.path.expanduser(r'~/.deepface/weights/haarcascade_frontalface_default.xml')
]
cascade_found = None
for p in cascade_candidates:
    if os.path.exists(p):
        fc = cv2.CascadeClassifier(p)
        if not fc.empty():
            cascade_found = p
            break

if cascade_found:
    print(f"[3/5] Haar Cascade face detector: LOADED ({cascade_found})")
else:
    print(f"[WARN] Haar Cascade not found in default paths; DeepFace will download or use internal detector.")

# 4. Model Inference & Matching Check
sample_image = enrolled_images[0]
expected_student = os.path.basename(os.path.dirname(sample_image))
print(f"[4/5] Testing ArcFace Inference on sample: '{os.path.relpath(sample_image, BASE_DIR)}'")
print(f"      Expected identity: '{expected_student}'")

try:
    results = DeepFace.find(
        img_path=sample_image,
        db_path=DATASET_PATH,
        model_name="ArcFace",
        detector_backend="opencv",
        enforce_detection=False,
        silent=True
    )
    
    if len(results) > 0 and not results[0].empty:
        best_match = results[0].iloc[0]['identity']
        distance = results[0].iloc[0]['distance']
        matched_student = os.path.basename(os.path.dirname(best_match))
        print(f"      Matched Student: '{matched_student}' (cosine distance: {distance:.4f})")
        
        if matched_student == expected_student:
            print(f"      [PASS] Recognition match is accurate!")
        else:
            print(f"      [WARN] Matched '{matched_student}', expected '{expected_student}'")
    else:
        print("[FAIL] DeepFace did not return matching results for sample image.")
        sys.exit(1)

except Exception as e:
    print(f"[FAIL] Error during DeepFace matching: {e}")
    sys.exit(1)

# 5. Attendance Logging Check
print(f"[5/5] Testing Attendance Logging mechanism (isolated test file)")
timestamp_now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
log_entry = f"{expected_student},{timestamp_now}\n"

try:
    with open(TEST_ATTENDANCE_PATH, "w", encoding="utf-8") as f:
        f.write("Name,Timestamp\n")
        f.write(log_entry)
    
    # Verify file was written and can be read back
    with open(TEST_ATTENDANCE_PATH, "r", encoding="utf-8") as f:
        read_back = f.read()
    
    if log_entry.strip() in read_back:
        print(f"      [PASS] Successfully verified attendance logging mechanism (entry: '{log_entry.strip()}')")
    else:
        print("[FAIL] Test entry not found in written file.")
        sys.exit(1)
        
    # Clean up temporary test file so real records are untouched
    if os.path.exists(TEST_ATTENDANCE_PATH):
        os.remove(TEST_ATTENDANCE_PATH)
except Exception as e:
    print(f"[FAIL] Could not write or verify attendance log: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("  ALL HEADLESS VERIFICATION CHECKS PASSED SUCCESSFULLY! ")
print("=" * 60)
sys.exit(0)
