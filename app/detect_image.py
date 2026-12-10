"""
Face Detection and Recognition Script for Docker & Headless Execution
Processes an input image, detects faces, performs ArcFace facial recognition,
annotates bounding boxes with student names, logs attendance, and saves the output image.
"""

import os
import sys
import datetime
import cv2
from deepface import DeepFace

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
ATTENDANCE_PATH = os.path.join(BASE_DIR, "attendance.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Resolve Input Image
if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    image_path = os.path.abspath(sys.argv[1])
else:
    # Automatically locate a sample image from the dataset
    candidates = []
    for root, dirs, files in os.walk(DATASET_PATH):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                candidates.append(os.path.join(root, f))
    if not candidates:
        print("[ERROR] No images found in dataset. Please provide an image path: python detect_image.py <path_to_image>")
        sys.exit(1)
    image_path = candidates[0]

print("=" * 60)
print("  FACE DETECTION & RECOGNITION (DOCKER / HEADLESS)")
print("=" * 60)
print(f"Target Image: {image_path}")

# Read image
frame = cv2.imread(image_path)
if frame is None:
    print(f"[ERROR] Could not read image at '{image_path}'")
    sys.exit(1)

# 2. Haar Cascade Face Detection
cascade_candidates = [
    os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml'),
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
    os.path.expanduser(r'~/.deepface/weights/haarcascade_frontalface_default.xml')
]
face_cascade = None
for p in cascade_candidates:
    if os.path.exists(p):
        fc = cv2.CascadeClassifier(p)
        if not fc.empty():
            face_cascade = fc
            break

gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
if face_cascade is not None:
    detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    print(f"[OpenCV Detection] Found {len(detected_faces)} face(s) using Haar Cascade:")
    for idx, (x, y, w, h) in enumerate(detected_faces, start=1):
        print(f"  Face #{idx}: x={x}, y={y}, width={w}, height={h}")
else:
    print("[WARN] Haar Cascade not found; proceeding with DeepFace detector backend.")
    detected_faces = []

# 3. DeepFace ArcFace Matching against Dataset
print(f"\n[DeepFace ArcFace] Searching database '{DATASET_PATH}' for match...")
try:
    results = DeepFace.find(
        img_path=image_path,
        db_path=DATASET_PATH,
        model_name="ArcFace",
        detector_backend="opencv",
        enforce_detection=False,
        silent=True
    )
except Exception as e:
    print(f"[ERROR] DeepFace inference failed: {e}")
    sys.exit(1)

recognized_list = []
annotated_frame = frame.copy()

for df in results:
    if not df.empty:
        best = df.iloc[0]
        dist = float(best["distance"])
        identity = str(best["identity"]).replace("\\", "/")
        name = identity.split("/")[-2]
        
        # ArcFace distance threshold (<= 0.68 is matched)
        is_match = dist <= 0.68
        label_name = name if is_match else "Unknown"
        
        x = int(best.get('source_x', 0))
        y = int(best.get('source_y', 0))
        w = int(best.get('source_w', 0))
        h = int(best.get('source_h', 0))
        
        # Fallback to Haar bounding box if DeepFace coordinates are zero
        if (w == 0 or h == 0) and len(detected_faces) > 0:
            x, y, w, h = detected_faces[0]

        recognized_list.append({
            "name": label_name,
            "distance": dist,
            "box": (x, y, w, h),
            "is_match": is_match
        })

        color = (0, 255, 0) if is_match else (0, 0, 255)
        # Draw bounding box
        cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), color, 2)
        
        # Draw label background banner
        label_text = f"{label_name} ({dist:.2f})"
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated_frame, (x, max(0, y - th - 10)), (x + tw + 6, max(0, y)), color, -1)
        cv2.putText(annotated_frame, label_text, (x + 3, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

print(f"\n[Recognition Results]")
for item in recognized_list:
    box_str = f"x={item['box'][0]}, y={item['box'][1]}, w={item['box'][2]}, h={item['box'][3]}"
    status_str = "MATCH" if item['is_match'] else "UNKNOWN"
    print(f"  Result: [{status_str}] Name: {item['name']} | Distance: {item['distance']:.4f} | Box: ({box_str})")

# 4. Save output image
out_filename = "detected_result.jpg"
out_path = os.path.join(OUTPUT_DIR, out_filename)
cv2.imwrite(out_path, annotated_frame)
# Also save in root for quick access
root_out_path = os.path.join(BASE_DIR, out_filename)
cv2.imwrite(root_out_path, annotated_frame)

print(f"\n[Saved Output]")
print(f"  Annotated Image saved to: {out_path}")
print(f"  Direct File Link: file:///{out_path.replace(os.sep, '/')}")

# 5. Log Attendance if matched
for item in recognized_list:
    if item['is_match']:
        timestamp_now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"{item['name']},{timestamp_now}\n"
        with open(ATTENDANCE_PATH, "a", encoding="utf-8") as f:
            f.write(entry)
        print(f"[Attendance Logged] {item['name']} recorded at {timestamp_now} in {ATTENDANCE_PATH}")

print("=" * 60)
print("  DETECTION & RECOGNITION COMPLETED SUCCESSFULLY!")
print("=" * 60)
