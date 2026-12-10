import sys
import os
import time

# Ensure UTF-8 output encoding
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Check for OpenCV dependency
try:
    import cv2
except ImportError:
    print("[ERROR] OpenCV ('cv2') is not installed in the active environment.")
    print("Please install requirements using: pip install -r requirements-docker.txt")
    sys.exit(1)

# Reliable path resolution relative to project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# 1. Resolve student name from command-line argument
if len(sys.argv) > 1:
    name = sys.argv[1].strip()
else:
    # If not provided, ask or fail gracefully in headless mode
    try:
        name = input("Enter student's ID/Name: ").strip()
    except EOFError:
        name = ""

if not name:
    print("[ERROR] Student name must be provided as a command-line argument in headless mode.")
    print("Usage: python add.py <student_name>")
    sys.exit(1)

save_path = os.path.join(DATASET_DIR, name)
os.makedirs(save_path, exist_ok=True)

# 2. Resolve CAMERA_URL from environment or fallback to 0
camera_source = os.getenv("CAMERA_URL", "0")
if camera_source.isdigit():
    camera_source = int(camera_source)

print(f"\n[ENROLLMENT] Registering student: '{name}'")
print(f"[ENROLLMENT] Camera source: {camera_source}")
print(f"[ENROLLMENT] Target directory: {save_path}")

cap = cv2.VideoCapture(camera_source)
if not cap.isOpened():
    print(f"[ERROR] Could not open camera at '{camera_source}'.")
    print("Please verify your CAMERA_URL environment variable (RTSP, HTTP stream, or valid index).")
    sys.exit(1)

# 3. Load Haar Cascade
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

if face_cascade is None or face_cascade.empty():
    print(f"[ERROR] Failed to load Haar cascade from checked locations: {cascade_candidates}")
    cap.release()
    sys.exit(1)

# 4. Headless auto-capture logic: 5 frames spaced 1 second apart when a face is detected
TARGET_SAMPLES = 5
count = 0
last_capture_time = 0.0

print("\nStarting automated face capture...")
print("Waiting for face detection (will capture 5 frames, spaced 1 second apart)...\n")

try:
    while count < TARGET_SAMPLES:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] Failed to read frame from stream. Retrying...")
            time.sleep(0.2)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
        if len(faces) == 0:
            eq_gray = cv2.equalizeHist(gray)
            faces = face_cascade.detectMultiScale(eq_gray, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))

        largest_face = None
        max_area = 0
        for (x, y, w, h) in faces:
            if w * h > max_area:
                max_area = w * h
                largest_face = (x, y, w, h)

        current_time = time.time()
        if largest_face is not None:
            # Check 1 second spacing
            if current_time - last_capture_time >= 1.0:
                x, y, w, h = largest_face
                margin_x, margin_y = int(w * 0.2), int(h * 0.2)
                x1, y1 = max(0, x - margin_x), max(0, y - margin_y)
                x2, y2 = min(frame.shape[1], x + w + margin_x), min(frame.shape[0], y + h + margin_y)

                face_crop = frame[y1:y2, x1:x2]
                img_path = os.path.join(save_path, f"{count}.jpg")
                if cv2.imwrite(img_path, face_crop):
                    count += 1
                    last_capture_time = current_time
                    print(f"[{count}/{TARGET_SAMPLES}] Captured face sample saved to: {img_path}")
                else:
                    print(f"[ERROR] Could not write image to {img_path}")
        else:
            # Idle briefly if no face is detected
            time.sleep(0.05)

except KeyboardInterrupt:
    print("\nEnrollment interrupted by user.")
finally:
    cap.release()

print(f"\n[ENROLLMENT COMPLETED] Successfully saved {count} face image(s) for '{name}'.")
if count > 0:
    print("Next step: Run 'python train.py' to update facial representations.")
