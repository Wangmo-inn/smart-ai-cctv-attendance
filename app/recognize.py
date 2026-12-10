import os
import sys
import threading
import time
import datetime
import cv2
from flask import Flask, Response

# Ensure UTF-8 output encoding
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Dependency check for DeepFace
try:
    from deepface import DeepFace
except ImportError as e:
    print(f"[ERROR] Failed to import DeepFace or its backend: {e}")
    print("Please make sure dependencies are installed: pip install -r requirements-docker.txt")
    sys.exit(1)

# Reliable path resolution relative to project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

# Verify dataset before launching camera
if not os.path.exists(DATASET_PATH):
    print(f"[ERROR] Dataset directory not found at '{DATASET_PATH}'.")
    print("Please enroll a student first using 'python add.py <name>' and initialize with 'python train.py'.")
    sys.exit(1)

images_found = False
for root, dirs, files in os.walk(DATASET_PATH):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            images_found = True
            break
    if images_found:
        break

if not images_found:
    print(f"[ERROR] No face images found in '{DATASET_PATH}'.")
    print("Cannot run recognition with an empty dataset. Please enroll a student first.")
    sys.exit(1)

# Initialize camera from CAMERA_URL env variable (fallback to 0)
camera_source = os.getenv("CAMERA_URL", "0")
if camera_source.isdigit():
    camera_source = int(camera_source)

print("=" * 60)
print("  SMART ATTENDANCE SYSTEM - HEADLESS STREAMING SERVER")
print("=" * 60)
print(f"Connecting to Camera: {camera_source}")
cap = cv2.VideoCapture(camera_source)

if not cap.isOpened():
    print(f"[ERROR] Could not open video stream at '{camera_source}'.")
    print("Please check CAMERA_URL (RTSP, HTTP stream, or camera device index).")
    sys.exit(1)

# Load Haar cascade classifier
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
    print(f"[ERROR] Failed to load Haar cascade classifier from: {cascade_candidates}")
    cap.release()
    sys.exit(1)

# Threading and recognition state
recognized_faces = []  # list of dicts: {"name": str, "color": tuple, "center": (cx, cy)}
is_recognizing = False
worker_error_logged = False

# Attendance logging path and cooldown (60 seconds)
ATTENDANCE_PATH = os.path.join(BASE_DIR, "attendance.csv")
logged_cooldown = {}  # {student_name: timestamp}

def log_attendance(name):
    now = time.time()
    last_logged = logged_cooldown.get(name, 0)
    if now - last_logged > 60:  # 60 second cooldown per student
        logged_cooldown[name] = now
        timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"{name},{timestamp_str}\n"
        with open(ATTENDANCE_PATH, "a", encoding="utf-8") as f:
            f.write(entry)
        print(f"\n[ATTENDANCE LOGGED] ✅ {name} recorded at {timestamp_str}")

def recognize_worker(frame_copy):
    global recognized_faces, is_recognizing, worker_error_logged
    try:
        results = DeepFace.find(
            img_path=frame_copy,
            db_path=DATASET_PATH,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=False,
            silent=True
        )

        new_recognized = []
        for df in results:
            if not df.empty:
                best = df.iloc[0]
                dist = best["distance"]

                # ArcFace cosine distance threshold <= 0.68
                if dist <= 0.68:
                    identity = str(best["identity"]).replace("\\", "/")
                    name = identity.split("/")[-2]

                    log_attendance(name)

                    x = int(best['source_x'])
                    y = int(best['source_y'])
                    w = int(best['source_w'])
                    h = int(best['source_h'])

                    cx, cy = x + w // 2, y + h // 2
                    new_recognized.append({
                        "name": f"{name} ({round(dist, 2)})",
                        "color": (0, 255, 0),
                        "center": (cx, cy)
                    })

        recognized_faces = new_recognized
        worker_error_logged = False

    except Exception as e:
        if not worker_error_logged:
            print(f"\n[RECOGNITION ERROR] DeepFace inference failed: {e}")
            worker_error_logged = True
    finally:
        is_recognizing = False

# Shared lock and latest annotated frame buffer for streaming
frame_lock = threading.Lock()
latest_annotated_frame = None

def capture_and_process_loop():
    """Background thread that continuously captures, detects faces, triggers ArcFace, and updates the latest frame."""
    global is_recognizing, latest_annotated_frame, recognized_faces

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.05)
            continue

        # 1. Real-time Face Tracking
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        # 2. Asynchronous Recognition
        if not is_recognizing:
            is_recognizing = True
            thread = threading.Thread(target=recognize_worker, args=(frame.copy(),), daemon=True)
            thread.start()

        # Sort faces by size (largest first)
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

        # 3. Drawing and Label Matching
        annotated = frame.copy()
        cv2.putText(annotated, f"Faces Detected: {len(faces)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        for (x, y, w, h) in faces:
            cx, cy = x + w // 2, y + h // 2
            label = "Unknown"
            color = (0, 0, 255)  # Red for unknown

            best_match = None
            min_dist_sq = float('inf')

            for rec in recognized_faces:
                rx, ry = rec["center"]
                dist_sq = (cx - rx) ** 2 + (cy - ry) ** 2
                if dist_sq < (w // 2) ** 2 and dist_sq < min_dist_sq:
                    best_match = rec
                    min_dist_sq = dist_sq

            if best_match:
                label = best_match["name"]
                color = best_match["color"]
                best_match["center"] = (cx, cy)

            # Draw box and label
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            text_y = y - 10 if y > 20 else y + 20
            cv2.putText(annotated, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        with frame_lock:
            latest_annotated_frame = annotated

# Flask Web Server
app = Flask(__name__)

def generate_mjpeg():
    """Generator yielding MJPEG frame stream."""
    while True:
        with frame_lock:
            if latest_annotated_frame is None:
                frame_to_encode = None
            else:
                frame_to_encode = latest_annotated_frame.copy()

        if frame_to_encode is None:
            time.sleep(0.03)
            continue

        ret, buffer = cv2.imencode('.jpg', frame_to_encode, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)  # ~30 FPS limit to save bandwidth

@app.route('/video_feed')
def video_feed():
    """MJPEG streaming route."""
    return Response(generate_mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    """Simple status and preview page."""
    return (
        "<html><head><title>Attendance AI Stream</title></head>"
        "<body style='background:#111; color:#fff; text-align:center; font-family:sans-serif;'>"
        "<h2>Smart Attendance AI - Live Camera Stream</h2>"
        "<img src='/video_feed' style='border:2px solid #444; border-radius:8px; max-width:90%;' />"
        "</body></html>"
    )

if __name__ == '__main__':
    # Start video capture & recognition thread
    capture_thread = threading.Thread(target=capture_and_process_loop, daemon=True)
    capture_thread.start()

    port = int(os.getenv("PORT", "5000"))
    print(f"\n[SERVER] Starting Flask MJPEG server on http://0.0.0.0:{port}")
    print(f"[SERVER] Video feed endpoint: http://0.0.0.0:{port}/video_feed")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
