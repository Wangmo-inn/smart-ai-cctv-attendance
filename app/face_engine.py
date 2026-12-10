import os
import re
import sys
import time
import json
import base64
import threading
import cv2
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

from database import (
    log_student_attendance,
    get_all_students,
    get_setting,
    get_cooldown_seconds,
    save_face_sample_blob,
    clear_face_samples_db,
    get_all_face_sample_blobs,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
TRAINER_PATH = os.path.join(BASE_DIR, "trainer.yml")
LABEL_MAP_PATH = os.path.join(BASE_DIR, "label_map.json")
os.makedirs(DATASET_PATH, exist_ok=True)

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

DEEPFACE_AVAILABLE = False


def sanitize_folder_part(text):
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip())
    return clean.strip("_") or "student"


class FaceEngine:
    def __init__(self):
        self.is_recognizing = False
        self.recognized_faces = []
        self.worker_lock = threading.Lock()
        self.train_lock = threading.Lock()
        self.model_lock = threading.RLock()
        self.label_map = {}
        self.is_model_trained = False
        self.total_enrolled_images = 0

        self._cooldown_cache = {}
        self._settings_cache_ts = 0.0
        self._cached_threshold = 0.68
        self._cached_cooldown = 60

        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        except AttributeError:
            self.recognizer = None
            print("[WARN] cv2.face module not available; please install opencv-contrib-python.")

        self.load_model()

    def _refresh_runtime_settings(self):
        now = time.monotonic()
        if now - self._settings_cache_ts > 5.0:
            try:
                self._cached_threshold = float(get_setting("confidence_threshold", "0.68"))
            except Exception:
                self._cached_threshold = 0.68
            self._cached_cooldown = get_cooldown_seconds()
            self._settings_cache_ts = now

    def _get_max_lbph_distance(self):
        t = max(0.30, min(0.95, self._cached_threshold))
        return max(40.0, min(110.0, 125.0 - t * 73.5))

    def hydrate_dataset_from_db(self):
        """Restores persisted face sample images from DB `face_samples` when disk storage is fresh/ephemeral."""
        try:
            blobs = get_all_face_sample_blobs()
            if not blobs:
                return 0
            students = {s["student_id"]: s for s in get_all_students(include_inactive=True)}
            restored = 0
            for b in blobs:
                sid = b["student_id"]
                stu = students.get(sid)
                sname = stu["name"] if stu else sid
                folder_name = f"{sanitize_folder_part(sid)}_{sanitize_folder_part(sname)}"
                folder_path = os.path.join(DATASET_PATH, folder_name)
                os.makedirs(folder_path, exist_ok=True)
                target = os.path.join(folder_path, os.path.basename(b["filename"]))
                if not os.path.exists(target):
                    raw_bytes = base64.b64decode(b["image_b64"])
                    with open(target, "wb") as f:
                        f.write(raw_bytes)
                    restored += 1
            if restored > 0:
                print(f"[FACE ENGINE] Hydrated {restored} face sample(s) from persistent DB.")
            return restored
        except Exception as e:
            print(f"[FACE ENGINE] DB hydration skipped: {e}")
            return 0

    def load_model(self):
        """Loads saved LBPH model and label map, hydrating from DB if needed."""
        restored = self.hydrate_dataset_from_db()
        if restored > 0:
            return self.train_model()

        with self.model_lock:
            if os.path.exists(LABEL_MAP_PATH):
                try:
                    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
                        self.label_map = json.load(f)
                except Exception as e:
                    print(f"[FACE ENGINE] Failed to load label map: {e}")
                    self.label_map = {}

            if self.recognizer and os.path.exists(TRAINER_PATH) and len(self.label_map) > 0:
                try:
                    self.recognizer.read(TRAINER_PATH)
                    self.is_model_trained = True
                    print(f"[FACE ENGINE] Loaded trained model with {len(self.label_map)} registered identity(ies).")
                    return True
                except Exception as e:
                    print(f"[FACE ENGINE] Failed to read trainer.yml: {e}")
                    self.is_model_trained = False

        return self.train_model()

    def get_student_sample_counts(self):
        counts = {}
        try:
            all_db = get_all_students(include_inactive=True)
            folder_to_sid = {}
            for s in all_db:
                if s.get("photo_path"):
                    folder_to_sid[os.path.basename(os.path.normpath(s["photo_path"]))] = s["student_id"]

            for folder_name in os.listdir(DATASET_PATH):
                folder_path = os.path.join(DATASET_PATH, folder_name)
                if not os.path.isdir(folder_path):
                    continue
                sid = folder_to_sid.get(folder_name)
                if not sid:
                    sid = folder_name.split("_", 1)[0] if "_" in folder_name else folder_name
                imgs = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
                counts[sid] = counts.get(sid, 0) + len(imgs)
        except Exception:
            pass
        return counts

    def train_model(self):
        if not self.recognizer:
            return {"success": False, "error": "OpenCV face recognizer unavailable."}

        with self.train_lock:
            self.hydrate_dataset_from_db()
            faces = []
            labels = []
            new_label_map = {}
            current_id = 1
            total_images = 0

            try:
                db_students = get_all_students(include_inactive=True)
            except Exception as e:
                print(f"[TRAINER] Student DB lookup skipped during init: {e}")
                db_students = []
            db_by_sid = {s["student_id"]: s for s in db_students}
            db_by_folder = {}
            for s in db_students:
                if s.get("photo_path"):
                    db_by_folder[os.path.basename(os.path.normpath(s["photo_path"]))] = s

            for folder_name in sorted(os.listdir(DATASET_PATH)):
                folder_path = os.path.join(DATASET_PATH, folder_name)
                if not os.path.isdir(folder_path):
                    continue

                matched_db = db_by_folder.get(folder_name)
                if not matched_db:
                    for sid_key, stu in db_by_sid.items():
                        if folder_name == sid_key or folder_name.startswith(f"{sid_key}_"):
                            matched_db = stu
                            break

                if matched_db:
                    if matched_db.get("is_active", 1) == 0:
                        continue
                    sid = matched_db["student_id"]
                    sname = matched_db["name"]
                else:
                    if "_" in folder_name:
                        sid, sname = folder_name.split("_", 1)
                        sname = sname.replace("_", " ")
                    else:
                        sid = folder_name
                        sname = folder_name

                assigned_label = current_id
                student_faces = []

                for fname in sorted(os.listdir(folder_path)):
                    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    img_path = os.path.join(folder_path, fname)
                    try:
                        img = cv2.imread(img_path)
                        if img is None:
                            continue
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        detected_faces = (
                            face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
                            if face_cascade else []
                        )
                        if len(detected_faces) > 0:
                            fx, fy, fw, fh = max(detected_faces, key=lambda f: f[2] * f[3])
                            roi = gray[fy:fy + fh, fx:fx + fw]
                        else:
                            roi = gray
                        resized = cv2.resize(roi, (160, 160))
                        student_faces.append(resized)
                    except Exception as err:
                        print(f"[TRAINER] Error loading image {img_path}: {err}")

                if student_faces:
                    new_label_map[str(assigned_label)] = {
                        "student_id": sid,
                        "name": sname,
                        "folder": folder_name,
                        "sample_count": len(student_faces)
                    }
                    for sf in student_faces:
                        faces.append(sf)
                        labels.append(assigned_label)
                        total_images += 1
                    current_id += 1

            if len(faces) == 0:
                with self.model_lock:
                    self.is_model_trained = False
                    self.total_enrolled_images = 0
                    self.label_map = {}
                    try:
                        with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
                            json.dump({}, f, indent=2)
                    except Exception:
                        pass
                return {"success": False, "message": "No face images found in dataset to train."}

            try:
                new_recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
                new_recognizer.train(faces, np.array(labels, dtype=np.int32))
                new_recognizer.save(TRAINER_PATH)

                with self.model_lock:
                    self.recognizer = new_recognizer
                    self.label_map = new_label_map
                    self.is_model_trained = True
                    self.total_enrolled_images = total_images

                with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
                    json.dump(new_label_map, f, indent=2)

                return {
                    "success": True,
                    "students_count": len(new_label_map),
                    "total_images": total_images,
                    "identities": [v["name"] for v in new_label_map.values()]
                }
            except Exception as e:
                print(f"[TRAINER ERROR] Failed to train model: {e}")
                with self.model_lock:
                    self.is_model_trained = False
                return {"success": False, "error": str(e)}

    def enroll_student(self, student_id, student_name, image_or_frames, replace_existing=False):
        safe_sid = sanitize_folder_part(student_id)
        safe_name = sanitize_folder_part(student_name)
        folder_name = f"{safe_sid}_{safe_name}"
        save_dir = os.path.join(DATASET_PATH, folder_name)
        os.makedirs(save_dir, exist_ok=True)

        if replace_existing:
            clear_face_samples_db(student_id)
            for existing_file in os.listdir(save_dir):
                if existing_file.lower().endswith((".jpg", ".jpeg", ".png")):
                    try:
                        os.remove(os.path.join(save_dir, existing_file))
                    except Exception:
                        pass

        frames = image_or_frames if isinstance(image_or_frames, list) else [image_or_frames]
        saved_count = 0
        faces_detected_count = 0

        for idx, frame in enumerate(frames):
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = (
                face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
                if face_cascade else []
            )
            if len(faces) == 0 and face_cascade:
                eq_gray = cv2.equalizeHist(gray)
                faces = face_cascade.detectMultiScale(eq_gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))

            if len(faces) > 0:
                faces_detected_count += 1
                largest = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = largest
                mx, my = int(w * 0.15), int(h * 0.15)
                x1, y1 = max(0, x - mx), max(0, y - my)
                x2, y2 = min(frame.shape[1], x + w + mx), min(frame.shape[0], y + h + my)
                crop = frame[y1:y2, x1:x2]
            else:
                crop = frame

            crop_resized = cv2.resize(crop, (160, 160))
            fname = f"sample_{idx}_{int(time.time() * 1000)}.jpg"
            file_path = os.path.join(save_dir, fname)
            if cv2.imwrite(file_path, crop_resized):
                saved_count += 1
                ok, buf = cv2.imencode(".jpg", crop_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if ok:
                    try:
                        save_face_sample_blob(student_id, fname, base64.b64encode(buf).decode("utf-8"))
                    except Exception as e:
                        print(f"[FACE ENGINE] DB sample sync warning: {e}")

        train_res = self.train_model()
        return {
            "saved_samples": saved_count,
            "faces_detected": faces_detected_count,
            "folder": save_dir,
            "trained": train_res.get("success", False),
            "train_result": train_res,
        }

    def process_frame(self, frame, camera_source="CCTV-1", is_recording=True, subject="General", class_label="All Classes", session_id=None, preview_only=False):
        if frame is None:
            return None, []

        self._refresh_runtime_settings()
        annotated = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = []
        if face_cascade:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))

        detected_info = []

        if preview_only:
            badge = f"ENROLLMENT PREVIEW | Faces Detected: {len(faces)}"
            cv2.rectangle(annotated, (10, 8), (len(badge) * 11 + 20, 36), (20, 20, 35), -1)
            cv2.putText(annotated, badge, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (129, 140, 248), 2)
            for (x, y, w, h) in faces:
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (99, 102, 241), 2)
                cv2.putText(annotated, "Face Ready", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (129, 140, 248), 2)
                detected_info.append({
                    "box": [int(x), int(y), int(w), int(h)],
                    "label": "Face Ready",
                    "student_id": None,
                    "student_name": "Preview",
                    "confidence": 100,
                    "is_recognized": False,
                    "is_recorded": False,
                    "subject": "Enrollment",
                })
            return annotated, detected_info

        if is_recording:
            status_text = f"REC ACTIVE | {class_label} | {subject} | Faces: {len(faces)}"
            status_color = (0, 0, 255)
        else:
            status_text = f"STANDBY (RECORDING PAUSED) | Faces: {len(faces)}"
            status_color = (180, 180, 180)

        cv2.rectangle(annotated, (10, 8), (min(annotated.shape[1] - 10, len(status_text) * 10 + 20), 36), (20, 20, 20), -1)
        cv2.putText(annotated, status_text, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_color, 2)

        max_dist = self._get_max_lbph_distance()

        for (x, y, w, h) in faces:
            label_text = "Unknown"
            color = (0, 0, 240)
            student_id = None
            student_name = "Unknown"
            confidence_pct = 0
            is_match = False
            recorded_now = False

            with self.model_lock:
                model_ready = self.is_model_trained and self.recognizer is not None and len(self.label_map) > 0
                if model_ready:
                    face_roi = gray[y:y + h, x:x + w]
                    try:
                        resized_roi = cv2.resize(face_roi, (160, 160))
                        pred_label, distance = self.recognizer.predict(resized_roi)
                        student_info = self.label_map.get(str(pred_label))
                    except Exception:
                        pred_label, distance, student_info = None, 999.0, None
                else:
                    pred_label, distance, student_info = None, 999.0, None

            if student_info is not None and distance < max_dist:
                student_id = student_info["student_id"]
                student_name = student_info["name"]
                is_match = True
                confidence_pct = max(50, min(100, int(100 - (distance / max_dist) * 50)))

                if is_recording:
                    label_text = f"{student_name} ({confidence_pct}%) - {subject}"
                    color = (34, 197, 94)

                    cache_key = (student_id, subject)
                    now_m = time.monotonic()
                    last_m = self._cooldown_cache.get(cache_key, 0.0)
                    if (now_m - last_m) >= min(self._cached_cooldown, 5):
                        res = log_student_attendance(
                            student_id=student_id,
                            student_name=student_name,
                            camera_source=camera_source,
                            confidence=round(confidence_pct / 100.0, 2),
                            subject=subject,
                            class_label=class_label,
                            session_id=session_id,
                        )
                        if res.get("logged") or res.get("reason") == "cooldown":
                            self._cooldown_cache[cache_key] = now_m
                            recorded_now = bool(res.get("logged"))
                else:
                    label_text = f"{student_name} (Standby - Not Logged)"
                    color = (234, 179, 8)
            elif model_ready:
                label_text = f"Unknown ({int(distance)})"

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            banner_top = max(0, y - th - 8)
            cv2.rectangle(annotated, (x, banner_top), (x + tw + 10, y), color, -1)
            cv2.putText(annotated, label_text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

            detected_info.append({
                "box": [int(x), int(y), int(w), int(h)],
                "label": label_text,
                "student_id": student_id,
                "student_name": student_name,
                "confidence": confidence_pct,
                "is_recognized": is_match,
                "is_recorded": is_match and is_recording,
                "logged_now": recorded_now,
                "subject": subject,
                "class_label": class_label,
            })

        return annotated, detected_info


face_engine = FaceEngine()
