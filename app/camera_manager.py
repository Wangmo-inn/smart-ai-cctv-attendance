import os
import re
import time
import threading
import cv2
import numpy as np


class CameraErrorCode:
    NONE = "NONE"
    CAMERA_IN_USE = "CAMERA_IN_USE"
    CAMERA_NOT_FOUND = "CAMERA_NOT_FOUND"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    CAMERA_DISCONNECTED = "CAMERA_DISCONNECTED"
    INVALID_CAMERA_INDEX = "INVALID_CAMERA_INDEX"
    RTSP_CONNECTION_FAILED = "RTSP_CONNECTION_FAILED"
    BROWSER_WEBCAM_UNAVAILABLE = "BROWSER_WEBCAM_UNAVAILABLE"


class CameraState:
    IDLE = "IDLE"
    CONNECTING = "CONNECTING"
    MONITORING = "MONITORING"
    ENROLLMENT = "ENROLLMENT"
    PAUSED_FOR_BROWSER_ENROLL = "PAUSED_FOR_BROWSER_ENROLL"
    PAUSED_FOR_BROWSER_MONITOR = "PAUSED_FOR_BROWSER_MONITOR"
    ERROR = "ERROR"


def is_local_camera_source(source_str):
    """Returns True if source refers to a local physical webcam index or /dev/video device."""
    s = str(source_str or "").strip()
    if s.isdigit():
        return True
    if s.startswith("/dev/video"):
        return True
    return False


def validate_camera_source(source_str):
    """
    Validates camera URL or index.
    Returns (is_valid, normalized_source_or_int, error_code, error_message).
    """
    s = str(source_str if source_str is not None else "").strip()
    if not s:
        return False, None, CameraErrorCode.INVALID_CAMERA_INDEX, "Camera source cannot be empty. Use 0 for default webcam or an rtsp:// / http:// URL."

    # Check negative integer or malformed number
    if re.fullmatch(r"-\d+", s):
        return False, None, CameraErrorCode.INVALID_CAMERA_INDEX, f"Invalid camera index '{s}'. Camera index must be 0 or higher."

    if re.fullmatch(r"\d+", s):
        idx = int(s)
        if idx > 16:
            return False, None, CameraErrorCode.INVALID_CAMERA_INDEX, f"Camera index {idx} is out of valid range (0-16)."
        return True, idx, CameraErrorCode.NONE, ""

    lower = s.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        # Basic host presence check after scheme://
        after_scheme = s.split("://", 1)[1]
        if not after_scheme or after_scheme.startswith("/"):
            return False, None, CameraErrorCode.RTSP_CONNECTION_FAILED, f"Malformed stream URL '{s}'. Include host/IP address."
        return True, s, CameraErrorCode.NONE, ""

    if s.startswith("/dev/video") or os.path.isfile(s):
        return True, s, CameraErrorCode.NONE, ""

    return False, None, CameraErrorCode.INVALID_CAMERA_INDEX, f"Invalid camera source '{s}'. Enter a device index (0, 1, ...) or an rtsp:// / http:// stream URL."


class CameraManager:
    """
    Single-owner thread-safe camera lifecycle manager.
    Guarantees that OpenCV backend capture and browser getUserMedia never hold the same
    physical camera simultaneously.
    """

    def __init__(self, initial_source="0", camera_name_getter=None, frame_processor=None):
        self._lock = threading.RLock()
        self._wakeup_event = threading.Event()
        self._backend_released_event = threading.Event()
        self._backend_released_event.set()  # Initially no cap is open
        self._frame_ready_event = threading.Event()

        self._camera_name_getter = camera_name_getter or (lambda: "Primary CCTV / Webcam")
        self._frame_processor = frame_processor

        self._source_str = str(initial_source or "0").strip()
        self._desired_mode = CameraState.MONITORING
        self._state = CameraState.IDLE
        self._owner = "backend_monitor"
        self._previous_owner_stack = []

        self._cap = None
        self._latest_raw_frame = None
        self._latest_annotated_frame = None
        self._frame_seq = 0
        self._fps = 0.0
        self._resolution = None

        self._error_code = CameraErrorCode.NONE
        self._error_message = ""
        self._consecutive_read_failures = 0
        self._last_reconnect_attempt = 0.0

        self._recording_enabled = False
        self._recording_subject = "General"
        self._recording_started_at = None

        self._running = False
        self._worker_thread = None

    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker_thread = threading.Thread(target=self._worker_loop, name="CameraManagerWorker", daemon=True)
            self._worker_thread.start()

    def stop(self):
        with self._lock:
            self._running = False
            self._desired_mode = CameraState.IDLE
            self._wakeup_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._backend_released_event.wait(timeout=2.0)

    def set_recording_session(self, is_recording, subject="General", started_at=None):
        with self._lock:
            self._recording_enabled = bool(is_recording)
            if subject:
                self._recording_subject = str(subject).strip()
            self._recording_started_at = started_at

    def get_recording_session(self):
        with self._lock:
            return {
                "is_recording": self._recording_enabled,
                "subject": self._recording_subject,
                "started_at": self._recording_started_at,
            }

    def get_status(self):
        with self._lock:
            return {
                "source": self._source_str,
                "is_local_source": is_local_camera_source(self._source_str),
                "state": self._state,
                "desired_mode": self._desired_mode,
                "owner": self._owner,
                "backend_released": self._backend_released_event.is_set(),
                "error_code": self._error_code,
                "error_message": self._error_message,
                "fps": round(self._fps, 1),
                "resolution": self._resolution,
                "frame_seq": self._frame_seq,
                "has_frame": self._latest_raw_frame is not None,
            }

    def set_source(self, new_source_str):
        """Updates camera source URL/index and triggers clean reopen if backend owns camera."""
        valid, _, err_code, err_msg = validate_camera_source(new_source_str)
        if not valid:
            with self._lock:
                self._error_code = err_code
                self._error_message = err_msg
                if self._desired_mode in (CameraState.MONITORING, CameraState.ENROLLMENT):
                    self._state = CameraState.ERROR
            return {"success": False, "error_code": err_code, "error": err_msg}

        with self._lock:
            old_source = self._source_str
            self._source_str = str(new_source_str).strip()
            self._error_code = CameraErrorCode.NONE
            self._error_message = ""
            self._consecutive_read_failures = 0
            self._last_reconnect_attempt = 0.0
            self._latest_raw_frame = None
            self._latest_annotated_frame = None

            # Force worker to reopen capture with new source if backend is active
            if self._desired_mode in (CameraState.MONITORING, CameraState.ENROLLMENT):
                self._force_reopen = True
                self._wakeup_event.set()

        # Wait briefly for initial open feedback (up to 3.5s) if backend is active
        if self._desired_mode in (CameraState.MONITORING, CameraState.ENROLLMENT):
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                st = self.get_status()
                if st["state"] in (CameraState.MONITORING, CameraState.ENROLLMENT) and st["has_frame"]:
                    return {"success": True, "status": st}
                if st["state"] == CameraState.ERROR:
                    return {
                        "success": False,
                        "error_code": st["error_code"],
                        "error": st["error_message"],
                        "status": st,
                        "old_source": old_source,
                    }
                time.sleep(0.05)
        return {"success": True, "status": self.get_status()}

    def test_source(self, source_str):
        """
        Tests a camera source without breaking active state.
        If testing the currently active source while backend owns it, checks current health.
        Otherwise temporarily acquires/releases cleanly or validates.
        """
        valid, norm_src, err_code, err_msg = validate_camera_source(source_str)
        if not valid:
            return {"success": False, "error_code": err_code, "error": err_msg}

        with self._lock:
            if str(source_str).strip() == self._source_str and self._cap is not None and self._cap.isOpened():
                return {
                    "success": True,
                    "message": f"Camera '{source_str}' is currently active and streaming.",
                    "status": self.get_status(),
                }

        # Do not open same local camera index if browser or backend already holds it
        if is_local_camera_source(source_str):
            with self._lock:
                if self._owner in ("browser_monitor", "browser_enroll") or (
                    str(source_str).strip() == self._source_str and not self._backend_released_event.is_set()
                ):
                    return {
                        "success": False,
                        "error_code": CameraErrorCode.CAMERA_IN_USE,
                        "error": f"Camera '{source_str}' is currently in use by {self._owner}.",
                    }

        test_cap = None
        try:
            test_cap = self._create_capture(norm_src)
            if test_cap is None or not test_cap.isOpened():
                code, msg = self._classify_open_failure(source_str, norm_src)
                return {"success": False, "error_code": code, "error": msg}
            ret, frame = test_cap.read()
            if not ret or frame is None:
                code, msg = self._classify_open_failure(source_str, norm_src, opened=True)
                return {"success": False, "error_code": code, "error": msg}
            h, w = frame.shape[:2]
            return {
                "success": True,
                "message": f"Successfully connected to camera '{source_str}' ({w}x{h}).",
                "resolution": f"{w}x{h}",
            }
        except Exception as e:
            return {
                "success": False,
                "error_code": CameraErrorCode.RTSP_CONNECTION_FAILED if not is_local_camera_source(source_str) else CameraErrorCode.CAMERA_NOT_FOUND,
                "error": str(e),
            }
        finally:
            if test_cap is not None:
                try:
                    test_cap.release()
                except Exception:
                    pass

    def acquire_for_browser(self, owner="browser_enroll", timeout=5.0):
        """
        Pauses backend OpenCV capture and waits until the physical camera handle
        is completely released before returning so the browser can safely call getUserMedia.
        """
        if owner not in ("browser_enroll", "browser_monitor"):
            return {"success": False, "error": f"Invalid browser owner: {owner}"}

        with self._lock:
            prev_owner = self._owner
            if prev_owner != owner:
                self._previous_owner_stack.append(prev_owner)

            self._owner = owner
            self._desired_mode = (
                CameraState.PAUSED_FOR_BROWSER_ENROLL
                if owner == "browser_enroll"
                else CameraState.PAUSED_FOR_BROWSER_MONITOR
            )
            self._latest_raw_frame = None
            self._latest_annotated_frame = None
            self._error_code = CameraErrorCode.NONE
            self._error_message = ""
            self._wakeup_event.set()

        # Wait synchronously for worker thread to finish cap.release()
        released = self._backend_released_event.wait(timeout=timeout)
        if not released:
            return {
                "success": False,
                "error_code": CameraErrorCode.CAMERA_IN_USE,
                "error": "Timed out waiting for backend camera capture to release.",
                "status": self.get_status(),
            }

        return {
            "success": True,
            "previous_owner": prev_owner,
            "status": self.get_status(),
        }

    def release_from_browser(self, owner="browser_enroll", resume_mode=None):
        """
        Called after browser stops all MediaStreamTracks.
        Restores previous monitoring mode (e.g., backend CCTV or browser monitor).
        """
        with self._lock:
            prev_owner = None
            if self._previous_owner_stack:
                prev_owner = self._previous_owner_stack.pop()

            target_owner = resume_mode or prev_owner or "backend_monitor"
            if target_owner == owner:
                target_owner = "backend_monitor"

            self._owner = target_owner
            if target_owner == "browser_monitor":
                self._desired_mode = CameraState.PAUSED_FOR_BROWSER_MONITOR
            elif target_owner == "backend_enroll":
                self._desired_mode = CameraState.ENROLLMENT
            else:
                self._owner = "backend_monitor"
                self._desired_mode = CameraState.MONITORING
                self._error_code = CameraErrorCode.NONE
                self._error_message = ""
                self._last_reconnect_attempt = 0.0

            self._wakeup_event.set()

        return {
            "success": True,
            "resumed_owner": self._owner,
            "status": self.get_status(),
        }

    def acquire_for_backend_enrollment(self, timeout=5.0):
        """
        Switches the backend CameraManager to ENROLLMENT mode (serving clean frames
        from the single backend VideoCapture instance without running attendance logging).
        """
        with self._lock:
            prev_owner = self._owner
            if prev_owner != "backend_enroll":
                self._previous_owner_stack.append(prev_owner)
            self._owner = "backend_enroll"
            self._desired_mode = CameraState.ENROLLMENT
            self._error_code = CameraErrorCode.NONE
            self._error_message = ""
            self._last_reconnect_attempt = 0.0
            self._frame_ready_event.clear()
            self._wakeup_event.set()

        # Wait for backend camera to open and yield at least one frame
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            st = self.get_status()
            if st["state"] == CameraState.ENROLLMENT and st["has_frame"]:
                return {"success": True, "status": st}
            if st["state"] == CameraState.ERROR:
                return {
                    "success": False,
                    "error_code": st["error_code"],
                    "error": st["error_message"],
                    "status": st,
                }
            self._frame_ready_event.wait(timeout=0.1)

        st = self.get_status()
        if st["has_frame"]:
            return {"success": True, "status": st}
        return {
            "success": False,
            "error_code": st["error_code"] or CameraErrorCode.CAMERA_NOT_FOUND,
            "error": st["error_message"] or "Backend camera did not become ready in time.",
            "status": st,
        }

    def release_backend_enrollment(self, resume_mode=None):
        return self.release_from_browser(owner="backend_enroll", resume_mode=resume_mode)

    def get_latest_annotated_frame(self):
        with self._lock:
            if self._latest_annotated_frame is not None:
                return self._latest_annotated_frame.copy(), self._state, self._error_message
            return None, self._state, self._error_message

    def get_latest_raw_frame(self):
        with self._lock:
            if self._latest_raw_frame is not None:
                return self._latest_raw_frame.copy(), self._state, self._error_message
            return None, self._state, self._error_message

    def render_status_placeholder(self, mode="monitor"):
        """Builds an informative placeholder JPEG frame for MJPEG stream when no live frame is available."""
        with self._lock:
            state = self._state
            err_code = self._error_code
            err_msg = self._error_message
            source = self._source_str

        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (18, 24, 38)

        if state == CameraState.PAUSED_FOR_BROWSER_ENROLL:
            title = "CAMERA PAUSED FOR STUDENT ENROLLMENT"
            sub = "Browser registration camera has exclusive hardware access."
            color = (99, 179, 237)
        elif state == CameraState.PAUSED_FOR_BROWSER_MONITOR:
            title = "LAPTOP BROWSER WEBCAM ACTIVE"
            sub = "Backend stream paused to avoid hardware conflict."
            color = (72, 187, 120)
        elif state == CameraState.ERROR:
            title = f"CAMERA ERROR: {err_code}"
            sub = err_msg[:72] if err_msg else f"Failed to access source '{source}'."
            color = (90, 90, 245)
        elif state == CameraState.CONNECTING:
            title = f"CONNECTING TO CAMERA ({source})..."
            sub = "Initializing video stream safely..."
            color = (230, 190, 80)
        else:
            title = f"CAMERA IDLE ({source})"
            sub = "Waiting for camera activation..."
            color = (180, 190, 210)

        cv2.putText(img, title, (36, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2)
        cv2.putText(img, sub, (36, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 210, 225), 1)
        return img

    # ---------------- Internal Worker Methods ----------------

    def _create_capture(self, norm_src):
        if isinstance(norm_src, int):
            # On Windows, CAP_DSHOW releases device handles promptly on cap.release()
            if os.name == "nt":
                cap = cv2.VideoCapture(norm_src, cv2.CAP_DSHOW)
                if cap is not None and cap.isOpened():
                    return cap
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
            return cv2.VideoCapture(norm_src)

        # Network / RTSP / HTTP stream: set bounded ffmpeg timeouts (5 seconds)
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
        cap = cv2.VideoCapture(norm_src, cv2.CAP_FFMPEG)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return cv2.VideoCapture(norm_src)

    def _classify_open_failure(self, source_str, norm_src, opened=False):
        if isinstance(norm_src, int) or str(source_str).startswith("/dev/video"):
            if opened:
                return CameraErrorCode.CAMERA_IN_USE, f"Camera index {source_str} opened but returned no frames (possibly in use by another app or disconnected)."
            return CameraErrorCode.CAMERA_NOT_FOUND, f"Camera index {source_str} could not be opened. Check connection, permissions, or whether another application is using it."
        return CameraErrorCode.RTSP_CONNECTION_FAILED, f"Failed to connect to stream '{source_str}'. Verify URL, credentials, and network reachability."

    def _close_cap(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._resolution = None
        self._fps = 0.0
        self._backend_released_event.set()

    def _worker_loop(self):
        self._force_reopen = False
        last_fps_ts = time.monotonic()
        fps_frames = 0

        while True:
            with self._lock:
                if not self._running:
                    self._close_cap()
                    self._state = CameraState.IDLE
                    break

                desired = self._desired_mode
                source_str = self._source_str
                force_reopen = getattr(self, "_force_reopen", False)
                if force_reopen:
                    self._force_reopen = False

            # If browser owns camera or manager is idle, release cap immediately and wait
            if desired in (
                CameraState.IDLE,
                CameraState.PAUSED_FOR_BROWSER_ENROLL,
                CameraState.PAUSED_FOR_BROWSER_MONITOR,
            ):
                with self._lock:
                    if self._cap is not None or not self._backend_released_event.is_set():
                        self._close_cap()
                    self._state = desired
                self._wakeup_event.wait(timeout=0.25)
                self._wakeup_event.clear()
                continue

            # Backend wants to own camera (MONITORING or ENROLLMENT)
            if force_reopen:
                with self._lock:
                    self._close_cap()

            if self._cap is None or not self._cap.isOpened():
                now_m = time.monotonic()
                with self._lock:
                    # Backoff between failed reconnect attempts (2.0s) unless source changed
                    if self._error_code != CameraErrorCode.NONE and (now_m - self._last_reconnect_attempt) < 2.0:
                        wait_left = max(0.05, 2.0 - (now_m - self._last_reconnect_attempt))
                        should_wait = True
                    else:
                        should_wait = False
                        self._last_reconnect_attempt = now_m
                        self._state = CameraState.CONNECTING

                if should_wait:
                    self._wakeup_event.wait(timeout=wait_left)
                    self._wakeup_event.clear()
                    continue

                valid, norm_src, err_code, err_msg = validate_camera_source(source_str)
                if not valid:
                    with self._lock:
                        self._close_cap()
                        self._error_code = err_code
                        self._error_message = err_msg
                        self._state = CameraState.ERROR
                    self._wakeup_event.wait(timeout=0.5)
                    self._wakeup_event.clear()
                    continue

                # Re-check desired mode before blocking open
                with self._lock:
                    if self._desired_mode not in (CameraState.MONITORING, CameraState.ENROLLMENT):
                        continue
                    self._backend_released_event.clear()

                cap = self._create_capture(norm_src)

                # Re-check if browser requested release while _create_capture was running!
                with self._lock:
                    if self._desired_mode not in (CameraState.MONITORING, CameraState.ENROLLMENT) or not self._running:
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception:
                                pass
                        self._cap = None
                        self._backend_released_event.set()
                        continue

                    if cap is None or not cap.isOpened():
                        code, msg = self._classify_open_failure(source_str, norm_src)
                        self._cap = None
                        self._backend_released_event.set()
                        self._error_code = code
                        self._error_message = msg
                        self._state = CameraState.ERROR
                        continue

                    self._cap = cap
                    self._consecutive_read_failures = 0
                    self._error_code = CameraErrorCode.NONE
                    self._error_message = ""
                    self._state = self._desired_mode

            # Read next frame without holding self._lock across cap.read()
            ret, frame = False, None
            try:
                ret, frame = self._cap.read()
            except Exception as e:
                ret = False
                frame = None
                print(f"[CAMERA] Read exception: {e}")

            if not ret or frame is None:
                with self._lock:
                    self._consecutive_read_failures += 1
                    # After ~40 consecutive failures (~2s), classify as disconnected and release cleanly
                    if self._consecutive_read_failures >= 40:
                        self._close_cap()
                        if is_local_camera_source(source_str):
                            self._error_code = CameraErrorCode.CAMERA_DISCONNECTED
                            self._error_message = f"Camera '{source_str}' disconnected or stopped sending frames."
                        else:
                            self._error_code = CameraErrorCode.RTSP_CONNECTION_FAILED
                            self._error_message = f"Stream '{source_str}' lost connection."
                        self._state = CameraState.ERROR
                time.sleep(0.05)
                continue

            with self._lock:
                self._consecutive_read_failures = 0
                self._error_code = CameraErrorCode.NONE
                self._error_message = ""
                mode_now = self._desired_mode
                if mode_now not in (CameraState.MONITORING, CameraState.ENROLLMENT):
                    # Mode switched while reading
                    continue
                self._state = mode_now
                rec_enabled = self._recording_enabled
                rec_subject = self._recording_subject

            # Standardize large frames for fast inference while preserving aspect ratio
            if frame.shape[1] > 960:
                new_h = int(frame.shape[0] * (640.0 / frame.shape[1]))
                frame = cv2.resize(frame, (640, max(1, new_h)))

            raw_copy = frame.copy()
            h, w = raw_copy.shape[:2]

            if mode_now == CameraState.ENROLLMENT:
                # Enrollment mode: keep clean raw frame, optionally draw subtle detection preview only
                annotated = raw_copy.copy()
                if self._frame_processor:
                    try:
                        annotated, _ = self._frame_processor(
                            raw_copy,
                            camera_source="Enrollment Preview",
                            is_recording=False,
                            subject="Enrollment",
                            preview_only=True,
                        )
                    except TypeError:
                        annotated = raw_copy
            else:
                if self._frame_processor:
                    annotated, _ = self._frame_processor(
                        raw_copy,
                        camera_source=self._camera_name_getter(),
                        is_recording=rec_enabled,
                        subject=rec_subject,
                    )
                else:
                    annotated = raw_copy

            fps_frames += 1
            now_m = time.monotonic()
            elapsed = now_m - last_fps_ts
            if elapsed >= 1.0:
                computed_fps = fps_frames / elapsed
                fps_frames = 0
                last_fps_ts = now_m
            else:
                computed_fps = None

            with self._lock:
                self._latest_raw_frame = raw_copy
                self._latest_annotated_frame = annotated
                self._frame_seq += 1
                self._resolution = f"{w}x{h}"
                if computed_fps is not None:
                    self._fps = computed_fps
                self._frame_ready_event.set()

            time.sleep(0.02)
