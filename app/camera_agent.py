"""
Campus CCTV Camera Gateway Agent
--------------------------------
Runs on a local campus PC or NVR gateway that has LAN access to private RTSP/USB CCTV cameras.
Keeps RTSP URLs and camera passwords strictly on the local LAN (never exposed in browser JS),
and pushes JPEG frames securely over HTTPS to the hosted Smart Attendance backend.

Usage:
  set BACKEND_URL=https://your-app.onrender.com
  set GATEWAY_TOKEN=<token_generated_in_admin_portal>
  set CAMERA_SOURCE=rtsp://user:pass@192.168.1.100:554/stream1
  python app/camera_agent.py
"""
import os
import sys
import time
import json
import base64
import urllib.request
import urllib.error
import cv2

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:5000").rstrip("/")
GATEWAY_TOKEN = os.getenv("GATEWAY_TOKEN", "").strip()
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "0").strip()
FPS_LIMIT = float(os.getenv("AGENT_FPS", "4.0"))


def main():
    if not GATEWAY_TOKEN:
        print("[AGENT ERROR] GATEWAY_TOKEN environment variable is required.")
        sys.exit(1)

    src = int(CAMERA_SOURCE) if CAMERA_SOURCE.isdigit() else CAMERA_SOURCE
    print(f"[AGENT] Connecting to local camera source...")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("[AGENT ERROR] Unable to open local camera source.")
        sys.exit(1)

    endpoint = f"{BACKEND_URL}/api/gateway/frame"
    interval = 1.0 / max(0.5, FPS_LIMIT)
    print(f"[AGENT] Streaming frames to {endpoint} at up to {FPS_LIMIT} FPS.")

    try:
        while True:
            t0 = time.monotonic()
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.2)
                continue

            if frame.shape[1] > 640:
                h = int(frame.shape[0] * (640.0 / frame.shape[1]))
                frame = cv2.resize(frame, (640, max(1, h)))

            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok:
                continue

            payload = json.dumps({
                "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            }).encode("utf-8")

            req = urllib.request.Request(
                endpoint,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "X-Gateway-Token": GATEWAY_TOKEN,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=8) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    if res.get("detected"):
                        names = [d["student_name"] for d in res["detected"] if d.get("is_recognized")]
                        if names:
                            print(f"[AGENT] Recognized: {names}")
            except urllib.error.HTTPError as e:
                print(f"[AGENT WARN] Backend HTTP {e.code}")
            except Exception as e:
                print(f"[AGENT WARN] Push failed: {e}")

            dt = time.monotonic() - t0
            if dt < interval:
                time.sleep(interval - dt)
    except KeyboardInterrupt:
        print("\n[AGENT] Stopped by user.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
