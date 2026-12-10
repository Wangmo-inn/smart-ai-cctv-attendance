import os
import sys
import time
import shutil
import base64
import tempfile
import threading
import unittest
import numpy as np
import cv2

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

TMP_ROOT = tempfile.mkdtemp(prefix="smart_att_e2e_")
os.environ["DB_PATH"] = os.path.join(TMP_ROOT, "e2e_test.db")
os.environ["ADMIN_INITIAL_PASSWORD"] = "TestAdmin#2026"
os.environ["SECRET_KEY"] = "e2e_test_secret_key_that_is_very_long_and_random_12345"
os.environ["CLOUD_MODE"] = "true"
os.environ["ALLOW_DEV_TOKEN_PREVIEW"] = "true"
os.environ["AUTH_RATE_LIMIT"] = "50"

import db_adapter
import database
import security
import face_engine as fe_module

fe_module.DATASET_PATH = os.path.join(TMP_ROOT, "dataset")
fe_module.TRAINER_PATH = os.path.join(TMP_ROOT, "trainer.yml")
fe_module.LABEL_MAP_PATH = os.path.join(TMP_ROOT, "label_map.json")
os.makedirs(fe_module.DATASET_PATH, exist_ok=True)

import camera_manager as cm_module
import attendance_flusher
attendance_flusher.EXPORTS_DIR = os.path.join(TMP_ROOT, "exports")
os.makedirs(attendance_flusher.EXPORTS_DIR, exist_ok=True)

import server


def make_test_b64_face(seed=0):
    img = np.full((240, 240, 3), 130 + (seed * 8) % 60, dtype=np.uint8)
    cv2.circle(img, (120, 120), 60, (210, 190, 170), -1)
    cv2.circle(img, (100, 105), 8, (40, 40, 40), -1)
    cv2.circle(img, (140, 105), 8, (40, 40, 40), -1)
    cv2.ellipse(img, (120, 145), (20, 10), 0, 0, 180, (80, 50, 50), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")


class FakeCapture:
    active_handles = set()
    lock = threading.Lock()

    def __init__(self, src):
        self.src = src
        with FakeCapture.lock:
            if src in FakeCapture.active_handles:
                raise RuntimeError(f"Duplicate open on {src}")
            FakeCapture.active_handles.add(src)
        self.opened = True

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.opened:
            return False, None
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        time.sleep(0.01)
        return True, frame

    def release(self):
        if self.opened:
            self.opened = False
            with FakeCapture.lock:
                FakeCapture.active_handles.discard(self.src)


class FullSystemE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.init_db()
        cls.admin_client = server.app.test_client()
        cls.teacher_client = server.app.test_client()
        cls.student_client = server.app.test_client()
        cls.anon_client = server.app.test_client()

    @classmethod
    def tearDownClass(cls):
        try:
            server.camera_manager.stop()
        except Exception:
            pass
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    def _signin(self, client, identifier, password):
        r = client.post("/api/auth/signin", json={"identifier": identifier, "password": password})
        return r, (r.get_json() or {})

    def test_01_health_and_postgres_sql_translator(self):
        r = self.anon_client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "ok")
        self.assertTrue(r.get_json()["cloud_mode"])

        pg_sql = db_adapter._translate_qmarks_to_percent_s("SELECT * FROM users WHERE note = 'why?' AND id = ? AND role = ?")
        self.assertEqual(pg_sql, "SELECT * FROM users WHERE note = 'why?' AND id = %s AND role = %s")

    def test_02_unauthenticated_and_self_admin_blocked(self):
        self.assertEqual(self.anon_client.get("/api/students").status_code, 401)
        self.assertEqual(self.anon_client.get("/api/admin/teachers").status_code, 401)

        # Attempt self-assigning admin role during teacher/student signup
        r = self.anon_client.post("/api/auth/register/student", json={
            "full_name": "Evil Hacker",
            "roll_number": "HACK1",
            "email": "hack@evil.com",
            "password": "password123",
            "role": "admin"
        })
        self.assertEqual(r.status_code, 403)

    def test_03_complete_multi_role_workflow(self):
        # 1. Admin Login
        r_adm, adm_data = self._signin(self.admin_client, "admin", "TestAdmin#2026")
        self.assertEqual(r_adm.status_code, 200, adm_data)
        self.assertEqual(adm_data["user"]["role"], "admin")
        adm_csrf = {"X-CSRF-Token": adm_data["csrf_token"]}

        # Verify CSRF enforcement on authenticated mutation
        r_no_csrf = self.admin_client.post("/api/admin/subjects", json={"name": "NoCSRFSubject"})
        self.assertEqual(r_no_csrf.status_code, 403)
        self.assertEqual(r_no_csrf.get_json()["error_code"], "CSRF_INVALID")

        # 2. Teacher Self-Registration -> Pending Approval
        r_treg = self.anon_client.post("/api/auth/register/teacher", json={
            "full_name": "Prof. Alan Turing",
            "email": "alan@college.edu",
            "phone": "9998887776",
            "employee_id": "EMP-42",
            "department": "Computer Science",
            "password": "TeacherPass#1",
            "confirm_password": "TeacherPass#1"
        })
        self.assertEqual(r_treg.status_code, 201, r_treg.get_json())
        self.assertEqual(r_treg.get_json()["approval_status"], "pending")

        # Duplicate teacher rejected
        r_tdup = self.anon_client.post("/api/auth/register/teacher", json={
            "full_name": "Clone",
            "email": "alan@college.edu",
            "employee_id": "EMP-42",
            "password": "TeacherPass#1",
            "confirm_password": "TeacherPass#1"
        })
        self.assertEqual(r_tdup.status_code, 409)

        # Pending teacher blocked from login
        r_tpend, tpend_data = self._signin(self.teacher_client, "alan@college.edu", "TeacherPass#1")
        self.assertEqual(r_tpend.status_code, 403)
        self.assertEqual(tpend_data["error_code"], "TEACHER_PENDING_APPROVAL")

        # 3. Admin views pending teacher and approves
        teachers = self.admin_client.get("/api/admin/teachers?status=pending").get_json()["teachers"]
        self.assertEqual(len(teachers), 1)
        tid = teachers[0]["id"]
        r_app = self.admin_client.post(f"/api/admin/teachers/{tid}/approve", json={}, headers=adm_csrf)
        self.assertEqual(r_app.status_code, 200)

        # Admin assigns class, subject & timetable to teacher
        self.admin_client.post("/api/admin/assignments", json={
            "teacher_id": tid,
            "class_label": "CS - 2nd Year A (Sem 3)",
            "subject_name": "Machine Learning"
        }, headers=adm_csrf)
        self.admin_client.post("/api/admin/timetable", json={
            "teacher_id": tid,
            "class_label": "CS - 2nd Year A (Sem 3)",
            "subject_name": "Machine Learning",
            "day_of_week": "Daily",
            "start_time": "10:00",
            "end_time": "11:00",
            "room": "CS-Lab-2"
        }, headers=adm_csrf)

        # 4. Approved Teacher Login & Scoped Dashboard
        r_tlog, tlog_data = self._signin(self.teacher_client, "alan@college.edu", "TeacherPass#1")
        self.assertEqual(r_tlog.status_code, 200, tlog_data)
        self.assertEqual(tlog_data["user"]["role"], "teacher")
        tch_csrf = {"X-CSRF-Token": tlog_data["csrf_token"]}

        # Teacher blocked from Admin routes
        self.assertEqual(self.teacher_client.get("/api/admin/users").status_code, 403)
        self.assertEqual(self.teacher_client.get("/api/settings").status_code, 403)

        ov = self.teacher_client.get("/api/teacher/overview").get_json()
        self.assertEqual(ov["assigned_subjects"], ["Machine Learning"])
        self.assertEqual(ov["assigned_classes"], ["CS - 2nd Year A (Sem 3)"])
        self.assertEqual(len(ov["timetable"]), 1)

        # 5. Student Self-Registration (plus another student enrolled by Admin with 5 face samples)
        r_sreg = self.anon_client.post("/api/auth/register/student", json={
            "full_name": "Grace Hopper",
            "roll_number": "CS-101",
            "email": "grace@college.edu",
            "phone": "8887776665",
            "department": "Computer Science",
            "semester": "Sem 3",
            "password": "StudentPass#1",
            "confirm_password": "StudentPass#1"
        })
        self.assertEqual(r_sreg.status_code, 201, r_sreg.get_json())

        # Duplicate student email/roll rejected
        r_sdup = self.anon_client.post("/api/auth/register/student", json={
            "full_name": "Grace 2",
            "roll_number": "CS-101",
            "email": "grace@college.edu",
            "password": "StudentPass#1",
            "confirm_password": "StudentPass#1"
        })
        self.assertEqual(r_sdup.status_code, 409)

        # Admin enrolls 5 biometric samples for CS-101 (updating existing record) & second student CS-102
        photos_5 = [make_test_b64_face(i) for i in range(5)]
        r_enr1 = self.admin_client.post("/api/students", json={
            "student_id": "CS-101",
            "name": "Grace Hopper",
            "department": "Computer Science",
            "year": "2nd Year",
            "division": "A",
            "semester": "Sem 3",
            "subjects": ["Machine Learning"],
            "photos": photos_5,
            "allow_update": True
        }, headers=adm_csrf)
        self.assertEqual(r_enr1.status_code, 200, r_enr1.get_json())

        r_enr2 = self.admin_client.post("/api/students", json={
            "student_id": "CS-102",
            "name": "Ada Lovelace",
            "department": "Computer Science",
            "year": "2nd Year",
            "division": "A",
            "semester": "Sem 3",
            "subjects": ["Operating Systems"],
            "photos": photos_5
        }, headers=adm_csrf)
        self.assertEqual(r_enr2.status_code, 200)

        # 6. Teacher blocked from starting unassigned subject, allowed for assigned subject
        r_bad_sess = self.teacher_client.post("/api/session/toggle", json={
            "action": "start",
            "subject": "Operating Systems",
            "class_label": "CS - 2nd Year A (Sem 3)"
        }, headers=tch_csrf)
        self.assertEqual(r_bad_sess.status_code, 403)

        r_good_sess = self.teacher_client.post("/api/session/toggle", json={
            "action": "start",
            "subject": "Machine Learning",
            "class_label": "CS - 2nd Year A (Sem 3)"
        }, headers=tch_csrf)
        self.assertEqual(r_good_sess.status_code, 200)
        self.assertTrue(r_good_sess.get_json()["session"]["is_recording"])

        # Teacher marks manual attendance for CS-101 and Admin marks CS-102 in Operating Systems
        r_mark1 = self.teacher_client.post("/api/attendance/mark_manual", json={
            "student_id": "CS-101",
            "subject": "Machine Learning"
        }, headers=tch_csrf)
        self.assertEqual(r_mark1.status_code, 200)

        # Test browser frame recognition API
        r_rec = self.teacher_client.post("/api/recognize_frame", json={
            "image": photos_5[0],
            "camera_name": "Browser Webcam"
        }, headers=tch_csrf)
        self.assertEqual(r_rec.status_code, 200)
        self.assertIn("annotated_image", r_rec.get_json())

        # Pause, Resume, Stop session
        self.assertEqual(self.teacher_client.post("/api/session/toggle", json={"action": "pause", "subject": "Machine Learning"}, headers=tch_csrf).get_json()["session"]["status"], "paused")
        self.assertEqual(self.teacher_client.post("/api/session/toggle", json={"action": "resume", "subject": "Machine Learning"}, headers=tch_csrf).get_json()["session"]["status"], "active")
        self.assertEqual(self.teacher_client.post("/api/session/toggle", json={"action": "stop", "subject": "Machine Learning"}, headers=tch_csrf).get_json()["session"]["status"], "stopped")

        # Admin marks CS-102 in Operating Systems
        self.admin_client.post("/api/attendance/mark_manual", json={"student_id": "CS-102", "subject": "Operating Systems"}, headers=adm_csrf)

        # 7. Student Login & Strict Isolation
        r_slog, slog_data = self._signin(self.student_client, "CS-101", "StudentPass#1")
        self.assertEqual(r_slog.status_code, 200, slog_data)
        self.assertEqual(slog_data["user"]["role"], "student")

        # Student blocked from teacher/admin endpoints
        self.assertEqual(self.student_client.get("/api/students").status_code, 403)
        self.assertEqual(self.student_client.get("/api/teacher/overview").status_code, 403)
        self.assertEqual(self.student_client.get("/api/admin/users").status_code, 403)

        stu_dash = self.student_client.get("/api/student/dashboard").get_json()
        self.assertEqual(stu_dash["summary"]["today_status"], "Present")
        self.assertTrue(all(h["student_id"] == "CS-101" for h in stu_dash["summary"]["history"]))

        # Even if student passes student_id=CS-102 in query params, server returns ONLY CS-101
        logs_attempt = self.student_client.get("/api/attendance/logs?student_id=CS-102").get_json()["logs"]
        self.assertTrue(all(l["student_id"] == "CS-101" for l in logs_attempt))

        # 8. Admin views ALL reports & exports Excel
        all_logs = self.admin_client.get("/api/attendance/logs").get_json()["logs"]
        self.assertTrue(any(l["student_id"] == "CS-101" for l in all_logs))
        self.assertTrue(any(l["student_id"] == "CS-102" for l in all_logs))

        r_xls = self.admin_client.get("/api/attendance/export_excel?subject=Machine%20Learning")
        self.assertEqual(r_xls.status_code, 200)
        self.assertGreater(len(r_xls.data), 1000)
        r_xls.close()

        # 9. Campus CCTV Gateway token auth (RTSP URL never exposed in GET /api/cameras)
        gw_res = self.admin_client.post("/api/admin/cameras", json={
            "name": "Block-A CCTV",
            "location": "Block A",
            "source_type": "campus_agent",
            "private_source_url": "rtsp://admin:SuperSecretPass@10.0.0.50:554/stream1"
        }, headers=adm_csrf).get_json()
        self.assertTrue(gw_res["success"])
        gw_token = gw_res["gateway_token"]

        safe_cams = self.teacher_client.get("/api/cameras").get_json()["cameras"]
        self.assertNotIn("SuperSecretPass", str(safe_cams))
        self.assertNotIn("private_source_url", str(safe_cams))

        r_gw_push = self.anon_client.post("/api/gateway/frame", json={"image": photos_5[0]}, headers={"X-Gateway-Token": gw_token})
        self.assertEqual(r_gw_push.status_code, 200)
        self.assertEqual(r_gw_push.get_json()["gateway"], "Block-A CCTV")

    def test_04_email_verify_password_reset_and_rate_limit(self):
        r_s = self.anon_client.post("/api/auth/register/student", json={
            "full_name": "Reset User",
            "roll_number": "CS-909",
            "email": "reset@college.edu",
            "password": "OldPassword1",
            "confirm_password": "OldPassword1"
        })
        self.assertEqual(r_s.status_code, 201)
        vtok = r_s.get_json()["verification_token"]
        self.assertEqual(self.anon_client.post("/api/auth/verify-email", json={"token": vtok}).status_code, 200)

        r_fp = self.anon_client.post("/api/auth/forgot-password", json={"email": "reset@college.edu"})
        rtok = r_fp.get_json()["reset_token"]
        self.assertEqual(self.anon_client.post("/api/auth/reset-password", json={"token": rtok, "new_password": "NewPassword9"}).status_code, 200)

        r_login, _ = self._signin(self.anon_client, "reset@college.edu", "NewPassword9")
        self.assertEqual(r_login.status_code, 200)

        # Rate limiter check
        security.auth_rate_limiter.max_requests = 3
        security.auth_rate_limiter.reset()
        for _ in range(3):
            self.anon_client.post("/api/auth/signin", json={"identifier": "x", "password": "y"})
        r_429 = self.anon_client.post("/api/auth/signin", json={"identifier": "x", "password": "y"})
        self.assertEqual(r_429.status_code, 429)
        security.auth_rate_limiter.max_requests = 50
        security.auth_rate_limiter.reset()

    def test_05_camera_manager_and_db_face_hydration(self):
        FakeCapture.active_handles.clear()
        mgr = cm_module.CameraManager(initial_source="0")
        mgr._create_capture = lambda src: FakeCapture(src)
        mgr.start()
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not mgr.get_status()["has_frame"]:
                time.sleep(0.02)
            res = mgr.acquire_for_browser("browser_enroll", timeout=3.0)
            self.assertTrue(res["success"])
            self.assertNotIn(0, FakeCapture.active_handles)
            mgr.release_from_browser("browser_enroll")
        finally:
            mgr.stop()

        # Verify durable face_samples DB hydration restores wiped dataset folder
        shutil.rmtree(fe_module.DATASET_PATH, ignore_errors=True)
        os.makedirs(fe_module.DATASET_PATH, exist_ok=True)
        restored = fe_module.face_engine.hydrate_dataset_from_db()
        self.assertGreaterEqual(restored, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
