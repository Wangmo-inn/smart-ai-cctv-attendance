import os
import sys
import time
import base64
import threading
import datetime
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, send_file, session, g

from db_adapter import is_postgres
from database import (
    init_db,
    authenticate_user_detailed,
    register_teacher_account,
    register_student_account,
    get_user_by_email,
    mark_email_verified,
    update_user_password,
    create_auth_token,
    consume_auth_token,
    get_teacher_approvals,
    review_teacher_approval,
    get_all_users,
    update_user_status,
    get_departments,
    add_department,
    get_classes,
    add_class,
    get_subjects_full,
    add_subject_record,
    assign_teacher_subject,
    remove_teacher_assignment,
    get_teacher_assignments,
    add_timetable_entry,
    get_timetable,
    delete_timetable_entry,
    get_camera_gateways_safe,
    register_camera_gateway,
    verify_gateway_token,
    get_all_students,
    get_student_by_id,
    check_student_id_exists,
    add_student,
    update_student,
    delete_student,
    create_or_update_attendance_session,
    get_active_attendance_session,
    log_student_attendance,
    get_attendance_logs,
    get_recent_attendance,
    get_student_personal_summary,
    get_dashboard_stats,
    get_distinct_subjects,
    get_setting,
    set_setting,
)

# Initialize database schema BEFORE importing modules (like face_engine) that query tables on startup
init_db()

from security import (
    is_production_env,
    get_runtime_secret_key,
    auth_rate_limiter,
    rate_limit_auth,
    get_or_create_csrf_token,
    validate_csrf_for_request,
    login_required,
    roles_required,
    get_teacher_scope,
    send_auth_email,
)
from camera_manager import CameraManager, CameraState, CameraErrorCode
from face_engine import face_engine, face_cascade
from attendance_flusher import (
    calculate_monthly_summary,
    export_monthly_excel,
    flush_old_attendance_records,
    get_monthly_archives,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(EXPORTS_DIR, exist_ok=True)


def is_cloud_mode():
    return bool(
        os.getenv("CLOUD_MODE", "").lower() == "true"
        or os.getenv("RENDER")
        or os.getenv("RAILWAY_ENVIRONMENT")
        or os.getenv("FLY_APP_NAME")
    )


app = Flask(__name__, template_folder=TEMPLATES_DIR, static_folder=STATIC_DIR)
app.secret_key = get_runtime_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")
app.config["SESSION_COOKIE_SECURE"] = is_production_env()
app.config["PERMANENT_SESSION_LIFETIME"] = datetime.timedelta(hours=12)

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]


@app.after_request
def add_security_and_cors_headers(response):
    origin = request.headers.get("Origin", "")
    if ALLOWED_ORIGINS:
        if origin in ALLOWED_ORIGINS or "*" in ALLOWED_ORIGINS:
            response.headers["Access-Control-Allow-Origin"] = origin or "*"
            response.headers["Access-Control-Allow-Credentials"] = "true"
    elif origin:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Credentials"] = "true"
    else:
        response.headers["Access-Control-Allow-Origin"] = "*"

    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-CSRF-Token, X-Gateway-Token, X-Requested-With"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


@app.before_request
def handle_preflight_and_csrf():
    if request.method == "OPTIONS":
        return Response(status=204)
    if not validate_csrf_for_request():
        return jsonify({
            "success": False,
            "error_code": "CSRF_INVALID",
            "error": "Invalid or missing CSRF token. Refresh the page and try again."
        }), 403


# Active Session State (synchronized with DB `attendance_sessions`)
recording_session_lock = threading.Lock()
_active_db_session = get_active_attendance_session()
recording_session = {
    "id": _active_db_session["id"] if _active_db_session else None,
    "status": _active_db_session["status"] if _active_db_session else "stopped",
    "is_recording": bool(_active_db_session and _active_db_session["status"] == "active"),
    "subject": _active_db_session["subject"] if _active_db_session else "General",
    "class_label": _active_db_session.get("class_label", "All Classes") if _active_db_session else "All Classes",
    "teacher_id": _active_db_session.get("teacher_id") if _active_db_session else None,
    "camera_source": _active_db_session.get("camera_source", "Browser Webcam") if _active_db_session else "Browser Webcam",
    "started_at": _active_db_session["started_at"] if _active_db_session else None,
}

# Campus Gateway latest frames (never exposes RTSP credentials to browser)
gateway_frames_lock = threading.Lock()
gateway_latest_frames = {}  # {gateway_id: {"frame": np.ndarray, "ts": float}}

# Camera Manager (local webcam/RTSP only runs automatically when not in headless cloud mode)
_db_cam_url = get_setting("camera_url", "")
_env_cam_url = os.getenv("CAMERA_URL", "")
initial_camera_url = _db_cam_url if _db_cam_url else (_env_cam_url if _env_cam_url else "0")

camera_manager = CameraManager(
    initial_source=initial_camera_url,
    camera_name_getter=lambda: get_setting("camera_name", "Primary CCTV / Webcam"),
    frame_processor=face_engine.process_frame,
)

if not is_cloud_mode() and os.getenv("DISABLE_AUTO_CAMERA", "").lower() != "true":
    # Start local camera worker only in non-cloud environments
    if os.getenv("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
        if __name__ != "__main__":
            camera_manager.start()


def generate_mjpeg_stream(enrollment_mode=False):
    while True:
        frame = None
        if not enrollment_mode:
            # Prefer latest campus gateway frame if one pushed recently (< 5s)
            with gateway_frames_lock:
                for gdata in gateway_latest_frames.values():
                    if time.monotonic() - gdata["ts"] < 5.0:
                        frame = gdata["frame"].copy()
                        break

        if frame is None:
            if enrollment_mode:
                frame, _, _ = camera_manager.get_latest_raw_frame()
                if frame is not None and face_cascade is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))
                    for (x, y, w, h) in faces:
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (99, 102, 241), 2)
                        cv2.putText(frame, "Face Ready", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (129, 140, 248), 2)
            else:
                frame, _, _ = camera_manager.get_latest_annotated_frame()

        if frame is None:
            if is_cloud_mode():
                img = np.zeros((360, 640, 3), dtype=np.uint8)
                img[:] = (18, 24, 38)
                cv2.putText(img, "CLOUD MODE: USE BROWSER WEBCAM", (75, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (99, 179, 237), 2)
                cv2.putText(img, "Or connect Campus CCTV Gateway Agent via HTTPS.", (70, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 210, 225), 1)
                frame = img
            else:
                frame = camera_manager.render_status_placeholder(mode="enroll" if enrollment_mode else "monitor")

        ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.05)


# ----------------- Health & Public Metadata -----------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    try:
        stats = get_dashboard_stats()
        return jsonify({
            "status": "ok",
            "database": "postgresql" if is_postgres() else "sqlite",
            "cloud_mode": is_cloud_mode(),
            "model_trained": face_engine.is_model_trained,
            "total_students": stats["total_students"],
        }), 200
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route('/api/public/metadata', methods=['GET'])
def public_metadata():
    """Safe non-PII metadata needed by landing page registration forms."""
    return jsonify({
        "success": True,
        "cloud_mode": is_cloud_mode(),
        "departments": [d["name"] for d in get_departments()],
        "semesters": ["Sem 1", "Sem 2", "Sem 3", "Sem 4", "Sem 5", "Sem 6", "Sem 7", "Sem 8"],
        "required_samples": int(get_setting("required_samples", "5")),
    })


# ----------------- Authentication & Security Routes -----------------

@app.route('/api/auth/csrf', methods=['GET'])
def get_csrf():
    return jsonify({"success": True, "csrf_token": get_or_create_csrf_token()})


@app.route('/api/signin', methods=['POST', 'OPTIONS'])
@app.route('/api/auth/signin', methods=['POST', 'OPTIONS'])
@rate_limit_auth("signin")
def signin():
    data = request.get_json(force=True, silent=True) or {}
    identifier = (data.get("identifier") or data.get("email") or data.get("username") or "").strip()
    password = data.get("password", "")

    res = authenticate_user_detailed(identifier, password)
    if not res.get("ok"):
        status_code = 403 if res.get("code") in ("TEACHER_PENDING_APPROVAL", "ACCOUNT_DISABLED") else 401
        return jsonify({
            "success": False,
            "error_code": res.get("code"),
            "error": res.get("error"),
        }), status_code

    user = res["user"]
    session.clear()
    session.permanent = True
    session["user_id"] = user["id"]
    session["user"] = user
    csrf_tok = get_or_create_csrf_token()

    return jsonify({
        "success": True,
        "message": "Login successful",
        "csrf_token": csrf_tok,
        "redirect_role": user["role"],
        "user": user,
    })


@app.route('/api/auth/register/teacher', methods=['POST', 'OPTIONS'])
@rate_limit_auth("register_teacher")
def register_teacher():
    data = request.get_json(force=True, silent=True) or {}
    # Never allow client to assign admin role
    if str(data.get("role", "")).lower() == "admin" or str(data.get("userType", "")).lower() == "admin":
        return jsonify({"success": False, "error": "Self-assignment of admin role is forbidden."}), 403

    full_name = (data.get("full_name") or data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    phone = (data.get("phone") or data.get("phone_number") or "").strip()
    employee_id = (data.get("employee_id") or data.get("employeeId") or "").strip()
    department = (data.get("department") or "Computer Science").strip()
    password = data.get("password", "")
    confirm_password = data.get("confirm_password", password)

    if password != confirm_password:
        return jsonify({"success": False, "error": "Passwords do not match."}), 400

    res = register_teacher_account(full_name, email, phone, employee_id, department, password, auto_approve=False)
    if not res.get("success"):
        return jsonify(res), (409 if res.get("duplicate") else 400)

    verify_tok = create_auth_token(res["user_id"], "email_verify", ttl_minutes=1440)
    send_auth_email(
        email,
        "Verify your Teacher Account - Smart Attendance AI",
        f"Hello {full_name},\n\nYour teacher account is registered and awaiting Admin approval.\nVerification token: {verify_tok}\n"
    )

    payload = {
        "success": True,
        "approval_status": "pending",
        "message": "Teacher registration submitted! Your account is pending Admin approval before you can log in.",
    }
    if os.getenv("ALLOW_DEV_TOKEN_PREVIEW", "").lower() == "true":
        payload["verification_token"] = verify_tok
    return jsonify(payload), 201


@app.route('/api/auth/register/student', methods=['POST', 'OPTIONS'])
@rate_limit_auth("register_student")
def register_student_self():
    data = request.get_json(force=True, silent=True) or {}
    if str(data.get("role", "")).lower() == "admin" or str(data.get("userType", "")).lower() == "admin":
        return jsonify({"success": False, "error": "Self-assignment of admin role is forbidden."}), 403

    full_name = (data.get("full_name") or data.get("name") or "").strip()
    roll_number = (data.get("roll_number") or data.get("student_id") or data.get("studentId") or "").strip()
    email = (data.get("email") or "").strip().lower()
    phone = (data.get("phone") or data.get("phone_number") or "").strip()
    department = (data.get("department") or "Computer Science").strip()
    semester = (data.get("semester") or "Sem 1").strip()
    year = (data.get("year") or "1st Year").strip()
    division = (data.get("division") or "A").strip()
    password = data.get("password", "")
    confirm_password = data.get("confirm_password", password)

    if password != confirm_password:
        return jsonify({"success": False, "error": "Passwords do not match."}), 400

    res = register_student_account(full_name, roll_number, email, phone, department, semester, password, year=year, division=division)
    if not res.get("success"):
        return jsonify(res), (409 if res.get("duplicate") else 400)

    verify_tok = create_auth_token(res["user_id"], "email_verify", ttl_minutes=1440)
    send_auth_email(
        email,
        "Welcome to Smart Attendance AI",
        f"Hello {full_name},\n\nYour student account ({roll_number}) is active.\nVerification token: {verify_tok}\n"
    )

    payload = {
        "success": True,
        "student_id": res["student_id"],
        "message": f"Student account created for '{full_name}' ({roll_number}). You can now sign in!",
    }
    if os.getenv("ALLOW_DEV_TOKEN_PREVIEW", "").lower() == "true":
        payload["verification_token"] = verify_tok
    return jsonify(payload), 201


@app.route('/api/signup', methods=['POST', 'OPTIONS'])
@app.route('/api/auth/signup', methods=['POST', 'OPTIONS'])
@rate_limit_auth("signup")
def signup_compat():
    data = request.get_json(force=True, silent=True) or {}
    req_role = (data.get("role") or data.get("userType") or "student").lower()
    if req_role == "admin":
        return jsonify({"success": False, "error": "Admin accounts cannot be created via public registration."}), 403
    if req_role == "teacher":
        return register_teacher()
    return register_student_self()


@app.route('/api/auth/verify-email', methods=['POST'])
def verify_email():
    data = request.get_json(force=True, silent=True) or {}
    token = (data.get("token") or "").strip()
    if not token:
        return jsonify({"success": False, "error": "Verification token is required."}), 400
    tok_row = consume_auth_token(token, "email_verify")
    if not tok_row:
        return jsonify({"success": False, "error": "Invalid or expired verification token."}), 400
    mark_email_verified(tok_row["user_id"])
    return jsonify({"success": True, "message": "Email verified successfully."})


@app.route('/api/auth/forgot-password', methods=['POST'])
@rate_limit_auth("forgot_pw")
def forgot_password():
    data = request.get_json(force=True, silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    if not email:
        return jsonify({"success": False, "error": "Email address is required."}), 400

    user = get_user_by_email(email)
    payload = {
        "success": True,
        "message": "If an account exists for that email, password reset instructions have been issued."
    }
    if user:
        reset_tok = create_auth_token(user["id"], "password_reset", ttl_minutes=30)
        send_auth_email(
            email,
            "Password Reset - Smart Attendance AI",
            f"Use this password reset token within 30 minutes:\n\n{reset_tok}\n"
        )
        if os.getenv("ALLOW_DEV_TOKEN_PREVIEW", "").lower() == "true":
            payload["reset_token"] = reset_tok
    return jsonify(payload)


@app.route('/api/auth/reset-password', methods=['POST'])
@rate_limit_auth("reset_pw")
def reset_password():
    data = request.get_json(force=True, silent=True) or {}
    token = (data.get("token") or "").strip()
    new_password = data.get("new_password", "")
    if not token or len(new_password) < 6:
        return jsonify({"success": False, "error": "Valid reset token and new password (min 6 chars) required."}), 400

    tok_row = consume_auth_token(token, "password_reset")
    if not tok_row:
        return jsonify({"success": False, "error": "Invalid or expired reset token."}), 400

    update_user_password(tok_row["user_id"], new_password)
    return jsonify({"success": True, "message": "Password reset successfully. You may now sign in."})


@app.route('/api/auth/me', methods=['GET'])
def get_current_user():
    csrf_tok = get_or_create_csrf_token()
    uid = session.get("user_id")
    if not uid:
        return jsonify({"authenticated": False, "csrf_token": csrf_tok})
    from database import get_user_by_id
    user = get_user_by_id(uid)
    if not user or user.get("status") != "active":
        session.clear()
        return jsonify({"authenticated": False, "csrf_token": get_or_create_csrf_token()})
    return jsonify({"authenticated": True, "user": user, "csrf_token": csrf_tok})


@app.route('/api/logout', methods=['POST', 'OPTIONS'])
@app.route('/api/auth/logout', methods=['POST', 'OPTIONS'])
def logout():
    session.clear()
    return jsonify({"success": True, "message": "Logged out successfully"})


# ----------------- Admin Portal Management APIs -----------------

@app.route('/api/admin/teachers', methods=['GET'])
@roles_required('admin')
def admin_list_teachers():
    status = request.args.get("status")
    return jsonify({"success": True, "teachers": get_teacher_approvals(status=status)})


@app.route('/api/admin/teachers', methods=['POST'])
@roles_required('admin')
def admin_create_teacher():
    data = request.get_json(force=True, silent=True) or {}
    res = register_teacher_account(
        data.get("full_name", ""),
        data.get("email", ""),
        data.get("phone", ""),
        data.get("employee_id", ""),
        data.get("department", "Computer Science"),
        data.get("password", ""),
        auto_approve=True,
    )
    return jsonify(res), (201 if res.get("success") else 400)


@app.route('/api/admin/teachers/<int:teacher_id>/approve', methods=['POST'])
@roles_required('admin')
def admin_approve_teacher(teacher_id):
    data = request.get_json(force=True, silent=True) or {}
    res = review_teacher_approval(teacher_id, "approved", g.current_user["id"], note=data.get("note", ""))
    return jsonify(res), (200 if res.get("success") else 404)


@app.route('/api/admin/teachers/<int:teacher_id>/reject', methods=['POST'])
@roles_required('admin')
def admin_reject_teacher(teacher_id):
    data = request.get_json(force=True, silent=True) or {}
    res = review_teacher_approval(teacher_id, "rejected", g.current_user["id"], note=data.get("note", ""))
    return jsonify(res), (200 if res.get("success") else 404)


@app.route('/api/admin/users', methods=['GET'])
@roles_required('admin')
def admin_list_users():
    return jsonify({"success": True, "users": get_all_users()})


@app.route('/api/admin/users/<int:user_id>/status', methods=['PUT'])
@roles_required('admin')
def admin_update_user_status(user_id):
    data = request.get_json(force=True, silent=True) or {}
    if user_id == g.current_user["id"]:
        return jsonify({"success": False, "error": "Cannot disable your own active admin account."}), 400
    res = update_user_status(user_id, data.get("status", "active"))
    return jsonify(res), (200 if res.get("success") else 400)


@app.route('/api/admin/departments', methods=['GET'])
@login_required
def list_departments():
    return jsonify({"success": True, "departments": get_departments()})


@app.route('/api/admin/departments', methods=['POST'])
@roles_required('admin')
def create_department():
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"success": False, "error": "Department name is required."}), 400
    res = add_department(name, data.get("code", ""))
    return jsonify(res), (201 if res.get("success") else 400)


@app.route('/api/admin/classes', methods=['GET'])
@login_required
def list_classes():
    return jsonify({"success": True, "classes": get_classes()})


@app.route('/api/admin/classes', methods=['POST'])
@roles_required('admin')
def create_class():
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("name") or "").strip()
    dept = (data.get("department") or "Computer Science").strip()
    if not name:
        return jsonify({"success": False, "error": "Class name is required."}), 400
    res = add_class(name, dept, data.get("year", "1st Year"), data.get("division", "A"), data.get("semester", "Sem 1"))
    return jsonify(res), (201 if res.get("success") else 400)


@app.route('/api/admin/subjects', methods=['GET'])
@login_required
def list_subjects_detailed():
    return jsonify({"success": True, "subjects": get_subjects_full()})


@app.route('/api/admin/subjects', methods=['POST'])
@roles_required('admin')
def create_subject():
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"success": False, "error": "Subject name is required."}), 400
    res = add_subject_record(name, data.get("code", ""), data.get("department", "General"), data.get("semester", "All"))
    return jsonify(res), (201 if res.get("success") else 400)


@app.route('/api/admin/assignments', methods=['GET'])
@roles_required('admin', 'teacher')
def list_assignments():
    if g.current_user["role"] == "teacher":
        return jsonify({"success": True, "assignments": get_teacher_assignments(g.current_user.get("teacher_id"))})
    return jsonify({"success": True, "assignments": get_teacher_assignments()})


@app.route('/api/admin/assignments', methods=['POST'])
@roles_required('admin')
def create_assignment():
    data = request.get_json(force=True, silent=True) or {}
    tid = data.get("teacher_id")
    cls = (data.get("class_label") or "").strip()
    sub = (data.get("subject_name") or "").strip()
    if not tid or not cls or not sub:
        return jsonify({"success": False, "error": "Teacher, class, and subject are required."}), 400
    res = assign_teacher_subject(tid, cls, sub)
    return jsonify(res), (201 if res.get("success") else 400)


@app.route('/api/admin/assignments/<int:assignment_id>', methods=['DELETE'])
@roles_required('admin')
def delete_assignment(assignment_id):
    return jsonify(remove_teacher_assignment(assignment_id))


@app.route('/api/admin/timetable', methods=['GET'])
@roles_required('admin', 'teacher')
def list_timetable():
    if g.current_user["role"] == "teacher":
        return jsonify({"success": True, "timetable": get_timetable(g.current_user.get("teacher_id"))})
    return jsonify({"success": True, "timetable": get_timetable()})


@app.route('/api/admin/timetable', methods=['POST'])
@roles_required('admin')
def create_timetable():
    data = request.get_json(force=True, silent=True) or {}
    tid = data.get("teacher_id")
    cls = (data.get("class_label") or "").strip()
    sub = (data.get("subject_name") or "").strip()
    if not tid or not cls or not sub:
        return jsonify({"success": False, "error": "Teacher, class, and subject are required."}), 400
    res = add_timetable_entry(
        tid, cls, sub,
        data.get("day_of_week", "Daily"),
        data.get("start_time", "09:00"),
        data.get("end_time", "10:00"),
        data.get("room", "Room 101"),
    )
    return jsonify(res), 201


@app.route('/api/admin/timetable/<int:entry_id>', methods=['DELETE'])
@roles_required('admin')
def remove_timetable(entry_id):
    return jsonify(delete_timetable_entry(entry_id))


@app.route('/api/cameras', methods=['GET'])
@roles_required('admin', 'teacher')
def list_safe_cameras():
    """Returns authorized camera descriptors with ZERO RTSP URLs or passwords exposed."""
    return jsonify({"success": True, "cameras": get_camera_gateways_safe(), "cloud_mode": is_cloud_mode()})


@app.route('/api/admin/cameras', methods=['POST'])
@roles_required('admin')
def admin_add_camera_gateway():
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("name") or "").strip()
    location = (data.get("location") or "Campus").strip()
    source_type = (data.get("source_type") or "campus_agent").strip()
    private_url = (data.get("private_source_url") or "").strip()
    if not name:
        return jsonify({"success": False, "error": "Camera gateway name is required."}), 400
    res = register_camera_gateway(name, location, source_type, private_url)
    return jsonify(res), (201 if res.get("success") else 400)


# ----------------- Teacher & Student Role Dashboards -----------------

@app.route('/api/teacher/overview', methods=['GET'])
@roles_required('admin', 'teacher')
def teacher_overview():
    user = g.current_user
    if user["role"] == "admin":
        classes = [c["name"] for c in get_classes()]
        subjects = get_distinct_subjects()
        timetable = get_timetable()
        students = get_all_students()
    else:
        classes, subjects = get_teacher_scope(user)
        timetable = get_timetable(user.get("teacher_id"))
        students = get_all_students(allowed_subjects=subjects, allowed_classes=classes)

    return jsonify({
        "success": True,
        "profile": user,
        "assigned_classes": classes,
        "assigned_subjects": subjects,
        "timetable": timetable,
        "student_count": len(students),
    })


@app.route('/api/student/dashboard', methods=['GET'])
@roles_required('student')
def student_dashboard():
    user = g.current_user
    sid = user.get("student_id")
    if not sid:
        return jsonify({"success": False, "error": "Student profile not linked."}), 404
    profile = get_student_by_id(sid)
    summary = get_student_personal_summary(sid)
    return jsonify({
        "success": True,
        "profile": profile or user,
        "summary": summary,
    })


# ----------------- Dashboard & Stats -----------------

@app.route('/api/dashboard/stats', methods=['GET'])
@login_required
def dashboard_stats():
    if g.current_user["role"] == "student":
        sid = g.current_user.get("student_id")
        summary = get_student_personal_summary(sid) if sid else {}
        return jsonify({"success": True, "stats": summary})
    return jsonify({"success": True, "stats": get_dashboard_stats()})


# ----------------- Camera Lifecycle Management -----------------

@app.route('/api/camera/status', methods=['GET'])
@roles_required('admin', 'teacher')
def camera_status():
    return jsonify({
        "success": True,
        "cloud_mode": is_cloud_mode(),
        "camera": camera_manager.get_status(),
        "model": {
            "is_trained": face_engine.is_model_trained,
            "identities_count": len(face_engine.label_map),
            "total_images": face_engine.total_enrolled_images,
        }
    })


@app.route('/api/camera/acquire', methods=['POST'])
@roles_required('admin', 'teacher')
def camera_acquire():
    data = request.get_json(force=True, silent=True) or {}
    owner = (data.get("owner") or "browser_enroll").strip()
    timeout = float(data.get("timeout", 5.0))

    if owner in ("browser_enroll", "browser_monitor"):
        res = camera_manager.acquire_for_browser(owner=owner, timeout=timeout)
        return jsonify(res), (200 if res.get("success") else 409)

    if owner == "backend_enroll":
        if is_cloud_mode():
            return jsonify({
                "success": False,
                "error_code": CameraErrorCode.CAMERA_NOT_FOUND,
                "error": "Direct server camera is unavailable in cloud hosting. Use Browser Webcam over HTTPS or Campus Gateway."
            }), 400
        res = camera_manager.acquire_for_backend_enrollment(timeout=timeout)
        return jsonify(res), (200 if res.get("success") else 503)

    return jsonify({"success": False, "error": f"Unknown owner '{owner}'"}), 400


@app.route('/api/camera/release', methods=['POST'])
@roles_required('admin', 'teacher')
def camera_release():
    data = request.get_json(force=True, silent=True) or {}
    owner = (data.get("owner") or "browser_enroll").strip()
    resume_mode = data.get("resume_mode")
    if owner == "backend_enroll":
        res = camera_manager.release_backend_enrollment(resume_mode=resume_mode)
    else:
        res = camera_manager.release_from_browser(owner=owner, resume_mode=resume_mode)
    return jsonify(res), 200


@app.route('/api/camera/test', methods=['POST'])
@roles_required('admin')
def camera_test():
    data = request.get_json(force=True, silent=True) or {}
    url = data.get("camera_url", get_setting("camera_url", "0"))
    res = camera_manager.test_source(url)
    return jsonify(res), (200 if res.get("success") else 400)


@app.route('/api/enroll/video_feed')
@roles_required('admin', 'teacher')
def enroll_video_feed():
    return Response(generate_mjpeg_stream(enrollment_mode=True), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/enroll/snapshot', methods=['POST'])
@roles_required('admin', 'teacher')
def enroll_snapshot():
    frame, _, err_msg = camera_manager.get_latest_raw_frame()
    if frame is None:
        return jsonify({
            "success": False,
            "error_code": CameraErrorCode.CAMERA_NOT_FOUND,
            "error": err_msg or "Enrollment camera frame not ready yet."
        }), 503

    faces_detected = 0
    if face_cascade is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        faces_detected = len(faces)

    ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ret:
        return jsonify({"success": False, "error": "Failed to encode snapshot."}), 500
    b64 = base64.b64encode(buffer).decode('utf-8')
    return jsonify({"success": True, "image": f"data:image/jpeg;base64,{b64}", "faces_detected": faces_detected})


# ----------------- Student Management -----------------

@app.route('/api/students', methods=['GET'])
@roles_required('admin', 'teacher')
def list_students():
    search = request.args.get("search")
    dept = request.args.get("department")
    if g.current_user["role"] == "teacher":
        allowed_classes, allowed_subjects = get_teacher_scope(g.current_user)
        students = get_all_students(search=search, department=dept, allowed_subjects=allowed_subjects, allowed_classes=allowed_classes)
    else:
        students = get_all_students(search=search, department=dept)

    sample_counts = face_engine.get_student_sample_counts()
    trained_sids = {v["student_id"] for v in face_engine.label_map.values()}

    for s in students:
        sid = s["student_id"]
        fs_count = sample_counts.get(sid, 0)
        s["sample_count"] = fs_count if fs_count > 0 else int(s.get("sample_count") or 0)
        s["is_trained"] = sid in trained_sids and face_engine.is_model_trained

    return jsonify({"success": True, "students": students})


@app.route('/api/students/check_id/<student_id>', methods=['GET'])
@roles_required('admin', 'teacher')
def check_duplicate_student_id(student_id):
    return jsonify({"success": True, **check_student_id_exists(student_id)})


@app.route('/api/train', methods=['GET', 'POST'])
@roles_required('admin')
def trigger_training():
    return jsonify(face_engine.train_model())


@app.route('/api/register-student', methods=['POST'])
@app.route('/api/students', methods=['POST'])
@roles_required('admin', 'teacher')
def create_student():
    data = request.get_json(force=True, silent=True) or {}

    student_id = (data.get("studentId") or data.get("student_id") or "").strip()
    name = (data.get("studentName") or data.get("name") or "").strip()
    department = (data.get("department") or "Computer Science").strip()
    year = (data.get("year") or "1st Year").strip()
    division = (data.get("division") or "A").strip()
    semester = str(data.get("semester") or "Sem 1").strip()
    subjects = data.get("subjects") or ""
    email = (data.get("email") or "").strip()
    phone = (data.get("phoneNumber") or data.get("phone") or "").strip()
    photos_base64 = data.get("images") or data.get("photos") or []
    allow_update = bool(data.get("allow_update", False))

    if not student_id or not name:
        return jsonify({"success": False, "error": "Student ID and Name are required."}), 400

    if not allow_update:
        dup = check_student_id_exists(student_id)
        if dup.get("exists"):
            return jsonify({
                "success": False,
                "duplicate": True,
                "error": f"Duplicate Student ID: '{dup['student_id']}' is already registered for {dup['name']} ({dup['department']})."
            }), 409

    try:
        required_samples = max(1, int(get_setting("required_samples", "5")))
    except Exception:
        required_samples = 5

    frames_to_enroll = []
    for idx, p_b64 in enumerate(photos_base64):
        try:
            if isinstance(p_b64, str):
                if "," in p_b64:
                    p_b64 = p_b64.split(",", 1)[1]
                p_b64 += "=" * ((4 - len(p_b64) % 4) % 4)
                img_bytes = base64.b64decode(p_b64)
                nparr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is not None:
                    frames_to_enroll.append(img)
        except Exception as e:
            print(f"[STUDENT] Error decoding photo sample {idx}: {e}")

    if len(frames_to_enroll) < required_samples:
        return jsonify({
            "success": False,
            "error": f"Please capture all {required_samples} valid face samples before saving ({len(frames_to_enroll)}/{required_samples} provided)."
        }), 400

    try:
        enroll_res = face_engine.enroll_student(student_id, name, frames_to_enroll, replace_existing=allow_update)
    except Exception as e:
        return jsonify({"success": False, "error": f"Face enrollment failed: {e}"}), 500

    photo_rel_path = enroll_res.get("folder", "")
    saved_samples = enroll_res.get("saved_samples", len(frames_to_enroll))

    db_res = add_student(
        student_id=student_id,
        name=name,
        department=department,
        year=year,
        division=division,
        semester=semester,
        subjects=subjects,
        email=email,
        phone=phone,
        photo_path=photo_rel_path,
        sample_count=saved_samples,
        allow_update=allow_update,
    )
    if db_res.get("success"):
        return jsonify({
            "success": True,
            "message": f"Student '{name}' ({student_id}) registered successfully with {saved_samples} face samples!",
            "studentId": student_id,
            "student": {
                "studentId": student_id,
                "studentName": name,
                "department": department,
                "semester": semester,
                "subjects": subjects,
            },
            "enrolled_samples": saved_samples,
            "faces_detected": enroll_res.get("faces_detected", 0),
            "model_trained": enroll_res.get("trained", False),
        }), 200

    return jsonify({"success": False, "error": db_res.get("error")}), (409 if db_res.get("duplicate") else 400)


@app.route('/api/students/<student_id>', methods=['PUT'])
@roles_required('admin')
def edit_student(student_id):
    data = request.get_json(force=True, silent=True) or {}
    res = update_student(student_id, data)
    if res.get("success"):
        face_engine.train_model()
        return jsonify({"success": True, "message": "Student updated successfully."})
    return jsonify(res), 404


@app.route('/api/students/<student_id>', methods=['DELETE'])
@roles_required('admin')
def remove_student(student_id):
    success = delete_student(student_id)
    if success:
        face_engine.train_model()
    return jsonify({"success": success})


# ----------------- Recording Session Management -----------------

@app.route('/api/session/status', methods=['GET'])
@login_required
def get_session_status():
    with recording_session_lock:
        return jsonify({"success": True, "session": dict(recording_session)})


@app.route('/api/session/toggle', methods=['POST'])
@roles_required('admin', 'teacher')
def toggle_session():
    data = request.get_json(force=True, silent=True) or {}
    action = (data.get("action") or "").strip().lower()
    subject = (data.get("subject") or "").strip()
    class_label = (data.get("class_label") or "").strip()
    camera_source = (data.get("camera_source") or "").strip()
    raw_tt_id = data.get("timetable_id")
    timetable_id = int(raw_tt_id) if str(raw_tt_id or "").strip().isdigit() else None

    user = g.current_user
    if user["role"] == "teacher":
        allowed_classes, allowed_subjects = get_teacher_scope(user)
        target_subj = subject or recording_session.get("subject") or ""
        if target_subj not in allowed_subjects:
            return jsonify({
                "success": False,
                "error_code": "FORBIDDEN",
                "error": f"You are not assigned to subject '{target_subj}'."
            }), 403
        if class_label and class_label != "All Classes" and allowed_classes and class_label not in allowed_classes:
            return jsonify({
                "success": False,
                "error_code": "FORBIDDEN",
                "error": f"You are not assigned to class '{class_label}'."
            }), 403

    with recording_session_lock:
        if not action:
            action = "stop" if recording_session["is_recording"] else "start"

        subj_to_use = subject or recording_session["subject"] or "General"
        cls_to_use = class_label or recording_session["class_label"] or "All Classes"
        cam_to_use = camera_source or recording_session["camera_source"] or "Browser Webcam"

        db_sess = create_or_update_attendance_session(
            action=action,
            subject=subj_to_use,
            class_label=cls_to_use,
            teacher_id=user.get("teacher_id"),
            user_id=user["id"],
            timetable_id=timetable_id,
            camera_source=cam_to_use,
        )

        if db_sess:
            recording_session["id"] = db_sess["id"]
            recording_session["status"] = db_sess["status"]
            recording_session["is_recording"] = (db_sess["status"] == "active")
            recording_session["subject"] = db_sess["subject"]
            recording_session["class_label"] = db_sess.get("class_label") or "All Classes"
            recording_session["camera_source"] = db_sess.get("camera_source") or "Browser Webcam"
            recording_session["started_at"] = db_sess["started_at"]
        else:
            recording_session["status"] = "stopped"
            recording_session["is_recording"] = False
            recording_session["started_at"] = None

        current_state = dict(recording_session)

    camera_manager.set_recording_session(
        current_state["is_recording"],
        current_state["subject"],
        current_state["started_at"],
    )
    return jsonify({"success": True, "session": current_state})


@app.route('/api/subjects', methods=['GET'])
@login_required
def list_subjects():
    if g.current_user["role"] == "teacher":
        _, allowed_subjects = get_teacher_scope(g.current_user)
        return jsonify({"success": True, "subjects": allowed_subjects})
    return jsonify({"success": True, "subjects": get_distinct_subjects()})


# ----------------- Real-time Video Stream, Browser Webcam & Campus Gateway -----------------

@app.route('/video_feed')
@roles_required('admin', 'teacher')
def video_feed():
    return Response(generate_mjpeg_stream(enrollment_mode=False), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/recognize_frame', methods=['POST'])
@roles_required('admin', 'teacher')
def recognize_browser_frame():
    data = request.get_json(force=True, silent=True) or {}
    image_data = data.get("image", "")
    camera_name = data.get("camera_name", "Browser Webcam")

    with recording_session_lock:
        is_recording = recording_session["is_recording"]
        subject = recording_session["subject"]
        class_label = recording_session["class_label"]
        session_id = recording_session["id"]

    if not image_data:
        return jsonify({"success": False, "error": "No image data provided"}), 400

    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"success": False, "error": "Invalid image format"}), 400

        annotated_frame, detected_info = face_engine.process_frame(
            frame,
            camera_source=camera_name,
            is_recording=is_recording,
            subject=subject,
            class_label=class_label,
            session_id=session_id,
        )

        ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        annotated_b64 = base64.b64encode(buffer).decode('utf-8') if ret else ""

        return jsonify({
            "success": True,
            "detected": detected_info,
            "is_recording": is_recording,
            "subject": subject,
            "class_label": class_label,
            "annotated_image": f"data:image/jpeg;base64,{annotated_b64}"
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/gateway/frame', methods=['POST'])
def gateway_push_frame():
    """Receives frames from a Campus CCTV Camera Gateway Agent authenticated via X-Gateway-Token."""
    token = request.headers.get("X-Gateway-Token", "").strip()
    gw = verify_gateway_token(token)
    if not gw:
        return jsonify({"success": False, "error": "Invalid or missing gateway token."}), 401

    data = request.get_json(force=True, silent=True) or {}
    image_data = data.get("image", "")
    if not image_data:
        return jsonify({"success": False, "error": "No image provided."}), 400

    if "," in image_data:
        image_data = image_data.split(",", 1)[1]
    img_bytes = base64.b64decode(image_data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"success": False, "error": "Invalid image."}), 400

    with recording_session_lock:
        is_recording = recording_session["is_recording"]
        subject = recording_session["subject"]
        class_label = recording_session["class_label"]
        session_id = recording_session["id"]

    annotated, detected_info = face_engine.process_frame(
        frame,
        camera_source=gw["name"],
        is_recording=is_recording,
        subject=subject,
        class_label=class_label,
        session_id=session_id,
    )

    with gateway_frames_lock:
        gateway_latest_frames[gw["id"]] = {"frame": annotated, "ts": time.monotonic()}

    return jsonify({"success": True, "gateway": gw["name"], "detected": detected_info})


# ----------------- Attendance Logging, Reports & Exports (Role-Scoped) -----------------

@app.route('/api/attendance/recent', methods=['GET'])
@login_required
def recent_attendance():
    user = g.current_user
    if user["role"] == "student":
        logs = get_recent_attendance(limit=15, student_id=user.get("student_id"))
    elif user["role"] == "teacher":
        _, allowed_subjects = get_teacher_scope(user)
        logs = get_recent_attendance(limit=15, allowed_subjects=allowed_subjects)
    else:
        logs = get_recent_attendance(limit=15)
    return jsonify({"success": True, "logs": logs})


@app.route('/api/attendance/logs', methods=['GET'])
@login_required
def attendance_logs():
    date = request.args.get("date")
    subject = request.args.get("subject")
    student_id = request.args.get("student_id")
    user = g.current_user

    if user["role"] == "student":
        logs = get_attendance_logs(date=date, subject=subject, student_id=user.get("student_id"), limit=200)
    elif user["role"] == "teacher":
        _, allowed_subjects = get_teacher_scope(user)
        if subject and subject != "All" and subject not in allowed_subjects:
            return jsonify({"success": False, "error": "Access denied to unassigned subject."}), 403
        logs = get_attendance_logs(date=date, subject=subject, student_id=student_id, allowed_subjects=allowed_subjects, limit=200)
    else:
        logs = get_attendance_logs(date=date, subject=subject, student_id=student_id, limit=200)
    return jsonify({"success": True, "logs": logs})


@app.route('/api/attendance/mark_manual', methods=['POST'])
@roles_required('admin', 'teacher')
def mark_manual():
    data = request.get_json(force=True, silent=True) or {}
    student_id = data.get("student_id")
    subject = (data.get("subject") or "").strip()
    if not subject:
        with recording_session_lock:
            subject = recording_session["subject"] or "General"

    if g.current_user["role"] == "teacher":
        _, allowed_subjects = get_teacher_scope(g.current_user)
        if subject not in allowed_subjects:
            return jsonify({"success": False, "error": f"You are not assigned to subject '{subject}'."}), 403

    student = get_student_by_id(student_id)
    if not student:
        return jsonify({"success": False, "error": "Student not found"}), 404

    with recording_session_lock:
        cls = recording_session.get("class_label") or "All Classes"
        sess_id = recording_session.get("id")

    res = log_student_attendance(
        student["student_id"],
        student["name"],
        camera_source=f"Manual Override ({g.current_user['full_name']})",
        confidence=1.0,
        subject=subject,
        class_label=cls,
        session_id=sess_id,
        bypass_cooldown=True
    )
    return jsonify({"success": True, "result": res})


@app.route('/api/attendance/monthly_summary', methods=['GET'])
@login_required
def monthly_summary():
    month_year = request.args.get("month_year")
    subject = request.args.get("subject")
    user = g.current_user

    if user["role"] == "teacher":
        _, allowed_subjects = get_teacher_scope(user)
        if subject and subject != "All" and subject not in allowed_subjects:
            return jsonify({"success": False, "error": "Access denied to unassigned subject."}), 403
        if (not subject or subject == "All") and len(allowed_subjects) == 1:
            subject = allowed_subjects[0]
        summary = calculate_monthly_summary(month_year, subject=subject)
        if not subject or subject == "All":
            # Filter summary rows to students in teacher's scope
            allowed_classes, _ = get_teacher_scope(user)
            scoped = get_all_students(allowed_subjects=allowed_subjects, allowed_classes=allowed_classes)
            scoped_ids = {s["student_id"] for s in scoped}
            summary["students"] = [x for x in summary["students"] if x["student_id"] in scoped_ids]
        return jsonify({"success": True, "summary": summary})

    if user["role"] == "student":
        summary = calculate_monthly_summary(month_year, subject=subject)
        sid = user.get("student_id")
        summary["students"] = [x for x in summary["students"] if x["student_id"] == sid]
        return jsonify({"success": True, "summary": summary})

    summary = calculate_monthly_summary(month_year, subject=subject)
    return jsonify({"success": True, "summary": summary})


@app.route('/api/attendance/export_excel', methods=['GET'])
@roles_required('admin', 'teacher')
def export_excel():
    month_year = request.args.get("month_year")
    subject = request.args.get("subject")
    if g.current_user["role"] == "teacher":
        _, allowed_subjects = get_teacher_scope(g.current_user)
        if subject and subject != "All" and subject not in allowed_subjects:
            return jsonify({"success": False, "error": "Access denied to unassigned subject."}), 403
    file_path = export_monthly_excel(month_year, subject=subject)
    filename = os.path.basename(file_path)
    return send_file(file_path, as_attachment=True, download_name=filename)


@app.route('/api/attendance/flush_month', methods=['POST'])
@roles_required('admin')
def flush_attendance():
    data = request.get_json(force=True, silent=True) or {}
    retention_days = int(data.get("retention_days", get_setting("flush_retention_days", "30")))
    res = flush_old_attendance_records(retention_days=retention_days)
    return jsonify(res)


@app.route('/api/attendance/archives', methods=['GET'])
@roles_required('admin', 'teacher')
def attendance_archives():
    return jsonify({"success": True, "archives": get_monthly_archives()})


# ----------------- Settings API (Admin Only) -----------------

@app.route('/api/settings', methods=['GET'])
@roles_required('admin')
def get_system_settings():
    return jsonify({
        "camera_url": get_setting("camera_url", "0"),
        "camera_name": get_setting("camera_name", "Primary CCTV / Webcam"),
        "cooldown_seconds": get_setting("cooldown_seconds", "60"),
        "confidence_threshold": get_setting("confidence_threshold", "0.68"),
        "flush_retention_days": get_setting("flush_retention_days", "30"),
        "required_samples": get_setting("required_samples", "5"),
        "cloud_mode": is_cloud_mode(),
        "camera_status": camera_manager.get_status(),
    })


@app.route('/api/settings', methods=['POST'])
@roles_required('admin')
def update_system_settings():
    data = request.get_json(force=True, silent=True) or {}
    cam_result = None

    if "camera_name" in data:
        set_setting("camera_name", str(data["camera_name"]).strip() or "Primary CCTV / Webcam")
    if "cooldown_seconds" in data:
        try:
            cd = max(1, min(3600, int(data["cooldown_seconds"])))
            set_setting("cooldown_seconds", str(cd))
        except Exception:
            return jsonify({"success": False, "error": "Cooldown must be a valid integer (1-3600 seconds)."}), 400
    if "confidence_threshold" in data:
        try:
            ct = max(0.30, min(0.95, float(data["confidence_threshold"])))
            set_setting("confidence_threshold", f"{ct:.2f}")
        except Exception:
            return jsonify({"success": False, "error": "Confidence threshold must be between 0.30 and 0.95."}), 400
    if "flush_retention_days" in data:
        try:
            rd = max(1, min(365, int(data["flush_retention_days"])))
            set_setting("flush_retention_days", str(rd))
        except Exception:
            return jsonify({"success": False, "error": "Retention days must be between 1 and 365."}), 400
    if "required_samples" in data:
        try:
            rs = max(1, min(20, int(data["required_samples"])))
            set_setting("required_samples", str(rs))
        except Exception:
            return jsonify({"success": False, "error": "Required samples must be between 1 and 20."}), 400

    face_engine._settings_cache_ts = 0.0

    if "camera_url" in data and not is_cloud_mode():
        new_url = str(data["camera_url"]).strip()
        cam_result = camera_manager.set_source(new_url)
        if not cam_result.get("success") and cam_result.get("error_code") == CameraErrorCode.INVALID_CAMERA_INDEX:
            return jsonify({
                "success": False,
                "error_code": cam_result.get("error_code"),
                "error": cam_result.get("error"),
            }), 400
        set_setting("camera_url", new_url)

    return jsonify({
        "success": True,
        "message": "Settings updated successfully",
        "camera_status": camera_manager.get_status(),
        "camera_warning": None if (not cam_result or cam_result.get("success")) else cam_result.get("error"),
        "camera_error_code": None if (not cam_result or cam_result.get("success")) else cam_result.get("error_code"),
    })


# ----------------- Background Maintenance -----------------

def background_maintenance_worker():
    while True:
        try:
            retention = int(get_setting("flush_retention_days", "30"))
            flush_old_attendance_records(retention_days=retention)
        except Exception as e:
            print(f"[BACKGROUND WORKER] Flush check: {e}")
        time.sleep(86400)


if __name__ == '__main__':
    if not is_cloud_mode() and os.getenv("DISABLE_AUTO_CAMERA", "").lower() != "true":
        camera_manager.start()

    flusher_thread = threading.Thread(target=background_maintenance_worker, daemon=True)
    flusher_thread.start()

    port = int(os.getenv("PORT", 5000))
    print("\n=======================================================")
    print("  SMART AI CCTV ATTENDANCE SYSTEM - MULTI-ROLE SERVER")
    print(f"  Database: {'PostgreSQL' if is_postgres() else 'SQLite'}")
    print(f"  Cloud Mode: {is_cloud_mode()} | Port: {port}")
    print("=======================================================\n")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
