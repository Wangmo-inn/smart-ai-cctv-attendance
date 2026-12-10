import os
import time
import hmac
import secrets
import smtplib
import threading
from email.message import EmailMessage
from functools import wraps
from flask import request, jsonify, session, g

from database import get_user_by_id, get_teacher_assignments


def is_production_env():
    return bool(
        os.getenv("RENDER")
        or os.getenv("RAILWAY_ENVIRONMENT")
        or os.getenv("FLY_APP_NAME")
        or os.getenv("FLASK_ENV") == "production"
        or os.getenv("HTTPS_ENABLED", "").lower() == "true"
    )


def get_runtime_secret_key():
    """Returns SECRET_KEY from environment, or generates an ephemeral strong key (never hardcoded)."""
    env_key = os.getenv("SECRET_KEY", "").strip()
    if env_key and len(env_key) >= 16:
        return env_key
    # Fallback ephemeral key for local runs when SECRET_KEY isn't configured
    return secrets.token_hex(32)


class SlidingWindowRateLimiter:
    def __init__(self, max_requests=25, window_seconds=60):
        self.max_requests = int(os.getenv("AUTH_RATE_LIMIT", max_requests))
        self.window_seconds = int(os.getenv("AUTH_RATE_WINDOW", window_seconds))
        self._hits = {}
        self._lock = threading.Lock()

    def allow(self, key):
        now = time.monotonic()
        with self._lock:
            entries = [t for t in self._hits.get(key, []) if (now - t) < self.window_seconds]
            if len(entries) >= self.max_requests:
                self._hits[key] = entries
                return False, max(1, int(self.window_seconds - (now - entries[0])))
            entries.append(now)
            self._hits[key] = entries
            return True, 0

    def reset(self):
        with self._lock:
            self._hits.clear()


auth_rate_limiter = SlidingWindowRateLimiter()


def rate_limit_auth(route_name):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if request.method == "OPTIONS":
                return fn(*args, **kwargs)
            ip = request.headers.get("X-Forwarded-For", request.remote_addr or "local").split(",")[0].strip()
            allowed, retry_after = auth_rate_limiter.allow(f"{route_name}:{ip}")
            if not allowed:
                return jsonify({
                    "success": False,
                    "error_code": "RATE_LIMITED",
                    "error": f"Too many attempts. Please try again in {retry_after} seconds."
                }), 429
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def get_or_create_csrf_token():
    tok = session.get("csrf_token")
    if not tok:
        tok = secrets.token_urlsafe(32)
        session["csrf_token"] = tok
    return tok


def validate_csrf_for_request():
    """
    Validates X-CSRF-Token for authenticated state-changing requests.
    Skips pre-auth endpoints and gateway API-token endpoints.
    """
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return True

    path = request.path or ""
    exempt_prefixes = (
        "/api/auth/signin",
        "/api/signin",
        "/api/auth/signup",
        "/api/signup",
        "/api/auth/register/",
        "/api/auth/forgot-password",
        "/api/auth/reset-password",
        "/api/auth/verify-email",
        "/api/gateway/",
    )
    if any(path.startswith(p) for p in exempt_prefixes):
        return True

    # Only enforce CSRF if request uses cookie session auth
    if not session.get("user_id"):
        return True

    expected = session.get("csrf_token")
    provided = request.headers.get("X-CSRF-Token", "")
    if not expected or not provided:
        return False
    return hmac.compare_digest(str(expected), str(provided))


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if request.method == "OPTIONS":
            return fn(*args, **kwargs)
        uid = session.get("user_id")
        if not uid:
            return jsonify({"success": False, "error_code": "UNAUTHORIZED", "error": "Authentication required."}), 401
        user = get_user_by_id(uid)
        if not user or user.get("status") != "active":
            session.clear()
            return jsonify({"success": False, "error_code": "UNAUTHORIZED", "error": "Session expired or account inactive."}), 401
        g.current_user = user
        return fn(*args, **kwargs)
    return wrapper


def roles_required(*allowed_roles):
    def decorator(fn):
        @wraps(fn)
        @login_required
        def wrapper(*args, **kwargs):
            if request.method == "OPTIONS":
                return fn(*args, **kwargs)
            user_role = g.current_user.get("role")
            if user_role not in allowed_roles:
                return jsonify({
                    "success": False,
                    "error_code": "FORBIDDEN",
                    "error": f"Access denied. Required role: {', '.join(allowed_roles)}."
                }), 403
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def get_teacher_scope(user):
    """Returns (allowed_classes_list, allowed_subjects_list) for a teacher user."""
    if not user or user.get("role") != "teacher" or not user.get("teacher_id"):
        return [], []
    assignments = get_teacher_assignments(user["teacher_id"])
    classes = sorted({a["class_label"] for a in assignments if a.get("class_label")})
    subjects = sorted({a["subject_name"] for a in assignments if a.get("subject_name")})
    return classes, subjects


def send_auth_email(to_email, subject, body_text):
    """
    Sends verification or password reset emails when SMTP is configured.
    Returns True if delivered via SMTP, False if SMTP is not configured.
    """
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_from = os.getenv("SMTP_FROM", smtp_user or "noreply@smart-attendance.local")

    if not smtp_host or not smtp_user or not smtp_pass:
        print(f"[EMAIL] SMTP not configured; email to {to_email} ({subject}) logged internally.")
        return False

    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = smtp_from
        msg["To"] = to_email
        msg.set_content(body_text)

        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True
    except Exception as e:
        print(f"[EMAIL ERROR] Failed sending to {to_email}: {e}")
        return False
