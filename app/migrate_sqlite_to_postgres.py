"""
Safe, repeatable SQLite-to-PostgreSQL migration script.
Preserves all existing users, students, attendance logs, monthly reports, settings,
and face biometric sample images (stored durably in `face_samples`).

Usage:
  set DATABASE_URL=postgresql://user:pass@host:5432/dbname
  python app/migrate_sqlite_to_postgres.py
"""
import os
import sys
import base64
import sqlite3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from db_adapter import get_connection, is_postgres, get_sqlite_path
from database import init_db, save_face_sample_blob


def migrate():
    if not is_postgres():
        print("[MIGRATION] DATABASE_URL is not set to a PostgreSQL URL. Nothing to migrate.")
        return False

    sqlite_path = get_sqlite_path()
    if not os.path.exists(sqlite_path):
        print(f"[MIGRATION] Local SQLite file not found at {sqlite_path}. Initializing empty PostgreSQL schema only.")
        init_db()
        return True

    print(f"[MIGRATION] Initializing target PostgreSQL schema...")
    init_db()

    s_conn = sqlite3.connect(sqlite_path)
    s_conn.row_factory = sqlite3.Row
    s_cur = s_conn.cursor()

    pg_conn = get_connection()
    pg_cur = pg_conn.cursor()

    # 1. Users
    for u in s_cur.execute("SELECT * FROM users").fetchall():
        d = dict(u)
        pg_cur.execute(
            """
            INSERT INTO users (username, email, password_hash, role, full_name, status, email_verified)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(username) DO NOTHING
            """,
            (
                d["username"],
                d["email"],
                d["password_hash"],
                d.get("role", "student"),
                d.get("full_name", d["username"]),
                d.get("status", "active"),
                d.get("email_verified", 1),
            ),
        )

    # 2. Students
    for st in s_cur.execute("SELECT * FROM students").fetchall():
        d = dict(st)
        pg_cur.execute(
            """
            INSERT INTO students
            (student_id, name, department, year, division, semester, subjects, email, phone, photo_path, sample_count, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO NOTHING
            """,
            (
                d["student_id"],
                d["name"],
                d.get("department", "Computer Science"),
                d.get("year", "1st Year"),
                d.get("division", "A"),
                d.get("semester", "Sem 1"),
                d.get("subjects", ""),
                d.get("email", ""),
                d.get("phone", ""),
                d.get("photo_path", ""),
                d.get("sample_count", 0),
                d.get("is_active", 1),
            ),
        )

    # 3. Settings
    for sg in s_cur.execute("SELECT * FROM settings").fetchall():
        pg_cur.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (sg["key"], sg["value"]),
        )

    # 4. Attendance (avoid duplicate timestamp/student_id/subject)
    for att in s_cur.execute("SELECT * FROM attendance").fetchall():
        d = dict(att)
        pg_cur.execute(
            "SELECT id FROM attendance WHERE student_id = ? AND timestamp = ? AND subject = ?",
            (d["student_id"], d["timestamp"], d.get("subject", "General")),
        )
        if not pg_cur.fetchone():
            pg_cur.execute(
                """
                INSERT INTO attendance
                (student_id, student_name, subject, date, time, timestamp, camera_source, confidence, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    d["student_id"],
                    d["student_name"],
                    d.get("subject", "General"),
                    d["date"],
                    d["time"],
                    d["timestamp"],
                    d.get("camera_source", "CCTV-1"),
                    float(d.get("confidence", 1.0)),
                    d.get("status", "present"),
                ),
            )

    # 5. Monthly Reports
    for mr in s_cur.execute("SELECT * FROM monthly_reports").fetchall():
        d = dict(mr)
        pg_cur.execute(
            "SELECT id FROM monthly_reports WHERE student_id = ? AND month_year = ? AND subject = ?",
            (d["student_id"], d["month_year"], d.get("subject", "General")),
        )
        if not pg_cur.fetchone():
            pg_cur.execute(
                """
                INSERT INTO monthly_reports
                (student_id, student_name, subject, department, month_year, total_days, present_days, absent_days, attendance_percentage, status_label)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    d["student_id"],
                    d["student_name"],
                    d.get("subject", "General"),
                    d.get("department", ""),
                    d["month_year"],
                    d["total_days"],
                    d["present_days"],
                    d["absent_days"],
                    float(d["attendance_percentage"]),
                    d.get("status_label", ""),
                ),
            )

    pg_conn.commit()
    pg_conn.close()
    s_conn.close()

    # 6. Persist face dataset images into PostgreSQL `face_samples`
    dataset_dir = os.path.join(BASE_DIR, "dataset")
    uploaded = 0
    if os.path.isdir(dataset_dir):
        for folder in sorted(os.listdir(dataset_dir)):
            fpath = os.path.join(dataset_dir, folder)
            if not os.path.isdir(fpath):
                continue
            sid = folder.split("_", 1)[0] if "_" in folder else folder
            for fname in sorted(os.listdir(fpath)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                with open(os.path.join(fpath, fname), "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                save_face_sample_blob(sid, fname, b64)
                uploaded += 1

    print(f"[MIGRATION] Completed safely! Synced {uploaded} face sample(s) to PostgreSQL.")
    return True


if __name__ == "__main__":
    migrate()
