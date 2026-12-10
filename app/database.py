import os
import secrets
import hashlib
import datetime
from werkzeug.security import generate_password_hash, check_password_hash

from db_adapter import get_connection, is_postgres, get_sqlite_path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = get_sqlite_path()


def _pk_col(backend):
    return "SERIAL PRIMARY KEY" if backend == "postgres" else "INTEGER PRIMARY KEY AUTOINCREMENT"


def _real_type(backend):
    return "DOUBLE PRECISION" if backend == "postgres" else "REAL"


def _safe_add_column(conn, table, col_def):
    col_name = col_def.strip().split()[0]
    cur = conn.cursor()
    try:
        if conn.backend == "postgres":
            cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {col_def}")
        else:
            cur.execute(f"PRAGMA table_info({table})")
            existing = {r["name"] for r in cur.fetchall()}
            if col_name not in existing:
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass


def init_db():
    """Initializes full relational schema, runs safe migrations, and seeds reference data."""
    conn = get_connection()
    b = conn.backend
    pk = _pk_col(b)
    real_t = _real_type(b)
    cursor = conn.cursor()

    ddl = f"""
    CREATE TABLE IF NOT EXISTS roles (
        id {pk},
        name TEXT UNIQUE NOT NULL,
        description TEXT DEFAULT ''
    );

    CREATE TABLE IF NOT EXISTS departments (
        id {pk},
        name TEXT UNIQUE NOT NULL,
        code TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS classes (
        id {pk},
        name TEXT NOT NULL,
        department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL,
        department TEXT DEFAULT 'Computer Science',
        year TEXT DEFAULT '1st Year',
        division TEXT DEFAULT 'A',
        semester TEXT DEFAULT 'Sem 1',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(department, year, division, semester)
    );

    CREATE TABLE IF NOT EXISTS subjects (
        id {pk},
        name TEXT UNIQUE NOT NULL,
        code TEXT DEFAULT '',
        department TEXT DEFAULT 'General',
        semester TEXT DEFAULT 'All',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS users (
        id {pk},
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT DEFAULT 'student',
        role_id INTEGER REFERENCES roles(id) ON DELETE SET NULL,
        full_name TEXT,
        phone TEXT DEFAULT '',
        status TEXT DEFAULT 'active',
        email_verified INTEGER DEFAULT 0,
        last_login_at TIMESTAMP,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS teachers (
        id {pk},
        user_id INTEGER UNIQUE REFERENCES users(id) ON DELETE CASCADE,
        employee_id TEXT UNIQUE NOT NULL,
        full_name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        phone TEXT DEFAULT '',
        department TEXT DEFAULT 'Computer Science',
        department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL,
        approval_status TEXT DEFAULT 'pending',
        approved_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        approved_at TIMESTAMP,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS registration_approvals (
        id {pk},
        user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
        teacher_id INTEGER REFERENCES teachers(id) ON DELETE CASCADE,
        requested_role TEXT DEFAULT 'teacher',
        status TEXT DEFAULT 'pending',
        reviewed_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        review_note TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        reviewed_at TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS students (
        id {pk},
        user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
        student_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        department TEXT DEFAULT 'Computer Science',
        department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL,
        class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
        year TEXT DEFAULT '1st Year',
        division TEXT DEFAULT 'A',
        semester TEXT DEFAULT 'Sem 1',
        subjects TEXT DEFAULT '',
        email TEXT DEFAULT '',
        phone TEXT DEFAULT '',
        photo_path TEXT DEFAULT '',
        sample_count INTEGER DEFAULT 0,
        is_active INTEGER DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS teacher_assignments (
        id {pk},
        teacher_id INTEGER NOT NULL REFERENCES teachers(id) ON DELETE CASCADE,
        class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
        subject_id INTEGER REFERENCES subjects(id) ON DELETE SET NULL,
        class_label TEXT NOT NULL,
        subject_name TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(teacher_id, class_label, subject_name)
    );

    CREATE TABLE IF NOT EXISTS camera_gateways (
        id {pk},
        name TEXT UNIQUE NOT NULL,
        location TEXT DEFAULT 'Campus',
        source_type TEXT DEFAULT 'browser_webcam',
        gateway_token_hash TEXT DEFAULT '',
        private_source_url TEXT DEFAULT '',
        status TEXT DEFAULT 'ready',
        last_seen_at TIMESTAMP,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS timetable (
        id {pk},
        teacher_id INTEGER REFERENCES teachers(id) ON DELETE CASCADE,
        class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
        subject_id INTEGER REFERENCES subjects(id) ON DELETE SET NULL,
        class_label TEXT NOT NULL,
        subject_name TEXT NOT NULL,
        day_of_week TEXT DEFAULT 'Daily',
        start_time TEXT DEFAULT '09:00',
        end_time TEXT DEFAULT '10:00',
        room TEXT DEFAULT 'Room 101',
        camera_gateway_id INTEGER REFERENCES camera_gateways(id) ON DELETE SET NULL,
        is_active INTEGER DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS attendance_sessions (
        id {pk},
        session_code TEXT UNIQUE NOT NULL,
        teacher_id INTEGER REFERENCES teachers(id) ON DELETE SET NULL,
        started_by_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
        class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
        class_label TEXT DEFAULT 'All Classes',
        subject_id INTEGER REFERENCES subjects(id) ON DELETE SET NULL,
        subject TEXT DEFAULT 'General',
        timetable_id INTEGER REFERENCES timetable(id) ON DELETE SET NULL,
        camera_source TEXT DEFAULT 'Browser Webcam',
        status TEXT DEFAULT 'active',
        started_at TEXT,
        paused_at TEXT,
        ended_at TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS attendance (
        id {pk},
        student_id TEXT NOT NULL,
        student_ref_id INTEGER REFERENCES students(id) ON DELETE SET NULL,
        student_name TEXT NOT NULL,
        session_id INTEGER REFERENCES attendance_sessions(id) ON DELETE SET NULL,
        class_label TEXT DEFAULT 'All Classes',
        subject TEXT DEFAULT 'General',
        date TEXT NOT NULL,
        time TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        camera_source TEXT DEFAULT 'CCTV-1',
        confidence {real_t} DEFAULT 1.0,
        status TEXT DEFAULT 'present'
    );

    CREATE TABLE IF NOT EXISTS monthly_reports (
        id {pk},
        student_id TEXT NOT NULL,
        student_name TEXT NOT NULL,
        subject TEXT DEFAULT 'General',
        department TEXT,
        month_year TEXT NOT NULL,
        total_days INTEGER NOT NULL,
        present_days INTEGER NOT NULL,
        absent_days INTEGER NOT NULL,
        attendance_percentage {real_t} NOT NULL,
        status_label TEXT,
        flushed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS face_samples (
        id {pk},
        student_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        image_b64 TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(student_id, filename)
    );

    CREATE TABLE IF NOT EXISTS auth_tokens (
        id {pk},
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        token_hash TEXT UNIQUE NOT NULL,
        purpose TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        used_at TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT
    );
    """
    cursor.executescript(ddl)
    conn.commit()

    # Safe backward-compatible column migrations for pre-existing SQLite DBs
    for col in [
        "role_id INTEGER",
        "phone TEXT DEFAULT ''",
        "status TEXT DEFAULT 'active'",
        "email_verified INTEGER DEFAULT 1",
        "last_login_at TIMESTAMP",
    ]:
        _safe_add_column(conn, "users", col)

    for col in [
        "user_id INTEGER",
        "department_id INTEGER",
        "class_id INTEGER",
        "semester TEXT DEFAULT 'Sem 1'",
        "subjects TEXT DEFAULT ''",
        "sample_count INTEGER DEFAULT 0",
    ]:
        _safe_add_column(conn, "students", col)

    for col in [
        "student_ref_id INTEGER",
        "session_id INTEGER",
        "class_label TEXT DEFAULT 'All Classes'",
        "subject TEXT DEFAULT 'General'",
    ]:
        _safe_add_column(conn, "attendance", col)

    _safe_add_column(conn, "monthly_reports", "subject TEXT DEFAULT 'General'")

    # Seed roles
    for r_name, r_desc in [
        ("admin", "System Administrator with full platform access"),
        ("teacher", "Faculty member managing assigned classes and attendance"),
        ("student", "Student viewing personal attendance and profile"),
    ]:
        cursor.execute(
            "INSERT INTO roles (name, description) VALUES (?, ?) ON CONFLICT(name) DO NOTHING",
            (r_name, r_desc),
        )

    # Seed default departments
    for d_name, d_code in [
        ("Computer Science", "CS"),
        ("Information Technology", "IT"),
        ("Electronics", "EC"),
        ("Mechanical", "ME"),
        ("Civil", "CE"),
    ]:
        cursor.execute(
            "INSERT INTO departments (name, code) VALUES (?, ?) ON CONFLICT(name) DO NOTHING",
            (d_name, d_code),
        )

    # Seed default subjects
    for s_name, s_code in [
        ("General", "GEN100"),
        ("Computer Networks", "CS301"),
        ("Operating Systems", "CS302"),
        ("Machine Learning", "CS401"),
        ("Database Systems", "CS303"),
        ("Software Engineering", "CS304"),
    ]:
        cursor.execute(
            "INSERT INTO subjects (name, code) VALUES (?, ?) ON CONFLICT(name) DO NOTHING",
            (s_name, s_code),
        )

    # Seed default classes
    for c_name, c_dept, c_yr, c_div, c_sem in [
        ("CS - 1st Year A (Sem 1)", "Computer Science", "1st Year", "A", "Sem 1"),
        ("CS - 2nd Year A (Sem 3)", "Computer Science", "2nd Year", "A", "Sem 3"),
        ("EC - 4th Year A (Sem 7)", "Electronics", "4th Year", "A", "Sem 7"),
        ("IT - 2nd Year A (Sem 3)", "Information Technology", "2nd Year", "A", "Sem 3"),
    ]:
        cursor.execute(
            """
            INSERT INTO classes (name, department, year, division, semester)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(department, year, division, semester) DO NOTHING
            """,
            (c_name, c_dept, c_yr, c_div, c_sem),
        )

    # Seed default camera gateway options (never expose private URLs to frontend)
    for g_name, g_loc, g_type in [
        ("Browser Webcam (HTTPS)", "User Device", "browser_webcam"),
        ("Primary Campus CCTV Gateway", "Main Classroom", "campus_agent"),
    ]:
        cursor.execute(
            """
            INSERT INTO camera_gateways (name, location, source_type, status)
            VALUES (?, ?, ?, 'ready')
            ON CONFLICT(name) DO NOTHING
            """,
            (g_name, g_loc, g_type),
        )

    # Seed initial admin ONLY if no admin exists yet (preserves existing DB accounts)
    cursor.execute("SELECT id FROM users WHERE role = 'admin'")
    if not cursor.fetchone():
        admin_username = os.getenv("ADMIN_USERNAME", "admin").strip()
        admin_email = os.getenv("ADMIN_EMAIL", "admin@attendance.local").strip().lower()
        initial_pw = os.getenv("ADMIN_INITIAL_PASSWORD", "").strip()
        generated = False
        if not initial_pw:
            initial_pw = secrets.token_urlsafe(12)
            generated = True

        cursor.execute("SELECT id FROM roles WHERE name = 'admin'")
        role_row = cursor.fetchone()
        role_id = role_row["id"] if role_row else None

        cursor.execute(
            """
            INSERT INTO users (username, email, password_hash, role, role_id, full_name, status, email_verified)
            VALUES (?, ?, ?, 'admin', ?, 'System Administrator', 'active', 1)
            """,
            (admin_username, admin_email, generate_password_hash(initial_pw), role_id),
        )
        if generated:
            print(f"[SECURITY] Created initial admin '{admin_username}' ({admin_email}) with generated one-time password: {initial_pw}")
            print("[SECURITY] Set ADMIN_INITIAL_PASSWORD in environment variables or change this password immediately.")
        else:
            print(f"[DATABASE] Seeded initial admin user: {admin_username}")

    # Ensure existing users have role_id and active status populated
    cursor.execute("UPDATE users SET status = 'active' WHERE status IS NULL")
    cursor.execute("UPDATE users SET email_verified = 1 WHERE email_verified IS NULL")

    default_settings = [
        ("camera_url", "0"),
        ("camera_name", "Primary CCTV / Webcam"),
        ("cooldown_seconds", "60"),
        ("confidence_threshold", "0.68"),
        ("flush_retention_days", "30"),
        ("required_samples", "5"),
        ("auto_flush_enabled", "true"),
    ]
    for k, v in default_settings:
        cursor.execute("INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING", (k, v))

    conn.commit()
    conn.close()
    print(f"[DATABASE] Initialized ({'PostgreSQL' if is_postgres() else f'SQLite: {DB_PATH}'})")


# ----------------- Token & Auth Helpers -----------------

def _hash_token(raw_token):
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_auth_token(user_id, purpose, ttl_minutes=60):
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_token(raw_token)
    expires_at = (datetime.datetime.utcnow() + datetime.timedelta(minutes=ttl_minutes)).strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO auth_tokens (user_id, token_hash, purpose, expires_at) VALUES (?, ?, ?, ?)",
        (user_id, token_hash, purpose, expires_at),
    )
    conn.commit()
    conn.close()
    return raw_token


def consume_auth_token(raw_token, purpose):
    token_hash = _hash_token(raw_token)
    now_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM auth_tokens WHERE token_hash = ? AND purpose = ?",
        (token_hash, purpose),
    )
    row = cur.fetchone()
    if not row or row["used_at"] is not None or row["expires_at"] < now_str:
        conn.close()
        return None
    cur.execute("UPDATE auth_tokens SET used_at = ? WHERE id = ?", (now_str, row["id"]))
    conn.commit()
    conn.close()
    return dict(row)


# ----------------- User Authentication & Multi-Role Registration -----------------

def _hydrate_user_context(conn, user_row):
    """Builds complete safe user profile with role-linked teacher/student metadata."""
    cur = conn.cursor()
    u = {
        "id": user_row["id"],
        "username": user_row["username"],
        "email": user_row["email"],
        "role": user_row["role"],
        "full_name": user_row["full_name"] or user_row["username"],
        "phone": user_row.get("phone") or "",
        "status": user_row.get("status") or "active",
        "email_verified": bool(user_row.get("email_verified", 1)),
    }
    if u["role"] == "teacher":
        cur.execute("SELECT * FROM teachers WHERE user_id = ?", (u["id"],))
        t = cur.fetchone()
        if t:
            u["teacher_id"] = t["id"]
            u["employee_id"] = t["employee_id"]
            u["department"] = t["department"]
            u["approval_status"] = t["approval_status"]
    elif u["role"] == "student":
        cur.execute("SELECT * FROM students WHERE user_id = ? OR LOWER(email) = LOWER(?)", (u["id"], u["email"]))
        s = cur.fetchone()
        if s:
            u["student_id"] = s["student_id"]
            u["student_ref_id"] = s["id"]
            u["department"] = s["department"]
            u["semester"] = s.get("semester") or "Sem 1"
            u["year"] = s.get("year") or "1st Year"
            u["division"] = s.get("division") or "A"
    return u


def authenticate_user_detailed(identifier, password):
    """
    Authenticates user by username, email, roll number (student), or employee_id (teacher).
    Returns {"ok": True, "user": ...} or {"ok": False, "code": ..., "error": ...}.
    """
    ident = str(identifier or "").strip()
    if not ident or not password:
        return {"ok": False, "code": "INVALID_CREDENTIALS", "error": "Identifier and password are required."}

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
        (ident, ident),
    )
    user = cur.fetchone()

    # Also allow students to log in with their roll number / student_id or teachers with employee_id
    if not user:
        cur.execute(
            """
            SELECT u.* FROM users u
            INNER JOIN students s ON s.user_id = u.id
            WHERE LOWER(s.student_id) = LOWER(?)
            """,
            (ident,),
        )
        user = cur.fetchone()
    if not user:
        cur.execute(
            """
            SELECT u.* FROM users u
            INNER JOIN teachers t ON t.user_id = u.id
            WHERE LOWER(t.employee_id) = LOWER(?)
            """,
            (ident,),
        )
        user = cur.fetchone()

    if not user or not check_password_hash(user["password_hash"], password):
        conn.close()
        return {"ok": False, "code": "INVALID_CREDENTIALS", "error": "Invalid email/ID or password."}

    if user["role"] == "teacher":
        cur.execute("SELECT approval_status FROM teachers WHERE user_id = ?", (user["id"],))
        t_row = cur.fetchone()
        approval = t_row["approval_status"] if t_row else user.get("status", "pending")
        if approval == "pending":
            conn.close()
            return {
                "ok": False,
                "code": "TEACHER_PENDING_APPROVAL",
                "error": "Your teacher registration is pending Admin approval. Please wait for an administrator to approve your account.",
            }
        if approval == "rejected" or user.get("status") == "disabled":
            conn.close()
            return {
                "ok": False,
                "code": "ACCOUNT_DISABLED",
                "error": "Your account has been rejected or disabled by an administrator.",
            }

    if user.get("status") == "disabled":
        conn.close()
        return {"ok": False, "code": "ACCOUNT_DISABLED", "error": "Your account is currently disabled."}

    cur.execute("UPDATE users SET last_login_at = CURRENT_TIMESTAMP WHERE id = ?", (user["id"],))
    conn.commit()
    ctx = _hydrate_user_context(conn, user)
    conn.close()
    return {"ok": True, "user": ctx}


def authenticate_user(identifier, password):
    res = authenticate_user_detailed(identifier, password)
    return res["user"] if res.get("ok") else None


def get_user_by_id(user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE id = ?", (int(user_id),))
    row = cur.fetchone()
    if not row:
        conn.close()
        return None
    ctx = _hydrate_user_context(conn, row)
    conn.close()
    return ctx


def get_user_by_email(email):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE LOWER(email) = LOWER(?)", (str(email).strip(),))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def mark_email_verified(user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET email_verified = 1 WHERE id = ?", (int(user_id),))
    conn.commit()
    conn.close()


def update_user_password(user_id, new_password):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(new_password), int(user_id)))
    conn.commit()
    conn.close()


def register_teacher_account(full_name, email, phone, employee_id, department, password, auto_approve=False):
    """Creates a teacher user account with pending approval (unless admin auto_approve=True)."""
    full_name = str(full_name or "").strip()
    email = str(email or "").strip().lower()
    phone = str(phone or "").strip()
    employee_id = str(employee_id or "").strip()
    department = str(department or "Computer Science").strip()

    if not full_name or not email or not employee_id or not password:
        return {"success": False, "error": "Full name, email, employee ID, and password are required."}
    if len(password) < 6:
        return {"success": False, "error": "Password must be at least 6 characters."}

    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?) OR LOWER(username) = LOWER(?)", (email, employee_id))
        if cur.fetchone():
            conn.close()
            return {"success": False, "duplicate": True, "error": "An account with this email or employee ID already exists."}

        cur.execute("SELECT id FROM teachers WHERE LOWER(employee_id) = LOWER(?) OR LOWER(email) = LOWER(?)", (employee_id, email))
        if cur.fetchone():
            conn.close()
            return {"success": False, "duplicate": True, "error": "Teacher with this Employee ID or Email is already registered."}

        cur.execute("SELECT id FROM roles WHERE name = 'teacher'")
        role_row = cur.fetchone()
        role_id = role_row["id"] if role_row else None

        approval_status = "approved" if auto_approve else "pending"
        user_status = "active" if auto_approve else "pending"

        user_id = cur.execute_insert(
            """
            INSERT INTO users (username, email, password_hash, role, role_id, full_name, phone, status, email_verified)
            VALUES (?, ?, ?, 'teacher', ?, ?, ?, ?, ?)
            """,
            (employee_id, email, generate_password_hash(password), role_id, full_name, phone, user_status, 1 if auto_approve else 0),
        )

        cur.execute("SELECT id FROM departments WHERE name = ?", (department,))
        dept_row = cur.fetchone()
        dept_id = dept_row["id"] if dept_row else None

        teacher_id = cur.execute_insert(
            """
            INSERT INTO teachers (user_id, employee_id, full_name, email, phone, department, department_id, approval_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, employee_id, full_name, email, phone, department, dept_id, approval_status),
        )

        cur.execute(
            """
            INSERT INTO registration_approvals (user_id, teacher_id, requested_role, status)
            VALUES (?, ?, 'teacher', ?)
            """,
            (user_id, teacher_id, approval_status),
        )

        conn.commit()
        conn.close()
        return {
            "success": True,
            "user_id": user_id,
            "teacher_id": teacher_id,
            "approval_status": approval_status,
        }
    except Exception as e:
        conn.rollback()
        conn.close()
        return {"success": False, "error": str(e)}


def register_student_account(full_name, roll_number, email, phone, department, semester, password, year="1st Year", division="A"):
    """Self-registers a student user account and links/creates their student profile."""
    full_name = str(full_name or "").strip()
    roll_number = str(roll_number or "").strip()
    email = str(email or "").strip().lower()
    phone = str(phone or "").strip()
    department = str(department or "Computer Science").strip()
    semester = str(semester or "Sem 1").strip()

    if not full_name or not roll_number or not email or not password:
        return {"success": False, "error": "Full name, roll number, email, and password are required."}
    if len(password) < 6:
        return {"success": False, "error": "Password must be at least 6 characters."}

    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?) OR LOWER(username) = LOWER(?)", (email, roll_number))
        if cur.fetchone():
            conn.close()
            return {"success": False, "duplicate": True, "error": "An account with this email or roll number already exists."}

        cur.execute("SELECT id, user_id, is_active FROM students WHERE LOWER(student_id) = LOWER(?) OR (email != '' AND LOWER(email) = LOWER(?))", (roll_number, email))
        existing_stu = cur.fetchone()
        if existing_stu and existing_stu["is_active"] == 1 and existing_stu.get("user_id") is not None:
            conn.close()
            return {"success": False, "duplicate": True, "error": "A student with this Roll Number or Email is already registered."}

        cur.execute("SELECT id FROM roles WHERE name = 'student'")
        role_row = cur.fetchone()
        role_id = role_row["id"] if role_row else None

        user_id = cur.execute_insert(
            """
            INSERT INTO users (username, email, password_hash, role, role_id, full_name, phone, status, email_verified)
            VALUES (?, ?, ?, 'student', ?, ?, ?, 'active', 0)
            """,
            (roll_number, email, generate_password_hash(password), role_id, full_name, phone),
        )

        if existing_stu:
            cur.execute(
                """
                UPDATE students
                SET user_id = ?, name = ?, department = ?, semester = ?, year = ?, division = ?, email = ?, phone = ?, is_active = 1
                WHERE id = ?
                """,
                (user_id, full_name, department, semester, year, division, email, phone, existing_stu["id"]),
            )
            stu_row_id = existing_stu["id"]
        else:
            stu_row_id = cur.execute_insert(
                """
                INSERT INTO students (user_id, student_id, name, department, year, division, semester, email, phone, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (user_id, roll_number, full_name, department, year, division, semester, email, phone),
            )

        conn.commit()
        conn.close()
        return {"success": True, "user_id": user_id, "student_ref_id": stu_row_id, "student_id": roll_number}
    except Exception as e:
        conn.rollback()
        conn.close()
        return {"success": False, "error": str(e)}


def register_user(username, email, password, role="teacher", full_name=""):
    """Legacy compatible helper (never allows public admin creation)."""
    if role == "admin":
        return {"success": False, "error": "Admin role cannot be self-assigned."}
    if role == "teacher":
        return register_teacher_account(full_name or username, email, "", username, "Computer Science", password)
    return register_student_account(full_name or username, username, email, "", "Computer Science", "Sem 1", password)


# ----------------- Admin User, Teacher, Approval & Academic Management -----------------

def get_teacher_approvals(status=None):
    conn = get_connection()
    cur = conn.cursor()
    query = """
        SELECT t.*, u.username, u.status as user_status, u.email_verified
        FROM teachers t
        INNER JOIN users u ON t.user_id = u.id
    """
    params = []
    if status and status != "all":
        query += " WHERE t.approval_status = ?"
        params.append(status)
    query += " ORDER BY t.created_at DESC"
    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def review_teacher_approval(teacher_id, decision, admin_user_id, note=""):
    if decision not in ("approved", "rejected"):
        return {"success": False, "error": "Decision must be 'approved' or 'rejected'."}
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM teachers WHERE id = ?", (int(teacher_id),))
    teacher = cur.fetchone()
    if not teacher:
        conn.close()
        return {"success": False, "error": "Teacher record not found."}

    user_status = "active" if decision == "approved" else "disabled"
    now_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    cur.execute(
        "UPDATE teachers SET approval_status = ?, approved_by = ?, approved_at = ? WHERE id = ?",
        (decision, int(admin_user_id), now_str, int(teacher_id)),
    )
    cur.execute(
        "UPDATE users SET status = ?, email_verified = CASE WHEN ? = 'approved' THEN 1 ELSE email_verified END WHERE id = ?",
        (user_status, decision, teacher["user_id"]),
    )
    cur.execute(
        "UPDATE registration_approvals SET status = ?, reviewed_by = ?, review_note = ?, reviewed_at = ? WHERE teacher_id = ?",
        (decision, int(admin_user_id), note, now_str, int(teacher_id)),
    )
    conn.commit()
    conn.close()
    return {"success": True, "teacher_id": int(teacher_id), "status": decision}


def get_all_users():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, username, email, role, full_name, phone, status, email_verified, last_login_at, created_at
        FROM users ORDER BY id ASC
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def update_user_status(user_id, new_status):
    if new_status not in ("active", "disabled", "pending"):
        return {"success": False, "error": "Invalid user status."}
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET status = ? WHERE id = ?", (new_status, int(user_id)))
    conn.commit()
    conn.close()
    return {"success": True}


def get_departments():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM departments ORDER BY name ASC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_department(name, code=""):
    conn = get_connection()
    cur = conn.cursor()
    try:
        dept_id = cur.execute_insert("INSERT INTO departments (name, code) VALUES (?, ?)", (name.strip(), code.strip().upper()))
        conn.commit()
        conn.close()
        return {"success": True, "id": dept_id}
    except Exception as e:
        conn.rollback()
        conn.close()
        return {"success": False, "error": "Department already exists or invalid."}


def get_classes():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM classes ORDER BY department ASC, semester ASC, division ASC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_class(name, department, year="1st Year", division="A", semester="Sem 1"):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cid = cur.execute_insert(
            "INSERT INTO classes (name, department, year, division, semester) VALUES (?, ?, ?, ?, ?)",
            (name.strip(), department.strip(), year.strip(), division.strip(), semester.strip()),
        )
        conn.commit()
        conn.close()
        return {"success": True, "id": cid}
    except Exception:
        conn.rollback()
        conn.close()
        return {"success": False, "error": "Class already exists."}


def get_subjects_full():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM subjects ORDER BY name ASC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_subject_record(name, code="", department="General", semester="All"):
    conn = get_connection()
    cur = conn.cursor()
    try:
        sid = cur.execute_insert(
            "INSERT INTO subjects (name, code, department, semester) VALUES (?, ?, ?, ?)",
            (name.strip(), code.strip().upper(), department.strip(), semester.strip()),
        )
        conn.commit()
        conn.close()
        return {"success": True, "id": sid}
    except Exception:
        conn.rollback()
        conn.close()
        return {"success": False, "error": "Subject already exists."}


def assign_teacher_subject(teacher_id, class_label, subject_name):
    conn = get_connection()
    cur = conn.cursor()
    try:
        aid = cur.execute_insert(
            """
            INSERT INTO teacher_assignments (teacher_id, class_label, subject_name)
            VALUES (?, ?, ?)
            """,
            (int(teacher_id), class_label.strip(), subject_name.strip()),
        )
        conn.commit()
        conn.close()
        return {"success": True, "id": aid}
    except Exception:
        conn.rollback()
        conn.close()
        return {"success": False, "error": "Assignment already exists or invalid teacher."}


def remove_teacher_assignment(assignment_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM teacher_assignments WHERE id = ?", (int(assignment_id),))
    conn.commit()
    conn.close()
    return {"success": True}


def get_teacher_assignments(teacher_id=None):
    conn = get_connection()
    cur = conn.cursor()
    if teacher_id is not None:
        cur.execute(
            """
            SELECT ta.*, t.full_name as teacher_name, t.employee_id
            FROM teacher_assignments ta
            INNER JOIN teachers t ON ta.teacher_id = t.id
            WHERE ta.teacher_id = ?
            ORDER BY ta.class_label ASC, ta.subject_name ASC
            """,
            (int(teacher_id),),
        )
    else:
        cur.execute(
            """
            SELECT ta.*, t.full_name as teacher_name, t.employee_id
            FROM teacher_assignments ta
            INNER JOIN teachers t ON ta.teacher_id = t.id
            ORDER BY t.full_name ASC, ta.class_label ASC
            """
        )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_timetable_entry(teacher_id, class_label, subject_name, day_of_week="Daily", start_time="09:00", end_time="10:00", room="Room 101"):
    conn = get_connection()
    cur = conn.cursor()
    tid = cur.execute_insert(
        """
        INSERT INTO timetable (teacher_id, class_label, subject_name, day_of_week, start_time, end_time, room)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (int(teacher_id), class_label.strip(), subject_name.strip(), day_of_week.strip(), start_time.strip(), end_time.strip(), room.strip()),
    )
    conn.commit()
    conn.close()
    return {"success": True, "id": tid}


def get_timetable(teacher_id=None):
    conn = get_connection()
    cur = conn.cursor()
    query = """
        SELECT tt.*, t.full_name as teacher_name, t.employee_id
        FROM timetable tt
        LEFT JOIN teachers t ON tt.teacher_id = t.id
        WHERE tt.is_active = 1
    """
    params = []
    if teacher_id is not None:
        query += " AND tt.teacher_id = ?"
        params.append(int(teacher_id))
    query += " ORDER BY tt.start_time ASC"
    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def delete_timetable_entry(entry_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE timetable SET is_active = 0 WHERE id = ?", (int(entry_id),))
    conn.commit()
    conn.close()
    return {"success": True}


# ----------------- Camera Gateways (Private URLs Kept Server-Side) -----------------

def get_camera_gateways_safe():
    """Returns camera gateway descriptors without ever exposing private RTSP credentials/URLs."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, name, location, source_type, status, last_seen_at, created_at FROM camera_gateways ORDER BY id ASC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def register_camera_gateway(name, location, source_type="campus_agent", private_source_url=""):
    raw_token = secrets.token_urlsafe(24)
    token_hash = _hash_token(raw_token)
    conn = get_connection()
    cur = conn.cursor()
    try:
        gid = cur.execute_insert(
            """
            INSERT INTO camera_gateways (name, location, source_type, gateway_token_hash, private_source_url, status)
            VALUES (?, ?, ?, ?, ?, 'ready')
            """,
            (name.strip(), location.strip(), source_type.strip(), token_hash, private_source_url.strip()),
        )
        conn.commit()
        conn.close()
        return {"success": True, "id": gid, "gateway_token": raw_token}
    except Exception:
        conn.rollback()
        conn.close()
        return {"success": False, "error": "Gateway name already exists."}


def verify_gateway_token(raw_token):
    if not raw_token:
        return None
    token_hash = _hash_token(raw_token)
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, name, location, source_type FROM camera_gateways WHERE gateway_token_hash = ?", (token_hash,))
    row = cur.fetchone()
    if row:
        cur.execute("UPDATE camera_gateways SET last_seen_at = CURRENT_TIMESTAMP, status = 'online' WHERE id = ?", (row["id"],))
        conn.commit()
    conn.close()
    return dict(row) if row else None


# ----------------- Student Management -----------------

def get_all_students(search=None, department=None, include_inactive=False, allowed_subjects=None, allowed_classes=None):
    """Returns list of students with optional search, department, and teacher-scope filters."""
    conn = get_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM students WHERE 1=1" if include_inactive else "SELECT * FROM students WHERE is_active = 1"
    params = []

    if search:
        query += " AND (name LIKE ? OR student_id LIKE ? OR subjects LIKE ?)"
        s = f"%{search}%"
        params.extend([s, s, s])

    if department and department != "All":
        query += " AND department = ?"
        params.append(department)

    query += " ORDER BY name ASC"
    cursor.execute(query, params)
    students = [dict(row) for row in cursor.fetchall()]
    conn.close()

    if allowed_subjects is not None or allowed_classes is not None:
        subj_set = {s.lower() for s in (allowed_subjects or [])}
        class_set = {c.lower() for c in (allowed_classes or [])}
        filtered = []
        for stu in students:
            stu_subjs = {x.strip().lower() for x in str(stu.get("subjects") or "").split(",") if x.strip()}
            stu_class_str = f"{stu.get('department', '')} {stu.get('year', '')} {stu.get('division', '')} {stu.get('semester', '')}".lower()
            subj_match = bool(subj_set & stu_subjs) if subj_set else False
            class_match = any(c in stu_class_str or stu.get("semester", "").lower() in c for c in class_set) if class_set else False
            if subj_match or class_match or (not stu_subjs and not class_set):
                filtered.append(stu)
        return filtered

    return students


def get_student_by_id(student_id, active_only=True):
    conn = get_connection()
    cursor = conn.cursor()
    sid = str(student_id).strip()
    if active_only:
        cursor.execute("SELECT * FROM students WHERE student_id = ? AND is_active = 1", (sid,))
    else:
        cursor.execute("SELECT * FROM students WHERE student_id = ?", (sid,))
    row = cursor.fetchone()
    if not row and sid.isdigit():
        if active_only:
            cursor.execute("SELECT * FROM students WHERE id = ? AND is_active = 1", (int(sid),))
        else:
            cursor.execute("SELECT * FROM students WHERE id = ?", (int(sid),))
        row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def check_student_id_exists(student_id):
    conn = get_connection()
    cursor = conn.cursor()
    sid = str(student_id or "").strip()
    cursor.execute(
        "SELECT student_id, name, department, is_active FROM students WHERE LOWER(student_id) = LOWER(?)",
        (sid,),
    )
    row = cursor.fetchone()
    conn.close()
    if row and row["is_active"] == 1:
        return {"exists": True, "student_id": row["student_id"], "name": row["name"], "department": row["department"]}
    return {"exists": False}


def add_student(
    student_id,
    name,
    department="Computer Science",
    year="1st Year",
    division="A",
    semester="Sem 1",
    subjects="",
    email="",
    phone="",
    photo_path="",
    sample_count=0,
    allow_update=False,
):
    sid = str(student_id or "").strip()
    sname = str(name or "").strip()
    if not sid or not sname:
        return {"success": False, "error": "Student ID and Name are required."}

    if isinstance(subjects, list):
        subjects_str = ", ".join([str(x).strip() for x in subjects if str(x).strip()])
    else:
        subjects_str = str(subjects or "").strip()

    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT id, student_id, name, is_active FROM students WHERE LOWER(student_id) = LOWER(?)",
            (sid,),
        )
        existing = cursor.fetchone()

        if existing and existing["is_active"] == 1 and not allow_update:
            conn.close()
            return {
                "success": False,
                "duplicate": True,
                "error": f"Duplicate Student ID: '{existing['student_id']}' is already registered to {existing['name']}.",
            }

        if existing:
            cursor.execute(
                """
                UPDATE students
                SET student_id = ?, name = ?, department = ?, year = ?, division = ?,
                    semester = ?, subjects = ?, email = ?, phone = ?,
                    photo_path = CASE WHEN ? != '' THEN ? ELSE photo_path END,
                    sample_count = CASE WHEN ? > 0 THEN ? ELSE sample_count END,
                    is_active = 1
                WHERE id = ?
                """,
                (
                    sid, sname, department.strip(), year.strip(), division.strip(),
                    str(semester).strip(), subjects_str, email.strip(), phone.strip(),
                    photo_path, photo_path,
                    int(sample_count), int(sample_count),
                    existing["id"],
                ),
            )
            last_id = existing["id"]
        else:
            last_id = cursor.execute_insert(
                """
                INSERT INTO students
                (student_id, name, department, year, division, semester, subjects, email, phone, photo_path, sample_count, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    sid, sname, department.strip(), year.strip(), division.strip(),
                    str(semester).strip(), subjects_str, email.strip(), phone.strip(),
                    photo_path, int(sample_count),
                ),
            )

        conn.commit()
        conn.close()
        return {"success": True, "id": last_id, "student_id": sid}
    except Exception as e:
        conn.rollback()
        conn.close()
        return {"success": False, "error": str(e)}


def update_student(student_id, data):
    existing = get_student_by_id(student_id, active_only=True)
    if not existing:
        return {"success": False, "error": "Student not found."}

    subjects = data.get("subjects", existing.get("subjects", ""))
    if isinstance(subjects, list):
        subjects_str = ", ".join([str(x).strip() for x in subjects if str(x).strip()])
    else:
        subjects_str = str(subjects or "").strip()

    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            UPDATE students
            SET name = ?, department = ?, year = ?, division = ?, semester = ?,
                subjects = ?, email = ?, phone = ?
            WHERE student_id = ? AND is_active = 1
            """,
            (
                (data.get("name") or existing["name"]).strip(),
                (data.get("department") or existing["department"]).strip(),
                (data.get("year") or existing["year"]).strip(),
                (data.get("division") or existing["division"]).strip(),
                str(data.get("semester") or existing.get("semester") or "Sem 1").strip(),
                subjects_str,
                (data.get("email") if data.get("email") is not None else (existing.get("email") or "")).strip(),
                (data.get("phone") if data.get("phone") is not None else (existing.get("phone") or "")).strip(),
                existing["student_id"],
            ),
        )
        conn.commit()
        conn.close()
        return {"success": True, "student_id": existing["student_id"]}
    except Exception as e:
        conn.rollback()
        conn.close()
        return {"success": False, "error": str(e)}


def delete_student(student_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE students SET is_active = 0 WHERE student_id = ?", (student_id,))
    changed = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return changed


# ----------------- Durable Face Samples Store -----------------

def save_face_sample_blob(student_id, filename, image_b64):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO face_samples (student_id, filename, image_b64)
        VALUES (?, ?, ?)
        ON CONFLICT(student_id, filename) DO UPDATE SET image_b64 = excluded.image_b64
        """,
        (student_id, filename, image_b64),
    )
    conn.commit()
    conn.close()


def clear_face_samples_db(student_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM face_samples WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()


def get_all_face_sample_blobs():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT student_id, filename, image_b64 FROM face_samples ORDER BY id ASC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


# ----------------- Attendance Sessions & Logging -----------------

def create_or_update_attendance_session(action, subject="General", class_label="All Classes", teacher_id=None, user_id=None, timetable_id=None, camera_source="Browser Webcam"):
    conn = get_connection()
    cur = conn.cursor()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cur.execute("SELECT * FROM attendance_sessions WHERE status IN ('active', 'paused') ORDER BY id DESC LIMIT 1")
    active = cur.fetchone()

    if action == "start":
        if active:
            cur.execute("UPDATE attendance_sessions SET status = 'stopped', ended_at = ? WHERE id = ?", (now_str, active["id"]))
        code = f"SES-{int(datetime.datetime.now().timestamp())}"
        sid = cur.execute_insert(
            """
            INSERT INTO attendance_sessions
            (session_code, teacher_id, started_by_user_id, class_label, subject, timetable_id, camera_source, status, started_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)
            """,
            (code, teacher_id, user_id, class_label, subject or "General", timetable_id, camera_source, now_str),
        )
        conn.commit()
        cur.execute("SELECT * FROM attendance_sessions WHERE id = ?", (sid,))
        row = dict(cur.fetchone())
        conn.close()
        return row

    if action == "pause" and active:
        cur.execute("UPDATE attendance_sessions SET status = 'paused', paused_at = ? WHERE id = ?", (now_str, active["id"]))
        conn.commit()
        cur.execute("SELECT * FROM attendance_sessions WHERE id = ?", (active["id"],))
        row = dict(cur.fetchone())
        conn.close()
        return row

    if action == "resume" and active:
        cur.execute("UPDATE attendance_sessions SET status = 'active' WHERE id = ?", (active["id"],))
        conn.commit()
        cur.execute("SELECT * FROM attendance_sessions WHERE id = ?", (active["id"],))
        row = dict(cur.fetchone())
        conn.close()
        return row

    if action == "stop" and active:
        cur.execute("UPDATE attendance_sessions SET status = 'stopped', ended_at = ? WHERE id = ?", (now_str, active["id"]))
        conn.commit()
        cur.execute("SELECT * FROM attendance_sessions WHERE id = ?", (active["id"],))
        row = dict(cur.fetchone())
        conn.close()
        return row

    conn.close()
    return dict(active) if active else None


def get_active_attendance_session():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM attendance_sessions WHERE status IN ('active', 'paused') ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_cooldown_seconds():
    try:
        val = int(float(get_setting("cooldown_seconds", "60")))
        return max(1, min(3600, val))
    except Exception:
        return 60


def log_student_attendance(student_id, student_name, camera_source="CCTV-1", confidence=1.0, subject="General", class_label="All Classes", session_id=None, bypass_cooldown=False):
    conn = get_connection()
    cursor = conn.cursor()

    now = datetime.datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    sub = (subject or "General").strip()
    cls = (class_label or "All Classes").strip()
    cooldown = 0 if bypass_cooldown else get_cooldown_seconds()

    if cooldown > 0:
        cursor.execute(
            """
            SELECT timestamp FROM attendance
            WHERE student_id = ? AND date = ? AND subject = ?
            ORDER BY id DESC LIMIT 1
            """,
            (student_id, today_str, sub),
        )
        last_row = cursor.fetchone()
        if last_row:
            try:
                last_ts = datetime.datetime.strptime(last_row["timestamp"], "%Y-%m-%d %H:%M:%S")
                if (now - last_ts).total_seconds() < cooldown:
                    conn.close()
                    return {"logged": False, "reason": "cooldown"}
            except Exception:
                pass

    cursor.execute("SELECT id FROM students WHERE student_id = ?", (student_id,))
    stu_row = cursor.fetchone()
    stu_ref_id = stu_row["id"] if stu_row else None

    cursor.execute(
        """
        INSERT INTO attendance (student_id, student_ref_id, student_name, session_id, class_label, subject, date, time, timestamp, camera_source, confidence, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'present')
        """,
        (student_id, stu_ref_id, student_name, session_id, cls, sub, today_str, time_str, now.strftime("%Y-%m-%d %H:%M:%S"), camera_source, float(confidence)),
    )
    conn.commit()
    conn.close()
    return {"logged": True, "student_name": student_name, "subject": sub, "class_label": cls, "time": time_str, "date": today_str}


def get_attendance_logs(date=None, start_date=None, end_date=None, student_id=None, subject=None, allowed_subjects=None, limit=200):
    conn = get_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM attendance WHERE 1=1"
    params = []

    if date:
        query += " AND date = ?"
        params.append(date)
    if subject and subject != "All":
        query += " AND subject = ?"
        params.append(subject)
    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)
    if student_id:
        query += " AND student_id = ?"
        params.append(student_id)
    if allowed_subjects is not None:
        if len(allowed_subjects) == 0:
            conn.close()
            return []
        placeholders = ", ".join(["?"] * len(allowed_subjects))
        query += f" AND subject IN ({placeholders})"
        params.extend(list(allowed_subjects))

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    logs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return logs


def get_distinct_subjects():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM subjects ORDER BY name ASC")
    subj_rows = cursor.fetchall()
    cursor.execute("SELECT DISTINCT subject FROM attendance WHERE subject IS NOT NULL AND subject != ''")
    att_rows = cursor.fetchall()
    cursor.execute("SELECT subjects FROM students WHERE is_active = 1 AND subjects IS NOT NULL AND subjects != ''")
    stu_rows = cursor.fetchall()
    conn.close()

    subjects = {"General", "Computer Networks", "Operating Systems", "Machine Learning", "Database Systems", "Software Engineering"}
    for r in subj_rows:
        if r["name"]:
            subjects.add(r["name"].strip())
    for r in att_rows:
        if r["subject"]:
            subjects.add(r["subject"].strip())
    for r in stu_rows:
        for item in str(r["subjects"]).split(","):
            clean = item.strip()
            if clean:
                subjects.add(clean)
    return sorted(subjects)


def get_recent_attendance(limit=15, allowed_subjects=None, student_id=None):
    conn = get_connection()
    cursor = conn.cursor()
    query = """
        SELECT a.*, s.department, s.photo_path
        FROM attendance a
        LEFT JOIN students s ON a.student_id = s.student_id
        WHERE 1=1
    """
    params = []
    if student_id:
        query += " AND a.student_id = ?"
        params.append(student_id)
    if allowed_subjects is not None:
        if len(allowed_subjects) == 0:
            conn.close()
            return []
        placeholders = ", ".join(["?"] * len(allowed_subjects))
        query += f" AND a.subject IN ({placeholders})"
        params.extend(list(allowed_subjects))

    query += " ORDER BY a.id DESC LIMIT ?"
    params.append(limit)
    cursor.execute(query, params)
    logs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return logs


def get_student_personal_summary(student_id):
    """Computes today's, subject-wise, monthly, and total attendance metrics strictly for one student."""
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    month_str = now.strftime("%Y-%m")

    cur.execute("SELECT * FROM attendance WHERE student_id = ? AND date = ? ORDER BY id DESC", (student_id, today_str))
    today_logs = [dict(r) for r in cur.fetchall()]

    cur.execute("SELECT * FROM attendance WHERE student_id = ? ORDER BY id DESC LIMIT 100", (student_id,))
    history = [dict(r) for r in cur.fetchall()]

    # Subject-wise stats for current month
    month_start = f"{month_str}-01"
    cur.execute("SELECT subject, COUNT(DISTINCT date) as total_days FROM attendance WHERE date >= ? GROUP BY subject", (month_start,))
    total_by_sub = {r["subject"]: r["total_days"] for r in cur.fetchall()}

    cur.execute("SELECT subject, COUNT(DISTINCT date) as present_days FROM attendance WHERE student_id = ? AND date >= ? GROUP BY subject", (student_id, month_start))
    pres_by_sub = {r["subject"]: r["present_days"] for r in cur.fetchall()}

    subjects_breakdown = []
    all_subs = sorted(set(total_by_sub.keys()) | set(pres_by_sub.keys()))
    for sub in all_subs:
        tot = max(1, total_by_sub.get(sub, 1))
        pres = min(tot, pres_by_sub.get(sub, 0))
        abs_d = max(0, tot - pres)
        pct = round((pres / tot) * 100, 1)
        subjects_breakdown.append({
            "subject": sub,
            "total_days": tot,
            "present_days": pres,
            "absent_days": abs_d,
            "percentage": pct,
        })

    # Overall monthly percentage
    cur.execute("SELECT COUNT(DISTINCT date) as wd FROM attendance WHERE date >= ?", (month_start,))
    wd_row = cur.fetchone()
    working_days = wd_row["wd"] if wd_row and wd_row["wd"] > 0 else 1

    cur.execute("SELECT COUNT(DISTINCT date) as pd FROM attendance WHERE student_id = ? AND date >= ?", (student_id, month_start))
    pd_row = cur.fetchone()
    present_days = min(working_days, pd_row["pd"] if pd_row else 0)
    absent_days = max(0, working_days - present_days)
    monthly_pct = round((present_days / working_days) * 100, 1)

    conn.close()
    return {
        "today_status": "Present" if len(today_logs) > 0 else "Absent / Not Marked Yet",
        "today_logs": today_logs,
        "month_year": month_str,
        "working_days": working_days,
        "present_days": present_days,
        "absent_days": absent_days,
        "monthly_percentage": monthly_pct,
        "subject_wise": subjects_breakdown,
        "history": history,
    }


def get_dashboard_stats():
    conn = get_connection()
    cursor = conn.cursor()
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")

    cursor.execute("SELECT COUNT(*) as cnt FROM students WHERE is_active = 1")
    total_students = cursor.fetchone()["cnt"]

    cursor.execute(
        """
        SELECT COUNT(DISTINCT a.student_id) as cnt
        FROM attendance a
        INNER JOIN students s ON a.student_id = s.student_id AND s.is_active = 1
        WHERE a.date = ?
        """,
        (today_str,),
    )
    present_today = cursor.fetchone()["cnt"]

    cursor.execute("SELECT COUNT(*) as cnt FROM teachers WHERE approval_status = 'pending'")
    pending_teachers = cursor.fetchone()["cnt"]

    cursor.execute("SELECT COUNT(*) as cnt FROM teachers WHERE approval_status = 'approved'")
    total_teachers = cursor.fetchone()["cnt"]

    absent_today = max(0, total_students - present_today)
    attendance_rate = round((present_today / total_students * 100), 1) if total_students > 0 else 0.0

    cursor.execute("SELECT COUNT(*) as cnt FROM attendance")
    total_records = cursor.fetchone()["cnt"]

    cursor.execute("SELECT MIN(date) as oldest FROM attendance")
    oldest_date = cursor.fetchone()["oldest"]

    conn.close()
    return {
        "total_students": total_students,
        "total_teachers": total_teachers,
        "pending_teachers": pending_teachers,
        "present_today": present_today,
        "absent_today": absent_today,
        "attendance_rate": attendance_rate,
        "total_records": total_records,
        "oldest_record_date": oldest_date or today_str,
    }


# ----------------- Settings -----------------

def get_setting(key, default=""):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    return row["value"] if row else default


def set_setting(key, value):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO settings (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (key, str(value)),
    )
    conn.commit()
    conn.close()
