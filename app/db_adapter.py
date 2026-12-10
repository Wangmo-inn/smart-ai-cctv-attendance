import os
import re
import sqlite3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def get_database_url():
    url = os.getenv("DATABASE_URL", "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


def is_postgres():
    return get_database_url().startswith("postgresql://")


def get_sqlite_path():
    return os.getenv("DB_PATH", os.path.join(DATA_DIR, "smart_attendance.db"))


class CompatRow(dict):
    """Dictionary row supporting key access, .get(), dict(row), AND positional index access."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self._values = [v for _, v in pairs]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


def _translate_qmarks_to_percent_s(sql):
    """Replaces ? placeholders with %s outside single-quoted string literals."""
    out = []
    in_single = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == "?" and not in_single:
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


class CompatCursor:
    def __init__(self, raw_cursor, backend):
        self._cur = raw_cursor
        self._backend = backend
        self.lastrowid = None
        self.rowcount = 0

    def execute(self, sql, params=None):
        params = tuple(params) if params is not None else ()
        if self._backend == "postgres":
            pg_sql = _translate_qmarks_to_percent_s(sql)
            self._cur.execute(pg_sql, params)
            self.rowcount = getattr(self._cur, "rowcount", 0)
            self.lastrowid = None
        else:
            self._cur.execute(sql, params)
            self.rowcount = getattr(self._cur, "rowcount", 0)
            self.lastrowid = getattr(self._cur, "lastrowid", None)
        return self

    def execute_insert(self, sql, params=None):
        """Executes an INSERT and returns the inserted row id across both SQLite and PostgreSQL."""
        params = tuple(params) if params is not None else ()
        if self._backend == "postgres":
            pg_sql = _translate_qmarks_to_percent_s(sql).rstrip().rstrip(";")
            if "RETURNING" not in pg_sql.upper():
                pg_sql = f"{pg_sql} RETURNING id"
            self._cur.execute(pg_sql, params)
            row = self._cur.fetchone()
            self.rowcount = getattr(self._cur, "rowcount", 1)
            if isinstance(row, dict):
                self.lastrowid = row.get("id")
            elif row:
                self.lastrowid = row[0]
            return self.lastrowid
        else:
            self._cur.execute(sql, params)
            self.rowcount = getattr(self._cur, "rowcount", 1)
            self.lastrowid = self._cur.lastrowid
            return self.lastrowid

    def _wrap_row(self, row):
        if row is None:
            return None
        if isinstance(row, CompatRow):
            return row
        if isinstance(row, sqlite3.Row):
            return CompatRow([(k, row[k]) for k in row.keys()])
        if isinstance(row, dict):
            return CompatRow(list(row.items()))
        if self._cur.description:
            cols = [d[0] for d in self._cur.description]
            return CompatRow(list(zip(cols, row)))
        return row

    def fetchone(self):
        return self._wrap_row(self._cur.fetchone())

    def fetchall(self):
        return [self._wrap_row(r) for r in self._cur.fetchall()]

    def executescript(self, script_sql):
        if self._backend == "sqlite":
            self._cur.executescript(script_sql)
        else:
            # Execute semicolon-separated DDL statements cleanly in PostgreSQL
            statements = [s.strip() for s in script_sql.split(";") if s.strip()]
            for stmt in statements:
                self._cur.execute(stmt)

    def __getattr__(self, item):
        return getattr(self._cur, item)


class CompatConnection:
    def __init__(self, raw_conn, backend):
        self._conn = raw_conn
        self._backend = backend

    def cursor(self):
        if self._backend == "postgres":
            try:
                import psycopg2.extras
                return CompatCursor(self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor), "postgres")
            except ImportError:
                return CompatCursor(self._conn.cursor(), "postgres")
        return CompatCursor(self._conn.cursor(), "sqlite")

    def execute(self, sql, params=None):
        cur = self.cursor()
        cur.execute(sql, params)
        return cur

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()

    @property
    def backend(self):
        return self._backend


def get_connection():
    """Returns a unified CompatConnection for PostgreSQL (when DATABASE_URL is set) or SQLite."""
    db_url = get_database_url()
    if db_url.startswith("postgresql://"):
        try:
            import psycopg2
            conn = psycopg2.connect(db_url)
            return CompatConnection(conn, "postgres")
        except ImportError:
            import psycopg
            from psycopg.rows import dict_row
            conn = psycopg.connect(db_url, row_factory=dict_row)
            return CompatConnection(conn, "postgres")

    db_path = get_sqlite_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return CompatConnection(conn, "sqlite")
