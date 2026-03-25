"""
database.py  –  SQLite3 layer for Face Recognition System
"""
import sqlite3, os, uuid, hashlib, secrets
from datetime import datetime, date

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "db", "facerec.db")
_tokens: dict = {}


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c


def init_db():
    c = _conn()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS identities (
        id           TEXT PRIMARY KEY,
        name         TEXT UNIQUE NOT NULL,
        label        TEXT,
        department   TEXT,
        sample_count INTEGER DEFAULT 0,
        verify_count INTEGER DEFAULT 0,
        added_at     TEXT DEFAULT (datetime('now')),
        active       INTEGER DEFAULT 1
    );
    CREATE TABLE IF NOT EXISTS recognitions (
        id           TEXT PRIMARY KEY,
        identity     TEXT,
        confidence   REAL,
        method       TEXT DEFAULT 'identify',
        session_id   TEXT,
        ts           TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS sessions (
        id         TEXT PRIMARY KEY,
        name       TEXT NOT NULL,
        context    TEXT DEFAULT '',
        started_at TEXT DEFAULT (datetime('now')),
        ended_at   TEXT,
        active     INTEGER DEFAULT 1
    );
    CREATE TABLE IF NOT EXISTS attendance (
        id           TEXT PRIMARY KEY,
        session_id   TEXT NOT NULL REFERENCES sessions(id),
        identity     TEXT NOT NULL,
        confidence   REAL DEFAULT 0,
        ts           TEXT DEFAULT (datetime('now')),
        UNIQUE(session_id, identity)
    );
    CREATE TABLE IF NOT EXISTS users (
        id       TEXT PRIMARY KEY,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role     TEXT DEFAULT 'admin'
    );
    """)
    pw = hashlib.sha256(b"admin123").hexdigest()
    c.execute("INSERT OR IGNORE INTO users(id,username,password) VALUES(?,?,?)",
              (str(uuid.uuid4()), "admin", pw))
    c.commit(); c.close()
    print(f"[DB] ready → {DB_PATH}")


# ── Auth ──────────────────────────────────────────────────────────────────────
def login(u, p):
    c = _conn()
    h = hashlib.sha256(p.encode()).hexdigest()
    r = c.execute("SELECT * FROM users WHERE username=? AND password=?", (u, h)).fetchone()
    c.close()
    if not r: return None
    tok = secrets.token_hex(32)
    _tokens[tok] = {"username": u, "role": r["role"]}
    return tok

def verify_tok(tok):
    return _tokens.get(tok or "")


# ── Identities ────────────────────────────────────────────────────────────────
def upsert_identity(name, label="", department="", sample_count=0):
    c = _conn()
    r = c.execute("SELECT id FROM identities WHERE name=?", (name,)).fetchone()
    if r:
        c.execute("UPDATE identities SET label=COALESCE(NULLIF(?,''),label), "
                  "department=COALESCE(NULLIF(?,''),department), sample_count=? WHERE name=?",
                  (label, department, sample_count, name))
    else:
        c.execute("INSERT INTO identities(id,name,label,department,sample_count) VALUES(?,?,?,?,?)",
                  (str(uuid.uuid4()), name, label, department, sample_count))
    c.commit(); c.close()

def set_samples(name, count):
    c = _conn()
    c.execute("UPDATE identities SET sample_count=? WHERE name=?", (count, name))
    c.commit(); c.close()

def delete_identity(name):
    c = _conn()
    c.execute("DELETE FROM identities WHERE name=?", (name,))
    c.commit(); c.close()

def get_identities():
    c = _conn()
    rows = c.execute("SELECT * FROM identities WHERE active=1 ORDER BY name").fetchall()
    c.close()
    return [dict(r) for r in rows]


# ── Recognition log ───────────────────────────────────────────────────────────
def log_recognition(identity, confidence, method="identify", session_id=""):
    c = _conn()
    c.execute("INSERT INTO recognitions(id,identity,confidence,method,session_id) VALUES(?,?,?,?,?)",
              (str(uuid.uuid4()), identity, confidence, method, session_id))
    c.commit(); c.close()


# ── Sessions ──────────────────────────────────────────────────────────────────
def create_session(name, context=""):
    sid = str(uuid.uuid4())
    c   = _conn()
    c.execute("INSERT INTO sessions(id,name,context) VALUES(?,?,?)", (sid, name, context))
    c.commit(); c.close()
    return sid

def end_session(sid):
    c = _conn()
    c.execute("UPDATE sessions SET active=0, ended_at=datetime('now') WHERE id=?", (sid,))
    c.commit(); c.close()

def get_sessions(active_only=False):
    c = _conn()
    sql = """SELECT s.*,
                    (SELECT COUNT(*) FROM attendance a WHERE a.session_id=s.id) AS present_count
             FROM sessions s"""
    if active_only: sql += " WHERE s.active=1"
    sql += " ORDER BY s.started_at DESC"
    rows = c.execute(sql).fetchall(); c.close()
    return [dict(r) for r in rows]


# ── Attendance ────────────────────────────────────────────────────────────────
def mark_attendance(session_id, identity, confidence):
    c = _conn()
    try:
        c.execute("INSERT INTO attendance(id,session_id,identity,confidence) VALUES(?,?,?,?)",
                  (str(uuid.uuid4()), session_id, identity, confidence))
        c.commit(); return True
    except sqlite3.IntegrityError: return False
    finally: c.close()

def get_session_attendance(session_id):
    c    = _conn()
    rows = c.execute("SELECT * FROM attendance WHERE session_id=? ORDER BY ts", (session_id,)).fetchall()
    c.close()
    return [dict(r) for r in rows]


# ── Stats ─────────────────────────────────────────────────────────────────────
def stats():
    today = date.today().isoformat()
    c = _conn()
    s = {
        "total_identities":   c.execute("SELECT COUNT(*) FROM identities WHERE active=1").fetchone()[0],
        "active_sessions":    c.execute("SELECT COUNT(*) FROM sessions WHERE active=1").fetchone()[0],
        "today_recognitions": c.execute("SELECT COUNT(*) FROM recognitions WHERE ts LIKE ?", (today+"%",)).fetchone()[0],
        "today_unique":       c.execute("SELECT COUNT(DISTINCT identity) FROM recognitions WHERE ts LIKE ?", (today+"%",)).fetchone()[0],
        "total_recognitions": c.execute("SELECT COUNT(*) FROM recognitions").fetchone()[0],
    }
    c.close(); return s


# ── Recognition history ───────────────────────────────────────────────────────
def get_history(limit=100, identity=None):
    c  = _conn()
    if identity:
        rows = c.execute("SELECT * FROM recognitions WHERE identity=? ORDER BY ts DESC LIMIT ?",
                         (identity, limit)).fetchall()
    else:
        rows = c.execute("SELECT * FROM recognitions ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
    c.close()
    return [dict(r) for r in rows]


# ── Report ────────────────────────────────────────────────────────────────────
def report(from_d=None, to_d=None):
    c   = _conn()
    sql = "SELECT * FROM recognitions WHERE 1=1"
    params = []
    if from_d: sql += " AND ts >= ?"; params.append(from_d)
    if to_d:   sql += " AND ts <= ?"; params.append(to_d + " 23:59:59")
    sql += " ORDER BY ts DESC"
    rows = c.execute(sql, params).fetchall(); c.close()
    return [dict(r) for r in rows]
