"""Durable SQLite slot for every scheduler submission identity."""

from contextlib import closing
import sqlite3
from pathlib import Path


class JobRegistry:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                token TEXT PRIMARY KEY, request TEXT NOT NULL, job_id TEXT UNIQUE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            db.commit()

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def reserve(self, token: str, request: str) -> tuple[bool, str | None]:
        with closing(self.connect()) as db, db:
            cursor = db.execute("INSERT OR IGNORE INTO jobs(token, request) VALUES (?, ?)", (token, request))
            saved_request, job_id = db.execute(
                "SELECT request, job_id FROM jobs WHERE token = ?", (token,),
            ).fetchone()
            if saved_request != request:
                raise ValueError(f"Submission request conflict for token {token}")
            return cursor.rowcount == 1, job_id

    def attach(self, token: str, job_id: str) -> None:
        with closing(self.connect()) as db, db:
            row = db.execute("UPDATE jobs SET job_id = ? WHERE token = ? AND (job_id IS NULL OR job_id = ?)",
                             (job_id, token, job_id))
            if row.rowcount != 1:
                raise RuntimeError(f"Conflicting allocation for {token}")

    def release_unsubmitted(self, token: str) -> None:
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM jobs WHERE token = ? AND job_id IS NULL", (token,))
