"""SQLite persistence for completed object inspections."""

import sqlite3
from datetime import datetime, timezone
from typing import Any

from config.settings import OUTPUTS_DIR

DATABASE_PATH = OUTPUTS_DIR / "inspections.db"


def _connect() -> sqlite3.Connection:
    """Open a row-addressable SQLite connection after ensuring its directory."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    """Create the inspection table if this is the first API startup."""
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                object_class TEXT NOT NULL,
                length REAL NOT NULL,
                width REAL NOT NULL,
                height REAL,
                unit TEXT NOT NULL CHECK (unit IN ('mm', 'cm')),
                status TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL'))
            )
            """
        )


def save_inspection(record: dict[str, Any]) -> dict[str, Any]:
    """Persist one validated inspection record and return it with its ID."""
    timestamp = record.get("timestamp") or datetime.now(timezone.utc).isoformat()
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO inspections
                (timestamp, object_class, length, width, height, unit, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                record["object_class"],
                record["length"],
                record["width"],
                record.get("height"),
                record["unit"],
                record["status"],
            ),
        )
        inspection_id = cursor.lastrowid
    return {"id": inspection_id, **record, "timestamp": timestamp}


def list_inspections(limit: int = 500) -> list[dict[str, Any]]:
    """Return newest inspection rows first."""
    if limit <= 0:
        raise ValueError("limit must be positive.")
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, object_class, length, width, height, unit, status
            FROM inspections
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
