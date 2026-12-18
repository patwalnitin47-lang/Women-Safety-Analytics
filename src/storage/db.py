"""SQLite persistence layer for processed datasets, features, and risk scores (Day 6)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.config import DB_PATH


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection, ensuring parent directories exist."""
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def write_table(df: pd.DataFrame, table_name: str, db_path: str | Path | None = None) -> None:
    """Persist a DataFrame to SQLite, replacing existing table snapshot."""
    conn = get_connection(db_path)
    try:
        out = df.copy()
        for col in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[col]):
                out[col] = out[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
        out.to_sql(table_name, conn, if_exists="replace", index=False)
    finally:
        conn.close()


def read_table(table_name: str, db_path: str | Path | None = None) -> pd.DataFrame:
    """Load a table from SQLite into a pandas DataFrame."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    finally:
        conn.close()


def table_exists(table_name: str, db_path: str | Path | None = None) -> bool:
    """Check whether a table exists in the SQLite database."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        )
        return cur.fetchone() is not None
    finally:
        conn.close()
