"""Store chat conversations in a local SQLite database."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).with_name("chat_history.db")


@contextmanager
def connect():
    """Open the database, save the changes and always close it."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db():
    """Create the tables if they do not exist yet."""
    with connect() as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   title TEXT NOT NULL,
                   created_at TEXT NOT NULL
               )"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS messages (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   conversation_id INTEGER NOT NULL
                       REFERENCES conversations(id) ON DELETE CASCADE,
                   role TEXT NOT NULL,
                   content TEXT NOT NULL,
                   created_at TEXT NOT NULL
               )"""
        )


def now():
    return datetime.now().isoformat(timespec="seconds")


def create_conversation(title):
    """Start a new conversation and return its id."""
    with connect() as db:
        cursor = db.execute("INSERT INTO conversations (title, created_at) VALUES (?, ?)", (title, now()))
        return cursor.lastrowid


def save_message(conversation_id, role, content):
    with connect() as db:
        db.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, now()),
        )


def list_conversations():
    """Return all conversations, newest first."""
    with connect() as db:
        rows = db.execute("SELECT id, title FROM conversations ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


def load_messages(conversation_id):
    with connect() as db:
        rows = db.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_conversation(conversation_id):
    """Delete a conversation together with its messages."""
    with connect() as db:
        db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
