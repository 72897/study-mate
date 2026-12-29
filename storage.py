"""Keeps accounts, notes and quiz results in one SQLite file. Every query names the user, so nobody reaches the data of others."""
import hashlib
import hmac
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, salt BLOB NOT NULL, password BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS notebooks (
    id INTEGER PRIMARY KEY, user INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL, pages TEXT NOT NULL, chat TEXT NOT NULL DEFAULT '[]', changed TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cards (
    id INTEGER PRIMARY KEY, user INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    notebook INTEGER REFERENCES notebooks(id) ON DELETE CASCADE,
    question TEXT NOT NULL, options TEXT NOT NULL, answer INTEGER NOT NULL, why TEXT NOT NULL,
    box INTEGER NOT NULL DEFAULT 0, due TEXT NOT NULL, UNIQUE (user, question));
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY, user INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    at TEXT NOT NULL, correct INTEGER NOT NULL, total INTEGER NOT NULL);
"""
# A question comes back after 1 day, then 2, 4, 8, 16 and 32 days. A wrong answer starts again.
WAITS = [1, 2, 4, 8, 16, 32]
MOST_NOTEBOOKS = 50


class Problem(ValueError):
    """Something the user can fix. The text is shown on the page."""


def derive(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


class Store:
    def __init__(self, path=None, clock=time.monotonic):
        self.path = path or os.environ.get("STUDY_DB", "study.db")
        self.clock, self.failures = clock, {}
        with self.open() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def open(self):
        # Gradio answers in several threads, so every call gets its own connection
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, name, password):
        name = " ".join((name or "").split())
        if not 2 <= len(name) <= 40:
            raise Problem("Choose a name with 2 to 40 characters.")
        if not 10 <= len(password or "") <= 200:
            raise Problem("Use a password with 10 to 200 characters.")
        salt = os.urandom(16)
        try:
            with self.open() as db:
                user = db.execute("INSERT INTO users (name, salt, password) VALUES (?, ?, ?)", (name, salt, derive(password, salt))).lastrowid
        except sqlite3.IntegrityError:
            raise Problem("This name is already taken.") from None
        return {"id": user, "name": name}

    def login(self, name, password):
        name = " ".join((name or "").split())
        key = name.lower()
        count, since = self.failures.get(key, (0, 0))
        if count >= 5 and self.clock() - since < 900:
            raise Problem("Too many tries. Wait 15 minutes.")
        with self.open() as db:
            row = db.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchone()
        given = derive((password or "")[:200], row["salt"] if row else bytes(16))
        if not row or not hmac.compare_digest(given, row["password"]):
            if len(self.failures) > 10_000:
                self.failures.clear()
            self.failures[key] = (1 if count >= 5 else count + 1, self.clock())
            raise Problem("Name or password is wrong.")
        self.failures.pop(key, None)
        return {"id": row["id"], "name": row["name"]}

    def notebooks(self, user):
        with self.open() as db:
            rows = db.execute("SELECT id, title FROM notebooks WHERE user = ? ORDER BY changed DESC, id DESC", (user,)).fetchall()
        return [(row["title"], row["id"]) for row in rows]

    def save_notebook(self, user, title, pages, chat=()):
        title = " ".join((title or "").split())[:80]
        if not title:
            raise Problem("Give the notes a title.")
        if not pages:
            raise Problem("Upload notes first.")
        with self.open() as db:
            if db.execute("SELECT COUNT(*) FROM notebooks WHERE user = ?", (user,)).fetchone()[0] >= MOST_NOTEBOOKS:
                raise Problem(f"You have {MOST_NOTEBOOKS} notebooks. Delete one first.")
            return db.execute(
                "INSERT INTO notebooks (user, title, pages, chat, changed) VALUES (?, ?, ?, ?, ?)",
                (user, title, json.dumps(pages), json.dumps(list(chat)), datetime.now().isoformat()),
            ).lastrowid

    def open_notebook(self, user, notebook):
        with self.open() as db:
            row = db.execute("SELECT * FROM notebooks WHERE id = ? AND user = ?", (notebook, user)).fetchone()
        if not row:
            raise Problem("Choose one of your notebooks.")
        return {"id": row["id"], "title": row["title"], "pages": [tuple(page) for page in json.loads(row["pages"])], "chat": json.loads(row["chat"])}

    def save_chat(self, user, notebook, chat):
        with self.open() as db:
            db.execute("UPDATE notebooks SET chat = ?, changed = ? WHERE id = ? AND user = ?", (json.dumps(chat), datetime.now().isoformat(), notebook, user))

    def delete_notebook(self, user, notebook):
        with self.open() as db:
            if not db.execute("DELETE FROM notebooks WHERE id = ? AND user = ?", (notebook, user)).rowcount:
                raise Problem("Choose one of your notebooks.")

    def add_cards(self, user, notebook, cards, today=None):
        """Return the cards with their ids. A question that is already known keeps its progress."""
        due = (today or date.today()).isoformat()
        saved = []
        with self.open() as db:
            if notebook and not db.execute("SELECT 1 FROM notebooks WHERE id = ? AND user = ?", (notebook, user)).fetchone():
                notebook = None
            for card in cards:
                db.execute(
                    "INSERT INTO cards (user, notebook, question, options, answer, why, due) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                    (user, notebook, card["question"], json.dumps(card["options"]), card["answer"], card["why"], due),
                )
                row = db.execute("SELECT id FROM cards WHERE user = ? AND question = ?", (user, card["question"])).fetchone()
                saved.append({**card, "id": row["id"]})
        return saved

    def due_cards(self, user, today=None, most=20):
        with self.open() as db:
            rows = db.execute(
                "SELECT * FROM cards WHERE user = ? AND due <= ? ORDER BY due, box, id LIMIT ?",
                (user, (today or date.today()).isoformat(), most),
            ).fetchall()
        return [{"id": row["id"], "question": row["question"], "options": json.loads(row["options"]), "answer": row["answer"], "why": row["why"]} for row in rows]

    def answer(self, user, card, right, today=None):
        """Move the card and return the days until it comes back."""
        with self.open() as db:
            row = db.execute("SELECT box FROM cards WHERE id = ? AND user = ?", (card, user)).fetchone()
            if not row:
                return None
            box = min(row["box"] + 1, len(WAITS)) if right else 1
            wait = WAITS[box - 1]
            due = (today or date.today()) + timedelta(days=wait)
            db.execute("UPDATE cards SET box = ?, due = ? WHERE id = ?", (box, due.isoformat(), card))
        return wait

    def add_result(self, user, correct, total):
        with self.open() as db:
            db.execute("INSERT INTO results (user, at, correct, total) VALUES (?, ?, ?, ?)", (user, date.today().isoformat(), correct, total))

    def progress(self, user, today=None):
        with self.open() as db:
            results = db.execute("SELECT at, correct, total FROM results WHERE user = ? ORDER BY id DESC LIMIT 10", (user,)).fetchall()
            cards = db.execute(
                "SELECT COUNT(*) AS total, COALESCE(SUM(box >= 4), 0) AS firm, COALESCE(SUM(due <= ?), 0) AS due FROM cards WHERE user = ?",
                ((today or date.today()).isoformat(), user),
            ).fetchone()
        return {"cards": dict(cards), "results": [tuple(row) for row in results]}
