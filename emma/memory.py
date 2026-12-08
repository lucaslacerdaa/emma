"""Memória do aluno em SQLite: nível, aulas, erros, vocabulário, revisões e notas."""
import json
import sqlite3
from datetime import date, datetime, timedelta

from . import config, srs

SCHEMA = """
CREATE TABLE IF NOT EXISTS student (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    level TEXT NOT NULL DEFAULT 'A1',
    week INTEGER NOT NULL DEFAULT 1,
    lessons_in_week INTEGER NOT NULL DEFAULT 0,
    diagnosed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    week INTEGER NOT NULL,
    mode TEXT NOT NULL,
    summary TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    lesson_id INTEGER NOT NULL REFERENCES lessons(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY,
    type TEXT NOT NULL,
    wrong TEXT NOT NULL,
    correct TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    UNIQUE (wrong, correct)
);
CREATE TABLE IF NOT EXISTS vocab (
    id INTEGER PRIMARY KEY,
    word TEXT NOT NULL UNIQUE,
    translation TEXT,
    example TEXT,
    week INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cards (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,          -- 'vocab' ou 'error'
    ref_id INTEGER NOT NULL,
    ease REAL NOT NULL DEFAULT 2.5,
    interval INTEGER NOT NULL DEFAULT 0,
    reps INTEGER NOT NULL DEFAULT 0,
    due TEXT NOT NULL,
    UNIQUE (kind, ref_id)
);
CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY,
    taken_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    week INTEGER NOT NULL,
    level TEXT,
    fala INTEGER, compreensao INTEGER, gramatica INTEGER, vocabulario INTEGER
);
CREATE TABLE IF NOT EXISTS pronunciation (
    id INTEGER PRIMARY KEY,
    taken_at TEXT NOT NULL,
    target TEXT NOT NULL,
    score INTEGER NOT NULL,
    details TEXT
);
"""

# Aula que realmente teve prática (exclui sessões abertas e fechadas sem conversa).
PRACTICED = ("ended_at IS NOT NULL AND COALESCE(summary, '') NOT IN "
             "('Aula iniciada e encerrada sem prática.', 'Aula interrompida.')")

LEVEL_START_WEEK = {"A1": 1, "A2": 5, "A2+": 9, "B1": 13, "B1+": 17, "B2": 25}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _int(v) -> int | None:
    try:
        return max(0, min(100, int(float(str(v).strip().rstrip("%")))))
    except (TypeError, ValueError):
        return None


class Memory:
    def __init__(self, path=config.DB_PATH):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO student (id, created_at) VALUES (1, ?)", (_now(),))
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(student)")}
        if "name" not in cols:
            self.db.execute("ALTER TABLE student ADD COLUMN name TEXT")
        self.db.commit()

    # ---------- aluno ----------
    def student(self) -> sqlite3.Row:
        return self.db.execute("SELECT * FROM student WHERE id = 1").fetchone()

    def has_history(self) -> bool:
        return self.db.execute(f"SELECT COUNT(*) FROM lessons WHERE {PRACTICED}").fetchone()[0] > 0

    def set_level(self, level: str, from_diagnostic: bool = False) -> None:
        if level not in LEVEL_START_WEEK:
            return
        s = self.student()
        if from_diagnostic and not s["diagnosed"]:
            # Diagnóstico define a semana inicial; depois disso o nível não move a semana.
            self.db.execute(
                "UPDATE student SET level = ?, week = ?, lessons_in_week = 0, diagnosed = 1 WHERE id = 1",
                (level, LEVEL_START_WEEK[level]),
            )
        else:
            self.db.execute("UPDATE student SET level = ?, diagnosed = 1 WHERE id = 1", (level,))
        self.db.commit()

    def set_name(self, name: str) -> None:
        self.db.execute("UPDATE student SET name = ? WHERE id = 1", (name.strip()[:40] or None,))
        self.db.commit()

    def streak(self) -> int:
        """Dias seguidos (até hoje ou ontem) com pelo menos uma aula concluída."""
        days = {date.fromisoformat(r[0][:10]) for r in self.db.execute(
            f"SELECT started_at FROM lessons WHERE {PRACTICED}")}
        d = date.today() if date.today() in days else date.today() - timedelta(days=1)
        n = 0
        while d in days:
            n, d = n + 1, d - timedelta(days=1)
        return n

    def close_dangling(self) -> None:
        """Aulas que ficaram abertas (programa fechado no meio) não contam."""
        self.db.execute("UPDATE lessons SET ended_at = started_at, summary = COALESCE(summary, 'Aula interrompida.') "
                        "WHERE ended_at IS NULL")
        self.db.commit()

    def advance_week(self) -> int:
        week = min(config.TOTAL_WEEKS, self.student()["week"] + 1)
        self.db.execute("UPDATE student SET week = ?, lessons_in_week = 0 WHERE id = 1", (week,))
        self.db.commit()
        return week

    def set_week(self, week: int) -> None:
        week = max(1, min(config.TOTAL_WEEKS, week))
        self.db.execute("UPDATE student SET week = ?, lessons_in_week = 0 WHERE id = 1", (week,))
        self.db.commit()

    # ---------- aulas ----------
    def start_lesson(self, mode: str) -> int:
        cur = self.db.execute(
            "INSERT INTO lessons (started_at, week, mode) VALUES (?, ?, ?)",
            (_now(), self.student()["week"], mode),
        )
        self.db.commit()
        return cur.lastrowid

    def end_lesson(self, lesson_id: int, summary: str, counts: bool = True) -> None:
        self.db.execute("UPDATE lessons SET ended_at = ?, summary = ? WHERE id = ?", (_now(), summary, lesson_id))
        if counts:
            self.db.execute("UPDATE student SET lessons_in_week = lessons_in_week + 1 WHERE id = 1")
        self.db.commit()

    def set_summary(self, lesson_id: int, summary: str) -> None:
        self.db.execute("UPDATE lessons SET summary = ? WHERE id = ?", (summary, lesson_id))
        self.db.commit()

    def add_message(self, lesson_id: int, role: str, content: str) -> None:
        self.db.execute(
            "INSERT INTO messages (lesson_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (lesson_id, role, content, _now()),
        )
        self.db.commit()

    def messages(self, lesson_id: int) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM messages WHERE lesson_id = ? ORDER BY id", (lesson_id,)).fetchall()

    def last_summary(self) -> str:
        row = self.db.execute(
            f"SELECT summary, ended_at FROM lessons WHERE {PRACTICED} ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return f"({row['ended_at'][:10]}) {row['summary']}" if row else "Nenhuma aula anterior."

    def lesson_count(self) -> int:
        return self.db.execute(f"SELECT COUNT(*) FROM lessons WHERE {PRACTICED}").fetchone()[0]

    # ---------- erros e vocabulário ----------
    def add_error(self, kind: str, wrong: str, correct: str) -> None:
        wrong, correct = wrong.strip(), correct.strip()
        if not wrong or not correct or wrong.lower() == correct.lower():
            return
        now = _now()
        self.db.execute(
            """INSERT INTO errors (type, wrong, correct, first_seen, last_seen) VALUES (?, ?, ?, ?, ?)
               ON CONFLICT (wrong, correct) DO UPDATE SET count = count + 1, last_seen = excluded.last_seen""",
            (kind or "gramática", wrong, correct, now, now),
        )
        err_id = self.db.execute("SELECT id FROM errors WHERE wrong = ? AND correct = ?", (wrong, correct)).fetchone()[0]
        self._ensure_card("error", err_id)
        self.db.commit()

    def add_vocab(self, word: str, translation: str = "", example: str = "") -> None:
        word = word.strip()
        if not word:
            return
        self.db.execute(
            "INSERT OR IGNORE INTO vocab (word, translation, example, week, created_at) VALUES (?, ?, ?, ?, ?)",
            (word, translation.strip(), example.strip(), self.student()["week"], _now()),
        )
        vid = self.db.execute("SELECT id FROM vocab WHERE word = ?", (word,)).fetchone()[0]
        self._ensure_card("vocab", vid)
        self.db.commit()

    def recurring_errors(self, limit: int = 6) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM errors ORDER BY count DESC, last_seen DESC LIMIT ?", (limit,)
        ).fetchall()

    def vocab_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM vocab").fetchone()[0]

    # ---------- revisão espaçada ----------
    def _ensure_card(self, kind: str, ref_id: int) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO cards (kind, ref_id, due) VALUES (?, ?, ?)",
            (kind, ref_id, date.today().isoformat()),
        )

    def due_cards(self, limit: int = 8) -> list[dict]:
        rows = self.db.execute(
            """SELECT c.*, v.word, v.translation, v.example, e.wrong, e.correct, e.type AS etype
               FROM cards c
               LEFT JOIN vocab v ON c.kind = 'vocab' AND v.id = c.ref_id
               LEFT JOIN errors e ON c.kind = 'error' AND e.id = c.ref_id
               WHERE c.due <= ? ORDER BY c.due, c.reps LIMIT ?""",
            (date.today().isoformat(), limit),
        ).fetchall()
        cards = []
        for r in rows:
            if r["kind"] == "vocab":
                front, back = r["word"], f"{r['translation'] or ''} — {r['example'] or ''}".strip(" —")
            else:
                front, back = f"Corrija: {r['wrong']}", r["correct"]
            cards.append({"id": r["id"], "kind": r["kind"], "front": front, "back": back})
        return cards

    def due_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM cards WHERE due <= ?", (date.today().isoformat(),)).fetchone()[0]

    def grade_card(self, card_id: int, quality: int) -> None:
        r = self.db.execute("SELECT * FROM cards WHERE id = ?", (card_id,)).fetchone()
        if not r:
            return
        new = srs.review(srs.Card(r["ease"], r["interval"], r["reps"]), quality)
        self.db.execute(
            "UPDATE cards SET ease = ?, interval = ?, reps = ?, due = ? WHERE id = ?",
            (new.ease, new.interval, new.reps, new.due.isoformat(), card_id),
        )
        self.db.commit()

    def review_text(self, limit: int = 6) -> str:
        cards = self.due_cards(limit)
        if not cards:
            return "Nada pendente hoje; reutilize vocabulário das semanas anteriores."
        return "; ".join(
            f"{c['front']} ({c['back']})" if c["kind"] == "vocab" else f"{c['front']} → {c['back']}" for c in cards
        )

    # ---------- avaliações ----------
    def add_score(self, attrs: dict, level: str | None) -> None:
        self.db.execute(
            """INSERT INTO scores (taken_at, kind, week, level, fala, compreensao, gramatica, vocabulario)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                _now(), attrs.get("tipo", "semanal"), self.student()["week"], level or self.student()["level"],
                _int(attrs.get("fala")), _int(attrs.get("compreensao") or attrs.get("compreensão")),
                _int(attrs.get("gramatica") or attrs.get("gramática")), _int(attrs.get("vocabulario") or attrs.get("vocabulário")),
            ),
        )
        self.db.commit()

    def scores(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM scores ORDER BY id").fetchall()

    def add_pronunciation(self, target: str, score: int, details: list) -> None:
        self.db.execute(
            "INSERT INTO pronunciation (taken_at, target, score, details) VALUES (?, ?, ?, ?)",
            (_now(), target, score, json.dumps(details, ensure_ascii=False)),
        )
        self.db.commit()

    def pronunciation_history(self, limit: int = 30) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM pronunciation ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
