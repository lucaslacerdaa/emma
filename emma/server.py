"""Servidor local da interface: API JSON + arquivos estáticos em web/.

Uso: uv run python -m emma.server   →  abre http://127.0.0.1:7860
"""
import io
import json
import queue
import subprocess
import tempfile
import threading
import webbrowser
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, curriculum, pronunciation, speech
from .memory import Memory
from .teacher import MODES, STAGES, Teacher

WEB = config.ROOT / "web"
FFMPEG = "/opt/homebrew/bin/ffmpeg"

memory = Memory()
memory.close_dangling()
teacher = Teacher(memory)
_turn_lock = threading.Lock()

app = FastAPI(title="Emma")

MODE_INFO = {
    "diagnostico": ("Conversa de diagnóstico", "Uns 10 minutos de conversa para a Emma descobrir de onde você parte."),
    "aula": ("Aula do dia", "Aquecimento, revisão, conteúdo novo, prática e conversa."),
    "teste_semanal": ("Mini-teste da semana", "5 minutos para ver se a semana ficou firme."),
    "teste_mensal": ("Teste do mês", "Fala, compreensão, gramática e vocabulário, com nota."),
    "teste_final": ("Teste final", "O fechamento dos 8 meses."),
}
STAGE_NAMES = ["Aquecimento", "Revisão", "Conteúdo novo", "Prática", "Conversa", "Pronúncia", "Fechamento"]


# ---------------------------------------------------------------- utilidades
def decode_audio(data: bytes) -> np.ndarray:
    """Qualquer formato do navegador (webm/opus, mp4, wav) → float32 16 kHz mono, via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(data)
        f.flush()
        out = subprocess.run(
            [FFMPEG, "-v", "error", "-i", f.name, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, check=False,
        )
    if out.returncode != 0 or not out.stdout:
        raise HTTPException(400, "Não consegui ler o áudio gravado.")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def reply_json(reply) -> dict:
    p = reply.parsed
    return {
        "segments": [{"lang": s.lang, "text": s.text, "repeat": s.repeat} for s in p.segments],
        "correction": reply.correction and {k: reply.correction.get(k, "") for k in ("errado", "correto", "porque", "tipo")},
        "vocab": p.vocab,
        "level": p.level,
        "scores": p.scores,
        "stage": reply.stage,
        "seconds": round(reply.seconds, 1),
    }


def lesson_json() -> dict | None:
    l = teacher.lesson
    if not l:
        return None
    return {"mode": l.mode, "title": MODE_INFO[l.mode][0], "minutes": l.minutes, "stage": l.stage,
            "turns": l.student_turns}


def state() -> dict:
    s = memory.student()
    w = curriculum.week(s["week"])
    mode = teacher.suggested_mode()
    return {
        "name": s["name"],
        "level": s["level"] if s["diagnosed"] else None,
        "diagnosed": bool(s["diagnosed"]),
        "week": s["week"],
        "totalWeeks": config.TOTAL_WEEKS,
        "month": curriculum.month_of(s["week"]),
        "lessonInWeek": s["lessons_in_week"],
        "lessonsPerWeek": config.LESSONS_PER_WEEK,
        "theme": w["tema"],
        "objectives": w["objetivos"],
        "grammar": w["gramatica"],
        "roleplay": w.get("roleplay", ""),
        "weekVocab": w.get("vocabulario") or [],
        "pronunciationFocus": w.get("pronuncia", ""),
        "suggested": {"mode": mode, "title": MODE_INFO[mode][0], "description": MODE_INFO[mode][1]},
        "modes": [{"mode": k, "title": v[0], "description": v[1]} for k, v in MODE_INFO.items()],
        "due": memory.due_count(),
        "streak": memory.streak(),
        "lessons": memory.lesson_count(),
        "vocabCount": memory.vocab_count(),
        "lastSummary": summary if memory.has_history() and "sendo escrito" not in (summary := memory.last_summary()) else None,
        "lesson": lesson_json(),
        "stages": STAGE_NAMES,
        "model": config.LLM_MODEL,
    }


# ---------------------------------------------------------------- API
class NameIn(BaseModel):
    name: str


class StartIn(BaseModel):
    mode: str | None = None


class TextIn(BaseModel):
    text: str


class SpeakIn(BaseModel):
    text: str
    lang: str = "en"
    slow: bool = False


class LevelIn(BaseModel):
    level: str


class WeekIn(BaseModel):
    week: int


class GradeIn(BaseModel):
    id: int
    quality: int


@app.get("/api/state")
def get_state():
    return state()


@app.post("/api/name")
def set_name(body: NameIn):
    memory.set_name(body.name)
    return state()


@app.post("/api/level")
def set_level(body: LevelIn):
    memory.set_level(body.level, from_diagnostic=True)
    return state()


@app.post("/api/week")
def set_week(body: WeekIn):
    memory.set_week(body.week)
    return state()


def _ndjson(events):
    """Converte os eventos do professor em linhas JSON: meta → segment… → done.

    O turno roda numa thread própria e vai até o fim mesmo se o navegador desconectar no meio;
    a resposta HTTP só lê da fila. Assim a trava nunca fica presa e a memória da aula fica consistente."""
    out: queue.Queue = queue.Queue()

    def work():
        with _turn_lock:
            try:
                for kind, value in events():
                    if kind == "meta":
                        c = value["correction"]
                        ev = {"type": "meta", "correction": c and {k: c.get(k, "") for k in ("errado", "correto", "porque", "tipo")}}
                    elif kind == "segment":
                        ev = {"type": "segment", "lang": value.lang, "text": value.text, "repeat": value.repeat}
                    elif kind == "recap":
                        ev = {"type": "recap", "recap": value}
                    else:
                        ev = {"type": "done", "reply": value and reply_json(value), "state": state()}
                    out.put(json.dumps(ev, ensure_ascii=False) + "\n")
            except Exception as e:  # o navegador recebe o erro em vez de uma conexão cortada
                out.put(json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False) + "\n")
            finally:
                out.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (line := out.get()) is not None:
        yield line


@app.post("/api/lesson/start")
def start(body: StartIn):
    mode = body.mode if body.mode in MODES else None

    def events():
        if teacher.lesson:
            teacher.finish(background_summary=True)
        yield from teacher.start_stream(mode)
    return StreamingResponse(_ndjson(events), media_type="application/x-ndjson")


@app.post("/api/prepare")
def prepare(body: StartIn):
    def run():
        if _turn_lock.acquire(blocking=False):  # se houver um turno em andamento, não atrapalha
            try:
                teacher.prepare(body.mode if body.mode in MODES else None)
            finally:
                _turn_lock.release()
    threading.Thread(target=run, daemon=True).start()
    return {"ok": True}


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    pcm = decode_audio(await audio.read())
    if pcm.size < 16000 * 0.3:
        return {"text": "", "confidence": 0.0, "language": "en"}
    text, lang, conf = speech.transcribe(pcm)
    return {"text": text, "confidence": round(conf, 2), "language": lang}


@app.post("/api/lesson/turn")
def turn(body: TextIn, confidence: float = 1.0):
    if not teacher.lesson:
        raise HTTPException(409, "Nenhuma aula em andamento.")
    return StreamingResponse(_ndjson(lambda: teacher.reply_stream(body.text, confidence)),
                             media_type="application/x-ndjson")


@app.post("/api/lesson/end")
def end():
    """Primeiro o resumo numérico da aula (a tela abre na hora), depois a fala de fechamento em streaming."""
    def events():
        l = teacher.lesson
        if not l:
            yield "recap", None
            yield "reply", None
            return
        yield "recap", {
            "minutes": max(1, l.minutes),
            "turns": l.student_turns,
            "corrections": [{k: c.get(k, "") for k in ("errado", "correto", "porque")} for c in l.corrections],
            "vocab": l.vocab,
            "mode": l.mode,
            "title": MODE_INFO[l.mode][0],
        }
        closing = None
        for kind, value in teacher.finish_stream(background_summary=True):
            if kind == "reply":
                closing = value
            elif kind == "segment":
                yield kind, value
        yield "reply", closing
    return StreamingResponse(_ndjson(events), media_type="application/x-ndjson")


@app.post("/api/speak")
def speak(body: SpeakIn):
    from .tags import Segment
    level = memory.student()["level"]
    audio = speech.synthesize([Segment(body.lang, body.text, repeat=body.slow)], level)
    return Response(wav_bytes(audio, speech.SAMPLE_RATE_TTS), media_type="audio/wav")


@app.post("/api/pronunciation")
async def pron(audio: UploadFile = File(...), target: str = Form(...)):
    pcm = decode_audio(await audio.read())
    r = pronunciation.score(pcm, target, sample_rate=16000)
    memory.add_pronunciation(target, r.score, [w.__dict__ for w in r.words])
    return {
        "score": r.score,
        "words": [{"word": w.word, "score": w.score, "expected": w.expected, "heard": w.heard} for w in r.words],
        "tips": r.tips,
        "heard": r.heard_phonemes,
    }


@app.get("/api/pronunciation/phrases")
def phrases():
    w = curriculum.week(memory.student()["week"])
    own = [r["target"] for r in memory.pronunciation_history(50)]
    vocab = [v for v in (w.get("vocabulario") or []) if " " in v]
    base = [
        "I think this is the best hotel in the city.",
        "Is this a ship or a sheep?",
        "I worked, played and wanted to rest.",
        "She speaks three languages.",
        "The weather is really nice this morning.",
        "Hello, how have you been?",
    ]
    history = [{"target": r["target"], "score": r["score"], "date": r["taken_at"][:10]} for r in memory.pronunciation_history(12)]
    return {"week": vocab[:6], "classic": base, "recent": list(dict.fromkeys(own))[:6], "history": history,
            "focus": w.get("pronuncia", "")}


@app.get("/api/review")
def review():
    return {"cards": memory.due_cards(30), "due": memory.due_count()}


@app.post("/api/review/grade")
def grade(body: GradeIn):
    memory.grade_card(body.id, body.quality)
    return {"due": memory.due_count()}


@app.get("/api/progress")
def progress():
    weeks = [{"n": n, "level": w["nivel"], "theme": w["tema"], "month": curriculum.month_of(n)}
             for n, w in curriculum.all_weeks().items()]
    scores = [dict(r) for r in memory.scores()]
    errors = [{"count": e["count"], "type": e["type"], "wrong": e["wrong"], "correct": e["correct"],
               "last": e["last_seen"][:10]} for e in memory.recurring_errors(40)]
    vocab = [dict(r) for r in memory.db.execute(
        "SELECT word, translation, example, week FROM vocab ORDER BY id DESC")]
    lessons = [dict(r) for r in memory.db.execute(
        "SELECT substr(started_at,1,10) AS date, week, mode, summary FROM lessons "
        "WHERE ended_at IS NOT NULL AND summary NOT IN ('Aula iniciada e encerrada sem prática.', 'Aula interrompida.') "
        "ORDER BY id DESC LIMIT 20")]
    pron = [{"target": r["target"], "score": r["score"], "date": r["taken_at"][:10]} for r in memory.pronunciation_history(30)]
    return {"weeks": weeks, "scores": scores, "errors": errors, "vocab": vocab, "lessons": lessons,
            "pronunciation": pron, "state": state()}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/", StaticFiles(directory=WEB), name="web")


def main():
    print(f"Preparando a Emma (modelo {config.LLM_MODEL})... isso leva alguns segundos.")
    teacher.warmup()
    speech.warmup()
    port = 7860
    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    print(f"Pronto: http://127.0.0.1:{port}  (Ctrl+C para sair)")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
