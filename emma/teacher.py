"""Orquestrador: monta o prompt com o contexto do aluno, conversa com o LLM e grava a memória."""
import difflib
import json
import re
import threading
import time
from datetime import datetime
from dataclasses import dataclass, field

import ollama

from . import config, curriculum
from .memory import Memory
from .tags import Parsed, looks_portuguese, parse


_CLOSE = re.compile(r"\[/(EN|PT|REPEAT)\]", re.IGNORECASE)


def _kickoff(mode: str) -> str:
    return {
        "diagnostico": "[SISTEMA] O aluno acabou de entrar pela primeira vez. Comece.",
        "aula": "[SISTEMA] O aluno entrou na aula. Comece pelo aquecimento.",
    }.get(mode, "[SISTEMA] O aluno entrou para o teste. Explique em uma frase e faça a primeira pergunta.")


def _last(events):
    for kind, value in events:
        if kind == "reply":
            return value


def _norm(s: str) -> str:
    return re.sub(r"[^a-z' ]", "", s.lower()).strip()

MODES = {
    "diagnostico": (
        "PRIMEIRA SESSÃO. Não há histórico. Apresente-se, explique as aulas em poucas frases e aplique o "
        "teste diagnóstico oral, UMA pergunta por vez, de dificuldade crescente (A1 até B2). "
        "Depois de 8 a 12 perguntas, informe o nível com [NIVEL valor=\"...\"], as notas com "
        "[NOTA tipo=\"diagnostico\" ...] e resuma o plano dos 8 meses. Não cite número de semana: o sistema "
        "escolhe a semana inicial a partir do nível (A1 começa no mês 1, A2 no mês 2, B1 no mês 4, B2 no mês 7)."
    ),
    "aula": "Aula normal do currículo, seguindo a ESTRUTURA DE CADA AULA.",
    "teste_semanal": (
        "MINI-TESTE ORAL DA SEMANA (5 minutos). Faça de 5 a 6 perguntas, uma por vez, sobre o conteúdo da "
        "semana e os erros recorrentes. Não ensine durante o teste; só corrija no final. "
        "Ao final, emita [NOTA tipo=\"semanal\" ...] e diga se o aluno está pronto para a próxima semana."
    ),
    "teste_mensal": (
        "TESTE DE NÍVEL DO MÊS. Avalie fala, compreensão (narre um áudio curto e faça perguntas), gramática e "
        "vocabulário do mês, uma pergunta por vez, cerca de 12 perguntas. Ao final, emita "
        "[NOTA tipo=\"mensal\" ...], [NIVEL valor=\"...\"] e um relatório curto de pontos fortes e fracos. "
        "Se não atingiu os objetivos do mês, recomende reforço antes de avançar."
    ),
    "teste_final": (
        "TESTE FINAL DOS 8 MESES. Avaliação completa de fala, compreensão, gramática e vocabulário, uma "
        "pergunta por vez, cerca de 15 perguntas, terminando numa conversa livre. Ao final, emita "
        "[NOTA tipo=\"final\" ...], [NIVEL valor=\"...\"] e um relatório honesto da jornada."
    ),
}

# Minutos acumulados em que cada etapa da aula começa.
STAGES = [
    (0, "Aquecimento: cumprimento e pergunta simples sobre o dia."),
    (4, "Revisão espaçada: mini-exercícios orais com os itens de revisão."),
    (12, "Conteúdo novo: apresente a estrutura/vocabulário da semana com 2–3 exemplos."),
    (25, "Prática guiada: repetição, substituição, tradução PT→EN, completar frases."),
    (43, "Conversa livre / role-play da semana. Você interpreta o outro papel."),
    (60, "Pronúncia: 3–5 palavras ou frases difíceis, com [REPEAT]."),
    (68, "Fechamento: se ainda não fez, encaminhe o fim da aula."),
]

CHECK_PROMPT = """Você é um revisor de inglês. Reescreva a fala de um aluno brasileiro (nível {nivel}) com a MENOR mudança possível para ela ficar correta e natural.
Regras: se o aluno hesitou ou se corrigiu sozinho ("I am a... I'm Lucas"), avalie só a última versão e ignore hesitações (um, uh, ...). Mantenha todas as palavras e a ideia do aluno; corrija tempo verbal, concordância, preposições, ordem das palavras e traduções literais do português. Ignore pontuação e maiúsculas (é transcrição de voz). Se já estiver correta, devolva igual.

Exemplos:
Fala: Yesterday I go to the beach and we eat fish. -> {{"correto": "Yesterday I went to the beach and we ate fish.", "tipo": "gramática", "porque": "yesterday pede o passado: go vira went, eat vira ate"}}
Fala: I have 30 years. -> {{"correto": "I am 30 years old.", "tipo": "vocabulário", "porque": "idade em inglês usa o verbo to be"}}
Fala: We watched a movie of terror. -> {{"correto": "We watched a horror movie.", "tipo": "vocabulário", "porque": "filme de terror é horror movie"}}
Fala: I went to the cinema with my wife. -> {{"correto": "I went to the cinema with my wife.", "tipo": "", "porque": ""}}
Fala: I am a... I'm Lucas. -> {{"correto": "I'm Lucas.", "tipo": "", "porque": ""}}

Pergunta da professora: {pergunta}
Fala: {fala} ->"""

DIAS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]

SUMMARY_PROMPT = (
    "[SISTEMA] A aula terminou. Escreva, só para o registro interno (não será falado), um resumo em até 4 "
    "frases em português: o que foi ensinado, como o aluno se saiu, os 3 principais erros e a tarefa de casa. "
    "Sem tags."
)


@dataclass
class Reply:
    raw: str
    parsed: Parsed
    seconds: float
    correction: dict | None = None
    stage: int = 0


@dataclass
class Lesson:
    id: int
    mode: str
    started: float = field(default_factory=time.time)
    history: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # erros registrados nesta aula, para o fechamento
    corrections: list[dict] = field(default_factory=list)
    vocab: list[dict] = field(default_factory=list)
    student_turns: int = 0

    @property
    def stage(self) -> int:
        return max(i for i, (start, _) in enumerate(STAGES) if self.minutes >= start)

    @property
    def minutes(self) -> int:
        return int((time.time() - self.started) // 60)


class Teacher:
    def __init__(self, memory: Memory | None = None, model: str = config.LLM_MODEL):
        self.memory = memory or Memory()
        self.model = model
        self.client = ollama.Client(host=config.LLM_HOST)
        self.lesson: Lesson | None = None
        self._base_prompt = config.PROMPT_PATH.read_text(encoding="utf-8")
        self._addendum = config.ADDENDUM_PATH.read_text(encoding="utf-8")
        self._context: dict | None = None

    # ---------- prompt ----------
    def suggested_mode(self) -> str:
        s = self.memory.student()
        if not s["diagnosed"]:
            return "diagnostico"
        if s["week"] >= config.TOTAL_WEEKS and s["lessons_in_week"] >= config.LESSONS_PER_WEEK:
            return "teste_final"
        if s["lessons_in_week"] >= config.LESSONS_PER_WEEK:
            return "teste_mensal" if curriculum.is_month_end(s["week"]) else "teste_semanal"
        return "aula"

    def build_context(self) -> dict:
        s = self.memory.student()
        w = curriculum.week(s["week"])
        errors = self.memory.recurring_errors()
        return {
            "nivel": s["level"] if s["diagnosed"] else "desconhecido (aplicar diagnóstico)",
            "semana": f"semana {s['week']} de {config.TOTAL_WEEKS}, aula {s['lessons_in_week'] + 1} "
                      f"de {config.LESSONS_PER_WEEK} — tema: {w['tema']}",
            "objetivos": w["objetivos"],
            "vocabulario": ", ".join(w.get("vocabulario") or []) or "revisão geral",
            "gramatica": f"{w['gramatica']} Pronúncia da semana: {w.get('pronuncia', '')} "
                         f"Role-play sugerido: {w.get('roleplay', '')}",
            "erros_recorrentes": "; ".join(f"{e['wrong']} → {e['correct']} ({e['count']}x)" for e in errors)
                                 or "Nenhum registrado ainda.",
            "revisao": self.memory.review_text(),
            "resumo_ultima_aula": self.memory.last_summary(),
        }

    def system_prompt(self) -> str:
        assert self.lesson
        ctx = self._context or self.build_context()
        prompt = self._base_prompt
        for k, v in ctx.items():
            prompt = prompt.replace("{" + k + "}", str(v))
        # O system prompt fica igual durante toda a aula: assim o Ollama reaproveita o histórico já
        # processado. O que muda a cada turno (hora, etapa) vai numa nota junto da última mensagem.
        modo = MODES[self.lesson.mode]
        start = datetime.fromtimestamp(self.lesson.started)
        periodo = "manhã" if 5 <= start.hour < 12 else "tarde" if 12 <= start.hour < 18 else "noite"
        modo += (f"\nA aula começou às {start:%H:%M} ({periodo}, {DIAS[start.weekday()]}). Cumprimente de acordo "
                 f"(good morning / good afternoon / good evening).")
        nome = self.memory.student()["name"]
        if nome:
            modo += f" O aluno se chama {nome}; use o nome de vez em quando, com naturalidade."
        return prompt + "\n\n" + self._addendum.replace("{modo}", modo)

    def _messages(self) -> list[dict]:
        hist = [dict(m) for m in self.lesson.history[-config.HISTORY_TURNS:]]
        if self.lesson.mode == "aula" and hist:
            hist[-1]["content"] += (f"\n[SISTEMA: {self.lesson.minutes} min de aula. "
                                    f"Etapa atual: {STAGES[self.lesson.stage][1]}]")
        return [{"role": "system", "content": self.system_prompt()}] + hist

    # ---------- LLM ----------
    def _kwargs(self, messages, max_tokens, json_mode=False, temperature=None) -> dict:
        kwargs = dict(
            model=self.model,
            messages=messages,
            options={
                "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
                "num_ctx": config.LLM_CONTEXT,
                "num_predict": max_tokens,
            },
            keep_alive="30m",
        )
        if json_mode:
            kwargs["format"] = "json"
        return kwargs

    def _call(self, stream: bool, **kwargs):
        try:
            return self.client.chat(**kwargs, think=False, stream=stream)
        except ollama.ResponseError as e:  # modelos sem suporte a "think"
            if "think" not in str(e).lower():
                raise
            return self.client.chat(**kwargs, stream=stream)

    def _chat(self, messages: list[dict], max_tokens: int = 220, json_mode: bool = False, temperature=None) -> str:
        return self._call(False, **self._kwargs(messages, max_tokens, json_mode, temperature)).message.content.strip()

    def _chat_stream(self, messages: list[dict], max_tokens: int = 220):
        for chunk in self._call(True, **self._kwargs(messages, max_tokens)):
            yield chunk.message.content or ""

    def check(self, student_text: str) -> dict | None:
        """Corretor separado: o modelo pequeno acerta muito mais olhando só para uma frase."""
        if len(student_text.split()) < 3 or looks_portuguese(student_text):
            return None
        last_q = next((m["content"] for m in reversed(self.lesson.history) if m["role"] == "assistant"), "")
        prompt = CHECK_PROMPT.format(
            nivel=self.memory.student()["level"], pergunta=parse(last_q).display()[:300], fala=student_text
        )
        try:
            data = json.loads(self._chat([{"role": "user", "content": prompt}], max_tokens=150, json_mode=True, temperature=0))
        except (json.JSONDecodeError, ollama.ResponseError):
            return None
        right = str(data.get("correto", "")).strip()
        if not right or _norm(right) == _norm(student_text):
            return None
        a, b = _norm(student_text).split(), _norm(right).split()
        # Reescrita grande demais = o modelo mudou a ideia, não corrigiu. Descarta.
        if difflib.SequenceMatcher(None, a, b).ratio() < 0.5:
            return None
        return {"tipo": data.get("tipo") or "gramática", "errado": student_text.strip(), "correto": right,
                "porque": data.get("porque", "")}

    def _turn(self, user_content: str, correction: dict | None = None) -> Reply:
        for kind, value in self._turn_stream(user_content, correction):
            if kind == "reply":
                return value

    def _turn_stream(self, user_content: str, correction: dict | None = None):
        """Gera ("segment", Segment) assim que cada trecho [EN]/[PT]/[REPEAT] fecha, e no fim ("reply", Reply).
        Assim a voz da Emma começa antes de o modelo terminar de escrever."""
        assert self.lesson, "Nenhuma aula em andamento"
        t = time.time()
        if correction:
            self.memory.add_error(correction["tipo"], correction["errado"], correction["correto"])
            self.lesson.errors.append(f"\"{correction['errado']}\" → \"{correction['correto']}\"")
            self.lesson.corrections.append(correction)
            user_content += (
                f"\n[SISTEMA: o aluno errou. Corrija agora com o método: elogie a ideia, diga Try: e coloque em "
                f"[REPEAT] a frase correta \"{correction['correto']}\", explique em uma frase ({correction['porque']}) "
                f"e peça para repetir. Não emita [ERRO], já foi registrado.]"
            )
        self.lesson.history.append({"role": "user", "content": user_content})
        raw, emitted, cut = "", 0, 0
        for piece in self._chat_stream(self._messages()):
            raw += piece
            closes = list(_CLOSE.finditer(raw))
            if closes and closes[-1].end() > cut:
                cut = closes[-1].end()
                segs = parse(raw[:cut]).segments
                for seg in segs[emitted:]:
                    yield "segment", seg
                emitted = max(emitted, len(segs))
        raw = raw.strip()
        for seg in parse(raw).segments[emitted:]:
            yield "segment", seg
        self.lesson.history.append({"role": "assistant", "content": raw})
        self.memory.add_message(self.lesson.id, "user", user_content)
        self.memory.add_message(self.lesson.id, "assistant", raw)
        parsed = parse(raw)
        # Na abertura e no fechamento não há fala do aluno para corrigir.
        is_student = not user_content.startswith("[SISTEMA]")
        self.lesson.student_turns += is_student
        self._record(parsed, errors=correction is None and is_student)
        yield "reply", Reply(raw, parsed, time.time() - t, correction, self.lesson.stage)

    def _record(self, p: Parsed, errors: bool = True) -> None:
        for e in p.errors if errors else []:
            self.memory.add_error(e.get("tipo", "gramática"), e["errado"], e["correto"])
            self.lesson.errors.append(f"\"{e['errado']}\" → \"{e['correto']}\"")
            self.lesson.corrections.append(e)
        for v in p.vocab:
            if self.lesson and v not in self.lesson.vocab:
                self.lesson.vocab.append(v)
            self.memory.add_vocab(v["palavra"], v.get("traducao", ""), v.get("exemplo", ""))
        if p.level:
            self.memory.set_level(p.level, from_diagnostic=self.lesson.mode == "diagnostico")
        for sc in p.scores:
            self.memory.add_score(sc, p.level)

    # ---------- API pública ----------
    def start(self, mode: str | None = None) -> Reply:
        return _last(self.start_stream(mode))

    def start_stream(self, mode: str | None = None):
        mode = mode or self.suggested_mode()
        self.lesson = Lesson(id=self.memory.start_lesson(mode), mode=mode)
        self._context = self.build_context()
        yield "meta", {"correction": None}
        yield from self._turn_stream(_kickoff(mode))

    def prepare(self, mode: str | None = None) -> None:
        """Faz o Ollama processar o prompt da próxima aula antes do clique em "começar".
        O prompt tem ~3 mil tokens; lido a frio, a primeira fala demoraria 10–15 s."""
        if self.lesson:
            return
        mode = mode or self.suggested_mode()
        self.lesson, self._context = Lesson(id=-1, mode=mode), self.build_context()
        try:
            msgs = self._messages() + [{"role": "user", "content": _kickoff(mode)}]
            self._chat(msgs, max_tokens=1)
        finally:
            if self.lesson and self.lesson.id == -1:
                self.lesson = None

    def reply(self, student_text: str, confidence: float = 1.0) -> Reply:
        return _last(self.reply_stream(student_text, confidence))

    def reply_stream(self, student_text: str, confidence: float = 1.0):
        text = student_text.strip() or "(silêncio)"
        if confidence < 0.45:
            text += "  [SISTEMA: transcrição com baixa confiança; se não fizer sentido, peça para repetir]"
            yield "meta", {"correction": None}
            yield from self._turn_stream(text)
            return
        # Em testes a Emma só corrige no final, então o corretor fica de fora.
        correction = self.check(student_text) if self.lesson and self.lesson.mode == "aula" else None
        # A correção sai antes da fala: a tela já mostra o ajuste enquanto a Emma prepara a explicação.
        yield "meta", {"correction": correction}
        yield from self._turn_stream(text, correction)

    def finish(self, background_summary: bool = False) -> Reply | None:
        return _last(self.finish_stream(background_summary))

    def finish_stream(self, background_summary: bool = False):
        """Pede o fechamento falado (em streaming), gera o resumo interno e encerra a aula.

        Com background_summary, o resumo (só para o registro) é escrito depois, sem fazer o aluno esperar."""
        if not self.lesson:
            return
        closing = None
        if len(self.lesson.history) > 2:
            errs = "; ".join(dict.fromkeys(self.lesson.errors).keys()) or "nenhum erro relevante foi registrado"
            for kind, value in self._turn_stream(
                "[SISTEMA] O aluno precisa sair agora. Faça o fechamento: resuma o que praticaram, cite os erros "
                f"principais da aula ({errs}), sem inventar outros, e passe a tarefa de casa, em no máximo 80 palavras."
            ):
                if kind == "reply":
                    closing = value
                else:
                    yield kind, value
            msgs = ([{"role": "system", "content": "Você é a Emma, professora de inglês. Responda em português."}]
                    + self.lesson.history[-config.HISTORY_TURNS:]
                    + [{"role": "user", "content": f"{SUMMARY_PROMPT} Erros registrados: {errs}."}])
            if background_summary:
                lesson_id = self.lesson.id
                threading.Thread(
                    target=lambda: self.memory.set_summary(lesson_id, self._chat(msgs, max_tokens=300)), daemon=True
                ).start()
                summary = "Resumo sendo escrito…"
            else:
                summary = self._chat(msgs, max_tokens=300)
        else:
            summary = "Aula iniciada e encerrada sem prática."
        counts = self.lesson.mode == "aula" and len(self.lesson.history) >= 10
        self.memory.end_lesson(self.lesson.id, summary, counts=counts)
        if self.lesson.mode in ("teste_semanal", "teste_mensal") and self.memory.scores():
            last = self.memory.scores()[-1]
            vals = [v for v in (last["fala"], last["compreensao"], last["gramatica"], last["vocabulario"]) if v is not None]
            if vals and sum(vals) / len(vals) >= 70:
                self.memory.advance_week()
        self.lesson = None
        yield "reply", closing

    def warmup(self) -> None:
        # Mesmo num_ctx das aulas: um valor diferente obrigaria o Ollama a recarregar o modelo.
        self._chat([{"role": "user", "content": "hi"}], max_tokens=1)
