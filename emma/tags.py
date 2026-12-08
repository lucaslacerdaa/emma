"""Interpreta as tags que a Emma emite: [EN] [PT] [REPEAT] [ERRO] [VOCAB] [NIVEL] [NOTA]."""
import re
from dataclasses import dataclass, field

_ATTR = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_RECORD = re.compile(r"\[(ERRO|VOCAB|NIVEL|NOTA)\b([^\]]*)\]", re.IGNORECASE)
_BLOCK = re.compile(r"\[(EN|PT|REPEAT)\](.*?)\[/\1\]", re.IGNORECASE | re.DOTALL)
_STRAY = re.compile(r"\[/?(EN|PT|REPEAT)\]", re.IGNORECASE)
_MARKDOWN = re.compile(r"[*_#`>]+|^\s*[-•]\s+", re.MULTILINE)
_PT_HINT = re.compile(
    r"[ãõçáéíóúâêô]|\b(você|não|é|para|uma|isso|vamos|muito|aula|boa|bom|tarde|noite|dia|bem|legal|agora|tente|"
    r"repita|comigo|que|com|por|mas|eu|ele|ela|seu|sua|como|hoje|frase|palavra|quer|dizer|significa)\b",
    re.IGNORECASE)


@dataclass
class Segment:
    lang: str  # "en" ou "pt"
    text: str
    repeat: bool = False


@dataclass
class Parsed:
    segments: list[Segment] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    vocab: list[dict] = field(default_factory=list)
    level: str | None = None
    scores: list[dict] = field(default_factory=list)

    @property
    def repeats(self) -> list[str]:
        return [s.text for s in self.segments if s.repeat]

    def display(self) -> str:
        """Texto para mostrar na tela (sem tags de registro)."""
        parts = []
        for s in self.segments:
            if s.repeat:
                parts.append(f"🔁 **{s.text}**")
            elif s.lang == "en":
                parts.append(s.text)
            else:
                parts.append(f"_{s.text}_")
        return "\n\n".join(parts)


def _clean(text: str) -> str:
    text = _STRAY.sub(" ", text)
    text = _MARKDOWN.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_portuguese(text: str) -> bool:
    return bool(_PT_HINT.search(text))


def _guess_lang(text: str, default: str) -> str:
    return "pt" if looks_portuguese(text) else default


def parse(raw: str) -> Parsed:
    out = Parsed()
    for m in _RECORD.finditer(raw):
        kind, attrs = m.group(1).upper(), dict(_ATTR.findall(m.group(2)))
        if kind == "ERRO" and attrs.get("errado") and attrs.get("correto"):
            out.errors.append(attrs)
        elif kind == "VOCAB" and attrs.get("palavra"):
            out.vocab.append(attrs)
        elif kind == "NIVEL" and attrs.get("valor"):
            out.level = attrs["valor"].strip().upper()
        elif kind == "NOTA":
            out.scores.append(attrs)
    body = _RECORD.sub("", raw)

    pos = 0
    for m in _BLOCK.finditer(body):
        _add_loose(out, body[pos:m.start()])
        tag, text = m.group(1).upper(), _clean(m.group(2))
        if text:
            # REPEAT é sempre uma frase em inglês para o aluno repetir; pode vir dentro de [EN]
            if tag == "REPEAT":
                out.segments.append(Segment("en", text, repeat=True))
            else:
                _add_block(out, tag.lower(), m.group(2))
        pos = m.end()
    _add_loose(out, body[pos:])
    return out


def _add_block(out: Parsed, lang: str, inner: str) -> None:
    """Um bloco [EN]/[PT] pode conter [REPEAT] aninhado."""
    pos = 0
    for m in re.finditer(r"\[REPEAT\](.*?)\[/REPEAT\]", inner, re.IGNORECASE | re.DOTALL):
        before = _clean(inner[pos:m.start()])
        if before:
            out.segments.append(Segment(lang, before))
        rep = _clean(m.group(1))
        if rep:
            out.segments.append(Segment("en", rep, repeat=True))
        pos = m.end()
    rest = _clean(inner[pos:])
    if rest:
        out.segments.append(Segment(lang, rest))
    # Às vezes o modelo põe uma frase toda em inglês dentro de [PT]: a voz em português leria com sotaque.
    for seg in out.segments:
        if seg.lang == "pt" and not seg.repeat and not looks_portuguese(seg.text):
            seg.lang = "en"


def _add_loose(out: Parsed, text: str) -> None:
    """Texto fora de tags (o modelo às vezes esquece): adivinha a língua."""
    text = _clean(text)
    if text:
        out.segments.append(Segment(_guess_lang(text, "en"), text))
