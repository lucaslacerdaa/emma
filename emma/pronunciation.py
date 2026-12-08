"""Avaliador de pronúncia: compara os fonemas que o aluno falou com os fonemas esperados.

O Whisper "perdoa" sotaque, então aqui usamos um modelo de reconhecimento de FONEMAS (wav2vec2),
que transcreve o som como ele saiu, e alinhamos com a transcrição fonética do texto-alvo (espeak).
"""
import difflib
import re
import threading
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config

_lock = threading.Lock()

# Dicas para os sons que mais pegam para brasileiros.
TIPS = {
    "θ": 'o "th" surdo (think): ponta da língua entre os dentes, sopre sem vibrar.',
    "ð": 'o "th" sonoro (this): língua entre os dentes, vibrando a garganta.',
    "ɹ": 'o "r" inglês: enrole a língua para trás sem tocar o céu da boca.',
    "h": 'o "h" aspirado: um sopro leve, como embaçar um espelho, nunca o "rr" do português.',
    "ɪ": 'o "i" curto (ship): mais relaxado e curto que o "i" do português.',
    "iː": 'o "i" longo (sheep): sorria e alongue o som.',
    "æ": 'o "a" aberto (cat): boca bem aberta, entre "a" e "é".',
    "ʌ": 'o "a" curto (cup): som rápido e central, parecido com o "â" de "cama".',
    "ə": 'o schwa: som fraco e neutro, como um "â" bem relaxado.',
    "ŋ": 'o "ng" final (sing): som nasal no fundo da boca, sem pronunciar o "g".',
    "z": 'o "z" final (dogs, is): vibre como zumbido de abelha.',
    "v": 'o "v": dentes de cima no lábio de baixo, com vibração.',
    "w": 'o "w": lábios em bico, como "u" rápido.',
    "dʒ": 'o "dj" (job): como "dj" de "adjetivo".',
    "tʃ": 'o "tch" (church): como "tch" de "tchau".',
    "oʊ": 'o ditongo "ou" (go): comece em "o" e feche para "u".',
    "eɪ": 'o ditongo "ei" (day): comece em "é" e feche para "i".',
}


@dataclass
class WordScore:
    word: str
    score: int          # 0–100
    expected: str       # fonemas esperados
    heard: str          # fonemas ouvidos
    missing: list[str]  # fonemas trocados/omitidos


@dataclass
class PronunciationResult:
    target: str
    score: int
    words: list[WordScore]
    heard_phonemes: str
    tips: list[str]


@lru_cache(maxsize=1)
def _model():
    from transformers import AutoModelForCTC, AutoProcessor
    proc = AutoProcessor.from_pretrained(config.PHONEME_MODEL)
    model = AutoModelForCTC.from_pretrained(config.PHONEME_MODEL).eval()
    vocab = sorted(proc.tokenizer.get_vocab().keys(), key=len, reverse=True)
    vocab = [v for v in vocab if not v.startswith("<") and v.strip() and v != "|"]
    return proc, model, vocab


def _tokenize_ipa(ipa: str, vocab: list[str]) -> list[str]:
    """Quebra a saída do espeak nos mesmos símbolos do vocabulário do modelo (maior prefixo primeiro)."""
    ipa = re.sub(r"[ˈˌ‿\-]", "", ipa)
    out, i = [], 0
    while i < len(ipa):
        if ipa[i].isspace():
            i += 1
            continue
        for v in vocab:
            if ipa.startswith(v, i):
                out.append(v)
                i += len(v)
                break
        else:
            i += 1  # símbolo que o modelo não conhece: ignora
    return out


def _expected(text: str) -> list[tuple[str, list[str]]]:
    from phonemizer import phonemize
    from phonemizer.separator import Separator
    _, _, vocab = _model()
    words = re.findall(r"[A-Za-z']+", text)
    ipas = phonemize(words, language="en-us", backend="espeak", strip=True, with_stress=False,
                     separator=Separator(phone="", word=" "), njobs=1)
    return [(w, _tokenize_ipa(ipa, vocab)) for w, ipa in zip(words, ipas)]


def _recognize(audio16k: np.ndarray) -> list[str]:
    import torch
    proc, model, _ = _model()
    with _lock, torch.no_grad():
        inputs = proc(audio16k, sampling_rate=16000, return_tensors="pt")
        ids = model(inputs.input_values).logits.argmax(-1)
    return proc.batch_decode(ids)[0].split()


def _load_audio(audio, sample_rate: int | None) -> np.ndarray:
    import librosa
    if isinstance(audio, str):
        y, _ = librosa.load(audio, sr=16000, mono=True)
    else:
        y = np.asarray(audio, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sample_rate and sample_rate != 16000:
            y = librosa.resample(y, orig_sr=sample_rate, target_sr=16000)
    y, _ = librosa.effects.trim(y, top_db=30)
    peak = np.abs(y).max() if y.size else 0
    return y / peak * 0.9 if peak > 0 else y


# Trocas "quase certas" valem meio ponto (ex.: vogal longa x curta, r americano x britânico).
_NEAR = {frozenset(p) for p in [("iː", "i"), ("ɪ", "i"), ("ɚ", "ɜː"), ("ɚ", "ə"), ("ə", "ʌ"), ("ɐ", "ə"), ("ɐ", "ʌ"),
                                ("ɾ", "t"), ("ɾ", "d"), ("oʊ", "o"), ("ɔː", "ɔ"), ("ɑː", "ɑ"), ("uː", "u"), ("ʊ", "u"),
                                ("ɹ", "r"), ("ɛ", "e"), ("eɪ", "e"), ("aɪ", "a")]}


def score(audio, target: str, sample_rate: int | None = None) -> PronunciationResult:
    expected = _expected(target)
    heard = _recognize(_load_audio(audio, sample_rate))

    flat, owner = [], []
    for wi, (_, phones) in enumerate(expected):
        flat += phones
        owner += [wi] * len(phones)

    credit = [0.0] * len(flat)
    heard_by_word: list[list[str]] = [[] for _ in expected]
    sm = difflib.SequenceMatcher(None, flat, heard, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                credit[i1 + k] = 1.0
                heard_by_word[owner[i1 + k]].append(heard[j1 + k])
        elif op == "replace":
            for k in range(i2 - i1):
                j = j1 + min(k, j2 - j1 - 1)
                if frozenset((flat[i1 + k], heard[j])) in _NEAR:
                    credit[i1 + k] = 0.6
                heard_by_word[owner[i1 + k]].append(heard[j])
        # "delete": fonema omitido (crédito 0). "insert": som extra, ex. "e" antes de "speak".
        elif op == "insert" and i1 > 0:
            credit[i1 - 1] = max(0.0, credit[i1 - 1] - 0.3)

    words, tips_for = [], []
    for wi, (word, phones) in enumerate(expected):
        idx = [i for i, o in enumerate(owner) if o == wi]
        s = round(100 * sum(credit[i] for i in idx) / len(idx)) if idx else 0
        missing = [flat[i] for i in idx if credit[i] < 0.6]
        words.append(WordScore(word, s, " ".join(phones), " ".join(heard_by_word[wi]), missing))
        tips_for += missing

    total = round(sum(credit) / len(credit) * 100) if credit else 0
    # Penaliza sons extras demais (ex.: aluno falou outra frase).
    extra = max(0, len(heard) - len(flat) * 1.3)
    total = max(0, round(total - extra * 3))
    tips = []
    for p in dict.fromkeys(tips_for):
        if p in TIPS and TIPS[p] not in tips:
            tips.append(TIPS[p])
    return PronunciationResult(target, total, words, " ".join(heard), tips[:3])
