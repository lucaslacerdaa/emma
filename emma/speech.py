"""STT (faster-whisper) e TTS (Kokoro), carregados sob demanda."""
import threading
from functools import lru_cache

import numpy as np

from . import config
from .tags import Segment

SAMPLE_RATE_TTS = 24000
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type=config.WHISPER_COMPUTE)


@lru_cache(maxsize=1)
def _kokoro():
    from kokoro_onnx import EspeakConfig, Kokoro
    return Kokoro(
        str(config.KOKORO_MODEL),
        str(config.KOKORO_VOICES),
        espeak_config=EspeakConfig(lib_path=config.ESPEAK_LIB, data_path=config.ESPEAK_DATA),
    )


def transcribe(audio, sample_rate: int = 16000) -> tuple[str, str, float]:
    """Recebe caminho de arquivo ou array float32 16 kHz. Devolve (texto, língua, confiança 0–1)."""
    if isinstance(audio, np.ndarray) and sample_rate != 16000:
        import librosa
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sample_rate, target_sr=16000)
    # O aluno fala inglês e português; deixamos o Whisper detectar, mas com um "prompt"
    # que evita que ele "corrija" o inglês do aluno.
    segments, info = _whisper().transcribe(
        audio,
        vad_filter=True,
        beam_size=5,
        initial_prompt="Aula de inglês. English lesson. Um, uh, I go to the... eu acho que.",
        condition_on_previous_text=False,
    )
    segments = list(segments)
    text = " ".join(s.text.strip() for s in segments).strip()
    if not segments:
        return "", info.language, 0.0
    conf = float(np.exp(np.mean([s.avg_logprob for s in segments])))
    return text, info.language, conf


def synthesize(segments: list[Segment], level: str = "A1") -> np.ndarray:
    """Converte os trechos [EN]/[PT] em um único áudio 24 kHz."""
    speed = config.SPEED_BY_LEVEL.get(level, 1.0)
    pause = np.zeros(int(SAMPLE_RATE_TTS * 0.35), dtype=np.float32)
    chunks = []
    with _lock:
        for seg in segments:
            if seg.lang == "pt":
                voice, lang, spd = config.VOICE_PT, "pt-br", 1.0
            else:
                voice, lang, spd = config.VOICE_EN, "en-us", speed
            if seg.repeat:  # frase-modelo: mais devagar e repetida com pausa
                spd = min(spd, 0.85)
            audio, _ = _kokoro().create(seg.text, voice=voice, speed=spd, lang=lang)
            chunks += [audio.astype(np.float32), pause]
    return np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)


def synthesize_text(text: str, lang: str = "en", slow: bool = False) -> np.ndarray:
    return synthesize([Segment(lang, text, repeat=slow)])


def warmup() -> None:
    _whisper()
    _kokoro().create("Hi.", voice=config.VOICE_EN, lang="en-us")
