"""Configuração central. Tudo pode ser sobrescrito por variáveis de ambiente."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("EMMA_DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "aluno.sqlite"
AUDIO_DIR = DATA_DIR / "audio"
AUDIO_DIR.mkdir(exist_ok=True)

PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"
ADDENDUM_PATH = ROOT / "prompts" / "addendum.md"
CURRICULUM_PATH = ROOT / "curriculum" / "curriculum.yaml"

# LLM (Ollama)
LLM_MODEL = os.getenv("EMMA_LLM", "qwen3:8b")
LLM_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
LLM_TEMPERATURE = float(os.getenv("EMMA_TEMPERATURE", "0.6"))
LLM_CONTEXT = int(os.getenv("EMMA_CTX", "8192"))
# Quantas mensagens recentes mandar ao modelo (o contexto da aula vai no system prompt).
HISTORY_TURNS = int(os.getenv("EMMA_HISTORY", "30"))

# STT (faster-whisper)
WHISPER_MODEL = os.getenv("EMMA_WHISPER", "small")
WHISPER_COMPUTE = os.getenv("EMMA_WHISPER_COMPUTE", "int8")

# TTS (Kokoro)
KOKORO_MODEL = ROOT / "models" / "kokoro-v1.0.onnx"
KOKORO_VOICES = ROOT / "models" / "voices-v1.0.bin"
VOICE_EN = os.getenv("EMMA_VOICE_EN", "af_heart")
VOICE_PT = os.getenv("EMMA_VOICE_PT", "pf_dora")
SPEED_BY_LEVEL = {"A1": 0.85, "A2": 0.9, "A2+": 0.95, "B1": 1.0, "B1+": 1.0, "B2": 1.05}
ESPEAK_LIB = os.getenv("EMMA_ESPEAK_LIB", "/opt/homebrew/lib/libespeak-ng.dylib")
ESPEAK_DATA = os.getenv("EMMA_ESPEAK_DATA", "/opt/homebrew/share/espeak-ng-data")
os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", ESPEAK_LIB)

# Pronúncia (wav2vec2 de fonemas)
PHONEME_MODEL = os.getenv("EMMA_PHONEME_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft")

# Currículo
LESSONS_PER_WEEK = int(os.getenv("EMMA_LESSONS_PER_WEEK", "5"))
TOTAL_WEEKS = 32
