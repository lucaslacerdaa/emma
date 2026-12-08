"""Aula por voz no terminal: microfone → VAD (Silero) → Whisper → Emma → Kokoro → alto-falante.

Uso:
    uv run python -m emma.cli            # aula por voz (Ctrl+C encerra com fechamento)
    uv run python -m emma.cli --texto    # digitando, sem microfone (com voz da Emma)
    uv run python -m emma.cli --mudo     # digitando e sem áudio
"""
import argparse
import queue
import sys
import time

import numpy as np

from . import config, speech
from .teacher import Teacher

SR = 16000
CHUNK = 512  # 32 ms, tamanho que o Silero espera


def _print_reply(reply) -> None:
    for seg in reply.parsed.segments:
        prefix = "🔁 " if seg.repeat else ("🇧🇷 " if seg.lang == "pt" else "🇺🇸 ")
        print(f"  Emma {prefix}{seg.text}")
    extras = [f"erro: {e['errado']} → {e['correto']}" for e in reply.parsed.errors]
    extras += [f"vocab: {v['palavra']}" for v in reply.parsed.vocab]
    if extras:
        print("   📝 " + " | ".join(extras))
    print(f"   ({reply.seconds:.1f}s)")


def _play(reply, level: str, mute: bool) -> None:
    if mute:
        return
    import sounddevice as sd
    audio = speech.synthesize(reply.parsed.segments, level)
    sd.play(audio, speech.SAMPLE_RATE_TTS)
    sd.wait()


def listen(vad_model, max_seconds: float = 45.0) -> np.ndarray | None:
    """Grava até o aluno parar de falar (0,9 s de silêncio)."""
    import sounddevice as sd
    from silero_vad import VADIterator

    vad = VADIterator(vad_model, sampling_rate=SR, threshold=0.5, min_silence_duration_ms=900, speech_pad_ms=200)
    q: queue.Queue = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    pre_roll, buf, speaking, start = [], [], False, time.time()
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK, callback=cb):
        while True:
            chunk = q.get()
            if len(chunk) != CHUNK:
                continue
            import torch
            event = vad(torch.from_numpy(chunk))
            if speaking:
                buf.append(chunk)
            else:
                pre_roll = (pre_roll + [chunk])[-10:]
            if event and "start" in event and not speaking:
                speaking, buf = True, list(pre_roll)
                print("   🎙️  ouvindo...", end="\r", flush=True)
            elif event and "end" in event and speaking:
                break
            if speaking and len(buf) * CHUNK / SR > max_seconds:
                break
            if not speaking and time.time() - start > 120:
                return None
    vad.reset_states()
    return np.concatenate(buf) if buf else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Aula com a Emma")
    ap.add_argument("--texto", action="store_true", help="digitar em vez de falar")
    ap.add_argument("--mudo", action="store_true", help="sem áudio (implica --texto)")
    ap.add_argument("--modo", choices=["diagnostico", "aula", "teste_semanal", "teste_mensal", "teste_final"])
    args = ap.parse_args()
    typed = args.texto or args.mudo

    teacher = Teacher()
    s = teacher.memory.student()
    print(f"Carregando modelos ({config.LLM_MODEL})...")
    teacher.warmup()
    if not args.mudo:
        speech.warmup()
    vad_model = None
    if not typed:
        from silero_vad import load_silero_vad
        vad_model = load_silero_vad()

    mode = args.modo or teacher.suggested_mode()
    print(f"\n=== Semana {s['week']} · nível {s['level']} · modo: {mode} ===")
    print("Fale quando quiser. Ctrl+C encerra a aula.\n" if not typed else "Digite e Enter. 'sair' encerra.\n")

    reply = teacher.start(mode)
    _print_reply(reply)
    _play(reply, s["level"], args.mudo)
    try:
        while True:
            if typed:
                text = input("\nVocê: ").strip()
                if text.lower() in ("sair", "exit", "quit"):
                    break
                conf = 1.0
            else:
                audio = listen(vad_model)
                if audio is None:
                    text, conf = "", 1.0
                else:
                    text, _, conf = speech.transcribe(audio)
                print(f"\nVocê: {text or '(silêncio)'}" + (f"  [confiança {conf:.0%}]" if conf < 0.6 else ""))
            reply = teacher.reply(text, conf)
            _print_reply(reply)
            _play(reply, teacher.memory.student()["level"], args.mudo)
    except (KeyboardInterrupt, EOFError):
        print("\nEncerrando a aula...")
    closing = teacher.finish()
    if closing:
        _print_reply(closing)
        try:
            _play(closing, teacher.memory.student()["level"], args.mudo)
        except KeyboardInterrupt:
            pass
    s = teacher.memory.student()
    print(f"\nAula salva. Semana {s['week']}, aula {s['lessons_in_week']}/{config.LESSONS_PER_WEEK}, "
          f"{teacher.memory.due_count()} itens para revisar.")


if __name__ == "__main__":
    sys.exit(main())
