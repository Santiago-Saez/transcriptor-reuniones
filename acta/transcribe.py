"""Transcripción local con faster-whisper, con marcas de tiempo."""
from __future__ import annotations
import os
import time
from dataclasses import dataclass


@dataclass
class Segmento:
    inicio: float
    fin: float
    texto: str
    palabras: list = None  # [(inicio, fin, palabra)]


def _cargar_audio_mono16k(wav16k: str):
    """Carga wav PCM mono 16k a numpy float32 (evita el bug av>=19 con faster-whisper)."""
    import wave
    import numpy as np
    with wave.open(wav16k, "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
        sw = w.getsampwidth()
        ch = w.getnchannels()
    if sw == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Formato WAV no soportado (sampwidth={sw})")
    if ch == 2:
        audio = audio.reshape(-1, 2).mean(axis=1)
    assert sr == 16000, f"Se esperaba 16kHz, llegó {sr}Hz"
    return audio


def transcribir(wav16k: str, modelo: str = "base", idioma: str = "es",
                device: str = "cpu", compute: str = "int8",
                offline: bool = False) -> tuple[list[Segmento], dict]:
    """Transcribe con faster-whisper en local. Devuelve (segmentos, info_tiempos)."""
    if offline:
        # Evita cualquier intento de red: HF y ctranslate2 solo usan caché.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError(
            "Falta `faster-whisper`. Instala con: pip install -r requirements.txt"
        ) from e

    t0 = time.time()
    # local_files_only=True en modo offline para fallar rápido con mensaje claro
    model = WhisperModel(modelo, device=device, compute_type=compute,
                         local_files_only=offline)
    t_carga = time.time() - t0

    t1 = time.time()
    audio_np = _cargar_audio_mono16k(wav16k)
    segments, info = model.transcribe(
        audio_np, language=idioma, beam_size=5,
        word_timestamps=True, vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )
    segs: list[Segmento] = []
    for s in segments:
        palabras = []
        if s.words:
            palabras = [(w.start, w.end, w.word) for w in s.words]
        segs.append(Segmento(inicio=float(s.start), fin=float(s.end),
                             texto=s.text.strip(), palabras=palabras))
    t_trans = time.time() - t1
    meta = {"modelo": modelo, "idioma_info": str(getattr(info, "language", idioma)),
            "t_carga_s": round(t_carga, 1), "t_transcripcion_s": round(t_trans, 1)}
    return segs, meta
