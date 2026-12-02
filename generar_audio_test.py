"""Genera un WAV de prueba de N minutos con 'voz sintética' (sin internet).

No es habla real, sino ráfagas tonales con pausas que simulan turnos de
palabra, para poder medir el pipeline completo (conversión, Whisper,
diarización, resumen) sobre 45 minutos sin necesitar un audio real.

Para una medida con habla real, sustituye el wav por tu reunión.
"""
import argparse
import wave
import numpy as np


def generar(salida: str, minutos: float, sr: int = 16000):
    rng = np.random.default_rng(7)
    n = int(minutos * 60 * sr)
    audio = np.zeros(n, dtype=np.float32)
    # Simular turnos: 4s de "habla" (suma de armónicos modulados) + 1s silencio,
    # alternando dos timbres (f0 130 vs 200 Hz) para que la diarización tenga algo que agrupar.
    t = 0
    turno = 0
    while t < n:
        dur_habla = int(4 * sr)
        f0 = 130 if turno % 2 == 0 else 200
        m = np.arange(dur_habla)
        # envolvente silábica ~4Hz + vibrato
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * m / sr)
        tono = (np.sin(2 * np.pi * f0 * m / sr)
                + 0.4 * np.sin(2 * np.pi * 2 * f0 * m / sr)
                + 0.2 * np.sin(2 * np.pi * 3 * f0 * m / sr)) / 1.6
        habla = (tono * env * 0.5 + rng.normal(0, 0.02, dur_habla)).astype(np.float32)
        b = min(n, t + dur_habla)
        audio[t:b] = habla[:b - t]
        t = b + int(1.0 * sr)  # pausa
        turno += 1
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(salida, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    print(f"OK {salida}: {minutos} min @ {sr}Hz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--minutos", type=float, default=45)
    p.add_argument("--salida", default="test45.wav")
    a = p.parse_args()
    generar(a.salida, a.minutos)
