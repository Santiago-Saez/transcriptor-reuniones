"""Conversión de audio a WAV 16 kHz mono usando ffmpeg (sistema o imageio-ffmpeg)."""
from __future__ import annotations
import shutil
import subprocess


def locate_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "No se encontró ffmpeg. Instala ffmpeg del sistema o `pip install imageio-ffmpeg`."
        ) from e


def a_wav16k(entrada: str, salida: str) -> str:
    """Convierte cualquier audio a wav PCM 16kHz mono. Devuelve ruta de salida."""
    ff = locate_ffmpeg()
    cmd = [ff, "-y", "-v", "error", "-i", entrada, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", salida]
    subprocess.run(cmd, check=True)
    return salida
