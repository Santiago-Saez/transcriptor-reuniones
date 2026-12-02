"""Diarización aproximada 100% offline (sin modelos neuronales).

Método: por cada segmento transcrito se recorta su audio y se extrae un
vector de rasgos con solo numpy (RMS, ZCR, centroide espectral, ancho de
banda, roll-off + 8 MFCC aproximados vía STFT propia + DCT). Luego
AgglomerativeClustering (scikit-learn) agrupa en N hablantes.

Es aproximada: no identifica personas, solo agrupa timbres. Funciona sin
internet, sin torch y sin tokens. Punto de enganche: sustituir
`vector_por_segmento()` por embeddings ECAPA/pyannote si se desea.
"""
from __future__ import annotations
import wave
import numpy as np


def leer_wav16k_mono(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def _stft_mag(x: np.ndarray, n_fft=512, hop=256) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = np.hanning(n_fft)
    frames = 1 + (len(x) - n_fft) // hop
    mags = np.empty((frames, n_fft // 2 + 1))
    for i in range(frames):
        f = x[i * hop:i * hop + n_fft] * win
        mags[i] = np.abs(np.fft.rfft(f))
    return mags


def _mfcc8(mag: np.ndarray, sr=16000, n_mfcc=8) -> np.ndarray:
    # Banco de filtros mel triangular (26 filtros) implementado con numpy.
    n_fft = (mag.shape[1] - 1) * 2
    n_mels = 26
    fmin, fmax = 0.0, sr / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel_inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    m_lo, m_hi = mel(fmin), mel(fmax)
    puntos = mel_inv(np.linspace(m_lo, m_hi, n_mels + 2))
    bins = np.floor((n_fft + 1) * puntos / sr).astype(int)
    fb = np.zeros((n_mels, mag.shape[1]))
    for m in range(1, n_mels + 1):
        f0, f1, f2 = bins[m - 1], bins[m], bins[m + 1]
        if f1 > f0:
            fb[m - 1, f0:f1] = (np.arange(f0, f1) - f0) / max(1, (f1 - f0))
        if f2 > f1:
            fb[m - 1, f1:f2] = (f2 - np.arange(f1, f2)) / max(1, (f2 - f1))
    logmel = np.log(np.maximum(mag @ fb.T, 1e-10))
    # DCT-II manual
    N = logmel.shape[1]
    k = np.arange(n_mfcc)[:, None]
    nn = np.arange(N)[None, :]
    dct = np.cos(np.pi / N * (nn + 0.5) * k)
    return (logmel @ dct.T).mean(axis=0)


def vector_por_segmento(audio: np.ndarray, sr: int, inicio: float, fin: float) -> np.ndarray:
    a = max(0, int(inicio * sr))
    b = min(len(audio), max(a + int(0.4 * sr), int(fin * sr)))
    x = audio[a:b]
    if len(x) < 512:
        x = np.pad(x, (0, 512 - len(x)))
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    zcr = float(np.mean(np.abs(np.diff(np.sign(x)))) / 2)
    mag = _stft_mag(x)
    mag_mean = mag.mean(axis=0)
    freqs = np.fft.rfftfreq(512, 1 / sr)
    centroide = float((freqs * mag_mean).sum() / (mag_mean.sum() + 1e-9))
    ancho = float(np.sqrt(((freqs - centroide) ** 2 * mag_mean).sum() / (mag_mean.sum() + 1e-9)))
    cumsum = np.cumsum(mag_mean)
    roll = float(freqs[np.searchsorted(cumsum, 0.85 * cumsum[-1])])
    mfcc = _mfcc8(mag, sr)
    # log-escala para que clustering no lo domine la energía
    feats = np.array([np.log10(rms + 1e-6), zcr, centroide / 8000, ancho / 4000, roll / 8000,
                      *list(mfcc / 20.0)], dtype=float)
    return feats


def diarizar(wav16k: str, segmentos, n_hablantes: int = 2) -> list[str]:
    """Devuelve etiqueta HABLANTE_XX por segmento. Si hay 1 segmento o 1 hablante, todo 00."""
    if n_hablantes <= 1 or len(segmentos) <= 1:
        return ["HABLANTE_00"] * len(segmentos)
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.preprocessing import StandardScaler
    audio, sr = leer_wav16k_mono(wav16k)
    k = max(1, min(n_hablantes, len(segmentos)))
    X = np.stack([vector_por_segmento(audio, sr, s.inicio, s.fin) for s in segmentos])
    Xs = StandardScaler().fit_transform(X)
    labels = AgglomerativeClustering(n_clusters=k).fit_predict(Xs)
    # Ordenar por primera aparición para etiquetas estables
    orden, mapa, cont = {}, {}, 0
    out = []
    for lb in labels:
        lb = int(lb)
        if lb not in mapa:
            mapa[lb] = f"HABLANTE_{cont:02d}"
            cont += 1
        out.append(mapa[lb])
    return out
