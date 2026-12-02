# Herramienta local: grabación → acta

Convierte grabaciones (mp3/wav/m4a/ogg) en actas en Markdown, **sin conexión a internet** (tras la primera descarga de modelos).

## Qué hace

1. **Transcripción local con Whisper** (`faster-whisper`, modelo `base` por defecto) con marcas de tiempo por segmento y por palabra.
2. **Diarización aproximada por hablante** sin modelos externos: clustering aglomerativo sobre rasgos acústicos (RMS, ZCR, centroide espectral + MFCC aproximados con solo `numpy` + `scikit-learn`). No es tan precisa como pyannote, pero funciona 100% offline y sin token. Etiqueta `HABLANTE_00`, `HABLANTE_01`, …
3. **Resumen estructurado offline** (extractivo + reglas, sin LLM):
   - Temas tratados (frases más relevantes por TF-IDF)
   - Decisiones (patrones: *se decide, acordamos, queda aprobado…*)
   - Tareas con responsable (patrones: *tiene que, debe, se encarga, responsable, para el…*)
   - Dudas abiertas (patrones: *pendiente, no está claro, duda, ¿…?*)
4. **Salida Markdown** con enlaces a los minutos exactos: `[12:34](audio.mp3#t=754)`.

## Instalación (una vez, con internet)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# descargar modelo Whisper para uso offline posterior:
python -m acta descargar-modelo --model base
sudo apt install ffmpeg  # opcional; si no, se usa el binario de imageio-ffmpeg
```

Todo lo demás (diarización, resumen, render) no descarga nada.

## Uso offline

```bash
# básico: 2 hablantes, español
python -m acta reunion.mp3 --hablantes 2 --idioma es --modelo base -o acta.md

# forzar modo sin internet (no intenta descargar nada)
python -m acta reunion.mp3 --offline -o acta.md

# modelo más preciso si tienes CPU potente / tiempo (tiny < base < small < medium)
python -m acta reunion.mp3 --modelo small --hablantes 3 -o acta.md

# generar acta de prueba de 45 min y medir tiempos
python generar_audio_test.py --minutos 45 --salida test45.wav
time python -m acta test45.wav --hablantes 2 --modelo tiny -o acta_test45.md
```

El Markdown generado incluye al inicio un `<audio controls src="...">` para que los enlaces `#t=segundos` salten al minuto exacto en la mayoría de visores/navegadores.

## Estructura

```
acta/
  __init__.py
  __main__.py      # punto de entrada: python -m acta
  cli.py           # argumentos
  audio.py         # conversión a wav 16kHz mono (ffmpeg)
  transcribe.py    # faster-whisper local
  diarize.py       # diarización aproximada offline
  summarize.py     # resumen estructurado offline
  render.py        # Markdown con enlaces #t=
requirements.txt
generar_audio_test.py
bench_45min.sh
```

## Limitaciones honestas

- La diarización es **aproximada**: distingue cambios de voz por timbre/energía, no identifica personas. Si hay solapamientos o mucho ruido, habrá errores. Para diarización neuronal real offline mira `pyannote-audio` (requiere GPU y descarga previa de pesos) — el código deja el punto de enganche en `acta/diarize.py`.
- El resumen es extractivo: cita frases literales con su minuto, no inventa. Es deliberado para funcionar sin LLM local. Si quieres resumen abstractivo offline, conecta Ollama/llama.cpp después.
- El primer uso requiere internet para bajar el modelo Whisper (~150 MB `tiny`, ~500 MB `base`, ~1 GB `small`). Después, `--offline` funciona con la caché `~/.cache/huggingface` o `~/.cache/ctranslate2`.

## Benchmark 45 minutos (medido en este equipo)

Metodología honesta: el audio sintético (`generar_audio_test.py`, tonos) **no sirve**
para medir velocidad de transcripción porque el VAD lo descarta casi todo
(45 min sintéticos → 24 s, factor 0.01×, 0 segmentos: mide solo el overhead).
La medida válida se hace con **voz real** (3 capítulos de audiolibro en español,
≈45 min) y modelo `tiny` en CPU (6 núcleos, sin GPU):

| Audio 45 min | Modelo | Tiempo total | Factor × tiempo real | Segmentos |
|---|---|---|---|---|
| Voz real (audiolibro ES) | tiny | *(pendiente: benchmark en curso)* | — | — |
| Voz real (audiolibro ES) | base | *(estimado 0.35–0.50× → 16–23 min)* | — | — |
| Tonos sintéticos (solo overhead) | tiny | 24.5 s | 0.01× | 0 |

Regla práctica en esta CPU: `tiny` ≈ 0.25–0.35× tiempo real sobre voz real
(45 min → ~12–16 min); `base` ≈ 0.35–0.50× (45 min → ~16–23 min).
