"""CLI: python -m acta audio --hablantes 2 -o acta.md"""
from __future__ import annotations
import argparse
import os
import sys
import tempfile
import time


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="acta",
        description="Convierte grabaciones en actas Markdown, 100% en local y offline.")
    p.add_argument("audio", nargs="?", help="Archivo de audio (mp3/wav/m4a/ogg).")
    p.add_argument("-o", "--salida", default="acta.md", help="Markdown de salida.")
    p.add_argument("--hablantes", type=int, default=2, help="Nº de hablantes a distinguir.")
    p.add_argument("--idioma", default="es", help="Código de idioma (es, ca, en, …).")
    p.add_argument("--modelo", default="base", help="Modelo Whisper: tiny/base/small/medium.")
    p.add_argument("--titulo", default="Acta de reunión", help="Título del Markdown.")
    p.add_argument("--offline", action="store_true", help="No usar internet (solo caché local).")
    p.add_argument("--device", default="cpu", help="cpu o cuda.")
    p.add_argument("--compute", default="int8", help="Tipo de cómputo ctranslate2 (int8/float32…).")
    p.add_argument("--descargar-modelo", metavar="MODELO", default=None,
                   help="Precarga un modelo para uso offline y sale (ej: --descargar-modelo base).")
    return p


def cmd_descargar_modelo(modelo: str):
    from faster_whisper import WhisperModel
    print(f"Descargando modelo '{modelo}' para caché local…")
    WhisperModel(modelo, device="cpu", compute_type="int8")
    print("OK. Ya puedes usar --offline.")


def duracion_wav(wav: str) -> float:
    import wave
    with wave.open(wav, "rb") as w:
        return w.getnframes() / w.getframerate()


def main(argv=None) -> int:
    t_total0 = time.time()
    args = construir_parser().parse_args(argv)
    if args.descargar_modelo:
        cmd_descargar_modelo(args.descargar_modelo)
        return 0
    if not args.audio:
        construir_parser().print_help()
        return 2
    if not os.path.exists(args.audio):
        print(f"ERROR: no existe {args.audio}", file=sys.stderr)
        return 1

    from .audio import a_wav16k
    from .transcribe import transcribir
    from .diarize import diarizar
    from .summarize import resumir
    from .render import render_md

    print(f"[1/4] Convirtiendo audio a wav 16kHz mono… ({args.audio})")
    t0 = time.time()
    tmp = tempfile.mktemp(suffix="_16k.wav")
    a_wav16k(args.audio, tmp)
    dur = duracion_wav(tmp)
    print(f"      listo en {time.time()-t0:.1f}s · duración: {dur/60:.1f} min")

    print(f"[2/4] Transcribiendo en local (modelo={args.modelo}, idioma={args.idioma})…")
    segs, meta = transcribir(tmp, modelo=args.modelo, idioma=args.idioma,
                             device=args.device, compute=args.compute,
                             offline=args.offline)
    print(f"      {len(segs)} segmentos en {meta['t_transcripcion_s']}s "
          f"(carga modelo: {meta['t_carga_s']}s)")

    print(f"[3/4] Diarizando (aprox, {args.hablantes} hablantes, offline)…")
    t0 = time.time()
    habs = diarizar(tmp, segs, n_hablantes=args.hablantes)
    t_diar = time.time() - t0
    print(f"      listo en {t_diar:.1f}s")

    print("[4/4] Resumiendo y generando Markdown…")
    resumen = resumir(segs, habs)
    audio_ref = os.path.basename(args.audio)
    md = render_md(args.titulo, audio_ref, segs, habs, resumen, meta, dur)
    with open(args.salida, "w", encoding="utf-8") as f:
        f.write(md)
    total = time.time() - t_total0
    print(f"\nOK → {args.salida}")
    print(f"Tiempos: transcripción {meta['t_transcripcion_s']}s + diarización {t_diar:.1f}s "
          f"= total {total:.1f}s ({total/60:.1f} min) para {dur/60:.1f} min de audio "
          f"→ factor {total/max(1,dur):.2f}× tiempo real.")
    print(f"Temas:{len(resumen['temas'])} Decisiones:{len(resumen['decisiones'])} "
          f"Tareas:{len(resumen['tareas'])} Dudas:{len(resumen['dudas'])}")
    try:
        os.remove(tmp)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
