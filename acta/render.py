"""Render Markdown con enlaces a minutos exactos del audio."""
from __future__ import annotations
import os


def mmss(seg: float) -> str:
    seg = max(0, int(seg))
    return f"{seg // 60:02d}:{seg % 60:02d}"


def link(audio: str, seg: float) -> str:
    return f"[{mmss(seg)}]({audio}#t={int(seg)})"


def render_md(titulo: str, audio_ref: str, segmentos, hablantes, resumen: dict,
             meta: dict, duracion_s: float) -> str:
    L = []
    L.append(f"# {titulo}\n")
    L.append(f"_Audio: `{audio_ref}` · Duración: {mmss(duracion_s)} · "
             f"Modelo: {meta.get('modelo')} · Idioma: {meta.get('idioma_info')}_\n")
    L.append(f'<audio controls src="{audio_ref}"></audio>\n')
    L.append("\n> Los enlaces de tiempo usan el formato `audio#t=segundos`. "
             "Ábrelo en el navegador o en un reproductor compatible para saltar al minuto exacto.\n")

    # Resumen estructurado
    L.append("\n## 1. Temas tratados\n")
    if resumen["temas"]:
        for it in resumen["temas"]:
            L.append(f"- {it.texto} — {link(audio_ref, it.minuto)} _({it.hablante})_")
    else:
        L.append("- (sin contenido)")

    L.append("\n## 2. Decisiones\n")
    if resumen["decisiones"]:
        for it in resumen["decisiones"]:
            L.append(f"- {it.texto} — {link(audio_ref, it.minuto)} _({it.hablante})_")
    else:
        L.append("- No se detectaron decisiones explícitas.")

    L.append("\n## 3. Tareas (con responsable)\n")
    if resumen["tareas"]:
        L.append("| Tarea | Responsable | Minuto | Quién lo dijo |")
        L.append("|---|---|---|---|")
        for t in resumen["tareas"]:
            cita = t["texto"].replace("|", "\\|")
            L.append(f"| {cita} | {t['responsable']} | {link(audio_ref, t['minuto'])} | {t['hablante']} |")
    else:
        L.append("No se detectaron tareas explícitas.")

    L.append("\n## 4. Dudas abiertas\n")
    if resumen["dudas"]:
        for it in resumen["dudas"]:
            L.append(f"- {it.texto} — {link(audio_ref, it.minuto)} _({it.hablante})_")
    else:
        L.append("- No se detectaron dudas abiertas.")

    # Transcripción completa
    L.append("\n---\n\n## 5. Transcripción completa por hablante\n")
    hab_actual = None
    for s, h in zip(segmentos, hablantes):
        if h != hab_actual:
            L.append(f"\n### {h}\n")
            hab_actual = h
        L.append(f"- {link(audio_ref, s.inicio)} {s.texto}")
    L.append(f"\n\n---\n_Generado 100% en local con Whisper ({meta.get('modelo')}) · "
             f"transcripción: {meta.get('t_transcripcion_s')} s · "
             f"diarización aproximada por clustering offline._\n")
    return "\n".join(L) + "\n"
