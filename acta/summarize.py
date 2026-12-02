"""Resumen estructurado 100% offline: extractivo + reglas (sin LLM).

Devuelve dict con: temas, decisiones, tareas[{tarea, responsable, minuto, cita}],
dudas, y frases relevantes con timestamp para enlazar al audio.
"""
from __future__ import annotations
import re
from dataclasses import dataclass


@dataclass
class Item:
    minuto: float
    texto: str
    hablante: str = ""


PAT_DECISION = re.compile(
    r"(se\s+(decide|decidi[oó]|acuerda|acord[oó]|aprueba|aprob[oó])|acordamos|decidimos|"
    r"queda\s+(aprobado|acordado|decidido)|vamos\s+a\s+(hacer|seguir|usar|adoptar)|"
    r"conclusi[oó]n\s+es|hemos\s+decidido)", re.I)
PAT_TAREA = re.compile(
    r"(tiene[s]?\s+que|debe[s]?\s+de|hay\s+que|se\s+encarga|responsable|"
    r"para\s+el\s+(lunes|martes|miércoles|jueves|viernes|próximo|día\s+\d)|"
    r"antes\s+del|deadline|entregar|enviar|preparar|revisar|har[eá]\b|"
    r"me\s+(encargo|comprometo)|te\s+encargas)", re.I)
PAT_DUDA = re.compile(
    r"(pendiente|no\s+está\s+claro|duda|incertidumbre|por\s+definir|"
    r"falta\s+(por|de)|habr[ií]a\s+que\s+ver|no\s+sabemos|\?\s*$|\?)", re.I)
PAT_NOMBRE = re.compile(r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)?)\b")


def _oraciones(segmentos, hablantes) -> list[Item]:
    items: list[Item] = []
    for s, h in zip(segmentos, hablantes):
        # partir por puntuación fuerte, conservando timestamp aprox del segmento
        partes = re.split(r"(?<=[.!?])\s+", s.texto.strip())
        n = max(1, len(partes))
        for i, p in enumerate(partes):
            p = p.strip()
            if len(p) < 4:
                continue
            t = s.inicio + (s.fin - s.inicio) * i / n
            items.append(Item(minuto=t, texto=p, hablante=h))
    return items


def _tfidf_top(oraciones: list[str], top: int) -> list[int]:
    """Top-N por TF-IDF con solo stdlib+sklearn si está, si no por longitud."""
    if not oraciones:
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=2000).fit_transform(oraciones)
        punt = vec.sum(axis=1).A1
        idx = sorted(range(len(oraciones)), key=lambda i: -punt[i])[:top]
        # reordenar cronológicamente para legibilidad
        return sorted(idx)
    except Exception:
        idx = sorted(range(len(oraciones)), key=lambda i: -len(oraciones[i]))[:top]
        return sorted(idx)


def _responsable(texto: str) -> str:
    # "María se encarga de…" (nombre delante)
    m = re.search(r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)?)\s+se\s+encarga", texto)
    if m:
        return m.group(1)
    m = re.search(r"(se\s+encarga|responsable)\s+(de\s+)?([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)?)", texto, re.I)
    if m:
        cand = m.group(3)
        # evita capturar verbos ("de preparar"): el responsable suele ser nombre propio;
        # si la palabra es minúscula en el texto original, descartar
        if cand and cand[0].isupper():
            return cand
    # "Carlos hará…", "Pedro debe revisar…", "Ana prepara…"
    m = re.search(r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)\s+(hará|haré|debe|deben|tiene\s+que|prepara|revisa|envía|entrega)\b", texto)
    if m:
        return m.group(1)
    return "Sin asignar"


def resumir(segmentos, hablantes, max_temas: int = 8) -> dict:
    oraciones = _oraciones(segmentos, hablantes)
    textos = [o.texto for o in oraciones]
    top_idx = _tfidf_top(textos, max_temas)
    temas = [oraciones[i] for i in top_idx]

    decisiones = [o for o in oraciones if PAT_DECISION.search(o.texto)]
    dudas = [o for o in oraciones if PAT_DUDA.search(o.texto)]
    tareas = []
    for o in oraciones:
        if PAT_TAREA.search(o.texto):
            tareas.append({"texto": o.texto, "responsable": _responsable(o.texto),
                           "minuto": o.minuto, "hablante": o.hablante})
    return {"temas": temas, "decisiones": decisiones, "tareas": tareas,
            "dudas": dudas, "n_oraciones": len(oraciones)}
