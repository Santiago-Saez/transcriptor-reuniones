"""Demo offline del resumen + diarización + Markdown sin necesitar audio real.

Construye segmentos simulados de una reunión en español (con decisiones,
tareas con responsable y dudas), pasa por diarizar/resumir/render y escribe
demo_acta.md. Sirve para verificar la parte de 'acta estructurada' aunque
el audio de prueba sintético no contenga habla real.
"""
from acta.diarize import vector_por_segmento  # noqa (asegura import ok)
from acta.summarize import resumir
from acta.render import render_md
from acta.transcribe import Segmento

TEXTO = [
    (10, 40, "Buenos días, empezamos la reunión de seguimiento del proyecto. Hoy tenemos que revisar el presupuesto y el calendario."),
    (45, 75, "Se decide aprobar el presupuesto de doce mil euros para el servidor nuevo. Queda aprobado por unanimidad."),
    (80, 115, "María se encarga de preparar el informe de costes antes del viernes. Tiene que enviarlo por correo al equipo."),
    (120, 150, "Carlos hará la migración de la base de datos. Debe terminarla para el lunes que viene."),
    (155, 185, "Queda pendiente definir quién revisa la documentación legal. No está claro si lo lleva Ana o lo lleva Pedro, es una duda abierta."),
    (190, 220, "Acordamos usar el nuevo sistema de copias de seguridad. Vamos a adoptar la propuesta del equipo técnico."),
    (225, 255, "Hay que enviar la convocatoria de la próxima reunión. ¿Alguien sabe qué día nos viene bien? Esa es otra duda pendiente."),
    (260, 290, "Para cerrar: el lanzamiento será en marzo si todo va bien. Pedro debe revisar el plan de riesgos."),
]

if __name__ == "__main__":
    segs = [Segmento(inicio=a, fin=b, texto=t) for a, b, t in TEXTO]
    # Hablantes simulados alternos (la diarización real se prueba con audio)
    habs = [f"HABLANTE_{i % 2:02d}" for i in range(len(segs))]
    resumen = resumir(segs, habs)
    md = render_md("Acta de reunión (demo)", "reunion.mp3", segs, habs, resumen,
                   {"modelo": "tiny (demo)", "idioma_info": "es", "t_transcripcion_s": 0}, 300)
    with open("demo_acta.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(f"OK demo_acta.md · temas={len(resumen['temas'])} decisiones={len(resumen['decisiones'])} "
          f"tareas={len(resumen['tareas'])} dudas={len(resumen['dudas'])}")
    for t in resumen["tareas"]:
        print(f"  - {t['texto'][:60]}… → {t['responsable']}")
