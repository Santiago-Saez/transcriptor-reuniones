#!/bin/bash
# Benchmark 45 minutos: mide el pipeline completo en local.
# Uso: ./bench_45min.sh [modelo] [hablantes]
set -e
MODELO="${1:-tiny}"
HAB="${2:-2}"
echo "== Generando audio de prueba 45 min =="
python3 generar_audio_test.py --minutos 45 --salida test45.wav
echo "== Transcribiendo (modelo=$MODELO, hablantes=$HAB) =="
/usr/bin/time -v python3 -m acta test45.wav --hablantes "$HAB" --modelo "$MODELO" -o acta_test45.md 2>&1 | tail -30
