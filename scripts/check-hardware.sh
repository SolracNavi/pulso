#!/usr/bin/env bash
# Releva el hardware/software relevante para MRT3.
# Uso: ./scripts/check-hardware.sh
set -uo pipefail

echo "== Host =="
uname -srm
( . /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" )
echo
echo "== CPU =="
lscpu 2>/dev/null | grep -E 'Model name|CPU\(s\)|Thread|Core|Socket|MHz max' | head -8
echo
echo "== RAM =="
free -h
echo
echo "== GPU / CUDA =="
# Sin la tabla de procesos: puede mostrar programas ajenos del usuario.
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv 2>/dev/null || echo "nvidia-smi no disponible (¿driver no cargado o sin acceso a /dev/nvidia*?)"
nvcc --version 2>/dev/null | tail -2 || echo "nvcc no disponible"
echo
echo "== Disco =="
df -h / "$HOME" 2>/dev/null
echo
echo "== Python / herramientas =="
python3 --version 2>/dev/null
uv --version 2>/dev/null || echo "uv no instalado"
git --version 2>/dev/null
aria2c --version 2>/dev/null | head -1
echo
echo "== Audio =="
pactl info 2>/dev/null | grep -E 'Server Name|Default Sink|Default Source|Default Sample' || echo "pactl no disponible"
