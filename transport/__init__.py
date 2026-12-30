"""Transporte de audio PCM por red local (Etapa D).

Protocolo mínimo sobre UDP: numeración de paquetes, timestamps de muestra y
jitter buffer configurable. PCM sin compresión (float32) para mínima latencia.
"""
