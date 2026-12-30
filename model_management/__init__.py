"""Gestión reproducible, verificable y recuperable de modelos de Pulso.

Este paquete es **independiente** de la aplicación y del instalador: solo usa la
biblioteca estándar de Python (≥ 3.11, por `tomllib`) para que
`scripts/models.sh` pueda ejecutarse con un intérprete del sistema, antes o
después de instalar los perfiles, y sin depender del entorno virtual.

Responsabilidades:
- ``paths``   — resolución XDG del almacenamiento de modelos y precedencia.
- ``manifest``— lectura y validación de ``configs/models-manifest.toml``.
- ``verify``  — tamaño, SHA-256 y formato de los recursos.
- ``lock``    — bloqueo por recurso (fcntl.flock).
- ``download``— descarga reanudable (aria2c/curl), staging y activación atómica.
- ``cli``     — interfaz de línea de comandos (``scripts/models.sh``).
"""

from __future__ import annotations

__version__ = "4.2.5"
