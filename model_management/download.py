"""Descarga reanudable y activación atómica de recursos del modelo.

Características:

- Prioriza ``aria2c`` (si está disponible y la fuente es compatible) y usa
  ``curl`` como respaldo. Nunca instala herramientas globalmente.
- Descarga a ``<destino>.part`` y **solo** tras verificar tamaño + SHA-256 +
  formato se activa con ``os.replace`` (atómico, mismo sistema de archivos).
- Reanudación segura (``-c``/``-C -``): se conserva el progreso útil y se
  reinicia de forma controlada cuando el parcial está corrupto a tamaño final,
  pertenece a otra revisión o cambió el descargador (evita reintentos infinitos
  sobre los mismos bytes y huecos dejados por un descargador anterior).
- Reintentos con espera progresiva, timeouts y manejo de servidores sin HTTP
  Range (curl reinicia desde cero). Sin límite temporal total arbitrario en curl
  (solo ``--speed-limit``/``--speed-time`` para conexiones realmente detenidas).
- Un archivo final **válido** tiene prioridad sobre cualquier parcial residual.
- Detecta ENOSPC y emite un mensaje comprensible (espacio necesario/disponible).
- No imprime tokens ni URLs firmadas completas; solo el identificador del recurso.
- El modo ``--dry-run`` no crea archivos, directorios, locks ni inicia descargas.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import lock as lockmod
from . import verify


class DownloadError(RuntimeError):
    """Fallo de descarga (se conserva la versión anterior del recurso)."""


class InsufficientSpaceError(DownloadError):
    """No hay espacio suficiente para completar la descarga (ENOSPC)."""


def _which(name: str) -> str | None:
    return shutil.which(name)


def _sanitize(text: str) -> str:
    """Elimina URLs de un mensaje de error (no exponer enlaces firmados)."""
    out = []
    for word in str(text).split():
        if word.startswith(("http://", "https://")):
            out.append("<url>")
        else:
            out.append(word)
    return " ".join(out)


def _run(cmd: list[str], show_progress: bool) -> subprocess.CompletedProcess:
    if show_progress:
        return subprocess.run(cmd, check=False)
    return subprocess.run(cmd, check=False, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True)


def downloader_info() -> tuple[str, str]:
    """Devuelve (tipo, ruta) del descargador disponible, o (``"none"``, ``""``)."""
    aria = _which("aria2c")
    if aria:
        return "aria2c", aria
    curl = _which("curl")
    if curl:
        return "curl", curl
    return "none", ""


def require_downloader() -> tuple[str, str]:
    kind, path = downloader_info()
    if kind == "none":
        raise DownloadError(
            "no se encontró aria2c ni curl; instalá uno de los dos (p. ej. "
            "`sudo apt install aria2` o `sudo apt install curl`) e intentá de nuevo"
        )
    return kind, path


def _aria2c_cmd(url: str, dest: Path, connections: int, timeout: int) -> list[str]:
    return [
        "aria2c",
        "-c",                       # reanudar (seguro con su archivo de control)
        "-x", str(connections),     # conexiones por servidor
        "-s", str(connections),     # splits
        "-k", "1M",
        "--file-allocation=none",
        "--max-tries=1",            # los reintentos los gestiona el llamador
        "--connect-timeout", str(timeout),
        "--timeout", str(max(timeout, 60)),
        "--console-log-level=warn",
        "--summary-interval=1",
        "--dir", str(dest.parent),
        "--out", dest.name,
        url,
    ]


def _curl_cmd(url: str, dest: Path, resume: bool, timeout: int) -> list[str]:
    # Sin ``--max-time``: una transferencia que continúa progresando no debe
    # interrumpirse por superar una duración total arbitraria. Las conexiones
    # realmente detenidas se controlan con ``--speed-limit``/``--speed-time``.
    cmd = [
        "curl",
        "-fL",                      # seguir redirecciones, fallar en error HTTP
        "--retry", "1",
        "--retry-all-errors",
        "--connect-timeout", str(timeout),
        "--speed-limit", "1024",
        "--speed-time", str(max(timeout, 60)),
        "-o", str(dest),
    ]
    if resume:
        cmd.extend(["-C", "-"])
    cmd.append(url)
    return cmd


def _no_space(detail: str) -> bool:
    low = detail.lower()
    return "no space left on device" in low or "enospc" in low or "disk full" in low


def _download_once(kind: str, url: str, dest: Path, connections: int,
                   timeout: int, show_progress: bool) -> None:
    if kind == "aria2c":
        cmd = _aria2c_cmd(url, dest, connections, timeout)
    elif kind == "curl":
        resume = dest.exists()
        cmd = _curl_cmd(url, dest, resume, timeout)
    else:
        raise DownloadError("descargador no soportado")
    proc = _run(cmd, show_progress)
    if proc.returncode == 0:
        return

    # curl no puede reanudar si el servidor no admite Range (código 33):
    # eliminar el parcial y reintentar una descarga completa.
    if kind == "curl" and proc.returncode == 33 and dest.exists():
        dest.unlink(missing_ok=True)
        proc = _run(_curl_cmd(url, dest, resume=False, timeout=timeout), show_progress)
        if proc.returncode == 0:
            return

    detail = ""
    if isinstance(proc.stderr, str) and proc.stderr:
        detail = " " + _sanitize(proc.stderr.strip().splitlines()[-1][:300])
    message = f"{kind} terminó con código {proc.returncode}{detail}"
    if _no_space(message):
        raise InsufficientSpaceError(message)
    raise DownloadError(message)


# ---------------------------------------------------------------------------
# Parciales: metadatos y recuperación
# ---------------------------------------------------------------------------

def _part_meta_path(part: Path) -> Path:
    return part.with_name(part.name + ".meta")


def _aria2_control(part: Path) -> Path:
    return part.with_name(part.name + ".aria2")


def _read_part_meta(part: Path) -> dict | None:
    try:
        return json.loads(_part_meta_path(part).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_part_meta(part: Path, resource, kind: str) -> None:
    data = {
        "version": 1,
        "sha256": resource.sha256,
        "size_bytes": resource.size_bytes,
        "downloader": kind,
    }
    _part_meta_path(part).write_text(json.dumps(data), encoding="utf-8")


def _discard_partial(part: Path) -> None:
    """Elimina el parcial y su archivo de control/metadatos (reinicio controlado)."""
    part.unlink(missing_ok=True)
    _aria2_control(part).unlink(missing_ok=True)
    _part_meta_path(part).unlink(missing_ok=True)


def _resume_unsafe(part: Path, resource, kind: str) -> bool:
    """True si reanudar ``part`` con ``kind`` es inseguro y conviene reiniciar.

    Solo se decide la reanudación de parciales **incompletos** (tamaño <
    esperado); un parcial a tamaño final corrupto se descarta en otro punto.
    """
    meta = _read_part_meta(part)
    if meta is None:
        # Sin metadatos: solo se reanuda aria2c si conserva su archivo de
        # control; curl (secuencial) puede continuar de forma segura.
        return kind == "aria2c" and not _aria2_control(part).exists()
    if meta.get("downloader") != kind:
        return True  # cambio de descargador: los huecos/estado no son fiables
    if meta.get("sha256") != resource.sha256 or meta.get("size_bytes") != resource.size_bytes:
        return True  # parcial de otra revisión/recurso
    if kind == "aria2c":
        return not _aria2_control(part).exists()
    return False


def download_resource(resource, url: str, dest: str | Path, *,
                      connections: int = 4, timeout: int = 30,
                      retries: int = 3, show_progress: bool = True,
                      dry_run: bool = False,
                      on_status=None) -> dict:
    """Descarga un recurso verificándolo antes de activarlo.

    Devuelve un dict con ``status`` (``"downloaded"`` o ``"already_verified"``)
    y ``path``. Nunca sobrescribe un archivo ya verificado; si la descarga falla,
    conserva el progreso útil reanudable (o reinicia de forma controlada cuando
    el parcial es irrecuperable) y preserva la versión anterior.
    """
    dest = Path(dest)
    if dry_run:
        return {"status": "dry_run", "path": str(dest), "url": url}

    kind, _ = require_downloader()
    dest.parent.mkdir(parents=True, exist_ok=True)

    with lockmod.resource_lock(dest):
        # 1. Un archivo final válido tiene prioridad sobre cualquier parcial.
        st = verify.resource_status(resource, dest, full=True)
        if st["status"] == verify.VERIFIED:
            return {"status": "already_verified", "path": str(dest)}

        part = verify.partial_path(dest)

        # 2. Si el parcial ya es un archivo completo y válido, activarlo.
        if part.exists():
            st = verify.resource_status(resource, part, full=True)
            if st["status"] == verify.VERIFIED:
                os.replace(part, dest)
                _discard_partial(part)
                return {"status": "downloaded", "path": str(dest)}

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            if on_status:
                on_status("download", resource.id, attempt)
            # 3. Decidir reanudar o reiniciar antes de descargar.
            if part.exists() and (part.stat().st_size >= resource.size_bytes
                                  or _resume_unsafe(part, resource, kind)):
                _discard_partial(part)
            _write_part_meta(part, resource, kind)
            try:
                _download_once(kind, url, part, connections, timeout, show_progress)
            except InsufficientSpaceError:
                raise
            except DownloadError as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 30))
                    continue
                break

            # 4. Verificar ANTES de activar (la activación exige SHA-256).
            st = verify.resource_status(resource, part, full=True)
            if st["status"] == verify.VERIFIED:
                os.replace(part, dest)
                _discard_partial(part)
                return {"status": "downloaded", "path": str(dest)}
            if st["status"] in (verify.CORRUPT, verify.INCOMPATIBLE):
                # Parcial a tamaño final pero íntegro incorrecto: no reintentar
                # sobre los mismos bytes; reiniciar de forma controlada.
                _discard_partial(part)
                last_error = DownloadError(
                    f"parcial íntegro incorrecto ({st['reason']}); se reinició la descarga"
                )
            else:
                # Parcial incompleto: conservarlo para reanudar en el siguiente
                # intento (el progreso útil persiste).
                last_error = DownloadError(
                    f"verificación fallida tras descargar: {st['reason']}"
                )
            if attempt < retries:
                time.sleep(min(2 ** attempt, 30))
                continue

    raise DownloadError(f"descarga de {resource.id!r} fallida: {last_error}")
