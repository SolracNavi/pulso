"""Interfaz de línea de comandos del gestor de modelos.

Punto de entrada: ``scripts/models.sh`` → ``python3 -m model_management.cli``.

Solo usa la biblioteca estándar. La salida ``--json`` es estable y pensada para
scripts externos.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from . import download as download_mod
from . import manifest as manifest_mod
from . import paths
from . import verify as verify_mod

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

# Margen de seguridad (20%) para el cálculo de espacio en disco.
_SPACE_MARGIN = 1.2


class CliError(Exception):
    """Error de uso (argumentos/estado) que produce exit code 2."""


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _gib(value: int | float) -> str:
    return f"{value / (1024 ** 3):.2f} GiB"


def _human_size(value: int | float) -> str:
    if value >= 1024 ** 3:
        return _gib(value)
    if value >= 1024 ** 2:
        return f"{value / (1024 ** 2):.1f} MiB"
    if value >= 1024:
        return f"{value / 1024:.1f} KiB"
    return f"{value} B"


def _disk_free(path: Path) -> int:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return 0


def _state_label(status: str) -> str:
    return {
        verify_mod.MISSING: "pendiente",
        verify_mod.INCOMPLETE: "descarga incompleta",
        verify_mod.INSTALLED: "instalado",
        verify_mod.VERIFIED: "verificado",
        verify_mod.CORRUPT: "corrupto",
        verify_mod.INCOMPATIBLE: "incompatible",
    }.get(status, status)


def _needs_download(status: str) -> bool:
    return status in (verify_mod.MISSING, verify_mod.INCOMPLETE)


class Manager:
    """Agrupa el manifiesto y el directorio de modelos resueltos."""

    def __init__(self, models_dir: str | None):
        self.manifest = manifest_mod.load_manifest()
        self.models_dir = paths.resolve_models_dir(models_dir)
        self.magenta_home = paths.magenta_home(self.models_dir)

    def resource_path(self, resource) -> Path:
        return self.magenta_home / resource.path

    def resource_states(self, model_id: str, full: bool):
        resources = self.manifest.resources_for(model_id)
        return [(r, verify_mod.resource_status(r, self.resource_path(r), full=full))
                for r in resources]

    def missing_bytes(self, states) -> int:
        total = 0
        for resource, st in states:
            if _needs_download(st["status"]):
                total += resource.size_bytes
        return total

    def pending_bytes(self, states) -> int:
        """Bytes que faltan para dejar todos los recursos íntegros.

        No cuenta dos veces los recursos completos y descuenta lo ya recibido de
        las descargas parciales (``.part``/truncadas), de modo que el cálculo de
        espacio previo a la descarga sea realista.
        """
        total = 0
        for resource, st in states:
            status = st["status"]
            if status in (verify_mod.VERIFIED, verify_mod.INSTALLED):
                continue
            if status in (verify_mod.CORRUPT, verify_mod.INCOMPATIBLE,
                          verify_mod.MISSING):
                total += resource.size_bytes
            elif status == verify_mod.INCOMPLETE:
                have = int(st.get("size", 0) or 0)
                total += max(0, resource.size_bytes - have)
        return total

    def aggregate(self, model_id: str, full: bool) -> dict:
        states = self.resource_states(model_id, full)
        required = [s for r, s in states if r.role == "required"]
        verified = all(s["status"] == verify_mod.VERIFIED for s in required)
        any_missing = any(s["status"] != verify_mod.VERIFIED for s in required)
        return {
            "model": model_id,
            "verified": verified,
            "needs_download": any_missing,
            "states": states,
            "missing_bytes": self.missing_bytes(states),
        }


# ---------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------

def _model(mgr: Manager, model_id: str):
    """Obtiene un modelo del manifiesto; ``CliError`` (exit 2) si no existe."""
    try:
        return mgr.manifest.model(model_id)
    except manifest_mod.ManifestError as exc:
        raise CliError(str(exc)) from exc

def _cmd_list(mgr: Manager, args) -> int:
    out = {"models": []}
    for model_id in mgr.manifest.model_ids:
        model = _model(mgr, model_id)
        states = mgr.resource_states(model_id, full=False)
        entry = {
            "id": model_id,
            "name": model.name,
            "resources": [
                {"id": r.id, "path": r.path, "role": r.role,
                 "status": st["status"], "size": st.get("size", 0),
                 "expected_size": r.size_bytes}
                for r, st in states
            ],
        }
        out["models"].append(entry)
    if args.json:
        _print_json(out)
        return EXIT_OK
    for entry in out["models"]:
        print(f"{entry['id']} — {entry['name']}")
        for res in entry["resources"]:
            label = _state_label(res["status"])
            print(f"  [{label:<18}] {res['path']}  ({_human_size(res['expected_size'])})")
    print(f"\nDirectorio de modelos: {mgr.models_dir}")
    return EXIT_OK


def _cmd_status(mgr: Manager, args) -> int:
    out = {"models_dir": str(mgr.models_dir), "models": []}
    overall = True
    for model_id in mgr.manifest.model_ids:
        agg = mgr.aggregate(model_id, full=True)
        overall = overall and agg["verified"]
        entry = {
            "id": model_id,
            "verified": agg["verified"],
            "resources": [
                {"id": r.id, "role": r.role, "status": st["status"],
                 "reason": st.get("reason", ""), "size": st.get("size", 0),
                 "sha256": st.get("sha256", "")}
                for r, st in agg["states"]
            ],
        }
        out["models"].append(entry)
    free = _disk_free(mgr.models_dir)
    out["free_bytes"] = free
    if args.json:
        _print_json(out)
        return EXIT_OK
    for entry in out["models"]:
        model = mgr.manifest.model(entry["id"])
        print(f"{entry['id']} — {model.name}")
        for res in entry["resources"]:
            print(f"  [{_state_label(res['status']):<18}] {res['id']}"
                  + (f"  ({res['reason']})" if res["reason"] else ""))
    print(f"\nDirectorio de modelos: {mgr.models_dir}")
    print(f"Espacio libre: {_human_size(free)}")
    return EXIT_OK if overall else EXIT_ERROR


def _cmd_info(mgr: Manager, args) -> int:
    model_id = args.model
    model = _model(mgr, model_id)
    states = mgr.resource_states(model_id, full=False)
    resources = [
        {"id": r.id, "path": r.path, "filename": r.filename, "format": r.format,
         "role": r.role, "size_bytes": r.size_bytes, "sha256": r.sha256,
         "hash_source": r.hash_source, "status": st["status"]}
        for r, st in states
    ]
    out = {
        "model": {
            "id": model.id, "name": model.name, "description": model.description,
            "provider": model.provider, "repository": model.repository,
            "revision": model.revision, "revision_commit": model.revision_commit,
            "engine_compat": model.engine_compat, "license": model.license,
            "license_url": model.license_url, "license_note": model.license_note,
            "auth": model.auth, "auth_note": model.auth_note,
            "license_requires_acceptance": model.license_requires_acceptance,
        },
        "resources": resources,
    }
    if args.json:
        _print_json(out)
        return EXIT_OK
    m = out["model"]
    print(f"Modelo: {m['id']} — {m['name']}")
    print(f"  Proveedor: {m['provider']}")
    print(f"  Repositorio: {m['repository']}")
    print(f"  Revisión: {m['revision']} (commit {m['revision_commit']})")
    print(f"  Licencia: {m['license']}  {m['license_url']}")
    print(f"  Autenticación: {m['auth']}")
    if m["description"]:
        print(f"  {m['description']}")
    print("  Recursos:")
    for r in resources:
        print(f"    [{_state_label(r['status']):<18}] {r['path']} "
              f"({_human_size(r['size_bytes'])}, {r['format']}, {r['role']})")
    if m["license_note"]:
        print(f"  Términos: {m['license_note']}")
    return EXIT_OK


def _cmd_plan(mgr: Manager, args) -> int:
    model_id = args.model
    model = _model(mgr, model_id)
    states = mgr.resource_states(model_id, full=False)
    pending = [r for r, st in states if _needs_download(st["status"])]
    broken = [r for r, st in states
              if st["status"] in (verify_mod.CORRUPT, verify_mod.INCOMPATIBLE)]
    pending_bytes = mgr.pending_bytes(states)
    free = _disk_free(mgr.models_dir)
    required = int(pending_bytes * _SPACE_MARGIN)
    out = {
        "model": model_id,
        "revision": model.revision,
        "download_bytes": pending_bytes,
        "free_bytes": free,
        "required_bytes": required,
        "sufficient_space": required <= free,
        "pending": [{"id": r.id, "path": r.path, "size_bytes": r.size_bytes}
                    for r in pending],
        "broken": [{"id": r.id, "path": r.path, "status": st["status"]}
                   for r, st in states
                   if st["status"] in (verify_mod.CORRUPT, verify_mod.INCOMPATIBLE)],
        "requires_network": bool(pending or broken),
    }
    if args.json:
        _print_json(out)
        return EXIT_OK
    print(f"Plan para {model_id} (revisión {model.revision})")
    print(f"  Destino: {mgr.magenta_home}")
    print(f"  Por descargar: {_human_size(pending_bytes)}")
    print(f"  Espacio libre: {_human_size(free)}")
    print(f"  Espacio necesario (con margen): {_human_size(required)}")
    for r in pending:
        print(f"    [pendiente] {r.path} ({_human_size(r.size_bytes)})")
    for r, st in states:
        if st["status"] in (verify_mod.CORRUPT, verify_mod.INCOMPATIBLE):
            print(f"    [{_state_label(st['status'])}] {r.path} — reparar con: "
                  f"models.sh repair {model_id}")
    if not out["sufficient_space"]:
        print(f"  ⚠ espacio insuficiente: faltan {_human_size(required - free)}")
    if args.offline and (pending or broken):
        print("  (modo offline: no se descargará; usar sin --offline para descargar)")
    return EXIT_OK


def _space_check(mgr: Manager, model_id: str, states) -> dict | None:
    """Devuelve un dict con el déficit de espacio, o None si hay suficiente.

    Se evalúa antes de iniciar la descarga para no empezar innecesariamente y
    para emitir un mensaje comprensible con espacio necesario y disponible.
    """
    pending = mgr.pending_bytes(states)
    if pending <= 0:
        return None
    required = int(pending * _SPACE_MARGIN)
    free = _disk_free(mgr.models_dir)
    if required <= free:
        return None
    return {"pending_bytes": pending, "required_bytes": required, "free_bytes": free}


def _report_insufficient_space(args, model_id: str, short: dict) -> int:
    msg = (f"espacio insuficiente para descargar {model_id!r}: se necesitan "
           f"{_human_size(short['required_bytes'])} (con margen) y hay "
           f"{_human_size(short['free_bytes'])} libres en el destino.")
    if args.json:
        _print_json({"model": model_id, "error": msg,
                     "required_bytes": short["required_bytes"],
                     "free_bytes": short["free_bytes"], "exit_code": EXIT_ERROR})
    else:
        print(f"error: {msg}", file=sys.stderr)
    return EXIT_ERROR


def _confirm(model, args) -> None:
    if args.dry_run or args.yes:
        return
    print(f"Modelo: {model.id} ({model.name})")
    print(f"  Fuente: {model.repository} @ {model.revision}")
    print(f"  Licencia: {model.license}  {model.license_url}")
    if model.license_note:
        print(f"  Términos: {model.license_note}")
    print("  Nota: descargar no constituye una aceptación de contrato por tu "
          "cuenta; solo se te informa de la licencia y los términos.")
    try:
        answer = input("¿Continuar con la descarga? [s/N] ").strip().lower()
    except EOFError:
        raise CliError("sin entrada interactiva; usá --yes para confirmar")
    if answer not in ("s", "si", "sí", "y", "yes"):
        raise CliError("cancelado por el usuario")


def _cmd_download(mgr: Manager, args) -> int:
    _require_online(args)
    model_id = args.model
    model = _model(mgr, model_id)
    # La clasificación usa verificación completa (SHA-256 + formato), no
    # solo el tamaño. Un archivo del mismo tamaño con contenido distinto es
    # CORRUPT y no puede declararse "disponible". `download` es una operación
    # explícita e infrecuente: aquí sí se verifica; la comprobación rápida (solo
    # tamaño) se reserva para consultas de estado frecuentes (p. ej. /api/status).
    states = mgr.resource_states(model_id, full=True)
    targets = [(r, st) for r, st in states if _needs_download(st["status"])]
    broken = [(r, st) for r, st in states
              if st["status"] in (verify_mod.CORRUPT, verify_mod.INCOMPATIBLE)]

    if not targets:
        if broken:
            if args.json:
                _print_json({
                    "model": model_id,
                    "downloaded": [],
                    "broken": [{"id": r.id, "path": r.path,
                                "status": st["status"]} for r, st in broken],
                    "error": "hay recursos corruptos o incompatibles; usar repair",
                    "exit_code": EXIT_ERROR,
                })
            else:
                print("Recursos corruptos/incompatibles (no se descargan en "
                      "`download`):")
                for r, st in broken:
                    print(f"  [{_state_label(st['status'])}] {r.path} — usar: "
                          f"models.sh repair {model_id}")
                print("error: no se descargó nada porque hay recursos corruptos "
                      "o incompatibles que requieren repair.", file=sys.stderr)
            return EXIT_ERROR
        if args.json:
            _print_json({"model": model_id, "downloaded": [],
                         "note": "nada que descargar (recursos verificados)"})
        else:
            print("Nada que descargar: los recursos requeridos ya están verificados.")
        return EXIT_OK

    if broken and not args.json:
        print("Recursos corruptos/incompatibles (no se descargan en `download`):")
        for r, st in broken:
            print(f"  [{_state_label(st['status'])}] {r.path} — usar: "
                  f"models.sh repair {model_id}")

    # Comprobación de espacio ANTES de descargar.
    if not args.dry_run:
        short = _space_check(mgr, model_id, targets)
        if short is not None:
            return _report_insufficient_space(args, model_id, short)

    if not args.dry_run:
        _confirm(model, args)

    results = []
    for r, st in targets:
        url = mgr.manifest.resolve_url(r)
        dest = mgr.resource_path(r)
        res = download_mod.download_resource(
            r, url, dest,
            connections=args.connections,
            timeout=args.timeout,
            retries=args.retries,
            show_progress=not args.json,
            dry_run=args.dry_run,
        )
        results.append({"id": r.id, "status": res["status"], "path": res["path"]})
        if not args.json and not args.dry_run:
            print(f"  [ok] {r.path}")

    out = {"model": model_id, "downloaded": results}
    if args.json:
        _print_json(out)
    return EXIT_OK


def _cmd_repair(mgr: Manager, args) -> int:
    _require_online(args)
    model_id = args.model
    model = _model(mgr, model_id)
    states = mgr.resource_states(model_id, full=True)
    targets = [(r, st) for r, st in states
               if st["status"] != verify_mod.VERIFIED]
    if not targets:
        print("Nada que reparar: todos los recursos están verificados.") \
            if not args.json else _print_json({"model": model_id, "repaired": []})
        return EXIT_OK
    # Comprobación de espacio ANTES de re-descargar.
    if not args.dry_run:
        short = _space_check(mgr, model_id, targets)
        if short is not None:
            return _report_insufficient_space(args, model_id, short)
    if not args.dry_run:
        _confirm(model, args)
    results = []
    for r, st in targets:
        url = mgr.manifest.resolve_url(r)
        dest = mgr.resource_path(r)
        res = download_mod.download_resource(
            r, url, dest,
            connections=args.connections,
            timeout=args.timeout,
            retries=args.retries,
            show_progress=not args.json,
            dry_run=args.dry_run,
        )
        results.append({"id": r.id, "status": res["status"], "path": res["path"]})
        if not args.json and not args.dry_run:
            print(f"  [ok] {r.path}")
    out = {"model": model_id, "repaired": results}
    if args.json:
        _print_json(out)
    return EXIT_OK


def _cmd_verify(mgr: Manager, args) -> int:
    model_id = args.model
    model = _model(mgr, model_id)
    states = mgr.resource_states(model_id, full=True)
    required = [(r, st) for r, st in states if r.role == "required"]
    auxiliary = [(r, st) for r, st in states if r.role != "required"]
    required_ok = all(st["status"] == verify_mod.VERIFIED for _, st in required)
    out = {
        "model": model_id,
        "verified": required_ok,
        "resources": [
            {"id": r.id, "role": r.role, "status": st["status"],
             "reason": st.get("reason", ""), "size": st.get("size", 0),
             "sha256": st.get("sha256", "")}
            for r, st in states
        ],
    }
    if args.json:
        _print_json(out)
        return EXIT_OK if required_ok else EXIT_ERROR
    print(f"Verificación de {model_id} ({model.name})")
    for r, st in required:
        print(f"  [{_state_label(st['status']):<18}] {r.path}"
              + (f"  ({st['reason']})" if st.get("reason") else ""))
    for r, st in auxiliary:
        print(f"  [{_state_label(st['status']):<18}] {r.path} (auxiliar)")
    print("Resultado: " + ("verificado" if required_ok else "NO verificado"))
    if not required_ok:
        print(f"  Sugerencia: {_verify_hint(model_id, states)}")
    return EXIT_OK if required_ok else EXIT_ERROR


def _verify_hint(model_id: str, states) -> str:
    """Sugerencia que realmente resuelve el estado detectado.

    Para corrupción/versión incompatible recomienda `repair` (no `download`, que
    ignora los recursos corruptos); para ausencia/parcial recomienda `download`.
    """
    statuses = {st["status"] for _, st in states}
    if statuses & {verify_mod.CORRUPT, verify_mod.INCOMPATIBLE}:
        return f"magenta-models repair {model_id}"
    return f"magenta-models download {model_id}"


def _cmd_import(mgr: Manager, args) -> int:
    model_id = args.model
    _model(mgr, model_id)
    src = Path(args.path).expanduser()
    if not src.exists():
        raise CliError(f"la ruta no existe: {src}")

    if src.is_file():
        return _import_file(mgr, model_id, src, args)
    return _import_dir(mgr, model_id, src, args)


def _import_file(mgr: Manager, model_id: str, src: Path, args) -> int:
    resource = _identify_resource(mgr, model_id, src)
    st = verify_mod.verify_resource(resource, src)
    out = {
        "model": model_id,
        "source": str(src),
        "resource": resource.id,
        "status": st["status"],
    }
    if st["status"] != verify_mod.VERIFIED:
        if args.json:
            _print_json({**out, "imported": False})
        else:
            print(f"No se importó: {resource.id} en {src} no está verificado "
                  f"({st['reason']}); puede ser una versión incompatible.")
        return EXIT_ERROR

    dest = mgr.resource_path(resource)
    if args.dry_run:
        if args.json:
            _print_json({**out, "imported": False, "dest": str(dest),
                         "dry_run": True})
        else:
            print(f"[dry-run] se copiaría {src} → {dest}")
        return EXIT_OK
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Copia atómica al almacenamiento administrado (no modifica el origen).
    tmp = verify_mod.partial_path(dest)
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)
    out["imported"] = True
    out["dest"] = str(dest)
    if args.json:
        _print_json(out)
    else:
        print(f"Importado {resource.id} → {dest}")
    return EXIT_OK


def _import_dir(mgr: Manager, model_id: str, src: Path, args) -> int:
    home, models_root = _detect_magenta_home(src)
    if home is None:
        raise CliError(
            f"no se detectó el layout magenta-rt-v3 en {src}; esperaba "
            f"<dir>/checkpoints/ y <dir>/resources/ (o un subdirectorio "
            f"magenta-rt-v3)"
        )
    states = []
    ok_all = True
    for resource in mgr.manifest.resources_for(model_id):
        p = home / resource.path
        st = verify_mod.verify_resource(resource, p)
        states.append((resource, st))
        if resource.role == "required" and st["status"] != verify_mod.VERIFIED:
            ok_all = False
    out = {
        "model": model_id,
        "source": str(src),
        "magenta_home": str(home),
        "models_root": str(models_root),
        "compatible": ok_all,
        "resources": [
            {"id": r.id, "role": r.role, "status": st["status"],
             "reason": st.get("reason", "")}
            for r, st in states
        ],
    }
    if not ok_all:
        if args.json:
            _print_json({**out, "registered": False})
        else:
            print("No se registró: hay recursos requeridos no verificados "
                  "(posible versión incompatible):")
            for r, st in states:
                if r.role == "required" and st["status"] != verify_mod.VERIFIED:
                    print(f"  [{_state_label(st['status'])}] {r.path}")
        return EXIT_ERROR

    if args.dry_run:
        if args.json:
            _print_json({**out, "registered": False, "dry_run": True})
        else:
            print(f"[dry-run] se registraría models_dir = {models_root}")
        return EXIT_OK

    # Registrar en la configuración persistente (sin mover ni copiar pesos).
    cfg = paths.write_persistent_models_dir(models_root)
    out["registered"] = True
    out["config"] = str(cfg)
    if args.json:
        _print_json(out)
    else:
        print(f"Ubicación registrada: models_dir = {models_root}")
        print(f"Configuración: {cfg}")
        print("Los pesos no se movieron ni copiaron; se reutilizan en su lugar.")
    return EXIT_OK


def _identify_resource(mgr: Manager, model_id: str, path: Path):
    name = path.name
    for resource in mgr.manifest.resources_for(model_id):
        if resource.filename == name:
            return resource
    raise CliError(
        f"no se pudo identificar el recurso {name!r}; los nombres esperados "
        f"son: {[r.filename for r in mgr.manifest.resources_for(model_id)]}"
    )


def _detect_magenta_home(path: Path) -> tuple[Path | None, Path | None]:
    """Detecta el directorio ``magenta-rt-v3`` y su raíz ``models_dir``."""
    candidates = [path]
    if path.name != paths.ENGINE_SUBDIR:
        candidates.append(path / paths.ENGINE_SUBDIR)
    for cand in candidates:
        if (cand / "checkpoints").is_dir() or (cand / "resources").is_dir():
            return cand, cand.parent
    return None, None


# ---------------------------------------------------------------------------
# Argumentos y despacho
# ---------------------------------------------------------------------------

def _common_flags(parser: argparse.ArgumentParser) -> None:
    # ``default=SUPPRESS`` para que una bandera dada antes del subcomando no sea
    # sobrescrita por el valor por defecto del subparser (y viceversa).
    parser.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS,
                        help="planificar sin crear archivos, locks ni descargas")
    parser.add_argument("--yes", "-y", action="store_true", default=argparse.SUPPRESS,
                        help="no pedir confirmación interactiva")
    parser.add_argument("--offline", action="store_true", default=argparse.SUPPRESS,
                        help="prohibir cualquier acceso a red")
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="salida JSON estable para scripts")
    parser.add_argument("--models-dir", metavar="DIR", default=argparse.SUPPRESS,
                        help="directorio raíz del almacenamiento de modelos "
                             "(máxima prioridad)")
    parser.add_argument("--connections", metavar="N", type=int,
                        default=argparse.SUPPRESS,
                        help="conexiones paralelas de aria2c (def. 4)")
    parser.add_argument("--timeout", metavar="SEC", type=int,
                        default=argparse.SUPPRESS,
                        help="timeout de conexión en segundos (def. 30)")
    parser.add_argument("--retries", metavar="N", type=int,
                        default=argparse.SUPPRESS,
                        help="reintentos con espera progresiva (def. 3)")


def _normalize(args: argparse.Namespace) -> argparse.Namespace:
    """Resuelve los valores por defecto de las banderas comunes."""
    args.dry_run = bool(getattr(args, "dry_run", False))
    args.yes = bool(getattr(args, "yes", False))
    args.offline = bool(getattr(args, "offline", False))
    args.json = bool(getattr(args, "json", False))
    args.models_dir = getattr(args, "models_dir", None)
    args.connections = int(getattr(args, "connections", 4))
    args.timeout = int(getattr(args, "timeout", 30))
    args.retries = int(getattr(args, "retries", 3))
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="models.sh",
        description="Gestión reproducible, verificable y recuperable de modelos "
                    "de Pulso.",
    )
    _common_flags(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, help_text):
        p = sub.add_parser(name, help=help_text)
        _common_flags(p)
        return p

    add("list", "listar modelos y estado de sus recursos")
    add("status", "estado completo con verificación de integridad")
    p_info = add("info", "mostrar metadatos y licencia de un modelo")
    p_info.add_argument("model")
    p_plan = add("plan", "mostrar qué falta descargar y espacio necesario")
    p_plan.add_argument("model")
    p_down = add("download", "descargar los recursos que faltan")
    p_down.add_argument("model")
    p_repair = add("repair", "re-descargar recursos corruptos/incompletos")
    p_repair.add_argument("model")
    p_verify = add("verify", "verificar integridad de un modelo")
    p_verify.add_argument("model")
    p_import = add("import", "registrar/importar modelos existentes")
    p_import.add_argument("model")
    p_import.add_argument("path")
    return parser


def _require_online(args) -> None:
    if args.offline:
        raise CliError("esta operación requiere red; incompatible con --offline")


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = _normalize(parser.parse_args(argv))

    dispatch = {
        "list": _cmd_list,
        "status": _cmd_status,
        "info": _cmd_info,
        "plan": _cmd_plan,
        "download": _cmd_download,
        "repair": _cmd_repair,
        "verify": _cmd_verify,
        "import": _cmd_import,
    }
    try:
        mgr = Manager(args.models_dir)
        return dispatch[args.command](mgr, args)
    except CliError as exc:
        if getattr(args, "json", False):
            _print_json({"error": str(exc), "exit_code": EXIT_USAGE})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except manifest_mod.ManifestError as exc:
        if getattr(args, "json", False):
            _print_json({"error": str(exc), "exit_code": EXIT_ERROR})
        else:
            print(f"error de manifiesto: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except download_mod.InsufficientSpaceError as exc:
        if getattr(args, "json", False):
            _print_json({"error": str(exc), "exit_code": EXIT_ERROR})
        else:
            print(f"error de descarga: {exc}", file=sys.stderr)
            print("  Liberá espacio en el destino (o apuntá --models-dir a otro "
                  "disco) y volvé a ejecutar el comando.", file=sys.stderr)
        return EXIT_ERROR
    except download_mod.DownloadError as exc:
        if getattr(args, "json", False):
            _print_json({"error": str(exc), "exit_code": EXIT_ERROR})
        else:
            print(f"error de descarga: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        if getattr(args, "json", False):
            _print_json({"error": "interrumpido", "exit_code": EXIT_ERROR})
        else:
            print("interrumpido (la descarga parcial se conserva para reanudar)",
                  file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
