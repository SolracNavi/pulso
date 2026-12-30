"""Lectura y validación del manifiesto de modelos (``configs/models-manifest.toml``).

Solo usa la biblioteca estándar. El manifiesto es la **fuente única de verdad**
de fuentes, revisiones, tamaños, hashes y licencias; el gestor y el servidor
nunca asumen nombres, tamaños ni ubicaciones.

La ruta se puede sobrescribir con ``MAGENTA_MODELS_MANIFEST`` para aislar las
pruebas con manifiestos sintéticos.
"""
from __future__ import annotations

import dataclasses
import os
import re
import tomllib
from pathlib import Path

from . import paths

# Valor por defecto del manifiesto.
DEFAULT_MANIFEST = paths.ROOT / "configs" / "models-manifest.toml"

# Revisiones móviles prohibidas para instalaciones reproducibles.
_MUTABLE_REVISIONS = frozenset({"main", "master", "latest", "head", "develop", "dev", "tip"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """El manifiesto es inválido, incompleto o no reproducible."""


@dataclasses.dataclass(frozen=True)
class Model:
    id: str
    name: str
    description: str
    provider: str
    repository: str
    revision: str
    revision_commit: str
    engine_compat: str
    license: str
    license_url: str
    license_note: str
    auth: str
    auth_note: str
    license_requires_acceptance: bool


@dataclasses.dataclass(frozen=True)
class Resource:
    id: str
    model: str
    description: str
    path: str
    filename: str
    size_bytes: int
    sha256: str
    hash_source: str
    format: str
    role: str  # "required" | "auxiliary"
    depends_on: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Manifest:
    schema_version: int
    models: dict[str, Model]
    resources: tuple[Resource, ...]

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(self.models.keys())

    def model(self, model_id: str) -> Model:
        try:
            return self.models[model_id]
        except KeyError as exc:
            raise ManifestError(f"modelo desconocido: {model_id!r}") from exc

    def resources_for(self, model_id: str) -> tuple[Resource, ...]:
        self.model(model_id)
        return tuple(r for r in self.resources if r.model == model_id)

    def resource(self, resource_id: str) -> Resource:
        for r in self.resources:
            if r.id == resource_id:
                return r
        raise ManifestError(f"recurso desconocido: {resource_id!r}")

    def required_resources(self, model_id: str) -> tuple[Resource, ...]:
        return tuple(
            r for r in self.resources_for(model_id) if r.role == "required"
        )

    # Resolución de rutas -------------------------------------------------
    def resource_path(self, resource: Resource, models_dir: Path | None = None) -> Path:
        """Ruta absoluta local del recurso dentro de ``models_dir``."""
        return paths.magenta_home(models_dir) / resource.path

    def resolve_url(self, resource: Resource) -> str:
        """URL oficial inmutable de descarga del recurso (Hugging Face)."""
        model = self.model(resource.model)
        base = model.repository.rstrip("/")
        return f"{base}/resolve/{model.revision}/{resource.path}"


def manifest_path() -> Path:
    value = os.environ.get("MAGENTA_MODELS_MANIFEST")
    if value:
        return Path(value).expanduser()
    return DEFAULT_MANIFEST


def load_manifest(path: str | Path | None = None) -> Manifest:
    """Carga y valida el manifiesto. Lanza ``ManifestError`` si es inválido."""
    raw = _read_toml(path)
    data = raw.get("manifest", {})
    schema = data.get("schema_version")
    if schema != 1:
        raise ManifestError(
            f"schema_version inválido o ausente: {schema!r} (se espera 1)"
        )

    models: dict[str, Model] = {}
    for entry in raw.get("models", []):
        model = _parse_model(entry)
        if model.id in models:
            raise ManifestError(f"modelo duplicado: {model.id!r}")
        models[model.id] = model

    if not models:
        raise ManifestError("el manifiesto no define ningún modelo")

    resources: list[Resource] = []
    seen: set[str] = set()
    for entry in raw.get("resources", []):
        resource = _parse_resource(entry)
        if resource.id in seen:
            raise ManifestError(f"recurso duplicado: {resource.id!r}")
        seen.add(resource.id)
        if resource.model not in models:
            raise ManifestError(
                f"recurso {resource.id!r} referencia un modelo inexistente: "
                f"{resource.model!r}"
            )
        resources.append(resource)

    if not resources:
        raise ManifestError("el manifiesto no define ningún recurso")

    # Validar dependencias entre recursos.
    for resource in resources:
        for dep in resource.depends_on:
            if dep not in seen:
                raise ManifestError(
                    f"recurso {resource.id!r} depende de un recurso inexistente: "
                    f"{dep!r}"
                )

    return Manifest(schema_version=1, models=models, resources=tuple(resources))


def _read_toml(path: str | Path | None) -> dict:
    p = Path(path).expanduser() if path else manifest_path()
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"no se pudo leer el manifiesto {p}: {exc}") from exc
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError(f"manifiesto TOML inválido ({p}): {exc}") from exc


def _require_str(entry: dict, key: str, context: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{context}: falta el campo obligatorio {key!r}")
    return value.strip()


def _parse_model(entry: dict) -> Model:
    ctx = "modelo"
    model_id = _require_str(entry, "id", ctx)
    revision = _require_str(entry, "revision", f"modelo {model_id!r}")
    if revision.lower() in _MUTABLE_REVISIONS:
        raise ManifestError(
            f"modelo {model_id!r}: revisión móvil no permitida {revision!r}; "
            f"usar una etiqueta o commit inmutable"
        )
    commit = _require_str(entry, "revision_commit", f"modelo {model_id!r}")
    if not re.fullmatch(r"[0-9a-f]{7,64}", commit):
        raise ManifestError(
            f"modelo {model_id!r}: revision_commit {commit!r} no parece un "
            f"hash de commit válido"
        )
    license_name = _require_str(entry, "license", f"modelo {model_id!r}")
    license_url = _require_str(entry, "license_url", f"modelo {model_id!r}")
    requires = bool(entry.get("license_requires_acceptance", False))
    return Model(
        id=model_id,
        name=_require_str(entry, "name", f"modelo {model_id!r}"),
        description=entry.get("description", ""),
        provider=_require_str(entry, "provider", f"modelo {model_id!r}"),
        repository=_require_str(entry, "repository", f"modelo {model_id!r}"),
        revision=revision,
        revision_commit=commit,
        engine_compat=entry.get("engine_compat", ""),
        license=license_name,
        license_url=license_url,
        license_note=entry.get("license_note", ""),
        auth=entry.get("auth", "public"),
        auth_note=entry.get("auth_note", ""),
        license_requires_acceptance=requires,
    )


def _parse_resource(entry: dict) -> Resource:
    resource_id = _require_str(entry, "id", "recurso")
    ctx = f"recurso {resource_id!r}"
    sha256 = _require_str(entry, "sha256", ctx)
    if not _SHA256_RE.match(sha256):
        raise ManifestError(f"{ctx}: sha256 inválido {sha256!r} (64 hex esperado)")
    size = entry.get("size_bytes")
    if not isinstance(size, int) or size <= 0:
        raise ManifestError(f"{ctx}: size_bytes inválido {size!r}")
    fmt = _require_str(entry, "format", ctx)
    role = _require_str(entry, "role", ctx)
    if role not in {"required", "auxiliary"}:
        raise ManifestError(f"{ctx}: role inválido {role!r}")
    deps = entry.get("depends_on", [])
    if not isinstance(deps, list):
        raise ManifestError(f"{ctx}: depends_on debe ser una lista")
    return Resource(
        id=resource_id,
        model=_require_str(entry, "model", ctx),
        description=entry.get("description", ""),
        path=_require_str(entry, "path", ctx),
        filename=entry.get("filename", "") or Path(_require_str(entry, "path", ctx)).name,
        size_bytes=size,
        sha256=sha256,
        hash_source=entry.get("hash_source", ""),
        format=fmt,
        role=role,
        depends_on=tuple(deps),
    )
