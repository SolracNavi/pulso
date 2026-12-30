"""Proyectos musicales persistentes.

Un proyecto guarda: nombre, fecha, archivo original, capas generadas (cada una
con su rol/prompt/parámetros), y metadatos. Permite crear/abrir/renombrar/
duplicar/eliminar, marcar favoritos y exportar. Nunca sobrescribe generaciones
anteriores: cada capa nueva se guarda como archivo independiente.

toda operación que construye una ruta de almacenamiento a
partir de un identificador de proyecto pasa por ``ProjectStore._dir``, que
valida el formato del id y garantiza que la ruta efectiva quede confinada al
directorio autorizado (sin recorrido de directorio ni enlaces simbólicos).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import soundfile as sf

from inference.engine import SAMPLE_RATE
from server.lockfile import file_lock

# Formato legítimo de identificador de proyecto: 8 hex en minúscula
# (generado por `uuid.uuid4().hex[:8]`; verificado contra el código existente).
_PROJECT_ID_RE = re.compile(r'[0-9a-f]{8}')


class ProjectStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Archivos de bloqueo (uno por proyecto + uno para la creación de ids).
        # Viven fuera del directorio del proyecto, de modo que eliminar un
        # proyecto no retira el candado de otros procesos.
        self._locks = self.root / '.locks'

    def _project_lock_path(self, pid: str) -> Path:
        return self._locks / pid

    @property
    def _store_lock_path(self) -> Path:
        return self._locks / '__store__'

    # ---------------------------------------------------------- resolución segura
    def _dir(self, pid: str | None) -> Path | None:
        """Directorio autorizado para ``pid``, o ``None`` si es inválido.

        Condiciones (centralizadas aquí para evitar implementaciones
        inconsistentes):

        1. ``pid`` respeta estrictamente ``[0-9a-f]{8}`` (sin separadores).
        2. La ruta resuelta es hija directa del almacén (contención).
        3. El directorio del proyecto no es un enlace simbólico.
        """
        if not isinstance(pid, str) or not _PROJECT_ID_RE.fullmatch(pid):
            return None
        try:
            root_resolved = self.root.resolve()
        except (OSError, RuntimeError):
            return None
        candidate = self.root / pid
        # Rechazar enlaces simbólicos del proyecto (pueden redirigir a otro lugar,
        # incluido otro proyecto del almacén).
        if candidate.is_symlink():
            return None
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError):
            return None
        if resolved.parent != root_resolved:
            return None
        return candidate

    def valid_id(self, pid: str | None) -> bool:
        """True si ``pid`` es un identificador legítimo y contenido en el almacén."""
        return self._dir(pid) is not None

    def _load(self, pid: str) -> dict | None:
        d = self._dir(pid)
        if d is None:
            return None
        p = d / 'project.json'
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def _save(self, pid: str, meta: dict) -> None:
        d = self._dir(pid)
        if d is None:
            return
        d.mkdir(parents=True, exist_ok=True)
        self._atomic_write(d / 'project.json',
                           json.dumps(meta, indent=2, ensure_ascii=False))

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        """Escritura atómica de ``project.json`` (sin dejar nunca un archivo parcial).

        Escribe en un temporal oculto del mismo directorio y sustituye con
        ``os.replace``. Un lector concurrente ve siempre el archivo anterior o el
        nuevo completos. Ante un fallo en la escritura o en el reemplazo, la
        última versión válida permanece intacta (el temporal se descarta).
        """
        fd, tmp = tempfile.mkstemp(prefix='.project-', suffix='.tmp',
                                   dir=str(path.parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            try:
                Path(tmp).unlink(missing_ok=True)
            except OSError:
                pass

    def _new_id(self) -> str:
        """Genera un identificador de proyecto nuevo y sin colisión."""
        for _ in range(128):
            candidate = uuid.uuid4().hex[:8]
            if not (self.root / candidate).exists():
                return candidate
        raise RuntimeError('no se pudo generar un identificador de proyecto único')

    # ------------------------------------------------------------------ API
    def create(self, name: str) -> dict:
        # Bloqueo global de creación: evita que dos procesos/hilos generen el
        # mismo id y se pisen entre sí.
        with file_lock(self._store_lock_path):
            pid = self._new_id()
            meta = {
                'id': pid, 'name': name,
                'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                'favorite': False, 'layers': [],
            }
            self._save(pid, meta)
            return meta

    def list(self) -> list[dict]:
        out = []
        try:
            entries = sorted(self.root.iterdir())
        except OSError:
            return out
        for d in entries:
            if d.is_dir():
                meta = self._load(d.name)
                if meta:
                    files = [p.name for p in d.iterdir() if p.suffix == '.wav']
                    meta['_files'] = files
                    out.append(meta)
        return out

    def get(self, pid: str) -> dict | None:
        return self._load(pid)

    def rename(self, pid: str, name: str) -> dict | None:
        if not self.valid_id(pid):
            return None
        with file_lock(self._project_lock_path(pid)):
            meta = self._load(pid)
            if meta is None:
                return None
            meta['name'] = name
            self._save(pid, meta)
            return meta

    def duplicate(self, pid: str) -> dict | None:
        """Duplica un proyecto copiando únicamente archivos regulares.

        Política de integridad:

        - No sigue enlaces simbólicos internos ni los copia: evita copiar
          archivos ajenos al proyecto y evita crear referencias que podrían
          modificar archivos externos a través del duplicado.
        - No copia subdirectorios (solo archivos regulares de primer nivel).
        - Construye la copia con garantía de todo o nada ante errores: ante
          cualquier excepción elimina el directorio parcial y relanza la
          excepción, de modo que no queda una copia parcial utilizable (no es
          atómica frente a una caída del proceso).
        """
        if not self.valid_id(pid):
            return None
        with file_lock(self._project_lock_path(pid)):
            meta = self._load(pid)
            if meta is None:
                return None
            src = self._dir(pid)
            # Bloqueo global para generar el id nuevo sin colisión.
            with file_lock(self._store_lock_path):
                new_id = self._new_id()
            dst = self._dir(new_id)
            dst.mkdir(parents=True, exist_ok=False)
            copied: set[str] = set()
            try:
                for p in src.iterdir():
                    if p.name == 'project.json' or p.name.startswith('.'):
                        continue
                    # Solo archivos regulares: ignorar enlaces simbólicos y
                    # subdirectorios (no seguir referencias ajenas al proyecto).
                    if p.is_symlink() or not p.is_file():
                        continue
                    shutil.copy2(p, dst / p.name)
                    copied.add(p.name)
                new_meta = dict(meta)
                new_meta['id'] = new_id
                new_meta['name'] = (meta.get('name') or 'proyecto') + ' (copia)'
                new_meta['created'] = time.strftime('%Y-%m-%d %H:%M:%S')
                new_meta['favorite'] = False
                # Podar referencias a archivos que no se copiaron (p. ej. enlaces).
                new_meta['layers'] = [l for l in meta.get('layers', [])
                                      if l.get('file') in copied]
                if 'original' in new_meta and 'original.wav' not in copied:
                    new_meta.pop('original', None)
                self._save(new_id, new_meta)
                return self._load(new_id)
            except BaseException:
                shutil.rmtree(dst, ignore_errors=True)
                raise

    def delete(self, pid: str) -> bool:
        if not self.valid_id(pid):
            return False
        with file_lock(self._project_lock_path(pid)):
            d = self._dir(pid)
            if d is None:
                return False
            if d.is_dir():
                shutil.rmtree(d)
                return True
            return False

    def favorite(self, pid: str, value: bool) -> dict | None:
        if not self.valid_id(pid):
            return None
        with file_lock(self._project_lock_path(pid)):
            meta = self._load(pid)
            if meta is None:
                return None
            meta['favorite'] = value
            self._save(pid, meta)
            return meta

    def original_path(self, pid: str) -> Path | None:
        """Ruta autorizada al audio original de un proyecto, o ``None``."""
        d = self._dir(pid)
        return d / 'original.wav' if d is not None else None

    def file_path(self, pid: str, filename: str) -> Path | None:
        """Ruta autorizada a un archivo dentro del proyecto, o ``None``.

        ``filename`` debe ser un nombre simple (sin separadores ni ``..``) y, tras
        resolver enlaces, permanecer dentro del directorio del proyecto.
        """
        d = self._dir(pid)
        if d is None:
            return None
        if (not isinstance(filename, str) or not filename
                or '/' in filename or '\\' in filename
                or filename in ('.', '..')):
            return None
        try:
            p = (d / filename).resolve()
            base = d.resolve()
        except (OSError, RuntimeError):
            return None
        if p.parent != base:
            return None
        return p

    def add_original(self, pid: str, audio, sr: int, metadata: dict | None = None) -> dict | None:
        if not self.valid_id(pid):
            return None
        with file_lock(self._project_lock_path(pid)):
            meta = self._load(pid)
            if meta is None:
                return None
            d = self._dir(pid)
            sf.write(str(d / 'original.wav'), audio, sr)
            meta['original'] = dict(metadata or {}, duration_sec=round(audio.shape[0] / sr, 2))
            self._save(pid, meta)
            return meta

    def add_layer(self, pid: str, audio, role: str, prompt: str, seed: int,
                  params: dict | None = None) -> dict | None:
        """Añade una capa generada (archivo independiente, sin sobrescribir)."""
        if not self.valid_id(pid):
            return None
        with file_lock(self._project_lock_path(pid)):
            meta = self._load(pid)
            if meta is None:
                return None
            d = self._dir(pid)
            # El rol proviene del usuario: se neutraliza para el nombre de archivo
            # (sin separadores ni `..`), conservando el valor original en metadatos.
            safe_role = self._safe_component(role)
            layer_id = f'{safe_role}_{len(meta["layers"]) + 1:02d}'
            fname = f'layer_{layer_id}.wav'
            sf.write(str(d / fname), audio, SAMPLE_RATE)
            meta['layers'].append({
                'id': layer_id, 'file': fname, 'role': role, 'prompt': prompt,
                'seed': seed, 'params': params or {},
            })
            self._save(pid, meta)
            return meta

    @staticmethod
    def _safe_component(value: str, default: str = 'rol') -> str:
        """Neutraliza un componente de nombre de archivo (sin separadores ni `..`)."""
        s = re.sub(r'[^a-zA-Z0-9_+-]', '_', str(value))
        return s or default
