# Migración de datos heredados

> Herramienta explícita para migrar la biblioteca heredada (`recordings/` del
> repositorio) al almacenamiento XDG. Es **voluntaria**, conservadora, verificable,
> idempotente y resistente a interrupciones. **No** migra modelos ni credenciales.

## Por qué migrar

En versiones de desarrollo anteriores, las grabaciones/proyectos/versiones vivían por defecto en
`<repositorio>/recordings/`. Al independizar la aplicación del código, esa
biblioteca heredada debe llevarse a `$XDG_DATA_HOME/magenta-linux/recordings/`
(o `MAGENTA_RECORDINGS_DIR`) para que la aplicación la vea.

## Comandos

```bash
./install.sh --migration-status          # estado y plan (sin cambios)
./install.sh --migrate-data --dry-run    # plan detallado (sin cambios)
./install.sh --migrate-data              # migración efectiva (copia verificada)
```

## Antes de migrar

- **Detené el servidor** (`magenta-stop` para la sesión musical y `Ctrl-C` sobre
  `magenta-server`). Migrar con el servidor en marcha puede producir una
  grabación activa durante la copia y la migración terminaría con error visible
  (el origen cambió); no hay pérdida de datos, pero conviene evitarlo.
- **Conservá una copia de seguridad independiente** de `recordings/` antes de la
  primera migración. La migración conserva el origen intacto, pero una copia de
  seguridad adicional es una práctica prudente ante cualquier operación sobre la
  biblioteca.
- **El origen permanece intacto**: la migración solo copia; nunca elimina el
  origen automáticamente.
- **El destino debe admitir enlaces duros**: la publicación de cada archivo usa
  `os.link` (publicación atómica sin sobrescritura). En sistemas de archivos que
  no soportan enlaces duros (exFAT, vfat, algunos de red) la migración fallará
  con un error visible; usá un destino en un sistema de archivos compatible
  (ext4, btrfs, xfs, tmpfs, …).

## Principios

- **El origen se conserva intacto**: solo se copia; nunca se elimina
  automáticamente ni se usan hardlinks para simular dos copias independientes.
- **Sin sobrescritura**: un archivo con el mismo nombre y distinto contenido en el
  destino se marca como **conflicto** y no se sobrescribe. La publicación es
  atómica y **sin sobrescritura accidental** (`os.link`): si el destino fue creado
  o modificado por otro proceso durante la migración, se detiene con error y se
  conserva.
- **Coherencia**: al terminar se **revalida el inventario completo del origen**
  (SHA-256). Si el origen cambió durante la copia (grabación activa, edición,
  archivos nuevos o eliminados), no se declara éxito.
- **Preparación temporal + verificación**: cada archivo se copia a un temporal
  (`.migrating`) y se verifica su SHA-256 contra el plan antes de publicarse con
  `os.link`. Los temporales propios se limpian al fallar; no se borran archivos
  ajenos por extensión.
- **Idempotente**: los archivos ya migrados (mismo tamaño + SHA-256) se omiten.
- **Reanudable**: repetir el comando retoma lo pendiente.
- **No automática**: no se inicia al arrancar, instalar, actualizar ni importar.
- **Errores visibles**: todo fallo produce un código de salida no exitoso y un
  mensaje claro (no se silencia `stderr`). El plan se transmite por **archivo**
  temporal (nunca por argumentos), por lo que admite bibliotecas de 10 000 o más
  archivos.
- **Rutas anidadas rechazadas**: origen = destino, destino dentro del origen u
  origen dentro del destino (incluidas las equivalencias por enlaces simbólicos)
  se rechazan antes de copiar, para evitar recursión.
- **Enlaces simbólicos del origen**: se **excluyen con diagnóstico** (no se siguen
  hacia recursos externos).

## Qué hace

1. Inventaría `recordings/` (ruta relativa, tamaño, SHA-256) y comprueba rutas
   anidadas/equivantes.
2. Determina origen (`<repositorio>/recordings`) y destino (XDG o
   `MAGENTA_RECORDINGS_DIR`).
3. Detecta conflictos (mismo nombre, distinto contenido, enlaces simbólicos en el
   origen o en el destino).
4. Calcula espacio necesario y disponible sobre el primer ancestro existente del
   destino (funciona aunque el árbol XDG aún no exista).
5. Copia verificando (temporal + SHA-256 + publicación sin sobrescritura);
   informa copiados/omitidos/conflictos.
6. Revalida el inventario del origen al terminar (sin éxito si cambió).
7. Conserva el origen y da instrucciones de recuperación.

## Limitaciones

- **Modelos**: no se copian (~10 GiB); se reutilizan con
  `./scripts/models.sh import mrt3_base <ruta>` o por `MAGENTA_MODELS_DIR`.
- **Credenciales**: quedan fuera de la migración (ya viven en XDG y no deben leerse ni copiarse).

## Recuperación

El origen no se elimina. Si algo falla, repetí `--migrate-data`; los parciales
temporales se descartan y se retoman. Para volver atrás, no hay nada que
deshacer (el origen sigue disponible).

- **Interrupción** (p. ej. `Ctrl-C` o corte de energía): los temporales
  `.migrating` propios quedan descartados en la siguiente ejecución; la
  reanudación retoma lo pendiente y no publica parciales.
- **Conflicto** (destino creado/modificado por otro proceso): la migración se
  detiene con error visible y no sobrescribe; resolvé el conflicto y repetí.
