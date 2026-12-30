# Pruebas de navegador

Automatización reproducible del frontend con **Chromium headless** dirigido por
**Playwright**, contra una instancia temporal y aislada del servidor (sin modelo
de inferencia). No usa credenciales ni datos reales: todo es sintético y vive en
directorios temporales.

## Requisitos (opcionales)

- Playwright para Python: `pip install playwright` (no se instala como
  dependencia del proyecto ni del servidor de producción).
- Chromium en `/usr/bin/chromium` (o fijar `CHROMIUM_PATH`).

Si Playwright no está instalado, el lanzador se omite con un aviso y no afecta a
la suite de pytest.

## Cómo ejecutar

```bash
.venv/bin/python tests/browser/run_browser_tests.py
```

El lanzador:

1. Crea un directorio temporal y siembra una biblioteca musical sintética
   (`tests/browser/seed_audio.py`: senos deterministas, 3 demostraciones en
   `demos/` y `demos_corregidas/`, cada una con `instrumento`, `acompanamiento`
   y `mezcla`).
2. Arranca el servidor real con `python -m server.app --no-gpu --host 127.0.0.1`
   en un puerto efímero, fijando las seis variables `MAGENTA_*` para aislar
   credenciales, token, grabaciones y configuración.
3. Ejecuta `tests/browser/check_frontend.py` (las comprobaciones) y escribe el
   resultado en el temporal.
4. Detiene el servidor y borra el temporal.

## Qué comprueba

| # | Comprobación |
| :-- | :--- |
| 1 | Inicio de sesión correcto |
| 2 | Rechazo de credencial inválida |
| 3 | Navegación |
| 4 | Listado de proyectos |
| 5 | **Cero solicitudes de audio al iniciar sesión** |
| 6 | **Cero bytes de audio descargados antes de una acción musical** |
| 7 | Carga de audio bajo demanda |
| 8 | Reproducción efectiva de audio sintético |
| 9 | Avance de `currentTime` |
| 10 | Pausa y reanudación |
| 11 | Desplazamiento temporal |
| 12 | Descarga efectiva de archivos |
| 13 | Integridad del archivo descargado (SHA-256) |
| 14 | Ausencia de solicitudes duplicadas innecesarias |
| 15 | Cierre de sesión |
| 16 | Liberación de recursos |
| 17 | Segundo inicio de sesión sin sondeos duplicados |
| 18 | Comportamiento ante pérdida de autenticación (401) |

También registra una tabla de métricas: peticiones HTTP totales, peticiones de
audio, bytes de audio descargados, recursos cargados antes/después de reproducir
y archivos pedidos más de una vez.

## Niveles de verificación

- **Funcionamiento del navegador**: sesión, peticiones, descargas.
- **Reproducción digital de una señal**: avance de `currentTime` y medición de
  señal (RMS y pico espectral) con un `AnalyserNode` de Web Audio sobre el audio
  sintético (seno de 440 Hz en la pista `mezcla`).
- **Salida física por una interfaz de audio**: **no comprobada** (Chromium
  headless sin dispositivo de audio). Requiere pruebas físicas del usuario.

## No cubierto

Cualquier flujo que necesite el modelo (generar, versiones, capas, demo en
vivo), navegadores móviles reales (Safari/iOS, Chrome/Android) y reproducción
audible por hardware.
