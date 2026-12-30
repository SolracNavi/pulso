# Manual breve para músicos

Pulso genera un acompañamiento (bajo, batería y otros instrumentos) para lo que
tocás, corriendo localmente en tu computadora.

Hay dos formas de usarlo. **A partir de una grabación** es la verificada y la mejor
para empezar. **En vivo** es experimental y todavía no se validó con un instrumento
físico.

## Qué necesitás

- Una computadora con una GPU NVIDIA compatible corriendo Pulso (ver el
  [README](../README.es.md#requisitos)).
- Una grabación WAV de tu instrumento. Para sesiones en vivo, una interfaz de audio y
  el cliente de audio.
- Un navegador (teléfono o PC) para controlar la sesión.

## Cómo empezar

1. **Encender el servidor**: ejecutar `magenta-server`.
2. **Abrir la web** en `http://<servidor>:7860` (te pedirá un token).
3. **Cargar el modelo** (botón "Cargar modelo (GPU)") — tarda ~1 minuto.
4. **Elegir el estilo** (prompt) y el **rol** (bass, drums, other, …), o un
   **perfil** (Acompañante discreto, Músico de sesión, Banda, …).
5. **Desde una grabación**: en la pestaña "Estudio", sección "Prueba offline", elegí tu
   WAV y tocá "Generar".
6. **En vivo (experimental)**: ejecutá `magenta-client --server <servidor>` en la
   computadora con la interfaz de audio e iniciá la sesión ("Iniciar").

## Controles simples

- **Fidelidad al instrumento**: cuánto sigue tu armonía (efecto limitado por el
  modelo).
- **Libertad creativa**: cuánto improvisa (más = más variado, menos = más fiel).
- **Densidad instrumental**: cuánto toca el acompañamiento.

## Para tocar mejor

- **Empezá con un tempo claro**: el modelo sigue mejor un pulso estable.
- **Dejá espacio**: el perfil "Acompañante discreto" toca menos, pero el modelo puede
  seguir tocando durante tus silencios.
- **El tempo es una referencia**: el BPM manual y el Tap Tempo calculan la preparación
  previa a tu toma. No mantienen el acompañamiento en ese tempo después.
- **Si el inicio suena raro**: es el "calentamiento" del modelo (~3 segundos);
  usá pre-roll o tocá un par de compases antes de empezar la toma.
- **Para comparar versiones**: usá "3 versiones" (genera varias con semillas
  distintas) y elegí la que más te guste.

## Grabar

- En la web, sección **Proyectos**: creá un proyecto, subí tu instrumento
  ("+original") y generá capas ("+capa") por rol.
- Descargá el resultado en WAV/FLAC (sección "Exportar").

## Si algo no funciona

- **"VRAM insuficiente"**: la GPU está ocupada por otro proceso; esperá o cerrá
  lo que usa la GPU.
- **"model_not_loaded"**: cargá el modelo primero.
- **Latencia alta o cortes**: es la red entre tu instrumento y el servidor; usá
  una conexión directa por cable y evitá WiFi congestionado.

> Los perfiles de latencia (Baja latencia / Equilibrado / Máxima estabilidad)
> ajustan cuánto audio se amortigua: menos latencia = más sensible a cortes;
> más estabilidad = un poco más de retardo.
