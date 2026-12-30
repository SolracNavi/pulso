# Tempo de referencia y pre-roll musical

Este documento describe la configuración musical del **comienzo** del
acompañamiento offline: el tempo de referencia (automático, manual o libre), el
Tap Tempo y el pre-roll expresado en **pulsos**.

## 1. Principio fundamental

> La interpretación original del músico debe permanecer intacta. El
> acompañamiento debe adaptarse a ella.

- **No** se cuantiza, estira, comprime ni modifica temporalmente la guitarra.
- **No** se impone una grilla rígida durante toda la interpretación.
- El BPM (detectado o introducido) es una **referencia** que sirve únicamente
  para dimensionar el pre-roll: cuánto material previo del comienzo se entrega al
  motor como contexto de calentamiento. Nada más.

## 2. Distinción fundamental (tempo de preparación vs. tempo que sigue el modelo)

Hay **dos** nociones de tempo que no deben confundirse:

| Noción | Quién la define | Para qué se usa |
| :-- | :-- | :-- |
| **Tempo de referencia** (pre-roll) | El análisis disponible o el BPM manual del usuario | Dimensionar la duración del pre-roll (`segundos = pulsos × 60 / BPM`) |
| **Tempo que efectivamente sigue el modelo** | El modelo MRT3, a partir del audio real de entrada | Ningún control externo lo modifica: el modelo sigue el pulso, los ataques y el ritmo del audio |

**MRT3 no recibe un tempo como entrada.** No existe un «BPM del motor» que se
pueda ajustar: el condicionamiento del modelo es el audio de referencia. Por eso
el BPM manual **no se presenta como un control interno del motor** (técnicamente
no lo es): se presenta como una referencia para preparar el comienzo. El modelo
sigue adaptándose al audio real en todo momento, sin grilla rígida.

## 3. Modalidades de tempo

Configuración centralizada en `audio/tempo.py` (única fuente de verdad).

### A. Automático (`auto`)

- Usa el análisis disponible (`audio.analysis.detect_tempo`).
- Informa el BPM estimado y el estado cuando hay una medida válida
  (`status == 'detected'` con BPM finito).
- Ante una estimación dudosa (`uncertain`, `silence`, `insufficient`,
  `no_pulse`, `error`), **no impone** un tempo arbitrario: el pre-roll en pulsos
  se desactiva y se muestra una advertencia comprensible.
- Permite siempre corrección manual (cambiando a modo manual o con Tap Tempo).

### B. Manual (`manual`)

- BPM introducido por el usuario.
- Validación de valores **finitos** y dentro del **rango musical documentado
  30–300 BPM**. Se rechazan `NaN`, infinitos,
  cero, negativos y valores fuera de rango.
- **No** modifica el audio original: solo dimensiona el pre-roll.
- El BPM manual **prevalece** sobre cualquier estimación.

### C. Libre (`libre`)

- Sin imposición de BPM.
- Sin pre-roll dependiente de una estimación dudosa.
- Mantiene la libertad temporal del intérprete (el modelo sigue el audio real).

## 4. Tap Tempo (interfaz web)

- Botón grande (`#btnTap`, objetivo táctil ≥ 88 px) para marcar pulsos.
- Compatible con ratón y pantalla táctil: se usa el evento unificado
  `pointerdown` (no `touchstart`+`mousedown`, evitando eventos duplicados).
- Atajo de teclado: tecla **T** cuando el control está activo (fuera de campos
  de texto); espacio/Enter/T sobre el botón enfocado. Se ignora la repetición
  de teclado (`event.repeat`).
- Reloj **monotónico de alta resolución** (`performance.now()`).
- Cálculo robusto: **mediana** de los intervalos entre pulsos (ventana acotada a
  los últimos 10 pulsos). La mediana es insensible a un intervalo aislado.
- Rechazo de intervalos accidentales: se descarta una pulsación a menos de
  **200 ms** de la anterior (equivalente a > 300 BPM; doble pulsación).
- Reinicio tras pausa prolongada: más de **3 s** sin pulsar descarta la
  secuencia anterior.
- Indicación del BPM calculado y **posibilidad de editar** el resultado (el
  valor se vuelca en el campo manual, editable).
- Reinicio explícito (botón «Reiniciar»).

## 5. Pre-roll musical

Opciones ofrecidas:

- Desactivado (`0`).
- 4 pulsos.
- 8 pulsos.
- 16 pulsos.
- Automático (`auto`).

**Candidato predeterminado**: 8 pulsos cuando existe una referencia temporal
fiable (preferencia observada en una escucha exploratoria, sin valor estadístico).
Con `auto`, la resolución es:

| Referencia | `auto` resuelve a |
| :-- | :-- |
| Fiable (manual o detectado) | 8 pulsos |
| No fiable / libre | 0 pulsos (desactivado, con advertencia) |

### 5.1 Duración teórica

```
segundos = cantidad_de_pulsos × 60 / BPM
```

### 5.2 Redondeo a muestras y tramas del motor

El motor trabaja por tramas de 40 ms (1920 muestras a 48 kHz). El pre-roll debe
terminar en un **borde de trama** (múltiplo de 1920 muestras):

```
tramas   = round_half_up(segundos × 25)     # media hacia arriba
muestras = tramas × 1920
```

- La duración efectiva se reconstruye como `tramas / 25` y es **exactamente
  consistente** con `inference.engine._frames_for_seconds` (que recupera el
  mismo número de tramas gracias a su epsilon de coma flotante).
- El pre-roll es el recorte de los **primeros `tramas × 1920` muestras** del
  audio de referencia, **sin cuantizar ni estirar**.
- Si el audio es **más corto que el pre-roll**, se recorta al material
  disponible (no hay error ni silencio espurio añadido).

Ejemplos: 8 pulsos a 120 BPM = 4 s = 100 tramas; 8 a 60 BPM = 8 s = 200 tramas;
4 a 96 BPM = 2,5 s = 62,5 → **63 tramas** (media hacia arriba).

### 5.3 Garantías

- El pre-roll **nunca aparece** en el archivo final: su salida se descarta
  salvo las últimas 7 tramas, que rellenan el comienzo compensado
  (`inference/alignment.py`).
- La **duración final conserva la del audio de referencia** (la compensación
  conserva la duración exacta del audio de referencia).
- La **compensación de 280 ms se aplica exactamente una vez** (solo en
  `MRT3Engine.generate` y la demo; nunca en el transporte en vivo).
- No se agregan **silencios espurios** (solo el relleno mínimo de la
  compensación cuando el pre-roll no cubre 7 tramas).
- No se desplaza el **comienzo de la interpretación**.
- Las **exportaciones no vuelven a compensarse** (`server/export.convert` no
  aplica alineación).

## 6. Compases y unidad de pulso (arquitectura preparada, no implementada)

- El BPM y la **unidad de pulso** se distinguen conceptualmente. Hoy el pre-roll
  se mide en pulsos simples (`BEAT_UNIT_DEFAULT = 'beat'`).
- Se contempla que **6/8 puede estar marcado en negras con puntillo**: 8 pulsos
  no equivalen siempre a 2 compases.
- **No se implementa todavía** detección automática avanzada de compás ni un
  motor de seguimiento adaptativo.

## 7. API y persistencia

- **Web** (`/api/generate`, `/api/generate_versions`,
  `/api/projects/{pid}/layers`): aceptan `tempo_mode` (`auto|manual|libre`),
  `bpm` (manual) y `pre_roll_beats` (`0|4|8|16|auto`). Los valores inválidos
  responden **400** sin tocar el motor.
- **API v1** (`/api/v1/generations`): conserva `pre_roll_sec` (contrato
  histórico, segundos) y además acepta los parámetros musicales nuevos, de
  forma opt-in (no cambia el comportamiento por defecto de clientes antiguos).
- **Validación centralizada** en `audio.tempo.validate_tempo_request` y
  `validate_bpm`; los endpoints no duplican rangos.
- **Metadatos**: cada generación registra los parámetros **solicitados** y
  **efectivos** bajo `tempo` (modo, BPM solicitado, BPM de referencia, origen,
  fiabilidad, advertencia) y `pre_roll` (pulsos solicitados/efectivos, segundos
  teóricos/efectivos, tramas y muestras). Se conserva `alignment`.
- **Compatibilidad**: no se migran proyectos reales, no se modifican grabaciones
  existentes, no se re-compensan archivos compensados.

## 8. Clasificación de evidencia

- **VERIFICADO MEDIANTE SIMULACIÓN**: resolución de tempo/pre-roll, redondeo,
  validación, recorte y conservación del original (motor simulado).
- **VERIFICADO POR INSPECCIÓN**: la compensación de 280 ms se aplica una sola vez
  y el transporte en vivo no se compensa.
- **VERIFICADO EXPERIMENTALMENTE (navegador)**: Tap Tempo y sección musical en
  Chromium headless y móvil emulada.
- **PENDIENTE DE GPU REAL**: comportamiento musical del pre-roll en pulsos con
  grabaciones reales.
- **PENDIENTE DE EVALUACIÓN MUSICAL**: preferencia perceptiva del pre-roll de 8
  pulsos (la evidencia disponible es exploratoria).
