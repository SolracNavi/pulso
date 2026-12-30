#!/usr/bin/env python3
"""Comprobaciones del frontend en navegador real (Chromium headless, Playwright).

Verifica el ciclo de sesión y el audio **sin** modelo de inferencia: la
generación, las capas y el modo demo en vivo no se ejercitan. El audio es
sintético (senos sembrados en disco) y las credenciales son sintéticas.

Distingue tres niveles:
  - Funcionamiento del navegador (eventos, peticiones, sesión).
  - Reproducción digital de una señal (avance de ``currentTime`` y medición de
    señal con un ``AnalyserNode`` de Web Audio).
  - Salida física por una interfaz de audio (**no comprobada aquí**).

Uso:
    check_frontend.py <base_url> <token> <recordings_dir> <salida.json>
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import tempfile
from collections import Counter
from pathlib import Path


def _is_audio(req: dict) -> bool:
    """Audio servido por el backend (excluye blob:/data:, que son locales)."""
    url = req.get('url', '')
    if url.startswith('blob:') or url.startswith('data:'):
        return False
    ctype = (req.get('ctype') or '').lower()
    return 'audio' in ctype or url.endswith('.wav')


def run(base_url: str, token: str, recordings_dir: str, out_path: str,
        chromium_path: str = '/usr/bin/chromium') -> dict:
    from playwright.sync_api import sync_playwright

    rec = Path(recordings_dir)
    out = Path(out_path)
    R: dict = {'simulado': 'Sin modelo de inferencia. Audio = senos sinteticos. '
                           'Chromium headless (sin dispositivo de audio).'}
    reqs: list = []
    errores: list = []

    def track(page):
        page.on('response', lambda r: reqs.append({
            't': time.time(), 'url': r.url.replace(base_url, ''),
            'status': r.status,
            'len': int(r.headers.get('content-length') or 0),
            'ctype': r.headers.get('content-type', ''),
        }))
        page.on('pageerror', lambda e: errores.append('pageerror: ' + str(e)[:200]))
        page.on('console', lambda m: errores.append('console.' + m.type + ': ' + m.text[:200])
                if m.type == 'error' else None)

    def desde(t0):
        return [r for r in reqs if r['t'] >= t0]

    def audios(rs):
        return [r for r in rs if _is_audio(r)]

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium_path, headless=True,
            args=['--autoplay-policy=no-user-gesture-required', '--no-sandbox'])
        dl_dir = Path(tempfile.mkdtemp(prefix='ml-browser-dl-'))
        ctx = browser.new_context(accept_downloads=True)
        page = ctx.new_page()
        track(page)

        # 1. Pantalla de acceso al abrir sin credencial.
        page.goto(base_url + '/')
        page.wait_for_timeout(1200)
        R['1_acceso'] = {
            'overlay_visible': page.is_visible('#authOverlay'),
            'input_password': page.get_attribute('#authInput', 'type') == 'password',
        }

        # 2. Credencial inválida.
        page.fill('#authInput', 'credencial-incorrecta')
        page.click('#authForm button[type=submit]')
        page.wait_for_timeout(700)
        R['2_credencial_invalida'] = {
            'mensaje': page.inner_text('#authError'),
            'overlay_sigue': page.is_visible('#authOverlay'),
        }

        # 3. Inicio de sesión correcto y carga inicial (metadatos, sin audio).
        t0 = time.time()
        page.fill('#authInput', token)
        page.click('#authForm button[type=submit]')
        page.wait_for_timeout(4000)
        login_reqs = desde(t0)
        login_audio = audios(login_reqs)
        R['3_login'] = {
            'overlay_oculto': not page.is_visible('#authOverlay'),
            'boton_salir_visible': page.is_visible('#btnLogout'),
            'token_en_sessionStorage': page.evaluate(
                "sessionStorage.getItem('magenta_token')") == token,
            'token_en_localStorage': page.evaluate("Object.keys(localStorage)"),
            'token_en_url': any(token in r['url'] for r in reqs),
        }
        R['5_cero_audio_al_login'] = {
            'peticiones_audio': len(login_audio),
            'bytes_audio': sum(r['len'] for r in login_audio),
        }

        # 4. Navegación y listado de proyectos.
        page.click('.tabbtn[data-tab="demos"]')
        page.wait_for_timeout(600)
        R['4_navegacion_demos'] = {
            'seccion_visible': page.is_visible('#demos'),
            'filas': page.locator('#demos > div').count(),
        }
        page.click('.tabbtn[data-tab="proyectos"]')
        page.wait_for_timeout(400)
        page.fill('#projName', 'Proyecto sintético <b>x</b>')
        page.on('dialog', lambda dg: dg.accept())
        page.click('#btnProjCreate')
        page.wait_for_timeout(1000)
        R['4_proyectos'] = {
            'filas': page.locator('#projects > div').count(),
            'html_inyectado': page.locator('#projects b').count(),
        }

        # 7. Carga de audio bajo demanda (reproductor multipista).
        antes_play = len(reqs)
        page.click('.tabbtn[data-tab="estudio"]')
        page.wait_for_timeout(300)
        page.click('#btnPlayPause')
        page.wait_for_timeout(1200)
        R['7_carga_bajo_demanda'] = {
            'boton_cargando': page.inner_text('#btnPlayPause') in ('cargando…', '⏸ Pausa'),
            'peticiones_audio_tras_play': len(audios(reqs)),
        }

        def multi():
            return page.evaluate(
                "() => ['instrumento','acompanamiento','mezcla'].map(t => {"
                "  const a = playerTracks[t] && playerTracks[t].el;"
                "  return a ? {t:+a.currentTime.toFixed(2), paused:a.paused,"
                "    dur:isNaN(a.duration)?null:+a.duration.toFixed(1),"
                "    seekable:a.seekable.length?+a.seekable.end(0).toFixed(1):0} : null })")

        # 8/9. Reproducción efectiva y avance de currentTime.
        m1 = multi()
        page.wait_for_timeout(1200)
        m2 = multi()
        R['8_reproduccion'] = {
            'pistas_con_duracion': [x and x['dur'] for x in m1],
            'avanza': all(x and y and y['t'] > x['t'] and not y['paused']
                          for x, y in zip(m1, m2)),
            't_inicio': [x and x['t'] for x in m1],
            't_despues': [x and x['t'] for x in m2],
        }

        # 10. Pausa y reanudación.
        page.click('#btnPlayPause')
        page.wait_for_timeout(500)
        m3 = multi()
        page.wait_for_timeout(700)
        m4 = multi()
        R['10_pausa'] = {
            'pausa_detiene': all(x and y and x['paused'] and abs(y['t'] - x['t']) < 0.01
                                 for x, y in zip(m3, m4)),
        }
        page.click('#btnPlayPause')  # reanudar (el comportamiento actual reinicia a 0)
        page.wait_for_timeout(500)
        m5 = multi()
        page.wait_for_timeout(600)
        m5b = multi()
        R['10_reanudacion'] = {
            'reproduce_de_nuevo': all(x and y and not x['paused'] and y['t'] > x['t']
                                      for x, y in zip(m5, m5b)),
        }
        page.click('#btnPlayPause')  # pausar antes de desplazar
        page.wait_for_timeout(300)

        # 11. Desplazamiento temporal.
        page.evaluate("() => { const s = document.getElementById('playerSeek');"
                      " s.value = 80; s.dispatchEvent(new Event('input')); }")
        page.wait_for_timeout(500)
        m6 = multi()
        R['11_desplazamiento'] = {
            't_tras_seek': [x['t'] for x in m6],
            'seekable_hasta': [x['seekable'] for x in m6],
        }

        # Señal medida con Web Audio (reproducción digital, no salida física).
        R['senal_web_audio'] = page.evaluate("""async () => {
            const a = playerTracks['mezcla'].el;
            if(!a || !a.src) return {ok:false, detalle:'sin pista cargada'};
            const ctx = new AudioContext();
            const src = ctx.createMediaElementSource(a);
            const an = ctx.createAnalyser(); an.fftSize = 2048;
            src.connect(an); an.connect(ctx.destination);
            a.currentTime = 1; await a.play();
            await new Promise(r => setTimeout(r, 800));
            const buf = new Float32Array(an.fftSize); an.getFloatTimeDomainData(buf);
            const f = new Float32Array(an.frequencyBinCount); an.getFloatFrequencyData(f);
            let rms = 0; for (const v of buf) rms += v*v;
            rms = Math.sqrt(rms / buf.length);
            let k = 0; for (let i = 1; i < f.length; i++) if (f[i] > f[k]) k = i;
            a.pause();
            return {ok: rms > 0.05, rms:+rms.toFixed(4),
                    pico_espectral_Hz:Math.round(k * ctx.sampleRate / an.fftSize)};
        }""")

        # 12/13. Descarga efectiva e integridad. Se usa la SEGUNDA demostración
        # para no solaparse con las pistas que ya cargó el reproductor multipista.
        page.click('.tabbtn[data-tab="demos"]')
        page.wait_for_timeout(500)
        boton_descarga = page.locator('#demos > div').nth(1).locator('button', has_text='⬇').first
        with page.expect_download(timeout=15000) as dli:
            boton_descarga.click()
        d = dli.value
        dest = dl_dir / d.suggested_filename
        d.save_as(str(dest))
        cands = {f: hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in rec.rglob('*.wav')}
        h = hashlib.sha256(dest.read_bytes()).hexdigest()
        R['12_descarga'] = {
            'nombre_sugerido': d.suggested_filename,
            'bytes': dest.stat().st_size,
        }
        R['13_integridad_descarga'] = {
            'identico_a_un_original': h in cands.values(),
            'original': next((str(f.relative_to(rec)) for f, hh in cands.items()
                              if hh == h), None),
        }

        # 14. Ausencia de solicitudes duplicadas innecesarias.
        dup = {u: n for u, n in Counter(r['url'] for r in audios(reqs)).items() if n > 1}
        R['14_sin_duplicados'] = {'archivos_pedidos_mas_de_una_vez': dup}

        # Métricas comparativas.
        R['metricas'] = {
            'peticiones_http_totales': len(reqs),
            'peticiones_audio_totales': len(audios(reqs)),
            'bytes_audio_descargados': sum(r['len'] for r in audios(reqs)),
            'recursos_antes_de_reproducir': antes_play,
            'recursos_despues_de_reproducir': len(reqs),
            'archivos_pedidos_mas_de_una_vez': dup,
        }

        # 15/16. Cierre de sesión y liberación de recursos.
        blob_antes = page.evaluate("Array.from(objectUrls)[0] || null")
        page.click('#btnLogout')
        page.wait_for_timeout(2000)
        R['15_logout'] = {
            'overlay_visible': page.is_visible('#authOverlay'),
            'sessionStorage_vacio': page.evaluate(
                "sessionStorage.getItem('magenta_token')") is None,
        }
        R['16_liberacion'] = {
            'objectUrls_vacio': page.evaluate("objectUrls.size") == 0,
            'blob_anterior_inaccesible': page.evaluate(
                "async (u) => { if(!u) return null; try { await fetch(u); return false }"
                " catch(e) { return true } }", blob_antes),
        }

        # 17. Segundo inicio de sesión sin sondeos duplicados.
        t0 = time.time()
        page.fill('#authInput', token)
        page.click('#authForm button[type=submit]')
        page.wait_for_timeout(6000)
        status_primero = len([r for r in desde(t0) if r['url'] == '/api/status'])

        # 18. Pérdida de autenticación (401) -> limpieza.
        page.route('**/api/status', lambda rt: rt.fulfill(
            status=401, body='{"detail":"credencial requerida"}',
            content_type='application/json'))
        page.wait_for_timeout(2500)
        R['18_al_perder_auth'] = {
            'overlay_visible': page.is_visible('#authOverlay'),
            'token_borrado': page.evaluate("!!sessionStorage.getItem('magenta_token')") is False,
            'listas_vacias': page.locator('#projects > div').count() == 0
                             and page.locator('#demos > div').count() == 0,
            'objectUrls_liberados': page.evaluate("objectUrls.size") == 0,
        }
        page.unroute('**/api/status')

        # 17 (continuación): reingreso tras el 401 -> sondeo no duplicado.
        t0 = time.time()
        page.fill('#authInput', token)
        page.click('#authForm button[type=submit]')
        page.wait_for_timeout(6000)
        status_segundo = len([r for r in desde(t0) if r['url'] == '/api/status'])
        R['17_sin_sondeos_duplicados'] = {
            'peticiones_status_primer_login_6s': status_primero,
            'peticiones_status_relogin_6s': status_segundo,
            'no_duplicado': status_segundo <= status_primero + 1,
        }

        R['errores_consola_pagina'] = errores[:15]
        browser.close()

    # Resumen booleano de los criterios imprescindibles.
    R['ok'] = (
        R['1_acceso']['overlay_visible'] and
        R['2_credencial_invalida']['overlay_sigue'] and
        R['3_login']['overlay_oculto'] and
        R['5_cero_audio_al_login']['peticiones_audio'] == 0 and
        R['5_cero_audio_al_login']['bytes_audio'] == 0 and
        R['7_carga_bajo_demanda']['peticiones_audio_tras_play'] > 0 and
        R['8_reproduccion']['avanza'] and
        R['10_reanudacion']['reproduce_de_nuevo'] and
        R['11_desplazamiento']['t_tras_seek'][0] > 0 and
        R['14_sin_duplicados']['archivos_pedidos_mas_de_una_vez'] == {} and
        R['12_descarga']['bytes'] > 0 and
        R['13_integridad_descarga']['identico_a_un_original'] and
        R['15_logout']['overlay_visible'] and
        R['15_logout']['sessionStorage_vacio'] and
        R['16_liberacion']['objectUrls_vacio'] and
        R['17_sin_sondeos_duplicados']['no_duplicado'] and
        R['18_al_perder_auth']['overlay_visible'] and
        R['18_al_perder_auth']['listas_vacias']
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    return R


def run_auth_ux(base_url: str, token: str, out_path: str,
                chromium_path: str = '/usr/bin/chromium') -> dict:
    """Comprobaciones de experiencia de acceso, independientes.

    - Escritorio y emulación móvil en Chromium (vista/eventos táctiles; **no** es
      un Safari/iPhone real).
    - Campo de credencial >=16px y objetivos táctiles ~44px.
    - "Recordar este dispositivo": desactivado por defecto, persiste un token de
      sesión independiente (no el token admin), auto-acceso al recargar y limpieza
      al cerrar sesión.
    """
    from playwright.sync_api import sync_playwright

    out = Path(out_path)
    R = {'simulado': 'Sin modelo de inferencia. Emulacion movil en Chromium '
                     '(no Safari/iPhone real).'}

    def _medir_login(page):
        return page.evaluate("""() => {
            const inp = document.getElementById('authInput');
            const btn = document.getElementById('authSubmit');
            const cs = getComputedStyle(inp);
            return {
                input_font_px: parseFloat(cs.fontSize),
                input_altura_px: Math.round(inp.getBoundingClientRect().height),
                boton_altura_px: Math.round(btn.getBoundingClientRect().height),
            };
        }""")

    def _recordar(page):
        resultado = {}
        resultado['desactivado_por_defecto'] = not page.is_checked('#authRemember')
        page.fill('#authInput', token)
        page.check('#authRemember')
        page.click('#authSubmit')
        page.wait_for_timeout(3000)
        resultado['login_ok'] = not page.is_visible('#authOverlay')
        resultado['localStorage_guarda_sesion'] = page.evaluate(
            "!!localStorage.getItem('magenta_device')")
        # No debe persistir el token administrativo principal.
        resultado['token_admin_no_en_localStorage'] = page.evaluate(
            f"!localStorage.getItem('magenta_device') || "
            f"!JSON.parse(localStorage.getItem('magenta_device')).token.includes({token!r})")
        # Recargar -> auto-acceso sin teclear.
        page.reload()
        page.wait_for_timeout(3000)
        resultado['auto_acceso_al_recargar'] = not page.is_visible('#authOverlay')
        # Cerrar sesión -> revoca y limpia el dispositivo recordado.
        page.click('#btnLogout')
        page.wait_for_timeout(2500)
        resultado['logout_limpia_localStorage'] = page.evaluate(
            "localStorage.getItem('magenta_device')") is None
        resultado['logout_muestra_acceso'] = page.is_visible('#authOverlay')
        return resultado

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium_path, headless=True,
            args=['--autoplay-policy=no-user-gesture-required', '--no-sandbox'])

        ctx_desk = browser.new_context(viewport={'width': 1280, 'height': 800})
        page = ctx_desk.new_page()
        page.goto(base_url + '/')
        page.wait_for_timeout(900)
        R['escritorio'] = _medir_login(page)

        ctx_movil = browser.new_context(
            viewport={'width': 390, 'height': 844}, is_mobile=True, has_touch=True)
        mpage = ctx_movil.new_page()
        mpage.goto(base_url + '/')
        mpage.wait_for_timeout(900)
        R['movil'] = _medir_login(mpage)
        R['recordar'] = _recordar(mpage)

        browser.close()

    # Criterios imprescindibles de accesibilidad del acceso.
    R['ok'] = (
        R['escritorio']['input_font_px'] >= 16 and
        R['movil']['input_font_px'] >= 16 and
        R['escritorio']['input_altura_px'] >= 40 and
        R['escritorio']['boton_altura_px'] >= 40 and
        R['recordar']['desactivado_por_defecto'] and
        R['recordar']['login_ok'] and
        R['recordar']['localStorage_guarda_sesion'] and
        R['recordar']['token_admin_no_en_localStorage'] and
        R['recordar']['auto_acceso_al_recargar'] and
        R['recordar']['logout_limpia_localStorage'] and
        R['recordar']['logout_muestra_acceso']
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    return R


def run_device_cycle(base_url: str, token: str, out_path: str,
                     chromium_path: str = '/usr/bin/chromium') -> dict:
    """Ciclo de dispositivos: vincular, recordar, revocar y reautenticar.

    Reproduce en navegador real (Chromium headless) el ciclo completo de
    autorización de un dispositivo sintético:

    1. El administrador emite un código de vinculación (por HTTP).
    2. Un dispositivo nuevo abre el enlace ``/#pair=<código>`` y queda vinculado
       con una credencial **propia** (no el token administrativo).
    3. El administrador revoca ese dispositivo.
    4. El dispositivo vinculado es expulsado (vuelve a la pantalla de acceso).
    5. El administrador vuelve a autenticarse y "recuerda" su dispositivo.
    """
    import urllib.request

    out = Path(out_path)
    R = {'simulado': 'Dispositivos y credenciales sintéticas; sin modelo ni '
                     'salida física. Emulación de navegador, no un teléfono real.'}

    def _req(method, path, body=None):
        headers = {'Authorization': 'Bearer ' + token}
        data = None
        if body is not None:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(body).encode('utf-8')
        req = urllib.request.Request(base_url + path, data=data, method=method,
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read().decode('utf-8'))

    # 1. Vincular: emitir código como administrador principal.
    pair = _req('POST', '/api/pair', {})
    code = pair['pairing_url'].split('=', 1)[1]
    before_ids = {d['id'] for d in _req('GET', '/api/session/devices')}

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium_path, headless=True, args=['--no-sandbox'])
        page = browser.new_page()

        # 2. El dispositivo abre el enlace y queda vinculado.
        page.goto(base_url + '/#pair=' + code)
        page.wait_for_timeout(3000)
        R['vincular'] = {
            'acceso_vinculado': not page.is_visible('#authOverlay'),
            'credencial_no_es_admin': page.evaluate(
                "sessionStorage.getItem('magenta_token')") != token,
        }

        # La vinculación produjo una sesión administrable y revocable.
        after_ids = {d['id'] for d in _req('GET', '/api/session/devices')}
        new_ids = sorted(after_ids - before_ids)
        R['vincular_sesion_administrable'] = {'nuevas_sesiones': len(new_ids)}
        assert len(new_ids) >= 1, 'la vinculación no produjo una sesión administrable'

        # 3. El administrador revoca el dispositivo vinculado.
        for sid in new_ids:
            _req('DELETE', f'/api/session/devices/{sid}')

        # 4. El dispositivo es expulsado en el siguiente sondeo (401 -> acceso).
        page.wait_for_timeout(5500)
        R['revocar'] = {'expulsado_a_acceso': page.is_visible('#authOverlay')}

        # 5. Volver a autenticar con el token administrativo + recordar.
        page.fill('#authInput', token)
        page.check('#authRemember')
        page.click('#authSubmit')
        page.wait_for_timeout(4500)
        R['reautenticar'] = {
            'acceso_ok': not page.is_visible('#authOverlay'),
            'recordado': page.evaluate("!!localStorage.getItem('magenta_device')"),
        }
        browser.close()

    R['ok'] = (
        R['vincular']['acceso_vinculado'] and
        R['vincular']['credencial_no_es_admin'] and
        R['vincular_sesion_administrable']['nuevas_sesiones'] >= 1 and
        R['revocar']['expulsado_a_acceso'] and
        R['reautenticar']['acceso_ok'] and
        R['reautenticar']['recordado']
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    return R


def run_device_panel(base_url: str, token: str, out_path: str,
                     chromium_path: str = '/usr/bin/chromium') -> dict:
    """Panel de dispositivos vinculados en navegador real.

    Comprueba el acceso del administrador, la apertura del panel, la generación
    de un enlace de vinculación sin el token administrativo, el canje desde un
    navegador independiente, el listado, la revocación individual y múltiple, la
    persistencia del mensaje de error, la conservación de un dispositivo
    recordado durante una interrupción temporal del servidor y la recuperación,
    y la experiencia en una pestaña adicional y en emulación móvil.
    """
    import urllib.request

    out = Path(out_path)
    R = {'simulado': 'Dispositivos y credenciales sintéticas; sin modelo ni '
                     'salida física. Emulación de navegador, no un teléfono real.'}

    def _req(method, path, body=None):
        headers = {'Authorization': 'Bearer ' + token}
        data = None
        if body is not None:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(body).encode('utf-8')
        req = urllib.request.Request(base_url + path, data=data, method=method,
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read().decode('utf-8'))

    # Estado inicial limpio: las pruebas anteriores pueden haber dejado
    # dispositivos recordados; este recorrido parte de cero.
    _req('DELETE', '/api/session/devices')

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium_path, headless=True, args=['--no-sandbox'])
        page = browser.new_page()
        page.on('dialog', lambda dg: dg.accept())

        # 1. Acceso del administrador y apertura del panel.
        page.goto(base_url + '/')
        page.wait_for_timeout(900)
        page.fill('#authInput', token)
        page.click('#authSubmit')
        page.wait_for_timeout(3500)
        R['acceso_admin'] = not page.is_visible('#authOverlay')
        R['pestana_dispositivos_visible'] = page.is_visible('#tabDevices')
        page.click('#tabDevices')
        page.wait_for_timeout(1000)
        R['panel_visible'] = page.is_visible('#devices') and page.is_visible('#btnPair')

        # 2. Generación de vinculación: enlace sin token y con aviso de loopback.
        page.click('#btnPair')
        page.wait_for_timeout(1500)
        pair_url = (page.text_content('#pairUrl') or '').strip()
        R['enlace_generado'] = bool(pair_url) and '#pair=' in pair_url
        R['enlace_sin_token_admin'] = token not in pair_url
        R['enlace_loopback'] = '127.0.0.1' in pair_url
        R['aviso_externo'] = 'MAGENTA_EXTERNAL_URL' in (page.text_content('#pairHint') or '')

        # 3. Canje desde un navegador independiente (contexto distinto).
        code = pair_url.split('=', 1)[1]
        ctx2 = browser.new_context()
        page2 = ctx2.new_page()
        page2.goto(base_url + '/#pair=' + code)
        page2.wait_for_timeout(3000)
        R['canje_independiente'] = not page2.is_visible('#authOverlay')
        R['credencial_no_es_admin'] = page2.evaluate(
            "sessionStorage.getItem('magenta_token')") != token
        ctx2.close()

        # 4. Listado del dispositivo vinculado.
        page.click('#tabDevices')
        page.wait_for_timeout(800)
        page.click('#tabDevices')
        page.wait_for_timeout(1000)
        R['dispositivo_listado'] = page.locator('#devices > div').count() >= 1

        # 5. Revocación individual desde el panel.
        page.locator('#devices button', has_text='Revocar').first.click()
        page.wait_for_timeout(1500)
        R['revocacion_individual'] = page.locator('#devices button', has_text='Revocar').count() == 0

        # 6. Revocación múltiple.
        _req('POST', '/api/session/remember', {'label': 'dispositivo A'})
        _req('POST', '/api/session/remember', {'label': 'dispositivo B'})
        page.click('#tabDevices')
        page.wait_for_timeout(1000)
        antes = page.locator('#devices button', has_text='Revocar').count()
        page.click('#btnRevokeAll')
        page.wait_for_timeout(1500)
        R['revocacion_multiple'] = antes >= 2 and page.locator('#devices button', has_text='Revocar').count() == 0

        # 7. Persistencia del mensaje de enlace inválido/vencido.
        page3 = browser.new_page()
        page3.goto(base_url + '/#pair=codigo-invalido')
        page3.wait_for_timeout(1200)
        err1 = page3.inner_text('#authError')
        page3.wait_for_timeout(2500)
        err2 = page3.inner_text('#authError')
        R['error_persistente'] = (
            'inválido' in err1.lower() and err1 == err2 and page3.is_visible('#authOverlay'))
        page3.close()

        # 8. Interrupción temporal: conservar el dispositivo recordado y recuperar.
        ctx_persist = browser.new_context()
        page4 = ctx_persist.new_page()
        page4.goto(base_url + '/')
        page4.wait_for_timeout(900)
        page4.fill('#authInput', token)
        page4.check('#authRemember')
        page4.click('#authSubmit')
        page4.wait_for_timeout(3500)
        R['recordado'] = page4.evaluate("!!localStorage.getItem('magenta_device')")
        # Interrumpir /api/status (simula servidor temporalmente inaccesible).
        page4.route('**/api/status', lambda rt: rt.abort())
        page4.reload()
        page4.wait_for_timeout(2500)
        R['interrupcion_conserva_vinculacion'] = page4.evaluate(
            "!!localStorage.getItem('magenta_device')")
        R['interrupcion_muestra_sin_conexion'] = (
            page4.is_visible('#authOverlay') and 'Sin conexión' in page4.inner_text('#authError'))
        # Recuperación: quitar la interrupción y reintentar.
        page4.unroute('**/api/status')
        page4.click('#btnRetry')
        page4.wait_for_timeout(3500)
        R['recuperacion_sin_perder_vinculacion'] = not page4.is_visible('#authOverlay')

        # 9. Pestaña adicional (mismo contexto): el dispositivo recordado continúa.
        page5 = ctx_persist.new_page()
        page5.goto(base_url + '/')
        page5.wait_for_timeout(3000)
        R['pestana_adicional_continua'] = not page5.is_visible('#authOverlay')
        ctx_persist.close()

        # 10. Emulación móvil: el panel se abre sin desbordar.
        cm = browser.new_context(viewport={'width': 390, 'height': 844},
                                 is_mobile=True, has_touch=True)
        mpage = cm.new_page()
        mpage.goto(base_url + '/')
        mpage.wait_for_timeout(900)
        mpage.fill('#authInput', token)
        mpage.click('#authSubmit')
        mpage.wait_for_timeout(3500)
        mpage.click('#tabDevices')
        mpage.wait_for_timeout(1000)
        R['movil_panel_visible'] = mpage.is_visible('#devices')
        cm.close()

        browser.close()

    R['ok'] = (
        R['acceso_admin'] and
        R['pestana_dispositivos_visible'] and
        R['panel_visible'] and
        R['enlace_generado'] and
        R['enlace_sin_token_admin'] and
        R['canje_independiente'] and
        R['credencial_no_es_admin'] and
        R['dispositivo_listado'] and
        R['revocacion_individual'] and
        R['revocacion_multiple'] and
        R['error_persistente'] and
        R['interrupcion_conserva_vinculacion'] and
        R['recuperacion_sin_perder_vinculacion'] and
        R['pestana_adicional_continua']
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    return R


def run_generation_error_ux(base_url: str, token: str, out_path: str,
                            chromium_path: str = '/usr/bin/chromium') -> dict:
    """Experiencia de error del modelo en navegador real.

    Verifica que, con el modelo en estado ``error``, la recomendación no sugiera
    «Iniciá la sesión» (la sesión solo tiene sentido con el modelo cargado).
    Sin pesos reales: ``POST /api/model/load`` falla por ``model_not_ready`` y
    deja el modelo en ``error``.
    """
    import urllib.request

    out = Path(out_path)
    R = {'simulado': 'Modelo en error simulado (sin pesos); sin salida física.'}

    def _req(method, path, body=None):
        headers = {'Authorization': 'Bearer ' + token}
        data = None
        if body is not None:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(body).encode('utf-8')
        req = urllib.request.Request(base_url + path, data=data, method=method,
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read().decode('utf-8'))

    # Provocar el estado de error del modelo (no hay pesos en el servidor de prueba).
    estado = _req('POST', '/api/model/load', {'use_gpu': True})
    R['modelo_error'] = {'status': estado.get('status')}
    assert estado.get('status') == 'error', 'no se pudo provocar el error del modelo'

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium_path, headless=True, args=['--no-sandbox'])
        page = browser.new_page()
        page.goto(base_url + '/')
        page.wait_for_timeout(1000)
        page.fill('#authInput', token)
        page.click('#authForm button[type=submit]')
        page.wait_for_timeout(4000)

        recom = page.inner_text('#mRecom')
        R['recomendacion'] = {
            'menciona_error': 'Error del modelo' in recom,
            'sugiere_iniciar_sesion': 'Iniciá la sesión' in recom,
        }
        browser.close()

    R['ok'] = R['recomendacion']['menciona_error'] and not R['recomendacion']['sugiere_iniciar_sesion']
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    return R


def run_vram_info_ux(base_url: str, token: str, out_path: str,
                     chromium_path: str = '/usr/bin/chromium') -> dict:
    """Aviso de VRAM tras descargar el modelo en navegador real.

    Reproduce el estado posterior a una descarga con reserva propia reutilizable
    (backend inicializado) interceptando ``/api/status``: la interfaz debe
    mostrar que la recarga es posible (reserva reutilizable), no un aviso de
    memoria insuficiente. Emulación de navegador, sin GPU real.
    """
    out = Path(out_path)
    R = {'simulado': 'Estado de VRAM simulado mediante intercepción de '
                     '/api/status; sin GPU real.'}

    fake_status = {
        'model': 'unloaded', 'loading': False, 'session_active': False,
        'session': {}, 'metrics': {}, 'audio': {}, 'last_error': None,
        'model_ready': True, 'model_hint': None, 'models_dir': '',
        'transport_active': False, 'transport_sessions_started': 0,
        'transport_sessions_stopped': 0, 'transport_reconnects': 0,
        'gpu': {'vram_total_mb': 24576, 'vram_used_mb': 24000, 'utilization': 0},
        'runtime': {
            'device_requested': 'gpu', 'device_effective': 'gpu',
            'precision_requested': 'fp32', 'precision_effective': 'fp32',
            'vram_budget_effective_gib': 10.5,
            'vram_free_gib': 0.56, 'required_free_gib': 11.0,
            'warnings': [],
        },
        'memory': {
            'model_loaded': False, 'backend_initialized': True,
            'budget_gib': 10.5, 'required_free_gib': 11.0,
            'external_free_gib': 0.56, 'reusable_pool_gib': 10.36,
            'reload': 'ok',
            'line': 'VRAM del asignador reutilizable: 10.36 GiB · '
                    'presupuesto 10.50 GiB (recarga posible)',
        },
        'precision_stats': {},
    }

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium_path, headless=True, args=['--no-sandbox'])
        page = browser.new_page()

        def _intercept(route):
            route.fulfill(status=200, content_type='application/json',
                          body=json.dumps(fake_status))

        page.route('**/api/status', _intercept)
        page.goto(base_url + '/')
        page.wait_for_timeout(800)
        page.fill('#authInput', token)
        page.click('#authForm button[type=submit]')
        page.wait_for_timeout(3000)

        info = page.inner_text('#runtimeInfo')
        R['runtimeInfo'] = info
        R['menciona_recarga_posible'] = 'recarga posible' in info
        R['menciona_insuficiente'] = 'insuficiente' in info
        browser.close()

    R['ok'] = R['menciona_recarga_posible'] and not R['menciona_insuficiente']
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    return R


def run_tempo_ux(base_url: str, token: str, out_path: str,
                 chromium_path: str = '/usr/bin/chromium') -> dict:
    """Sección «Comienzo y tempo» en navegador real.

    Verifica la presencia de la sección musical, el Tap Tempo con ratón y teclado
    (reloj real del navegador, con tolerancia de tiempo), el reinicio explícito,
    la edición manual del BPM y la emulación móvil. Sin modelo ni salida física.
    """
    out = Path(out_path)
    R = {'simulado': 'Sin modelo. Tap Tempo con reloj real del navegador '
                     '(Chromium headless, sin audio físico).'}

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium_path, headless=True, args=['--no-sandbox'])
        page = browser.new_page()
        page.goto(base_url + '/')
        page.wait_for_timeout(900)
        page.fill('#authInput', token)
        page.click('#authSubmit')
        page.wait_for_timeout(3500)

        # 1. Sección visible con los controles musicales.
        page.click('.tabbtn[data-tab="estudio"]')
        page.wait_for_timeout(400)
        R['seccion_visible'] = {
            'tempo_mode': page.is_visible('#tempoMode'),
            'tap': page.is_visible('#btnTap'),
            'pre_roll': page.is_visible('#preRoll'),
            'duracion_efectiva': page.is_visible('#preRollSec'),
        }

        # 2. Tap Tempo con ratón: 5 pulsos espaciados ~500 ms -> ~120 BPM.
        for _ in range(5):
            page.click('#btnTap')
            page.wait_for_timeout(500)
        page.wait_for_timeout(300)
        tap_text = page.inner_text('#tapBpm')
        manual_bpm = page.input_value('#bpmManual')
        R['tap_tempo'] = {
            'texto': tap_text,
            'bpm_manual_poblado': manual_bpm,
            'modo_cambio_a_manual': page.is_checked('input[name=tempoMode][value=manual]'),
        }
        bpm_val = float(manual_bpm) if manual_bpm else None
        R['tap_tempo']['bpm_en_rango'] = (bpm_val is not None and 70.0 <= bpm_val <= 200.0)

        # 3. Reinicio explícito.
        page.click('#btnTapReset')
        page.wait_for_timeout(200)
        R['reinicio'] = {
            'tap_limpio': page.inner_text('#tapBpm') == '—',
        }

        # 4. Atajo de teclado: 't' marca un pulso (sin repetir).
        page.evaluate("document.body.focus()")
        page.keyboard.press('t')
        page.wait_for_timeout(250)
        page.keyboard.press('t')
        page.wait_for_timeout(250)
        R['teclado'] = {
            'marca_pulsos': page.inner_text('#tapBpm') != '—',
        }

        # 5. Modos: libre oculta el BPM manual y muestra la nota de libertad.
        page.check('input[name=tempoMode][value=libre]')
        page.wait_for_timeout(200)
        R['modo_libre'] = {
            'aviso_libertad': 'modo libre' in page.inner_text('#tempoWarning'),
            'manual_oculto': not page.is_visible('#bpmManualBox'),
        }
        page.check('input[name=tempoMode][value=manual]')
        page.wait_for_timeout(200)
        R['modo_manual'] = {'input_visible': page.is_visible('#bpmManualBox')}

        # 6. Emulación móvil: sección visible sin desbordar y objetivo táctil.
        cm = browser.new_context(viewport={'width': 390, 'height': 844},
                                 is_mobile=True, has_touch=True)
        mpage = cm.new_page()
        mpage.goto(base_url + '/')
        mpage.wait_for_timeout(900)
        mpage.fill('#authInput', token)
        mpage.click('#authSubmit')
        mpage.wait_for_timeout(3500)
        mpage.click('.tabbtn[data-tab="estudio"]')
        mpage.wait_for_timeout(400)
        R['movil'] = {
            'seccion_visible': mpage.is_visible('#tempoMode'),
            'tap_altura_px': round(mpage.evaluate(
                "document.getElementById('btnTap').getBoundingClientRect().height")),
            'tap_ancho_px': round(mpage.evaluate(
                "document.getElementById('btnTap').getBoundingClientRect().width")),
        }
        cm.close()
        browser.close()

    R['ok'] = (
        all(R['seccion_visible'].values()) and
        R['tap_tempo']['bpm_en_rango'] and
        R['tap_tempo']['modo_cambio_a_manual'] and
        R['reinicio']['tap_limpio'] and
        R['teclado']['marca_pulsos'] and
        R['modo_libre']['aviso_libertad'] and
        R['modo_libre']['manual_oculto'] and
        R['modo_manual']['input_visible'] and
        R['movil']['seccion_visible'] and
        R['movil']['tap_altura_px'] >= 44 and
        R['movil']['tap_ancho_px'] >= 44
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    return R


if __name__ == '__main__':
    base, token, rec, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    chromium = sys.argv[5] if len(sys.argv) > 5 else '/usr/bin/chromium'
    result = run(base, token, rec, out, chromium)
    print(json.dumps(result, indent=1, ensure_ascii=False))
