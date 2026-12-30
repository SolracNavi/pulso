"""Token administrativo estable.

Verifica con datos sintéticos y rutas temporales:

- Primer inicio: genera un token y lo persiste con permisos ``0600``.
- Segundo inicio: reutiliza el token existente **sin reescribir** el archivo.
- Rotación explícita (`--rotate-token`): genera uno nuevo e invalida el anterior.
- Un archivo de token vacío se trata como ausente (se regenera).
- ``MAGENTA_AUTH_TOKEN`` tiene prioridad y se refleja en el archivo.
"""
from __future__ import annotations

import os

import server.app as app_module


def test_rotate_token_flag_available():
    ap = app_module._build_arg_parser()
    assert ap.parse_args([]).rotate_token is False
    assert ap.parse_args(['--rotate-token']).rotate_token is True


def test_first_start_generates_and_persists(tmp_path, monkeypatch):
    monkeypatch.delenv('MAGENTA_AUTH_TOKEN', raising=False)
    tok = tmp_path / 'creds' / 'auth_token'
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(tok))
    monkeypatch.setattr(app_module, 'AUTH_TOKEN', None)

    token = app_module.ensure_auth_token(rotate=False)

    assert token and token.strip() == token
    assert app_module.AUTH_TOKEN == token
    assert tok.exists()
    assert (tok.stat().st_mode & 0o777) == 0o600
    assert tok.read_text() == token + '\n'


def test_second_start_reuses_without_rewrite(tmp_path, monkeypatch):
    monkeypatch.delenv('MAGENTA_AUTH_TOKEN', raising=False)
    tok = tmp_path / 'creds' / 'auth_token'
    tok.parent.mkdir(parents=True)
    tok.write_text('token-estable\n')
    tok.chmod(0o600)
    mtime = tok.stat().st_mtime_ns
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(tok))
    monkeypatch.setattr(app_module, 'AUTH_TOKEN', None)

    token = app_module.ensure_auth_token(rotate=False)

    assert token == 'token-estable'
    assert tok.stat().st_mtime_ns == mtime  # no se reescribió en el arranque


def test_rotation_generates_new_and_invalidates_old(tmp_path, monkeypatch):
    monkeypatch.delenv('MAGENTA_AUTH_TOKEN', raising=False)
    tok = tmp_path / 'creds' / 'auth_token'
    tok.parent.mkdir(parents=True)
    tok.write_text('token-viejo\n')
    tok.chmod(0o600)
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(tok))
    monkeypatch.setattr(app_module, 'AUTH_TOKEN', 'token-viejo')

    new = app_module.ensure_auth_token(rotate=True)

    assert new != 'token-viejo'
    assert tok.read_text() == new + '\n'
    assert app_module._verify_admin_token('token-viejo') is False
    assert app_module._verify_admin_token(new) is True


def test_empty_token_file_treated_as_missing(tmp_path, monkeypatch):
    monkeypatch.delenv('MAGENTA_AUTH_TOKEN', raising=False)
    tok = tmp_path / 'creds' / 'auth_token'
    tok.parent.mkdir(parents=True)
    tok.write_text('   \n')
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(tok))
    monkeypatch.setattr(app_module, 'AUTH_TOKEN', None)

    token = app_module.ensure_auth_token(rotate=False)

    assert token and token != ''
    assert tok.read_text() == token + '\n'
    assert (tok.stat().st_mode & 0o777) == 0o600


def test_env_token_takes_precedence_and_persists(tmp_path, monkeypatch):
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN', 'token-env-explicito')
    tok = tmp_path / 'creds' / 'auth_token'
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(tok))
    monkeypatch.setattr(app_module, 'AUTH_TOKEN', None)

    token = app_module.ensure_auth_token(rotate=False)

    assert token == 'token-env-explicito'
    assert tok.read_text() == 'token-env-explicito\n'
    assert (tok.stat().st_mode & 0o777) == 0o600


def test_no_write_on_token_file_when_already_matches(tmp_path, monkeypatch):
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN', 'token-ya-persistido')
    tok = tmp_path / 'creds' / 'auth_token'
    tok.parent.mkdir(parents=True)
    tok.write_text('token-ya-persistido\n')
    tok.chmod(0o600)
    mtime = tok.stat().st_mtime_ns
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(tok))
    monkeypatch.setattr(app_module, 'AUTH_TOKEN', None)

    app_module.ensure_auth_token(rotate=False)

    assert tok.stat().st_mtime_ns == mtime
