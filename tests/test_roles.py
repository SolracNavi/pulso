"""Separación de privilegios en la API v1.

Verifica la matriz de permisos explícita:

- **401** ante credencial ausente o inválida (fallo de autenticación).
- **403** ante credencial válida sin autorización suficiente (clave de cliente
  en una ruta administrativa).
- El rol **administrador** gestiona claves y el ciclo de vida del modelo.
- El rol **cliente** conserva las operaciones musicales (análisis, generaciones,
  cola, recursos de sistema).
- La clave de API (aun siendo admin) no otorga acceso a las rutas web ``/api/*``
  y el token de administración no otorga acceso a ``/api/v1/*``.
- Rechazar una operación no produce efectos secundarios.

Todas las credenciales son sintéticas.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

import server.app as app_module
from server.api_keys import api_keys

client = TestClient(app_module.app)

# Credenciales sintéticas: el cliente lo siembra `conftest.py`; la clave admin
# se crea aquí (quedan aisladas en el almacén temporal de la sesión).
CLIENT_KEY = 'mg_testkey'
ADMIN_KEY = api_keys.create('admin-sintetica', role='admin')['key']

CLIENT = {'X-API-Key': CLIENT_KEY}
ADMIN = {'X-API-Key': ADMIN_KEY}


# ------------------------------------------------------------------ 401 (auth)
def test_missing_key_returns_401():
    assert client.get('/api/v1/resources').status_code == 401


def test_invalid_key_returns_401():
    assert client.get('/api/v1/resources',
                      headers={'X-API-Key': 'mg_inexistente'}).status_code == 401


# ------------------------------------------------------------------ 403 (authz)
def test_client_key_gets_403_on_admin_routes():
    assert client.get('/api/v1/api_keys', headers=CLIENT).status_code == 403
    assert client.post('/api/v1/model/unload', headers=CLIENT).status_code == 403
    assert client.post('/api/v1/api_keys', json={'label': 'x'},
                       headers=CLIENT).status_code == 403
    assert client.delete('/api/v1/api_keys/k_inexistente',
                         headers=CLIENT).status_code == 403


def test_admin_key_gets_200_on_admin_routes():
    assert client.get('/api/v1/api_keys', headers=ADMIN).status_code == 200
    # unload no carga el modelo: operación administrativa ligera y segura.
    assert client.post('/api/v1/model/unload', headers=ADMIN).status_code == 200


# ------------------------------------------------------ cliente: operaciones musicales
def test_client_key_keeps_musical_routes():
    assert client.get('/api/v1/resources', headers=CLIENT).status_code == 200
    assert client.get('/api/v1/queue', headers=CLIENT).status_code == 200


def test_client_isolation_preserved():
    """El client_id de cada clave sigue siendo independiente."""
    a = api_keys.verify(CLIENT_KEY)
    b = api_keys.verify(ADMIN_KEY)
    assert a['client_id'] != b['client_id']


# ------------------------------------------------------- separación de credenciales
def test_api_key_does_not_grant_web_routes():
    assert client.get('/api/status', headers=ADMIN).status_code == 401


def test_admin_token_does_not_grant_api_v1():
    token = app_module.AUTH_TOKEN
    r = client.get('/api/v1/resources',
                   headers={'Authorization': f'Bearer {token}'})
    assert r.status_code == 401


# ------------------------------------------------------- gestión de claves por HTTP
def test_api_key_management_over_http():
    created = client.post('/api/v1/api_keys', json={'label': 'via-http', 'role': 'client'},
                          headers=ADMIN)
    assert created.status_code == 201
    body = created.json()
    assert body['key'].startswith('mg_')
    assert body['role'] == 'client'
    assert 'key_id' in body

    # El listado no expone la clave completa.
    listed = client.get('/api/v1/api_keys', headers=ADMIN).json()
    ids = {row['key_id'] for row in listed}
    assert body['key_id'] in ids
    assert all(body['key'] not in json_row for json_row in
               [str(row) for row in listed])

    # Revocación por key_id.
    revoked = client.delete(f"/api/v1/api_keys/{body['key_id']}", headers=ADMIN)
    assert revoked.status_code == 200
    assert revoked.json() == {'revoked': True}
    # La clave revocada ya no autentica.
    assert client.get('/api/v1/resources',
                      headers={'X-API-Key': body['key']}).status_code == 401


def test_create_key_invalid_role_returns_400():
    r = client.post('/api/v1/api_keys', json={'label': 'x', 'role': 'superuser'},
                    headers=ADMIN)
    assert r.status_code == 400


def test_rejected_admin_operation_has_no_side_effect():
    """Una operación administrativa rechazada (403) no crea ni revoca nada."""
    before = client.get('/api/v1/api_keys', headers=ADMIN).json()
    assert client.post('/api/v1/api_keys', json={'label': 'intruso'},
                       headers=CLIENT).status_code == 403
    after = client.get('/api/v1/api_keys', headers=ADMIN).json()
    assert {row['key_id'] for row in before} == {row['key_id'] for row in after}
