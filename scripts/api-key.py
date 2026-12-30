#!/usr/bin/env python3
"""Gestión de credenciales de API.

Uso:
    python scripts/api-key.py create --label "mi app" [--admin]
    python scripts/api-key.py list
    python scripts/api-key.py revoke <key_id-o-clave>

Las claves se guardan fuera del árbol del repositorio (XDG, ver
`docs/authentication.md`), con permisos 0600 y únicamente su resumen
criptográfico (nunca la clave completa). La clave completa se muestra UNA sola
vez al crearla; para revocarla se usa el `key_id`.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server.api_keys import api_keys


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('create')
    c.add_argument('--label', default='')
    c.add_argument('--admin', action='store_true',
                   help='Clave con rol administrador (operaciones de la API v1).')
    sub.add_parser('list')
    p = sub.add_parser('revoke')
    p.add_argument('key')
    args = ap.parse_args()

    if args.cmd == 'create':
        out = api_keys.create(args.label, role='admin' if args.admin else 'client')
        print('clave creada (guárdala, no se volverá a mostrar):')
        print(f"  key:        {out['key']}")
        print(f"  key_id:     {out['key_id']}")
        print(f"  client_id:  {out['client_id']}")
        print(f"  role:       {out['role']}")
    elif args.cmd == 'list':
        for k in api_keys.list():
            state = 'activa' if k['active'] else 'revocada'
            print(f"  {k['key_id']}  {k['client_id']}  {k['label'] or '-'}  "
                  f"{k['role']}  {state}  {k['created']}")
    elif args.cmd == 'revoke':
        ok = api_keys.revoke(args.key) or api_keys.revoke_by_prefix(args.key)
        print('revocada' if ok else 'no encontrada')


if __name__ == '__main__':
    main()
