"""Build-time helpers for the single shared engine directory.

This module is used by installers and packagers, never copied into the
runtime engine directory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / 'engine'


def version():
    text = (ENGINE / 'notescope_version.py').read_text('utf8')
    match = re.search(r"^VERSION\s*=\s*'([^']+)'\s*$", text, re.M)
    if not match:
        raise ValueError('engine/notescope_version.py 缺少 VERSION')
    return match.group(1)


def files(root=ENGINE):
    root = Path(root)
    result = {}
    for path in sorted(root.iterdir()):
        if path.name == '__pycache__' or path.name.startswith('.'):
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError('engine 只允许普通文件：' + str(path))
        result[path.name] = path.read_bytes()
    if not result:
        raise ValueError('engine 目录为空')
    return result


def ident(files=None):
    files = globals()['files']() if files is None else files
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode('utf8') + b'\0' + hashlib.sha256(files[name]).digest())
    return digest.hexdigest()[:16]


def engine_id():
    return version() + '-' + ident()


def pointer(path):
    return json.dumps({'path': str(Path(path).resolve()), 'version': version(),
                       'id': engine_id()}, ensure_ascii=False, indent=2).encode('utf8')
