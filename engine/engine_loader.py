"""Locate and verify the shared NoteScope engine directory."""
import hashlib
import json
import os
import re
from pathlib import Path

_VERSION = re.compile(r"^VERSION\s*=\s*'([^']+)'\s*$", re.M)


def check(folder, pointer=None):
    folder = Path(folder).expanduser()
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('NoteScope engine 目录不存在：' + str(folder))
    folder = folder.resolve()
    files = {}
    for path in sorted(folder.iterdir()):
        if path.name == '__pycache__' or path.name.startswith('.'):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError('NoteScope engine 目录含异常项：' + str(path))
        files[path.name] = path.read_bytes()
    if 'notescope_version.py' not in files:
        raise ValueError('NoteScope engine 缺少 notescope_version.py：' + str(folder))
    match = _VERSION.search(files['notescope_version.py'].decode('utf-8-sig'))
    if not match:
        raise ValueError('NoteScope engine 缺少 VERSION：' + str(folder))
    version = match.group(1)
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode('utf8') + b'\0' + hashlib.sha256(files[name]).digest())
    ident = version + '-' + digest.hexdigest()[:16]
    if pointer is not None and (pointer.get('version') != version or pointer.get('id') != ident):
        raise ValueError('NoteScope engine.json 与目录内容不一致：' + str(folder))
    return folder, version, ident


def read_pointer(folder):
    path = Path(folder) / 'engine.json'
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text('utf-8-sig'))
    except (OSError, ValueError):
        raise ValueError('NoteScope engine.json 无法读取：' + str(path)) from None
    if not isinstance(data, dict) or not isinstance(data.get('path'), str) or not data['path']:
        raise ValueError('NoteScope engine.json 格式错误：' + str(path))
    if not Path(data['path']).is_absolute():
        raise ValueError('NoteScope engine.json 必须使用绝对路径：' + str(path))
    return data


def from_pointer(folder):
    data = read_pointer(folder)
    return check(data['path'], data) if data else None


def for_folder(folder, message):
    folder = Path(folder)
    found = from_pointer(folder)
    if found:
        return found
    for candidate in (folder, folder / 'engine'):
        if (candidate / 'notescope_version.py').is_file():
            return check(candidate)
    raise ValueError(message + str(folder / 'engine.json'))


def locate(pointer_roots=(), candidates=(), message='未找到 NoteScope engine。', use_env=False):
    if use_env:
        explicit = (os.environ.get('NOTESCOPE_ENGINE') or '').strip()
        if explicit:
            return check(explicit)
    for folder in pointer_roots:
        found = from_pointer(folder)
        if found:
            return found
    for candidate in candidates:
        if (Path(candidate) / 'notescope_version.py').is_file():
            return check(candidate)
    raise ValueError(message)
