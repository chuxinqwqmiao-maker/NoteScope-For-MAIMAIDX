"""Build-time helpers for the single shared engine directory.

This module is used by installers and packagers, never copied into the
runtime engine directory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / 'engine'


def version():
    text = (ENGINE / 'notescope_version.py').read_text('utf8')
    return version_from({'notescope_version.py': text})


def version_from(engine_files):
    text = engine_files.get('notescope_version.py')
    if text is None:
        raise ValueError('engine 缺少 notescope_version.py')
    if isinstance(text, bytes):
        text = text.decode('utf-8-sig')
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


def _normalized(engine_files):
    result = {}
    for name, data in engine_files.items():
        if (not isinstance(name, str) or not name or Path(name).name != name
                or name in ('.', '..') or name.startswith('.') or name == '__pycache__'):
            raise ValueError('engine 文件名无效：' + str(name))
        result[name] = data if isinstance(data, bytes) else bytes(data)
    if not result:
        raise ValueError('engine 目录为空')
    return result


def destination(home, engine_files=None):
    engine_files = _normalized(files() if engine_files is None else engine_files)
    return Path(home) / 'engine' / (version_from(engine_files) + '-' + ident(engine_files))


def verify(target, engine_files=None):
    target = Path(target)
    engine_files = _normalized(files() if engine_files is None else engine_files)
    if target.is_symlink() or not target.is_dir():
        raise ValueError('共享 engine 目录不存在或不是普通目录：' + str(target))
    try:
        actual = files(target)
    except (OSError, ValueError) as exc:
        raise ValueError('共享 engine 目录内容异常：' + str(target) + '：' + str(exc)) from None
    if actual != engine_files:
        missing = sorted(set(engine_files) - set(actual))
        extra = sorted(set(actual) - set(engine_files))
        changed = sorted(n for n in set(actual) & set(engine_files) if actual[n] != engine_files[n])
        details = []
        if missing:
            details.append('缺失 ' + '、'.join(missing))
        if extra:
            details.append('多余 ' + '、'.join(extra))
        if changed:
            details.append('内容不同 ' + '、'.join(changed))
        raise ValueError('共享 engine 内容与标识不一致：' + str(target) + '（' + '；'.join(details) + '）')
    return target


def install(home, engine_files=None):
    engine_files = _normalized(files() if engine_files is None else engine_files)
    target = destination(home, engine_files)
    if target.exists() or target.is_symlink():
        return verify(target, engine_files)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.engine-', dir=target.parent))
    try:
        for name, data in engine_files.items():
            (stage / name).write_bytes(data)
        try:
            stage.rename(target)
        except OSError:
            if target.exists() or target.is_symlink():
                verify(target, engine_files)
            else:
                raise
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    return verify(target, engine_files)


def pointer(path, engine_files=None):
    if engine_files is None:
        version_, engine_id_ = version(), engine_id()
    else:
        engine_files = _normalized(engine_files)
        version_ = version_from(engine_files)
        engine_id_ = version_ + '-' + ident(engine_files)
    return json.dumps({'path': str(Path(path).resolve()), 'version': version_,
                       'id': engine_id_}, ensure_ascii=False, indent=2).encode('utf8')
