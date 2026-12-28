"""NoteScope user-data paths, following each platform's application-data convention.
SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

APP = 'notescope'
SYSTEM_FILES = frozenset({'desktop.ini', 'thumbs.db', '.ds_store', '.directory'})


def _value(name):
    return (os.environ.get(name) or '').strip()


def _absolute(value):
    return bool(value) and Path(value).is_absolute()


def _has_data(path):
    def failure(target):
        return RuntimeError(
            f'无法检查 NoteScope 数据目录：{target}。请检查权限，或设置 NOTESCOPE_HOME 指定数据目录。')

    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise failure(path) from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        return True
    folders = [path]
    while folders:
        folder = folders.pop()
        try:
            entries = list(folder.iterdir())
        except OSError as exc:
            raise failure(folder) from exc
        for entry in entries:
            try:
                item = entry.lstat()
            except OSError as exc:
                raise failure(entry) from exc
            if stat.S_ISLNK(item.st_mode):
                return True
            if stat.S_ISDIR(item.st_mode):
                folders.append(entry)
            elif not (stat.S_ISREG(item.st_mode) and entry.name.casefold() in SYSTEM_FILES):
                return True
    return False


def home():
    """NOTESCOPE_HOME, else the platform application-data directory for NoteScope."""
    override = _value('NOTESCOPE_HOME')
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == 'win32':
        base = _value('LOCALAPPDATA')
        base = Path(base) if _absolute(base) else Path.home() / 'AppData' / 'Local'
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library' / 'Application Support'
    else:
        base = _value('XDG_DATA_HOME')
        base = Path(base) if _absolute(base) else Path.home() / '.local' / 'share'
    default = (base / APP).resolve()
    legacy = (Path.home() / '.notescope').resolve()
    if legacy == default:
        return default
    new_has, old_has = _has_data(default), _has_data(legacy)
    if new_has and old_has:
        raise RuntimeError(
            'NoteScope 同时检测到新旧两个数据目录中存在数据：\n'
            f'  新目录：{default}\n  旧目录：{legacy}\n'
            '请设置 NOTESCOPE_HOME 指定要使用的目录。')
    if old_has and not new_has:
        return legacy
    return default


def path(variable, default):
    """A single-purpose path override, or the default derived from home()."""
    value = _value(variable)
    return Path(value).expanduser() if value else default


def models():
    return home() / 'models'


def charts():
    return path('NOTESCOPE_CHARTS', home() / 'charts')


def library():
    return path('NOTESCOPE_LIBRARY', home() / 'practice.sqlite3').resolve()


def judge_model():
    return path('NOTESCOPE_JUDGE_MODEL', models() / 'judge.onnx')


def dx_model():
    return path('NOTESCOPE_DX_MODEL', models() / 'dx-simple.npz')


def optional_models(variable, folder):
    value = _value(variable)
    if value.casefold() in {'0', 'off', 'disabled'}:
        return None
    return Path(value).expanduser() if value else home() / folder


def r8_models():
    return optional_models('NOTESCOPE_R8_MODELS', 'r8-g11')


def r61_models():
    return optional_models('NOTESCOPE_R61_MODELS', 'r6.1')


def tasks_root():
    return path('NOTESCOPE_TASK_HOME', home() / 'tasks')


def task_home(host):
    return (tasks_root() / host.lower()).resolve()


def usage():
    return home() / 'usage'


def usage_refs():
    return usage() / 'refs'
