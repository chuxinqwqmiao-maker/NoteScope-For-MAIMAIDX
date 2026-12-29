"""NoteScope user-data paths, following each platform's application-data convention.
SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP = 'NoteScope'


def _value(name):
    return (os.environ.get(name) or '').strip()


def _absolute(value):
    return bool(value) and Path(value).is_absolute()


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
    return (base / APP).resolve()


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


def r16_models():
    return optional_models('NOTESCOPE_R16_MODELS', 'r16-optical')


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
