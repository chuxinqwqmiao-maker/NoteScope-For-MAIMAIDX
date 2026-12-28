"""Move legacy host-scoped NoteScope tasks and usage into the NoteScope home.

Temporary migration helper; remove after the migration period.
"""
from pathlib import Path
import os
import shutil


def home():
    return (Path.home() / '.notescope').resolve()


def _host_home(host):
    name, default = ('DSH_HOME', '.dsh') if host == 'DSH' else ('CODEX_HOME', '.codex')
    return Path(os.environ.get(name) or Path.home() / default).expanduser().resolve()


def _move(source, target):
    if not source.is_dir() or source.is_symlink():
        return
    if target == source or target.is_relative_to(source) or source.is_relative_to(target):
        return
    try:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                source.rename(target)
                return
            except OSError:
                target.mkdir(exist_ok=True)
        if target.is_symlink() or not target.is_dir():
            return
        for child in list(source.iterdir()):
            dest = target / child.name
            if not dest.exists() and not dest.is_symlink():
                try:
                    shutil.move(str(child), str(dest))
                except OSError:
                    pass
            elif child.is_dir() and not child.is_symlink() and dest.is_dir() and not dest.is_symlink():
                _move(child, dest)
        source.rmdir()
    except OSError:
        pass


def migrate_tasks(host):
    if os.environ.get('NOTESCOPE_TASK_HOME'):
        return
    _move(_host_home(host) / 'notescope' / 'tasks', home() / 'tasks' / host.lower())


def migrate_usage():
    _move(_host_home('DSH') / 'notescope' / 'usage', home() / 'usage')


def tasks_root(host):
    override = os.environ.get('NOTESCOPE_TASK_HOME')
    if override:
        return Path(override).expanduser().resolve() / host.lower()
    migrate_tasks(host)
    return (home() / 'tasks' / host.lower()).resolve()


def usage_root():
    migrate_usage()
    return (home() / 'usage').resolve()
