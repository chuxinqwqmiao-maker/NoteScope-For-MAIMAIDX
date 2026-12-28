"""Move legacy host-scoped NoteScope tasks and usage into the NoteScope home.

Temporary migration helper; remove after the migration period.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import time

LEGACY_HOSTS = ('Codex', 'DSH')


def home():
    return (Path.home() / '.notescope').resolve()


def _host_home(host):
    name, default = ('DSH_HOME', '.dsh') if host == 'DSH' else ('CODEX_HOME', '.codex')
    return Path(os.environ.get(name) or Path.home() / default).expanduser().resolve()


def legacy_tasks(host):
    if host not in LEGACY_HOSTS or os.environ.get('NOTESCOPE_TASK_HOME'):
        return None
    return _host_home(host) / 'notescope' / 'tasks'


def tasks_root(host):
    override = os.environ.get('NOTESCOPE_TASK_HOME')
    if override:
        return Path(override).expanduser().resolve() / host.lower()
    return (home() / 'tasks' / host.lower()).resolve()


def task_roots(host):
    roots = [tasks_root(host)]
    legacy = legacy_tasks(host)
    if legacy is not None and legacy != roots[0]:
        roots.append(legacy)
    return roots


def locate_task(host, task_id):
    if not task_id or Path(str(task_id)).name != str(task_id):
        return None
    for root in task_roots(host):
        folder = root / task_id
        if not folder.is_symlink() and (folder / 'task.json').is_file():
            return folder
    return None


def _under(path, folder):
    text, root = str(path), str(folder)
    return text == root or text.startswith(root + os.sep)


def _rewrite(value, old, new):
    old_s, new_s = str(old), str(new)
    if isinstance(value, str):
        if value == old_s:
            return new_s
        if value.startswith(old_s + os.sep):
            return new_s + value[len(old_s):]
        return value
    if isinstance(value, list):
        return [_rewrite(item, old, new) for item in value]
    if isinstance(value, dict):
        return {(_rewrite(key, old, new) if isinstance(key, str) else key):
                _rewrite(item, old, new) for key, item in value.items()}
    return value


def _media(path):
    file = Path(path).resolve()
    stat = file.stat()
    return [str(file), stat.st_size, stat.st_mtime_ns]


def _fingerprint(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(262144), b''):
            digest.update(block)
    return digest.hexdigest()


def _update_task(folder, old, new):
    path = folder / 'task.json'
    doc = _rewrite(json.loads(path.read_text('utf-8')), old, new)
    raw = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    fd, name = tempfile.mkstemp(dir=folder, prefix='.ns-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.025)
    finally:
        Path(name).unlink(missing_ok=True)


def _check_task(doc, folder):
    files = doc.get('files')
    if isinstance(files, dict):
        for path, digest in files.items():
            if isinstance(path, str) and _under(path, folder):
                try:
                    if not Path(path).is_file() or _fingerprint(path) != digest:
                        raise ValueError
                except (OSError, ValueError):
                    raise ValueError('谱面或复核输入已变化，未套用旧标注。') from None
    media = doc.get('media')
    if isinstance(media, dict):
        for path, identity in media.items():
            if isinstance(path, str) and _under(path, folder):
                try:
                    if not Path(path).is_file() or _media(path) != list(identity):
                        raise ValueError
                except (OSError, ValueError, TypeError):
                    raise ValueError('绑定音源或原成片已变化，请重新核验。') from None
    snapshot = doc.get('snapshot')
    if isinstance(snapshot, dict):
        audio = snapshot.get('audio_file_id')
        if (isinstance(audio, (list, tuple)) and len(audio) == 3
                and isinstance(audio[0], str) and _under(audio[0], folder)):
            try:
                if not Path(audio[0]).is_file() or _media(audio[0]) != list(audio):
                    raise ValueError
            except (OSError, ValueError, TypeError):
                raise ValueError('绑定音源或原成片已变化，请重新核验。') from None


def migrate_task(host, task_id):
    source_root = legacy_tasks(host)
    if source_root is None or not task_id or Path(str(task_id)).name != str(task_id):
        return False
    source = source_root / task_id
    target = tasks_root(host) / task_id
    if not source.is_dir() or source.is_symlink() or target.exists():
        return False
    try:
        doc = json.loads((source / 'task.json').read_text('utf-8'))
    except (OSError, ValueError):
        return False
    if doc.get('state') == 'running' and not (source / 'pause.json').is_file():
        return False
    _check_task(doc, source)
    target.parent.mkdir(parents=True, exist_ok=True)
    moved = False
    try:
        try:
            source.rename(target)
        except OSError:
            shutil.move(str(source), str(target))
        moved = True
        _update_task(target, source, target)
    except (OSError, ValueError):
        if moved and target.exists() and not source.exists():
            try:
                target.rename(source)
            except OSError:
                pass
        return False
    return True


def migrate_tasks(host):
    root = legacy_tasks(host)
    if root is None or not root.is_dir():
        return
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and not folder.is_symlink():
            migrate_task(host, folder.name)
    try:
        root.rmdir()
    except OSError:
        pass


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


def migrate_usage():
    _move(_host_home('DSH') / 'notescope' / 'usage', home() / 'usage')


def usage_root():
    migrate_usage()
    return (home() / 'usage').resolve()


def find_usage(name):
    for root in (home() / 'usage', _host_home('DSH') / 'notescope' / 'usage'):
        path = root / name
        if path.is_file():
            return path
    return None
