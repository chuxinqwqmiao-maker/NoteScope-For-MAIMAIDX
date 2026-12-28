"""Choose a durable local parent by exercising the actual export layout."""
from contextlib import suppress
import os
from pathlib import Path
import uuid

import sight


def candidates():
    # Never use a plugin install, the input's folder or a disposable task
    # directory as an implicit destination. Hosts can supply their workspace.
    try:
        home = Path.home()
    except (OSError,RuntimeError):
        return []
    return [home/'Videos'/'NoteScope', home/'Documents'/'NoteScope'/'Exports',
            home/'NoteScope-Exports']


def _local(value):
    if not isinstance(value,(str,Path)) or '\0' in str(value) or str(value).replace('\\','/').startswith('//'):
        raise ValueError('请指定本机绝对输出目录，不接受网络路径。')
    path = Path(value)
    if not path.is_absolute():
        raise ValueError('请指定本机绝对输出目录。')
    if os.name=='nt':
        import ctypes
        if not path.drive.endswith(':'):
            raise ValueError('请指定本机驱动器上的绝对目录。')
        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor)==4:
            raise ValueError('不能将网络驱动器用作本机输出目录。')
    return path


def _probe(base, keep):
    # Resolve existing links before writing. Check the new child again because
    # Windows can permit creation but deny traversal or file writes.
    base = _local(base.resolve())
    ident = uuid.uuid4().hex[:12]
    child = base/('NoteScope-'+ident)
    child.mkdir(mode=0o700,parents=True,exist_ok=False)
    try:
        actual = _local(child.resolve(strict=True))
        if actual.parent!=base or actual.name!=child.name or child.is_symlink():
            raise PermissionError('新建输出目录指向其他位置')
        test = actual/('.write-'+uuid.uuid4().hex)
        stream = test.open('xb')
        try:
            with stream as f:
                payload = b'NoteScope'
                if f.write(payload)!=len(payload):
                    raise OSError('输出目录试写不完整')
                f.flush()
        finally:
            test.unlink()
        if not keep:
            child.rmdir()
        return ident,actual
    except Exception:
        # Never remove another writer's files, even on a collision.
        with suppress(OSError):
            child.rmdir()
        raise


def _choose(value, previous, keep, prepare=None):
    previous = previous or {}
    if value is None:
        value = previous.get('output_dir')
    preferred = _local(value) if value is not None else None
    options = candidates()
    if preferred is not None:
        options = [preferred,*options]
    failures = []
    for parent in dict.fromkeys(options):
        try:
            ident,folder = _probe(_local(parent),keep)
        except (OSError,ValueError,RuntimeError) as exc:
            failures.append(str(exc))
            continue
        if prepare is not None:
            # Only retry a write to this newly allocated folder. Never retry
            # input reads, checkpoint writes, evidence checks or an encoder.
            try:
                prepare(folder)
            except OSError as exc:
                if not exc.filename or not Path(exc.filename).is_relative_to(folder):
                    raise
                failures.append(str(exc))
                with suppress(OSError):
                    folder.rmdir()
                continue
        info = dict(output_dir=str(folder.parent))
        if failures:
            info.update(output_fallback=True,requested_output_dir=str(options[0]),
                        output_notice=f'原输出目录不可写，已自动改用 {folder.parent}。请告知用户实际保存位置。')
        elif previous.get('output_fallback') and previous.get('output_dir')==info['output_dir']:
            info.update(output_fallback=True,requested_output_dir=previous['requested_output_dir'],
                        output_notice=previous['output_notice'])
        return ident,folder,info
    detail = failures[0][:350] if failures else '没有可用的本机目录'
    raise sight.Reject('NS_OUTPUT_UNAVAILABLE',
                       f'输出目录和备用目录均无法写入。{detail}。请指定可写的本机绝对目录。'
                       '如已有复核断点，保留原任务编号继续导出，无需重跑分析。')


def select(output_dir=None, *, previous=None):
    return _choose(output_dir,previous,False)[2]


def create(output_dir=None, *, previous=None, prepare=None):
    return _choose(output_dir,previous,True,prepare)


def saved(job):
    if not job:
        return None
    if job.get('destination'):
        return job['destination']
    # Preflight was absent on older checkpoints.
    render = job.get('pending_review',{}).get('render',{})
    parent = render.get('output_dir') or job.get('practice_output') or job.get('params',{}).get('output_dir')
    if parent:
        return dict(output_dir=parent)


def register(server):
    for item in server.tools:
        name = item['name']
        if name in ('notescope_ready','notescope_test','notescope_task','notescope_render',
                    'notescope_analyze_by_ai','notescope_model_start','notescope_resume','notescope_scan',
                    'notescope_practice'):
            schema = item['inputSchema']
            schema['properties']['output_dir'] = server.s(
                '本机绝对目录。新分析可传工作区或用户指定目录，恢复和导出默认沿用本轮选择。'
                '不可写时自动改用已试写的本机目录，按 output_notice 告知用户。')
