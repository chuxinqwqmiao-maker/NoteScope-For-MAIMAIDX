"""Read the current Codex turn's host counters. Never return conversation data."""
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple
from uuid import UUID


class _Context(NamedTuple):
    path: Path
    thread: str
    turn: str


def _rollout(thread):
    home = Path(os.environ.get('CODEX_HOME') or Path.home() / '.codex').expanduser().resolve()
    sessions = (home / 'sessions').resolve()
    index = home / 'state_5.sqlite'
    row = None
    if index.is_file():
        try:
            with closing(sqlite3.connect(index.as_uri() + '?mode=ro', uri=True, timeout=.1)) as db:
                row = db.execute('SELECT rollout_path FROM threads WHERE id=?', (thread,)).fetchone()
        except sqlite3.Error:
            pass
    if row:
        # Windows indexes can store extended-length paths.
        path = Path(row[0].removeprefix('\\\\?\\'))
    else:
        # Older hosts can lack the projection. Never guess the latest session.
        matches = list(sessions.glob(f'*/*/*/rollout-*-{thread}.jsonl'))
        if len(matches) != 1:
            return None
        path = matches[0]
    if not path.is_relative_to(sessions) or not path.name.endswith(f'-{thread}.jsonl'):
        return None
    resolved = path.resolve()
    if resolved.name != path.name or not resolved.is_relative_to(sessions):
        return None
    return resolved if resolved.is_file() else None


# Keep only the start of each line, even for multi-megabyte embedded images.
_BLOCK = 65536
_KIND = re.compile(rb'"type"\s*:\s*"([^"]+)"')
_EVENT = re.compile(rb'"payload"\s*:\s*\{\s*"type"\s*:\s*"(task_started|task_complete|turn_aborted)"')


def _recent(path, starting):
    with path.open('rb') as stream:
        end = stream.seek(0, os.SEEK_END)
        carry = b''
        while end:
            start = max(0, end - _BLOCK)
            stream.seek(start)
            lines = stream.read(end - start).split(b'\n')
            lines[-1] = (lines[-1] + carry)[:_BLOCK]
            carry = lines.pop(0) if start else b''
            end = start
            for line in reversed(lines):
                head = line[:512]
                match = _KIND.search(head)
                if not match or match[1] not in (b'event_msg', b'token_usage_record'):
                    continue
                kind = match[1]
                if kind == b'event_msg':
                    event = _EVENT.search(head)
                    if not event:
                        continue
                    if event[1] != b'task_started':
                        if starting:
                            return
                        continue
                elif starting:
                    continue
                entry = json.loads(line)
                if entry.get('type') == kind.decode('ascii'):
                    yield entry['payload']


def begin(thread_id=None, *, request_thread=None, diagnostics=None):
    """Pin the active thread and turn at invocation. Session IDs can refer to a parent."""
    try:
        raw = request_thread if request_thread is not None else os.environ.get('CODEX_THREAD_ID') or thread_id
        if diagnostics is not None:
            diagnostics['missing'] = 'invalid_thread' if raw is not None else 'no_thread'
        if not isinstance(raw, str):
            return None
        thread = str(UUID(raw))
        if diagnostics is not None:
            diagnostics['missing'] = 'no_rollout'
        path = _rollout(thread)
        if path:
            if diagnostics is not None:
                diagnostics['missing'] = 'no_active_turn'
            task = next(_recent(path, True), None)
            if task and task.get('type') == 'task_started' and isinstance(task.get('turn_id'), str) and task['turn_id']:
                if diagnostics is not None:
                    diagnostics['missing'] = 'no_turn_counts'
                return _Context(path, thread, task['turn_id'])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def read(context):
    """Return one cumulative snapshot, excluding other turns, threads and pending output."""
    if not isinstance(context, _Context):
        return None
    try:
        for record in _recent(context.path, False):
            if record.get('turn_id') != context.turn:
                continue
            if record.get('type') == 'task_started':
                break
            if record.get('thread_id') != context.thread:
                continue
            counts = record['turn_token_usage']
            result = {key: counts[key] for key in ('input_tokens', 'output_tokens', 'total_tokens')}
            result['cached_input_tokens'] = counts.get('cached_input_tokens')
            if counts.get('reasoning_output_tokens') is not None:
                result['reasoning_output_tokens'] = counts['reasoning_output_tokens']
            for key, value in result.items():
                if key == 'cached_input_tokens' and value is None:
                    continue
                if type(value) is not int or value < 0:
                    return None
            return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None
