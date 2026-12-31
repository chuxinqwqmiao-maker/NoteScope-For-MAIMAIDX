"""Run NoteScope regression scripts in disposable per-script environments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent


def scripts(client):
    base = ROOT / client
    tests = sorted(base.glob('test_*.py'))
    tests.extend(sorted((ROOT.parent / 'tests' / 'shared').glob('test_*.py')))
    if client == 'DSH':
        tests.extend(sorted((base / 'dsh').glob('test_*.mjs')))
    return tests


def run_script(client, file, logs):
    started = time.monotonic()
    cmd = (['node', str(file)] if file.suffix == '.mjs'
           else [sys.executable, '-B', '-X', 'utf8', str(file)])
    if file.stem == 'test_beta':
        cmd.append('--onnx')
    try:
        with tempfile.TemporaryDirectory(prefix='ns-test-') as name:
            iso = Path(name)
            env = dict(os.environ, TEMP=name, TMP=name, TMPDIR=name,
                       PYTHONPATH=os.pathsep.join(x for x in (str(ROOT / client),
                                                              os.environ.get('PYTHONPATH', '')) if x),
                       NOTESCOPE_HOME=str(iso / 'notescope'),
                       HOME=str(iso), USERPROFILE=str(iso),
                       NOTESCOPE_TASK_HOME=str(iso / 'tasks'),
                       NOTESCOPE_R8_MODELS=str(iso / 'r8-g11'),
                       NOTESCOPE_R16_MODELS=str(iso / 'r16-optical'),
                       NOTESCOPE_LIBRARY=str(iso / 'library.db'),
                       NOTESCOPE_JUDGE_MODEL=str(iso / 'absent.onnx'),
                       NOTESCOPE_DX_MODEL=str(iso / 'blank.npz'),
                       NOTESCOPE_CHARTS=str(iso / 'charts'), NOTESCOPE_STATIC='',
                       DSH_HOME=str(iso / 'dsh'), CODEX_HOME=str(iso / 'codex'),
                       CODEX_THREAD_ID='invalid', NOTESCOPE_DEVICE='cpu',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1')
            env.pop('PYTHONOPTIMIZE', None)  # The regression scripts use assert.
            proc = subprocess.run(cmd, env=env, cwd=ROOT / client, capture_output=True, timeout=185)
            data = proc.stdout + proc.stderr
            code = proc.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        data = (getattr(exc, 'stdout', None) or b'') + (getattr(exc, 'stderr', None) or b'')
        data += ('\n' + str(exc)).encode('utf8')
        code = 1
    if logs:
        (ROOT / f'{client}-{file.stem}.log').write_bytes(data)
    elapsed = round(time.monotonic() - started, 1)
    print(client, file.stem, code, elapsed, data.decode('utf8', 'replace')[-800:] if code else '', flush=True)
    return code == 0


def main():
    parser = argparse.ArgumentParser(description='在独立临时目录运行 NoteScope 回归测试。')
    parser.add_argument('--client', choices=['DSH', 'Codex', 'both'], default='DSH')
    parser.add_argument('--no-logs', action='store_true', help='只输出到终端，保留已有日志。')
    parser.add_argument('tests', nargs='*', help='测试脚本名，省略扩展名。默认运行全部。')
    args = parser.parse_args()
    clients = ['DSH', 'Codex'] if args.client == 'both' else [args.client]
    tests = []
    for client in clients:
        available = scripts(client)
        if not available:
            parser.error(f'{client} 目录中找不到回归脚本')
        tests.extend((client, f) for f in available if not args.tests or f.stem in args.tests)
    unknown = set(args.tests) - {f.stem for _, f in tests}
    if unknown:
        parser.error('找不到测试脚本 ' + ', '.join(sorted(unknown)))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        # Preserve script order within each client. Always run every selected test.
        def run(client):
            return [run_script(c, f, not args.no_logs) for c, f in tests if c == client]
        passed = sum(sum(result) for result in pool.map(run, clients))
    print(f'{passed}/{len(tests)} 通过，耗时 {time.monotonic() - started:.1f} 秒')
    return int(passed != len(tests))


if __name__ == '__main__':
    sys.exit(main())
