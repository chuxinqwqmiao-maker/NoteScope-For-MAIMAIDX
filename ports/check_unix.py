"""Native CLI integration test. Uses isolated homes, synthetic media, no logins.
SPDX-License-Identifier: AGPL-3.0-only
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack


def run(argv, home, env, ok=True, capture=False, data=None):
    print('Testing', Path(argv[0]).name, *[str(a)[:60] for a in argv[1:4]], flush=True)
    result = sp.run(argv, cwd=home, env=env, input=data, timeout=360,
                    stdout=sp.PIPE if capture else None)
    if (result.returncode == 0) != ok:
        raise RuntimeError('Unexpected exit status ' + str(result.returncode) + ' for ' + str(argv[:2]))
    return result.stdout


def sandbox(home):
    env = {k: v for k, v in os.environ.items() if k in (
        'PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'TZ', 'SSL_CERT_FILE')}
    for name in ('tmp', 'config', 'cache', 'codex', 'dsh'):
        (home/name).mkdir(exist_ok=True)
    models = home/'notescope/models'
    env.update(HOME=str(home), USERPROFILE=str(home), TMPDIR=str(home/'tmp'),
               XDG_CONFIG_HOME=str(home/'config'), XDG_CACHE_HOME=str(home/'cache'),
               CODEX_HOME=str(home/'codex'), DSH_HOME=str(home/'dsh'),
               NOTESCOPE_HOME=str(home/'notescope'), NOTESCOPE_TASK_HOME=str(home/'tasks'), NOTESCOPE_LIBRARY=str(home/'empty.db'),
               NOTESCOPE_JUDGE_MODEL=str(models/'judge.onnx'), NOTESCOPE_DX_MODEL=str(models/'dx-simple.npz'),
               NOTESCOPE_CHARTS=str(home/'charts'), NOTESCOPE_TEST='1', NOTESCOPE_DEVICE='cpu',
               NOTESCOPE_PYTHON=sys.executable, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
               PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               CI='true', NO_COLOR='1')
    return env


def probe(home, env, client):
    binaries = {k: shutil.which(k, path=env['PATH']) for k in ('codex', 'dsh')}
    if client == 'codex':
        config = json.loads(run([binaries['codex'], 'mcp', 'list', '--json'], home, env, capture=True))
        target = next(m['transport'] for m in config if m['name'] == 'notescope' and m['enabled'])
        bound = Path(target['cwd'])
        cmd = [target['command'], *target['args']]
    else:
        profile = Path(env['DSH_HOME'])/'profiles/web'
        bundle = profile/'node_modules/dsh-notescope'
        text = (bundle/'cordis.patch.yml').read_text('utf8')
        values = {k.strip(): v.strip() for k, v in (line.split(':', 1) for line in text.splitlines() if ':' in line)}
        bound = Path(json.loads(values['cwd']))
        cmd = [json.loads(values['command']), *json.loads(values['args'])]
        assert (bundle/'command.mjs').read_bytes() == (bound/'command.mjs').read_bytes()
    assert bound.is_relative_to(home) and Path(cmd[0]) == home/'notescope/engine/runtime/v1.0.3.6/bin/python'
    calls = [('initialize', dict(protocolVersion='2025-06-18', capabilities={}, clientInfo={'name':'smoke','version':'1'})),
             ('tools/list', {}), ('tools/call', dict(name='notescope_info', arguments={})),
             ('tools/call', dict(name='notescope_vision', arguments={}))]
    raw = ''.join(json.dumps(dict(jsonrpc='2.0', id=i, method=m, params=a))+'\n'
                  for i, (m, a) in enumerate(calls, 1)).encode()
    # Finder and GUI programs may not inherit a shell's PATH.
    clean = dict(env, PATH='/usr/bin:/bin')
    data = run(cmd, bound, clean, capture=True, data=raw)
    result = [json.loads(line)['result'] for line in data.splitlines()]
    info = json.loads(result[2]['content'][0]['text'])
    assert info['chart_regions'] == ['cn', 'jp']
    assert info['platform'].lower() == client and info['version'] == '1.0.3.6'
    assert info['song_lookup']['card_reader_revision'] == 2 and info['song_lookup']['card_reader_installed']
    assert info['tail_feedback']['revision'] == 1 and info['tail_feedback']['opencv']
    assert len(result[1]['tools']) == 20 and info['default_workflow'] == 'test' and result[3]['content'][1]['type'] == 'image'
    assert info['weights_found'] and info['dx_enabled'] and all(info['binaries'][name] for name in ('ffmpeg', 'ffprobe', 'node'))
    assert info['r8']['state'] == 'ready' and info['r8']['verified'] == 10
    assert info['r16']['state'] == 'ready' and info['r16']['verified'] == 10
    assert info['ai_review_limit_percent'] == 8
    assert info['ai_review'] and 'notescope_pending' in info['tools']
    assert info['r61']['state'] == 'enabled' and info['r61']['networks'] == 2
    assert info['test_argument_retry'] and info['chart_cache'] and info['default_token_budget'] is None
    # The installed adapter is engine-free; reach the shared engine via engine.json.
    script = ('import json,sys;sys.path.insert(0,json.load(open("engine.json",encoding="utf8"))["path"]);'
              'import arcade; f=arcade.font(48,True); '
              'assert bytes(f.getmask("舞"))!=bytes(f.getmask("萌")),f.getname(); print("CJK font",f.getname())')
    run([cmd[0], '-B', '-c', script], bound, clean)
    print(client, 'registered and working with a minimal PATH and the original folder moved', flush=True)


def test(tmp):
    system = 'macOS' if sys.platform == 'darwin' else 'Linux'
    packages = tmp/'packages'
    packages.mkdir()
    archive = pack.create(packages, system)
    folder = tmp/'下载 测试'
    folder.mkdir()
    # Use the OS extractor, including its handling of permission bits.
    ext, entry = pack.FORMATS[system]
    if ext == '.zip':
        sp.run(['unzip', '-qq', archive], cwd=folder, check=True)
    else:
        sp.run(['tar', '-xzf', archive], cwd=folder, check=True)
    kit = folder/(pack.PREFIX + system)
    launcher = kit/entry
    assert os.access(launcher, os.X_OK)
    home = tmp/'测试 account'
    home.mkdir()
    env = sandbox(home)
    run([launcher, 'verify'], home, env)
    assert not (home/'notescope').exists()
    default = home/'notescope/models'
    default.mkdir(parents=True)
    marker = default/'local-only'
    marker.write_bytes(b'keep')
    run([launcher, 'install', 'both', '--models'], home, env, ok=False)
    assert marker.read_bytes() == b'keep' and not (home/'notescope/engine/runtime').exists()
    default.rename(home/'original-models')
    word = home / 'notescope/r6.1'
    word.mkdir()
    (word/'keep').write_bytes(b'keep')
    run([launcher, 'install', 'both', '--models', '--r61'], home, env, ok=False)
    assert (word/'keep').read_bytes() == b'keep' and not default.exists()
    word.rename(home/'original-word')
    run([launcher, 'install', 'both', '--models', '--r61'], home, env)
    stamps = {p: p.stat().st_mtime_ns for p in default.iterdir()}
    assert len(stamps) == 16
    assert {p.name for p in word.iterdir()} == {'visual2.onnx', 'visual3.onnx'}
    stamps.update({p: p.stat().st_mtime_ns for p in word.iterdir()})
    r16 = home / 'notescope/r16-optical'
    assert len(list(r16.glob('*.onnx'))) == 10
    stamps.update({p: p.stat().st_mtime_ns for p in r16.iterdir()})
    g11 = home / 'notescope/r8-g11'
    assert len(list(g11.glob('*.onnx'))) == 10
    stamps.update({p: p.stat().st_mtime_ns for p in g11.iterdir()})
    # Phase 2: both ends install one shared engine under $NOTESCOPE_HOME/engine/<版本>-<hash>/.
    engine_root = home/'notescope/engine'
    shared = [p for p in engine_root.iterdir() if p.name != 'runtime']
    assert len(shared) == 1 and shared[0].is_dir()
    engine = shared[0]
    kit_engine = {p.name: p.read_bytes() for p in (kit/'engine').iterdir()
                  if p.is_file() and not p.name.startswith('.')}
    digest = hashlib.sha256()
    for name in sorted(kit_engine):
        digest.update(name.encode('utf8')+b'\0'+hashlib.sha256(kit_engine[name]).digest())
    assert engine.name == '1.0.3.6-'+digest.hexdigest()[:16]
    assert {p.name: p.read_bytes() for p in engine.iterdir()
            if p.is_file() and not p.name.startswith('.')} == kit_engine
    # Installed Codex and DSH copies hold the adapter plus engine.json only.
    engine_names = set(kit_engine)
    codex_dirs = [p for p in (home/'notescope/plugins/Codex').iterdir()]
    bundles = list((home/'notescope/plugins/DSH').glob('*/bundle'))
    assert len(codex_dirs) == 1 and len(bundles) == 1
    # The Codex marketplace root keeps the plugin under plugins/notescope.
    codex_plugin = codex_dirs[0]/'plugins'/'notescope'
    assert {p.name for p in codex_plugin.rglob('*') if p.is_file()} == \
        {p.name for p in (kit/'plugins/Codex').rglob('*') if p.is_file()} | \
        {'engine.json', 'runtime.json', 'engine_loader.py'}
    assert (codex_plugin/'engine_loader.py').read_bytes() == kit_engine['engine_loader.py']
    pointers = []
    for folder, pointer in ((codex_dirs[0], codex_plugin/'engine.json'),
                            (bundles[0], bundles[0]/'engine.json')):
        assert not (({p.name for p in folder.rglob('*') if p.is_file()} - {'engine_loader.py'}) & engine_names), \
            'installed adapter must not copy engine modules: '+str(folder)
        data = json.loads(pointer.read_text('utf8'))
        assert Path(data['path']) == engine and data['version'] == '1.0.3.6'
        pointers.append(data)
    assert pointers[0] == pointers[1], 'Codex and DSH must share one engine'
    def layout_stamps():
        kept = {p: p.stat().st_mtime_ns for p in engine_root.rglob('*') if p.is_file()}
        kept.update({p: p.stat().st_mtime_ns for p in (home/'notescope/plugins').rglob('*') if p.is_file()})
        return kept
    layout = layout_stamps()
    run([launcher, 'install', 'both', '--models', '--r61'], home, env)
    assert all(p.stat().st_mtime_ns == n for p, n in stamps.items())
    assert layout == layout_stamps(), 'repeat install must not change engine or plugin files'
    moved = tmp/'移动后的安装文件'
    kit.rename(moved)
    launcher = moved/entry
    # check only verifies; it must not write into the installed tree.
    def snapshot(root):
        return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob('*')}
    before = snapshot(home/'notescope')
    run([launcher, 'check', 'both'], home, env)
    assert snapshot(home/'notescope') == before, 'check must not write'
    for client in ('codex', 'dsh'):
        probe(home, env, client)
    py = home/'notescope/engine/runtime/v1.0.3.6/bin/python'
    run([py, '-B', '-u', moved/'tests/check_open.py'], home, env)
    run([launcher, 'remove', 'both'], home, env)
    assert all(p.stat().st_mtime_ns == n for p, n in stamps.items())
    # remove keeps every installed engine version and the shared runtime venv.
    assert {p.name for p in engine_root.iterdir()} == {engine.name, 'runtime'}
    assert {p.name: p.read_bytes() for p in engine.iterdir() if p.is_file()} == kit_engine
    assert all(p.stat().st_mtime_ns == n for p, n in layout.items() if engine in p.parents)
    assert (engine_root/'runtime/v1.0.3.6/pyvenv.cfg').is_file()
    assert (engine_root/'runtime/v1.0.3.6/bin/python').exists()
    assert not (home/'empty.db').exists()
    assert not list((home/'notescope/plugins').rglob('*.sqlite*'))
    print(system, 'native install, repeat, check, move, media, remove and preservation passed.')


if __name__ == '__main__':
    if not __debug__ or sys.platform not in ('linux', 'darwin'):
        sys.exit('Use normal Python on Linux or macOS.')
    with tempfile.TemporaryDirectory(prefix='notescope-ports-') as tmp:
        test(Path(tmp).resolve())
