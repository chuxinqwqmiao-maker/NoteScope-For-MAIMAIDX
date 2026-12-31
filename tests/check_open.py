"""Offline checks specific to the open model kit. No recording or optimizer is used.
SPDX-License-Identifier: AGPL-3.0-only
"""
from pathlib import Path
import argparse
import csv
import importlib
import json
import os
import subprocess as sp
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'app'), str(ROOT/'training')]
from quickcheck import isolated, VERSION
import manage_models as manager


def layout():
    """The kit ships one shared engine; plugin sources stay adapter-only."""
    engine = ROOT/'engine'
    names = {p.name for p in engine.iterdir() if p.is_file()}
    assert 'notescope_version.py' in names
    # engine_build.py is a build-time helper and engine.json is install-time
    # state with a machine-local absolute path: neither belongs in engine/.
    assert (ROOT/'engine_build.py').is_file() and not (engine/'engine_build.py').exists()
    assert not any(p.name == 'engine.json' for p in ROOT.rglob('engine.json'))
    for folder in ('plugins/Codex', 'plugins/DSH', 'plugins/DSHA', 'plugins/Antigravity'):
        copy = {p.name for p in (ROOT/folder).rglob('*') if p.is_file()}
        assert not copy & names, folder + ' must not copy engine files'
    home = Path(os.environ.get('NOTESCOPE_HOME') or '').expanduser()
    prefix = Path(sys.prefix)
    if home.is_absolute() and prefix.is_relative_to(home):
        # Installed kit: the interpreter lives in the shared engine runtime.
        assert prefix == home/'engine'/'runtime'/('v'+VERSION), prefix
    print('Shared engine layout, adapter-only sources and runtime location checked.')


def child(program, args, cwd, env, answer=b'', expect=0, timeout=180):
    result = sp.run([sys.executable, '-B', '-X', 'utf8', str(program), *map(str, args)],
                    env=env, cwd=cwd, input=answer, capture_output=True, timeout=timeout)
    if (result.returncode == 0) != (expect == 0):
        print((result.stdout+result.stderr).decode('utf8', 'replace')[-2500:])
        raise AssertionError(Path(program).name+' returned '+str(result.returncode))
    return result.stdout.decode('utf8', 'replace')


def tables():
    data = ROOT/'data'
    stats = json.loads((data/'training.json').read_text('utf8'))
    ios = json.loads((data/'network-io.json').read_text('utf8'))
    assert set(stats) == set(ios) == {'judge', *manager.HEADS}
    assert {s['file'] for s in ios.values()} == {n for n in manager.FILES if n.endswith('.onnx')}
    by_class = []
    with (data/'training.csv').open(encoding='utf-8-sig', newline='') as fp:
        summaries = list(csv.DictReader(fp))
    assert len(summaries) == 14
    for row in summaries:
        s = stats[row['model']]
        assert all(str(s[k]) == v for k, v in row.items())
        assert sum(s['record_labels'].values()) == s['items']
        by_class.extend((s['model'], k, v) for k, v in s['record_labels'].items())
    with (data/'label-counts.csv').open(encoding='utf-8-sig', newline='') as fp:
        counts = list(csv.reader(fp))[1:]
    assert sorted(by_class) == sorted((k, name, int(val)) for k, name, val in counts)
    with (data/'evaluation.csv').open(encoding='utf-8-sig', newline='') as fp:
        for row in csv.DictReader(fp):
            for a, b, c in [('pending','notes','pending_rate_pct'),
                            ('confirmed_same_grade','reported_losses','precision_pct'),
                            ('confirmed_same_grade','known_losses','recall_pct')]:
                if row[b]:
                    assert abs(int(row[a])*100/int(row[b])-float(row[c])) < 0.000051
                else:
                    assert row[c] == ''
    print('Training and evaluation aggregates consistent.')


def example_checks(folder, env):
    from PIL import Image, ImageChops
    from make_examples import make
    generated = folder/'synthetic'
    make(generated, portable=True)
    bundled = ROOT/'data/synthetic'
    for tree in (generated, bundled):
        files = [p for p in tree.rglob('*') if p.is_file()]
        assert len(files) == 74 and len([p for p in files if p.suffix == '.png']) == 36
    for p in generated.rglob('*'):
        if not p.is_file():
            continue
        q = bundled/p.relative_to(generated)
        # Font rendering may differ across Pillow/FreeType versions. Strictly compare
        # the checked-in sample set in the reference environment.
        if p.suffix == '.png':
            with Image.open(p) as left, Image.open(q) as right:
                assert left.size == right.size == (180, 140)
                assert ImageChops.difference(left, right).getbbox() is None
        elif p.name != 'manifest.jsonl':
            assert p.read_bytes() == q.read_bytes()
    child('-c', ["from pathlib import Path;import sys;sys.path.insert(0,sys.argv[1]);"
                 "import studio;studio.check_split(Path.cwd())", ROOT/'engine'], bundled, env)
    print('Synthetic pixels, labels, checksums and train/val groups checked.')


def activation(folder, env):
    where = folder/'notescope/models'
    assert Path(env['USERPROFILE']) == Path(env['HOME']) == folder
    # Validate the home returned by the same interpreter before allowing the test to write.
    child('-c', ['from pathlib import Path;import sys;assert Path.home().resolve()==Path(sys.argv[1])',
                 folder], folder, env)
    script = ROOT/'manage_models.py'
    child(script, ['enable'], folder, env, b'n\n')
    assert not where.exists()
    child(script, ['enable'], folder, env, b'Y\n')
    manager.verify(where)
    r8 = folder/'notescope/r8-g11'
    group = manager.r8_runtime()
    assert {p.name for p in r8.iterdir()} == set(group.WEIGHTS)
    for name in group.WEIGHTS:
        group.payload(r8,name)
    before8 = {p.name:p.stat().st_mtime_ns for p in r8.iterdir()}
    r16 = folder/'notescope/r16-optical'
    opt = manager.r16_runtime()
    assert {p.name for p in r16.iterdir()} == set(opt.WEIGHTS)
    for name in opt.WEIGHTS:
        opt.payload(r16,name)
    before16 = {p.name:p.stat().st_mtime_ns for p in r16.iterdir()}
    before = {p.name: p.stat().st_mtime_ns for p in where.iterdir()}
    child(script, ['enable'], folder, env, b'Y\n')
    assert before == {p.name: p.stat().st_mtime_ns for p in where.iterdir()}
    assert before8 == {p.name:p.stat().st_mtime_ns for p in r8.iterdir()}
    assert before16 == {p.name:p.stat().st_mtime_ns for p in r16.iterdir()}
    word = folder/'notescope/r6.1'
    child(script, ['enable-r61'], folder, env, b'n\n')
    assert not word.exists()
    child(script, ['enable-r61'], folder, env, b'Y\n')
    manager.verify_words(word)
    stamps = {f.name:f.stat().st_mtime_ns for f in word.iterdir()}
    child(script, ['enable-r61'], folder, env, b'Y\n')
    assert stamps == {f.name:f.stat().st_mtime_ns for f in word.iterdir()}
    (word/'local-only').write_text('keep',encoding='ascii')
    child(script, ['enable-r61'], folder, env, b'Y\n', expect=1)
    assert (word/'local-only').read_text('ascii') == 'keep'
    word.rename(folder/'original-word')
    child(script, ['enable-r61'], folder, env, b'Y\n')
    manager.verify_words(word)
    assert before == {p.name:p.stat().st_mtime_ns for p in where.iterdir()}
    marker = where/'judge.bundle.json'
    marker.write_text('existing file to preserve', encoding='ascii')
    child(script, ['enable'], folder, env, b'Y\n', expect=1)
    assert marker.read_text('ascii') == 'existing file to preserve'
    assert not Path(env['NOTESCOPE_LIBRARY']).exists()
    print('Cancellation, activation, repeat and collision protection checked inside a temporary home.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training', action='store_true', help='also check PyTorch, recipes and detector input')
    args = p.parse_args()
    if not __debug__:
        sys.exit('Run without -O to check all assertions.')
    layout()
    manager.verify(ROOT/'models')
    manager.verify_supplement()
    tables()
    with tempfile.TemporaryDirectory(prefix='notescope-kit-') as tmp:
        home = Path(tmp).resolve()
        env = isolated(home, ROOT/'models')
        env.update(YOLO_CONFIG_DIR=str(home/'yolo'), YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                   WANDB_MODE='disabled', TORCH_HOME=str(home/'torch'), CUDA_VISIBLE_DEVICES='')
        env['NOTESCOPE_R61_MODELS']=str(home/'notescope/r6.1')
        example_checks(home, env)
        activation(home, env)
        child(ROOT/'supplements/r8/verify.py', [], home, env)
        print('R8 G11 CPU and numeric parameters passed.')
        child(ROOT/'supplements/r16/verify.py', [], home, env)
        public=ROOT/'supplements/r6.1'
        child(public/'test_r61.py', [], home, env)
        print('R6.1 CPU, geometry, masked inputs, two-view agreement and file protection passed.')
        for client in ('Codex', 'DSH'):
            output = child(ROOT/'tests/media.py', [client], ROOT/'app'/client, env)
            print(output.strip())
        # Exercise the portable bridges in throwaway profiles without a cloud account.
        print(child(ROOT/'app/clients/tests/verify.py', ['--models', ROOT, '--media'],
                    ROOT, env, timeout=540).strip())
        if args.training:
            for script, argv in [('tests/training_checks.py', []),
                                 ('training/parameters.py', []),
                                 ('training/adapt_detector.py', [ROOT/'data/synthetic'])]:
                output = child(ROOT/script, argv, home, env)
                print(output.strip())
    print('Open kit checks passed.')


if __name__ == '__main__':
    main()
