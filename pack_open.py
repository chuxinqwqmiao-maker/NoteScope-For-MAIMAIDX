"""Build or verify the pinned complete NoteScope v1.0.3.6 distribution.
Only paths on this release's reviewed file list can be included.
SPDX-License-Identifier: AGPL-3.0-only
"""
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import argparse
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
FOLDER = 'NoteScope-v1.0.3.6-Open'
LIST = 'MANIFEST.sha256'
NAME = FOLDER+'-Windows.zip'


def check(value, reason):
    if not value:
        raise ValueError(reason)


def verified_files():
    manifest = ROOT/LIST
    check(manifest.is_file() and manifest.resolve() == manifest, 'Missing or redirected manifest')
    payload = manifest.read_bytes()
    items = {LIST: payload}
    used = {LIST.casefold()}
    for line in payload.decode('utf8').splitlines():
        digest, sep, name = line.partition('  ')
        entry = PurePosixPath(name)
        check(sep and re.fullmatch('[0-9a-f]{64}', digest) and name == entry.as_posix()
              and not entry.is_absolute() and entry.name and '..' not in entry.parts
              and not any(ch in name for ch in ':\\\0') and '.git' not in entry.parts
              and name.casefold() not in used, 'Invalid or repeated manifest entry')
        used.add(name.casefold())
        path = ROOT/entry
        check(path.is_file() and path.resolve() == path and path.is_relative_to(ROOT),
              'Missing or redirected '+name)
        raw = path.read_bytes()
        check(sha256(raw).hexdigest() == digest, 'Unexpected bytes in '+name)
        items[name] = raw
    check(all(n in items for n in ['app/quickcheck.py', 'app/LICENSE', 'LICENSE', 'README.md',
                                   'README.html', 'training/parameters.py', 'models/judge.onnx',
                                   'models/judge.bundle.json', 'models/dx-simple.npz',
                                   'engine/notescope_version.py', 'engine/notescope_paths.py',
                                   'engine/studio.py', 'app/Codex/.agents/plugins/marketplace.json',
                                   'plugins/DSH/package.json', 'plugins/Codex/.codex-plugin/plugin.json']),
          'Required item missing')
    check(sum(n.startswith('models/') and n.endswith('.onnx') for n in items) == 14,
          'Expected 14 base ONNX files')
    check(sum(n.endswith('.onnx') for n in items) == 53, 'Expected 53 ONNX files in total')
    r16 = 'supplements/r16/'
    required = {r16+kind+'/'+stem+str(i)+'.onnx' for kind, stems in (
            ('models', ('hue','veto','late','moving','rail')), ('research', ('top','tally')))
            for stem in stems for i in (0,1)}
    check({n for n in items if n.startswith(r16) and n.endswith('.onnx')}==required
          and all(r16+n in items for n in ('networks.json','README.md','verify.py','MANIFEST.sha256')),
          'Incomplete R16 optical set')
    r8 = 'supplements/r8/'
    for category, suffix in [('models','.onnx'),('parameters','.npz')]:
        expected = {r8+category+'/'+s+'-'+str(k)+suffix for s in
                    ('anchors','field','lesson','passage','relay') for k in (0,1)}
        check({n for n in items if n.startswith(r8+category+'/')} == expected, 'Incomplete R8 set')
    check(all(r8+k in items for k in ('README.md','networks.json','r8.py','verify.py','MANIFEST.sha256')),
          'Missing R8 sources or model card')
    index = 'supplements/r6.1/'
    check(sum(n.startswith(index+'models/') and n.endswith('.onnx') for n in items) == 15,
          'Expected 15 R6.1 networks')
    check(sum(n.startswith(index+'parameters/') and n.endswith('.npz') for n in items) == 15,
          'Expected 15 editable R6.1 networks')
    check(all(index+n in items for n in ('README.md', 'networks.json', 'MANIFEST.sha256',
          'test_r61.py', 'word_review.py', 'APP-LICENSE', 'LICENSE', 'r61.py', 'adapt.py')),
          'Incomplete R6.1 release')
    check(items['engine/r61_review.py'] == items[index+'word_review.py'],
          'R6.1 runtime mismatch')
    check(all(items[n] == items['notescope_paths.py'] for n in (
              'engine/notescope_paths.py',
              'supplements/r6.1/notescope_paths.py',
              'app/clients/runtime/notescope_paths.py',
              'app/clients/cards/notescope_paths.py')),
          'Inconsistent Python path resolver copy')
    check(items['plugins/DSH/paths.mjs'] == items['app/clients/runtime/paths.mjs'],
          'Inconsistent JS path resolver copy')
    check(sum(n.startswith('training/parameters/') and n.endswith('.npz') for n in items) == 14,
          'Expected 14 parameter files')
    engine_modules = ('button_rim.py', 'rim_alignment.py', 'sight.py', 'closeup.py', 'song_match.py', 'test_prep.py', 'chart_source.py', 'dual_review.py', 'r61_review.py', 'r8_review.py', 'r16_review.py', 'optical_evidence.py', 'export_dir.py', 'pending_review.py', 'tail_feedback.py', 'sequence_review.py', 'slide_review.py', 'neural.py')
    check(all('engine/'+path in items for path in engine_modules),
          'Missing shared engine module')
    check(all(sorted(n for n in items if n.rsplit('/', 1)[-1] == path) == ['engine/'+path]
              for path in engine_modules), 'Duplicate engine module outside engine')
    # Phase 2: one shared engine, adapter-only plugin sources, no machine state.
    engine_names = {n.rsplit('/', 1)[-1] for n in items if n.startswith('engine/')}
    adapters = tuple('plugins/'+name+'/' for name in ('Codex', 'DSH', 'DSHA', 'Antigravity'))
    check(not [n for n in items if n.startswith(adapters) and n.rsplit('/', 1)[-1] in engine_names],
          'Adapter source duplicates an engine file')
    check(not any(PurePosixPath(n).name == 'engine.json' for n in items),
          'Install-time engine.json must not ship')
    check(sorted(n for n in items if n.rsplit('/', 1)[-1] == 'engine_build.py') == ['engine_build.py'],
          'Build-time engine helper must stay at the repository root')
    check(not any(n.startswith('engine/__pycache__/') for n in items),
          'engine must not ship __pycache__')
    check(all('tools/dual_check/'+n in items for n in (
            'build_check.py','check.py','Check.cmd','README.md','NoteScope-Check-Review.html'))
          and 'tests/verify_dual_synthetic.py' in items and 'tests/verify_tail_synthetic.py' in items, 'Missing dual review checks')
    check(all('app/clients/cards/'+f in items for f in ('build_cards.py','enable_cards.py','README.md','Enable-Cards.cmd','START-HERE.txt')),
          'Missing title reader code or documentation')
    return items


def write(output):
    files = verified_files()
    print(len(files), 'verified release files, 53 ONNX models (14 base + 10 R8 + 14 R16 + 15 R6.1) and DX parameters.')
    if output is None:
        return
    output = output.absolute()
    check(not output.exists() and output.resolve() == output,
          'Please choose a new, non-redirected output directory')
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='notescope-open-') as tmp:
        stage = Path(tmp)/'release'
        stage.mkdir()
        dest = stage/NAME
        with ZipFile(dest, 'x') as z:
            for key in sorted(files):
                info = ZipInfo(FOLDER+'/'+key, date_time=(2026, 12, 23, 0, 0, 0))
                info.create_system = 0
                info.external_attr = 32
                z.writestr(info, files[key], compress_type=ZIP_DEFLATED, compresslevel=6)
        with ZipFile(dest) as z:
            check(not z.testzip() and len(z.infolist()) == len(files), 'Archive check failed')
            for name, data in files.items():
                check(z.read(FOLDER+'/'+name) == data, 'Archive mismatch in '+name)
        checksum = sha256(dest.read_bytes()).hexdigest()
        (stage/'SHA256SUMS.txt').write_text(checksum+'  '+NAME+'\n', encoding='ascii', newline='\n')
        check(not output.exists(), 'Output appeared during verification')
        stage.rename(output)
    print(checksum, NAME)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, nargs='?', help='new directory, omit to verify only')
    args = p.parse_args()
    try:
        write(args.output)
    except (ValueError, OSError) as error:
        sys.exit('Verification failed. '+str(error))
