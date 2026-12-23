"""Build or verify the pinned complete NoteScope v1.0.0 distribution.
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
FOLDER = 'NoteScope-v1.0.0-Open'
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
                                   'models/judge.bundle.json', 'models/dx-simple.npz']),
          'Required item missing')
    check(sum(name.endswith('.onnx') for name in items) == 14, 'Expected 14 ONNX files')
    check(sum(n.startswith('training/parameters/') and n.endswith('.npz') for n in items) == 14,
          'Expected 14 parameter files')
    return items


def write(output):
    files = verified_files()
    print(len(files), 'verified release files, 14 ONNX models and DX parameters.')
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
