"""Create the two POSIX v1.0.1.5 kits using only the audited public manifest.
SPDX-License-Identifier: AGPL-3.0-only
"""
import argparse
import gzip
from hashlib import sha256
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pack_open

PREFIX = 'NoteScope-v1.0.1.5-Open-'
SUMS = 'SHA256SUMS-macOS-Linux.txt'
FORMATS = {'macOS': ('.zip', 'install.command'), 'Linux': ('.tar.gz', 'install.sh')}


def contents(system):
    checked = pack_open.verified_files()
    checked.pop(pack_open.LIST)
    # These .cmd files are source inputs for the standalone diagnostic builders.
    # Keep them as non-executable data so an unpacked Unix kit still verifies.
    diagnostics = {'app/clients/check/Check-Codex.cmd', 'tools/dual_check/Check.cmd', 'app/clients/cards/Enable-Cards.cmd'}
    pack_open.check(diagnostics <= checked.keys(), 'Missing diagnostic build input')
    launchers = [n for n in checked if n.lower().endswith('.cmd') and n not in diagnostics]
    for name in (*launchers, 'install.sh', 'install.command'):
        checked.pop(name, None)
    launcher = FORMATS[system][1]
    checked[launcher] = checked['ports/install.sh']
    if not checked[launcher].startswith(b'#!/bin/sh\n') or b'\r' in checked[launcher]:
        raise ValueError('The launcher requires Unix line endings')
    digest = ''.join(sha256(checked[n]).hexdigest() + '  ' + n + '\n' for n in sorted(checked))
    checked[pack_open.LIST] = digest.encode('utf8')
    return checked


def inspect(archive, system, files):
    wanted = {PREFIX + system + '/' + name: data for name, data in files.items()}
    launcher = PREFIX + system + '/' + FORMATS[system][1]
    if system == 'macOS':
        with zipfile.ZipFile(archive) as z:
            pack_open.check(sorted(z.namelist()) == sorted(wanted), 'Unexpected zip entry')
            for info in z.infolist():
                pack_open.check(info.create_system == 3 and
                                info.external_attr >> 16 == (0o100755 if info.filename == launcher else 0o100644)
                                and z.read(info) == wanted[info.filename], 'Invalid file ' + info.filename)
    else:
        with tarfile.open(archive, 'r:gz') as t:
            pack_open.check(sorted(t.getnames()) == sorted(wanted), 'Unexpected tar entry')
            for info in t:
                pack_open.check(info.isreg() and info.mode == (0o755 if info.name == launcher else 0o644)
                                and t.extractfile(info).read() == wanted[info.name], 'Invalid file ' + info.name)


def create(output, system):
    files = contents(system)
    ext, launcher = FORMATS[system]
    archive = output/(PREFIX + system + ext)
    prefix = PREFIX + system + '/'
    if system == 'macOS':
        with zipfile.ZipFile(archive, 'x') as z:
            for name in sorted(files):
                info = zipfile.ZipInfo(prefix + name, date_time=(2026, 12, 24, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (0o100755 if name == launcher else 0o100644) << 16
                z.writestr(info, files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    else:
        with archive.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw,
                                                      compresslevel=6, mtime=0) as gz:
            with tarfile.open(mode='w', fileobj=gz, format=tarfile.GNU_FORMAT) as tar:
                for name in sorted(files):
                    info = tarfile.TarInfo(prefix + name)
                    info.mode = 0o755 if name == launcher else 0o644
                    info.size = len(files[name])
                    tar.addfile(info, io.BytesIO(files[name]))
    inspect(archive, system, files)
    print(system, len(files), 'files. Manifest SHA-256', sha256(files[pack_open.LIST]).hexdigest(), flush=True)
    return archive


def build(output):
    output = output.absolute()
    pack_open.check(not output.exists() and output.resolve() == output, 'Use a new, non-redirected directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'kits'
        stage.mkdir()
        sums = []
        for system in FORMATS:
            path = create(stage, system)
            sums.append(sha256(path.read_bytes()).hexdigest()+'  '+path.name+'\n')
        (stage/SUMS).write_text(''.join(sums), 'ascii', newline='\n')
        pack_open.check(not output.exists(), 'Output path changed during build')
        stage.rename(output)
    print(''.join(sums), end='')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='new output directory')
    build(p.parse_args().output)
