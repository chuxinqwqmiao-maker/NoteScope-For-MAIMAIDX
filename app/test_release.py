"""Publication checks, including a clean rebuild with unrelated private-looking fixtures."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import pack_release
import quickcheck


class PublicBuild(unittest.TestCase):
    def test_version_and_old_records(self):
        v = pack_release.version()
        self.assertEqual(v, quickcheck.VERSION)
        for client in pack_release.ADAPTERS:
            base = pack_release.ROOT / client / 'plugins' / 'notescope'
            self.assertIn('core.CALIBRATION_SCHEMA', (base/'studio.py').read_text('utf8'))
            self.assertIn('app_version=core.APP_VERSION', (base/'calibrate.py').read_text('utf8'))

    def test_dsh_tool_manifest(self):
        # Exercise the installer's exact tool set, not only the source server.
        import os
        entry = pack_release.ROOT/'DSH'/'dsh'
        with tempfile.TemporaryDirectory(prefix='NoteScope adapter ') as path:
            env = dict(os.environ)
            for key in ('HOME','USERPROFILE','APPDATA','LOCALAPPDATA','DSH_HOME','CODEX_HOME',
                        'NOTESCOPE_HOME','NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY','NOTESCOPE_JUDGE_MODEL',
                        'NOTESCOPE_DX_MODEL','NOTESCOPE_R61_MODELS','NOTESCOPE_R8_MODELS','NOTESCOPE_R16_MODELS'):
                env[key] = str(Path(path)/key.lower())
            env.update(NOTESCOPE_DEVICE='cpu', PYTHONDONTWRITEBYTECODE='1')
            subprocess.run([sys.executable,'-B','-X','utf8','-c',
                            'import setup_dsh as d,sys;d.APP=d.Path(sys.argv[1]);d.verify(d.build([]))',
                            path], cwd=entry, env=env, timeout=90, check=True)
            self.assertFalse(Path(env['NOTESCOPE_LIBRARY']).exists())

    def test_invalid_members(self):
        for path in ('../out.txt', 'C:'+'/x.txt', r'..\escape.txt', 'db.sqlite3', 'db.sqlite3-wal',
                     'private.age', 'picture.png', 'picture.jpeg', 'weights.onnx', 'array.npz',
                     'test.avi', '.env', 'unreviewed.b64', 'bad\x00.txt', 'media.zip'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                pack_release.audit(path, b'example')
        for value in ('C:'+'/Users/'+'fake/media', 'X:'+'/personal/work',
                      '{"api_'+'key":"test-not-a-secret-value"}', 'sk-'+'0'*32, 'x'*144, 'x\x00y',
                      'pass'+'word="this is a dummy example"'):
            with self.assertRaises(ValueError):
                pack_release.audit('README.md', value.encode('utf8'))

    def test_release_round_trip(self):
        v = pack_release.version()
        with tempfile.TemporaryDirectory(prefix='NoteScope release ') as temp:
            folder = Path(temp).resolve()
            first = folder / 'v1'
            pack_release.build(first, v)
            with ZipFile(first / f'NoteScope-v{v}-Windows.zip') as archive:
                archive.extractall(folder / 'copy')
            repo = folder / 'copy' / ('NoteScope-v'+v)
            for name in ('private.db', 'Codex/.env', 'DSH/dsh/preview.jpg', 'DSH/plugins/notescope/weights.pt',
                         'Codex/plugins/notescope/extra.py', 'Codex/plugins/notescope/secret.json'):
                (repo / name).write_bytes(b'dummy unpublished content')
            second = folder / 'rebuilt'
            cmd = [sys.executable, '-B', '-X', 'utf8', str(repo/'pack_release.py'), str(second)]
            subprocess.run(cmd, cwd=repo, check=True)
            def digest(directory):
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
            self.assertEqual(digest(first), digest(second))
            (second / 'notes.txt').write_text('keep me', 'utf8')
            with self.assertRaises(ValueError):
                pack_release.build(second, v)
            self.assertEqual((second / 'notes.txt').read_text('utf8'), 'keep me')
            (repo/'README.md').write_text((repo/'README.md').read_text('utf8')+'x'*200, 'utf8')
            blocked = folder/'blocked'
            result = subprocess.run(cmd[:-1]+[str(blocked)], cwd=repo, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(blocked.exists())


if __name__ == '__main__':
    unittest.main()
