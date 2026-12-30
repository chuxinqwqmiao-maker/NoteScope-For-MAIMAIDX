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
        base = pack_release.ENGINE
        self.assertIn('core.CALIBRATION_SCHEMA', (base/'studio.py').read_text('utf8'))
        self.assertIn('app_version=core.APP_VERSION', (base/'calibrate.py').read_text('utf8'))

    def test_dsh_tool_manifest(self):
        # Exercise the installer's exact tool set, the shared engine install
        # and the adapter-only bundle layout in one throwaway home.
        import json
        import os
        entry = pack_release.ROOT/'DSH'/'dsh'
        script = ('import sys;sys.path.insert(0,sys.argv[2]);'
                  'import engine_build,setup_dsh as d;'
                  'home=d.Path(sys.argv[1]);'
                  'engine=engine_build.install(home);'
                  'd.set_engine(engine);d.APP=home;'
                  'dest=d.build([]);d.verify(dest);print(dest)')
        with tempfile.TemporaryDirectory(prefix='NoteScope adapter ') as path:
            env = dict(os.environ)
            for key in ('HOME','USERPROFILE','APPDATA','LOCALAPPDATA','DSH_HOME','CODEX_HOME',
                        'NOTESCOPE_HOME','NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY','NOTESCOPE_JUDGE_MODEL',
                        'NOTESCOPE_DX_MODEL','NOTESCOPE_R61_MODELS','NOTESCOPE_R8_MODELS','NOTESCOPE_R16_MODELS'):
                env[key] = str(Path(path)/key.lower())
            env.update(NOTESCOPE_DEVICE='cpu', PYTHONDONTWRITEBYTECODE='1')
            def install():
                done = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', script,
                                       env['NOTESCOPE_HOME'], str(pack_release.PROJECT)],
                                      cwd=entry, env=env, timeout=90,
                                      capture_output=True, check=True)
                return Path(done.stdout.decode('utf8').splitlines()[-1])
            dest = install()
            self.assertFalse(Path(env['NOTESCOPE_LIBRARY']).exists())
            # The engine lives once under $NOTESCOPE_HOME/engine/<版本>-<hash>/.
            engine = Path(env['NOTESCOPE_HOME'])/'engine'
            expected = pack_release.engine_version()+'-'+pack_release.engine_ident(pack_release.engine_files())
            self.assertEqual([p.name for p in engine.iterdir()], [expected])
            engine_modules = {p.name for p in (engine/expected).iterdir() if p.is_file()}
            self.assertIn('notescope_version.py', engine_modules)
            self.assertIn('engine_loader.py', engine_modules)
            # The installed bundle carries the adapter and the pointer only.
            names = {p.name for p in dest.iterdir()}
            self.assertEqual(names, {'engine.json', 'dsh_server.py', 'package.json', 'command.mjs',
                                     'workers.mjs', 'paths.mjs', 'LICENSE', 'runtime.json',
                                     'engine_loader.py', 'cordis.patch.yml'})
            self.assertFalse((names - {'engine_loader.py'}) & engine_modules,
                             'DSH bundle 不得包含 engine 模块')
            self.assertEqual((dest/'engine_loader.py').read_bytes(),
                             (engine/expected/'engine_loader.py').read_bytes())
            pointer = json.loads((dest/'engine.json').read_text('utf8'))
            self.assertEqual(Path(pointer['path']), (engine/expected).resolve())
            self.assertEqual((pointer['version'], pointer['id']),
                             (pack_release.engine_version(), expected))
            def stamps():
                return {p: p.stat().st_mtime_ns for p in engine.rglob('*') if p.is_file()} | \
                       {p: p.stat().st_mtime_ns for p in dest.iterdir()}
            before = stamps()
            self.assertEqual(install(), dest)
            self.assertEqual(stamps(), before)

    def test_posix_runtime_location(self):
        import os
        ports = pack_release.PROJECT/'ports'
        with tempfile.TemporaryDirectory(prefix='NoteScope posix ') as path:
            env = dict(os.environ, NOTESCOPE_HOME=str(Path(path)/'notescope_home'))
            done = subprocess.run(
                [sys.executable, '-B', '-X', 'utf8', '-c',
                 'import sys;sys.path.insert(0,sys.argv[1]);import install;'
                 'from notescope_version import VERSION;print(install.PY_ENV)',
                 str(ports)],
                cwd=ports, env=env, capture_output=True, timeout=60, check=True)
            home = Path(env['NOTESCOPE_HOME'])
            self.assertEqual(done.stdout.decode('utf8').strip(),
                             str(home/'engine'/'runtime'/('v'+pack_release.engine_version())))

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
            for name in ('private.db', 'app/Codex/.env', 'app/DSH/dsh/preview.jpg',
                         'plugins/Codex/extra.py', 'plugins/Codex/secret.json', 'plugins/DSH/extra.py'):
                (repo / name).write_bytes(b'dummy unpublished content')
            second = folder / 'rebuilt'
            cmd = [sys.executable, '-B', '-X', 'utf8', str(repo/'app/pack_release.py'), str(second)]
            subprocess.run(cmd, cwd=repo, check=True)
            def digest(directory):
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
            self.assertEqual(digest(first), digest(second))
            (second / 'notes.txt').write_text('keep me', 'utf8')
            with self.assertRaises(ValueError):
                pack_release.build(second, v)
            self.assertEqual((second / 'notes.txt').read_text('utf8'), 'keep me')
            (repo/'app/README.md').write_text((repo/'app/README.md').read_text('utf8')+'x'*200, 'utf8')
            blocked = folder/'blocked'
            result = subprocess.run(cmd[:-1]+[str(blocked)], cwd=repo, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(blocked.exists())


if __name__ == '__main__':
    unittest.main()
