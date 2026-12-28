"""Platform defaults and single-purpose overrides for NoteScope user data."""
import contextlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'plugins' / 'notescope'))
import notescope_paths as paths

KEYS = ('NOTESCOPE_HOME', 'NOTESCOPE_TASK_HOME', 'NOTESCOPE_LIBRARY', 'NOTESCOPE_CHARTS',
        'NOTESCOPE_JUDGE_MODEL', 'NOTESCOPE_DX_MODEL', 'NOTESCOPE_R8_MODELS',
        'NOTESCOPE_R61_MODELS', 'XDG_DATA_HOME', 'LOCALAPPDATA', 'HOME', 'USERPROFILE')


@contextlib.contextmanager
def environment(platform, **values):
    with patch.dict(os.environ, {}, clear=False), patch.object(sys, 'platform', platform):
        for key in KEYS:
            os.environ.pop(key, None)
        os.environ.update(values)
        if 'HOME' in values and 'USERPROFILE' not in values:
            os.environ['USERPROFILE'] = values['HOME']
        if 'USERPROFILE' in values and 'HOME' not in values:
            os.environ['HOME'] = values['USERPROFILE']
        yield


class Paths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_linux_data_home(self):
        with environment('linux', HOME=str(self.root)):
            self.assertEqual(paths.home(), self.root / '.local' / 'share' / 'notescope')
        with environment('linux', HOME=str(self.root), XDG_DATA_HOME=str(self.root / 'xdg')):
            self.assertEqual(paths.home(), self.root / 'xdg' / 'notescope')
        with environment('linux', HOME=str(self.root), XDG_DATA_HOME='relative'):
            self.assertEqual(paths.home(), self.root / '.local' / 'share' / 'notescope')

    def test_macos_and_windows_defaults(self):
        with environment('darwin', HOME=str(self.root)):
            self.assertEqual(paths.home(),
                             self.root / 'Library' / 'Application Support' / 'notescope')
        with environment('win32', HOME=str(self.root), LOCALAPPDATA=str(self.root / 'Local')):
            self.assertEqual(paths.home(), self.root / 'Local' / 'notescope')
        with environment('win32', HOME=str(self.root)):
            self.assertEqual(paths.home(),
                             self.root / 'AppData' / 'Local' / 'notescope')

    def test_home_override(self):
        custom = self.root / 'custom'
        with environment('linux', HOME=str(self.root), NOTESCOPE_HOME=str(custom)):
            self.assertEqual(paths.home(), custom)
            self.assertEqual(paths.usage(), custom / 'usage')
            self.assertEqual(paths.usage_refs(), custom / 'usage' / 'refs')
            self.assertEqual(paths.task_home('DSH'), custom / 'tasks' / 'dsh')
            self.assertEqual(paths.models(), custom / 'models')
            self.assertEqual(paths.judge_model(), custom / 'models' / 'judge.onnx')
            self.assertEqual(paths.dx_model(), custom / 'models' / 'dx-simple.npz')
            self.assertEqual(paths.charts(), custom / 'charts')
            self.assertEqual(paths.library(), custom / 'practice.sqlite3')
            self.assertEqual(paths.r8_models(), custom / 'r8-g11')
            self.assertEqual(paths.r61_models(), custom / 'r6.1')

    def test_task_home_only_moves_tasks(self):
        data = self.root / 'data'
        tasks = self.root / 'tasks'
        with environment('linux', HOME=str(self.root), NOTESCOPE_HOME=str(data),
                         NOTESCOPE_TASK_HOME=str(tasks)):
            self.assertEqual(paths.home(), data)
            self.assertEqual(paths.task_home('DSH'), tasks / 'dsh')
            self.assertEqual(paths.task_home('Codex'), tasks / 'codex')
            self.assertEqual(paths.usage(), data / 'usage')

    def test_individual_overrides(self):
        charts = self.root / 'charts'
        library = self.root / 'library.db'
        judge = self.root / 'judge.onnx'
        dx = self.root / 'dx.npz'
        r8 = self.root / 'r8'
        r61 = self.root / 'r61'
        with environment('linux', HOME=str(self.root), NOTESCOPE_CHARTS=str(charts),
                         NOTESCOPE_LIBRARY=str(library), NOTESCOPE_JUDGE_MODEL=str(judge),
                         NOTESCOPE_DX_MODEL=str(dx), NOTESCOPE_R8_MODELS=str(r8),
                         NOTESCOPE_R61_MODELS=str(r61)):
            self.assertEqual(paths.charts(), charts)
            self.assertEqual(paths.library(), library)
            self.assertEqual(paths.judge_model(), judge)
            self.assertEqual(paths.dx_model(), dx)
            self.assertEqual(paths.r8_models(), r8)
            self.assertEqual(paths.r61_models(), r61)
        with environment('linux', HOME=str(self.root), NOTESCOPE_R8_MODELS='off',
                         NOTESCOPE_R61_MODELS='disabled'):
            self.assertIsNone(paths.r8_models())
            self.assertIsNone(paths.r61_models())

    def test_legacy_home_fallback_when_new_is_empty(self):
        with environment('linux', HOME=str(self.root)):
            legacy = self.root / '.notescope'
            legacy.mkdir()
            (legacy / 'marker').write_text('old', 'utf8')
            self.assertEqual(paths.home(), legacy)
            (self.root / '.local' / 'share' / 'notescope').mkdir(parents=True)
            self.assertEqual(paths.home(), legacy)

    def test_new_data_wins_when_legacy_is_empty(self):
        with environment('linux', HOME=str(self.root)):
            new = self.root / '.local' / 'share' / 'notescope'
            new.mkdir(parents=True)
            (new / 'marker').write_text('new', 'utf8')
            (self.root / '.notescope').mkdir()
            self.assertEqual(paths.home(), new)

    def test_both_data_requires_explicit_home(self):
        with environment('linux', HOME=str(self.root)):
            legacy = self.root / '.notescope'
            new = self.root / '.local' / 'share' / 'notescope'
            legacy.mkdir()
            new.mkdir(parents=True)
            (legacy / 'old').write_text('old', 'utf8')
            (new / 'new').write_text('new', 'utf8')
            with self.assertRaisesRegex(RuntimeError, 'NOTESCOPE_HOME'):
                paths.home()
            os.environ['NOTESCOPE_HOME'] = str(self.root / 'custom')
            self.assertEqual(paths.home(), self.root / 'custom')

    def test_empty_folders_and_system_files_do_not_count_as_data(self):
        with environment('linux', HOME=str(self.root)):
            old = self.root / '.notescope'
            old.mkdir()
            (old / 'models').mkdir()
            (old / 'models' / 'marker').write_text('old', 'utf8')
            new = self.root / '.local' / 'share' / 'notescope'
            (new / 'tasks' / 'dsh').mkdir(parents=True)
            (new / 'Desktop.ini').write_text('system', 'utf8')
            (new / 'tasks' / 'Thumbs.db').write_text('system', 'utf8')
            (new / 'tasks' / '.DS_Store').write_text('system', 'utf8')
            (new / '.directory').write_text('system', 'utf8')
            self.assertEqual(paths.home(), old)
            (new / 'unknown.bin').write_text('new', 'utf8')
            with self.assertRaisesRegex(RuntimeError, 'NOTESCOPE_HOME'):
                paths.home()


if __name__ == '__main__':
    unittest.main()
