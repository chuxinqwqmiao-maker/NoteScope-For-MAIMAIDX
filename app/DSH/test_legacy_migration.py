"""Migrate legacy DSH/Codex task and usage data into the NoteScope home."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'plugins' / 'notescope'))
import legacy_migration as legacy
import session_store


class LegacyMigration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.data = self.root / 'data'
        self.dsh = self.root / 'dsh'
        self.codex = self.root / 'codex'
        self.env = patch.dict(os.environ, HOME=str(self.data), USERPROFILE=str(self.data),
                              DSH_HOME=str(self.dsh), CODEX_HOME=str(self.codex))
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop('NOTESCOPE_TASK_HOME', None)

    def put(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf8')
        return path

    def test_moves_legacy_tasks_and_usage(self):
        dsh_task = self.put(self.dsh / 'notescope' / 'tasks' / 'one' / 'task.json', 'dsh')
        codex_task = self.put(self.codex / 'notescope' / 'tasks' / 'two' / 'task.json', 'codex')
        usage = self.put(self.dsh / 'notescope' / 'usage' / 'meter.json', 'usage')
        refs = self.put(self.dsh / 'notescope' / 'usage' / 'refs' / 'ref.json', 'ref')
        target = self.data / '.notescope'
        self.assertEqual(legacy.tasks_root('DSH'), target / 'tasks' / 'dsh')
        self.assertEqual(session_store.root('Codex'), target / 'tasks' / 'codex')
        self.assertEqual(legacy.usage_root(), target / 'usage')
        self.assertEqual((target / 'tasks' / 'dsh' / 'one' / 'task.json').read_text('utf8'), 'dsh')
        self.assertEqual((target / 'tasks' / 'codex' / 'two' / 'task.json').read_text('utf8'), 'codex')
        self.assertEqual((target / 'usage' / 'meter.json').read_text('utf8'), 'usage')
        self.assertEqual((target / 'usage' / 'refs' / 'ref.json').read_text('utf8'), 'ref')
        for path in (dsh_task, codex_task, usage, refs):
            self.assertFalse(path.exists())
        self.assertEqual(legacy.tasks_root('DSH'), target / 'tasks' / 'dsh')
        self.assertEqual(legacy.usage_root(), target / 'usage')

    def test_conflicting_entries_are_kept(self):
        target = self.data / '.notescope' / 'tasks' / 'dsh' / 'same'
        old = self.put(self.dsh / 'notescope' / 'tasks' / 'same' / 'task.json', 'old')
        extra = self.put(self.dsh / 'notescope' / 'tasks' / 'same' / 'extra.json', 'extra')
        self.put(target / 'task.json', 'new')
        self.assertEqual(legacy.tasks_root('DSH'), target.parent)
        self.assertEqual((target / 'task.json').read_text('utf8'), 'new')
        self.assertEqual((target / 'extra.json').read_text('utf8'), 'extra')
        self.assertEqual(old.read_text('utf8'), 'old')
        self.assertFalse(extra.exists())

    def test_task_home_override_skips_task_migration(self):
        old = self.put(self.dsh / 'notescope' / 'tasks' / 'one' / 'task.json', 'old')
        usage = self.put(self.dsh / 'notescope' / 'usage' / 'meter.json', 'usage')
        os.environ['NOTESCOPE_TASK_HOME'] = str(self.root / 'custom')
        self.assertEqual(legacy.tasks_root('DSH'), self.root / 'custom' / 'dsh')
        self.assertTrue(old.exists())
        self.assertEqual(legacy.usage_root(), self.data / '.notescope' / 'usage')
        self.assertEqual((self.data / '.notescope' / 'usage' / 'meter.json').read_text('utf8'), 'usage')
        self.assertFalse(usage.exists())


if __name__ == '__main__':
    unittest.main()
