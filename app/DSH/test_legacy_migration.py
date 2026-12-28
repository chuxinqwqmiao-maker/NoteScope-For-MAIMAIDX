"""Migrate legacy DSH/Codex task and usage data into the NoteScope home."""
import hashlib
import json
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
import music_source

HOST = 'DSH' if (ROOT / 'dsh').is_dir() else 'Codex'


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

    def task(self, base, task_id, host, state='running', paused=True, extra=None):
        folder = base / task_id
        folder.mkdir(parents=True, exist_ok=True)
        doc = dict(schema='NoteScope/Task-2', task_id=task_id, host=host, state=state,
                   mode='test', run_id=1, created=0.0, updated_epoch=0.0,
                   signature={}, files={}, media={}, snapshot={'invocation': None})
        if extra:
            doc.update(extra)
        (folder / 'task.json').write_text(json.dumps(doc), 'utf8')
        if paused:
            (folder / 'pause.json').write_text(json.dumps({'task_id': task_id, 'reason': 'test'}), 'utf8')
        return folder, doc

    def crashed_task(self):
        folder = self.root / 'work'
        folder.mkdir()
        video = folder / 'synthetic.mp4'
        video.write_bytes(b'fixture video')
        audio = folder / 'reference.mp3'
        audio.write_bytes(b'fixture audio')
        meta = {'video': str(video), 'duration': 1.0}
        job = {'id': 'review-legacy', 'host': HOST, 'mode_name': 'test', 'm': meta,
               'rows': [], 'at': 0, 'marks': {}, 'pending': set(), 'area': [0, 0, 1, 1],
               'source': music_source.sig(meta), 'bind': 'fixed', 'window': (0., 1.0),
               'project': {'notes': []}, 'closed': True, 'focused': True, 'queue': [],
               'requested': set(), 'verified_ids': set(), 'reviewed_ids': set(),
               'first': {}, 'why': {}, 'final': {}, 'manual_points': {}, 'trace': [],
               'audio_owner': True, 'soundtrack': {'reference': str(audio)}}
        created = session_store.create(job, HOST)
        task = created['task_id']
        session_store.cancel(HOST, task)
        target = session_store.directory(HOST, task)
        legacy_root = legacy.legacy_tasks(HOST)
        legacy_root.mkdir(parents=True, exist_ok=True)
        old = legacy_root / task
        target.rename(old)
        legacy._update_task(old, target, old)
        (old / 'pause.json').unlink()
        return task, meta, old

    def test_listing_is_read_only_and_operation_migrates(self):
        key = '11111111-1111-4111-8111-111111111111'
        folder, _ = self.task(self.dsh / 'notescope' / 'tasks', key, 'DSH')
        items = session_store.list_recent('DSH')
        self.assertEqual([item['task_id'] for item in items], [key])
        self.assertEqual(items[0]['state'], 'paused')
        self.assertTrue(folder.exists())
        self.assertFalse((self.data / '.notescope' / 'tasks' / 'dsh' / key).exists())
        self.assertEqual(session_store.status('DSH', key)['state'], 'paused')
        self.assertTrue(folder.exists())
        target = session_store.directory('DSH', key)
        self.assertEqual(target, self.data / '.notescope' / 'tasks' / 'dsh' / key)
        self.assertTrue((target / 'task.json').is_file())
        self.assertFalse(folder.exists())

    def test_other_hosts_do_not_touch_codex_tasks(self):
        key = '22222222-2222-4222-8222-222222222222'
        folder, _ = self.task(self.codex / 'notescope' / 'tasks', key, 'Codex')
        self.assertEqual(session_store.list_recent('Cursor'), [])
        self.assertEqual(session_store.list_recent('Codex')[0]['task_id'], key)
        self.assertTrue(folder.exists())
        self.assertFalse((self.data / '.notescope' / 'tasks' / 'cursor').exists())

    def test_running_task_stays_in_place(self):
        key = '33333333-3333-4333-8333-333333333333'
        folder, doc = self.task(self.dsh / 'notescope' / 'tasks', key, 'DSH', paused=False)
        self.assertEqual(session_store.list_recent('DSH')[0]['task_id'], key)
        self.assertFalse(legacy.migrate_task('DSH', key))
        self.assertTrue(folder.exists())
        self.assertFalse((self.data / '.notescope' / 'tasks' / 'dsh' / key).exists())
        doc['updated_epoch'] = 1.0
        (folder / 'task.json').write_text(json.dumps(doc), 'utf8')
        self.assertEqual(json.loads((folder / 'task.json').read_text('utf8'))['updated_epoch'], 1.0)

    def test_same_id_conflict_keeps_whole_old_task(self):
        key = '44444444-4444-4444-8444-444444444444'
        old, _ = self.task(self.dsh / 'notescope' / 'tasks', key, 'DSH')
        (old / 'attachment.bin').write_bytes(b'old')
        target = self.data / '.notescope' / 'tasks' / 'dsh' / key
        target.mkdir(parents=True)
        (target / 'task.json').write_text(json.dumps({'task_id': key, 'host': 'DSH', 'state': 'completed'}), 'utf8')
        self.assertEqual(session_store.directory('DSH', key), target)
        self.assertEqual(json.loads((target / 'task.json').read_text('utf8'))['state'], 'completed')
        self.assertFalse((target / 'attachment.bin').exists())
        self.assertEqual((old / 'attachment.bin').read_bytes(), b'old')
        self.assertTrue((old / 'task.json').is_file())

    def test_audio_references_and_checksums_are_updated(self):
        key = '55555555-5555-4555-8555-555555555555'
        folder, _ = self.task(self.dsh / 'notescope' / 'tasks', key, 'DSH')
        audio = folder / 'music.mp3'
        audio.write_bytes(b'audio-data')
        chart = folder / 'chart.txt'
        chart.write_text('chart', 'utf8')
        doc = json.loads((folder / 'task.json').read_text('utf8'))
        old_audio = str(audio.resolve())
        old_identity = [old_audio, audio.stat().st_size, audio.stat().st_mtime_ns]
        doc['media'] = {old_audio: old_identity}
        doc['files'] = {str(chart.resolve()): hashlib.sha256(b'chart').hexdigest()}
        doc['snapshot']['audio_file_id'] = old_identity
        doc['snapshot']['soundtrack'] = {'reference': old_audio}
        doc['snapshot']['reuse_mix'] = str(folder / 'NoteScope.mp4')
        (folder / 'task.json').write_text(json.dumps(doc), 'utf8')
        self.assertTrue(legacy.migrate_task('DSH', key))
        target = self.data / '.notescope' / 'tasks' / 'dsh' / key
        moved = json.loads((target / 'task.json').read_text('utf8'))
        new_audio = str((target / 'music.mp3').resolve())
        new_chart = str((target / 'chart.txt').resolve())
        stat = os.stat(new_audio)
        identity = [new_audio, stat.st_size, stat.st_mtime_ns]
        self.assertEqual(moved['media'], {new_audio: identity})
        self.assertEqual(moved['files'], {new_chart: hashlib.sha256(b'chart').hexdigest()})
        self.assertEqual(moved['snapshot']['soundtrack']['reference'], new_audio)
        self.assertEqual(moved['snapshot']['reuse_mix'], str(target / 'NoteScope.mp4'))
        self.assertEqual(moved['snapshot']['audio_file_id'], identity)

    def test_changed_audio_is_not_migrated_as_valid(self):
        key = '77777777-7777-4777-8777-777777777777'
        folder, _ = self.task(self.dsh / 'notescope' / 'tasks', key, 'DSH')
        audio = folder / 'music.mp3'
        audio.write_bytes(b'audio-data')
        doc = json.loads((folder / 'task.json').read_text('utf8'))
        old = str(audio.resolve())
        identity = [old, audio.stat().st_size, audio.stat().st_mtime_ns]
        doc['media'] = {old: identity}
        doc['snapshot']['audio_file_id'] = identity
        doc['snapshot']['soundtrack'] = {'reference': old}
        (folder / 'task.json').write_text(json.dumps(doc), 'utf8')
        audio.write_bytes(b'half')
        with self.assertRaisesRegex(ValueError, '绑定音源或原成片已变化'):
            session_store.directory('DSH', key)
        self.assertTrue((folder / 'task.json').is_file())
        self.assertFalse((self.data / '.notescope' / 'tasks' / 'dsh' / key).exists())

    def test_task_home_override_skips_task_migration(self):
        key = '66666666-6666-4666-8666-666666666666'
        old, _ = self.task(self.dsh / 'notescope' / 'tasks', key, 'DSH')
        os.environ['NOTESCOPE_TASK_HOME'] = str(self.root / 'custom')
        self.assertEqual(legacy.tasks_root('DSH'), self.root / 'custom' / 'dsh')
        self.assertFalse(legacy.migrate_task('DSH', key))
        self.assertTrue(old.exists())

    def test_paused_legacy_task_with_audio_resumes(self):
        folder = self.root / 'work'
        folder.mkdir()
        video = folder / 'synthetic.mp4'
        video.write_bytes(b'fixture video')
        audio = folder / 'reference.mp3'
        audio.write_bytes(b'fixture audio')
        meta = {'video': str(video), 'duration': 1.0}
        job = {'id': 'review-legacy', 'host': HOST, 'mode_name': 'test', 'm': meta,
               'rows': [], 'at': 0, 'marks': {}, 'pending': set(), 'area': [0, 0, 1, 1],
               'source': music_source.sig(meta), 'bind': 'fixed', 'window': (0., 1.0),
               'project': {'notes': []}, 'closed': True, 'focused': True, 'queue': [],
               'requested': set(), 'verified_ids': set(), 'reviewed_ids': set(),
               'first': {}, 'why': {}, 'final': {}, 'manual_points': {}, 'trace': [],
               'audio_owner': True, 'soundtrack': {'reference': str(audio)}}
        created = session_store.create(job, HOST)
        task = created['task_id']
        session_store.cancel(HOST, task)
        target = session_store.directory(HOST, task)
        legacy_root = legacy.legacy_tasks(HOST)
        legacy_root.mkdir(parents=True, exist_ok=True)
        old_folder = legacy_root / task
        target.rename(old_folder)
        legacy._update_task(old_folder, target, old_folder)
        self.assertEqual([item['task_id'] for item in session_store.list_recent(HOST)], [task])
        self.assertTrue(old_folder.exists())
        restored = session_store.restore(HOST, task, meta)
        self.assertEqual(restored['id'], 'review-legacy')
        self.assertFalse(old_folder.exists())
        self.assertEqual(session_store.directory(HOST, task), target)

    def test_running_legacy_task_resumes_in_place_before_migrating(self):
        task, meta, old = self.crashed_task()
        target = self.data / '.notescope' / 'tasks' / HOST.lower() / task
        self.assertEqual(session_store.status(HOST, task)['state'], 'running')
        restored = session_store.restore(HOST, task, meta)
        self.assertEqual(restored['id'], 'review-legacy')
        self.assertTrue(old.exists())
        self.assertFalse(target.exists())
        session_store.cancel(HOST, task)
        self.assertTrue((old / 'pause.json').is_file())
        self.assertFalse(target.exists())
        self.assertEqual(session_store.directory(HOST, task), target)
        self.assertFalse(old.exists())

    def test_old_running_job_checkpoint_on_budget_pause_keeps_its_audio(self):
        task, meta, old = self.crashed_task()
        current = session_store.restore(HOST, task, meta, budget=1000)
        current['token_usage'] = 1010
        # run_usage.dispatch saves the final counter immediately after cancelling.
        session_store.cancel(HOST, task, 'budget')
        result = session_store.checkpoint(current)
        self.assertEqual((result['state'], result['consumed']), ('paused', 1010))
        self.assertTrue((old / 'pause.json').is_file())
        restored = session_store.restore(HOST, task, meta)
        new = self.data / '.notescope' / 'tasks' / HOST.lower() / task
        self.assertFalse(old.exists())
        ref = Path(restored['soundtrack']['reference'])
        self.assertEqual(ref, new / 'music.mp3')
        self.assertEqual(ref.read_bytes(), b'fixture audio')
        self.assertEqual(restored['audio_file_id'], music_source.sig({'video': str(ref)}))
        self.assertIn(str(ref), session_store.document(HOST, task)['media'])
        with self.assertRaises(ValueError):
            session_store.checkpoint(current)

    def test_running_legacy_task_can_be_stopped_in_place(self):
        task, _, old = self.crashed_task()
        target = self.data / '.notescope' / 'tasks' / HOST.lower() / task
        session_store.cancel(HOST, task)
        self.assertTrue((old / 'pause.json').is_file())
        self.assertFalse(target.exists())
        self.assertEqual(session_store.status(HOST, task)['state'], 'paused')
        self.assertEqual(session_store.directory(HOST, task), target)
        self.assertFalse(old.exists())


if __name__ == '__main__':
    unittest.main()
