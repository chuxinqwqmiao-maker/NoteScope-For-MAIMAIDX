"""Exercise export directory selection without changing any real permissions."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from test_model import review
import export_dir as ex


class ExportDirectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve(strict=True)
        self.requested = self.root / '手元 复盘'
        self.default = self.root / '默认目录'
        self.backup = self.root / '备用目录'
        for folder in (self.requested, self.default, self.backup):
            folder.mkdir()
        candidates = patch.object(ex, 'candidates', return_value=[self.default, self.backup])
        candidates.start()
        self.addCleanup(candidates.stop)

    def check_info(self, info, parent, requested=None):
        self.assertEqual(info['output_dir'], str(parent))
        self.assertIs(info.get('output_fallback', False), requested is not None)
        if requested is not None:
            self.assertEqual(info['requested_output_dir'], str(requested))
            self.assertTrue(info['output_notice'].strip())

    def check_created(self, result, parent, requested=None):
        ident, folder, info = result
        self.check_info(info, parent, requested)
        self.assertTrue(ident)
        self.assertEqual(folder, parent / ('NoteScope-' + ident))
        self.assertTrue(folder.is_dir())
        self.assertEqual(list(folder.iterdir()), [])
        (folder / '复盘.txt').write_text(ident, encoding='utf8')
        return folder

    def test_preflight_and_unique_exports(self):
        self.check_info(ex.select(), self.default)
        self.assertEqual(list(self.default.iterdir()), [])
        target = str(self.requested)
        self.check_info(ex.select(target), self.requested)
        self.assertEqual(list(self.requested.iterdir()), [])
        first = self.check_created(ex.create(target), self.requested)
        original = (first / '复盘.txt').read_bytes()
        self.check_info(ex.select(target), self.requested)
        second = self.check_created(ex.create(target), self.requested)
        self.assertNotEqual(first, second)
        self.assertEqual((first / '复盘.txt').read_bytes(), original)
        self.assertCountEqual(self.requested.iterdir(), [first, second])
        self.assertEqual(list(self.default.iterdir()), [])

    def test_new_nested_parent(self):
        target = self.requested / '未创建' / '新目录'
        self.check_info(ex.select(str(target)), target)
        self.assertEqual(list(target.iterdir()), [])
        self.check_created(ex.create(str(target)), target)

    def test_parent_occupied_by_file(self):
        collision = self.requested / '同名文件'
        collision.write_bytes(b'untouched')
        self.default.rmdir()
        self.default.write_bytes(b'also occupied')
        self.check_info(ex.select(str(collision)), self.backup, collision)
        self.assertEqual(list(self.backup.iterdir()), [])
        self.check_created(ex.create(str(collision)), self.backup, collision)
        self.assertEqual(collision.read_bytes(), b'untouched')
        self.assertEqual(self.default.read_bytes(), b'also occupied')

    def test_permission_changes_after_preflight(self):
        # Parent checks still pass. Only the newly allocated export child fails.
        for method in ('mkdir', 'resolve'):
            with self.subTest(method=method):
                target = ex.select(str(self.requested))['output_dir']
                self.assertEqual(target, str(self.requested))
                original = getattr(Path, method)
                blocked = []

                def deny_child(path, *args, **kwargs):
                    if (path.parent == self.requested and path.name.startswith('NoteScope-')
                            and (method == 'mkdir' or kwargs.get('strict') or (args and args[0]))):
                        blocked.append(path)
                        raise PermissionError('denied after preflight')
                    return original(path, *args, **kwargs)

                with patch.object(Path, method, deny_child):
                    result = ex.create(target)
                self.assertTrue(blocked)
                self.check_created(result, self.default, self.requested)
                self.assertEqual(list(self.requested.iterdir()), [])

    def test_probe_write_denied_after_open(self):
        # A file can be created while its first write still fails.
        original = Path.open
        blocked = []

        @contextmanager
        def denied(stream):
            with stream:
                writer = Mock(wraps=stream)
                writer.write.side_effect = PermissionError('write denied')
                blocked.append(writer.write)
                yield writer

        def open_probe(path, mode='r', *args, **kwargs):
            stream = original(path, mode, *args, **kwargs)
            if (mode == 'xb' and self.requested in path.parents
                    and (action is ex.select or path.parent != self.requested)):
                return denied(stream)
            return stream

        for action in (ex.select, ex.create):
            with self.subTest(action=action.__name__):
                blocked.clear()
                with patch.object(Path, 'open', open_probe):
                    result = action(str(self.requested))
                self.assertTrue(any(write.called for write in blocked))
                self.assertEqual(list(self.requested.iterdir()), [])
                if action is ex.select:
                    self.check_info(result, self.default, self.requested)
                    self.assertEqual(list(self.default.iterdir()), [])
                else:
                    self.check_created(result, self.default, self.requested)

    def test_all_locations_unavailable(self):
        for folder in (self.requested, self.default, self.backup):
            folder.rmdir()
            folder.write_bytes(b'preserve me')
        for action in (ex.select, ex.create):
            with self.subTest(action=action.__name__):
                with self.assertRaises(review.sight.Reject) as raised:
                    action(str(self.requested))
                self.assertEqual(raised.exception.code, 'NS_OUTPUT_UNAVAILABLE')
        for folder in (self.requested, self.default, self.backup):
            self.assertEqual(folder.read_bytes(), b'preserve me')

    def test_invalid_paths_are_not_replaced(self):
        # Reject before resolving a UNC path or touching a relative path.
        with (patch.object(Path, 'resolve', side_effect=AssertionError('unexpected resolve')),
              patch.object(Path, 'mkdir', side_effect=AssertionError('unexpected mkdir'))):
            for invalid in ('relative/exports', r'\\server\share\exports', '//server/share/exports'):
                for action in (ex.select, ex.create):
                    with self.subTest(path=invalid, action=action.__name__):
                        with self.assertRaises(ValueError) as raised:
                            action(invalid)
                        self.assertNotEqual(getattr(raised.exception, 'code', None), 'NS_OUTPUT_UNAVAILABLE')
        self.assertEqual(list(self.default.iterdir()), [])
        self.assertEqual(list(self.backup.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
