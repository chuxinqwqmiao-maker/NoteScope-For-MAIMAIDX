"""Offline chart timeouts, source identity and cache recovery."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parent / 'plugins' / 'notescope'))
import chart_source as charts

CAT = charts.music.CAT
SONGS = charts.JP_SONGS
COUNTS = charts.JP_CHARTS
INDEX = charts.PAGE.format(808)
BODY = charts.PAGE.format(41)


@unittest.skipUnless(shutil.which('node'), 'requires Node.js')
class ChartRecovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.meta = dict(video=__file__, width=640, height=480, duration=20, audio=None)
        self.query = dict(title='Demo', chart_type='dx', difficulty='MASTER', test_id='private-ticket')
        self.steps, self.calls, self.failures = [], [], {}
        counts = dict(tap=3, hold=0, slide=0, touch=0, total=3, **{'break': 0})
        self.cn = dict(title='Other', artist='Test', id=1234, bpm=180, difficulties={
            'dx': [dict(difficulty=3, level='14+', notes=counts)]})
        self.official = dict(title='Demo', artist='Test', dx_lev_mas='14+')
        sheet = dict(type='dx', difficulty='master', level='14+', regions={'jp': True}, noteCounts=counts)
        self.pages = {
            CAT: dict(songs=[self.cn]),
            SONGS: [self.official],
            COUNTS: dict(songs=[dict(title='Demo', artist='Test', bpm=180, sheets=[sheet])]),
            INDEX: b'<div id="wikibody"><a href="/simai/pages/41.html">Demo</a></div>',
            BODY: b'<h2 id="pagetitle">Demo</h2><div id="wikibody"><h2>MASTER</h2>(180){4}1,2,3,E<hr></div>',
        }
        mock = patch.object(charts.music, 'get', self.fetch)
        mock.start()
        self.addCleanup(mock.stop)

    def fetch(self, url, limit):
        self.calls.append(url)
        if self.failures.get(url):
            raise self.failures[url].pop(0)
        self.assertIn(url, self.pages)
        page = self.pages[url]
        return page if isinstance(page, bytes) else json.dumps(page).encode()

    def resolve(self, **changes):
        return charts.resolve(self.meta, dict(self.query, **changes),
                              progress=self.steps.append, cache_root=self.root)

    def test_one_transient_failure_retries_only_the_failed_request(self):
        for url in (CAT, SONGS, COUNTS, BODY):
            with self.subTest(url=url):
                self.calls.clear()
                self.steps.clear()
                self.failures[url] = [URLError(TimeoutError('private-path'))]
                row = self.resolve(refresh_chart=True)
                self.assertEqual((row['cache'], row['region'], row['total']), ('downloaded', 'jp', 3))
                route = [CAT, SONGS, COUNTS, INDEX, BODY]
                route.insert(route.index(url), url)
                self.assertEqual(self.calls, route)
                self.assertEqual(sum('重试一次' in step for step in self.steps), 1)
                self.assertNotIn('private-path', str(self.steps))
                Path(row['chart']).unlink()

    def test_no_cache_no_guess_or_ticket_leak(self):
        self.failures = {SONGS: [TimeoutError()], COUNTS: [TimeoutError('private-path')]}
        with patch.object(charts.music, 'chart_catalog', side_effect=AssertionError), \
                self.assertRaises(charts.Reject) as failure:
            self.resolve()
        self.assertEqual(self.calls, [CAT, SONGS, SONGS, COUNTS])
        self.assertEqual(failure.exception.code, 'NS_CHART_UNAVAILABLE')
        message = str(failure.exception)
        for word in ('分项物量', '超时', '已核验缓存', 'test_id', '本机 Simai'):
            self.assertIn(word, message)
        for word in ('private-ticket', 'private-path'):
            self.assertNotIn(word, message + str(self.steps))
        self.assertFalse(list(self.root.rglob('*.txt')))

    def test_cn_failure_is_not_a_missing_title(self):
        for changes in ({}, dict(chart_region='jp', chart_id=11234)):
            self.calls.clear()
            self.failures[CAT] = [TimeoutError(), TimeoutError()]
            with self.assertRaisesRegex(charts.Reject, 'NS_CHART_UNAVAILABLE'):
                self.resolve(**changes)
            self.assertEqual(self.calls, [CAT, CAT])
        self.calls.clear()
        self.failures[CAT] = [OSError('disconnect')]
        with self.assertRaisesRegex(charts.Reject, 'NS_CHART_UNAVAILABLE'):
            self.resolve()
        self.assertEqual(self.calls, [CAT])

    def test_jp_by_title_reserves_time_for_required_sources(self):
        release, finished = threading.Event(), threading.Event()

        def slow(url, limit):
            if url == CAT:
                try:
                    release.wait(5)
                finally:
                    finished.set()
            return self.fetch(url, limit)

        try:
            with patch.object(charts, 'NETWORK_SECONDS', 2), patch.object(charts.music, 'get', slow):
                row = self.resolve(chart_region='jp')
            self.assertEqual((row['region'], row['chart_id']), ('jp', None))
            self.assertEqual(self.calls, [SONGS, COUNTS, INDEX, BODY])
        finally:
            release.set()
        self.assertTrue(finished.wait(2))

    def test_timeout_only_reuses_compatible_verified_chart(self):
        path = Path(self.resolve()['chart'])
        saved = path.read_bytes()
        self.calls.clear()
        self.failures[COUNTS] = [TimeoutError()]
        self.assertEqual(self.resolve(refresh_chart=True)['cache'], 'offline')
        self.assertEqual(self.calls, [CAT, SONGS, COUNTS])
        self.official['dx_lev_mas'] = '13'
        self.failures[COUNTS] = [TimeoutError()]
        with self.assertRaisesRegex(charts.Reject, 'NS_CHART_UNAVAILABLE'):
            self.resolve(refresh_chart=True)
        self.assertEqual(path.read_bytes(), saved)
        path.write_bytes(saved.replace(b'1,2,3,E', b'1,2,4,E'))
        self.failures[SONGS] = [TimeoutError(), TimeoutError()]
        with self.assertRaisesRegex(charts.Reject, 'NS_CHART_UNAVAILABLE'):
            self.resolve()

    def test_old_cn_chart_does_not_override_current_catalog_miss(self):
        self.cn['title'] = 'Demo'
        row = self.resolve()
        self.assertEqual(row['region'], 'cn')
        self.cn['title'] = 'Other'
        self.failures[SONGS] = [TimeoutError(), TimeoutError()]
        with self.assertRaisesRegex(charts.Reject, 'NS_CHART_UNAVAILABLE'):
            self.resolve(refresh_chart=True)
        self.assertTrue(Path(row['chart']).is_file())

    def test_missing_wiki_and_backup_timeout_are_not_a_catalog_miss(self):
        self.cn['title'] = 'Demo'
        self.pages[INDEX] = self.pages[INDEX].replace(b'Demo', b'Other')
        backup = charts.WMC.format(11234)
        self.failures[backup] = [TimeoutError(), TimeoutError()]
        with self.assertRaisesRegex(charts.Reject, 'NS_CHART_UNAVAILABLE.*WMC.*超时'):
            self.resolve()
        self.assertEqual(self.calls, [CAT, INDEX, backup, backup])


if __name__ == '__main__':
    unittest.main()
