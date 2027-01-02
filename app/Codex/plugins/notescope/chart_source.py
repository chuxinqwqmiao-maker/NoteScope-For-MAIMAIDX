"""Look up public Simai data by chart identity. No video, local path or user query goes on the wire."""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
from http.client import HTTPException
import json
import os
from pathlib import Path
import queue
import re
import shutil
import tempfile
import threading
import time
import unicodedata
from urllib.parse import quote

import core
import music_source as music
from appearance import home
from sight import Reject

PAGES = {'standard': 32, 'dx': 808}
PAGE = 'https://w.atwiki.jp/simai/pages/{}.html'
# One text file for an already identified chart. Never request a song archive,
# follow media links, or send the player's title, recording or filename.
WMC = 'https://download.wmc.pub/s/{:06d}/maidata.txt'
WMC_INDEX = 'https://download.wmc.pub/api/v1/charts?version={}&limit=200&page=1'
JP_SONGS = 'https://maimai.sega.jp/data/maimai_songs.json'
JP_CHARTS = 'https://dp4p6x0xfi5o9.cloudfront.net/maimai/data.json'
JP_LEVELS = ('bas', 'adv', 'exp', 'mas', 'remas')
LINK = re.compile(r'(?:(?:https?:)?//w\.atwiki\.jp)?/simai/pages/([1-9]\d{0,6})\.html')
SUFFIX = {'standard': '〈スタンダード〉', 'dx': '〈でらっくす〉'}
FRESH = 7 * 86400
INDEX_TTL = 3600
_indexes = {}
# A socket timeout does not cover DNS or a peer that keeps trickling bytes.
# Bound the whole metadata lookup. Only the transport runs in a daemon, never
# validation, cache writes or the video workflow.
NETWORK_SECONDS = 24
_connections = threading.BoundedSemaphore(3)


def _timed_out(exc):
    # urllib wraps connect timeouts in URLError but exposes read timeouts directly.
    return isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError)


class Lookup:
    def __init__(self, progress, *, isolated=False, retry=True, optional_cn=False):
        self.retry = retry
        self.optional_cn = optional_cn
        self.jp_rating = None
        self.until = time.monotonic() + NETWORK_SECONDS
        self.progress = progress
        self.indexes = {} if isolated else _indexes
        self.stage = '落雪曲库'
        self.jp_index_hint = None

    def fetch(self, url, limit):
        if url == music.CAT:
            self.stage = '落雪曲库 maimai.lxns.net'
        elif url == JP_SONGS:
            self.stage = '日服官方曲目 maimai.sega.jp'
        elif url == JP_CHARTS:
            self.stage = '日服分项物量 arcade-songs (dp4p6x0xfi5o9.cloudfront.net)'
        elif url.startswith('https://download.wmc.pub/s/'):
            self.stage = '备用谱面 WMC（仅 maidata.txt）'
        elif url.startswith('https://download.wmc.pub/api/v1/charts?version='):
            self.stage = 'WMC 公开版本目录'
        elif url in (PAGE.format(p) for p in PAGES.values()):
            self.stage = 'Simai 目录 w.atwiki.jp'
        else:
            self.stage = 'Simai 谱面页 w.atwiki.jp'
        self.progress('正在读取 ' + self.stage)
        # For JP by name only, an optional ID cross-check must leave time for
        # SEGA, independent counts and the chart. Late bytes cannot update caches.
        if self.optional_cn and url == music.CAT:
            return self._read(url, limit, min(self.until, time.monotonic() + NETWORK_SECONDS / 4))
        try:
            return self._read(url, limit, self.until)
        except OSError as exc:
            if not self.retry or not _timed_out(exc) or time.monotonic() >= self.until:
                raise
            self.retry = False  # one retry across the entire lookup, never per source
            self.progress(self.stage + '超时，在本次查谱时限内重试一次')
            return self._read(url, limit, self.until)

    @staticmethod
    def _read(url, limit, deadline):
        if deadline <= time.monotonic():
            raise TimeoutError
        if not _connections.acquire(blocking=False):
            raise Reject('NS_CHART_UNAVAILABLE', '前次连接仍未结束，请检查网络或改用本机谱面。')
        result = queue.SimpleQueue()
        get = music.get

        def read():
            try:
                result.put((get(url, limit), None))
            except Exception as exc:
                result.put((None, exc))
            finally:
                _connections.release()

        try:
            threading.Thread(target=read, daemon=True, name='chart-fetch').start()
        except RuntimeError:
            _connections.release()
            raise OSError('无法启动查谱连接') from None
        try:
            data, error = result.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError from None
        if error is not None:
            raise error
        return data

    def jp_table(self, url, refresh):
        # Public lists only. Do not persist the JP tables in the CN facts file.
        item = self.indexes.get(url)
        if not refresh and item and time.monotonic() - item[0] < INDEX_TTL:
            return item[1]
        if url == JP_SONGS:
            rows = json.loads(self.fetch(url, 4_000_000))
        else:
            rows = json.loads(self.fetch(url, 16_000_000))['songs']
        if not isinstance(rows, list) or not rows or not all(
                isinstance(s, dict) and isinstance(s.get('title'), str) for s in rows):
            raise ValueError('日服曲库格式异常')
        self.indexes[url] = time.monotonic(), rows
        return rows

    def version_table(self, version, refresh):
        # A public game release, never an OCR string, song title or local path.
        url = WMC_INDEX.format(quote(version, safe=''))
        item = self.indexes.get(url)
        if not refresh and item and time.monotonic() - item[0] < INDEX_TTL:
            return item[1]
        catalog = json.loads(self.fetch(url, 2_000_000))
        rows = catalog.get('charts') if isinstance(catalog, dict) else None
        if (not isinstance(rows, list) or not 0 < len(rows) <= 200
                or catalog.get('pages') != 1 or catalog.get('page') != 1
                or catalog.get('matched') != len(rows) or catalog.get('count') != len(rows)
                or not isinstance(catalog.get('applied'),dict) or catalog['applied'].get('version') != version
                or not all(isinstance(s,dict) and s.get('version') == version for s in rows)):
            raise Reject('NS_CHART_MISMATCH', '备用版本目录不完整，无法确认谱面 ID。')
        self.indexes[url] = time.monotonic(), rows
        return rows


def shelf():
    return Path(os.environ.get('NOTESCOPE_CHARTS') or home() / 'charts').expanduser()


def normalized(text):
    # Punctuation is significant. For example a suffix can distinguish two songs.
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def difficulty_name(value):
    if not isinstance(value, str) or len(value)>40 or re.search(r'[\x00-\x1f]', value):
        return None
    key = normalized(value)
    names = {normalized(name): name for name in music.LEVELS}
    names.update({'remaster': 'Re:MASTER', '绿谱': 'BASIC', '黄谱': 'ADVANCED',
                  '红谱': 'EXPERT', '紫谱': 'MASTER', '白谱': 'Re:MASTER'})
    return names.get(key)


def local_slot(level=None, difficulty=None):
    """Local metadata may contain a display label. Only map known ranks."""
    if level is not None and (type(level) is not int or not 0 <= level <= 999):
        raise Reject('NS_CHART_LEVEL', '请传整数 inote 编号，不能填写等级或定数。')
    if difficulty is not None and not isinstance(difficulty, str):
        raise Reject('NS_CHART_IDENTITY', '请核实谱面难度名。')
    rank = difficulty_name(difficulty)
    if not rank and difficulty:
        label = re.fullmatch(r'(?i)(?:(?:DX|SD|STANDARD|STD|ST|标准)\s+)?'
                             r'(basic|advanced|expert|master|re:?master)'
                             r'(?:\s+(?:lv\.?\s*)?\d{1,2}(?:\+|\.\d)?)?', difficulty.strip())
        if label:
            rank = difficulty_name(label[1])
    # The parser, not a rank label, decides whether #1 is a generic single block.
    if rank and level == 1:
        return 1, rank
    if rank:
        expected = music.LEVELS.index(rank) + 2
        if level is not None and level != expected:
            raise Reject('NS_CHART_MISMATCH', f'{rank} 对应 inote_{expected}，与指定编号不一致。')
        return expected, rank
    return level, None


def submission_slot(x, project, verified=None):
    """Never relabel a parsed block, saved project or verified reference."""
    review = project.get('review_chart') or {}
    if not isinstance(review,dict):
        raise Reject('NS_CHART_MISMATCH','旧工程的谱面信息无法核实。')
    for source in (x,review,verified or {}):
        total = source.get('note_total')
        if total is not None and (type(total) is not int or total != len(project['notes']) or total<1):
            raise Reject('NS_CHART_MISMATCH','谱面物量与本局或工程记录不一致。请核实实际难度。')
    inputs = [local_slot(x.get('level'), x.get('difficulty')),
              local_slot(project.get('inote'), project.get('difficulty')),
              local_slot(None, review.get('difficulty')),
              local_slot(None, (verified or {}).get('difficulty'))]
    ranks = {rank for _,rank in inputs if rank}
    if len(ranks) > 1:
        raise Reject('NS_CHART_MISMATCH', '所选难度与工程或核验记录不一致。')
    if project.get('inote') == 1 and project.get('generic_inote'):
        requested, label = inputs[0]
        if requested not in (None,1,5) and not label:
            raise Reject('NS_CHART_LEVEL', '这份通用单档谱只有 inote_1。')
        return 1
    numbers = {n for n,_ in inputs if n is not None}
    if len(numbers) > 1:
        raise Reject('NS_CHART_MISMATCH', '所选难度与实读谱面、旧工程或核验记录不一致。请重新确认本局谱面。')
    return next(iter(numbers), None)


def bind_selection(x, project):
    slot = submission_slot(x, project)
    result = dict(x)
    if slot is not None and ('level' in x or 'inote' in project):
        result['level'] = slot
    if project.get('difficulty'):
        result['difficulty'] = project['difficulty']
    return result


def clean_title(title):
    if (not isinstance(title, str) or not title.strip() or len(title) > 192
            or re.search(r'[\x00-\x1f\\]|://|^\s*(?:/|[a-zA-Z]:/)', title)):
        raise Reject('NS_CHART_IDENTITY', '请提供画面中的曲名，不要填写地址或文件路径。')
    return title.strip()


def identity(x):
    by_number = 'title' not in x and x.get('chart_id') is not None
    title = None if by_number else clean_title(x.get('title'))
    kind, difficulty = x.get('chart_type'), difficulty_name(x.get('difficulty'))
    if (kind not in ('standard', 'dx') or difficulty not in music.LEVELS):
        raise Reject('NS_CHART_IDENTITY', '请核实曲名 title、谱种 chart_type（dx 或 standard）和难度 difficulty（BASIC 至 Re:MASTER）。')
    level = music.LEVELS.index(difficulty) + 2
    if type(x.get('level', level)) is not int or x.get('level', level) != level:
        raise Reject('NS_CHART_MISMATCH', '难度与 Simai inote 编号不符。自动查谱请省略 level。')
    return None if by_number else normalized(title), kind, difficulty, level


def selection(x):
    """The chart ID includes the family. No guessing from page or sort numbers."""
    region, number, kind = x.get('chart_region'), x.get('chart_id'), x.get('chart_type')
    if 'chart_region' in x and region not in ('cn', 'jp'):
        raise Reject('NS_CHART_IDENTITY', 'chart_region 只能选 cn 或 jp。默认先查国服，缺谱再查日服。')
    if 'chart_id' in x and (type(number) is not int or not (
            kind == 'dx' and 10000 < number < 20000 or kind == 'standard' and 0 < number < 10000)):
        raise Reject('NS_CHART_IDENTITY', '谱面 ID 与谱种不符。DX 请填 1 开头的五位谱面 ID，标准谱填 1 至 9999。')
    return region, number


def _spelling(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _untitled(number):
    return f'无题（ID {number}）'


def select_number(songs, key, number, title):
    """Keep a confirmed ID bound to the public row, even for a blank song name."""
    if number is None:
        return songs, key
    selected = [s for s in songs if s.get('id') == number % 10000]
    if len(selected) != 1:
        raise Reject('NS_CHART_MISMATCH', '没有唯一对应的谱面 ID，请使用查曲候选里的编号。')
    canonical = selected[0]['title']
    name = normalized(canonical)
    if title is not None:
        spellings = {_spelling(s['title']) for s in songs if normalized(s['title']) == name}
        if (name and (key[0] != name or len(spellings) > 1 and _spelling(title) != _spelling(canonical))
                or not name and title != _untitled(number)):
            raise Reject('NS_CHART_MISMATCH', '曲名与谱面 ID 不一致。请核对曲师、空格和谱面编号。')
    return selected, (name, *key[1:])


class Wiki(HTMLParser):
    """Only numeric song links and plain notes from the requested difficulty."""
    def __init__(self, difficulty=None):
        super().__init__(convert_charrefs=True)
        self.difficulty = difficulty
        self.depth = 0
        self.links = {}
        self.page = None
        self.title = ''
        self.heading = None
        self.active = False
        self.next_heading = False
        self.sections = []
        self.anchor = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'div':
            if self.depth or attrs.get('id') == 'wikibody':
                self.depth += 1
        if tag == 'h2' and (self.depth or attrs.get('id') == 'pagetitle'):
            self.heading = []
            self.is_title = attrs.get('id') == 'pagetitle'
        if not self.depth:
            return
        if self.active and tag == 'h2':
            self.next_heading = True
        if tag in ('h1', 'h2', 'h3', 'ul', 'hr', 'form', 'script', 'style', 'table'):
            self.active = False
        if tag == 'a' and not self.difficulty:
            match = LINK.fullmatch(attrs.get('href') or '')
            self.page = int(match[1]) if match else None
            self.anchor = []
        if tag == 'br' and self.active:
            self.sections[-1].append('\n')

    def handle_data(self, data):
        if self.heading is not None:
            self.heading.append(data)
        elif self.depth and self.page:
            self.anchor.append(data)
        elif self.depth and self.active:
            self.sections[-1].append(data)

    def handle_endtag(self, tag):
        if tag == 'div' and self.depth:
            self.depth -= 1
        if tag == 'h2' and self.heading is not None:
            heading = ''.join(self.heading).strip()
            if self.is_title:
                self.title = heading
            elif heading == self.difficulty:
                self.active = True
                self.sections.append([])
            self.heading = None
        if tag == 'a' and self.page:
            key = normalized(''.join(self.anchor))
            if key:
                self.links.setdefault(key, set()).add(self.page)
            self.page = None


def wiki(page, difficulty=None, *, fetch):
    parser = Wiki(difficulty)
    raw = fetch(PAGE.format(page), 4_000_000)
    parser.feed(raw.decode('utf-8-sig'))
    parser.close()
    return parser


def notes_for(name, kind, difficulty, refresh, lookup):
    item = lookup.indexes.get(kind)
    lookup.stage = 'Simai 目录 w.atwiki.jp'
    if refresh or not item or time.monotonic() - item[0] >= INDEX_TTL:
        links = wiki(PAGES[kind], fetch=lookup.fetch).links
        if not links:
            raise Reject('NS_CHART_UNAVAILABLE', '公开谱面目录暂不可用，可使用已核实的本机谱面。')
        lookup.indexes[kind] = time.monotonic(), links
    ids = lookup.indexes[kind][1].get(name, ())
    if len(ids) != 1:
        raise Reject('NS_CHART_NOT_FOUND', '公开目录中没有唯一匹配的曲名和谱种。请核实曲名或使用本机谱面。')
    page = next(iter(ids))
    doc = wiki(page, difficulty, fetch=lookup.fetch)
    if normalized(doc.title.removesuffix(SUFFIX[kind])) != name:
        raise Reject('NS_CHART_MISMATCH', '公开页面的曲名或谱种不符，未缓存。')
    if len(doc.sections) != 1:
        raise Reject('NS_CHART_NOT_FOUND', '公开页面没有唯一对应的难度。')
    text = ''.join(doc.sections[0])
    text = re.sub(r'\|\|[^\r\n]*', '', text)
    # Some wiki editors put a plain section label on its own line.
    # Do not strip timing expressions (# or ##), directives or inline text.
    text = re.sub(r'(?m)^[ \t]*#[ \t]+[^\W\d_]{1,32}[ \t]*\r?$', '', text)
    text = ''.join(text.split())
    if not text:
        raise Reject('NS_CHART_NOT_FOUND', 'Simai 已有曲目页，但 ' + difficulty + ' 的谱面正文为空。')
    # Simai permits the last comma without an explicit E. Only accept it
    # before an actual next heading, never when a response ends mid-section.
    # The local reader must still confirm every note count with no warnings.
    if doc.next_heading and text.endswith(',') and ',E,' not in text:
        text += 'E'
    if not text.endswith(',E'):
        raise Reject('NS_CHART_NOT_FOUND', '该难度未收录或谱面缺少完整结尾。')
    if len(text) > 400_000 or not re.fullmatch(r'[\dA-Za-z.,:#\(\)\{\}\[\]/\x60\*\^<>!?\-+@_$%]*', text, re.ASCII):
        raise Reject('NS_CHART_MISMATCH', '公开谱面包含无法核实的内容，未缓存。')
    return page, text


class CatalogMiss(Reject):
    """An absent catalogue entry, distinct from ambiguity or failed verification."""

    def __init__(self, detail):
        self.detail = detail
        super().__init__('NS_CHART_NOT_FOUND', detail)


class CatalogAmbiguous(Reject):
    """Offer choices, but never interpret ambiguity as absence in this region."""

    def __init__(self, region):
        super().__init__('NS_CHART_NOT_FOUND', region + '有多张同名同难度谱面。请用 identify=true 核对曲师、BPM 和物量，再传 chart_id 选谱。')


def title_hint(songs, name):
    # Display candidates for a human check. Never fetch a suggested chart.
    part = music.slug(name)
    if len(part) < 4:
        return ''
    hints = sorted({s['title'] for s in songs if part in music.slug(s['title'])
                    and re.fullmatch(r"[\w \-+.,'!！?？&:：()（）★☆]{1,64}", s['title'])})
    return '请对照画面核对候选曲名「' + '」「'.join(hints) + '」。' if 0 < len(hints) <= 3 else ''


def catalog_row(songs, key):
    name, kind, _, level = key
    matches = []
    for s in songs:
        if normalized(s['title']) != name or not 0 < int(s['id']) < 10000:
            continue
        for row in s['difficulties'].get(kind, []):
            if row['difficulty'] == level - 2:
                matches.append((s, row))
    if len(matches) > 1:
        raise CatalogAmbiguous('国服')
    if not matches:
        exact = [s for s in songs if normalized(s['title']) == name]
        if exact:
            variants = sorted({k for s in exact for k in ('dx', 'standard')
                               if any(r.get('difficulty') == level - 2 for r in s['difficulties'].get(k, []))})
            hint = '这个难度收录的谱种为 ' + '、'.join(variants) if variants else '未收录这个难度'
            raise CatalogMiss('国服曲名存在，' + hint + '。请核实画面。')
        hint = title_hint(songs, name)
        raise CatalogMiss('落雪曲库没有完全匹配的曲名。' + hint + '请保留副标题和标点，勿重复提交相同参数。')
    song, row = matches[0]
    return chart_row(key, song['title'], int(song['id']), row.get('level', ''),
                     song.get('bpm'), row.get('notes') or {}, row.get('level_value'))


def chart_row(key, title, song_id, rating, bpm, notes, constant):
    _, kind, difficulty, level = key
    counts = {k: notes.get(k.lower()) for k in core.KINDS}
    total = notes.get('total')
    if (not all(type(v) is int and v >= 0 for v in counts.values())
            or type(total) is not int or total <= 0 or sum(counts.values()) != total):
        raise Reject('NS_CHART_MISMATCH', '曲库缺少完整分项物量，未自动采用。')
    rating = str(rating)
    if not re.fullmatch(r'\d{1,2}(?:\+|\.\d)?', rating):
        raise Reject('NS_CHART_MISMATCH', '曲库等级无法确认。')
    chart_id = song_id + (10000 if kind == 'dx' else 0) if song_id else None
    unnamed = not normalized(title)
    if unnamed:
        if not chart_id:
            raise Reject('NS_CHART_IDENTITY', '空白曲名需要由已确认的谱面 ID 核实。')
        title = _untitled(chart_id)
    data = dict(title=title, chart_type=kind, difficulty=difficulty, level=level,
                song_id=song_id, chart_id=chart_id, rating=rating, bpm=bpm, counts=counts, total=total)
    if unnamed:
        data['untitled'] = True
    # A real level_value may be serialized as the JSON integer 13 for 13.0.
    # Never infer a constant from a display label such as "13" or "13+".
    if (type(constant) is int or re.fullmatch(r'[0-9]{1,2}\.[0-9]', str(constant))) and 0 < float(constant) < 20:
        data['level_value'] = float(constant)
    return data


def jp_catalog_row(songs, key, lookup, refresh, miss, *, number=None):
    """SEGA establishes availability. arcade-songs supplies independent counts."""
    name, kind, difficulty, level = key
    field = ('dx_lev_' if kind == 'dx' else 'lev_') + JP_LEVELS[level - 2]
    candidates = [s for s in lookup.jp_table(JP_SONGS, refresh)
                  if s.get(field) and not s.get('lev_utage')]
    official = [s for s in candidates if normalized(s['title']) == name]
    if number is not None:
        artists = {normalized(s.get('artist') or '') for s in songs
                   if s.get('id') == number % 10000 and normalized(s['title']) == name}
        if len(artists) != 1:
            raise Reject('NS_CHART_MISMATCH', '无法核实日服曲目的谱面 ID。')
        official = [s for s in official if normalized(s.get('artist') or '') in artists]
    if not official:
        hint = title_hint(candidates, name)
        if hint in miss.detail:
            hint = ''
        raise CatalogMiss('日服也没有对应的曲名、谱种和难度。' + hint + miss.detail)
    if len(official) != 1:
        raise CatalogAmbiguous('日服')
    song = official[0]
    lookup.jp_rating = song[field]
    artist = normalized(song['artist'])
    family = 'dx' if kind == 'dx' else 'std'
    rank = difficulty.lower().replace(':', '')
    hits = [(s, row) for s in lookup.jp_table(JP_CHARTS, refresh)
            if normalized(s['title']) == name and normalized(s['artist']) == artist
            for row in s['sheets'] if row['type'] == family and row['difficulty'] == rank
            and row['regions'].get('jp') is True and not row.get('isSpecial')]
    if len(hits) != 1:
        raise Reject('NS_CHART_NOT_FOUND', '日服官方已收录，尚无唯一匹配的日服分项物量，未自动采用。')
    entry, row = hits[0]
    if row.get('level') != song[field]:
        raise Reject('NS_CHART_MISMATCH', '日服官方等级和分项曲库不一致，请核对版本。')
    notes = dict(row.get('noteCounts') or {})
    # Standard charts have no TOUCH. arcade-songs represents that field as null.
    if kind == 'standard' and 'touch' in notes and notes['touch'] is None:
        notes['touch'] = 0
    # SEGA sort numbers and wiki page numbers are not song IDs. A song with
    # another chart in CN can share its base ID only on unique title + artist.
    ids = {int(s['id']) for s in songs if normalized(s['title']) == name
           and normalized(s.get('artist') or '') == artist and 0 < int(s['id']) < 10000}
    base = ids.pop() if len(ids) == 1 else None
    bpm = entry.get('bpm')
    if bpm is not None and (type(bpm) not in (int, float) or not 0 < bpm < 2000):
        raise Reject('NS_CHART_MISMATCH', '日服 BPM 数据异常，请核对版本。')
    data = chart_row(key, song['title'], base, song[field], bpm, notes, row.get('internalLevel'))
    if not artist:
        # A missing credit is not an artist match. Require an independent CN
        # entry with the same ID, five note counts, BPM and displayed level.
        other = catalog_row(songs, key) if base and bpm and name else None
        if not other or any(other.get(k) != data.get(k) for k in ('chart_id','counts','bpm','rating')):
            raise Reject('NS_CHART_MISMATCH', '曲师缺失，未能通过同名谱面的编号、等级、BPM 与分项物量交叉核实。')
    data['region'] = 'jp'
    # Keep identification evidence separate from the cached chart. Only the
    # fallback needs a version index, and only after matching independent counts.
    version = entry.get('version')
    if (not base and artist and bpm and isinstance(version,str)
            and re.fullmatch(r'(?:[a-zA-Z0-9]{2,24}|maimaiでらっくす)(?: PLUS)?',version)):
        constants = {}
        for other in entry['sheets']:
            if (other.get('type') != family or other.get('isSpecial')
                    or (other.get('regions') or {}).get('jp') is not True):
                continue
            for i, label in enumerate(music.LEVELS, 2):
                value = str(other.get('internalLevel'))
                if (i != level and other.get('difficulty') == label.lower().replace(':','')
                        and re.fullmatch(r'[0-9]{1,2}\.[0-9]',value)):
                    constants[str(i)] = value
        lookup.jp_index_hint = (key, artist, version.replace('maimaiでらっくす','でらっくす'), constants)
    return data


def check_request(data, x):
    if ('chart_id' in x and (type(x['chart_id']) is not int or x['chart_id'] != _chart_number(data))
            or 'chart_region' in x and x['chart_region'] != data.get('region','cn')):
        raise Reject('NS_CHART_MISMATCH', '指定的谱面 ID 或地区与核验结果不符。')
    if (x.get('note_total') is not None and (type(x['note_total']) is not int or x['note_total'] != data['total'])
            or x.get('bpm') is not None and (type(x['bpm']) not in (int,float) or not 0<x['bpm']<2000
                    or data.get('bpm') and abs(x['bpm'] - data['bpm']) > 1)):
        raise Reject('NS_CHART_MISMATCH', '指定的总物量或 BPM 与曲库不一致，请核对版本。')


def _chart_number(row):
    """A Wiki page, SEGA sort order or an unknown JP ID cannot identify a file."""
    base = row.get('song_id')
    kind = row.get('chart_type')
    if type(base) is int and 0 < base < 10000 and kind in PAGES:
        expected = base + (10000 if kind == 'dx' else 0)
        if type(row.get('chart_id')) is int and row['chart_id'] == expected:
            return expected


def _origin(row):
    provider = row.get('provider', 'simai')
    if provider == 'simai' and type(row.get('page')) is int and 0 < row['page'] < 10**7:
        return PAGE.format(row['page'])
    if provider == 'wmc' and 'page' not in row and _chart_number(row):
        return WMC.format(row['chart_id'])


def _jp_number(data, songs, key, lookup, refresh):
    """Resolve a JP-only title with no LXNS ID from one complete version index."""
    hint = getattr(lookup,'jp_index_hint',None)
    if (not hint or hint[0] != key or data.get('region') != 'jp'
            or data.get('song_id') is not None or data.get('chart_id') is not None):
        return
    _, artist, version, constants = hint
    rows = lookup.version_table(version, refresh)
    family = 'DX' if key[1] == 'dx' else 'ST'
    hits = [s for s in rows if s.get('type') == family and s.get('isOc') is False
            and isinstance(s.get('title'),str) and normalized(s['title']) == key[0]
            and isinstance(s.get('artist'),str) and normalized(s['artist']) == artist]
    if len(hits) != 1:
        raise Reject('NS_CHART_MISMATCH', '日服备用目录未能按版本、谱种、曲名与曲师确认唯一编号。')
    hit = hits[0]
    sid = hit.get('shortid')
    if (not isinstance(sid,str) or not re.fullmatch('[0-9]{6}',sid)
            or sum(s.get('shortid') == sid for s in rows) != 1
            or type(hit.get('bpm')) not in (int,float) or hit['bpm'] != data.get('bpm')):
        raise Reject('NS_CHART_MISMATCH', '日服备用目录的编号或 BPM 不符。')
    number = int(sid)
    base = number % 10000
    candidate = dict(data, song_id=base, chart_id=number, index_version=version)
    if not _chart_number(candidate) or any(s.get('id') == base for s in songs):
        raise Reject('NS_CHART_MISMATCH', '日服备用编号与已有曲目或谱种冲突。')
    levels = hit.get('levels')
    level = levels.get(str(key[3])) if isinstance(levels,dict) else None
    grade = level.get('raw') if isinstance(level,dict) else None
    if (not isinstance(grade,str) or not re.fullmatch(r'[0-9]{1,2}\.[0-9]',grade)
            or level.get('num') != float(grade)):
        raise Reject('NS_CHART_MISMATCH', '日服备用目录缺少可核实的难度。')
    if data.get('level_value') is not None:
        if float(grade) != data['level_value']:
            raise Reject('NS_CHART_MISMATCH', '日服备用目录的定数与分项曲库不符。')
    elif (grade != data['rating'] + '.0' or len(constants) < 2 or
          any(not isinstance(levels.get(k),dict) or levels[k].get('raw') != v for k,v in constants.items())):
        raise Reject('NS_CHART_MISMATCH', '日服缺少详细定数，未通过同曲多难度交叉核验。')
    return candidate, artist, grade


def _wmc_body(raw, data, artist, *, provenance=None, index_grade=None, related=None):
    """Validate the requested block in isolation, before invoking the Simai reader.

    The generic reader can accept a single block as a local-file convenience.
    That shortcut must never substitute a different difficulty on the network.
    """
    def reject(detail):
        raise Reject('NS_CHART_MISMATCH', '备用谱面' + detail + '，未自动采用。')

    text = raw.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')
    if len(raw) > 1_000_000 or '\0' in text or not text.lstrip().startswith('&'):
        reject('格式异常')
    tags = list(re.finditer(r'(?m)^[ \t]*&([A-Za-z0-9_]{1,40})[ \t]*=', text))
    fields = {}
    for i, tag in enumerate(tags):
        name = tag[1].lower()
        if name in fields:
            reject('字段重复')
        fields[name] = text[tag.end():tags[i+1].start() if i+1 < len(tags) else None].strip()
    number = _chart_number(data)
    sid = fields.get('shortid', '')
    marker = '[DX]' if data['chart_type'] == 'dx' else '[ST]'
    # Some charts retained by the CN catalogue have an [OC] archive prefix.
    # The file must still name the exact family-specific ID and chart constant.
    archived = fields.get('title', '').startswith('[OC]')
    if archived:
        if (data.get('region','cn') != 'cn' or not data.get('level_value')
                or not data.get('bpm') or data.get('untitled')):
            reject('的归档版本无法核对')
        marker = '[OC]'
    title = '' if data.get('untitled') and data['title'] == _untitled(number) else data['title']
    if (not number or not re.fullmatch(r'[0-9]{1,6}', sid) or int(sid) != number
            or normalized(fields.get('title', '')) != normalized(marker + title)
            or not isinstance(artist,str) or 'artist' not in fields or normalized(fields['artist']) != normalized(artist)):
        reject('的编号、曲名、谱种或曲师与曲库不符')
    if not normalized(artist):
        # Blank credits are exceptional. Corroborate a unique, named CN song
        # with exact decimal levels on this and at least two other difficulties.
        if (not related or len(related) < 2 or archived or not title or not data.get('bpm')
                or data.get('region','cn') != 'cn' or not data.get('level_value')
                or any(fields.get('lv_'+i) != v for i,v in related.items())):
            reject('缺少曲师，其他难度也不足以交叉核对')
    tempo = fields.get('wholebpm', '')
    if (not re.fullmatch(r'\d{1,4}(?:\.\d{1,6})?', tempo, re.ASCII)
            or not 0 < float(tempo) < 2000 or (data.get('bpm') and abs(float(tempo)-data['bpm']) > .01)):
        reject('的 BPM 与曲库不符')
    level = str(data['level'])
    rating = fields.get('lv_' + level, '')
    body = fields.get('inote_' + level, '')
    if not body or not re.fullmatch(r'[0-9]{1,2}(?:\.\d|\+)?', rating, re.ASCII):
        reject('缺少所选难度')
    if archived and ('.' not in rating or float(rating) != data['level_value']):
        reject('的归档定数与曲库不符')
    if not normalized(artist) and ('.' not in rating or float(rating) != data['level_value']):
        reject('缺少曲师且定数未通过核对')
    if index_grade is not None and (rating != index_grade or not data.get('index_version')
                                     or fields.get('version') != data['index_version']):
        reject('的版本或定数与版本目录不符')
    # WMC typically publishes the decimal chart constant, LXNS also has a
    # displayed level (e.g. 12+). Do not accept a different constant.
    if rating != data['rating'] and not (index_grade == rating == data['rating'] + '.0'
            and data.get('level_value') is None and data.get('region') == 'jp') and ('.' not in rating or
            rating.split('.')[0] != re.split(r'[.+]', data['rating'])[0] or
            data.get('level_value') is None or float(rating) != data['level_value']):
        reject('的难度与曲库不符')
    if ('&' in body or not re.fullmatch(r'[\dA-Za-z.,:#\(\)\{\}\[\]/\x60\*\^<>!?\-+@_$%\s]*', body, re.ASCII)):
        reject('含有无法核实的内容')
    body = ''.join(body.split())
    if not body.endswith(',E') or ',E,' in body or len(body) > 400_000:
        reject('没有完整且唯一的结尾')
    if archived and provenance is not None:
        provenance['archived'] = True
    return body


class UnusableBody(Reject):
    """An identified song's text failed verification. Never relax the checks."""


def header(data):
    title = data['title'].replace('&', '＆')
    if '\n' in title or '\r' in title:
        raise Reject('NS_CHART_MISMATCH', '无效曲名。')
    level = data['level']
    return f"&title={title}\n&lv_{level}={data['rating']}\n&inote_{level}="


def validate(meta, path, data):
    try:
        project, warnings = core.project(meta, str(path), level=data['level'], offset=0)
    except ValueError as exc:
        if str(exc).startswith('NS_CHART_TIMEOUT'):
            raise Reject('NS_CHART_TIMEOUT', '谱面已取得，本机 Node.js 解析超时。请检查 Node.js，勿重复下载。') from exc
        if str(exc).startswith(('NS_CHART_PARSE','NS_CHART_EMPTY')):
            raise UnusableBody('NS_CHART_MISMATCH','谱面正文未能解析成有效音符，未自动采用。') from exc
        raise
    actual = core.summary(project)
    if warnings:
        raise UnusableBody('NS_CHART_MISMATCH', 'Simai 本地解析出现警告，未自动采用。')
    if actual['total'] != data['total'] or actual['counts'] != data['counts']:
        diff = [f"{k} {actual['counts'][k]}/{data['counts'][k]}" for k in core.KINDS
                if actual['counts'][k] != data['counts'][k]]
        raise UnusableBody('NS_CHART_MISMATCH', 'Simai 与曲库物量不符（解析值/曲库值），'
                     + '、'.join(diff) + '。未自动采用。')


def metadata(data):
    # Avoid introducing additional Simai directives through a title containing '&'.
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).replace('&', r'\u0026').encode()


def checksum(data, text):
    return hashlib.sha256(metadata(data) + b'\n' + text).hexdigest()


def read_cache(meta, path, key=None, *, parsed=None):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 500_000:
            return None
        blob = path.read_bytes()
        first, text = blob.split(b'\n', 1)
        if not first.startswith(b'&notescope=') or len(first) > 4096:
            return None
        data = json.loads(first[len(b'&notescope='):])
        digest = data.pop('sha256')
        actual_key = identity(data)
        if ((key is not None and actual_key != key) or data.get('region', 'cn') not in ('cn', 'jp')
                or not _origin(data)
                or not text.startswith(header(data).encode()) or not text.endswith(b',E\n')
                or checksum(data, text) != digest):
            return None
        if parsed is None:
            validate(meta, path, data)
        elif core.summary(parsed)['counts'] != data['counts'] or len(parsed['notes']) != data['total']:
            return None
        return dict(data, sha256=digest)
    except Reject as exc:
        if exc.code == 'NS_CHART_TIMEOUT':
            raise
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def attach_chart_info(meta, path, project, level):
    """Restore the chart's own facts during offline sync, review and export."""
    data = read_cache(meta, path, parsed=project)
    if (not data or data['level'] != level or normalized(project['title']) != normalized(data['title'])
            or (project['difficulty'] in music.LEVELS and project['difficulty'] != data['difficulty'])):
        return
    project['review_chart'] = dict(
        title=project['title'], chart_type=data['chart_type'], difficulty=data['difficulty'],
        level=data['rating'], level_value=data.get('level_value'), region=data.get('region', 'cn'),
        song_id=data.get('song_id'), chart_id=data.get('chart_id'),
        note_total=data['total'], counts=data['counts'])
    if not project['difficulty']:
        project['difficulty'] = data['difficulty']
    bpm = data.get('bpm')
    if not project['bpm'] and type(bpm) in (int, float) and 0 < bpm < 2000:
        project['bpm'] = bpm


def check_submission(meta, x, project, verified):
    """Check optional search metadata against the parsed chart and bound audio, never use it to score."""
    slot = submission_slot(x, project, verified)
    count = x.get('note_total')
    if 'note_total' in x and (type(count) is not int or count != len(project['notes']) or count < 1):
        raise Reject('NS_CHART_MISMATCH', '总物量与实际谱面不一致，请核对谱面和难度。')
    kind = x.get('chart_type')
    if 'chart_type' in x and kind not in ('dx', 'standard'):
        raise Reject('NS_CHART_MISMATCH', '无法确认谱种。')
    families = {k for k in (kind, verified.get('chart_type')) if k}
    path = Path(x['chart']) if x.get('chart') else None
    cached = False
    if path and path.suffix.lower() == '.txt':
        with path.open('rb') as source:
            cached = source.read(11) == b'&notescope='
        if cached:
            data = read_cache(meta, path, parsed=project)
            if not data or data.get('level') != slot:
                raise Reject('NS_CHART_MISMATCH', '缓存谱面或难度与下载时不一致，请重新核实。')
            if (x.get('title') and normalized(clean_title(x['title'])) != normalized(data['title'])
                    or x.get('difficulty') and difficulty_name(x['difficulty']) != data['difficulty']):
                raise Reject('NS_CHART_MISMATCH', '曲名或难度与已核验的缓存谱面不一致，请重新核实。')
            check_request(data, x)
            families.add(data['chart_type'])
    if not cached and ('chart_region' in x or 'chart_id' in x):
        raise Reject('NS_CHART_MISMATCH', '指定本机谱面时请省略在线查谱用的地区和谱面 ID。')
    if len(families) > 1:
        raise Reject('NS_CHART_MISMATCH', '提交的谱种、缓存谱面与核验音源不一致。')


def save_cache(meta, path, data, body):
    # A single replace publishes both the chart and its public provenance.
    text = (header(data) + body + '\n').encode()
    data['sha256'] = checksum(data, text)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix='.txt', dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(b'&notescope=' + metadata(data) + b'\n' + text)
        validate(meta, tmp, data)
        tmp.replace(path)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def _publish(meta, path, row, body, progress):
    progress('本机解析 Simai，核对 TAP、HOLD、SLIDE、TOUCH 和 BREAK')
    try:
        save_cache(meta, path, row, body)
    except OSError as exc:
        raise Reject('NS_CHART_CACHE', '无法保存公开谱面，请检查本机缓存目录的写入权限和剩余空间。') from exc
    return row


def verified_text(meta, path, data, songs, key, refresh, lookup):
    """Resolve the chart *after* the region and expected counts are fixed.

    A second text source is allowed for a missing, unreadable or incomplete
    transcript. It cannot repair a catalogue conflict or an explicit local file.
    """
    try:
        if data.get('untitled') or data.get('require_number'):
            raise Reject('NS_CHART_NOT_FOUND', '仅用标题页无法区分这张谱面，请按已确认的谱面 ID 核对。')
        page, body = notes_for(*key[:3], refresh, lookup)
    except Reject as exc:
        if exc.code not in ('NS_CHART_NOT_FOUND', 'NS_CHART_UNAVAILABLE'):
            raise
        primary = exc
    except (OSError, HTTPException, UnicodeError) as exc:
        primary = exc
    else:
        try:
            return _publish(meta, path, dict(data, page=page), body, lookup.progress)
        except UnusableBody as exc:
            primary = exc
    number = _chart_number(data)
    index_grade, related = None, None
    if time.monotonic() >= lookup.until:
        raise primary
    if not number:
        try:
            indexed = _jp_number(data, songs, key, lookup, refresh)
        except Reject:
            raise
        except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError) as exc:
            if _timed_out(exc) and getattr(primary, 'code', None) == 'NS_CHART_NOT_FOUND':
                raise
            if isinstance(primary,Reject):
                raise Reject(primary.code, str(primary).split(' · ',1)[-1] + ' WMC 版本目录暂不可用。') from exc
            raise
        if indexed is None:
            raise primary
        data, artist, index_grade = indexed
        number = data['chart_id']
    else:
        matched = [s for s in songs if s.get('id') == data.get('song_id')
                   and normalized(s['title']) == key[0] and isinstance(s.get('artist'), str)]
        if len(matched) != 1:
            raise primary
        artist = matched[0]['artist']
        if not normalized(artist):
            if not key[0] or data.get('region','cn') != 'cn' or not data.get('bpm') or not data.get('level_value'):
                raise primary
            related = {str(r['difficulty']+2):f"{r['level_value']:.1f}"
                       for r in matched[0]['difficulties'].get(key[1],[])
                       if type(r.get('difficulty')) is int and r['difficulty']+2 != data['level']
                       and type(r.get('level_value')) in (int,float) and 0 < r['level_value'] < 20}
            if len(related) < 2:
                raise primary
    reason = ('verification' if isinstance(primary, UnusableBody) else
              'missing' if getattr(primary, 'code', None) == 'NS_CHART_NOT_FOUND' else 'network')
    lookup.progress({'verification': '第一份谱面未通过解析或物量校验',
                     'missing': '第一份谱面缺少所选难度或正文',
                     'network': '第一份谱面暂不可用'}[reason] + '，按相同谱面 ID 核对另一份公开文本')
    try:
        raw = lookup.fetch(WMC.format(number), 1_000_000)
        candidate = dict(data, provider='wmc', fallback_reason=reason)
        body = _wmc_body(raw, data, artist, provenance=candidate, index_grade=index_grade, related=related)
        return _publish(meta, path, candidate, body, lookup.progress)
    except Reject as secondary:
        if secondary.code in ('NS_CHART_CACHE', 'NS_CHART_TIMEOUT'):
            raise
        if reason == 'network' and secondary.code == 'NS_CHART_UNAVAILABLE':
            raise primary
        detail = str(secondary).split(' · ', 1)[-1]
        first = str(primary).split(' · ', 1)[-1] if isinstance(primary, Reject) else 'Simai 目录暂不可用。'
        raise Reject('NS_CHART_MISMATCH', first + ' WMC 核验未通过。' + detail) from secondary
    except (OSError, HTTPException, ValueError) as exc:
        if reason == 'network' or (reason == 'missing' and _timed_out(exc)):
            raise
        # Do not include transport errors, URLs, server content or private paths.
        detail = str(primary).split(' · ', 1)[-1]
        raise Reject(primary.code, detail + ' WMC 备用谱面不可用，已保留原有缓存。') from exc


def resolve(meta, x, *, progress=lambda message: None, cache_root=None):
    region, number = selection(x)
    key = identity(x)
    progress('检查本机 Simai 读取器与谱面缓存')
    if not shutil.which('node.exe' if os.name == 'nt' else 'node'):
        raise Reject('NS_CHART_NODE', '插件找不到 Node.js，未发起下载。请安装 Node.js 并完全退出后重开客户端，或指定本机 CSV 谱面。')
    if not (core.HOME / 'chart-reader.cjs').is_file():
        raise Reject('NS_CHART_READER', '插件缺少 chart-reader.cjs，请重新安装完整插件。')
    # Preserve existing automatic lookups, but isolate deliberate cross-region
    # selections and spelling collisions from one another, including offline.
    slot = key if region is None and number is None else (
        key, region, number, _spelling(x['title']) if number and 'title' in x else None)
    token = hashlib.sha256(json.dumps(slot, ensure_ascii=False).encode()).hexdigest()
    folder = (cache_root or shelf()) / 'online-v1'
    if (str(folder).startswith(('\\\\', '//')) or folder.is_symlink() or folder.parent.is_symlink()):
        raise Reject('NS_CHART_CACHE', '请使用本机可写的谱面缓存目录。')
    path = folder.absolute() / (token + '.txt')
    cached = read_cache(meta, path, None if key[0] is None else key)
    if cached and (identity(cached)[1:] != key[1:] or number and _chart_number(cached) != number
                   or region and cached.get('region', 'cn') != region):
        cached = None
    refresh = bool(x.get('refresh_chart'))

    def result(row, status):
        check_request(row, x)
        progress({'hit': '命中已核验谱面缓存', 'offline': '联网失败，已核验并复用本机缓存',
                  'downloaded': '已下载谱面并核对五项物量'}[status])
        return dict(row, region=row.get('region', 'cn'), chart=str(path),
                    provider=row.get('provider', 'simai'), source=_origin(row), cache=status)

    if cached and not refresh:
        try:
            if 0 <= time.time() - path.stat().st_mtime < FRESH:
                return result(cached, 'hit')
        except OSError:
            cached = None
    data = None
    lookup = Lookup(progress, isolated=cache_root is not None, retry=not cached,
                    optional_cn=region == 'jp' and number is None)
    try:
        try:
            songs = music.catalog(lookup.fetch, refresh=refresh, remember=cache_root is None)
        except (OSError,HTTPException,ValueError,KeyError,TypeError,AttributeError) as error:
            # A deliberate JP selection may use the official list and independent
            # counts even if the optional CN cross-reference is down. Automatic
            # mode still distinguishes a failed connection from an absent title.
            if (region != 'jp' or number is not None or time.monotonic() >= lookup.until
                    or isinstance(error,Reject) and error.code != 'NS_CHART_UNAVAILABLE'):
                raise
            songs = []
            progress('国服编号暂不可用，继续核实已指定的日服曲目和分项物量')
        all_songs = songs
        songs, key = select_number(songs, key, number, x.get('title'))
        miss = CatalogMiss('已指定日服，请核对曲名和版本。')
        if region != 'jp':
            try:
                data = catalog_row(songs, key)
            except CatalogMiss as absent:
                if region == 'cn':
                    raise
                miss = absent
                if cached and cached.get('region', 'cn') != 'jp':
                    # The fresh CN catalogue contradicted this expired CN file.
                    cached = None
                    lookup.retry = True
        if data is None:
            progress('已指定日服，核对日服曲库' if region == 'jp' else '国服未收录这张谱面，正在查询日服')
            data = jp_catalog_row(songs, key, lookup, refresh, miss, number=number)
        if number and sum(1 for s in all_songs if 0 < int(s['id']) < 10000
                          and normalized(s['title']) == key[0] and s['difficulties'].get(key[1])) > 1:
            # Even an apparently unique wiki link cannot establish which
            # artist was intended, including the case of identical note counts.
            data['require_number'] = True
        check_request(data, x)
        row = verified_text(meta, path, data, songs, key, refresh, lookup)
    except (OSError, ValueError, KeyError, TypeError, HTTPException, AttributeError) as exc:
        if isinstance(exc, Reject) and exc.code != 'NS_CHART_UNAVAILABLE':
            raise
        # Older CN files have neither a region nor a constant. A new constant
        # alone does not invalidate an otherwise identical offline chart.
        if cached and lookup.jp_rating is not None and cached['rating'] != lookup.jp_rating:
            cached = None
        if cached and (not data or (
                cached.get('region', 'cn') == data.get('region', 'cn')
                and all(cached.get(k) == v for k, v in data.items() if k != 'level_value'))):
            return result(cached, 'offline')
        if _timed_out(exc):
            reason = '连接或读取超时'
        elif type(getattr(exc, 'code', None)) is int:
            reason = '返回 HTTP ' + str(exc.code)
        elif isinstance(exc, OSError):
            reason = '连接失败'
        else:
            reason = '数据暂不可用'
        guide = '请在网络恢复后再查，或用 chart 指定已核实曲名、谱种和难度的本机 Simai 或 CSV。'
        if x.get('test_id'):
            guide += '沿用原 test_id，无需重开准备。'
        raise Reject('NS_CHART_UNAVAILABLE', lookup.stage + reason + '，没有可用的已核验缓存。'
                     + guide + '请勿猜谱或连续重试。') from exc
    return result(row, 'downloaded')


def diagnose(client, progress=lambda message: None):
    """Explicit network check. Return only shareable facts, no paths or video."""
    start = time.monotonic()
    result = dict(platform=client, version=core.APP_VERSION, chart_download=True, chart_regions=['cn','jp'],
                  node=bool(shutil.which('node.exe' if os.name == 'nt' else 'node')),
                  network_timeout_s=NETWORK_SECONDS, steps=[])

    def step(message):
        progress(message)
        result['steps'].append(dict(at_s=round(time.monotonic()-start, 3), message=message))

    # The parser needs a source stamp. Use this module, never a player file.
    meta = dict(video=__file__, width=640, height=480, duration=180, audio=None)
    try:
        with tempfile.TemporaryDirectory(prefix='notescope-check-') as tmp:
            row = resolve(meta, dict(title='Trrricksters!!', chart_type='dx', difficulty='MASTER',
                                     refresh_chart=True), progress=step, cache_root=Path(tmp))
            result.update(ok=True, chart_id=row['chart_id'], total=row['total'])
    except Reject as exc:
        result.update(ok=False, code=exc.code, message=str(exc))
    except (ValueError, OSError):
        result.update(ok=False, code='NS_CHART_READER', message='请检查临时目录和本机 Node.js 谱面读取器。')
    result['elapsed_s'] = round(time.monotonic()-start, 3)
    return result
