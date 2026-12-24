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

import core
import music_source as music
from appearance import home
from sight import Reject

PAGES = {'standard': 32, 'dx': 808}
PAGE = 'https://w.atwiki.jp/simai/pages/{}.html'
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


class Lookup:
    def __init__(self, progress, *, isolated=False):
        self.until = time.monotonic() + NETWORK_SECONDS
        self.progress = progress
        self.indexes = {} if isolated else _indexes
        self.stage = '落雪曲库'

    def fetch(self, url, limit):
        if url == music.CAT:
            self.stage = '落雪曲库 maimai.lxns.net'
        elif url == JP_SONGS:
            self.stage = '日服官方曲目 maimai.sega.jp'
        elif url == JP_CHARTS:
            self.stage = '日服分项物量 arcade-songs (dp4p6x0xfi5o9.cloudfront.net)'
        elif url in (PAGE.format(p) for p in PAGES.values()):
            self.stage = 'Simai 目录 w.atwiki.jp'
        else:
            self.stage = 'Simai 谱面页 w.atwiki.jp'
        self.progress('正在读取 ' + self.stage)
        if self.until <= time.monotonic():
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
            data, error = result.get(timeout=max(0, self.until - time.monotonic()))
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


def shelf():
    return Path(os.environ.get('NOTESCOPE_CHARTS') or home() / 'charts').expanduser()


def normalized(text):
    # Punctuation is significant. For example a suffix can distinguish two songs.
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def identity(x):
    title = x.get('title')
    kind, difficulty = x.get('chart_type'), x.get('difficulty')
    if (not isinstance(title, str) or not title.strip() or len(title) > 192
            or re.search(r'[\x00-\x1f\\]|://|^/|^[a-zA-Z]:/', title)
            or kind not in ('standard', 'dx') or difficulty not in music.LEVELS):
        raise Reject('NS_CHART_IDENTITY', '请核实曲名 title、谱种 chart_type（dx 或 standard）和难度 difficulty（BASIC 至 Re:MASTER）。')
    level = music.LEVELS.index(difficulty) + 2
    if x.get('level', level) != level:
        raise Reject('NS_CHART_MISMATCH', '难度与 Simai inote 编号不符。自动查谱请省略 level。')
    return normalized(title), kind, difficulty, level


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
    """Only an absent CN chart can fall back. Never bypass a conflict."""

    def __init__(self, detail):
        self.detail = detail
        super().__init__('NS_CHART_NOT_FOUND', detail)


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
        raise Reject('NS_CHART_NOT_FOUND', '国服存在多张同名同难度谱面，请核实版本或指定本机谱面。')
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
    data = dict(title=title, chart_type=kind, difficulty=difficulty, level=level,
                song_id=song_id, chart_id=chart_id, rating=rating, bpm=bpm, counts=counts, total=total)
    # Never substitute the lower bound of a displayed level for a constant.
    if re.fullmatch(r'[0-9]{1,2}\.[0-9]', str(constant)) and 0 < float(constant) < 20:
        data['level_value'] = float(constant)
    return data


def jp_catalog_row(songs, key, lookup, refresh, miss):
    """SEGA establishes availability. arcade-songs supplies independent counts."""
    name, kind, difficulty, level = key
    field = ('dx_lev_' if kind == 'dx' else 'lev_') + JP_LEVELS[level - 2]
    candidates = [s for s in lookup.jp_table(JP_SONGS, refresh)
                  if s.get(field) and not s.get('lev_utage')]
    official = [s for s in candidates if normalized(s['title']) == name]
    if not official:
        hint = title_hint(candidates, name)
        if hint in miss.detail:
            hint = ''
        raise Reject('NS_CHART_NOT_FOUND', '日服也没有对应的曲名、谱种和难度。' + hint + miss.detail)
    if len(official) != 1:
        raise Reject('NS_CHART_NOT_FOUND', '日服同名谱面不唯一，请核实版本或指定本机谱面。')
    song = official[0]
    artist = normalized(song['artist'])
    family = 'dx' if kind == 'dx' else 'std'
    rank = difficulty.lower().replace(':', '')
    hits = [(s, row) for s in lookup.jp_table(JP_CHARTS, refresh)
            if normalized(s['title']) == name and artist and normalized(s['artist']) == artist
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
    data['region'] = 'jp'
    return data


def check_request(data, x):
    if (x.get('note_total') is not None and x['note_total'] != data['total']
            or x.get('bpm') and data.get('bpm') and abs(x['bpm'] - data['bpm']) > 1):
        raise Reject('NS_CHART_MISMATCH', '指定的总物量或 BPM 与曲库不一致，请核对版本。')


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
        raise
    actual = core.summary(project)
    if warnings:
        raise Reject('NS_CHART_MISMATCH', 'Simai 本地解析出现警告，未自动采用。')
    if actual['total'] != data['total'] or actual['counts'] != data['counts']:
        diff = [f"{k} {actual['counts'][k]}/{data['counts'][k]}" for k in core.KINDS
                if actual['counts'][k] != data['counts'][k]]
        raise Reject('NS_CHART_MISMATCH', 'Simai 与曲库物量不符（解析值/曲库值），'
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
                or type(data['page']) is not int or not 0 < data['page'] < 10**7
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
    count = x.get('note_total')
    if 'note_total' in x and (type(count) is not int or count != len(project['notes']) or count < 1):
        raise Reject('NS_CHART_MISMATCH', '总物量与实际谱面不一致，请核对谱面和难度。')
    kind = x.get('chart_type')
    if 'chart_type' in x and kind not in ('dx', 'standard'):
        raise Reject('NS_CHART_MISMATCH', '无法确认谱种。')
    families = {k for k in (kind, verified.get('chart_type')) if k}
    path = Path(x['chart']) if x.get('chart') else None
    if path and path.suffix.lower() == '.txt':
        with path.open('rb') as source:
            cached = source.read(11) == b'&notescope='
        if cached:
            data = read_cache(meta, path, parsed=project)
            if not data or data.get('level') != x.get('level', 5):
                raise Reject('NS_CHART_MISMATCH', '缓存谱面或难度与下载时不一致，请重新核实。')
            families.add(data['chart_type'])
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


def resolve(meta, x, *, progress=lambda message: None, cache_root=None):
    key = identity(x)
    progress('检查本机 Simai 读取器与谱面缓存')
    if not shutil.which('node.exe' if os.name == 'nt' else 'node'):
        raise Reject('NS_CHART_NODE', '插件找不到 Node.js，未发起下载。请安装 Node.js 并完全退出后重开客户端，或指定本机 CSV 谱面。')
    if not (core.HOME / 'chart-reader.cjs').is_file():
        raise Reject('NS_CHART_READER', '插件缺少 chart-reader.cjs，请重新安装完整插件。')
    token = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
    folder = (cache_root or shelf()) / 'online-v1'
    if (str(folder).startswith(('\\\\', '//')) or folder.is_symlink() or folder.parent.is_symlink()):
        raise Reject('NS_CHART_CACHE', '请使用本机可写的谱面缓存目录。')
    path = folder.absolute() / (token + '.txt')
    cached = read_cache(meta, path, key)
    refresh = bool(x.get('refresh_chart'))

    def result(row, status):
        check_request(row, x)
        progress({'hit': '命中已核验谱面缓存', 'offline': '联网失败，已核验并复用本机缓存',
                  'downloaded': '已下载谱面并核对五项物量'}[status])
        return dict(row, region=row.get('region', 'cn'), chart=str(path),
                    source=PAGE.format(row['page']), cache=status)

    if cached and not refresh:
        try:
            if 0 <= time.time() - path.stat().st_mtime < FRESH:
                return result(cached, 'hit')
        except OSError:
            cached = None
    data = None
    lookup = Lookup(progress, isolated=cache_root is not None)
    try:
        songs = music.catalog(lookup.fetch, refresh=refresh, remember=cache_root is None)
        try:
            data = catalog_row(songs, key)
        except CatalogMiss as miss:
            progress('国服未收录这张谱面，正在查询日服')
            data = jp_catalog_row(songs, key, lookup, refresh, miss)
        check_request(data, x)
        page, body = notes_for(*key[:3], refresh, lookup)
    except (OSError, ValueError, KeyError, TypeError, HTTPException, AttributeError) as exc:
        if isinstance(exc, Reject) and exc.code != 'NS_CHART_UNAVAILABLE':
            raise
        # Older CN files have neither a region nor a constant. A new constant
        # alone does not invalidate an otherwise identical offline chart.
        if cached and (not data or (
                cached.get('region', 'cn') == data.get('region', 'cn')
                and all(cached.get(k) == v for k, v in data.items() if k != 'level_value'))):
            return result(cached, 'offline')
        if isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError):
            reason = '连接或读取超时'
        elif type(getattr(exc, 'code', None)) is int:
            reason = '返回 HTTP ' + str(exc.code)
        elif isinstance(exc, OSError):
            reason = '连接失败'
        else:
            reason = '数据暂不可用'
        raise Reject('NS_CHART_UNAVAILABLE', lookup.stage + reason + '，没有可用的已核验缓存。请检查网络或指定本机谱面，勿原样重试。') from exc
    data['page'] = page
    progress('本机解析 Simai，核对 TAP、HOLD、SLIDE、TOUCH 和 BREAK')
    try:
        save_cache(meta, path, data, body)
    except OSError as exc:
        raise Reject('NS_CHART_CACHE', '无法保存公开谱面，请检查本机缓存目录的写入权限和剩余空间。') from exc
    return result(data, 'downloaded')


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
