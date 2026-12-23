"""Look up public Simai data by chart identity. No video, local path or user query goes on the wire."""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata

import core
import music_source as music
from appearance import home
from sight import Reject

PAGES = {'standard': 32, 'dx': 808}
PAGE = 'https://w.atwiki.jp/simai/pages/{}.html'
LINK = re.compile(r'(?:(?:https?:)?//w\.atwiki\.jp)?/simai/pages/([1-9]\d{0,6})\.html')
SUFFIX = {'standard': '〈スタンダード〉', 'dx': '〈でらっくす〉'}
FRESH = 7 * 86400
INDEX_TTL = 3600
_indexes = {}


def shelf():
    return Path(os.environ.get('NOTESCOPE_CHARTS') or home() / 'charts').expanduser()


def normalized(text):
    # Punctuation is significant. For example a suffix can distinguish two songs.
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def identity(x):
    title = x.get('title')
    kind, difficulty = x.get('chart_type'), x.get('difficulty')
    if (not isinstance(title, str) or not title.strip() or len(title) > 130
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


def wiki(page, difficulty=None):
    parser = Wiki(difficulty)
    raw = music.get(PAGE.format(page), 4_000_000)
    parser.feed(raw.decode('utf-8-sig'))
    parser.close()
    return parser


def notes_for(name, kind, difficulty, refresh):
    item = _indexes.get(kind)
    if refresh or not item or time.monotonic() - item[0] >= INDEX_TTL:
        links = wiki(PAGES[kind]).links
        if not links:
            raise Reject('NS_CHART_UNAVAILABLE', '公开谱面目录暂不可用，可使用已核实的本机谱面。')
        _indexes[kind] = time.monotonic(), links
    ids = _indexes[kind][1].get(name, ())
    if len(ids) != 1:
        raise Reject('NS_CHART_NOT_FOUND', '公开目录中没有唯一匹配的曲名和谱种。请核实曲名或使用本机谱面。')
    page = next(iter(ids))
    doc = wiki(page, difficulty)
    if normalized(doc.title.removesuffix(SUFFIX[kind])) != name:
        raise Reject('NS_CHART_MISMATCH', '公开页面的曲名或谱种不符，未缓存。')
    if len(doc.sections) != 1:
        raise Reject('NS_CHART_NOT_FOUND', '公开页面没有唯一对应的难度。')
    text = ''.join(doc.sections[0])
    text = re.sub(r'\|\|[^\r\n]*', '', text)
    text = ''.join(text.split())
    if not text or not text.endswith(',E'):
        raise Reject('NS_CHART_NOT_FOUND', '该难度未收录或谱面缺少完整结尾。')
    if len(text) > 400_000 or not re.fullmatch(r'[\dA-Za-z.,:#\(\)\{\}\[\]/\x60\*\^<>!?\-+@_$%]*', text, re.ASCII):
        raise Reject('NS_CHART_MISMATCH', '公开谱面包含无法核实的内容，未缓存。')
    return page, text


def catalog_row(songs, key):
    name, kind, difficulty, level = key
    matches = []
    for s in songs:
        if normalized(s['title']) != name or not 0 < int(s['id']) < 10000:
            continue
        for row in s['difficulties'].get(kind, []):
            if row['difficulty'] == level - 2:
                matches.append((s, row))
    if len(matches) != 1:
        raise Reject('NS_CHART_NOT_FOUND', '落雪曲库未唯一确认这首曲目的谱种与难度，请核实画面。')
    song, row = matches[0]
    notes = row.get('notes') or {}
    counts = {k: notes.get(k.lower()) for k in core.KINDS}
    total = notes.get('total')
    if (not all(type(v) is int and v >= 0 for v in counts.values())
            or type(total) is not int or total <= 0 or sum(counts.values()) != total):
        raise Reject('NS_CHART_MISMATCH', '曲库缺少完整分项物量，未自动采用。')
    song_id = int(song['id'])
    rating = str(row.get('level', ''))
    if not re.fullmatch(r'\d{1,2}(?:\+|\.\d)?', rating):
        raise Reject('NS_CHART_MISMATCH', '曲库等级无法确认。')
    return dict(title=song['title'], chart_type=kind, difficulty=difficulty, level=level,
                song_id=song_id, chart_id=song_id + (10000 if kind == 'dx' else 0),
                rating=rating, bpm=song.get('bpm'), counts=counts, total=total)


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
    project, warnings = core.project(meta, str(path), level=data['level'], offset=0)
    actual = core.summary(project)
    if warnings or actual['total'] != data['total'] or actual['counts'] != data['counts']:
        raise Reject('NS_CHART_MISMATCH', 'Simai 解析有警告或五项物量与曲库不一致，未自动采用。')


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
        if ((key is not None and actual_key != key) or type(data['page']) is not int or not 0 < data['page'] < 10**7
                or not text.startswith(header(data).encode()) or not text.endswith(b',E\n')
                or checksum(data, text) != digest):
            return None
        if parsed is None:
            validate(meta, path, data)
        elif core.summary(parsed)['counts'] != data['counts'] or len(parsed['notes']) != data['total']:
            return None
        return dict(data, sha256=digest)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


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


def resolve(meta, x):
    key = identity(x)
    token = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
    folder = shelf() / 'online-v1'
    if (str(folder).startswith(('\\\\', '//')) or folder.is_symlink() or folder.parent.is_symlink()):
        raise Reject('NS_CHART_CACHE', '请使用本机可写的谱面缓存目录。')
    path = folder.absolute() / (token + '.txt')
    cached = read_cache(meta, path, key)
    refresh = bool(x.get('refresh_chart'))

    def result(row, status):
        check_request(row, x)
        return dict(row, chart=str(path), source=PAGE.format(row['page']), cache=status)

    if cached and not refresh:
        try:
            if 0 <= time.time() - path.stat().st_mtime < FRESH:
                return result(cached, 'hit')
        except OSError:
            cached = None
    data = None
    try:
        data = catalog_row(music.catalog(), key)
        check_request(data, x)
        page, body = notes_for(*key[:3], refresh)
    except (OSError, ValueError, KeyError, TypeError, HTTPException, AttributeError) as exc:
        if isinstance(exc, Reject) and exc.code != 'NS_CHART_UNAVAILABLE':
            raise
        if cached and (not data or all(cached.get(k) == v for k, v in data.items())):
            return result(cached, 'offline')
        raise Reject('NS_CHART_UNAVAILABLE', '曲库或公开谱面暂不可用，且没有通过验证的缓存。请核实本机候选。') from exc
    data['page'] = page
    try:
        save_cache(meta, path, data, body)
    except OSError as exc:
        raise Reject('NS_CHART_CACHE', '无法保存公开谱面，请检查本机缓存目录的写入权限和剩余空间。') from exc
    return result(data, 'downloaded')
