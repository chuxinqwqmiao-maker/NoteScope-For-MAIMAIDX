"""Title confirmation only. No gameplay grades, arbitrary reads or media downloads."""
from __future__ import annotations

import base64
from difflib import SequenceMatcher
import hashlib
from http.client import HTTPException
from importlib.util import find_spec
import io
import json
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image
import chart_source as charts
import music_source as music
from sight import Reject

CARD_SECONDS = 30
CARD_FILE = 'ch_PP-OCRv5_rec_mobile.onnx'
CARD_HASH = '5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5'
CARD_BYTES = 16631306


def _card_model():
    """Check a separately installed local reader. Never fetch weights during a test."""
    from appearance import home
    target = home() / 'card-reader' / CARD_FILE
    try:
        if not target.exists():
            return None, 'absent'
        if target.is_file() and target.stat().st_size == CARD_BYTES:
            h = hashlib.sha256()
            with target.open('rb') as stream:
                for chunk in iter(lambda:stream.read(256*1024),b''):
                    h.update(chunk)
            if h.hexdigest() == CARD_HASH:
                return str(target), 'verified'
    except OSError:
        pass
    return None, 'invalid'


def status():
    # This is dependency discovery, not a claim about OCR accuracy.
    try:
        installed = find_spec('rapidocr_onnxruntime') is not None
    except (ImportError, ValueError):
        installed = False
    _, weights = _card_model()
    return dict(revision=1,portrait_ring=True,title_replay=True,identify=True,
                chart_id=True,chart_region=True,
                card_reader_revision=2, multilingual_weights=weights,
                card_reader_installed=installed,card_reader_timeout_s=CARD_SECONDS)


def _strings(lines):
    """One OCR box may contain the whole title, or one word of the title."""
    words = []
    for box, text, confidence in (lines or []):
        if not isinstance(text, str) or not 0 < len(text) <= 100 or not .65 <= float(confidence) <= 1:
            continue
        text = text.strip()
        if not text or any(c in text for c in ('\n', '\r', '\\', '://')):
            continue
        xs, ys = zip(*box)
        height = max(ys) - min(ys)
        if height <= 0:
            continue
        words.append((min(xs), max(xs), (min(ys)+max(ys))/2, height, text))
    words.sort()
    for i, (_, right, cy, height, text) in enumerate(words[:100]):
        yield text
        for left, edge, y, h, next_word in words[i+1:100]:
            if left-right > 2*height:
                break
            if left < right - height*.3 or abs(y-cy) > min(height,h)*.6 or not .5 < h/height < 2:
                continue
            text += ' ' + next_word
            if len(text) > 100:
                break
            right = edge
            yield text


def _fix_short_scores(reader):
    """Undo the extra zero in old RapidOCR means, only if the decoder has that bug."""
    recognizer = getattr(reader,'text_recognizer',None)
    decode = getattr(recognizer,'postprocess_op',None)
    if not callable(getattr(decode,'decode',None)):
        return
    try:
        # A single token with probability 1 must have a mean of 1. RapidOCR
        # 1.2.3 averages an extra 1e-50, making all single glyphs score <= .5.
        probe = decode.decode([[1]],[[1.0]],is_remove_duplicate=True)
        if len(probe)!=1 or abs(float(probe[0][1])-.5)>1e-6:
            return
    except (AttributeError,TypeError,ValueError,IndexError,KeyError):
        return
    def corrected(preds, label=None):
        if label is not None:
            return decode(preds,label)
        out = decode(preds)
        # Count the nonblank CTC tokens after repeated neighbours collapse.
        # A dictionary token may contain more than one Unicode character.
        import numpy as np
        winners = preds.argmax(axis=2)
        keep = winners != 0
        keep[:,1:] &= winners[:,1:] != winners[:,:-1]
        counts = np.count_nonzero(keep,axis=1)
        return [(text,min(1.,float(score)*(n+1)/n) if n else 0.)
                for (text,score),n in zip(out,counts)]
    recognizer.postprocess_op = corrected


def _reread_small(reader, pixels, lines):
    """Retry a few narrow, faint title strips only. No second detector pass."""
    if not callable(getattr(reader,'get_crop_img_list',None)) or not callable(getattr(reader,'text_recognizer',None)):
        return
    import cv2
    import numpy as np
    remaining = 3
    for box, original, score in lines:
        if not original or float(score) >= .99 or not re.search(r'[\u3040-\u30ff\u3400-\u9fff]', original):
            continue
        xs,ys=zip(*box)
        width,height=max(xs)-min(xs),max(ys)-min(ys)
        if not (8 <= height <= 28 and 8*height <= width <= min(28*height,640)):
            continue
        # Never transcribe text spanning two different time cells.
        if int(min(xs)*3/pixels.shape[1]) != int(max(xs)*3/pixels.shape[1]):
            continue
        remaining -= 1
        try:
            strip=reader.get_crop_img_list(pixels,[np.asarray(box,dtype=np.float32)])[0]
            if strip.shape[0] > 0 and strip.shape[1] <= 30*strip.shape[0]:
                sharp=cv2.addWeighted(strip,2.25,cv2.GaussianBlur(strip,(0,0),2),-1.25,0)
                text,confidence=reader.text_recognizer([sharp])[0][0]
                if (len(original)+2 <= len(text) <= 100 and float(confidence) >= .85
                        and len(set(text) & set(original))>=3):
                    yield box,text,confidence
        except (cv2.error,ValueError,IndexError,TypeError,RuntimeError,AttributeError):
            # The first pass is still usable with readers lacking this API.
            pass
        if not remaining:
            break


def _worker(item):
    """Run only in the disposable card-reading child, never the MCP server."""
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    from rapidocr_onnxruntime import RapidOCR
    # The pinned RapidOCR 1.2.3 silently ignores the thread kwargs below.
    # Configure the three sessions only inside this process, without changing
    # installed packages, other readers, or the judge's ONNX settings.
    from rapidocr_onnxruntime import utils
    if hasattr(utils, 'SessionOptions'):
        factory = utils.SessionOptions
        def limited_options():
            opts = factory()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            return opts
        utils.SessionOptions = limited_options
    model,_ = _card_model()
    options = {'rec_model_path':model} if model else {}
    reader = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, **options)
    _fix_short_scores(reader)
    for key in ('overview', 'title'):
        if not item.get(key):
            continue
        with Image.open(io.BytesIO(base64.b64decode(item[key]['data'], validate=True))) as im:
            # The lower row of the overview is gameplay, not title evidence.
            height = item.get('opening_height', im.height) if key == 'overview' else im.height
            rows = 1 if key == 'overview' else 2
            height = min(height,im.height)
            # A wide grid fits in one detector pass. Split tall phone galleries
            # before resizing so small titles on the cabinet stay legible.
            batches = rows if height > 1100 else 1
            for batch in range(batches):
                panel = im.crop((0,batch*height//batches,im.width,(batch+1)*height//batches)).convert('RGB')
                panel.thumbnail((1536,1100))
                pixels = np.asarray(panel)[:,:,::-1].copy()
                lines, _ = reader(pixels)
                # Never join words across timestamps or count repeated boxes
                # within one timestamp as independent votes.
                tiles = {}
                originals = list(lines or ())
                for line in originals+list(_reread_small(reader,pixels,originals)):
                    xs, ys = zip(*line[0])
                    if int(3*min(xs)/panel.width) != int(3*max(xs)/panel.width):
                        continue
                    if batches < rows and int(rows*min(ys)/panel.height) != int(rows*max(ys)/panel.height):
                        continue
                    col = min(2, int(3*(min(xs)+max(xs))/(2*panel.width)))
                    row = batch if batches == rows else min(rows-1, int(rows*(min(ys)+max(ys))/(2*panel.height)))
                    tiles.setdefault((row,col),[]).append(line)
                for lines in tiles.values():
                    yield from {charts.normalized(name):name for name in _strings(lines)}.values()


def _read_cards(item):
    """Pipe only the bound previews. No filenames, user paths or temporary images."""
    cards = {k:item[k] for k in ('overview','title','opening_height') if k in item}
    if 'overview' not in cards:
        return []
    out = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--cards'],
                         input=json.dumps(cards).encode(),timeout=CARD_SECONDS,check=True,
                         stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return json.loads(out.stdout)


def _queries(item, progress):
    # Opt-in fallback for identification only. No title text is sent over HTTP.
    progress('正在本机读取开场曲名卡，只返回能在曲库中核对的候选')
    rejected = {'track', 'music', 'expert', 'master', 'remaster', 'basic', 'advanced',
                'achievement', 'perfect', 'clear', 'score', 'combo', 'maimai', 'maimaidx',
                'critical', 'great', 'good', 'miss', 'ready', 'start', 'deluxe'}
    words, levels, families = {}, set(), set()
    votes = {}
    try:
        for name in _read_cards(item):
            # Only explicit badge text on a single line can suggest a family.
            # An isolated DX logo appears even on a standard chart.
            badge = re.fullmatch(r'(dx|standard|std|st|sd|标准)?(basic|advanced|expert|master|re:?master)',
                                 charts.normalized(name))
            if badge:
                levels.add(charts.difficulty_name(badge[2]))
                if badge[1]:
                    families.add('dx' if badge[1]=='dx' else 'standard')
                continue
            part = music.slug(name)
            if (part in rejected or part in ('dx','st','sd','lv','id','fc','ap','bpm')
                    or re.fullmatch(r'(?:track|曲目|bpm)\d+|\d+(?:bpm|s)',part)):
                continue
            key = charts.normalized(name)
            if not key:
                continue
            votes[key] = votes.get(key,0)+1
            # Short CJK names are common. Single glyphs, symbols and pure
            # numbers can also be scores, so require separate matching crops.
            if (len(part)<2 or part.isnumeric()) and votes[key]<2:
                continue
            words.setdefault(key,name)
    except subprocess.TimeoutExpired:
        return [], 'timeout', {}
    except (ImportError, OSError, subprocess.SubprocessError, ValueError, TypeError):
        # Optional OCR may be missing or unable to initialize. Never suppress chart
        # errors, reuse a partial result, expose recognized usernames, or run a scan.
        return [], 'unavailable', {}
    hints = {}
    if len(levels)==1:
        hints['difficulty'] = levels.pop()
        if len(families)==1:
            hints['chart_type'] = families.pop()
    ordered=sorted(words,key=lambda key:(votes[key],len(key)),reverse=True)
    return [words[k] for k in ordered[:28]], 'read' if words else 'empty', hints


_KANA = {code: code-0x60 for code in range(0x30a1,0x30f7)}


def _rank(query, title, *, from_player=False):
    normal, part = query
    if normal == charts.normalized(title):
        return 4
    key = music.slug(title)
    # "六兆" also satisfies Python's isnumeric(). Preserve the numeric
    # guard for OCR and decimal digits, including full-width digits.
    short_cjk = from_player and re.fullmatch(r'[\u3040-\u30ff\u3400-\u9fff]{2,3}',part)
    if len(part)<2 or part.isnumeric() and not short_cjk or not key:
        return 0
    if key == part:
        return 3  # Punctuation can be significant. Still require confirmation.
    # Two printed East Asian characters can be useful when supplied by
    # the player. Never use such a short substring to match noisy OCR.
    if (len(part) >= 4 or short_cjk) and part in key:
        return 2
    # Small kana can switch scripts in OCR. Never use this normalization
    # for chart identity, downloads or the cache.
    if len(part) == len(key) and len(key) >= 3 and part.translate(_KANA) == key.translate(_KANA):
        return .97
    # Long Japanese lines are often squeezed into a short title card. Accept
    # missing glyphs only for suggestions, with no substitutions or reordering.
    if (9 <= len(part) < len(key) <= 2*len(part) and len(set(part)) >= 6
            and (key.startswith(part[:2]) or key.endswith(part[-2:]))
            and len(re.findall(r'[\u3040-\u30ff\u3400-\u9fff]',part)) >= 6):
        letters = iter(key)
        if all(c in letters for c in part):
            return .7 + .1*len(part)/len(key)
    if (len(part) >= 6 and len(key) >= 6 and abs(len(part)-len(key)) <= max(2,len(part)//5)
            and len(set(part) & set(key)) >= 3):
        ratio = SequenceMatcher(None,part,key,autojunk=False).ratio()
        if ratio >= .82:
            return ratio
    return 0


def _matches(songs, queries, kind, diff, region, expected_total, *, from_player=False):
    for song in songs:
        title = song.get('title')
        if not isinstance(title, str) or not 0 < len(title) <= 192:
            continue
        try:
            charts.clean_title(title)
        except Reject:
            continue
        rank = max((_rank(q,title,from_player=from_player) for q in queries),default=0)
        if not rank:
            continue
        cn = region == 'cn'
        base = song.get('id')
        if cn and (type(base) is not int or not 0 < base < 10000):
            continue
        if not cn and song.get('lev_utage'):
            continue
        for family in (kind,) if kind else ('dx','standard'):
            levels = []
            if cn:
                for row in (song.get('difficulties') or {}).get(family,[]):
                    i = row.get('difficulty')
                    if type(i) is not int or not 0 <= i < len(music.LEVELS):
                        continue
                    level, count = music.LEVELS[i], (row.get('notes') or {}).get('total')
                    if diff and level != diff or expected_total and expected_total != count:
                        continue
                    levels.append(dict(difficulty=level, rating=str(row.get('level',''))[:8],
                                       note_total=count if type(count) is int else None))
            else:
                for level, suffix in zip(music.LEVELS,charts.JP_LEVELS):
                    rating = song.get(('dx_lev_' if family == 'dx' else 'lev_') + suffix)
                    if rating and (not diff or level == diff):
                        levels.append(dict(difficulty=level, rating=str(rating)[:8]))
            if not levels:
                continue
            match = {4:'exact',3:'punctuation',2:'partial'}.get(rank,'similar')
            result = dict(title=title, region=region, chart_type=family, levels=levels, match=match)
            artist = song.get('artist')
            if isinstance(artist,str) and artist.strip():
                result['artist'] = ' '.join(artist.split())[:160]
            if cn:
                result['chart_id'] = base + (10000 if family=='dx' else 0)
                if type(song.get('bpm')) in (int,float) and 0 < song['bpm'] < 2000:
                    result['bpm'] = song['bpm']
            yield rank, result


def _ranked(results):
    # The same family in both regions only needs to be shown once. Retain
    # duplicate CN titles with different IDs so ambiguity remains visible.
    if any(rank==4 for rank,_ in results):
        results = [(rank,r) for rank,r in results if rank==4]
    seen, choices = set(), []
    for _, row in sorted(results,key=lambda pair:(-pair[0],len(pair[1]['title']))):
        key = (charts.normalized(row['title']), row['chart_type'], charts.normalized(row.get('artist','')))
        if row['region']=='jp' and key in seen:
            continue
        seen.add(key)
        choices.append(row)
        if len(choices) == 6:
            break
    return choices


def _jp_ids(rows, cn):
    """Offer a family-specific ID only if both official title and artist agree."""
    for _, row in rows:
        artist = charts.normalized(row.get('artist',''))
        if not artist:
            continue
        ids = {s['id'] for s in cn if type(s.get('id')) is int and 0 < s['id'] < 10000
               and charts.normalized(s['title']) == charts.normalized(row['title'])
               and charts.normalized(s.get('artist') or '') == artist}
        if len(ids) == 1:
            row['chart_id'] = ids.pop() + (10000 if row['chart_type']=='dx' else 0)
    return rows


def after_miss(x, item, *, ambiguous=False):
    """Offer corrections from the already-read tables only. No second lookup."""
    if item is None or not x.get('title') or x.get('chart_id') is not None:
        return
    name=charts.clean_title(x['title'])
    queries=[(charts.normalized(name),music.slug(name))]
    kind,diff=x.get('chart_type'),charts.difficulty_name(x.get('difficulty'))
    results=[]
    jp=charts._indexes.get(charts.JP_SONGS)
    cn=music.chart_catalog()
    for region,rows in [('cn',cn),('jp',jp[1] if jp else ())]:
        if x.get('chart_region') and x['chart_region'] != region:
            continue
        hits = list(_matches(rows,queries,kind if ambiguous else None,diff if ambiguous else None,
                             region,x.get('note_total'),from_player=True))
        for rank,row in (_jp_ids(hits,cn) if region=='jp' else hits):
            # A different family or level is shown only for an exact title.
            if rank==4 or (row['chart_type']==kind and any(l['difficulty']==diff for l in row['levels'])):
                results.append((rank,row))
    choices=_ranked(results)
    if choices:
        return dict(state='song_candidates',needs_confirmation=True,reason='NS_CHART_NOT_FOUND',
                    song_candidates=choices,test_id=x['test_id'],scene=item.get('screening',{}).get('layout'),
                    message=('同名谱面有多张，请按曲师、BPM 和物量核对，确认后加 chart_id 选谱。' if ambiguous else
                             '未找到指定组合。请对照曲名卡核对曲名、谱种和难度，可用 replay=title 补看。') +
                            '沿用 test_id 重新选谱。未下载候选谱面，未启动判定。')


def identify(meta, x, item, progress):
    if (any(x.get(k) is not None for k in ('chart','replay','offset','anchors','reference_id','region','times'))
            or x.get('check_sync') or x.get('preedit')):
        raise Reject('NS_CHART_IDENTITY','确认曲名时不传谱面文件、回看或校时参数。')
    kind = x.get('chart_type')
    region, number = charts.selection(x)
    if number is not None:
        raise Reject('NS_CHART_IDENTITY','查曲候选请省略 chart_id。已确认编号时请去掉 identify，传谱种和难度查谱。')
    diff = charts.difficulty_name(x.get('difficulty'))
    if (kind is not None and kind not in ('dx','standard')) or ('difficulty' in x and not diff):
        raise Reject('NS_CHART_IDENTITY','请核对谱种、难度，不确定的项目请省略。')
    if 'note_total' in x and (type(x['note_total']) is not int or x['note_total'] < 1):
        raise Reject('NS_CHART_IDENTITY','请提供正整数物量，或省略 note_total。')
    result = dict(state='song_candidates', needs_confirmation=True, song_candidates=[],
                  message='只列出曲库候选，未开始校时或判定。对照原片确认完整曲名、谱种和难度，再去掉 identify 传给 notescope_chart。')
    if item is not None:
        result['test_id'] = x['test_id']
        result['scene'] = item.get('screening',{}).get('layout')
    if x.get('title') is not None:
        names = [charts.clean_title(x['title'])]
    else:
        if item is None or item.get('started'):
            raise Reject('NS_CHART_IDENTITY','请提供可辨认的部分曲名，或传入本次独立测试的 video、test_id。')
        names, result['card_reader'], hints = _queries(item,progress)
        if hints:
            # Unconfirmed badge hints must not filter a conflicting catalogue.
            result['card_hints'] = hints
    if not names:
        why = {'unavailable':'本机曲名读字工具不可用。','timeout':'本机读字超时，已结束本次读字。'}.get(
            result.get('card_reader'),'曲名卡没有读到可用曲名。')
        result['message']=why+'请直接看 replay=title 补图，或用当前 test_id 传入能辨认的部分 title 查曲。'
        return result
    queries = [(charts.normalized(n),music.slug(n)) for n in names]
    lookup = charts.Lookup(progress)
    def matches(rows, region):
        return list(_matches(rows,queries,kind,diff,region,x.get('note_total'),
                             from_player=x.get('title') is not None))
    refresh = bool(x.get('refresh_chart'))
    results, cn = [], ()
    unavailable = []
    try:
        cn = music.catalog(lookup.fetch,refresh=refresh)
    except (OSError,ValueError,HTTPException,TypeError,KeyError,AttributeError):
        unavailable.append('cn')
        cn = music.chart_catalog()
    if region != 'jp':
        results = matches(cn,'cn')
    if region != 'cn' and not any(rank==4 for rank,_ in results):
        try:
            results.extend(_jp_ids(matches(lookup.jp_table(charts.JP_SONGS,refresh),'jp'),cn))
        except (OSError,ValueError,HTTPException,TypeError,KeyError,AttributeError):
            unavailable.append('jp')
    if unavailable:
        result['unavailable'] = unavailable
    result['song_candidates'] = _ranked(results)
    if not result['song_candidates']:
        result['message']=('曲库连接不完整。' if unavailable else '') + '没有可核对的候选。请核实曲名卡或补充曲名、谱种和难度，沿用原准备编号。'
    elif result.get('card_hints'):
        result['message'] += ' card_hints 是画面线索，如与候选冲突，请核对曲名卡或结算画面。'
    return result


if __name__ == '__main__' and sys.argv[1:] == ['--cards']:
    cards = json.loads(sys.stdin.buffer.read(12_000_000))
    sys.stdout.buffer.write(json.dumps(list(_worker(cards))).encode())
