"""Title confirmation only. No gameplay grades, arbitrary reads or media downloads."""
from __future__ import annotations

import base64
from difflib import SequenceMatcher
import hashlib
from http.client import HTTPException
from importlib.util import find_spec
from itertools import combinations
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


def _badge(text):
    match = re.fullmatch(r'(dx|standard|std|st|sd|标准)?(basic|advanced|expert|master|re:?master)'
                         r'(?:(?:lv\.?)?\d{1,2}(?:\+|\.\d)?)?', charts.normalized(text))
    if match:
        family = ('dx' if match[1]=='dx' else 'standard') if match[1] else None
        return charts.difficulty_name(match[2]), family


def _title_rows(parts, x, y, width, height):
    """Join adjacent fragments on one line within this card, never across frames."""
    rows = []
    for left, right, cy, h, word, score in sorted(parts):
        if h <= 0 or right <= left:
            continue
        for i,(lo, end, mid, size, text, conf) in enumerate(rows):
            if (abs(cy-mid) <= .5*min(size,h) and .5 < h/size < 2 and
                    -.22*min(size,h) <= left-end <= 1.35*min(size,h)):
                rows[i] = lo, right, mid, size, text+word, min(conf,score)
                break
        else:
            rows.append((left,right,cy,h,word,score))
    for left,right,cy,h,text,score in rows:
        dx,dy = ((left+right)/2-x)/width, (cy-y)/height
        if (abs(dx) < .36 and abs(dy) < .28 and 0 < len(text) <= 100 and
                not text.isnumeric() and re.search(r'\w', text)):
            yield text, float(dx), float(dy), float((right-left)/h), float(score)


def _card(tile, lines, box, col):
    """Keep only a single badge inside this player's opening playfield."""
    import cv2
    import numpy as np
    x,y,w,h = box
    height,width = tile.shape[:2]
    found, names = [], []
    for corners, label, score in lines:
        if not isinstance(label,str) or not .70 <= float(score) <= 1:
            continue
        score = float(score)
        xx,yy = zip(*corners)
        u,v = (min(xx)+max(xx))/2, (min(yy)+max(yy))/2
        dx,dy = (u/width-x)/w-.5, (v/height-y)/h-.5
        if dx*dx+dy*dy > .215:
            continue
        name = charts.normalized(label)
        if re.search(r'select|选曲|選曲|2player|player[12]',name) or name in ('re','re:'):
            return
        badge = _badge(label)
        if badge:
            found.append((badge,score,dx,dy,corners))
        elif score>=.82 and name and len(names)<48:
            names.append((min(xx),max(xx),v,max(yy)-min(yy),name,score))
    if len(found)!=1 or not names:
        return
    (rank,family),score,dx,dy,corners = found[0]
    xx,yy = zip(*corners)
    rows = list(_title_rows(names, (min(xx)+max(xx))/2, (min(yy)+max(yy))/2, w*width, h*height))
    if score < .90 or not rows:
        return
    chip = tile[max(0,int(min(yy))-2):int(max(yy))+3,max(0,int(min(xx))-2):int(max(xx))+3]
    if not chip.size:
        return
    hue,sat,val = cv2.split(cv2.cvtColor(chip,cv2.COLOR_BGR2HSV))
    # Colour corroborates a literal word, never a whole frame. A white
    # Re:MASTER label cropped down to MASTER must not authorize purple.
    colors = {'EXPERT':(hue<12)|(hue>=168),'MASTER':(hue>=123)&(hue<164),
              'BASIC':(hue>=36)&(hue<=90),'ADVANCED':(hue>=12)&(hue<36)}
    if rank in colors and np.mean(colors[rank] & (sat>85) & (val>75)) < .14:
        return
    # Exclude timestamp headers and neighbouring players from frame identity.
    face = tile[int((y+.12*h)*height):int((y+.88*h)*height),
                int((x+.12*w)*width):int((x+.88*w)*width)]
    if not face.size:
        return
    return dict(rank=rank, family=family, rows=rows[:32], x=float(dx), y=float(dy), col=col,
                frame=hashlib.sha256(face.tobytes()).hexdigest())


def _bind_previews(item):
    """Keep evidence in this ticket only, invalidating it when a view changes."""
    def digest(key):
        image=item.get(key)
        data=image.get('data') if isinstance(image,dict) else None
        return hashlib.sha256(data.encode()).digest() if isinstance(data,str) and data else None
    key=(id(item),digest('overview'),digest('title'),item.get('opening_height'),
         tuple(item.get('card_box') or ()))
    if item.get('_card_key')!=key:
        if '_card_key' in item:
            for field in ('badge_proof','badge_mixed','badge_fragments','legacy_badge','_card_queries'):
                item.pop(field,None)
        item['_card_key']=key
    return key[1] is not None and ('title' not in item or key[2] is not None)


def _read_bound(item):
    """Return ordinary search words and independent, title-scoped vetoes."""
    valid = _bind_previews(item)
    # A timeout must not stall every subsequent chart or sync check. An
    # explicit identify request can always retry an empty or failed read.
    item.setdefault('badge_proof',[])
    rows = list(_read_cards(item))
    words, cards = [], []
    for row in rows:
        if isinstance(row, str):
            words.append(row)
        else:
            words.extend(row['words'])
            if row.get('card'):
                cards.append(row['card'])
    proof, mixed, fragments = set(), set(), {}
    for a,b in combinations(cards,2):
        # The title and the badge must have stayed together on the same card.
        if (a['frame']==b['frame'] or a['col']==b['col'] or a['family']!=b['family']
                or abs(a['x']-b['x'])>.07 or abs(a['y']-b['y'])>.07):
            continue
        for title,x,y,wa,ca in a['rows']:
            for text,u,v,wb,cb in b['rows']:
                if text!=title or abs(x-u)>.07 or abs(y-v)>.07:
                    continue
                if a['rank'] != b['rank']:
                    if len(title)>=2:
                        mixed.add((title,a['family']))
                    continue
                if len(title)>=2:
                    proof.add((title,a['rank'],a['family']))
                if (min(ca,cb)>=.9 and max(abs(x),abs(u))<=.20
                        and .06<abs(y)<.28 and .06<abs(v)<.28
                        and abs(wa-wb)<=.3*max(wa,wb)):
                    key = title, a['rank'], a['family']
                    pair = tuple(sorted((a['col'],b['col'])))
                    fragments.setdefault(key,{})[pair] = min(wa,wb)
    item['badge_mixed'] = tuple(mixed)
    # A lone ideograph is not a title. Require all three independent opening
    # samples, including matching location, before it can even prompt a check.
    item['badge_fragments'] = [(t,d,f,min(widths.values())) for (t,d,f),widths in fragments.items()
                               if len(t)>1 or len(widths)==3]
    # A flat legacy reader cannot locate words. Only keep an exact title
    # accompanied by BOTH a standalone and a family-qualified badge for
    # later confirmation against a unique catalogue result.
    if rows and all(isinstance(v,str) for v in rows):
        tags = {_badge(w) for w in words if _badge(w)}
        names = {charts.normalized(w) for w in words if not _badge(w)}
        if len(names)==1 and len(tags)==2 and len({a for a,b in tags})==1:
            for a,b in tags:
                if b and (a,None) in tags:
                    item['legacy_badge'] = (next(iter(names)),a,b)
    item['badge_proof'] = sorted(proof, key=str)
    if valid and rows and all(isinstance(row,dict) for row in rows):
        names,_,hints = _search_words(words)
        if names:
            item['_card_queries'] = (tuple(names),tuple(hints.items()))
    return words


def _incomplete_title(part, title, aspect):
    """A partial Japanese line can request confirmation, never establish identity."""
    if (not 1 <= len(part) < len(title) <= 48
            or not re.fullmatch(r'[\u3041-\u30ff\u3400-\u9fff]+', title)):
        return False
    if len(part)==1:
        # A wide strip recognized as one kanji, with only kana missing.
        return (2<=len(title)<=5 and .68*len(title)<=aspect<=1.5*len(title)
                and re.fullmatch(r'[\u3400-\u9fff]',part) is not None
                and re.sub(r'[\u3041-\u30ff]','',title)==part)
    if 3*len(part)<2*len(title) or len(title)-len(part)>3 or len(set(part))<2:
        return False
    letters = iter(title)
    return (part[0]==title[0] or part[-1]==title[-1]) and all(c in letters for c in part)


def badge_check(item, title, kind, rank, *, confirmed=False):
    if not item or not title or not rank:
        return
    _bind_previews(item)
    if 'badge_proof' not in item and item.get('card_box'):
        try:
            _read_bound(item)
        except (ImportError,OSError,subprocess.SubprocessError,TypeError,ValueError,KeyError):
            item['badge_proof'] = []
    name = charts.normalized(title)
    def compatible(family):
        return not kind or not family or kind==family
    levels = {d for t,d,c in item.get('badge_proof',()) if t==name and compatible(c)}
    # A single contradictory pair is too weak. A supported pair plus a
    # different badge in the same position on the third frame needs review.
    if len(levels)>1 or (levels and any(t==name and compatible(c) for t,c in item.get('badge_mixed',()))):
        if confirmed:
            return
        raise Reject('NS_CHART_MISMATCH','本轮同名曲目出现不同难度徽标。请核对本局圆屏和 replay=title，向玩家确认本局难度后再传 played_difficulty。')
    if len(levels)==1:
        seen = levels.pop()
        if seen != rank:
            raise Reject('NS_CHART_MISMATCH', f'本轮同曲曲名卡显示 {seen}，与 {rank} 冲突。'
                         '请查看 replay=title 并向玩家核实，勿沿用错误校时或自动换谱。')
        return seen
    if not confirmed and any(d!=rank and compatible(c) and _incomplete_title(t,name,w)
                             for t,d,c,w in item.get('badge_fragments',())):
        raise Reject('NS_CHART_MISMATCH', '圆屏连续显示不同于所选难度的徽标，但曲名只读到部分文字。'
                     '请核对完整曲名、replay=title 和实际难度，勿自动换谱。玩家确认后另传 played_difficulty。')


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
                for (row,col), lines in tiles.items():
                    card = None
                    if key=='overview' and item.get('card_box'):
                        start, end = round(col*panel.width/3), round((col+1)*panel.width/3)
                        local = [([(x-start,y) for x,y in box],word,score) for box,word,score in lines]
                        card = _card(pixels[:,start:end],local,item['card_box'],col)
                    yield dict(words=list({charts.normalized(name):name for name in _strings(lines)}.values()),
                               card=card)


def _read_cards(item):
    """Pipe only the bound previews. No filenames, user paths or temporary images."""
    cards = {k:item[k] for k in ('overview','title','opening_height','card_box') if k in item}
    if 'overview' not in cards:
        return []
    out = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--cards'],
                         input=json.dumps(cards).encode(),timeout=CARD_SECONDS,check=True,
                         stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return json.loads(out.stdout)


def _search_words(tokens):
    rejected = {'track', 'music', 'expert', 'master', 'remaster', 'basic', 'advanced',
                'achievement', 'perfect', 'clear', 'score', 'combo', 'maimai', 'maimaidx',
                'critical', 'great', 'good', 'miss', 'ready', 'start', 'deluxe'}
    words, levels, families = {}, set(), set()
    votes = {}
    for name in tokens:
        # Only explicit badge text on a single line can suggest a family.
        # An isolated DX logo appears even on a standard chart.
        badge = _badge(name)
        if badge:
            levels.add(badge[0])
            if badge[1]:
                families.add(badge[1])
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
    hints = {}
    if len(levels)==1:
        hints['difficulty'] = levels.pop()
        if len(families)==1:
            hints['chart_type'] = families.pop()
    ordered=sorted(words,key=lambda key:(votes[key],len(key)),reverse=True)
    return [words[k] for k in ordered[:28]], 'read' if words else 'empty', hints


def _queries(item, progress):
    # The lookup still applies the requested region, type and difficulty to
    # each fresh catalogue. Only local search words and badge hints are reused.
    _bind_previews(item)
    if item.get('_card_queries'):
        names,hints=item['_card_queries']
        return list(names), 'read', dict(hints)
    progress('正在本机读取开场曲名卡，只返回能在曲库中核对的候选')
    try:
        item.pop('legacy_badge',None)
        return _search_words(_read_bound(item))
    except subprocess.TimeoutExpired:
        return [], 'timeout', {}
    except (ImportError, OSError, subprocess.SubprocessError, ValueError, TypeError):
        # Optional OCR may be missing or unable to initialize. Never suppress chart
        # errors, reuse a partial result, expose recognized usernames, or run a scan.
        return [], 'unavailable', {}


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
    if item and result.get('card_hints') and item.get('legacy_badge'):
        tag = item.pop('legacy_badge')
        exact = [r for r in result['song_candidates'] if r['match']=='exact'
                 and charts.normalized(r['title'])==tag[0] and r['chart_type']==tag[2]]
        if len(exact)==1:
            item['badge_proof'] = [tag]
    if not result['song_candidates']:
        result['message']=('曲库连接不完整。' if unavailable else '') + '没有可核对的候选。请核实曲名卡或补充曲名、谱种和难度，沿用原准备编号。'
    elif result.get('card_hints'):
        result['message'] += ' card_hints 是画面线索，如与候选冲突，请核对曲名卡或结算画面。'
    return result


if __name__ == '__main__' and sys.argv[1:] == ['--cards']:
    cards = json.loads(sys.stdin.buffer.read(12_000_000))
    sys.stdout.buffer.write(json.dumps(list(_worker(cards))).encode())
