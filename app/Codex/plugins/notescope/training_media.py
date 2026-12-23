"""Local detector training material. No score, chart judgements or practice DB writes."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import subprocess
import time

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import core
import detector

VIDEO_TYPES = {'.mp4', '.m4v', '.mov', '.webm', '.mkv', '.avi'}
SIZE = (180, 140)
SCHEMA = 'NoteScope/TrainingTiles-1'
BATCHES = ('samples', 'specific', 'detail', 'nearby')


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def save(path, value):
    import session_store
    path.parent.mkdir(parents=True, exist_ok=True)
    session_store.save(path, value)


def signature(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns, s.st_ctime_ns


def inventory(folder, work, min_age=10):
    """Use full-file hashes for copies and the regular media stamp for DB joins."""
    folder = folder.resolve(strict=True)
    work = work.resolve()
    if not folder.is_dir() or work == folder or work.is_relative_to(folder):
        raise ValueError('请指定素材目录，输出目录放在素材目录外')
    index = work / 'inventory.json'
    previous = read(index) if index.exists() else {}
    if previous and previous.get('folder') != str(folder):
        raise ValueError('该清单属于另一素材目录，请选择新工作目录')
    old = {r['sha256'] for r in previous.get('videos', [])}
    current, stamps, pending, copies = {}, {}, [], []
    for entry in sorted(folder.rglob('*')):
        if entry.suffix.lower() not in VIDEO_TYPES or entry.is_symlink():
            continue
        try:
            path = entry.resolve(strict=True)
            if not path.is_relative_to(folder) or not path.is_file():
                continue
            before = signature(path)
            if not before[0] or time.time() - before[1] / 1e9 < min_age:
                raise ValueError('文件过新或为空，请等复制完成')
            meta = core.probe(str(path))
            stamp = core.source_stamp(meta)
            sha = digest_file(path)
            if signature(path) != before:
                raise ValueError('扫描时文件发生变化')
            if sha in current:
                copies.append(dict(video=str(path), same_as=current[sha]['video'], sha256=sha))
                continue
            if stamp in stamps:
                raise ValueError('来源标识相同但完整校验值不同，需要单独核对')
            current[sha] = dict(meta, sha256=sha, source=stamp, size=before[0])
            stamps[stamp] = sha
        except (ValueError, OSError, subprocess.SubprocessError, KeyError, TypeError) as exc:
            pending.append(dict(video=str(entry), reason=str(exc)[:180]))
    data = dict(folder=str(folder), videos=list(current.values()), copies=copies, pending=pending,
                added=sorted(current.keys() - old), absent=sorted(old - current.keys()))
    save(index, data)
    return data


def crop_matrix(slot, side=720):
    angle = math.radians(slot[2])
    c, s = math.cos(angle), math.sin(angle)
    step = side * .41 / 180
    return np.array([[step*c, -step*s, side*slot[0] - step*(90*c - 70*s)],
                     [step*s,  step*c, side*slot[1] - step*(90*s + 70*c)]], np.float32)


def slots(centers=None):
    import model_review
    if centers is not None and (len(centers) != 24 or not all(
            type(v) in (float, int) and (0 <= v <= 1 if i % 3 < 2 else -180 <= v <= 180)
            for i, v in enumerate(centers))):
        raise ValueError('centers 需要 8 组三元坐标')
    return [crop_matrix(model_review.slot(dict(k=k), centers)) for k in range(1, 9)]


def frames(meta, rect, start, end, rate):
    if not 0 <= start < end <= meta['duration'] or not 1 <= rate <= 20:
        raise ValueError('采样区间或频率超出范围')
    vf = f'fps={rate},' + core.focus_filter(meta, core.box(rect), None, 720) + ',format=rgb24'
    cmd = ['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-ss', str(start),
           '-protocol_whitelist', 'file', '-i', meta['video'], '-t', str(end-start),
           '-an', '-vf', vf, '-f', 'rawvideo', '-']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        count = 0
        try:
            while True:
                raw = proc.stdout.read(720*720*3)
                if not raw:
                    break
                if len(raw) != 720*720*3:
                    raise ValueError('未完整解码')
                yield start + (count + .5) / rate, np.frombuffer(raw, np.uint8).reshape(720, 720, 3)
                count += 1
        finally:
            if proc.poll() is None and proc.stdout:
                proc.stdout.close()
        if proc.wait(timeout=20) or not count or count + 2 < (end-start)*rate:
            raise ValueError('视频解码中断，该段不纳入候选')


def spans(mask):
    """Horizontal text candidates. A colour band is never a training label."""
    import cv2
    connected = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not 28 <= w <= 132 or not 7 <= h <= 55 or not 1.35 <= w/h <= 7.6:
            continue
        if x <= 2 or y <= 2 or x+w >= 177 or y+h >= 137:
            continue
        cx, cy = x + w/2, y + h/2
        if abs(cx-90) > 47 or abs(cy-70) > 43:
            continue
        piece = mask[y:y+h, x:x+w] > 0
        density = piece.mean()
        if not .16 <= density <= .84:
            continue
        col = piece.sum(0)
        # A row of glyphs usually has a broken skyline and repeated internal gaps.
        changes = float(np.abs(np.diff(col)).mean()) / h
        multi = ((np.diff(piece.astype(np.int8), axis=1) == 1).sum(1) >= 4).mean()
        avg = min(1., (w*h*density)/430)
        value = (multi*1.1 + min(.4, changes)*1.8 + avg*.55 + .25*(1-abs(density-.47))
                 - abs(cx-90)*.006 - abs(cy-70)*.005)
        yield float(value), [x-2, y-2, x+w+2, y+h+2]


def proposals(tile, narrow=False):
    import cv2
    hsv = cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)
    bands = [('amber', (10, 86, 110), (38, 255, 255)),
             ('rose', (142, 67, 90), (179, 255, 255)),
             ('lime', (39, 64, 85), (89, 255, 255)),
             ('gray', (0, 0, 108), (179, 68, 255))]
    if narrow:
        # More specific hues keep frequent yellow text and cyan arrows from
        # occupying the entire proposal budget. Still require visual decisions.
        bands = [('orange', (9, 105, 120), (22, 255, 255)),
                 ('rose', (145, 75, 95), (177, 255, 255)),
                 ('green', (44, 84, 74), (77, 255, 255)),
                 ('gray', (0, 0, 93), (179, 60, 247))]
    for band, low, high in bands:
        mask = cv2.inRange(hsv, low, high)
        if cv2.countNonZero(mask) < 105:
            continue
        for quality, box in spans(mask):
            if narrow:
                x,y,r,b = box
                w,h = r-x,b-y
                if not 11 <= h <= 41 or w < 37 or w/h < 1.55:
                    continue
                if band == 'orange' and not 59 <= w <= 121:
                    continue
                if band != 'orange' and w > (70 if band == 'gray' else 88):
                    continue
                quality -= abs((r+x)/2-90)*.012 + abs((y+b)/2-70)*.012
            yield quality, band, box


def short_text(tile):
    """Look for compact glyph rows missed by the first pass, including dim text."""
    import cv2
    hsv = cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)
    for band, low, high in (('leaf', (40, 79, 73), (80, 255, 255)),
                            ('neutral', (0, 0, 90), (179, 74, 255))):
        mask = cv2.inRange(hsv, low, high)
        if cv2.countNonZero(mask) < 105:
            continue
        for score, bounds in spans(mask):
            x, y, r, b = bounds
            w, h = r-x, b-y
            if not 32 <= w <= 82 or not 11 <= h <= 38 or not 1.45 <= w/h <= 5.0:
                continue
            upper = mask[y+2:y+2+int(h*.52), x+2:r-2] > 0
            breaks = (np.diff(upper.astype(np.int8), axis=1) == 1).sum(1)
            if breaks.max() < 4 or upper.mean() < .18:
                continue
            score += .13*min(7, breaks.mean()) - .012*abs((y+b)*.5-67) - .004*abs((x+r)*.5-90)
            yield float(score), band, bounds


def propose(meta, plan, root, rate=6, limit=70, narrow=False, detail=False):
    """Save bounded candidates and a few backgrounds. Require explicit review before export."""
    import cv2
    import heapq
    cv2.setNumThreads(1)
    path = Path(meta['video'])
    before = signature(path)
    if digest_file(path) != meta['sha256'] or core.source_stamp(meta) != meta['source']:
        raise ValueError('素材已变化，请重新清点')
    if type(limit) != int or not 1 <= limit <= 500 or not plan or (detail and narrow):
        raise ValueError('每组候选数量应在 1 到 500 之间，必须配置至少一个取景区间')
    output = root / meta['sha256']
    if output.exists():
        raise ValueError('该原片已有候选，请沿用或选择新的候选目录')
    pools = {}
    order = 0
    for segment in plan:
        rect = core.box(segment['region'])
        start, end = float(segment.get('start', 0)), float(segment.get('end', meta['duration']))
        matrices = slots(segment.get('centers'))
        for t, frame in frames(meta, rect, start, end, rate):
            for lane, mat in enumerate(matrices, 1):
                rgb = cv2.warpAffine(frame, mat, SIZE, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
                options = list(short_text(rgb) if detail else proposals(rgb, narrow))
                if options:
                    quality, band, box = max(options)
                elif not narrow and not detail and int(t*rate) % 17 == (lane*2)%17:
                    # Uniform random-like time distribution without touching the global RNG.
                    quality = ((int(t*rate)*68917 + lane*34963) % 997) / 997
                    band, box = 'context', None
                else:
                    continue
                order += 1
                key = band, lane
                heap = pools.setdefault(key, [])
                cap = max(15, limit//2)
                if len(heap) < cap or quality > heap[0][0]:
                    heapq.heappush(heap, (quality, order, band, t, lane, box, rgb))
                    if len(heap) > cap:
                        heapq.heappop(heap)
    if signature(path) != before:
        raise ValueError('采样时文件发生变化，请重新清点')
    chosen, counts, times = [], Counter(), {}
    for score, _, band, t, lane, box, rgb in sorted((q for h in pools.values() for q in h), reverse=True):
        if counts[band] >= (min(40,limit) if band == 'context' else limit):
            continue
        previous = times.setdefault(lane, [])
        if any(abs(t-old) < .45 for old in previous):
            continue
        previous.append(t)
        counts[band] += 1
        chosen.append((band, -score, t, lane, box, rgb))
    output.mkdir(exist_ok=False, parents=True)
    rows = []
    for i, (band, _, t, lane, box, rgb) in enumerate(sorted(chosen, key=lambda v:v[:4]), 1):
        file = output / f'{i:04d}.png'
        Image.fromarray(rgb).save(file)
        rows.append(dict(id=i, t=round(t, 5), lane=lane, band=band, proposal=box, digest=digest_file(file)))
    save(output/'candidates.json', dict(schema=SCHEMA, source=meta['source'], sha256=meta['sha256'],
                                        segments=plan, rate=rate, narrow=narrow, detail=detail,
                                        limit=limit, items=rows))
    return counts


def candidates(folder):
    data = read(folder/'candidates.json')
    if data.get('schema') != SCHEMA or data.get('sha256') != folder.name:
        raise ValueError('候选清单与素材目录不符')
    if any(item['id'] != i for i, item in enumerate(data['items'], 1)):
        raise ValueError('候选序号错误')
    return data


def nearby(meta, plan, root, rate=20, limit=64):
    """Revisit short, explicitly selected windows to find a single unobstructed frame."""
    import cv2
    path = Path(meta['video'])
    before = signature(path)
    if digest_file(path)!=meta['sha256'] or core.source_stamp(meta)!=meta['source']:
        raise ValueError('素材已变化，请重新清点')
    if not plan or type(limit)!=int or not 1<=limit<=256:
        raise ValueError('请选取短区间和 1 至 256 张的帧数上限')
    out = root/meta['sha256']
    if out.exists():
        raise FileExistsError('该原片已有邻帧候选')
    items = []
    for segment in plan:
        lane = segment['lane']
        start, end = float(segment['start']), float(segment['end'])
        if type(lane)!=int or not 1<=lane<=8 or not 0 < end-start <= 1.5:
            raise ValueError('每段请指定一个 1 到 8 的键位和至多 1.5 秒的区间')
        mat = slots(segment.get('centers'))[lane-1]
        for t, frame in frames(meta,segment['region'],start,end,rate):
            if len(items)>=limit:
                raise ValueError('所选邻帧超过上限，请缩短区间')
            pixels = cv2.warpAffine(frame,mat,SIZE,flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
            items.append((dict(id=len(items)+1,t=round(t,5),lane=lane,band='nearby',proposal=None),pixels))
    if signature(path)!=before:
        raise ValueError('素材在采样过程中发生变化')
    out.mkdir(parents=True)
    for item, pixels in items:
        file = out/f"{item['id']:04d}.png"
        Image.fromarray(pixels).save(file)
        item['digest'] = digest_file(file)
    save(out/'candidates.json',dict(schema=SCHEMA,source=meta['source'],sha256=meta['sha256'],
                                    segments=plan,rate=rate,limit=limit,items=[i for i,_ in items]))
    return {'nearby':len(items)}


def tile_path(folder, item):
    path = folder / f"{item['id']:04d}.png"
    if digest_file(path) != item['digest']:
        raise ValueError('候选图片已变化')
    return path


def contact_sheet(pairs, cols=6, outline=True, scale=1):
    """Review the original pixels. Markers live in the preview, never the PNG."""
    if not 1 <= len(pairs) <= 64 or not 1 <= cols <= 8 or scale not in (1, 2):
        raise ValueError('一张核验页请选取 1 到 64 张候选，1 到 8 列')
    w, h = 192, 165
    sheet = Image.new('RGB', (cols*w, math.ceil(len(pairs)/cols)*h), '#151227')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    for rank, (item, im) in enumerate(pairs):
        x, y = w*(rank % cols) + 6, h*(rank // cols) + 20
        sheet.paste(im, (x, y))
        info = f"#{item['id']}  {item.get('caption', '')}"
        draw.text((x, y-19), info, fill='#f1eeff', font=font)
        if outline and item.get('proposal'):
            l, t, r, b = item['proposal']
            draw.rectangle((x+l-1, y+t-1, x+r, y+b), outline='#4ffbf5', width=1)
        for u in (0, 45, 90, 135, 180):
            draw.line((x+u, y+140, x+u, y+143), fill='#a092cf')
        for v in (0, 35, 70, 105, 140):
            draw.line((x-4, y+v, x-1, y+v), fill='#a092cf')
    if scale == 2:
        sheet = sheet.resize((sheet.width*2, sheet.height*2), Image.Resampling.BICUBIC)
    return sheet


def review_sheet(folder, ids, **options):
    data = candidates(folder)
    pairs = []
    for i in ids:
        if type(i) != int or not 1 <= i <= len(data['items']):
            raise ValueError('不存在该候选')
        item = data['items'][i-1]
        label = ','.join(map(str, item['proposal'])) if item['proposal'] else ''
        with Image.open(tile_path(folder, item)) as im:
            pairs.append((dict(item, caption=label), im.convert('RGB')))
    return contact_sheet(pairs, **options)


def annotation(grade, box):
    if grade == 'BACKGROUND' and box is None:
        return ''
    if grade not in detector.CLASSES or not isinstance(box, (list,tuple)) or len(box)!=4:
        raise ValueError('必须指定清晰文字类别及框，或明确审核为无文字背景')
    if not all(type(x) in (int,float) and math.isfinite(x) for x in box):
        raise ValueError('训练框坐标无效')
    x,y,r,b = box
    if not (0 <= x < r <= 180 and 0 <= y < b <= 140 and r-x >= 6 and b-y >= 4):
        raise ValueError('文字框必须在 180×140 图片内')
    return '%d %.7f %.7f %.7f %.7f\n' % (
        detector.CLASSES.index(grade), (x+r)/360, (y+b)/280, (r-x)/180, (b-y)/140)


def approved_rows(work, decisions):
    """Keep only visually confirmed, source-bound labels. Predictions never become votes."""
    current = {v['sha256']: v for v in read(work/'inventory.json')['videos']}
    sources, groups = set(), {}
    for record in decisions['sources']:
        sha, split = record['sha256'], record['split']
        if sha not in current or sha in sources or split not in ('train','val','test'):
            raise ValueError('未找到对应原片、来源重复或分组无效')
        sources.add(sha)
        meta = current[sha]
        source = meta['source']
        if digest_file(Path(meta['video'])) != sha or core.source_stamp(meta) != source:
            raise ValueError('原片已被替换，请重新清点和核验')
        group = record.get('group') or source
        for key in (('group', group), ('source', source)):
            if groups.setdefault(key, split) != split:
                raise ValueError('同一场次或原片不能跨训练、验证和测试集合')
        material = {}
        for batch in record.get('batches', []):
            name = batch['name']
            if name not in BATCHES or name in material:
                raise ValueError('候选批次无效')
            path = work/name/sha
            doc = candidates(path)
            if doc['source'] != source:
                raise ValueError('清单原片不符')
            material[name] = set()
            for mark in batch['labels']:
                i = mark['id']
                if type(i) != int or not 1 <= i <= len(doc['items']) or i in material[name]:
                    raise ValueError('样本不存在或被重复标注')
                material[name].add(i)
                row = doc['items'][i-1]
                if mark.get('verified') is not True or mark.get('digest') != row['digest']:
                    raise ValueError('缺少视觉核实或候选已被替换')
                yield dict(source=source, video_sha256=sha, split=split, group=group, time=row['t'],
                           lane=row['lane'], tile=i, batch=name, origin='assistant', host='Codex',
                           grade=mark['grade'], box=mark.get('box'), sha256=row['digest']), tile_path(path, row).read_bytes()
        if record.get('library'):
            import sqlite3
            from contextlib import closing
            import practice_db
            database = practice_db.path().resolve().as_uri()+'?mode=ro'
            with closing(sqlite3.connect(database, uri=True)) as db:
                for ref in record['library']:
                    # An old receipt cannot revive a withdrawn or corrected sample.
                    row = db.execute('SELECT note,decision,host,human,digest,png,review FROM current '
                                     'WHERE source=? AND id=? AND grade IS NOT NULL', (source,ref['id'])).fetchone()
                    if not row or row[4] != ref['digest'] or ref.get('verified') is not True:
                        raise ValueError('已核实库样本发生变化或已撤回')
                    note, decision, host, human, digest, png, review = row
                    v = json.loads(decision)
                    yield dict(source=source, video_sha256=sha, split=split, group=group,
                               noteId=note, review=review, host=host, batch='library',
                               origin='human' if human else 'assistant',
                               grade=v['grade'], box=v['box'], sha256=digest), png


def build_dataset(work, decisions, dest):
    """Write a fresh dataset. Holdout pixels stay outside the training image tree."""
    from io import BytesIO
    from tempfile import TemporaryDirectory
    if dest.exists():
        raise FileExistsError('请选用新的训练目录')
    counts = {name:Counter() for name in ('train','val','test')}
    audit, seen, times = [], {}, {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix='build-') as tmp:
        stage = Path(tmp)/'data'
        for record, pixels in approved_rows(work, decisions):
            label = annotation(record['grade'], record['box']).encode('ascii')
            digest, split = record['sha256'], record['split']
            if hashlib.sha256(pixels).hexdigest()!=digest or digest in seen:
                raise ValueError('重复或损坏的训练图')
            seen[digest] = split
            if 'time' in record:
                prior = times.setdefault((record['source'],record['lane']), [])
                if any(abs(t-record['time']) < .35 for t in prior):
                    raise ValueError('同一键位同一时刻重复标注，请保留较清晰的一个')
                prior.append(record['time'])
            with Image.open(BytesIO(pixels)) as im:
                if im.format!='PNG' or im.size!=SIZE:
                    raise ValueError('裁片应为 180×140 PNG')
                im.verify()
            counts[split][record['grade']] += 1
            base = stage/'holdout' if split=='test' else stage
            stem = f'{len(audit)+1:08d}'
            for folder, suffix, data in (('images','.png',pixels),('labels','.txt',label)):
                out = base/folder/split/(stem+suffix)
                out.parent.mkdir(exist_ok=True, parents=True)
                out.write_bytes(data)
            audit.append(dict(record,image=stem,label_sha256=hashlib.sha256(label).hexdigest()))
        classes = set(detector.CLASSES)
        if any(not classes.intersection(counts[x]) for x in ('train','val')):
            raise ValueError('训练和验证至少各需一个独立的真实文字样本')
        if not classes.intersection(counts['train']).issuperset(classes.intersection(counts['val'])):
            raise ValueError('验证集出现训练集没有的类别，请检查原片划分')
        stats = {s:{g:cnt[g] for g in detector.CLASSES+['BACKGROUND']} for s,cnt in counts.items()}
        for holdout in (False,True):
            selected = [r for r in audit if (r['split']=='test') == holdout]
            if selected:
                path = (stage/'holdout' if holdout else stage)/'manifest.jsonl'
                path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),'utf8')
        config = dict(path=dest.resolve().as_posix(), train='images/train', val='images/val', names=detector.CLASSES)
        save(stage/'data.yaml', config)
        save(stage/'coverage.json', stats)
        stage.rename(dest)
    return stats


def propose_new(work, plans, batch='samples'):
    """Rescan-safe. Never infer a new video's timing, region or identity from its filename."""
    if batch not in BATCHES:
        raise ValueError('未知候选批次')
    result = dict(created={}, existing=[], unplanned=[], changed=[])
    for meta in read(work/'inventory.json')['videos']:
        source, sha = meta['source'], meta['sha256']
        if source not in plans:
            result['unplanned'].append(source)
            continue
        p = plans[source]
        pass_options = p.get(batch, p if batch == 'samples' else {})
        rate = pass_options.get('rate', {'samples':6,'specific':9,'detail':18,'nearby':20}[batch])
        limit = pass_options.get('limit', {'samples':70,'specific':65,'detail':52,'nearby':64}[batch])
        segments = pass_options.get('segments') if batch=='nearby' else p['segments']
        if not segments:
            result['unplanned'].append(source)
            continue
        root = work/batch
        if (root/sha).exists():
            doc = candidates(root/sha)
            unchanged = (doc['source'] == source and doc['segments'] == segments
                         and doc.get('limit',limit) == limit and doc['rate'] == rate
                         and bool(doc.get('detail')) == (batch=='detail')
                         and bool(doc.get('narrow')) == (batch=='specific'))
            result['existing' if unchanged else 'changed'].append(source)
            continue
        if batch=='nearby':
            result['created'][source] = nearby(meta,segments,root,rate,limit)
        else:
            result['created'][source] = propose(meta,segments,root,rate,limit,
                                                narrow=batch=='specific',detail=batch=='detail')
    return result


def metrics(rows, threshold=.80):
    """One confirmed word or a visually verified background per detector crop."""
    if not .35 <= threshold <= 1:
        raise ValueError('检测阈值应在 0.35 至 1 之间')
    tally = {k:Counter() for k in detector.CLASSES}
    negatives = background_fp = 0
    for item in rows:
        grade = item['grade']
        positive = grade != 'BACKGROUND'
        predictions = [p for p in item['predictions'] if not p.get('ambiguous') and p['score'] >= threshold]
        if not positive:
            negatives += 1
            background_fp += bool(predictions)
        matched = False
        for pred in sorted(predictions,key=lambda p:p['score'],reverse=True):
            hit = (positive and not matched and pred['grade']==grade and
                   detector.overlap(pred['box'],item['box']) >= .50)
            tally[pred['grade']]['tp' if hit else 'fp'] += 1
            matched |= hit
        if positive and not matched:
            tally[grade]['fn'] += 1

    def describe(counts):
        tp,fp,fn = (counts[k] for k in ('tp','fp','fn'))
        return dict(samples=tp+fn,tp=tp,fp=fp,fn=fn,
                    precision=round(tp/(tp+fp),6) if tp+fp else None,
                    recall=round(tp/(tp+fn),6) if tp+fn else None)
    return dict(threshold=threshold,min_iou=.5,backgrounds=negatives,
                backgrounds_with_detections=background_fp,
                total=describe(sum(tally.values(),Counter())),
                classes={k:describe(v) for k,v in tally.items()})


def evaluate(data, model, split='val', threshold=.80):
    import studio
    if split not in ('val','test'):
        raise ValueError('请选择独立验证或留出测试')
    studio.check_split(data)
    root = data if split=='val' else data/'holdout'
    net = detector.Detector(model.resolve(strict=True),ocr=False)
    if not net.named:
        raise ValueError('模型缺少五类名称')
    rows = []
    for line in (root/'manifest.jsonl').read_text('utf8').splitlines():
        row = json.loads(line)
        if row['split'] != split:
            continue
        stem = row['image']
        if not isinstance(stem,str) or not stem.isdecimal() or 'grade' not in row:
            raise ValueError('需要 training_media 导出的带真值清单')
        im = root/'images'/split/(stem+'.png')
        label = root/'labels'/split/(stem+'.txt')
        if (digest_file(im)!=row['sha256'] or digest_file(label)!=row['label_sha256']
                or label.read_bytes()!=annotation(row['grade'],row['box']).encode('ascii')):
            raise ValueError('评估图片或标签与清单不一致')
        with Image.open(im) as image:
            predictions = net.predict(image.convert('RGB'))
        rows.append(dict(image=stem,source=row['source'],grade=row['grade'],box=row['box'],
                         predictions=predictions))
    if not rows:
        raise ValueError('该集合没有已核实的独立样本')
    return dict(model_id=net.model_id,provider=net.provider,split=split,images=len(rows),
                sources=len({r['source'] for r in rows}),metrics=metrics(rows,threshold),rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description='本地判定字训练素材。无谱面、核分或写库操作。')
    sub = parser.add_subparsers(dest='action',required=True)
    scan = sub.add_parser('inventory')
    scan.add_argument('folder',type=Path)
    scan.add_argument('work',type=Path)
    prop = sub.add_parser('propose')
    prop.add_argument('work',type=Path)
    prop.add_argument('plans',type=Path)
    prop.add_argument('--batch',choices=BATCHES,default='samples')
    sheet = sub.add_parser('sheet')
    sheet.add_argument('folder',type=Path,help='候选批次下的原片 SHA256 目录')
    sheet.add_argument('output',type=Path)
    sheet.add_argument('--start',type=int,default=1)
    sheet.add_argument('--count',type=int,default=36)
    sheet.add_argument('--cols',type=int,default=6)
    sheet.add_argument('--blind',action='store_true',help='不绘制候选框')
    export = sub.add_parser('dataset')
    export.add_argument('work',type=Path)
    export.add_argument('decisions',type=Path)
    export.add_argument('dest',type=Path)
    test = sub.add_parser('evaluate')
    test.add_argument('data',type=Path)
    test.add_argument('model',type=Path)
    test.add_argument('output',type=Path)
    test.add_argument('--split',choices=('val','test'),default='val')
    test.add_argument('--threshold',type=float,default=.80)
    args = parser.parse_args(argv)
    if args.action=='inventory':
        doc = inventory(args.folder,args.work)
        result = dict(ready=len(doc['videos']),copies=len(doc['copies']),pending=len(doc['pending']),
                      added=doc['added'],absent=doc['absent'],inventory=str(args.work/'inventory.json'))
    elif args.action=='propose':
        result = propose_new(args.work,read(args.plans),args.batch)
    elif args.action=='sheet':
        n = len(candidates(args.folder)['items'])
        if not 1<=args.start<=n or not 1<=args.count<=64:
            parser.error('起始序号或张数无效')
        ids = range(args.start,min(n+1,args.start+args.count))
        page = review_sheet(args.folder,ids,cols=args.cols,outline=not args.blind)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('xb') as stream:
            page.save(stream,format='PNG')
        result = dict(output=str(args.output),count=len(ids))
    elif args.action=='dataset':
        result = build_dataset(args.work,read(args.decisions),args.dest)
    else:
        if args.output.exists():
            raise FileExistsError('请选用新的评估文件')
        result = evaluate(args.data,args.model,args.split,args.threshold)
        save(args.output,result)
        result.pop('rows')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
