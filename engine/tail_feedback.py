"""Conservative multi-frame recovery on the chart-oriented 180 x 80 slide strip.

The published strip network does not have a MISS output. Read the printed
TOO LATE glyphs separately. For coloured strips require a timing word AND
either the small grade on a red/blue banner or matching grades on two crops.
No labelled frames, learned templates or extra model files are shipped here.
"""
from functools import lru_cache

import numpy as np

import slide_review


# Generic, synthetic block letters. The game may print either way around
# along the final segment. FAST / LATE do not specify the grade.
_LETTERS = {
    'F': (63,63,48,62,62,48,48,48),
    'A': (12,30,30,51,51,63,63,51),
    'S': (30,63,48,62,31,3,63,30),
    'T': (63,63,12,12,12,12,12,12),
    'L': (48,48,48,48,48,48,63,63),
    'E': (63,63,48,62,62,48,63,63),
    'O': (30,63,51,51,51,51,63,30),
    'G': (30,63,48,55,51,51,63,30),
    'R': (62,63,51,51,62,60,54,51),
    'D': (60,62,51,51,51,51,62,60),
}


@lru_cache(maxsize=5)
def _templates(word):
    import cv2
    cells = []
    for ch in word:
        if ch == ' ':
            cells.append(np.zeros((8,3)))
            continue
        cell = (np.array(_LETTERS[ch])[:,None] >> np.arange(5,-1,-1)) & 1
        cells.append(np.pad(cell, ((0,0),(0,1))))
    glyph = np.concatenate(cells, axis=1)[:,:-1].astype(np.float32)
    if word in ('GOOD','GREAT'):
        # At 7-12 pixels high even one missing column can turn GREAT into GOOD.
        return [cv2.GaussianBlur(np.pad(cv2.resize(glyph,(w,h)),1),(3,3),.42)
                for h in range(7,13)
                for w in range(round(.70*h*len(word)),round(1.05*h*len(word))+1)]
    patterns = []
    sizes = ((36,10), (40,11), (44,12), (48,13))
    if word == 'TOO LATE':
        sizes = ((64,10), (69,11), (74,11), (79,12), (84,13))
    for width, height in sizes:
        soft = cv2.resize(glyph, (width,height), interpolation=cv2.INTER_LINEAR)
        tile = cv2.GaussianBlur(np.pad(soft,2), (3,3), .63)
        if word == 'TOO LATE':
            # A grey background with a dark outline also covers washed-out footage.
            edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
            tile += .5*(1-cv2.dilate(tile,edge))
        patterns.extend((tile, tile[::-1,::-1].copy()))
    return patterns


def _match(cv, gray, word):
    best = (0.,0,0,False)
    for index,tile in enumerate(_templates(word)):
        corr = cv.matchTemplate(gray, tile, cv.TM_CCOEFF_NORMED)
        _, strength, _, (x,y) = cv.minMaxLoc(corr)
        if strength > best[0] and np.ptp(gray[y:y+tile.shape[0], x:x+tile.shape[1]]) >= 54:
            best = (strength,x+tile.shape[1]//2,y+tile.shape[0]//2,bool(index%2))
    return best


def _word(cv, rgb, wifi):
    # Search the printed end of a straightened ribbon. A WiFi arc is
    # centred on the end key, unlike a conventional slide.
    left,right = (26,154) if wifi else (4,107)
    region = rgb[21:59,left:right]
    gray = cv.cvtColor(region, cv.COLOR_RGB2GRAY).astype(np.float32)
    candidates = [(_match(cv, gray, word),word) for word in ('FAST','LATE')]
    ((a,x,y,flip), word), (rival, _) = sorted(candidates, reverse=True)
    if a >= .65 and a - rival[0] >= .075:
        return word,x+left,y+21,flip


def _arc_timing(cv, tile):
    """Correct residual perspective only for an already graded WiFi ribbon."""
    rgb = np.asarray(tile)
    words = set()
    # The circular projection straightens the arc but not an oblique camera.
    for skew,tilt in ((0,0),(-.4,-.1),(-.4,.1),(.4,-.1),(.4,.1)):
        mat = np.float32([[1,skew,-40*skew],[tilt,1,-90*tilt]])
        view = cv.warpAffine(rgb,mat,(180,80)) if skew else rgb
        hit = _word(cv,view,True)
        if hit and abs(hit[1]-90)<=18:
            words.add(hit[0])
    if len(words)==1:
        return words.pop()


def _small_grade(cv, rgb, x, y, flip):
    # In the red/blue timing-only setting the grade, if shown, is separate,
    # smaller, dark and outlined. Search only below the same oriented word.
    if flip:
        rgb = rgb[::-1,::-1]
        x,y = 179-x,79-y
    roi = rgb[y+12:y+41,max(0,x-36):x+36]
    if roi.shape[0]<14 or roi.shape[1]<50:
        return
    result = []
    for channel in (cv.cvtColor(roi,cv.COLOR_RGB2GRAY), roi.min(axis=2)):
        field = channel.astype(np.float32)
        candidates = []
        for word in ('GREAT','GOOD'):
            best = 0.
            for tile in _templates(word):
                corr = cv.matchTemplate(field, tile, cv.TM_CCOEFF_NORMED)
                low, _, (a,b), _ = cv.minMaxLoc(corr)
                if -low > best and np.ptp(field[b:b+tile.shape[0],a:a+tile.shape[1]])>=38:
                    best = -low
            candidates.append((best,word))
        (strength,grade),(rival,_) = sorted(candidates,reverse=True)
        if strength<.60 or strength-rival<.10:
            return
        result.append(grade)
    if result[0]==result[1]:
        return result[0]


def _colour(h, s, v):
    # Narrow pink and green ranges only. Red / blue strips are also used
    # by the timing-only display, where their colour carries no grade.
    grade = None
    for name, lo, hi in (('GREAT',145,175), ('GOOD',42,81)):
        mask = (h>=lo) & (h<=hi) & (s>75) & (v>=65)
        mid = mask[26:54,24:144]
        if (mid.mean()<.40 or (mid.sum(axis=0)>=10).sum()<62 or
                (mid.sum(axis=1)>=38).sum()<18 or
                mask[5:18,24:144].mean() + mask[62:75,24:144].mean()>.48):
            continue
        if grade is not None:
            return
        grade = name
    return grade


def _read(cv, tile, wifi):
    rgb = np.asarray(tile)
    if rgb.shape != (80,180,3) or rgb.dtype != np.uint8:
        return
    h, s, v = np.moveaxis(cv.cvtColor(rgb, cv.COLOR_RGB2HSV), -1, 0)
    # A grey strip needs both the paired O counters and the complete LATE
    # sequence on its own baseline. Neutral light or an ordinary MISS is insufficient.
    area = np.s_[25:55, 48:132] if wifi else np.s_[25:55, 24:108]
    if ((s[area]<85) & (v[area]>50)).mean()>=.40 and np.ptp(v[area])>=50:
        region = rgb[21:59,26:154] if wifi else rgb[21:59,4:129]
        gray = cv.cvtColor(region,cv.COLOR_RGB2GRAY).astype(np.float32)
        if _match(cv, gray, 'TOO LATE')[0] >= .41:
            for size in ((360,160),(270,120)):
                large = cv.resize(rgb, size, interpolation=cv.INTER_LINEAR)
                if slide_review._too_late(cv, cv.cvtColor(large,cv.COLOR_RGB2GRAY), large, in_lane=True):
                    return 'MISS', None, 'too_late'
    grade = _colour(h, s, v)
    bright = (s>80) & (v>60)
    red = bright & (s>125) & ((h<10) | (h>=179))
    blue = bright & (h>=100) & (h<=130)
    if not grade and max(red[area].mean(),blue[area].mean())<.30:
        return
    timing = _word(cv, rgb, wifi)
    if not timing:
        return
    word,x,y,flip = timing
    box = np.s_[y-12:y+12,max(0,x-33):x+33]
    if max(red[box].mean(),blue[box].mean())>=.32:
        if (red if word=='LATE' else blue)[box].mean()>=.32:
            printed = _small_grade(cv, rgb, x, y, flip)
            return printed, word, 'printed_grade' if printed else 'timing_only'
        return
    if grade:
        return grade, word, 'center_strip'


def eligible(row):
    meta = row.get('slide') or {}
    route = meta.get('route')
    key = row.get('label')
    return (row.get('kind') in ('SLIDE','BREAK') and not meta.get('stack_ids')
            and meta.get('shape') in ('normal','wifi') and meta.get('start') in range(1,9)
            and key in tuple('12345678') and isinstance(route,str) and route.endswith(key)
            and (meta['shape']=='wifi')==route.endswith(('w'+key,'W'+key)))


def inspect(row, times, tiles, probs, span, fps, masked, trace, original=None):
    """Return a candidate only for an isolated, new, consistent text track.

    Never count the same source timestamp twice. Keep the original 39 frame
    indices so exported events, visual evidence and the audit CSV agree.
    """
    if (not eligible(row) or fps<15 or len(times)!=39 or len(set(times))<17
            or min(-span[0],span[1])<.40):
        return
    cv = slide_review._cv()
    if cv is None:
        return
    seen = set()
    found = []
    wifi = row['slide']['shape']=='wifi'
    for k, stamp in enumerate(times):
        if stamp in seen:
            continue
        seen.add(stamp)
        item = _read(cv, tiles[k], wifi)
        if (item is None and wifi and original and original['grade'] in ('GREAT','GOOD')
                and k+1 in original.get('track',())):
            direction = _arc_timing(cv,tiles[k])
            if direction:
                item = original['grade'],direction,'center_strip'
        if item:
            found.append((k, *item))
    if not found:
        return
    check = trace['tail_check'] = {}
    timing = [k+1 for k,_,_,mode in found if mode in ('timing_only','printed_grade')]
    if timing:
        check['timing_frames'] = timing
        if len({word for _,_,word,_ in found})>1:
            check['reason'] = '星星判定条的快慢文字冲突'
            return
        found = [item for item in found if item[1]]
        if not found:
            check.update(frames=timing, reason='星星仅识别到快慢字，缺少等级小字')
            return
    indices = [item[0] for item in found]
    frames = [k+1 for k in indices]
    check['frames'] = frames
    def reject(reason):
        check['reason'] = reason

    if len({item[1:] for item in found})!=1:
        return reject('星星判定条的文字或等级冲突')
    k, grade, word, method = found[0]
    gray = grade=='MISS'
    check.update(grade=grade, method=method)
    if word:
        check['direction'] = word
    start = times[k]
    stamps = [times[z] for z in indices]
    dt = start-row['q']
    if (len(indices)<(2 if gray else 3) or stamps[-1]-start < (.030 if gray else .060)
            or any(b-a>.092 for a,b in zip(stamps,stamps[1:]))):
        if stamps[-1]-start<=.12:
            check['partial'] = True
        return reject('星星判定条缺少连续的独立帧')
    if (start-times[0]<.06 or stamps[-1]-start>.52 or
            not max(-.04 if gray else -.435, .55*span[0]) < dt <
                min(.80 if gray else .682, .55*span[1])):
        return reject('星星判定条起点或相邻轨迹归属不清')
    # Credible incompatible marks anywhere in this isolated window take
    # precedence over retrying with a smaller field of view.
    channel = {'GREAT':1, 'GOOD':2}.get(grade)
    rivals = [c for c in (0,1,2) if c!=channel]
    if np.any(probs[:,rivals]>=.88):
        return reject('星星判定条与原始帧的等级冲突')
    vote = dict(noteId=row['i'], grade=grade, source='strip', strip_method=check['method'],
                onset=start, track=frames, frame=frames[len(frames)//2],
                slide_shape=row['slide']['shape'])
    if gray:
        vote['slide_text'] = 'TOO LATE'
    elif method=='printed_grade':
        vote.update(direction=word,slide_text=word+' '+grade)
    else:
        # Strip interference outside the printed lane, never replace hues.
        scores = masked([tiles[z] for z in indices])
        if np.any(scores[:,:,rivals] >= .80):
            return reject('缩窄取景后星星等级冲突')
        support = np.min(scores[:,:,channel],axis=1)
        check['support'] = [round(float(v),5) for v in support]
        valid = np.flatnonzero(support>=.95).tolist()
        if (len(valid)<3 or stamps[valid[-1]]-stamps[valid[0]]<.060 or
                any(stamps[b]-stamps[a]>.092 for a,b in zip(valid,valid[1:]))):
            return reject('星星快慢字清晰，但两种取景未能连续确认等级')
        best = max(valid,key=lambda z:support[z])
        vote.update(direction=word,slide_text=word+' '+grade,frame=frames[best],
                    onset=stamps[valid[0]],
                    score=round(float(support[best]),5),track=[frames[z] for z in valid])
        if vote['onset']-row['q']>=min(.682,.55*span[1]):
            return reject('星星等级确认时已超出本颗时间范围')
    check['confirmed'] = True
    return vote
