"""Use the physical cabinet only as a second, independently sampled source of evidence.

The capture remains the presentation and timing reference. Never read a score,
copy a simulated rim, retime the chart, or convert missing text into NORMAL.
"""
from collections import Counter
import math
import subprocess

import numpy as np

import calibrate
import core
import sight
import tail_feedback
import timeline_frames as timeline


def key(row):
    return (row['kind'] in ('TAP', 'HOLD', 'BREAK') and 'slide' not in row
            and row['label'] in tuple('12345678'))


def _blank(row):
    votes = row.get('sequence_trace', {}).get('votes', ())
    return len(votes) == 6 and votes[5] > .85


def _corners(box):
    x, y, w, h = box
    return [x, y, x+w, y, x, y+h, x+w, y+h]


def _grid(quad, w, h):
    # Eight sectors inside the playfield. Exclude the center, HUD and outer lamps.
    angle = np.radians(22.5 + np.arange(8)[:, None, None]*45 + np.linspace(-16, 16, 12))
    radius = np.linspace(.49, .94, 12)[:, None]
    points = np.stack((np.sin(angle)*radius, -np.cos(angle)*radius), axis=-1)
    return timeline._project(timeline._initial(quad, w, h), points).reshape(-1, 12, 2)


def _activity(samples):
    # Temporal contrast per sector and radial band. Discard the raw images.
    x = np.array(samples, dtype=np.float32, copy=True)
    x -= np.median(x, axis=0)
    x -= x.mean(axis=1, keepdims=True)
    # Keep blank panels and compression noise from acquiring large weights.
    return np.clip(x / np.maximum(10., np.sqrt(np.mean(x*x, axis=0))), -3., 3.)


def _cosine(x, y):
    return float(np.sum(x*y) / max(1e-6, math.sqrt(float(np.sum(x*x))*float(np.sum(y*y)))))


def agreement(stamps, capture, camera):
    """Require unmirrored lane motion at the same PTS. Never infer a new offset."""
    if len(stamps) < 23 or stamps[-1]-stamps[0] < 1.45:
        return
    dt = np.diff(stamps)
    if np.max(dt) > .105 or np.median(dt) > .068:
        return
    a, b = _activity(capture), _activity(camera)
    if any(np.count_nonzero(np.mean(x*x, axis=(0, 2, 3)) > .08) < 4 for x in (a,b)):
        return
    n = max(2, round(.22/float(np.median(dt))))
    if 2*n+12 > len(a):
        return
    target = a[n:-n]
    scores = [_cosine(target, b[n+k:len(b)-n+k]) for k in range(-n,n+1)]
    peak = int(np.argmax(scores))
    best = b[peak:peak+len(target)]
    # Reject either single-axis reflection; the 180° case is in shifted.
    mirror = max(_cosine(target,best[:, ::-1]), _cosine(target,np.roll(best[:, ::-1],4,axis=1)))
    shifted = max(_cosine(target,np.roll(best,k,axis=1)) for k in (1,-1,2,-2,4))
    delays = [float(np.median(np.subtract(stamps[k:k+len(target)], stamps[n:-n]))) for k in range(2*n+1)]
    remote = max((z for z,t in zip(scores,delays) if abs(t)>.088),default=-1.)
    return dict(lag_ms=round(delays[peak]*1000,2), score=round(scores[n],4),
                matched=bool(abs(delays[peak])<=.040 and scores[n]>=.31
                             and scores[n]>=scores[peak]-.07 and scores[n]>remote+.035
                             and scores[n]>max(mirror,shifted)+.085))


def sync(job, view, plane, mr):
    """Compare three bounded windows, keeping only small lane descriptors."""
    import cv2
    m = job['m']
    scale = min(1., 960./max(m['width'], m['height']))
    w,h = (max(2,round(m[k]*scale/2)*2) for k in ('width','height'))
    xy = np.concatenate([_grid(quad,w,h) for quad in
                         (view.get('quad') or _corners(view['capture']), plane['quad'])])
    vf = f'scale={w}:{h}:flags=area,format=rgb24'
    keys = [r['q'] for r in job['rows'] if key(r)]
    if len(keys)<3:
        return []
    points = [keys[round((len(keys)-1)*u)] for u in (.13,.50,.87)]
    if min(np.diff(points)) < 2.4:
        return []
    results = []
    for center in points:
        lo = max(job['window'][0],center-1.2)
        hi = min(job['window'][1],center+1.2)
        times, measures = [], []
        stream = timeline._decode(m,lo,hi,vf,(h,w,3))
        try:
            for t, image in stream:
                if len(times)%15 == 0 and mr.stopped(job):
                    raise InterruptedError('NS_TASK_STOPPED')
                chips = cv2.remap(image,xy,None,cv2.INTER_LINEAR)
                measures.append(chips.reshape(2,8,3,4,12,3).mean((3,4),dtype=np.float32))
                times.append(t)
        finally:
            stream.close()
        report = agreement(times,[x[0] for x in measures],[x[1] for x in measures])
        results.append(dict(report or {'matched':False}, at_s=round(center,3)))
        if not report or not report['matched']:
            break
    return results


def _plane(meta, ring):
    plane = sight.marker_fit(meta,ring)
    if not plane:
        x,y,w,h = ring
        plane = sight.marker_fit(meta,[x+.05*w, y+.05*h, .9*w, .9*h])
    if (not plane or plane.get('markers',0)<7 or plane.get('votes',0)<3 or
            plane.get('arc',0)<.72 or plane.get('residual',math.inf)>2.5):
        return
    points = np.asarray(plane['quad']).reshape(4,2)
    x,y,w,h = ring
    center = (points.mean(axis=0)-[x,y])/[w,h]
    extent = np.ptp(points,axis=0)/[w,h]
    if (np.isfinite(points).all() and np.max(abs(center-.5)) < .16 and
            np.min(extent)>.64 and np.max(extent)<1.34):
        return plane


def _letter_track(row, pictures, net, predict, fps):
    """Recheck a missed word, never assign a grade from colour or confidence alone."""
    from native_review import _complete
    import detector
    from sequence_review import _batch, _tensor

    times = row['sample_times']
    # One model input can contain repeated PTS on low-rate sources or clip edges.
    stamps = sorted({t:k for k,t in enumerate(times)}.items())
    if len(stamps)<5:
        return
    q = row['q']
    checked = {}
    def find(pos):
        k = stamps[pos][1]
        if k not in checked:
            # A partial neighbouring word in a distant corner must not extend
            # the central track back in time. Keep ambiguous *central* boxes.
            hits = []
            for h in predict(net,pictures[row['i'],k]):
                l,u,r,b = h['box']
                if h['score']>=.67 and abs((l+r)/2-90)<=35 and abs((u+b)/2-70)<=31:
                    hits.append(h)
            checked[k] = hits
        return checked[k]

    # Survey one ordinary and one delayed frame before expanding any track.
    for dt in (.10,.20):
        mid = min(range(len(stamps)),key=lambda a:abs(stamps[a][0]-q-dt))
        hits = find(mid)
        if not hits:
            continue
        if len(hits)!=1 or not _complete(hits[0]) or hits[0]['score']<.80:
            return
        anchor = hits[0]
        grade = anchor['grade']
        if (dt>.1 and grade!='MISS') or grade not in detector.CLASSES:
            return
        # Prove the start of a new local word. A static overlay, clipped
        # beginning, competing box or ambiguous partial hit cannot qualify.
        first = mid
        while first and find(first-1):
            first -= 1
        if not first or stamps[first][0]-stamps[first-1][0]>.075:
            return
        onset = stamps[first][0]
        delay = onset-q
        if not ((.08<=delay<=.235) if grade=='MISS' else (-.09<=delay<=.14)):
            return
        last = max(mid,first+2)
        if last>=len(stamps) or stamps[last][0]-onset < 1.5/fps-.001:
            return
        track, proof, crops = [], [], []
        for pos in range(first,last+1):
            t,k = stamps[pos]
            boxes = find(pos)
            if len(boxes)!=1 or t-stamps[pos-1][0]>.075:
                return
            hit = boxes[0]
            if (not _complete(hit) or hit['score']<.80 or hit['grade']!=grade or
                    detector.overlap(anchor['box'],hit['box'])<.52):
                return
            l,u,r,b = hit['box']
            if not (30<r-l<156 and 12<b-u<68 and abs((l+r)/2-90)<=25):
                return
            x,y = round((l+r)/2),round((u+b)/2)
            img = pictures[row['i'],k]
            # Two of three nearby glyph windows must read the same word.
            # These crops count as a single observation of this timestamp.
            for off in (-8,-4,0):
                crops.append(_tensor(img.crop((x-70,y-35+off,x+70,y+35+off)),(112,56)))
            track.append(k+1)
            proof.append(dict(hit,frame=k+1))
        word, = net.temporal['glyph'](_batch(crops))
        code = detector.CLASSES.index(grade)
        reads = word.reshape(len(track),3,6)
        score = float(np.min(np.max(reads[:,:,code],axis=1)))
        if (score<.95 or np.min(np.median(reads[:,:,code],axis=1))<.80 or
                np.any(np.delete(reads[:,:,:5],code,axis=2)>.90)):
            return
        peak = max(proof,key=lambda h:h['score'])
        return dict(noteId=row['i'],grade=grade,frame=peak['frame'],track=track,
                    score=round(score,5),onset=onset,source='word_track',
                    box=peak['box'],box_score=peak['score']),proof


def read_hidden_words(job, rows, pictures, net, spans, fps, predict):
    """At standard frame rates the normal native reader skips all-blank letter tracks."""
    if not 18<=fps<48 or 'glyph' not in net.temporal:
        return
    for r in rows:
        i = r['i']
        if (not key(r) or job['final'][i].get('reason')!='连续帧无法确认判定字'
                or not _blank(r) or r.get('nearby') or r.get('rivals') or job['signals'][i]
                or min(-spans[i][0],spans[i][1])<.32 or len(r['sample_times'])!=13
                or r['sequence_trace']['letter']!=[5]*13):
            continue
        stats = job['sampling']
        stats['word_probes'] = stats.get('word_probes',0)+1
        result = _letter_track(r,pictures,net,predict,fps)
        if result:
            job['final'][i],job['signals'][i] = result

def check_words(row, vote, glyph):
    """Record independent glyph support at the selected PTS before discarding model tensors."""
    if vote.get('grade')=='UNCERTAIN' or glyph is None or len(glyph)!=len(row['sample_times']):
        return
    import detector
    evidence = {}
    for k in vote.get('track',()):
        if not 1<=k<=len(glyph):
            continue
        word = glyph[k-1]
        c = int(np.argmax(word))
        if c<len(detector.CLASSES) and word[c]>=.80:
            evidence.setdefault(detector.CLASSES[c],set()).add(row['sample_times'][k-1])
    row['sequence_trace']['word_support'] = {k:len(times) for k,times in evidence.items()}


def _compatible(row, vote):
    # A secondary camera may only add a letter grade if another observation
    # agrees. Never promote a repeated conflicting glyph to an ordinary hit.
    support = row['sequence_trace'].get('word_support',{})
    g = vote['grade']
    match = {g}
    if g=='NORMAL' or (row['kind']!='BREAK' and g in ('CRITICAL_PERFECT','PERFECT')):
        match = {'CRITICAL_PERFECT'} if row['kind']=='BREAK' else {'CRITICAL_PERFECT','PERFECT'}
    if any(n>=2 and name not in match for name,n in support.items()):
        return False
    if vote.get('source')=='sequence' and not (vote.get('box_score',0)>=.80 and vote.get('box')):
        return any(support.get(name,0)>=2 for name in match)
    return True

def _strong(row, vote, window):
    """Only complete temporal tracks can fill blanks. Be stricter for a score loss."""
    grade = vote['grade']
    source = vote.get('source')
    if (grade not in {'NORMAL','CRITICAL_PERFECT','PERFECT','GREAT','GOOD','MISS'}
            or source not in {'sequence','contact','feedback','motion','impact','rim','native','word_track'}
            or not .95 <= vote.get('score',0) <= 1 or vote.get('noteId') != row['i']
            or not _compatible(row,vote)):
        return False
    stamps = row['sample_times']
    k = vote.get('frame')
    track = vote.get('track',[])
    if (type(k)!=int or not 1 <= k <= len(stamps) or k not in track or
            not all(type(hit)==int and 1 <= hit <= len(stamps) for hit in track)):
        return False
    times = sorted({stamps[hit-1] for hit in track})
    onset = vote.get('onset')
    if (len(times)<2 or times[-1]-times[0]<.015 or onset is None or
            not window[0]<=onset<=stamps[k-1]+.001 or stamps[k-1]>=window[1] or
            not -.16<=onset-row['q']<=(.42 if grade=='MISS' else .25)):
        return False
    if source=='feedback' and vote.get('effect')!={
            'NORMAL':'yellow','PERFECT':'yellow','GREAT':'pink','GOOD':'green'}.get(grade,'invalid'):
        return False
    if not calibrate.row_loss(row,grade):
        return row['kind']!='BREAK' or grade=='CRITICAL_PERFECT' or source=='feedback'
    if source in ('sequence','word_track'):
        if source=='word_track' and len(times)<3:
            return False
        return vote.get('box_score',0)>=.80 and bool(vote.get('box'))
    # Feedback losses require the original direction/colour checks as well as
    # agreement over three distinct frames. An isolated flash is not a grade.
    return (source=='feedback' and len(times)>=3 and vote['score']>=.98
            and vote.get('direction') in ('FAST','LATE')
            and grade in ('PERFECT','GREAT','GOOD') and not row.get('nearby')
            and not row.get('rivals'))


def _timestamp(row, result):
    return row['sample_times'][result['frame']-1]


def _direction_agrees(row, other, result):
    """Colour or a letter can support a grade without proving FAST or LATE."""
    code = {'FAST':1,'LATE':2}.get(result.get('direction'))
    if not code:
        return False
    def arrows(r):
        trace = r['sequence_trace']
        return {t for t,c,s in zip(r['sample_times'],trace.get('timing',()),trace.get('timing_strength',()))
                if c==code and s>=.93 and abs(t-result['onset'])<=.15}
    a,b = arrows(row),arrows(other)
    return len(a)>=2 and len(b)>=2 and min(abs(t-u) for t in a for u in b)<=.04


def _open_tail(job, row):
    """Only an empty strip or a short, uncontradicted word can be revisited."""
    i = row['i']
    if (not tail_feedback.eligible(row) or job['final'][i]['grade']!='UNCERTAIN'
            or job['signals'][i]):
        return False
    trace = row.get('sequence_trace') or {}
    check = trace.get('tail_check')
    letters, scores = trace.get('letter',()), trace.get('confidence',())
    times = row.get('sample_times',())
    return (len(times)==len(letters)==len(scores)==39 and len(set(times))>=17
            and (not check or bool(check.get('partial')) and not check.get('blocked'))
            and not any(c!=3 and p>=.80 for c,p in zip(letters,scores)))


def _camera_tail(row, other, vote, window):
    """Check chart binding, independently timed prints and cross-view agreement."""
    if (row['slide']!=other.get('slide') or vote.get('noteId')!=row['i']
            or vote.get('source')!='strip' or vote.get('slide_shape')!=row['slide']['shape']):
        return
    grade = vote['grade']
    first = row['sequence_trace'].get('tail_check') or {}
    proof = other.get('sequence_trace',{}).get('tail_check') or {}
    if (not proof.get('confirmed') or not (proof.get('applied') or proof.get('direction_only'))
            or proof.get('grade')!=grade or (first and first.get('grade')!=grade)):
        return
    if grade=='MISS':
        if (proof.get('method')!='too_late' or vote.get('slide_text')!='TOO LATE'
                or vote.get('direction')):
            return
    elif (grade not in ('GREAT','GOOD') or proof.get('method') not in ('center_strip','printed_grade')
          or (proof['method']=='center_strip' and not .95<=vote.get('score',0)<=1)
          or vote.get('direction') not in ('FAST','LATE')
          or proof.get('direction')!=vote['direction']
          or (first and first.get('direction')!=vote['direction'])):
        return
    times = other.get('sample_times',())
    track = vote.get('track',())
    if (len(times)!=39 or vote.get('frame') not in track
            or any(type(k)!=int or not 1<=k<=39 for k in track)):
        return
    evidence = set(track) & set(proof.get('frames',()))
    if vote['frame'] not in evidence:
        return
    stamps = sorted({times[k-1] for k in evidence})
    onset = vote.get('onset')
    if (len(stamps)<3 or stamps[-1]-stamps[0]<.06 or stamps[-1]-stamps[0]>.52
            or any(b-a>.092 for a,b in zip(stamps,stamps[1:]))
            or onset is None or not window[0]<=onset<=stamps[0]+.001
            or stamps[0]-onset>.12 or stamps[-1]>=window[1]
            or not (-.04 if grade=='MISS' else -.435)<onset-row['q']<(.80 if grade=='MISS' else .682)):
        return
    primary = row['sample_times']
    if any(min(abs(t-u) for u in primary)>.04 for t in stamps):
        return
    seen = {primary[k-1] for k in first.get('frames',()) if 1<=k<=len(primary)}
    if first and (not seen or any(min(abs(t-u) for u in stamps)>.085 for t in seen)):
        return
    decision = dict(vote,view='handcam')
    if decision.get('direction') and len(seen)<2:
        decision.pop('direction')
        decision['slide_text'] = grade
    return decision


def _tail_times(row, vote):
    stamps = row.get('sample_times',())
    times = {stamps[k-1] for k in vote.get('track',()) if type(k)==int and 1<=k<=len(stamps)}
    if vote.get('onset') is not None:
        times.add(vote['onset'])
    return times


def merge(job, side):
    """Commit only after validating the entire second pass. Never replace an existing vote."""
    main = job['rows']
    if len(main)!=len(side['rows']):
        raise ValueError('Secondary note count changed')
    taken = {}
    used_tails = {}
    for row in main:
        result = job['final'][row['i']]
        if key(row) and result['grade']!='UNCERTAIN':
            taken.setdefault(row['label'],[]).append((row['q'],_timestamp(row,result)))
        elif 'slide' in row and result['grade']!='UNCERTAIN':
            used_tails.setdefault(row['label'],set()).update(_tail_times(row,result))
    changes = []
    tails = 0
    for index,(row,other) in enumerate(zip(main,side['rows'])):
        if any(row[k] != other[k] for k in ('i','q','label','kind')):
            raise ValueError('Secondary note binding changed')
        i = row['i']
        prior = job['final'][i]
        if 'slide' in row:
            if not _open_tail(job,row) or i not in side['final']:
                continue
            vote = _camera_tail(row,other,side['final'][i],job['window'])
            if vote:
                # A handcam crop has a different rectangle. Deduplicate against
                # the already-scored tails by endpoint and time instead.
                occupied = used_tails.setdefault(row['label'],set())
                stamps = _tail_times(other,vote)
                if any(abs(t-u)<.055 for t in stamps for u in occupied):
                    continue
                occupied.update(stamps)
                trace = dict(other['sequence_trace'],primary_tail=row['sequence_trace'].get('tail_check'))
                changes.append((index,i,dict(other,sequence_trace=trace),vote,side['signals'][i]))
                tails += 1
            continue
        if side.get('sampling',{}).get('tails_only'):
            continue
        if (not key(row) or prior['grade']!='UNCERTAIN' or
                prior.get('reason')!='连续帧无法确认判定字' or not _blank(row)
                or job['signals'][i] or not _strong(other,side['final'][i],job['window'])):
            continue
        result = side['final'][i]
        stamp = _timestamp(other,result)
        if any(round(abs(q-row['q']), 9)<.13 or sight.duplicate_time(t, stamp)
               for q,t in taken.get(row['label'],())):
            continue
        # All other newly admitted pairs have already passed the same-lane
        # and duplicate checks together in the independent camera pass.
        vote = dict(result,view='handcam')
        if 'direction' in vote and not _direction_agrees(row,other,result):
            vote.pop('direction')
        other['sequence_trace']['primary_blank'] = row['sequence_trace']['votes'][5]
        changes.append((index,i,other,vote,side['signals'][i]))
    for index,i,row,vote,hits in changes:
        main[index] = row
        job['final'][i] = vote
        job['signals'][i] = hits
    return dict(recovered=len(changes),tail_recovered=tails,
                grades=dict(Counter(x[3]['grade'] for x in changes)))


def alignment(job, view, mr, info):
    """Check the physical camera independently of any grade or model output."""
    if mr.stopped(job):
        raise InterruptedError('NS_TASK_STOPPED')
    # Even a perfect match is not independent when the two crops overlap.
    x,y,w,h = view['capture']
    a,b,c,d = view['ring']
    overlap = max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
    if overlap > .08*min(w*h,c*d):
        info.update(state='uncertain_geometry')
        return
    plane = _plane(job['m'],view['ring'])
    if not plane:
        info.update(state='uncertain_geometry')
        return
    if view.get('video_mirror','none')!='none':
        plane=dict(plane,quad=core.mirror_quad(plane['quad'],view['video_mirror']))
    checks = sync(job,view,plane,mr)
    info.update(checks=checks)
    if len(checks)!=3 or not all(z['matched'] for z in checks):
        info.update(state='unverified_sync')
        return
    if mr.stopped(job):
        raise InterruptedError('NS_TASK_STOPPED')
    return plane


def recover(job, project, view, options, net, mr, evaluate, fps):
    """Sequential, optional pass. The main result survives an unavailable second view."""
    keys = [r for r in job['rows'] if key(r)]
    count = sum(job['final'][r['i']]['grade']=='UNCERTAIN' and _blank(r) for r in keys)
    full = count>=20 and count*2>=len(keys)
    tails = {r['i'] for r in job['rows'] if _open_tail(job,r)}
    info = job['sampling']['dual_review'] = dict(keys=len(keys),primary_blank=count,recovered=0,
                                                 tail_candidates=len(tails),tail_recovered=0)
    if not full and (not tails or len(keys)<3 or 'strip' not in net.temporal):
        info.update(state='not_needed')
        return
    if (not project or not view or not view.get('capture') or not view.get('ring')
            or options.get('centers') is not None or 'feedback' not in net.temporal
            or timeline.cv2 is None or not 15<=fps<=120):
        info.update(state='unavailable')
        return
    try:
        plane = alignment(job,view,mr,info)
        if not plane:
            return
        camera = dict(view,scene='handcam',capture=None,quad=plane['quad'])
        rows = mr.make_rows(job['m'],project,camera,options)
        side = dict(job,scene='handcam',area=view['ring'],rows=rows,signals={},final={},
                    marks={},pending=set(),sampling={},dual_second_pass=True)
        side.pop('letter_layout',None)
        if full:
            evaluate(side,options,net,mr,fps)
        else:
            import sequence_review
            sequence_review.read_selected_tails(side,tails,net,mr,fps)
        if mr.stopped(job):
            raise InterruptedError('NS_TASK_STOPPED')
        if not side['sampling'].get('bezel'):
            info.update(state='no_bezel')
            return
        info.update(state='complete',area=view['ring'],quad=plane['quad'],
                    sampling=side['sampling'],**merge(job,side))
    except InterruptedError as error:
        raise ValueError('NS_TASK_STOPPED · 双画面复查已取消。') from error
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError,timeline.cv2.error,np.linalg.LinAlgError) as error:
        if mr.stopped(job) or 'NS_TASK_STOPPED' in str(error):
            raise
        info.update(state='secondary_error',failure=type(error).__name__)
