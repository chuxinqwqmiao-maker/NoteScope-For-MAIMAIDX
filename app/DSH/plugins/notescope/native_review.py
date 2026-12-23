"""Resolve short contacts from unique video timestamps and independent glyph views."""
import numpy as np

import detector


def _complete(hit):
    l, t, r, b = hit['box']
    return (0 < l < r < 180 and 0 < t < b < 140 and abs((l+r)/2 - 90) <= 35
            and abs((t+b)/2 - 70) <= 31 and not hit.get('ambiguous'))


def native_cue(row, span, pulse, motion, contact, before, after):
    """Separate overlapping letters using a change in the source video."""
    raw = row.get('_native')
    if raw is None or contact is None or motion is None or pulse is None:
        return
    times, ids, glyph, timing, boxes = raw
    current = row['sequence_trace']
    stamps = np.asarray(row['sample_times'])
    t = np.asarray(times)
    if (np.any(np.diff(t) <= .0001) or len(t) < 6 or len(stamps) != 13):
        return
    if timing is None:
        timing = np.eye(3)[current['timing']][ids]*np.asarray(current['timing_strength'])[ids,None]
    grade, position, _, speed = pulse
    whole, starts, phase, arrow, _ = motion
    event, stage, word, _, _ = contact
    letter = int(whole.argmax())
    c = max(0,letter-1)
    br = row['kind']=='BREAK'
    if (letter==6 or (letter==1 and br) or (letter==2 and not br) or
            whole[letter]<.959 or grade[c]<.959 or min(-span[0],span[1])<.069):
        return
    printed = 1 if letter==1 else c
    p = int(position.argmax())
    u = starts[:,letter]*phase[:,1]
    m = int(u.argmax())
    if (position[p]<.35 or u[m]<.30 or abs(stamps[p]-stamps[m])>.054 or
            starts[m,letter]<.68):
        return
    # The word and its box must agree. The second best offset rejects one
    # lucky position, e.g. a piece of an arrow under a hand.
    grade_name = detector.CLASSES[printed]
    views = np.sort(glyph[:,:,printed],axis=1)
    readable = (views[:,-2]>.90) & (views[:,-1]>.956)
    strength = np.zeros(len(t))
    for k,hits in enumerate(boxes):
        if len(hits)==1 and _complete(hits[0]) and hits[0]['grade']==grade_name:
            strength[k] = hits[0]['score']
    rel = t - stamps[p]
    anchors = np.flatnonzero((np.abs(rel)<.052) & readable & (strength>.36))
    if not len(anchors):
        return
    k = int(anchors[np.argmin(np.abs(rel[anchors]))])
    if (k and t[k]-t[k-1]<.057 and readable[k-1] and abs(rel[k-1])<.021 and
            (k==1 or not readable[k-2]) and strength[k]>.77):
        k -= 1
    if k>0 and .009<t[k]-t[k-1]<.023 and readable[k-1] and strength[k-1]>.78:
        if (k==1 or not readable[k-2]) and abs(rel[k-1])<.046:
            k -= 1
    delta = t[k]-row['q']
    if not ((.106<delta<.318) if c==4 else (-.138<delta<(.192 if c else .175))):
        return
    near = (t>=t[k]) & (t<=t[k]+.116)
    old = (t<t[k]-.006)&(t>=t[k]-.107)
    if k<1 or not np.any(old):
        return
    prior = before.get('onset')
    later = after.get('onset')
    if (prior is not None and t[k]-prior<.015) or (later is not None and later-t[k]<.015):
        return
    # No time overlap, even when the neighboring letter has the same colour.
    if later is not None:
        near &= t < later-.004
    if prior is not None and prior>t[k]-.09 and before['grade']==grade_name:
        return
    if later is not None and later<t[k]+.09 and after['grade']==grade_name:
        return
    if delta < span[0]+.034 or delta > span[1]+.056:
        return
    if prior is None and span[0]>-.108:
        return
    if prior is None and span[0]>-.33 and delta < .52*span[0]+.008:
        return
    if later is None and span[1]<.33 and delta > .51*span[1]:
        return
    if later is not None and delta > .57*span[1] and after['grade']==grade_name:
        return
    lead = np.abs(stamps-t[k])<.049
    early = (stamps<t[k]-.007)&(stamps>t[k]-.146)
    same = (event[:,printed]>.72) & (stage[:,1]>.54)
    if not np.any(lead & same):
        return
    direct = bool(np.any(lead & same & (word[:,printed]>.75)))
    vivid = (position[p]>.45 and grade[c]>.978 and whole[letter]>.976 and
             np.any(lead & same & (event[:,printed]>.86)))
    stroke = np.any(early & ((phase[:,0]>.60) | (stage[:,0]>.61)))
    d = int(timing[k].argmax())
    if (not d or timing[k,d]<.917 or (d==1 and delta>.075) or (d==2 and delta<-.055)):
        d = 0
    if c!=4 and later is None and span[1]<.228:
        previous = np.delete(glyph[k-1,:,:5],printed,axis=1)
        if t[k]-t[k-1]<.071 and (np.max(np.sort(previous,axis=0)[-2])>.80 or
                any(h['grade']!=grade_name and h['score']>.72 for h in boxes[k-1])):
            return
        if delta>.038 and timing[k,1]>.9:
            return
    changed = not np.any(old & readable)
    if not changed:
        # Same coloured words can be separated on a change to a fresh
        # FAST/LATE indicator. The arrow does not determine the grade.
        if (not d or prior is None or not .079<t[k]-prior<.248 or
                strength[k]<.79 or not vivid or not direct or
                not np.any(old & readable & (timing[:,0]>.94)) or
                np.any(old & (t>=t[k]-.051)&(timing[:,d]>.89)) or
                np.count_nonzero(near & readable & (timing[:,d]>.94))<2):
            return
    elif not (stroke or (vivid and np.any(old & (strength==0)))):
        return
    # Do not accept a static picture, or a single ambiguous onset.
    consistent = near & readable
    proof = consistent & (strength>.77)
    stable = (np.count_nonzero(consistent)>=2 and np.any(proof) and
              np.any(consistent & (t>t[k]+.012)) and
              (np.count_nonzero(proof)>=2 or (vivid and direct)))
    if not stable:
        # One-grade flashes must be bounded by an earlier absence and a
        # different, independently confirmed following letter.
        if (not changed or not vivid or later is None or k+1>=len(t) or
                not .012<t[k+1]-t[k]<.059 or abs(t[k+1]-later)>.026 or
                after['grade']==grade_name or not boxes[k+1] or
                len(boxes[k+1])!=1 or not _complete(boxes[k+1][0]) or
                boxes[k+1][0]['score']<.78 or boxes[k+1][0]['grade']!=after['grade']):
            return
        if strength[k]<.78:
            a = np.asarray(current['letter'])
            power = np.asarray(current['confidence'])
            if (not direct or not np.any(lead & (a==printed) & (power>.89)) or
                    views[k,-2]<.962 or not np.any(early & (stage[:,0]>.84))):
                return
        proof = np.zeros_like(near)
        proof[k] = True
    if (not np.any(proof) or (not direct and not vivid) or
            (c==4 and not np.any(lead & (event[:,4]>.89))) or
            (c==1 and not (direct or (d and strength[k]>.80))) or
            (c==0 and br and (d or not direct))):
        return
    eligible = np.flatnonzero(proof)
    pick = int(eligible[0])
    if t[pick]-t[k]>.055:
        return
    value = dict(noteId=row['i'], grade=grade_name if c else 'NORMAL',
                 source='native', frame=pick+1, onset=times[k],
                 track=[int(z)+1 for z in eligible],
                 score=round(float(min(whole[letter],grade[c],views[k,-2])),5))
    if (d and c in (1,2,3) and speed[d]>.85 and arrow[d]>.86 and
            not np.any(consistent & (timing[:,3-d]>.88))):
        value['direction'] = 'FAST' if d==1 else 'LATE'
    data = dict(times=times, primary_times=row['sample_times'],
                frame=pick+1, grade=grade_name, occupied=bool(not changed),
                box_score=round(float(strength[pick]),5),
                readings=views[:,-2].round(4).tolist(),
                timing=np.asarray(timing).round(4).tolist())
    return value, data


def clear_transition(row, span, pulse, motion, contact, before, after):
    """Match a short, legible run bracketed by different letters or blanks."""
    raw = row.get('_native')
    if raw is None or pulse is None:
        return
    times, ids, glyph, timing, boxes = raw
    trace = row['sequence_trace']
    t = np.asarray(times)
    if np.any(np.diff(t)<=.0001) or len(t)<6:
        return
    if timing is None:
        timing = np.eye(3)[trace['timing']][ids]*np.asarray(trace['timing_strength'])[ids,None]
    glyphs = np.sort(glyph,axis=1)[:,-2]
    readings = np.full(len(t),-1,dtype=int)
    for k,hits in enumerate(boxes):
        if len(hits)!=1 or hits[0]['score']<.785 or not _complete(hits[0]):
            continue
        c = detector.CLASSES.index(hits[0]['grade'])
        if glyphs[k,c]>.92:
            readings[k] = c
    visible = readings>=0
    choices = []
    for k in np.flatnonzero(visible):
        if k<2:
            continue
        c = int(readings[k])
        delta = t[k]-row['q']
        miss = c==4
        if not ((.101<delta<.295) if miss else (-.107<delta<.168)):
            continue
        # A moving hand can briefly hide the middle of one grade.
        # Require a real break before it, not merely another crop of it.
        rel = t-t[k]
        old = (rel<-.003)&(rel>=-.145)
        if (np.any(old & (glyphs[:,c]>.72)) or np.count_nonzero(old)<2 or
                not np.any(old & (np.max(np.delete(glyphs,c,axis=1),axis=1)>.865))):
            continue
        if not miss and after.get('onset') is None and span[1]<.228:
            # The grade immediately before this run may already belong to
            # this note. Do not take the next strike merely because its word
            # lasts longer or has a more legible box.
            previous = np.delete(glyphs[k-1,:5],c)
            if rel[k-1]>-.071 and (visible[k-1] or previous.max()>.80):
                continue
            if delta>.038 and timing[k,1]>.9:
                continue
        before_t = before.get('onset')
        after_t = after.get('onset')
        if ((before_t is not None and t[k]-before_t<.023) or
                (after_t is not None and after_t-t[k]<.024)):
            continue
        if before_t is None and delta<span[0]*.47+.006:
            continue
        if after_t is None and delta>span[1]*.48:
            continue
        if miss:
            if (span[0]>-.12 or span[1]<.19 or delta>span[1]+.005 or
                    (before_t is None and span[0]>-.28)):
                continue
        else:
            if (delta<span[0]+.031 or delta>span[1]-.023 or
                    (abs(delta)>.072 and min(-span[0],span[1])<.158)):
                continue
            if abs(delta)>.092 and min(-span[0],span[1])<.237:
                continue
        affected = (rel>=0)&(rel<=.144)
        if after_t is not None:
            affected &= t < after_t-.005
        # Segmentation ends on a class transition or an intervening long gap.
        end = t[k]
        track = []
        for a in np.flatnonzero(affected):
            if visible[a] and readings[a]!=c:
                break
            if t[a]-end>.071:
                break
            if readings[a]==c:
                if detector.overlap(boxes[k][0]['box'],boxes[a][0]['box'])<.43:
                    break
                track.append(int(a))
                end=t[a]
        if len(track)<2 or end-t[k]<.023:
            continue
        if max(boxes[q][0]['score'] for q in track)<.834:
            continue
        grade = detector.CLASSES[c]
        br = row['kind']=='BREAK'
        loss = c>=2 or (c==1 and br)
        if ((grade==before.get('grade') and before_t is not None and t[k]-before_t<.25) or
                (grade==after.get('grade') and after_t is not None and after_t-t[k]<.19)):
            continue
        times0 = np.asarray(row['sample_times'])
        s = np.asarray(trace['letter'])
        conf = np.asarray(trace['confidence'])
        near = (times0>=t[k]-.007)&(times0<=end+.007)
        if not np.any(near & (s==c)&(conf>.75)):
            continue
        hint = pulse[0][c if loss else 0]
        active = (motion is not None and motion[0][c+1 if loss else c]>.68)
        direction = np.asarray(timing)[track]
        d = int(direction.mean(axis=0).argmax())
        shown = d and np.min(direction[:,d])>.88
        if miss:
            if len(track)<3 or not (hint>.49 or active):
                continue
        elif loss:
            if (len(track)<3 and not (shown and (hint>.76 or active))) or not (
                    hint>.64 or active or (len(track)>=3 and shown and c>=2)):
                continue
        else:
            if (hint<.75 and not active) or (br and (shown or hint<.92)):
                continue
            if np.any((s>=2)&(s<5)&(conf>.84)&near):
                continue
        if np.any(near & (s<5)&(s!=c)&(conf>.84)):
            continue
        value = dict(noteId=row['i'],grade=grade if loss else 'NORMAL',source='native',
                     frame=int(k)+1,onset=times[k],track=[a+1 for a in track],
                     score=round(float(min(glyphs[k,c],boxes[k][0]['score'])),5))
        if (loss and not miss and shown and (d!=1 or delta<.066) and
                (d!=2 or delta>-.042)):
            value['direction'] = 'FAST' if d==1 else 'LATE'
        receipt = dict(times=times,primary_times=row['sample_times'],frame=int(k)+1,
                       grade=grade,box_score=boxes[k][0]['score'],
                       readings=glyphs[:,c].round(4).tolist(),timing=timing.round(4).tolist())
        choices.append((value,receipt))
    if len(choices)==1:
        return choices[0]


def native_contact(row, span, pulse, motion, contact, before, after):
    args = (row,span,pulse,motion,contact,before,after)
    return native_cue(*args) or clear_transition(*args) or brief_word(*args)


def consecutive_words(row, next_row, before, after, next_end):
    """Find two different, directly observed contacts compressed into adjacent frames."""
    raw = row.get('_native')
    other = next_row.get('_native')
    if (raw is None or other is None or raw[3] is None or other[3] is None or
            not .088 < next_row['q'] - row['q'] < .203 or
            row['label']!=next_row['label'] or row['kind']=='HOLD' or next_row['kind']=='HOLD'):
        return
    times, ids, chars, timing, boxes = raw
    t = np.asarray(times)
    if np.any(np.diff(t)<.008):
        return
    def letter(view,n):
        z, detections = view[2][n], view[4][n]
        if len(detections)!=1 or not _complete(detections[0]) or detections[0]['score']<.80:
            return
        c = detector.CLASSES.index(detections[0]['grade'])
        if c==4 or np.count_nonzero(z[:,c]>.951)<2:
            return
        return c
    observed = [letter(raw,n) for n in range(len(t))]
    for k in range(3,len(t)-3):
        a,b = observed[k:k+2]
        if a is None or b is None or a==b or not .010<t[k+1]-t[k]<.026:
            continue
        if not (-.066<t[k]-row['q']<.089 and -.142<t[k+1]-next_row['q']<-.037):
            continue
        if any(z is not None for z in observed[k-3:k]) or observed[k+1:k+4]!=[b]*3:
            continue
        if (not np.all(np.sort(chars[k-3:k,:,5],axis=1)[:,-2]>.93) or
                np.count_nonzero(chars[k,:,a]>.95)<3):
            continue
        if before.get('onset',-1.)>t[k]-.136 or after.get('onset',float('inf'))<t[k+1]+.072:
            continue
        # The FAST direction and the second word must agree across both
        # sampled windows, and the first word must not be reused.
        adjacent = [n for n,x in enumerate(other[0]) if abs(x-t[k+1])<.001]
        if len(adjacent)!=1 or b==0 or next_end - t[k+1]<.068:
            continue
        h = adjacent[0]
        if (h+2>=len(other[0]) or any(letter(other,n)!=b for n in range(h,h+3))
                or np.min(other[3][h:h+3,1])<.93 or np.max(np.diff(other[0][h:h+3]))>.028
                or np.min(np.diff(other[0][h:h+3]))<.009):
            continue
        pair = []
        for r,source,c,points in [(row,raw,a,[k]),(next_row,other,b,[h,h+1,h+2])]:
            n = points[0]
            label = detector.CLASSES[c]
            loss = c>=2 or (c==1 and r['kind']=='BREAK')
            direction = int(source[3][n].argmax())
            value = dict(noteId=r['i'],grade=label if loss else 'NORMAL',source='native',
                         frame=n+1,onset=source[0][n],track=[m+1 for m in points],
                         score=float(source[4][n][0]['score']))
            if direction and loss and source[3][n,direction]>.94:
                value['direction']='FAST' if direction==1 else 'LATE'
            receipt = dict(times=source[0],primary_times=r['sample_times'],frame=n+1,
                           grade=label,box_score=value['score'],pair=[row['i'],next_row['i']],
                           readings=np.sort(source[2][:,:,c],axis=1)[:,-2].round(4).tolist(),
                           timing=source[3].round(4).tolist())
            pair.append((value,receipt))
        return pair


def _confirm_native(j, lanes, spans):
    """Accept new words only after the neighboring grades have been reconciled."""
    def accept(row, proposal):
        value, data = proposal
        t, ids, _, _, boxes = row['_native']
        # The old model outputs remain indexed by the original 13-frame
        # window. Detections and the final vote refer to unique native PTS.
        row['sample_times'] = t
        row['sequence_trace']['native'] = data
        j['signals'][row['i']] = [dict(h,frame=k+1) for k,hits in enumerate(boxes) for h in hits]
        j['final'][row['i']] = value

    for rows in lanes.values():
        def at(n):
            return j['final'][rows[n]['i']] if 0<=n<len(rows) else {}
        for n,r in enumerate(rows):
            if '_native' not in r or at(n)['grade']!='UNCERTAIN':
                continue
            if (at(n+1).get('grade')=='UNCERTAIN' and spans[r['i']][0]<-.255 and
                    spans[rows[n+1]['i']][1]>.101):
                pair = consecutive_words(r,rows[n+1],at(n-1),at(n+2),
                                         rows[n+2]['q'] if n+2<len(rows) else float('inf'))
                if pair:
                    accept(r,pair[0])
                    accept(rows[n+1],pair[1])
                    continue
            if '_votes' not in r:
                continue
            candidate = None
            if n+1<len(rows):
                candidate = restarted_word(r,rows[n+1],at(n-1),at(n+1))
            if not candidate:
                candidate = native_contact(r,spans[r['i']],*r['_votes'],at(n-1),at(n+1))
            if candidate:
                accept(r,candidate)


def brief_word(row, span, pulse, motion, contact, before, after):
    """A glove can cover a letter almost as soon as it appears."""
    raw = row.get('_native')
    if raw is None or not contact or min(-span[0],span[1]) < .221:
        return
    times, ids, chars, arrows, boxes = raw
    t = np.asarray(times)
    main = np.asarray(row['sample_times'])
    e, step, word, _, direction = contact
    if len(main)!=13 or len(t)<6 or np.any(np.diff(t)<.006):
        return
    trace = row['sequence_trace']
    votes = np.asarray(trace['votes'])
    c = int(votes.argmax())
    br = row['kind']=='BREAK'
    if votes[c]<.79 or c>=4:
        return
    g = detector.CLASSES[c]
    loss = c>=2 or (c==1 and br)
    if arrows is None:
        arrows = np.eye(3)[trace['timing']][ids] * np.asarray(trace['timing_strength'])[ids,None]
    views = np.sort(chars,axis=1)[:,-2]
    shown = (views[:,c]>.91)
    if not 1 <= np.count_nonzero(shown)<=3:
        return
    k = int(np.flatnonzero(shown)[0])
    delta = t[k]-row['q']
    if (k==0 or not -.112<delta<.136 or
            not np.any((t<t[k])&(t>t[k]-.113)&(views[:,5]>.72)) or
            delta<span[0]+.092 or delta>span[1]-.11):
        return
    if (t[k]-before.get('onset',-1.)<.153 or
            after.get('onset',float('inf'))-t[k]<.138):
        return
    near = abs(t-t[k])<.067
    if (np.any(shown & ~near) or np.any(np.delete(views[near,:5],c,1)>.915)):
        return
    around = np.abs(main-t[k])<.044
    center = np.abs(main-t[k])<.021
    found = around & (e[:,c]>.775) & (step[:,1]>.588)
    solid = center & found & (word[:,c]>.88)
    if not np.any(solid):
        return
    direct = (len(boxes[k])==1 and boxes[k][0]['grade']==g and
              boxes[k][0]['score']>.782 and _complete(boxes[k][0]))
    d = int(arrows[k].argmax())
    visible = (d and arrows[k,d]>.934 and np.any(solid&(direction[:,d]>.86)) and
               not np.any((arrows[:,3-d]>.884)&near) and
               (d!=1 or delta<.056) and (d!=2 or delta>-.042))
    if not loss:
        if (not direct or votes[c]<.94 or (br and (visible or c)) or
                np.unique(main[found]).size<2 or not pulse or pulse[0][0]<.93):
            return
    elif not visible:
        return
    elif direct:
        aligned = around & (word[:,c]>.84) & (direction[:,d]>.89)
        if (votes[c]<.916 or np.unique(main[aligned]).size<2 or
                not np.any(around & (np.asarray(trace['letter'])==c)&
                           (np.asarray(trace['confidence'])>.875))):
            return
    else:
        # Even without a complete box, require distinct frames with
        # matching print or colour. A direction alone never sets a grade.
        if (c==1 or br or np.max(e[solid,c])<.937 or
                np.max(step[solid,1])<.91 or not np.any(around &
                (np.asarray(trace['letter'])==c)&(np.asarray(trace['confidence'])>.55))):
            return
        alt = (main>=t[k]-.049)&(main<t[k]+.078)
        secondary = alt & (word[:,c]>.86)&(direction[:,d]>.89)
        if np.unique(main[secondary]).size<2:
            return
    value = dict(noteId=row['i'], grade=g if loss else 'NORMAL', source='native',
                 frame=k+1, onset=times[k], track=[k+1], score=round(float(votes[c]),5))
    if loss and visible:
        value['direction'] = 'FAST' if d==1 else 'LATE'
    data = dict(times=times, primary_times=row['sample_times'], grade=g,
                frame=k+1, box_score=boxes[k][0]['score'] if direct else 0.,
                readings=views[:,c].round(4).tolist(), timing=arrows.round(4).tolist())
    return value, data


def restarted_word(row, neighbor, before, following):
    """Recognise two equal grades only when the text visibly restarts.

    At native frame rate the large initial letter contracts on each hit.
    A second impact expands both sides of the word and contracts again.
    Adjacent boxes of a stationary or fading word must never count twice.
    """
    raw = row.get('_native')
    if (not raw or raw[3] is None or 'onset' not in following or
            not .05<neighbor['q']-row['q']<.155 or
            row['label']!=neighbor['label'] or following['grade'] not in ('GREAT','GOOD','PERFECT')):
        return
    times, _, glyph, arrows, hits = raw
    t = np.asarray(times)
    if len(t)<8 or np.any(np.diff(t)<.009):
        return
    name = following['grade']
    c = detector.CLASSES.index(name)
    b = int(np.argmin(np.abs(t-following['onset'])))
    if b<4 or b+3>=len(t) or abs(t[b]-following['onset'])>.004:
        return
    scores = np.sort(glyph[:,:,c],axis=1)[:,-2]
    good = np.array([len(h)==1 and h[0]['grade']==name and _complete(h[0])
                     and h[0]['score']>.754 for h in hits],dtype=bool)&(scores>.934)
    if not np.all(good[b-3:b+4]):
        return
    a = b-3
    while a>0 and good[a-1]:
        a -= 1
    if (not a or not .039<t[b]-t[a]<.136 or
            abs(t[a]-row['q'])>.052 or t[a]-before.get('onset',-1.)<.04 or
            (before.get('onset') is None and row['q']-t[a]>.034) or
            not np.all((np.diff(t[a-1:b+4])<.021))):
        return
    if (not hits[a-1] or len(hits[a-1])!=1 or hits[a-1][0]['grade']==name or
            hits[a-1][0]['score']<.77 or not _complete(hits[a-1][0])):
        return
    box = np.asarray([h[0]['box'] for h in hits[a:b+4]])
    width = box[:,2]-box[:,0]
    gap = b-a
    left = width[:gap]
    right = width[gap:]
    if (left[0]-left[-1]<6 or right[0]-right[-1]<6 or
            np.max(np.diff(left))>1 or np.max(np.diff(right))>1 or
            right[0]-left[-1]<5 or abs(left[0]-right[0])>5 or
            box[gap-1,0]-box[gap,0]<2 or box[gap,2]-box[gap-1,2]<1 or
            np.ptp((box[:,2]+box[:,0])/2)>3.5):
        return
    vote = row.get('_votes')
    if not vote or not vote[2]:
        return
    stamp = np.asarray(row['sample_times'])
    hit, step, text, _, _ = vote[2]
    close = (stamp>=t[a]-.004)&(stamp<t[b]-.003)
    if (vote[0][0][c if c!=1 or row['kind']=='BREAK' else 0]<.87 or
            not np.any(close&(hit[:,c]>.91)&(step[:,1]>.77)&(text[:,c]>.87))):
        return
    d = int(arrows[a].argmax())
    if not d or np.min(arrows[a:b+3,d])<.93:
        return
    direction = 'FAST' if d==1 else 'LATE'
    if following.get('direction',direction)!=direction:
        return
    value = dict(noteId=row['i'],grade=name,source='native',frame=a+1,
                 onset=times[a],score=hits[a][0]['score'],track=list(range(a+1,b+1)),
                 direction=direction,restart_with=neighbor['i'])
    data = dict(times=times,primary_times=row['sample_times'],frame=a+1,grade=name,
                box_score=value['score'],restart=b+1,width=width.tolist(),
                readings=scores.round(4).tolist(),timing=arrows.round(4).tolist())
    return value, data
