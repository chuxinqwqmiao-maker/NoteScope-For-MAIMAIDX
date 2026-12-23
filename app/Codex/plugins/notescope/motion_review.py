"""Require independent frame evidence for a newly detected key strike."""
import numpy as np

from strike_review import (
    aligned_hit, corroborated_loss, shared_contact, strike_vote, timed_break,
    tracked_normal, verified_drop,
)


def _n(times, valid):
    return np.unique(times[valid]).size


def observed_motion(row, times, span, trace, impact, appearance, motion, hidden, fps):
    """Check the moving cue, its start and the display response.

    No time, grade or score is read from the training library. Two matching
    clip labels are insufficient without support in the camera frames.
    """
    if fps < 18 or len(times) != 13 or min(-span[0],span[1]) < .078:
        return
    grade, position, state, direction = impact
    whole, starts, phase, speed, local = motion
    letter = int(whole.argmax())
    br = row['kind'] == 'BREAK'
    if letter == 6 or (letter == 2 and not br) or (letter == 1 and br):
        return
    c = max(0, letter - 1)
    if whole[letter] < .968 or grade[c] < .955:
        return
    times = np.asarray(times)
    q = row['q']
    delta = times - q
    fast = min(-span[0],span[1]) < .18
    frames = starts[:,letter] > .66
    active = phase[:,1] > .36
    if _n(times, frames) < 2 or not np.any(frames & active):
        return
    start = int(np.flatnonzero(frames & active)[0])
    t = int(position.argmax())
    if start > 0 and frames[start-1] and phase[start-1,1] > .25 and position[start-1] > .16:
        start -= 1
    onset = times[start]
    dt = delta[start]
    if not max(-.13,span[0]+.029) <= dt <= min(.288 if c==4 else .174,span[1]-.009):
        return
    if ((fast and (abs(dt) > .088 or position[t] < .25)) or
            (c == 4 and dt < .071) or (c < 2 and abs(dt) > .124) or
            abs(times[t]-onset) > (.043 if fast else .078) or
            (np.max(state[max(0,start-1):start+2,1]) < .34 and
             (position[t] < .39 or np.max(state[max(0,start-1):start+2,1]) < .14))):
        return
    dist = times - onset
    if np.any(frames & ((dist < -.071) | (dist > .147))):
        return
    around = (delta > span[0]+.02) & (delta < span[1]-.01) & (dist > -.045) & (dist < .157)
    close = around & (abs(dist) <= .057)
    if _n(times,around) < 2:
        return
    vote = np.asarray(trace['votes'])
    symbol = np.asarray(trace['letter'])
    prob = np.asarray(trace['confidence'])
    effect = np.asarray(trace.get('effect_votes',[0.]*6))
    cue = np.asarray(trace.get('effect_type',[3]*13))
    bright = np.asarray(trace.get('effect_strength',[0.]*13))
    present = np.asarray(trace.get('effect_active',[0.]*13))
    arrow = np.asarray(trace.get('timing',[0]*13))
    quality = np.asarray(trace.get('timing_strength',[0.]*13))
    if c and not hidden and onset > times[1] and np.any(
            (dist < -.067) & (symbol == c) & (prob>.78) & (delta>=span[0]+.082)):
        return
    tone = (cue == max(0,c-1)) & (bright>.79) & (present>.55) & around
    legend = (symbol == c) & (prob>.82)
    glyph = appearance[:,c] > .89
    if c == 0 and not br:
        legend |= (symbol == 1) & (prob>.82)
        glyph = appearance[:,:2].sum(1) > .89
    text = legend & around
    still = (local[:,letter]>.72) & around
    match = text & glyph
    d = int(speed.argmax())
    tag = (quality>.86) & (arrow!=0) & around
    if (not d or direction[d] < .84 or speed[d] < .9 or not np.any(tag & (arrow==d)) or
            np.any(tag & (arrow!=d)) or (d==1 and dt>.065) or (d==2 and dt<-.048)):
        d = 0
    known = 'NORMAL'
    if not c:
        if (max(vote[2:5])>.27 or max(effect[2:5])>.32 or
                np.any(close & (symbol>=2) & (symbol<=4) & (prob>.82)) or
                np.any(close & (cue==1) & (bright>.85) & (present>.67))):
            return
        if br and (vote[1]>.16 or effect[1]>.22 or np.any(tag) or letter != 0):
            return
        letters = (not hidden and np.any(text & close) and np.any(match) and
                   (np.any(still) or _n(times,match)>=2) and sum(vote[:1 if br else 2])>.65)
        colors = (_n(times,tone)>=2 and np.any(tone & close) and
                  (effect[0]>.83 or np.any(still & close)))
        if hidden:
            if (not colors or effect[0]<.93 or vote[5]<.8 or grade[0]<.975 or
                    (fast and ((not np.any(still & close) and _n(times,tone)<3) or np.max(phase[:,1]) < .72))):
                return
        elif not letters and not (colors and (np.any(text) or np.any(still & close) or
                 (not br and effect[0] > .975 and _n(times,tone) >= 3 and whole[letter]>.982))):
            return
        if br and not letters and (not hidden or effect[0]<.98 or whole[0]<.981):
            return
        track = match if letters else tone
    else:
        known = ('NORMAL','PERFECT','GREAT','GOOD','MISS')[c]
        if c == 4:
            if hidden or vote[c]<.94 or _n(times,match)<2 or not np.any(close & match):
                return
        elif hidden:
            if (not d or effect[c]<.83 or _n(times,tone)<2 or
                    not np.any(tone & close) or not np.any(tag & close)):
                return
        else:
            letters = (vote[c]>.78 and np.any(text & close) and np.any(match) and
                       (np.any(still) or _n(times,match)>=2))
            colors = (c in (2,3) and effect[c]>.94 and _n(times,tone)>=2 and
                      np.any(tone & close) and (np.any(text) or np.any(still & close)))
            agreed = (d and vote[c]>.93 and effect[c]>.87 and np.any(text & close)
                      and _n(times,tone)>=2 and np.any(still & close))
            if agreed:
                colors = True
            if not letters and not colors:
                return
            if not d and (c==1 or not (letters and colors and vote[c]>.92 and effect[c]>.93)):
                return
        track = match if np.any(match & close) else tone
    # A letter from the preceding hit may still be visible while its
    # successor is struck. A witness must be at or after this contact.
    track = track & (dist >= -.0001)
    if not np.any(track & close):
        current = (tone | (text & still)) & (dist >= -.0001)
        if np.any(close & current):
            track = current
    candidates = np.flatnonzero(track)
    if not len(candidates):
        return
    best = int(min(candidates,key=lambda k:abs(dist[k])))
    if abs(dist[best]) > .068:
        return
    if c and not track[start] and abs(dist[best]) > .022:
        if not (text[start] or tone[start] or still[start]):
            onset = times[best]
    result = dict(noteId=row['i'],source='motion',grade=known,frame=best+1,
                  onset=float(onset),track=[int(n)+1 for n in candidates],
                  score=round(float(min(whole[letter],grade[c])),5))
    if c in (1,2,3) and d:
        result['direction'] = 'FAST' if d==1 else 'LATE'
    return result


def occluded_feedback(row, span, choice, impact, motion):
    """Abstain on a fast repeated yellow cue with no identifiable new onset."""
    if (choice.get('source') != 'feedback' or choice.get('grade') != 'NORMAL'
            or min(-span[0],span[1]) > .215):
        return False
    grade, position, state, _ = impact
    whole, starts, phase, _, _ = motion
    near = np.abs(np.asarray(row['sample_times']) - choice['onset']) < .079
    if not np.any(near):
        return True
    supported = phase[near,1].max() >= .84 and starts[near,:2].max() > .79
    contact = (grade[0] > .93 and state[near,1].max() > .47 and position[near].sum() > .61)
    return not (supported or contact) or whole[2:6].max() >= .73


def observed_touch(row, stamps, span, trace, response, hidden, fps):
    """Only return an observed non-loss. A missing touch letter proves nothing."""
    if (row['kind'] != 'TOUCH' or fps < 18 or len(stamps) != 13 or
            min(-span[0], span[1]) < .18):
        return
    times = np.asarray(stamps)
    if np.unique(times).size < 8:
        return
    event, phase, still = response
    c = 0 if hidden else 1
    peak = event[:, c].max()
    if peak < .96 or event[:, 2].max() > .15 or event[:, 1-c].max() > .43:
        return
    indexes = np.flatnonzero((event[:, c] > .79) & (phase[:,1] > .42))
    if not len(indexes):
        return
    k = int(indexes[0])
    onset = times[k]
    if not 1 <= k <= 8 or not -.097 <= onset-row['q'] <= .145:
        return
    active = times[event[:,c] > .78]
    if (np.unique(active).size < 2 or active[-1]-active[0] > .135 or
            active[0] < onset-.054 or active[-1] > onset+.13):
        return
    before = (times < onset) & (times >= onset-.144)
    after = (times > onset) & (times <= onset+.205)
    near = (times >= onset-.009) & (times < onset+.139)
    if not before.any() or not after.any():
        return
    if (phase[before,0].max() < .71 or phase[near,1].max() < .73 or
            phase[after,2].max() < .69 or still[near,3].max() > .28):
        return
    letter = np.asarray(trace['letter'])
    strength = np.asarray(trace['confidence'])
    votes = trace['votes']
    if (max(votes[2:5]) > .17 or
            np.any((letter>=2) & (letter<=4) & (strength>.74) & (before | near))):
        return
    effect = (still[:,c+1] > .77) & near
    if hidden:
        if (votes[5] < .79 or still[before,0].max() < .8 or
                np.unique(times[effect]).size < 2 or not np.any(effect & (event[:,c]>.81))):
            return
        track = effect
    else:
        words = (letter==0) & (strength>.78) & near
        if (votes[0]<.86 or np.unique(times[words]).size<2 or
                not np.any(effect & words) or np.min(times[words])-onset>.073):
            return
        track = words
    ix = np.flatnonzero(track)
    best = int(ix[still[ix,c+1].argmax()])
    return dict(noteId=row['i'], source='bloom', grade='NORMAL', onset=float(onset),
                frame=best+1, track=[int(t)+1 for t in ix], score=round(float(peak),5))


def fresh_contact(row, times, span, trace, pulse, glyph, motion, contact, hidden, fps):
    """Find a new contact in a window containing zero, one or multiple hits.

    The contact model has no chart input. Use the chart only to associate a
    transition with this note. A lingering lamp or a clip label is insufficient.
    """
    if contact is None or motion is None or fps < 18 or len(times) != 13:
        return
    grade, position, state, direction = pulse
    whole, starts, phase, speed, local = motion
    event, stage, word, hue, arrow = contact
    br = row['kind'] == 'BREAK'
    letter = int(whole.argmax())
    c = max(0, letter-1)
    if (letter == 6 or (letter == 2 and not br) or (letter == 1 and br)
            or whole[letter] < .968 or grade[c] < .955):
        return
    t = np.asarray(times)
    dt = t - row['q']
    p = int(position.argmax())
    m = int(np.argmax(starts[:,letter]*phase[:,1]))
    rapid = min(-span[0], span[1]) < .175
    if min(-span[0], span[1]) < .068:
        return
    # Keep the grade distinction even when PERFECT doesn't cost achievement.
    # In particular do not treat the second yellow word of a trill as a new CP.
    a = 1 if letter == 1 else c
    event0 = event[:,a]
    window = ((dt >= max(-.132, span[0]+.017)) &
              (dt < min(.281 if c==4 else .174, span[1]-.007)))
    # Pool neighboring frames for the geometry models, but require the
    # pixel-only contact detector to see the start independently.
    diff = np.abs(t[:,None]-t[None,:])
    kernel = np.where(diff<=.008, 1., np.where(diff<=.051, .69, 0.))
    strength = event0*stage[:,1]
    pulse_support = kernel @ position
    moving = np.max(kernel * (phase[:,1]*starts[:,letter]), axis=1)
    support = (pulse_support > .29) & (moving > .23)
    valid = window & (event0>.86) & (strength>.51) & support
    if not np.any(valid):
        return
    weight = strength*(.32+pulse_support)*(.51+moving)*(.74+position)
    k = int(np.argmax(weight*valid))
    delta = dt[k]
    if ((rapid and (abs(t[p]-t[k]) > .052 or abs(t[m]-t[k])>.052)) or
            (c < 2 and abs(delta) > .133) or
            (c == 4 and delta < .077)):
        return
    rel = t - t[k]
    mask = window & (rel > -.041) & (rel < .109)
    proof = mask & (event0>.73) & ((stage[:,1]+stage[:,2])>.71)
    # Non-unique maxima and several copies of a single displayed frame
    # cannot provide the two new observations needed here.
    if _n(t,proof)<2 or (not np.any(proof & (rel>.010)) and
            not np.any(proof & (rel<-.010) & (stage[:,1]>.48))):
        return
    if (np.max(event0[proof])<.955 or np.max(stage[proof,1])<.77 or
            not np.any(proof & (starts[:,letter]>.68))):
        return
    if (np.any((event0>.88)&(stage[:,1]>.77)&(rel<-.072)&(rel>-.147))
            and span[0] < -.24):
        return
    if (k>1 and not np.any((rel>=-.116)&(rel<0)&((stage[:,0]>.38)|
            (phase[:,0]>.61)|(state[:,0]>.63)))):
        return
    if k>0 and event0[k-1]>.88 and stage[k-1,2]>.72 and rel[k-1]<-.01:
        return
    close = proof & (np.abs(rel) <= .055)
    visible = (np.asarray(trace['letter'])==a) & (np.asarray(trace['confidence'])>.76)
    seen = (word[:,a]>.82) & proof
    patch = (glyph[:,a]>.70) | visible
    typed = seen & (patch | (local[:,letter]>.69))
    color = max(0,c-1)
    ring = (hue[:,color]>.76) & proof
    lit = ((np.asarray(trace.get('effect_type',[3]*13))==color) &
           (np.asarray(trace.get('effect_active',[0.]*13))>.49) &
           (np.asarray(trace.get('effect_strength',[0.]*13))>.72))
    light = ring & lit
    d = int(speed.argmax())
    tags = np.asarray(trace.get('timing',[0]*13))
    certainty = np.asarray(trace.get('timing_strength',[0.]*13))
    arrows = proof & (tags!=0) & (certainty>.81)
    if (not d or direction[d]<.84 or speed[d]<.86 or
            not np.any(arrows & (tags==d)) or np.any(arrows & (tags!=d)) or
            not np.any((arrow[:,d]>.74)&proof) or
            (d==1 and delta>.079) or (d==2 and delta<-.048)):
        d = 0
    has_letter = np.any(typed & close) and np.any(typed & patch)
    has_light = np.any(light & close) and _n(t,ring)>=2
    match = proof & (word[:,a]>.92) & (local[:,letter]>.78)
    legible = np.any(match&close) and _n(t,match)>=2
    sustained = (np.any((lit|ring) & close) and _n(t,ring| (proof & lit))>=2 and
                 np.any(light) and np.any(proof & (local[:,letter]>.67)))
    # Two independent pixel channels may corroborate a fragment at contact:
    # the recognised symbol, and a localised effect on the physical button.
    sharp = ((event0>.973) & proof & (starts[:,letter]>.82))
    flash = sharp & ((lit & (hue[:,color]>.42)) | (hue[:,color]>.93))
    print_seen = (word[:,a]>.89) & ((local[:,letter]>.65) | patch)
    direct = (flash & print_seen)
    clear = (np.any(direct & close) and _n(t,direct)>=2)
    joint = (np.any(sharp & close & (stage[:,1]>.85)) and _n(t,sharp)>=2 and
             abs(t[p]-t[k])<=.043 and abs(t[m]-t[k])<=.043)
    if c == 4:
        # No cabinet colour is required for MISS. Require the actual word.
        if not has_letter or not np.any(seen & visible) or _n(t,seen)<2:
            return
        support = typed
    elif hidden:
        natural = joint and _n(t,flash)>=2 and np.any(flash & close)
        if not (sustained or natural) or (c and not d) or (not c and br):
            return
        if c and not np.any((lit | ring) & arrows):
            return
        if not c and (np.any(arrows) or whole[letter]<.985 or
                not (np.any((hue[:,4]>.56)&(rel>=-.123)&(rel<0)) or
                     trace.get('effect_votes',[0.])[0]>.95 or
                     (natural and np.any(light) and position[p]>.43))):
            return
        support = (lit & proof) | ring
    else:
        if not (has_letter or (joint and (clear or (legible and np.any(flash)))) or
                (legible and (sustained or has_light or d)) or
                (has_light and np.any(typed & close) and (not c or d))):
            return
        separate_word = legible and _n(t,typed & patch)>=2
        if c==1 and (not br or not (d or separate_word or (clear and joint and np.any(patch & direct)))):
            return
        if c in (2,3) and not (d or has_light or (clear and joint) or
                (_n(t,typed & patch)>=2 and _n(t,seen)>=2)):
            return
        if not c and ((br and (np.any(arrows) or not (legible or _n(t,typed & patch)>=2))) or
                np.any(close & (hue[:,1:3].max(axis=1)>.78))):
            return
        support = typed | light | direct
    # The evidence crop must come from the contact or a following frame.
    support = support & (rel >= 0)
    if not np.any(support & close):
        return
    best = int(np.flatnonzero(support & close)[0])
    if not support[k] and abs(t[best]-t[k])>.047:
        return
    # The tied models certify a time, not a finer grade for a gold effect.
    value = dict(noteId=row['i'], grade=('NORMAL','PERFECT','GREAT','GOOD','MISS')[c],
                 source='contact', frame=best+1, onset=times[k],
                 track=[int(j)+1 for j in np.flatnonzero(support)],
                 score=round(float(min(whole[letter],grade[c],event0[k])),5))
    if d and c in (1,2,3):
        value['direction'] = 'FAST' if d==1 else 'LATE'
    return value


def distinct_flash(row, times, span, trace, pulse, glyph, motion, contact, hidden, fps):
    """Handle short contacts and new letters on a lamp that is already lit."""
    if motion is None or contact is None or fps < 18 or len(times)!=13:
        return
    score, position, state, direction = pulse
    whole, starts, phase, speed, local = motion
    event, stage, word, hue, arrow = contact
    letter = int(whole.argmax())
    c = max(0, letter-1)
    br = row['kind']=='BREAK'
    if (letter==6 or (letter==2 and not br) or (letter==1 and br) or
            score[c] < .955 or whole[letter] < .968 or (hidden and br and c==0)):
        return
    t = np.asarray(times)
    dt = t-row['q']
    a = 1 if letter==1 else c
    color = max(0,c-1)
    p = int(np.argmax(position))
    onset = starts[:,letter]*phase[:,1]
    m = int(np.argmax(onset))
    if (abs(t[p]-t[m]) > .051 or position[p] < .24 or
            onset[m] < .31 or starts[m,letter]<.58):
        return
    optical = event[:,a]
    lead = optical * stage[:,1]
    zone = ((dt >= max(span[0]+.003,-.137)) &
            (dt <= min(span[1]-.003,.298 if c>1 else .202)))
    # Look for the rise closest to both independently predicted onset times.
    sync = zone & (np.abs(t-t[p])<.051) & (np.abs(t-t[m])<.051)
    edges = sync & (lead>.55) & (optical>.86) & (starts[:,letter]>.47)
    if not np.any(edges):
        return
    k = int(np.argmax((lead*(.24+position)*(.40+onset))*edges))
    rel = t-t[k]
    if ((c<2 and abs(dt[k])>.244) or (c==4 and dt[k]<.01) or
            (min(-span[0],span[1])<.118 and abs(t[m]-t[p])>.043) or
            (span[1]<.143 and np.any((rel<-.082) & (optical>.91) & (stage[:,1]>.75))
             and dt[k]>-.044 and span[0]<-.248)):
        return
    # A clipped frame cannot substitute for a second, distinct observation.
    near = (rel>-.041)&(rel<.092)&zone
    active = near & (optical>.83) & ((stage[:,1]+stage[:,2])>.66)
    pure = near & (starts[:,letter]>.77) & (phase[:,1:3].sum(1)>.74)
    if not (np.any(active & (optical>.951)) and _n(t,active | pure)>=2):
        return
    if k>=3 and not np.any((phase[:k,0]>.55)|(stage[:k,0]>.46)|(state[:k,0]>.72)) and not (stage[k,1]>.90 and onset[k]>.61):
        return
    # Direction is a separate decision. Never label it from the time offset.
    d = int(speed.argmax())
    tags = np.asarray(trace.get('timing',[0]*13))
    tags_ok = np.asarray(trace.get('timing_strength',[0.]*13))>.83
    arrows = near & tags_ok & (tags!=0)
    if (not d or speed[d]<.86 or direction[d]<.85 or
            not np.any(arrows & (tags==d)) or np.any(arrows & (tags!=d)) or
            not np.any(active & (arrow[:,d]>.75)) or
            (d==1 and dt[k]>.069) or (d==2 and dt[k]<-.052)):
        d = 0
    named = np.asarray(trace['letter'])
    power = np.asarray(trace['confidence'])
    clear = (named==a) & (power>.76)
    character = (word[:,a]>.78)
    print_match = (clear | (glyph[:,a]>.75) | (local[:,letter]>.72))
    visible = (clear | (glyph[:,a]>.81)) & near
    written = active & character & print_match
    lit = (hue[:,color]>.75)
    segment = ((np.asarray(trace.get('effect_type',[3]*13))==color) &
               (np.asarray(trace.get('effect_strength',[0.]*13))>.78) &
               (np.asarray(trace.get('effect_active',[0.]*13))>.46))
    bright = active & lit
    paired = active & lit & character
    decisive = (position[p]>.41 and onset[m]>.67 and lead[k]>.835 and
                abs(t[p]-t[k])<.044 and abs(t[m]-t[k])<.044)
    pointing = int(speed.argmax())
    timing = ((pointing>0) and speed[pointing]>.934 and direction[pointing]>.905
              and _n(t,active&(arrow[:,pointing]>.84))>=2)
    support = (active|pure) & near
    anchor = (position[p]>.365 and onset[m]>.589 and lead[k]>.786 and
              starts[k,letter]>.74 and abs(t[p]-t[k])<.037 and abs(t[m]-t[k])<.037)
    marked = (near & ((character & print_match) | (segment & lit) |
              ((character|print_match) & (segment|lit)) | visible))
    certain = (anchor and np.any(marked & (np.abs(rel)<.041)) and
               _n(t,marked & (support|character|lit))>=2)
    if (c in (1,2,3) and speed.argmax() and direction.argmax() and
            speed.argmax()!=direction.argmax() and not np.any(visible)):
        return
    if c==4:
        if (_n(t,character&near)<2 or not (np.any(visible) or
                (decisive and _n(t,character&support)>=2 and np.any(written)))):
            return
        track = (character&near) | visible
    elif hidden:
        colored = near & (lit|segment)
        if c:
            if (not (d or timing) or not anchor or _n(t,colored)<2 or
                    not np.any(support & lit)):
                return
        elif (_n(t,bright)<2 or not np.any(bright & segment) or
              np.any(arrows) or timing or not np.any(near&segment)):
            return
        track = colored & (active|pure|lit)
    else:
        joint = (_n(t,paired)>=2 and (np.any(written) or decisive))
        words = (_n(t,written)>=2 and (np.any(bright|visible) or d or timing or decisive))
        paired_flash = (decisive and _n(t,bright)>=2 and
                        (np.any(active & (character|print_match|segment)) or timing))
        delayed = (decisive and np.any(visible) and _n(t,near&character)>=2)
        if not (joint or words or paired_flash or delayed or certain):
            return
        if br and c<2 and not (d or timing or (_n(t,near&character)>=2 and
                (np.any(visible & (character|print_match)) or decisive and np.any(written)))):
            return
        if c==0 and (np.any(active & (hue[:,1:3].max(axis=1)>.78)) or
                (br and (np.any(arrows) or timing))):
            return
        track = paired | written | (bright & (print_match|segment)) | visible
        if certain:
            track |= marked
        if paired_flash and not np.any(track):track = bright
    ids = np.flatnonzero(track & (rel>=0))
    if not len(ids) or rel[ids[0]]>.045:
        return
    vote = dict(noteId=row['i'], grade=('NORMAL','PERFECT','GREAT','GOOD','MISS')[c],
                source='contact', onset=times[k], frame=int(ids[0])+1,
                score=round(float(min(score[c],whole[letter],optical[k])),5),
                track=[int(z)+1 for z in ids])
    if d and c in (1,2,3):
        vote['direction'] = 'FAST' if d==1 else 'LATE'
    return vote


def reflected_light(t, onset, pixels, hue, c):
    """Look for the same colour in neighbouring camera cells after occlusion."""
    if c not in (2,3) or pixels is None or not np.any(t < t[onset]-.011):
        return
    # Split each lamp into wide sectors. Exclude the innermost screen edge.
    cells=pixels[:,1:13].astype(np.float32).reshape(len(t),3,4,10,8,3).mean(axis=(2,4))
    r,g,b=cells.transpose(3,0,1,2)
    contrast=np.minimum(r-g,b-g) if c==2 else np.minimum(g-r,g-b)
    rel=t-t[onset]
    before=(rel>=-.108)&(rel<-.011)
    if not np.any(before):
        return
    intensity=(r+g+b)/3.
    increase=(contrast-contrast[before].max(0))
    lifted=(intensity-intensity[before].min(0))
    seen=(intensity>=99.) & (increase>5.) & (contrast>4.) & (lifted>19.)
    # A coloured stripe has nonzero area. Isolated tinted pixels do not count.
    adjacent=((seen[:,:,:-1]&seen[:,:,1:]).any((1,2)) |
              (seen[:,:-1]&seen[:,1:]).any((1,2)))
    keep=adjacent & (rel>=-.003)&(rel<.29)
    if (_n(t,keep)<3 or not np.any(keep&(rel<.187)) or
            not np.any(keep & (hue[:,c-1]>.41))):
        return
    return keep


def rim_contact(row, times, span, trace, pulse, glyph, motion, contact, rim, pixels, hidden, fps):
    """Associate one independently illuminated sector with one chart contact."""
    if rim is None or motion is None or contact is None or fps<18 or len(times)!=13:
        return
    grade, position, state, direction=pulse
    whole, starts, phase, speed, local=motion
    event, stage, word, edge, arrow=contact
    light, change, hue=rim
    effect=np.asarray(trace.get('effect_votes',[0.]*6))
    tone=np.asarray(trace.get('effect_type',[3]*13))
    brightness=np.asarray(trace.get('effect_strength',[0.]*13))
    shown=np.asarray(trace.get('effect_active',[0.]*13))
    letters=np.asarray(trace['letter'])
    confidence=np.asarray(trace['confidence'])
    t=np.asarray(times)
    dt=t-row['q']
    early,late=span
    br=row['kind']=='BREAK'
    # The two classifiers below see the face and the bezel. The lamp model
    # sees only the outer ring. It can distinguish yellow, pink and green.
    letter=int(whole.argmax())
    c=max(0,letter-1)
    p=int(position.argmax())
    rel=t-t[p]
    channel=max(0,c-1)
    common=(((letter!=2 or br) and (letter!=1 or not br)) and
            c<=3 and whole[letter]>.967 and grade[c]>.955)
    wide=min(-early,late)>.32
    rapid=min(-early,late)<.171
    zone=(dt>=max(-.14,early+.011)) & (dt<=min(late-.008,.25))
    # Read the physical colour separately where text vanishes into the hand.
    # Two independent moving observations on the same button are required.
    e=int(effect.argmax())
    if e in (2,3) and effect[e]>.922 and min(-early,late)>.163:
        color=e-1
        lit=(tone==color)&(brightness>.78)&(shown>.48)
        printed=(letters==e)&(confidence>.78)
        proof=lit & ((hue[:,color]>.664)|printed) & (light[:,color]>.78) & zone
        front=proof & (change[:,1]>.66) & (light[:,color]>.94)
        if np.any(front) and _n(t,proof)>=2:
            k=int(np.flatnonzero(front)[0])
            nearby=np.abs(t-t[k])<.112
            visible=(letters==e) & (confidence>.79) & nearby
            fresh=(np.any((t<t[k])&(t>=t[k]-.105)&(change[:,0]>.59)) or
                   (k<=1 and light[k,color]>.98 and change[k,1]>.88))
            good=(np.any(visible) or (wide and _n(t,lit&nearby)>=3 and fresh and
                  not np.any(nearby & (letters!=5)&(letters!=e)&(confidence>.9))))
            if good and _n(t,proof&nearby)>=2 and -.115<=dt[k]<.205:
                if (k and .01<t[k]-t[k-1]<.043 and proof[k-1] and
                        light[k-1,color]>.725 and hue[k-1,color]>.91 and
                        np.any(visible) and not np.any(nearby & (letters!=5)&(letters!=e)&(confidence>.9))):
                    k-=1
                if np.any(proof & (t<t[k]-.066)) or np.any(proof & (t>t[k]+.161)):
                    return
                return dict(noteId=row['i'],grade='GREAT' if e==2 else 'GOOD',
                            source='rim',frame=k+1,onset=times[k],
                            track=[int(j)+1 for j in np.flatnonzero(proof&nearby&(t>=t[k]))],
                            score=round(float(min(effect[e],light[k,color])),5))
    if not common or not zone[p] or (br and c==0 and hidden) or min(-early,late)<.068:
        return
    onset=phase[:,1]*starts[:,letter]
    m=int(onset.argmax())
    if (abs(t[m]-t[p])>.052 or position[p]<.27 or onset[m]<.42 or
            starts[m,letter]<.69 or (rapid and abs(t[m]-t[p])>.037)):
        return
    near=zone&(rel>=-.045)&(rel<.105)
    lamp=light[:,channel]
    fresh=near&(lamp>.84)&(change[:,1]>.64)
    visible=(tone==channel)&(brightness>.75)&(shown>.41)
    color=(hue[:,channel]>.78)
    lit=near&color
    # Corroborate a partly exposed lamp even if the onset itself is covered.
    if (c in (2,3) and wide and p==m and position[p]>.69 and onset[m]>.86 and
            abs(dt[p])<.105 and grade[c]>.989 and whole[letter]>.985 and
            np.any(lit & (np.abs(rel)<.045)) and
            _n(t,near&(starts[:,letter]>.88))>=2 and
            not np.any(near & (letters<5) & (letters!=c) & (confidence>.72))):
        reflected=reflected_light(t,p,pixels,hue,c)
        if reflected is not None:
            proof=(lit|reflected)&(rel>=0)
            k=int(np.flatnonzero(proof)[0])
            if rel[k]<.045:
                return dict(noteId=row['i'],grade='GREAT' if c==2 else 'GOOD',
                            source='rim',frame=k+1,onset=times[p],
                            track=[int(j)+1 for j in np.flatnonzero(proof)],
                            score=round(float(min(grade[c],whole[letter],hue[k,channel])),5))
    front=fresh & (np.abs(rel)<.052) & (np.abs(t-t[m])<.056)
    if (not np.any(front) or (late<.147 and early<-.29 and c>1 and
            np.any((rel<-.056)&(lamp>.89)&(hue[:,channel]>.86)))):
        return
    k=int(np.argmax((lamp*change[:,1])*front))
    joint=(lamp>.78)&near
    confirmed=(lit|visible)&joint
    a=1 if letter==1 else c
    patch=(letters==a)&(confidence>.74)
    evidence=(event[:,a]>.71)&((stage[:,1]+stage[:,2])>.74)
    words=(word[:,a]>.74) | (glyph[:,a]>.73) | patch
    arrows=np.asarray(trace.get('timing',[0]*13))
    strength=np.asarray(trace.get('timing_strength',[0.]*13))
    timing=near&(strength>.815)&(arrows!=0)
    d=int(speed.argmax())
    if (not d or speed[d]<.875 or direction[d]<.85 or not np.any(timing&(arrows==d))
            or np.any(timing&(arrows!=d)) or (d==1 and dt[p]>.071) or (d==2 and dt[p]<-.048)):
        d=0
    very_clear = (position[p]>.456 and onset[m]>.64 and abs(t[m]-t[p])<=.04 and
                  lamp[k]>.937 and change[k,1]>.768)
    two_frames = _n(t,lit | (visible&near))>=2 and _n(t,joint)>=2
    struck = near & (starts[:,letter]>.71)&(phase[:,1:3].sum(1)>.73)
    strong_hit = (_n(t,struck)>=2 and very_clear and np.any(confirmed | (struck & words))
                  and _n(t,(lit | (visible&near) | (words&struck) | (evidence&near)))>=2)
    if not (two_frames or strong_hit):
        return
    if c==0:
        if br and (np.any(timing) or speed[0]<.90 or direction[0]<.87 or
                not np.any(near&patch) or _n(t,words&near)<2):
            return
        if (np.any(near & (letters>=2)&(letters<=4)&(confidence>.72)) or
                np.any(near & (tone>=1)&(tone<=2)&(brightness>.83)&(shown>.61)) or
                np.any(near & (hue[:,1:3].max(1)>.82)) or effect[2:5].max()>.264):
            return
        alternate=((event[:,0]+event[:,1])>.76)&(stage[:,1]>.58)
        if not (np.any(near&alternate) or (not rapid and
                np.any(near&visible) and _n(t,near&(words|visible))>=2) or
                (very_clear and _n(t,confirmed)>=2 and np.any(near & (words | visible)))):
            return
        if rapid and not (np.any(near&alternate) and (np.any(confirmed&(words|visible)) or strong_hit)):
            return
    elif c==1:
        support=(near & (evidence|words) & (edge[:,0]>.61))
        if (not br or not (d or np.any(support&patch) or
                _n(t,near&(arrow[:,1:].max(1)>.81)&evidence)>=2)):
            return
    else:
        if not (np.any(confirmed&(evidence|words|visible)) or (d and _n(t,confirmed)>=2)):
            return
    sel=near & (rel>=0) & ((joint&(color|visible|words)) | (lit&evidence))
    if _n(t,sel)<1:
        return
    z=int(np.flatnonzero(sel)[0])
    if rel[z]>.051:
        return
    result=dict(noteId=row['i'],grade=('NORMAL','PERFECT','GREAT','GOOD')[c],
                source='rim',frame=z+1,onset=times[p],
                track=[int(j)+1 for j in np.flatnonzero(sel)],
                score=round(float(min(grade[c],whole[letter],lamp[k])),5))
    if d and c:
        result['direction']='FAST' if d==1 else 'LATE'
    return result


def touch_transition(row, stamps, span, trace, response, hidden, fps):
    """Corroborate a short TOUCH using the effect at both possible positions."""
    if (row['kind']!='TOUCH' or fps<18 or len(stamps)!=13 or
            min(-span[0],span[1])<.215 or trace.get('touch_conflict')):
        return
    event, phase, still = response
    t=np.asarray(stamps)
    if np.unique(t).size<8:
        return
    grade=np.asarray(trace['votes'])
    letter=np.asarray(trace['letter'])
    strength=np.asarray(trace['confidence'])
    c=0 if hidden else 1
    column=event[:,c]
    active=(column>.84)&(phase[:,1]>.63)
    # White pips close at the centre, a flower or text opens and then fades.
    if (np.max(column)<.979 or event[:,2].max()>.159 or np.max(event[:,1-c])>.57
            or grade[2:5].max()>(.74 if hidden else .19) or _n(t,active)<1):
        return
    k=int(np.flatnonzero(active)[0])
    dt=t[k]-row['q']
    if not 1<=k<=10 or not -.089<dt<.253:
        return
    rel=t-t[k]
    near=(rel>=-.004)&(rel<.112)
    before=(rel>=-.146)&(rel<-.01)
    after=(rel>.017)&(rel<.174)
    if (not np.any(before&(phase[:,0]>.65)) or not np.any(after&(phase[:,2]>.64))
            or np.any((column>.90)&((rel<-.061)|(rel>.143)))
            or np.any(near&(still[:,3]>.55)) or _n(t,near&(column>.82))<2):
        return
    if np.any((letter>=2)&(letter<=4)&(strength>.77)&near):
        return
    rising=near&(column>.85)
    flower=near&(still[:,c+1]>.75)
    centered=before&(still[:,0]>.64)
    if hidden:
        if grade[2:5].max()>.18 and not (
                _n(t,rising & (still[:,1]>.88))>=2 and column[k]>.955 and
                not np.any(near & (letter>=2)&(letter<5)&(strength>.56))):
            return
        if (not -.074<dt<.123 or not np.any(flower&rising) or
                (_n(t,flower)<2 and not (np.any(centered) and _n(t,rising & (still[:,1]>.55))>=2)) or not (np.any(centered) or
                (phase[k,1]>.925 and column[k]>.988 and _n(t,rising&flower)>=2))):
            return
        track=flower
    else:
        words=(letter==0)&(strength>.76)&near
        chosen=(grade[0]>.926 and np.any(words) and np.any(flower&rising))
        pulse=(np.any(centered) and _n(t,flower)>=2 and _n(t,flower&rising)>=2 and
               column[k]>.962 and np.any(near&(phase[:,1]>.94)))
        strong=(grade[0]>.94 and np.any(near&(phase[:,1]>.90)) and
                _n(t,rising)>=2 and _n(t,near & (still[:,2]>.52))>=2 and
                np.any(flower) and np.any(rising&(still[:,2]>.43)))
        if not (chosen or pulse or strong):
            return
        track=flower|words
        if strong:
            track|=rising&(still[:,2]>.55)
    ids=np.flatnonzero(track)
    if rel[ids[0]]>.064:
        return
    z=int(ids[still[ids,c+1].argmax()])
    return dict(noteId=row['i'], grade='NORMAL', source='bloom', frame=z+1,
                onset=stamps[k], track=[int(n)+1 for n in ids],
                score=round(float(np.max(column)),5))


def touch_loss(row, stamps, span, trace, response, hidden, fps):
    """A late TOUCH word needs both a loss effect and the actual grade."""
    if (row['kind']!='TOUCH' or fps<18 or min(-span[0],span[1])<.34
            or trace.get('touch_conflict') or len(stamps)!=13):
        return
    event, phase, still=response
    votes=trace['votes']
    grade=int(np.argmax(votes))
    if (grade not in (2,3,4) or votes[grade]<.963 or event[:,2].max()<.96 or
            event[:,:2].max()>.31):
        return
    t=np.asarray(stamps)
    letter=np.asarray(trace['letter'])
    power=np.asarray(trace['confidence'])
    onset=(letter==grade)&(power>.89)&(event[:,2]>.79)&(still[:,3]>.81)
    if _n(t,onset)<2:
        later = trace.get('late_touch', {}).get('confirmed', [])
        if (grade!=4 or not onset[-1] or t[-1] not in later or
                not any(.01 < stamp-t[-1] <= .125 for stamp in later)):
            return
    ids=np.flatnonzero(onset)
    k=int(ids[0])
    if (not .102<t[k]-row['q']<.329 or t[ids[-1]]-t[k]>.188 or
            np.any((letter!=grade)&(letter!=5)&(power>.78)&(t>t[k]-.064))):
        return
    z=int(ids[np.argmax(power[ids])])
    return dict(noteId=row['i'],grade=('GREAT','GOOD','MISS')[grade-2],
                source='bloom',onset=stamps[k],frame=z+1,
                score=round(float(min(votes[grade],power[z])),5),
                track=[int(n)+1 for n in ids])


def contact_time(row, value, span, pulse, motion, contact, rim):
    """Reconcile the start of a confirmed grade with a visible contact.

    The box identifies the grade. It may become legible several frames after
    contact, or a lamp may already be on for the previous note. Preserve the
    witness frame and box, and only move the emitted pulse to a source PTS.
    """
    import detector
    if (not pulse or not motion or not contact or 'onset' not in value or
            value.get('split_from') or value.get('linked_previous') or
            value.get('source') not in ('sequence','feedback','impact') or
            min(-span[0],span[1]) < .135 or row.get('rivals')):
        return
    name = value['grade']
    if name not in ('NORMAL','CRITICAL_PERFECT','PERFECT','GREAT','GOOD'):
        return
    regular = name == 'NORMAL' or (name == 'PERFECT' and row['kind'] != 'BREAK')
    c = 0 if regular else detector.CLASSES.index(name)
    grade, position, _, _ = pulse
    whole, starts, phase, _, _ = motion
    event, stage, word, _, timing = contact
    a = int(whole.argmax())
    printed = 1 if a==1 else c
    if (a==6 or max(0,a-1)!=c or whole[a]<.92 or grade[c]<.853 or
            (a==1 and row['kind']=='BREAK') or
            (name!='NORMAL' and detector.CLASSES[printed]!=name)):
        return
    t = np.asarray(row['sample_times'])
    if len(t)!=13:
        return
    m = starts[:,a]*phase[:,1]
    h = event[:,printed]*stage[:,1]
    p = int(position.argmax())
    k = p
    # FAST GOOD can already be visible at the first sampled frame.
    if (c==3 and p<=1 and position[0]>.36 and h[0]>.77 and
            word[0,c]>.85 and timing[0,1]>.91 and span[0]<-.26):
        k = 0
    delta = t[k]-row['q']
    shift = value['onset']-t[k]
    if (not (.051<abs(shift)<.176 or (k==0 and c==3 and .026<shift<.18)) or
            (c and shift<0) or not -.13<delta<.172 or
            delta < span[0]+.073 or delta > span[1]-.067):
        return
    if position[p]<.399 or (k!=0 and grade[c]<.96):
        return
    near = np.abs(t-t[k])<.044
    strike = (h>.55) & (event[:,printed]>.80)
    moving = (m>.46) & (starts[:,a]>.72)
    lamp = np.zeros(13,dtype=bool)
    if rim is not None:
        lamp = (rim[0][:,max(0,c-1)]>.81) & (rim[1][:,1]>.72)
    direct = (word[:,printed]>.83) & strike
    if c:
        if (not strike[k] or not (direct[k] or lamp[k]) or
                not (np.any(moving & near) or (lamp[k] and direct[k] and k==0))):
            return
        d = int(timing[k].argmax())
        if (not d or timing[k,d]<.916 or
                (value.get('direction') and value['direction']!=('FAST' if d==1 else 'LATE'))):
            return
        if (d==1 and delta>.05) or (d==2 and delta<-.04):
            return
    else:
        if not moving[k] or not strike[k] or not (direct[k] or lamp[k]):
            return
        if event[k,printed]<.96 or stage[k,1]<.91:
            return
        if shift<0:
            # A later response must not replace an already legible word.
            if value['source']=='sequence' or not lamp[k] or not direct[k]:
                return
            if delta > span[1]*.55 or not np.any((t<t[k]-.008)&(stage[:,0]>.76)):
                return
            if position[k]<.64:
                return
    return k


def real_edge(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Check the fresh phase of a printed word or a newly lit button.

    Between two rapid notes the stable part of the grade may last just
    one frame. Look at the limb motion and the physical rim independently,
    and bound the evidence by the two neighbouring contacts.
    """
    if (not pulse or not motion or not contact or not rim or
            min(-span[0],span[1]) < .068):
        return
    trace = row['sequence_trace']
    times = row['sample_times']
    if len(times)!=13 or len(set(times))<7:
        return
    grade, pos, state, speed = pulse
    whole, starts, phase, arrow, local = motion
    e, stage, word, glow, timing = contact
    edge, lamp, hue = rim
    br = row['kind']=='BREAK'
    a = int(whole.argmax())
    c = max(0,a-1)
    if a==6 or (br and a==1) or (not br and a==2):
        return
    if grade[c]<.933 or whole[a]<.938:
        return
    t = np.asarray(times)
    p = int(pos.argmax())
    lead = starts[:,a]*phase[:,1]
    m = int(lead.argmax())
    mass = pos[t==t[p]].sum()
    if mass<.34 or lead[m]<.29 or abs(t[m]-t[p])>.054:
        return
    k = p
    on = t[k]
    rel = t-on
    delta = on-row['q']
    if not ((.1<delta<.286) if c==4 else (-.117<delta<.214)):
        return
    pre = before.get('onset')
    post = after.get('onset')
    if ((pre is not None and on-pre<.043) or (post is not None and post-on<.043) or
            delta<span[0]+.02 or delta>span[1]+.01):
        return
    if (pre is None and delta < .54*span[0]+.005) or (post is None and delta > .54*span[1]):
        return
    if on in before.get('used',()) or on in after.get('used',()):
        return
    resolved = ('NORMAL','PERFECT','GREAT','GOOD','MISS')[c]
    if c:
        if post is not None and post-on<.111 and after['grade']==resolved:
            return
        if pre is not None and on-pre<.111 and before['grade']==resolved:
            return
        if post is None and span[1]<.205 and delta>.02 and c!=4 and timing[p,1]>.65:
            return
    prior = (rel<-.004)&(rel>-.137)
    near = (rel>=-.002)&(rel<=.113)
    if post is not None:
        near &= t<post-.005
    elif span[1]<.32:
        near &= t<row['q']+span[1]-.01
    close = near & (rel<=.055)
    clean = (state[:,0]>.60)|(phase[:,0]>.72)|(stage[:,0]>.75)
    if k<1 or not np.any(prior&clean):
        return
    # Keep letter, event class and lamp colour distinct. A yellow edge
    # cannot by itself distinguish CRITICAL PERFECT from PERFECT.
    b = 1 if a==1 else c
    color = max(0,c-1)
    symbol = np.asarray(trace['letter'])
    prob = np.asarray(trace['confidence'])
    visible = (symbol==b)&(prob>.836)
    typed = (word[:,b]>.867)
    ink = (local[:,a]>.81)
    start = (starts[:,a]>.79)&(phase[:,1]>.56)
    active = (e[:,b]>.82)&(stage[:,1]>.51)
    lit = (hue[:,color]>.86)
    event = (edge[:,color]>.82)&(lamp[:,1]>.56)
    direct = (typed|visible)&(ink|active|start)
    colored = lit & (event|(glow[:,color]>.84))
    printed = active & (visible|typed|ink)
    hit = np.any(close & active)
    on_lamp = np.any(close & event)
    seen = np.any(close & direct)
    luminous = np.any(close & colored)
    known = np.asarray(trace.get('timing',[0]*13))
    power = np.asarray(trace.get('timing_strength',[0.]*13))
    indicated = (known>0)&(power>.80)
    around = (abs(rel)<.054)
    if not np.any(start&around) and not (np.any(active&close) and lead[m]>.645):
        return
    panel = ((np.asarray(trace.get('effect_type',[3]*13))==color) &
             (np.asarray(trace.get('effect_active',[0.]*13))>.50) &
             (np.asarray(trace.get('effect_strength',[0.]*13))>.82))
    support = near & (start|active|event|direct|colored|panel|visible)
    if len(np.unique(t[support]))<2:
        return
    channel = (hit and seen) or (hit and luminous) or (seen and on_lamp and luminous)
    anchors = active & (e[:,b]>.932) & (stage[:,1]>.76) & close
    flowing = np.any(close & start & (starts[:,a]>.90))
    if (not channel and np.any(anchors) and flowing and grade[c]>.978 and whole[a]>.967 and
            np.any(near & typed) and np.any(near & (visible | lit | panel))):
        channel = True
        seen = True
    if not channel:
        return
    if c==0:
        if ((not hidden and not seen and not (luminous and hit)) or
                np.any(close&(symbol>=2)&(symbol<5)&(prob>.71))):
            return
        if br and (np.any(indicated&(rel>=-.038)&(rel<.146)) or
                   np.any((timing[:,1:].max(axis=1)>.78)&near)):
            return
        if hidden and not (on_lamp or np.any(near&(glow[:,0]>.88))):
            return
    elif c==4:
        if not (np.any(close & visible & typed) and np.any(active & near)):
            return
    elif hidden:
        if not (luminous and (on_lamp or hit) and np.any(near & indicated)):
            return
    else:
        if not (seen and (hit or on_lamp)) or not np.any(near & (visible | typed)):
            return
    grade_name = ('NORMAL','PERFECT','GREAT','GOOD','MISS')[c]
    indices = np.flatnonzero(support)
    value = dict(noteId=row['i'], grade=grade_name, source='contact',frame=int(indices[0])+1,
                 onset=times[k], track=[int(n)+1 for n in indices],
                 score=round(float(min(whole[a],grade[c])),5))
    d = int(speed.argmax())
    if (c in (1,2,3) and d and speed[d]>.87 and arrow[d]>.94 and
            np.any(near & indicated & (known==d)& (timing[:,d]>.87)) and
            not np.any(near & indicated & (known!=d)) and
            ((d==1 and delta<.065) or (d==2 and delta>-.04))):
        value['direction']='FAST' if d==1 else 'LATE'
    return value

def golden_hit(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Find a new normal strike without assuming the exact perfect tier."""
    if (hidden or not pulse or not motion or not contact or not rim or
            min(-span[0],span[1])<.072):
        return
    trace = row['sequence_trace']
    br = row['kind']=='BREAK'
    size = 1 if br else 2
    first, pos, phase, speed = pulse
    grade, local, step, arrow, still = motion
    strike, stage, word, tint, timing = contact
    event, rise, color = rim
    t = np.asarray(row['sample_times'])
    if (len(t)!=13 or len(np.unique(t))<7 or
            first[0]<.924 or grade[:size].sum()<.932 or
            trace.get('effect_votes',[0.])[0]<.931):
        return
    k = int(pos.argmax())
    w = np.abs(t-t[k])<.054
    if pos[w].sum()<.51:
        return
    act = local[:,:size].sum(axis=1)
    glyph = word[:,:size].sum(axis=1)
    led = color[:,0]
    hit = strike[:,:size].sum(axis=1)
    plain = (np.asarray(trace['letter'])<size)&(np.asarray(trace['confidence'])>.78)
    near = (act>.75)&(step[:,1]>.46)
    hand = (hit>.81)&(stage[:,1]>.48)
    bezel = (event[:,0]>.82)&(rise[:,1]>.51)
    light = np.asarray(trace.get('effect_type',[3]*13))==0
    face = plain|(glyph>.822)
    cue = ((led>.79)|(tint[:,0]>.85)) & (light|bezel)
    n = (t >= t[k]-.005)&(t<t[k]+.102)
    onset = t[k]
    dt = onset-row['q']
    if dt<-.118 or dt>.229 or dt<span[0]+.018 or dt>span[1]+.021:
        return
    q = before.get('onset')
    b = after.get('onset')
    if q is not None and onset-q<.04 or b is not None and b-onset<.04:
        return
    if q is None and dt < span[0]*.51+.003:
        return
    if b is None and dt > span[1]*.54:
        return
    if b is not None:
        n &= (t < b-.006)
    if q is not None:
        w &= (t > q+.009)
    if k==0 or not np.any(n & w & (face|cue)):
        return
    conflict = ((np.asarray(trace['letter'])>=size)&(np.asarray(trace['letter'])<5)&
                (np.asarray(trace['confidence'])>.82))
    if np.any(conflict & w & n):
        return
    strong = sum(trace['votes'][:size])>.92
    if br:
        if (not strong or not np.any(plain & n) or not np.any(n & (glyph>.86))
                or np.any(n&(timing[:,1:].max(1)>.72))):
            return
    elif not strong and not (np.any(n & face & cue) and np.any(w & (near|hand))):
        return
    if not np.any(w & near) and not np.any(w & hand):
        return
    if not np.any(n & cue) or not np.any(n & face):
        return
    if not np.any((t<onset-.003)&(t>onset-.15)&((phase[:,0]>.5)|
                   (step[:,0]>.5)|(stage[:,0]>.5))):
        return
    valid = n & (cue|face) & ((act>.7)|(hit>.8)|(glyph>.86)|plain)
    if np.unique(t[valid]).size<2:
        return
    if (not np.any(n&hand) and not np.any(n&bezel) and
            not (strong and np.any(w&near) and np.any(n & plain))):
        return
    if not np.any(valid & w):
        return
    used = set(before.get('used',())) | set(after.get('used',()))
    stamps = sorted(set(t[valid])-used)
    if not stamps or stamps[0]-onset>.058:
        return
    ids = [int(np.flatnonzero(valid&(t==stamp))[0])+1 for stamp in stamps]
    return dict(noteId=row['i'],source='contact',grade='NORMAL',frame=ids[0],
                onset=row['sample_times'][k],track=ids,score=round(float(min(
                    first[0],grade[:size].sum(),trace['effect_votes'][0])),5))

def moving_edge(*args):
    return (real_edge(*args) or golden_hit(*args) or aligned_hit(*args)
            or corroborated_loss(*args) or strike_vote(*args)
            or shared_contact(*args) or timed_break(*args)
            or verified_drop(*args) or tracked_normal(*args))


def _petals(p):
    try:
        import cv2
    except ImportError:
        return (0, 0, 0, 0, 0)
    rgb = p[26:64,21:59].astype(np.int32)
    red,green,blue = rgb.transpose(2,0,1)
    bright = ((red>=88)&(green>=80)&(green*10 >= red*7)&(red*10 >= green*9)&
              (green-blue>=54)&(red-blue>=54)&(blue*2<red+4))
    _,_,stats,centres = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    peaks = centres[1:]+[21.,26.]
    areas = stats[1:,-1]
    if not len(areas):
        return (0,0,0,0,0)
    yy,xx = np.indices(bright.shape)
    radius = np.hypot(xx+21-39.5,yy+26-44.5)
    disk = (radius<7.65)&bright
    inner = int(np.count_nonzero(disk))
    ring = int(np.count_nonzero((radius>=7.65)&(radius<14)&bright))
    x,y = peaks.T
    dist = np.hypot(x-39.5,y-44.5)
    dots = (dist>5.3)&(dist<14.5)&(areas>=2)&(areas<=23)
    sectors = (np.arctan2(y[dots]-44.5,x[dots]-39.5)+np.pi)*4/np.pi
    segments = np.unique(sectors.astype(int)%8)
    gold = int(np.count_nonzero(disk&(red>green+5)))
    tinted = int(np.count_nonzero(((blue>red+43)&(green>red+31)&(blue>107)&(blue>green))&(radius<11)))
    return len(segments),inner,ring,gold,tinted


def flower_time(stamps, chart, outer):
    t = np.asarray(stamps)
    if (len(t)!=13 or np.unique(t).size<8 or len(outer)!=13):
        return
    # The outward view places a TOUCH near (40,45) for all five rings.
    # A completed TOUCH expands into discrete golden stars. Reject a
    # yellow sleeve, a solid line, and a bloom already in progress.
    dots,inside,outer,warm,blue = np.asarray([_petals(a) for a in outer]).T
    ring = (dots>=3)&(outer>=11)&(outer<114)&(inside<64)
    full = (dots>=4)&(outer>=19)&(outer<114)&(inside<60)
    mid = (inside>=20)&(inside<140)&(warm>=4)&(outer>=15)
    candidates = []
    for k in np.flatnonzero(full):
        if k<2 or k>=10 or not -.075<t[k]-chart<.14:
            continue
        pre=(t<t[k]-.007)&(t>=t[k]-.112)
        after=(t>=t[k])&(t<t[k]+.147)
        if (not np.any(pre&(dots<=1)) or np.any(pre&full) or
                len(np.unique(t[after&ring]))<2):
            continue
        proof = np.flatnonzero(after&ring)
        a = int(k)
        if (mid[k-1] and inside[k-1]>inside[k] or ring[k-1]) and .009<t[k]-t[k-1]<.055:
            a -= 1
        if not -.083<t[a]-chart<.131:
            continue
        confirm = (np.any((dots[proof]>=5)) or len(np.unique(t[after&full]))>=3)
        if not confirm or not np.any(t[proof]>t[k]+.018):
            continue
        if (not np.any(mid[max(0,k-1):k+1]) and not np.any(blue[pre]>=25) and
                not (dots[k]>=5 and len(np.unique(t[after&full]))>=2) and
                not (len(np.unique(t[after&ring]))>=3 and np.max(outer[proof])>=24)):
            continue
        candidates.append((a,proof))
    if len(candidates)==1:
        return candidates[0]

def golden_flower(row, span, trace, response, outer, fps):
    if (outer is None or row['kind']!='TOUCH' or fps<18 or trace.get('touch_conflict')
            or min(-span[0],span[1])<.212):
        return
    event, phase, still = response
    stamps=row['sample_times']
    found=flower_time(stamps,row['q'],outer)
    if not found:
        return
    k,proof=found
    near=abs(np.asarray(stamps)-stamps[k])<.153
    ids=np.asarray(trace['letter'])
    cf=np.asarray(trace['confidence'])
    if (np.any(near&((ids>=2)&(ids<5))&(cf>.657)) or
            max(trace['votes'][2:5])>.18 or event[:,2].max()>.58 or still[:,3].max()>.68):
        return
    if not np.any((np.asarray(stamps)<stamps[k])&(phase[:,0]>.36)) and event[:,0].max()<.42:
        return
    return dict(noteId=row['i'],grade='NORMAL',source='bloom',frame=int(proof[0])+1,
                onset=stamps[k],track=[int(a)+1 for a in proof],
                score=round(float(event[:,0].max()),5),flower=True)


def _spark_positions(frame):
    """Locate the four gold sparks around the TOUCH centre on the outer crop."""
    try:
        import cv2
    except ImportError:
        return np.zeros(4), False
    red, green, blue = frame.astype(np.int16).transpose(2, 0, 1)
    mask = (
        (red > 73)
        & (green > 70)
        & (red * 10 > green * 8)
        & (green * 10 > red * 7)
        & (green - blue > 37)
        & (red - blue > 34)
        & (blue * 17 < red * 10 + 60)
    )
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    u, v = centres[1:].T
    mass = stats[1:, -1]
    dx, dy = u - 39.5, v - 44.0
    radius = np.hypot(dx, dy)
    # The four rays rotate with the judgement tile. The tile has already
    # been rectified to the local angle of this pad.
    base = np.array([[-0.383, -0.924], [0.924, -0.383], [0.383, 0.924], [-0.924, 0.383]])
    lateral = abs(dx[:, None] * base[:, 1] - dy[:, None] * base[:, 0])
    along = dx[:, None] * base[:, 0] + dy[:, None] * base[:, 1]
    dots = (
        (radius >= 6.7)
        & (radius < 15.1)
        & (mass >= 2)
        & (mass < 25)
        & (stats[1:, 2] <= 7)
        & (stats[1:, 3] <= 7)
    )
    present = dots[:, None] & (lateral < 3.1) & (along > 6.1)
    length = (present * along).max(axis=0, initial=0.0)
    centre = np.any((radius < 6) & (mass >= 27) & (mass < 195))
    return length, centre


def expanding_touch(row, span, trace, response, pixels, hidden, fps):
    """Track short gold spark trajectories even when a hand covers the centre."""
    if (
        row['kind'] != 'TOUCH'
        or fps < 18
        or pixels is None
        or trace.get('touch_conflict')
        or min(-span[0], span[1]) < 0.189
        or len(pixels) != 13
    ):
        return
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 8 or np.any(np.diff(t) < 0):
        return
    signal, phase, still = response
    grades = np.asarray(trace['votes'])
    ids = np.asarray(trace['letter'])
    power = np.asarray(trace['confidence'])
    conflict = max(grades[2:5]) > 0.25 or np.any((ids > 1) & (ids < 5) & (power > 0.7))
    if (conflict and not hidden) or np.max(signal[:, 2]) > 0.52 or np.max(still[:, 3]) > 0.58:
        return
    radius, core = zip(*[_spark_positions(im) for im in pixels])
    radius = np.asarray(radius)
    core = np.asarray(core)
    hits = (radius > 0).sum(axis=1)
    dt = t - row['q']
    support = []
    for k in range(1, 10):
        if not max(-0.086, 0.49 * span[0]) < dt[k] < min(0.154, 0.49 * span[1]):
            continue
        if hits[k] < 2 and not core[k]:
            continue
        elapsed = t - t[k]
        pre = (elapsed < -0.01) & (elapsed > -0.125)
        post = (elapsed >= 0) & (elapsed < 0.156)
        if (
            not np.any(pre & (hits < 2))
            or np.any(pre & (hits >= 3))
            or not np.any((elapsed > 0.064) & (hits < 2))
        ):
            continue
        pairs = []
        for i in np.flatnonzero(post & (hits >= 2)):
            for j in np.flatnonzero(post & (hits >= 2) & (t > t[i] + 0.01) & (t < t[i] + 0.113)):
                common = (radius[i] > 0) & (radius[j] > 0)
                if not np.any(common):
                    continue
                delta = radius[j, common] - radius[i, common]
                if min(delta) < -1.3 or max(delta) > 4.5:
                    continue
                pairs.append((i, j, len(delta), max(delta)))
        if not pairs:
            continue
        slots = sorted({n for u in pairs for n in u[:2]})
        if np.all(radius[slots] == radius[slots[0]]):
            continue
        arms = np.any(radius[slots] > 0, axis=0).sum()
        growth = any(n >= 2 and d > 0.34 for _, _, n, d in pairs)
        flash = np.any(core & post & (elapsed < 0.071))
        energy = np.max(signal[post, :2] * phase[post, 1, None])
        clear = (
            energy > 0.882
            and np.max(still[post, 1]) > 0.77
            and np.unique(t[post & (signal[:, 0] > 0.76)]).size >= 2
        )
        if conflict:
            crossed = post & (ids > 1) & (ids < 5) & (power > 0.75)
            ring = post & (hits == 4)
            if not clear or not growth or arms < 3:
                continue
            if np.any(crossed) and not (
                flash
                and np.unique(t[ring]).size >= 3
                and np.unique(t[crossed]).size <= 1
                and max(signal[:, 2]) < 0.12
                and max(still[:, 3]) < 0.18
                and energy > 0.94
            ):
                continue
        if not (
            hidden
            and clear
            and growth
            and arms >= 3
            or arms == 4
            and (growth or flash or len(slots) >= 3)
            or (
                arms >= 3
                and (growth or flash)
                and len(slots) >= 3
                and (max(hits[slots]) >= 3 or energy > 0.46)
            )
        ):
            continue
        if not hidden and (
            np.max(grades[:2]) < 0.65
            or np.max(signal[:, 1]) < 0.55
            or not np.any((ids < 2) & (power > 0.75) & post)
        ):
            continue
        start = slots[0]
        if t[start] - t[k] > 0.073:
            continue
        found = np.flatnonzero((abs(t - t[start]) < 0.072) & (t <= t[start]) & core)
        if len(found):
            start = int(found[0])
        if not max(-0.086, 0.49 * span[0]) < dt[start] < min(0.154, 0.49 * span[1]):
            continue
        if start < k and t[k] - t[start] > 0.04:
            continue
        support.append((start, slots, energy))
    if not support and hidden and not conflict and min(-span[0], span[1]) > 0.32:
        # Only one edge of the flower may be uncovered. Follow two rays,
        # with a matching central flash and a subsequent fade.
        energy = signal[:, 0] * phase[:, 1]
        k = int(energy.argmax())
        gap = t - t[k]
        around = (gap >= -0.002) & (gap < 0.155)
        attack = (gap >= -0.002) & (gap < 0.077)
        visible = (hits > 0) & around
        solid = np.any(attack & core)
        complete = np.any(attack & (hits >= 2)) and np.any(attack & (still[:, 1] > 0.54))
        early = (gap < -0.006) & (gap > -0.12)
        late = (gap > 0.04) & (gap < 0.244)
        if (
            energy[k] > 0.68
            and -0.064 < dt[k] < 0.109
            and np.any(early & (hits <= 1))
            and np.any(late & (phase[:, 2] > 0.61))
            and not np.any(early & (hits >= 3))
            and np.unique(t[visible]).size >= 3
            and np.any(radius[visible] > 0, axis=0).sum() >= 2
            and np.unique(t[around & (signal[:, 0] > 0.76)]).size >= 2
            and (
                solid
                or (complete and still[k, 1] > 0.74)
                or (signal[k, 0] > 0.968 and still[k, 1] > 0.78)
            )
        ):
            rays = radius[visible]
            changed = False
            for seq in rays.T:
                path = seq[seq > 0]
                if len(path) > 1 and 0.4 < path[-1] - path[0] < 4.0:
                    changed = True
            slots = np.flatnonzero(visible).tolist()
            if changed and t[slots[0]] - t[k] < 0.052:
                support.append((k, slots, energy[k]))
    if not support or t[support[-1][0]] - t[support[0][0]] > 0.103:
        return
    start, slots, energy = support[0]
    if hidden:
        # A glove may cover the first frame of the expansion. Keep a
        # verified bloom onset when the sparks reappear a few frames later.
        glow = signal[:, 0] * phase[:, 1]
        earlier = (
            (t < t[start])
            & (t >= t[start] - 0.106)
            & (glow > 0.84)
            & (still[:, 1] > 0.67)
            & (dt > max(-0.087, 0.49 * span[0]))
        )
        if np.any(earlier):
            z = int(np.flatnonzero(earlier)[0])
            if np.unique(t[(t >= t[z]) & (t <= t[start]) & (signal[:, 0] > 0.76)]).size >= 2:
                start, energy = z, max(energy, glow[z])
    return dict(
        noteId=row['i'],
        grade='NORMAL',
        source='bloom',
        frame=int(slots[0]) + 1,
        onset=row['sample_times'][start],
        track=[int(n) + 1 for n in slots],
        score=round(float(energy), 5),
        flower=True,
    )
