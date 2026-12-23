"""Corroborate a new strike by its timing, visible grade and lamp response."""

import numpy as np


def aligned_hit(row, span, pulse, motion, contact, rim, hidden, before, after):
    """A renewed physical strike needs evidence for both the time and the grade."""
    if not pulse or not motion or not contact or not rim:
        return
    trace = row['sequence_trace']
    if 'votes' not in trace:
        return
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0):
        return
    a, pos, body, speed = pulse
    m, local, phase, arrow, _ = motion
    event, stage, glyph, tint, timing = contact
    edge, lamp, hue = rim
    br = row['kind'] == 'BREAK'
    size = 1 if br else 2
    family = m[:size].sum()
    if a[0] < 0.79 or family < 0.81 or sum(trace['votes'][2:5]) > 0.302 or a[4] > 0.15 or m[5] > 0.15:
        return
    k = int(pos.argmax())
    q = row['q']
    on = t[k]
    dt = on - q
    if not -0.103 < dt < 0.155 or min(-span[0], span[1]) < 0.046:
        return
    # The onset must be in this note's interval, even if the word itself
    # stays visible through two contacts.
    pre, post = before.get('onset'), after.get('onset')
    if pre is not None and on - pre < 0.044 or post is not None and post - on < 0.044:
        return
    if pre is None and dt < 0.48 * span[0] or post is None and dt > 0.56 * span[1]:
        return
    if dt < span[0] + 0.015 or dt > span[1] + 0.015:
        return
    window = (t >= on - 0.003) & (t < on + 0.119)
    zone = (t >= on - 0.041) & (t < on + 0.052)
    if pre is not None:
        zone &= t > pre + 0.013
    if post is not None:
        window &= t < post - 0.007
        zone &= t < post - 0.007
    if pos[zone].sum() < 0.35:
        return
    live = local[:, :size].sum(1) * phase[:, 1]
    impact = event[:, :size].sum(1) * stage[:, 1]
    bright = edge[:, 0] * lamp[:, 1]
    printed = (np.asarray(trace['letter']) < size) & (np.asarray(trace['confidence']) > 0.79)
    normal = glyph[:, :size].sum(1) > 0.80
    name = printed | normal
    yellow = (hue[:, 0] > 0.79) | (tint[:, 0] > 0.83)
    panel = np.asarray(trace.get('effect_votes', [0.0] * 6))
    free = (body[:, 0] > 0.50) | (phase[:, 0] > 0.60) | (stage[:, 0] > 0.73)
    before_hit = (t < on - 0.002) & (t > on - 0.143)
    if not np.any(before_hit & free):
        return
    bad = (np.asarray(trace['letter']) >= size) & (np.asarray(trace['letter']) < 5)
    if np.any(window & zone & bad & (np.asarray(trace['confidence']) > 0.70)):
        return
    if np.max(panel[1:5]) > 0.35 or max(trace['votes'][size:5]) > 0.40:
        return
    a1 = np.max(live[zone])
    a2 = np.max(impact[zone])
    hit = a1 > 0.4 and a2 > 0.42
    near = window & zone
    if hidden:
        if (
            (span[0] > -0.125 and pre is None)
            or (span[1] < 0.125 and post is None)
            or (a2 < 0.33 and (pos[k] < 0.53 or np.max(bright[zone]) < 0.61))
        ):
            return
        if br and (
            not hit
            or a[0] < 0.875
            or family < 0.9
            or panel[0] < 0.94
            or np.any(window & (timing[:, 1:].max(1) > 0.62))
        ):
            return
        if not np.any(near & yellow) or panel[0] < 0.80 or not (hit or max(a1, a2) > 0.47):
            return
        ok = window & yellow & ((live > 0.38) | (impact > 0.40) | (bright > 0.42) | (hue[:, 0] > 0.90))
    else:
        if not np.any(window & name):
            return
        if br and (
            not np.any(window & printed & normal) or np.any(window & (timing[:, 1:].max(1) > 0.69))
        ):
            return
        strong = sum(trace['votes'][:size]) > 0.94
        stable = np.unique(t[window & printed & normal]).size >= 2
        if not (
            hit
            or ((max(a1, a2) > 0.24 or np.any(zone & (bright > 0.47))) and (strong or stable))
            or (strong and stable and a[0] > 0.945 and family > 0.941)
            or (stable and np.any(near & printed) and pos[k] > 0.45)
        ):
            return
        ok = window & (name | (yellow & (live > 0.55)))
    ids = np.flatnonzero(ok)
    if not len(ids) or t[ids[0]] - on > 0.075 or np.unique(t[ids]).size < 2:
        return
    stamps = set(before.get('used', ())) | set(after.get('used', ()))
    if on in stamps:
        return
    ids = [n for n in ids if t[n] not in stamps]
    if len({t[n] for n in ids}) < 2:
        return
    return dict(
        noteId=row['i'],
        source='contact',
        grade='NORMAL',
        frame=int(ids[0]) + 1,
        onset=row['sample_times'][k],
        track=[int(n) + 1 for n in ids],
        score=round(float(min(a[0], family)), 5),
    )


def corroborated_loss(row, span, pulse, motion, contact, rim, hidden, before, after):
    """An independently timed strike and a matching grade on the word or rim."""
    if not pulse or not motion or not contact or not rim:
        return
    trace = row['sequence_trace']
    if 'votes' not in trace:
        return
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0) or min(-span[0], span[1]) < 0.069:
        return
    a, pos, body, speed = pulse
    m, local, phase, arrow, _ = motion
    event, stage, glyph, tint, timing = contact
    edge, lamp, hue = rim
    c = int(a.argmax())
    if c not in (1, 2, 3, 4) or a[c] < 0.89 or m[c + 1] < 0.872 or (c == 1 and row['kind'] != 'BREAK'):
        return
    name = ('NORMAL', 'PERFECT', 'GREAT', 'GOOD', 'MISS')[c]
    k = int(pos.argmax())
    dt = t[k] - row['q']
    if not (0.106 < dt < 0.316 if c == 4 else -0.125 < dt < 0.178):
        return
    pre, post = before.get('onset'), after.get('onset')
    rel = t - t[k]
    if (
        pre is not None
        and t[k] - pre < (0.092 if before['grade'] == name else 0.044)
        or post is not None
        and post - t[k] < (0.092 if after['grade'] == name else 0.044)
    ):
        return
    if pre is None and dt < span[0] + 0.033 or post is None and dt > span[1] - 0.033:
        return
    if (pre is None and dt < span[0] * 0.59 or post is None and dt > span[1] * 0.87) and pos[k] < 0.80:
        return
    # One chart time and one old lamp never prove a second drop.
    zone = abs(rel) < 0.043
    band = (rel >= -0.002) & (rel < 0.122)
    if pre is not None:
        zone &= t > pre + 0.015
    if post is not None:
        zone &= t < post - 0.014
        band &= t < post - 0.007
    if pos[zone].sum() < 0.49 or pos[t == t[k]].sum() < 0.39:
        return
    fresh = local[:, c + 1] * phase[:, 1]
    active = event[:, c] * stage[:, 1]
    signal = max(fresh[zone])
    hit = max(active[zone])
    if max(signal, hit) < 0.38:
        return
    if k == 0 or not np.any(
        (rel < -0.005)
        & (rel > -0.143)
        & ((phase[:, 0] > 0.48) | (stage[:, 0] > 0.62) | (body[:, 0] > 0.6))
    ):
        return
    tile = (np.asarray(trace['letter']) == c) & (np.asarray(trace['confidence']) > 0.774)
    word = glyph[:, c] > 0.771
    printed = (tile | word) & band
    clock = (timing[:, 1:].max(1) > 0.79) & band
    panel = trace.get('effect_votes', [0.0] * 6)[c]
    vote = trace['votes'][c]
    colored = ((tint[:, c - 1] > 0.8) | (hue[:, c - 1] > 0.76)) if c != 4 else np.zeros(13, dtype=bool)
    visible = np.any(printed & zone)
    brightness = np.any(colored & zone & band)
    if c == 4:
        if vote < 0.8 or not visible or not np.any(band & tile) or signal < 0.71:
            return
        used = printed
    elif hidden:
        if (
            panel < 0.83
            or not brightness
            or not (np.any(clock) or np.any((np.asarray(trace.get('timing', [0] * 13)) > 0) & band))
        ):
            return
        if c == 1 and (a[1] < 0.93 or signal < 0.68):
            return
        used = band & colored
    else:
        if not visible or (vote < 0.65 and panel < 0.80):
            return
        if c == 1 and (not np.any(tile & band) or vote < 0.72 or not np.any(printed & word)):
            return
        if c != 1 and panel < 0.56:
            return
        if panel < 0.7 and (not brightness or hit < 0.53 or vote < 0.90):
            return
        if not np.any((tile | colored) & band) or not (hit > 0.44 or (brightness and signal > 0.74)):
            return
        used = printed | (colored & band & ((active > 0.43) | (fresh > 0.51)))
    previous = set(before.get('used', ())) | set(after.get('used', ()))
    if t[k] in previous and (min(hit, signal) < 0.64 or pos[k] < 0.42):
        return
    ids = np.flatnonzero(used)
    if np.unique(t[ids]).size < 2 or t[ids[0]] - t[k] > 0.044 or not set(t[ids]) - previous:
        return
    chosen = int(ids[0])
    out = dict(
        noteId=row['i'],
        source='contact',
        grade=name,
        frame=chosen + 1,
        onset=row['sample_times'][k],
        track=[int(n) + 1 for n in ids],
        score=round(float(min(a[c], m[c + 1])), 5),
    )
    d = int(arrow.argmax())
    if (
        d
        and c != 4
        and arrow[d] > 0.91
        and speed[d] > 0.86
        and np.any((timing[:, d] > 0.85) & band)
        and not np.any((timing[:, 3 - d] > 0.8) & band)
        and ((d == 1 and dt < 0.056) or (d == 2 and dt > -0.03))
    ):
        out['direction'] = 'FAST' if d == 1 else 'LATE'
    return out


def strike_vote(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Reconcile the onset in two clips before using a new frame-level event."""
    s = row['sequence_trace']
    v = s.get('_strike')
    if v is None or not pulse or not motion or not contact or not rim:
        return
    head, attack, begin, stage, word, arrow = v
    impact, place, phase, speed = pulse
    whole, moves, progress, shift, _ = motion
    local, focus, read, glow, sign = contact
    edge, lamp, hue = rim
    t = np.asarray(row['sample_times'])
    c = int(head.argmax())
    if (
        len(t) != 13
        or c != 0
        or head[c] < 0.91
        or np.any(np.diff(t) < 0)
        or np.unique(t).size < 7
        or min(-span[0], span[1]) < 0.074
    ):
        return
    br = row['kind'] == 'BREAK'
    size = 1 if br else 2
    votes = np.asarray(s['votes'])
    panel = np.asarray(s.get('effect_votes', [0.0] * 6))
    regular = whole[:size].sum()
    confidence = votes[:size].sum()
    if (
        word[:size].sum() < 0.82
        or max(panel[1:5]) > 0.269
        or max(votes[size:5]) > 0.31
        or impact[0] < 0.51
        or regular < 0.52
    ):
        return
    if min(impact[0], regular) < 0.905 and (
        max(impact[0], regular) < 0.95 or max(confidence, panel[0]) < 0.917
    ):
        return
    pre = before.get('onset')
    post = after.get('onset')
    # The strongest instant can fall on the adjacent strike. Integrate
    # the evidence over distinct source frames around each possible hit.
    delta = t - row['q']
    valid = (delta > -0.115) & (delta < 0.182) & (delta > span[0] + 0.011) & (delta < span[1] + 0.022)
    valid &= t > pre + 0.045 if pre is not None else delta > span[0] * 0.54
    valid &= t < post - 0.045 if post is not None else delta < span[1] * 0.59
    if not np.any(valid):
        return
    near = np.abs(t[:, None] - t[None, :]) < 0.048
    a = near @ attack
    b = near @ place
    approach = begin[:, 0] * stage[:, 1]
    signal = local[:, :size].sum(1) * focus[:, 1]
    motion_hit = moves[:, :size].sum(1) * progress[:, 1]
    onset = (a * b) ** 0.5 * (
        0.43 * attack + 0.39 * place + 0.18 * approach + 0.11 * signal + 0.11 * motion_hit
    )
    k = int(np.argmax(onset * valid))
    if onset[k] < 0.081 or not valid[k]:
        return
    stamp = t[k]
    rel = t - stamp
    q = row['q']
    gap = stamp - q
    zone = abs(rel) < 0.048
    around = (rel >= -0.002) & (rel < 0.117)
    if post is not None:
        around &= t < post - 0.005
    if pre is not None:
        zone &= t > pre + 0.016
    if (
        attack[zone].sum() < 0.33
        or place[zone].sum() < 0.21
        or (abs(stamp - t[place.argmax()]) > 0.095 and abs(stamp - t[attack.argmax()]) > 0.063)
    ):
        return
    start = begin[:, 0] * stage[:, 1]
    printed = (np.asarray(s['letter']) < size) & (np.asarray(s['confidence']) > 0.74)
    typed = read[:, :size].sum(1) > 0.78
    yellow = (glow[:, 0] > 0.72) | (hue[:, 0] > 0.73)
    trail = (local[:, :size].sum(1) * focus[:, 1] > 0.35) | (
        moves[:, :size].sum(1) * progress[:, 1] > 0.37
    )
    turn = (edge[:, 0] * lamp[:, 1] > 0.45) | trail
    front = around & zone
    clean = (stage[:, 0] > 0.62) | (progress[:, 0] > 0.68) | (phase[:, 0] > 0.67)
    if not np.any((rel < -0.006) & (rel > -0.144) & clean) or not np.any(
        (rel > 0.02) & (stage[:, 2] > 0.54)
    ):
        return
    evidence = printed | typed
    if hidden:
        if (pre is None and span[0] > -0.145) or (post is None and span[1] < 0.145):
            return
        if (
            max(start[zone]) < 0.30
            or not np.any(front & yellow)
            or not (np.any(zone & turn) or max(start[zone]) > 0.76)
            or panel[0] < 0.75
        ):
            return
        if br and (
            not np.any(front & trail)
            or panel[0] < 0.94
            or np.any(around & (sign[:, 1:].max(1) > 0.52))
            or np.any(around & (np.asarray(s['timing']) > 0))
            or word[0] < 0.97
            or head[0] < 0.981
        ):
            return
        ok = around & yellow
    else:
        if (
            not (np.any(around & evidence) or (np.any(front & yellow & turn) and panel[0] > 0.94))
            or max(start[zone]) < 0.18
            or not (
                np.any(zone & trail)
                or confidence > 0.72
                or np.any(front & printed & typed)
                or (np.any(front & yellow) and max(start[zone]) > 0.6)
            )
        ):
            return
        if br and (
            confidence < 0.90
            or not np.any(front & printed & typed)
            or np.any(around & (sign[:, 1:].max(1) > 0.61))
        ):
            return
        ok = around & (evidence | (yellow & (turn | (start > 0.35))) | (start > 0.52) | trail)
    ids = np.flatnonzero(ok)
    used = set(before.get('used', ())) | set(after.get('used', ()))
    if not len(ids) or t[ids[0]] - stamp > 0.041 or not set(t[ids]) - used:
        return
    if np.unique(t[ids]).size < 2 and (
        not (
            np.any(zone & turn)
            and np.any(front & evidence)
            and max(start[zone]) > 0.58
            and np.unique(t[zone]).size >= 2
        )
    ):
        return
    if stamp in used and (start[k] < 0.4 or max(attack[t == stamp]) < 0.4):
        return
    return dict(
        noteId=row['i'],
        source='contact',
        grade='NORMAL',
        frame=int(ids[0]) + 1,
        onset=row['sample_times'][k],
        track=[int(n) + 1 for n in ids],
        score=round(float(min(head[0], max(impact[0], regular))), 5),
    )


def shared_contact(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Use agreement of the time distributions only when a new hit is visible."""
    s = row['sequence_trace']
    aux = s.get('_strike')
    if aux is None or not pulse or not motion or not contact:
        return
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0):
        return
    group, attack, event, phase, tag, speed = aux
    main, place, state, arrow = pulse
    overall, move, pos, shift, _ = motion
    local, focus, word, color, direction = contact
    light = s.get('effect_votes', [0.0] * 6)
    grades = s['votes']
    br = row['kind'] == 'BREAK'
    size = 1 if br else 2
    if (
        group[0] < 0.80
        or overall[:size].sum() < 0.81
        or max(light[1:5]) > 0.35
        or (main[0] < 0.74 and max(light[0], sum(grades[:size])) < 0.87)
        or max(main[1:5]) > 0.19
        or max(grades[size:5]) > 0.43
    ):
        return
    if br and (hidden or group[0] < 0.967 or tag[0] < 0.93 or overall[0] < 0.92 or main[0] < 0.87):
        return
    if not br and tag[:2].sum() < 0.81 or min(-span[0], span[1]) < 0.069:
        return
    if hidden and (main[0] < 0.78 or light[0] < 0.76 or not rim or max(grades[2:5]) > 0.16):
        return
    prev, post = before.get('onset'), after.get('onset')
    if hidden and (
        (prev is None and post is None and min(-span[0], span[1]) < 0.156)
        or (
            prev is None
            and span[0] > -0.135
            and span[1] < 0.135
            and not np.any(np.asarray(s['letter']) < 2)
        )
    ):
        return
    dt = t - row['q']
    zone = (dt > -0.093) & (dt < 0.147)
    zone &= t > prev + 0.05 if prev is not None else dt > span[0] * 0.50
    zone &= t < post - 0.05 if post is not None else dt < span[1] * 0.50
    zone &= (dt > span[0] + 0.013) & (dt < span[1] - 0.012)
    if not np.any(zone):
        return
    fresh = move[:, :size].sum(1) * pos[:, 1]
    struck = local[:, :size].sum(1) * focus[:, 1]
    start = event[:, 0] * phase[:, 1]
    active = start + 0.65 * fresh + 0.65 * struck
    region = abs(t[:, None] - t[None, :]) < 0.0435
    prior = region @ place
    later = region @ attack
    score = (0.64 * attack + 0.36 * place + 0.22 * active) * (0.48 * prior + 0.52 * later)
    k = int(np.argmax(score * zone))
    if not zone[k] or later[k] < 0.32 or prior[k] < 0.11 or score[k] < 0.111:
        return
    if (
        later[k] < 0.52
        and prior[k] < 0.5
        or prior[k] < 0.4
        and abs(t[attack.argmax()] - t[place.argmax()]) > 0.071
        or (hidden and prior[k] < 0.51 and min(-span[0], span[1]) < 0.143)
    ):
        return
    rel = t - t[k]
    front = abs(rel) < 0.045
    band = (rel >= -0.002) & (rel < 0.13)
    if post is not None:
        band &= t < post - 0.009
    if prev is not None:
        front &= t > prev + 0.032
    if not np.any(front) or max(start[front]) < 0.1:
        return
    punch = (fresh > 0.24) | (struck > 0.24)
    if not (
        np.any(front & punch)
        or (main[0] > 0.94 and overall[:size].sum() > 0.94 and max(start[front]) > 0.48)
    ):
        return
    raw = np.asarray(s['letter'])
    strength = np.asarray(s['confidence'])
    bright = color[:, 0] > 0.76
    if rim:
        edge, lamp, hue = rim
        bright |= hue[:, 0] > 0.78
    normal = ((raw < size) & (strength > 0.68)) | (word[:, :size].sum(1) > 0.71)
    bad = ((raw >= size) & (raw < 5) & (strength > 0.666)) | (word[:, size:5].max(1) > 0.67)
    if np.any(bad & (front | band)) or np.any((raw >= 2) & (raw < 5) & (strength > 0.8)):
        return
    if not (
        np.any(
            (rel < -0.007)
            & (rel > -0.14)
            & ((phase[:, 0] > 0.53) | (pos[:, 0] > 0.61) | (state[:, 0] > 0.55))
        )
        and np.any((rel > 0.015) & (rel < 0.183) & ((phase[:, 2] > 0.49) | (pos[:, 2] > 0.56)))
    ):
        return
    if br and (
        np.any(band & (direction[:, 1:].max(1) > 0.43)) or not np.any(band & normal) or grades[0] < 0.86
    ):
        return
    if hidden or not np.any(band & normal):
        if (
            not np.any(bright & front)
            or light[0] < 0.72
            or not np.any(punch & front)
            or prior[k] < 0.28
            or max(start[front]) < 0.22
            or np.any(band & (direction[:, 1:].max(1) > 0.885))
        ):
            return
        track = bright & band
    else:
        track = band & (normal | (bright & punch) | (start > 0.54))
    ids = np.flatnonzero(track)
    times = set(t[ids])
    used = set(before.get('used', ())) | set(after.get('used', ()))
    if (
        len(times) < 2
        or t[ids[0]] - t[k] > 0.063
        or not times - used
        or t[k] in used
        and (max(start[t == t[k]]) < 0.63 or max(attack[t == t[k]]) < 0.3)
    ):
        return
    return dict(
        noteId=row['i'],
        grade='NORMAL',
        source='contact',
        frame=int(ids[0]) + 1,
        track=[int(z) + 1 for z in ids],
        onset=row['sample_times'][k],
        score=round(float(min(group[0], overall[:size].sum())), 5),
    )


def timed_break(row, span, pulse, motion, contact, rim, hidden, before, after):
    """On a hidden BREAK, require a new yellow flash plus a distinct FAST/LATE."""
    v = row['sequence_trace'].get('_strike')
    if (
        not hidden
        or row['kind'] != 'BREAK'
        or not v
        or not motion
        or not contact
        or not pulse
        or not rim
        or min(-span[0], span[1]) < 0.082
    ):
        return
    h, p, ev, phase, word, speed = v
    main, pos, body, arrow = pulse
    m, move, stage, turn, _ = motion
    focus, start, _, color, printed = contact
    _, _, hue = rim
    sign = int(arrow.argmax())
    if (
        not sign
        or min(turn[sign], arrow[sign]) < 0.91
        or speed[sign] < 0.72
        or m[2] < 0.858
        or main[1] < 0.82
        or h[1] < 0.75
    ):
        return
    k = int(pos.argmax())
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0):
        return
    dt = t[k] - row['q']
    elapsed = t - t[k]
    if not -0.104 < dt < 0.135 or (sign == 1 and dt > 0.052) or (sign == 2 and dt < -0.028):
        return
    if dt < span[0] + 0.022 or dt > span[1] - 0.018:
        return
    prev, post = before.get('onset'), after.get('onset')
    if prev is not None and t[k] - prev < 0.062 or post is not None and post - t[k] < 0.06:
        return
    fresh = abs(elapsed) < 0.041
    prior = (elapsed < -0.004) & (elapsed > -0.109)
    band = (elapsed >= -0.002) & (elapsed < 0.112)
    if post is not None:
        band &= t < post - 0.006
    if (
        not np.any(prior)
        or np.max(printed[prior, sign]) > 0.85
        or np.any(printed[band, 3 - sign] > 0.65)
        or max(printed[fresh, sign]) < 0.8
        or not np.any(fresh & band & (printed[:, sign] > 0.8))
    ):
        return
    bright = (color[:, 0] > 0.76) | (hue[:, 0] > 0.76)
    ids = np.flatnonzero(bright & band)
    if (
        np.unique(t[ids]).size < 2
        or t[ids[0]] - t[k] > 0.04
        or np.any((color[band, 1:3] > 0.69) | (hue[band, 1:3] > 0.69))
        or p[fresh].sum() < 0.46
        or pos[fresh].sum() < 0.50
        or max((focus[:, 1] * start[:, 1])[fresh]) < 0.64
        or max((move[:, 2] * stage[:, 1])[fresh]) < 0.41
    ):
        return
    if not np.any(prior & ((stage[:, 0] > 0.67) | (phase[:, 0] > 0.7))):
        return
    used = set(before.get('used', ())) | set(after.get('used', ()))
    if t[k] in used or not set(t[ids]) - used:
        return
    return dict(
        noteId=row['i'],
        grade='PERFECT',
        source='contact',
        frame=int(ids[0]) + 1,
        onset=row['sample_times'][k],
        track=[int(i) + 1 for i in ids],
        direction='FAST' if sign == 1 else 'LATE',
        score=round(float(min(h[1], main[1], m[2])), 5),
    )


def verified_drop(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Require a fresh grade pulse or a legible change on a later source frame."""
    s = row['sequence_trace']
    v = s.get('_strike')
    if v is None or not pulse or not motion or not contact:
        return
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0) or min(-span[0], span[1]) < 0.068:
        return
    br = row['kind'] == 'BREAK'
    group, attack, event, phase, tag, speed = v
    main, place, state, arrow = pulse
    overall, move, pos, shift, _ = motion
    local, focus, word, color, direction = contact
    light = np.asarray(s.get('effect_votes', [0.0] * 6))
    grades = np.asarray(s['votes'])
    strength = np.asarray(s['confidence'])
    raw = np.asarray(s['letter'])
    # The first two motion classes mean CP and ordinary P. Only a
    # BREAK can incur a penalty for a yellow PERFECT judgement.
    allvotes = np.array([group, main, np.r_[overall[0] + overall[1], overall[2:]], light, grades])
    x = allvotes.sum(0)[:5]
    c = int(x.argmax())
    if c == 0 or (c == 1 and (not br or hidden)):
        return
    name = ('NORMAL', 'PERFECT', 'GREAT', 'GOOD', 'MISS')[c]
    votes = allvotes[:, c]
    if (
        np.count_nonzero(votes > 0.69) < 3
        or np.count_nonzero(votes[:3] > 0.68) < 1
        or x[c] - np.delete(x, c).max() < 0.991
    ):
        return
    if (
        (max(light[:5]) > light[c] + 0.22 and (c != 1 or min(votes[:3]) < 0.95))
        or c != 1
        and max(light[c], grades[c]) < 0.63
        or c == 1
        and max(grades[c], overall[c + 1]) < 0.68
    ):
        return
    prev, post = before.get('onset'), after.get('onset')
    dt = t - row['q']
    zone = (dt > -0.16) & (dt < 0.219) if c != 4 else (dt > 0.107) & (dt < 0.338)
    if prev is not None:
        zone &= t > prev + (0.086 if before['grade'] == name else 0.041)
    else:
        zone &= dt > span[0] * 0.65
    if post is not None:
        zone &= t < post - (0.067 if after['grade'] == name else 0.029)
    else:
        zone &= dt < span[1] * (0.96 if c != 4 else 0.94)
    if not np.any(zone):
        return
    cue = event[:, c] * phase[:, 1]
    motion0 = move[:, c + 1] * pos[:, 1]
    contact0 = local[:, c] * focus[:, 1]
    hits = np.stack((cue, motion0, contact0))
    printed = (raw == c) & (strength > 0.69)
    legible = word[:, c] > 0.69
    bright = np.zeros(13, dtype=bool)
    if c != 4:
        bright = color[:, c - 1] > 0.65
        if rim:
            bright |= rim[2][:, c - 1] > 0.65
    signs = direction[:, 1:].max(1) > 0.79
    first = (legible | printed) & ~np.r_[False, (legible | printed)[:-1]]
    score = 0.36 * place + 0.34 * attack + 0.28 * cue + 0.24 * motion0 + 0.31 * contact0 + 0.12 * first
    k = int(np.argmax(score * zone))
    rel = t - t[k]
    front = abs(rel) < 0.051
    band = (rel >= -0.002) & (rel < 0.141)
    if prev is not None:
        front &= t > prev + 0.021
    if post is not None:
        band &= t < post - 0.004
    if score[k] < 0.242 or not zone[k] or not np.any(front) or not np.any(band):
        return
    power = hits[:, front].max(1)
    if max(power) < 0.44 or np.count_nonzero(power > 0.25) < 2 and max(power) < 0.822:
        return
    side = (
        c in (2, 3)
        and light[c] > 0.88
        and grades[c] > 0.87
        and contact0[k] > 0.89
        and word[k, c] > 0.86
        and bright[k]
        and signs[k]
    )
    if not side and (
        max(attack[front].sum(), place[front].sum()) < 0.51
        or min(attack[front].sum(), place[front].sum()) < 0.112
    ):
        return
    anyletter = legible | printed
    strong = (
        c != 4
        and min(votes[:3]) > 0.919
        and word[k, c] > 0.81
        and contact0[k] > 0.82
        and bright[k]
        and max(motion0[k], cue[k]) > 0.79
        and (light[c] > 0.87 or (c == 1 and tag[1] > 0.91))
    )
    if hidden and c in (2, 3):
        if not np.any(front & bright) or light[c] < 0.78 or not np.any(band & signs):
            return
        proof = bright & band
    else:
        if not np.any(front & band & anyletter) or not np.any(band & legible):
            return
        if (
            not strong
            and not np.any(band & printed)
            and (max(light[c], grades[c]) < 0.72 or not np.any(front & bright))
        ):
            return
        if (
            c == 1
            and not strong
            and (not np.any(band & signs) and max(arrow[1:]) < 0.87 or not np.any(band & bright))
        ):
            return
        proof = band & (anyletter | (bright & (contact0 > 0.51)))
    chosen = np.flatnonzero(proof)
    used = set(before.get('used', ())) | set(after.get('used', ()))
    sharp = (
        (strong or side)
        and c in (2, 3)
        and rim
        and rim[2][k, c - 1] > 0.83
        and signs[k]
        and (
            post is not None
            and 0.029 < post - t[k] < 0.107
            and after['grade'] not in (name, 'UNCERTAIN')
            or (k == 0 and np.any(band & legible & bright))
        )
    )
    if (
        not len(chosen)
        or (np.unique(t[chosen]).size < 2 and not sharp)
        or t[chosen[0]] - t[k] > 0.043
        or not set(t[chosen]) - used
        or (t[k] in used and (min(power) < 0.52 or max(attack[k], place[k]) < 0.41))
    ):
        return
    result = dict(
        noteId=row['i'],
        grade=name,
        source='contact',
        frame=int(chosen[0]) + 1,
        track=[int(z) + 1 for z in chosen],
        onset=row['sample_times'][k],
        score=round(float(np.sort(votes)[-3]), 5),
    )
    d = int(arrow.argmax())
    if (
        d
        and c != 4
        and arrow[d] > 0.88
        and shift[d] > 0.87
        and np.any((direction[:, d] > 0.81) & band)
        and not np.any((direction[:, 3 - d] > 0.76) & band)
        and ((d == 1 and dt[k] < 0.055) or (d == 2 and dt[k] > -0.027))
    ):
        result['direction'] = 'FAST' if d == 1 else 'LATE'
    return result


def tracked_normal(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Verify a short contact by aligning the word and the visible lamp across unique frames."""
    s = row['sequence_trace']
    v = s.get('_strike')
    if v is None or not pulse or not motion or not contact:
        return
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0) or min(-span[0], span[1]) < 0.058:
        return
    if row['kind'] == 'BREAK' or (hidden and row['kind'] == 'HOLD'):
        return
    group, attack, event, phase, tag, speed = v
    main, place, state, arrow = pulse
    overall, move, pos, shift, _ = motion
    local, focus, word, color, direction = contact
    light = np.asarray(s.get('effect_votes', [0.0] * 6))
    grades = np.asarray(s['votes'])
    ordinary = overall[:2].sum()
    signals = np.array([group[0], main[0], ordinary, light[0], grades[:2].sum()])
    strength = np.asarray(s['confidence'])
    raw = np.asarray(s['letter'])
    conflict = max(
        light[2:5].max(), grades[2:5].max(), main[2:5].max(), group[2:5].max(), overall[3:6].max()
    )
    if (
        conflict > 0.64
        or np.count_nonzero(signals > 0.76) < 3
        or np.count_nonzero(signals[:3] > 0.69) < 1
    ):
        return
    if (
        np.any((raw >= 2) & (raw < 5) & (strength > 0.77))
        or np.max(word[:, 2:5]) > 0.79
        or light[0] < 0.55
        and grades[:2].sum() < 0.75
    ):
        return
    prev, post = before.get('onset'), after.get('onset')
    if hidden and (prev is None and post is None and min(-span[0], span[1]) < 0.165):
        return
    dt = t - row['q']
    narrow = 0.12 if hidden else 0.284 if min(-span[0], span[1]) > 0.291 else 0.173
    zone = (dt > -0.093) & (dt < narrow)
    zone &= t > prev + 0.045 if prev is not None else dt > span[0] * 0.50
    zone &= t < post - 0.045 if post is not None else dt < span[1] * 0.67
    zone &= (dt > span[0] + 0.012) & (dt < span[1] - 0.012)
    if not np.any(zone):
        return
    fresh = move[:, :2].sum(1) * pos[:, 1]
    struck = local[:, :2].sum(1) * focus[:, 1]
    start = event[:, 0] * phase[:, 1]
    edge = ((raw < 2) & (strength > 0.65)) | (word[:, :2].sum(1) > 0.72)
    yellow = color[:, 0] > 0.68
    bad = color[:, 1:3].max(1) > 0.65
    if rim:
        _, _, hue = rim
        yellow |= hue[:, 0] > 0.68
        bad |= hue[:, 1:3].max(1) > 0.68
    active = 0.42 * start + 0.29 * fresh + 0.29 * struck
    near = abs(t[:, None] - t[None, :]) < 0.047
    prior = near @ place
    later = near @ attack
    score = 0.39 * place + 0.45 * attack + 0.29 * active + 0.14 * (prior * later) ** 0.5
    if not hidden:
        near_print = (
            (t[None, :] - t[:, None] >= -0.002) & (t[None, :] - t[:, None] < 0.096) & edge[None, :]
        )
        score *= 1.0 + 0.31 * edge + 0.21 * near_print.sum(1).clip(0, 2)
    k = int(np.argmax(zone * score))
    rel = t - t[k]
    front = abs(rel) < 0.046
    band = (rel >= -0.001) & (rel < 0.153)
    if post is not None:
        band &= t < post - 0.01
    if not np.any(band) or np.any((front | band) & bad):
        return
    if max(signals[:3]) < 0.82 or score[k] < 0.11:
        return
    direct = band & edge
    count = np.unique(t[direct]).size
    power = np.array([fresh[front].max(), struck[front].max(), start[front].max()])
    pair = min(prior[k], later[k])
    dt1 = abs(t[place.argmax()] - t[k])
    dt2 = abs(t[attack.argmax()] - t[k])
    if max(prior[k], later[k]) < 0.38 or min(dt1, dt2) > 0.051 or max(dt1, dt2) > 0.084 and pair < 0.42:
        return
    if not hidden and (
        not np.any(band & (raw < 2) & (strength > 0.58))
        and not np.any(band & (word[:, :2].sum(1) > 0.90) & (start > 0.42))
    ):
        return
    if not hidden and pair < 0.25 and max(dt1, dt2) > 0.055:
        return
    agree = np.count_nonzero(signals > 0.837) >= 4 and np.max(power) > 0.168
    if np.max(power) < 0.08 and (not np.any(front & edge) or grades[:2].sum() < 0.68):
        return
    if hidden:
        if (
            not rim
            or light[0] < 0.84
            or pair < 0.47
            or max(power) < 0.36
            or dt[k] > 0.066
            or (dt[k] > 0.088 and span[1] < 0.16)
            or group[0] < 0.89
            or np.any(band & (direction[:, 1:].max(1) > 0.74))
            or np.unique(t[band & yellow]).size < 2
        ):
            return
        proof = band & yellow
    else:
        exposed = (raw < 2) & (strength > 0.70) & band
        clear = np.unique(t[band & yellow]).size >= 2 and not np.any((rel < 0.19) & (rel > -0.07) & bad)
        seen = np.any(exposed & front) or np.any(direct & front)
        if (
            not count
            and not (clear and grades[:2].sum() > 0.84 and agree and np.any(edge & front))
            or (count == 1 and not (clear and (max(power) > 0.29 or grades[:2].sum() > 0.81)))
            or (
                not seen
                and not (
                    count >= 2
                    and np.any(direct & (rel < 0.106))
                    and (clear or np.any(exposed))
                    and np.count_nonzero(signals > 0.83) >= 3
                )
            )
        ):
            return
        proof = direct | (
            band & yellow & ((start > 0.16) | (struck > 0.32) | (fresh > 0.31) | ((rel < 0.062) & clear))
        )
    if np.count_nonzero(signals[:3] > 0.7) < 2 or (
        min(-span[0], span[1]) < 0.17
        and prev is None
        and post is None
        and (not agree or not np.any(edge & front))
    ):
        return
    idx = np.flatnonzero(proof)
    used = set(before.get('used', ())) | set(after.get('used', ()))
    if (
        np.unique(t[idx]).size < 2
        or t[idx[0]] - t[k] > 0.078
        or not set(t[idx]) - used
        or (t[k] in used and (max(power) < 0.75 or max(place[k], attack[k]) < 0.37))
    ):
        return
    return dict(
        noteId=row['i'],
        grade='NORMAL',
        source='contact',
        frame=int(idx[0]) + 1,
        track=[int(z) + 1 for z in idx],
        onset=row['sample_times'][k],
        score=round(float(np.sort(signals)[-3]), 5),
    )


def break_exposure(row, pulse, motion, rim):
    """Two independent starts and two exposed yellow frames for a hidden BREAK.

    A lamp alone does not distinguish CP from P. Require the motion
    classifier and the impact classifier to resolve the grade separately.
    """
    if not pulse or not motion or not rim or row['kind'] != 'BREAK':
        return
    grade, at, phase, arrow = pulse
    label, frames, body, speed, _ = motion
    t = np.asarray(row['sample_times'])
    if (
        len(t) != 13
        or np.unique(t).size < 7
        or np.any(np.diff(t) < 0)
        or grade[1] < 0.94
        or label[2] < 0.96
    ):
        return
    k = int(at.argmax())
    stamp = t[k]
    offset = stamp - row['q']
    if not -0.088 < offset < 0.123:
        return
    dt = t - stamp
    prior = (dt < -0.002) & (dt > -0.104)
    during = (dt >= -0.001) & (dt < 0.078)
    fresh = frames[:, 2] * body[:, 1]
    if (
        not np.any(prior)
        or max(body[prior, 0]) < 0.61
        or not np.any((dt > 0.041) & (dt < 0.155) & (body[:, 2] > 0.57))
        or at[abs(dt) < 0.04].sum() < 0.84
        or at[k] < 0.4
        or max(phase[during & (dt < 0.04), 1]) < 0.5
        or fresh[k] < 0.71
        or max(fresh[prior]) > 0.57
        or max(at[dt > 0.042], default=0.0) > 0.14
    ):
        return
    color = rim[2]
    lit = during & (color[:, 0] > 0.70) & (frames[:, 2] > 0.85)
    ids = np.flatnonzero(lit)
    if (
        color[k, 0] < 0.55
        or np.unique(t[ids]).size < 2
        or np.any((color[:, 1:3].max(1) > 0.60) & (dt < 0.04) & during)
    ):
        return
    return k, ids


def hidden_perfect(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Leave direction unset when the word itself remains occluded."""
    if not hidden or min(-span[0], span[1]) < 0.086:
        return
    edge = break_exposure(row, pulse, motion, rim)
    if edge is None:
        return
    k, ids = edge
    t = np.asarray(row['sample_times'])
    before_t = before.get('onset')
    after_t = after.get('onset')
    gap = t[k] - row['q']
    if not span[0] * 0.53 < gap < span[1] * 0.52:
        return
    if before_t is not None and t[k] - before_t < (0.088 if before.get('grade') == 'PERFECT' else 0.055):
        return
    if after_t is not None:
        if after_t - t[k] < 0.055:
            return
        ids = ids[t[ids] < after_t - 0.005]
    occupied = set(before.get('used', ())) | set(after.get('used', ()))
    if len(set(t[ids])) < 2 or not set(t[ids]) - occupied:
        return
    # Retain the true onset even if a lingering track extends to it.
    # Require a new, unused support frame in that case.
    new = [z for z in ids if t[z] not in occupied]
    if t[new[0]] - t[k] > 0.042 or (t[k] in occupied and pulse[1][k] < 0.64):
        return
    trace = row['sequence_trace']
    panel = np.asarray(trace.get('effect_votes', [0.0] * 6))
    if panel[:2].sum() < 0.79 or max(panel[2:5]) > 0.18:
        return
    vote = dict(
        noteId=row['i'],
        grade='PERFECT',
        source='motion',
        frame=int(new[0]) + 1,
        track=[int(i) + 1 for i in new],
        onset=row['sample_times'][k],
        score=round(float(min(pulse[0][1], motion[0][2])), 5),
    )
    sign = int(pulse[3].argmax())
    if sign and min(pulse[3][sign], motion[3][sign]) > 0.91 and 'timing' in trace:
        printed = np.asarray(trace['timing'])
        prob = np.asarray(trace['timing_strength'])
        if np.unique(t[ids[(printed[ids] == sign) & (prob[ids] > 0.83)]]).size >= 2 and not np.any(
            (printed[ids] == 3 - sign) & (prob[ids] > 0.7)
        ):
            vote['direction'] = 'FAST' if sign == 1 else 'LATE'
    return vote


def renewed_break(left, right, first, second):
    """Cross-check two adjacent peaks before accepting a very short gap."""
    if (
        left['label'] != right['label']
        or not 0.060 < right['q'] - left['q'] < 0.155
        or first.get('grade') != 'PERFECT'
        or second.get('grade') != 'PERFECT'
        or 'onset' not in first
        or 'onset' not in second
        or not 0.053 < second['onset'] - first['onset'] < 0.088
        or first.get('restart_with')
        or second.get('restart_with')
    ):
        return False
    for a, b, r in [(first, second, left), (second, first, right)]:
        if not r.get('_votes') or not r.get('_clock'):
            return False
        pulse, motion, _ = r['_votes']
        hit = break_exposure(r, pulse, motion, r['_clock'])
        if hit is None:
            return False
        k, ids = hit
        t = np.asarray(r['sample_times'])
        other = np.flatnonzero(t == b['onset'])
        if (
            t[k] != a['onset']
            or pulse[1][k] < 0.56
            or not len(other)
            or max(pulse[1][other]) > 0.13
            or max(motion[2][other, 1]) > 0.22
            or t[a['frame'] - 1] < t[k]
            or abs(t[k] - r['q']) > 0.063
        ):
            return False
        if r is left:
            if np.unique(t[ids][t[ids] < b['onset']]).size < 2 or t[a['frame'] - 1] >= b['onset']:
                return False
        elif np.any(t[ids] < t[k]):
            return False
    return True
