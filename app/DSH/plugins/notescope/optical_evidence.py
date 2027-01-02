# SPDX-License-Identifier: MIT
"""Assign a visible pulse to a chart note, without using scores or result counts.

Use the public readers on frames already sampled by the first pass. A proposed
grade only survives if its entire evidence belongs to one note. The recording
and the chart, not a stored answer or the number of pending notes, decide it.
"""
from collections import defaultdict
from hashlib import sha256

import numpy as np

from r16_review import THRESHOLD, sequence


def _runs(mask, times):
    runs = []
    for index in np.flatnonzero(mask):
        k = int(index)
        if (not runs or k != runs[-1][-1]+1
                or not .013 <= times[k]-times[k-1] <= .057):
            runs.append([])
        runs[-1].append(k)
    return runs


def _pulse(mask, times, left, right, minimum=3):
    """Choose one whole burst, never a convenient slice of a longer flash."""
    runs = [r for r in _runs(mask, times)
            if times[r[0]] <= right and times[r[-1]] >= left]
    if len(runs) != 1 or len(runs[0]) < minimum:
        return
    run = runs[0]
    a, b = run[0], run[-1]
    if (a == 0 or b == len(times)-1 or mask[a-1] or mask[b+1]
            or times[a] < left or times[b] > right
            or not .013 <= times[a]-times[a-1] <= .057
            or not .013 <= times[b+1]-times[b] <= .057):
        return
    if times[b]-times[a] >= .032:
        return run


def _hashes(images, run):
    return {sha256(np.ascontiguousarray(images[k]).tobytes()).digest() for k in run}


def _proposal(row, times, frames, grade, score, method, tracks, fingerprints, **extra):
    # Store frame references only. The image fingerprints stay in memory for
    # the same-key checks, never in the project or public inference report.
    start = min(times[k] for track in tracks.values() for k in track)
    end = max(times[k] for track in tracks.values() for k in track)
    vote = dict(noteId=row['i'], grade=grade, source=method, frame=frames[1]+1,
                track=[k+1 for k in frames], onset=float(times[frames[0]]),
                score=round(float(score), 6), **extra)
    proof = {key: [round(float(times[k]), 6) for k in track] for key, track in tracks.items()}
    return dict(vote=vote, proof=proof, start=start, end=end, fingerprints=fingerprints)


def _pink_light(pixels, run):
    """An already-lit key, screen bloom or an incoming ring cannot replace a lamp onset."""
    image = np.asarray(pixels, dtype=np.int16)
    red, green, blue = np.moveaxis(image, -1, 0)
    pink = (red >= 130) & (red-green >= 45) & (blue-green >= 15)
    hot = pink.mean(axis=(1, 2))
    strength = np.where(pink, red-green, 0).mean(axis=(1, 2))
    front = run[0]
    return (front >= 2 and max(hot[front-2:front]) < .16 and
            min(hot[run]) >= .63 and min(strength[run]) >= 77
            and min(strength[run])-max(strength[front-2:front]) >= 60)


def _decline(audit, reason):
    """The proposal remains absent. Only actual conflicts return strings."""
    if audit is not None:
        audit["reason"] = reason


def pink(row, chips, scores, times, span, feedback, rim, signals, *, audit=None):
    """A timed, fresh face effect AND independent lamp AND the existing grade reader.

    The four R16 hue/veto outputs are already combined by minimum. The
    per-key lamp reader sees only the physical bezel. FAST/LATE alone and
    every incomplete combination are ineligible for a new grade.
    """
    if (feedback is None or rim is None or len(times) != 13 or 'slide' in row
            or row['kind'] not in ('TAP', 'BREAK')):
        return _decline(audit, 'ineligible_context')
    if row.get('rivals') or row.get('nearby') or min(-span[0], span[1]) < .285:
        return _decline(audit, 'nearby_contact')
    if row.get('outside_frame'):
        return _decline(audit, 'outside_frame')
    trace = row['sequence_trace']
    if trace['votes'][5] < .75:
        return _decline(audit, 'blank_uncertain')
    if any(h.get('ambiguous') or h.get('score', 0) >= .62 for h in signals):
        return _decline(audit, 'other_detection')
    vote, color, _, active, timing = feedback
    (light, change, hue), pixels = rim
    if vote[2] < .975:
        return _decline(audit, 'weak_grade')
    if not all(np.isfinite(x).all() for x in (vote, color, active, timing, light, change, hue, times, scores)):
        return _decline(audit, 'invalid_signal')
    t = np.asarray(times)
    if np.any(np.diff(t) <= 0):
        return _decline(audit, 'sample_order')
    q = row['q']
    left, right = q+max(-.107, span[0]/2+.015), q+min(.27, span[1]/2-.015)
    window = (t >= left) & (t <= right)
    face = _pulse(scores[:, 1] >= THRESHOLD, t, left, right)
    if not face or t[face[-1]] < q or t[face[0]] > q+.115:
        return _decline(audit, 'face_window')
    # Even a coherent later pink can be a different hit following yellow.
    if (np.any(window & ((scores[:, 2] >= THRESHOLD) |
                         ((color[:, [0, 2]].max(1) >= THRESHOLD) & (active[:, 1] > .72)) |
                         (light[:, [0, 2]].max(1) >= THRESHOLD)))):
        return 'color_conflict'
    if np.any(window & (hue[:, [0, 2]].max(1) >= THRESHOLD)):
        return 'color_conflict'
    # A blank page is a prerequisite, not permission to overrule a readable letter.
    if any(window[k] and label not in (2, 5) and conf >= .80 for k, (label, conf)
           in enumerate(zip(trace['letter'], trace['confidence']))):
        return 'letter_conflict'
    readings = [k for k in (1, 2) if np.any(window & (timing[:, k] > .92))]
    if len(readings) != 1:
        return 'direction_conflict' if readings else _decline(audit, 'no_direction')
    direction = readings[0]
    arrow = _pulse(timing[:, direction] >= THRESHOLD, t, left, right)
    lamp = _pulse(light[:, 1] >= THRESHOLD, t, left, right)
    if not arrow:
        return _decline(audit, 'direction_window')
    if (not lamp or not _pink_light(pixels, lamp) or min(hue[lamp, 1]) < .75
            or change[lamp[:2], 1].max() < THRESHOLD):
        return _decline(audit, 'lamp_onset')
    if timing[arrow, direction].max() <= .97:
        return _decline(audit, 'weak_direction')
    if min(color[face, 1]) < THRESHOLD or min(active[face, 1]) < THRESHOLD:
        return _decline(audit, 'weak_face')
    common = sorted(set(arrow) & set(lamp) & set(face))
    if (len(common) < 2 or t[common[-1]]-t[common[0]] < .026
            or abs(t[face[0]]-t[arrow[0]]) > .058 or abs(t[face[0]]-t[lamp[0]]) > .058
            or (direction == 1 and t[face[0]] > q+.08) or (direction == 2 and t[face[0]] < q-.04)):
        return _decline(audit, 'timing_alignment')
    screen, bezel = _hashes(chips, face), _hashes(pixels, lamp)
    if len(screen) != len(face) or len(bezel) != len(lamp):
        return _decline(audit, 'repeated_evidence')
    confidence = min(vote[2], min(scores[face, 1]), min(light[lamp, 1]),
                     min(timing[arrow, direction]), min(color[face, 1]), min(active[face, 1]))
    return _proposal(row, times, face, 'GREAT', confidence, 'optical_pink',
                     dict(face=face, lamp=lamp, direction=arrow), screen | bezel,
                     effect='pink', direction=('FAST', 'LATE')[direction-1])


def late_green(row, chips, scores, times, span, feedback, rim, signals, *, audit=None):
    """A second strike after an earlier yellow, even at the right crop boundary.

    A clipped green has no falling edge. Require a resolved earlier contact,
    a direction reset, a new activation and four sustained observations.
    Ownership of the previous yellow is checked against final decisions later.
    """
    if (row['kind'] != 'TAP' or 'slide' in row or row.get('rivals') or row.get('outside_frame')
            or len(times) != 13):
        return _decline(audit, 'ineligible_context')
    if not .08 <= -span[0] <= .167 or span[1] < .46:
        return _decline(audit, 'contact_spacing')
    if any(h.get('ambiguous') or h.get('score', 0) >= .62 for h in signals):
        return _decline(audit, 'other_detection')
    trace = row['sequence_trace']
    vote, color, _, active, timing = feedback
    t = np.asarray(times)
    if not all(np.isfinite(x).all() for x in (t, vote, color, active, timing, scores)):
        return _decline(audit, 'invalid_signal')
    if np.any(np.diff(t) <= 0):
        return _decline(audit, 'sample_order')
    if vote[3] < .95:
        return _decline(audit, 'weak_grade')
    if trace['votes'][5] < .9 or any(c != 5 and v >= .80 for c, v in zip(trace['letter'], trace['confidence'])):
        return _decline(audit, 'blank_uncertain')
    runs = _runs(scores[:, 2] >= THRESHOLD, t)
    if len(runs) != 1 or len(runs[0]) < 4:
        return _decline(audit, 'green_run')
    run = runs[0]
    a, b = run[0], run[-1]
    if (a < 4 or not .115 <= t[a]-row['q'] <= .234 or t[b]-t[a] < .072
            or t[b]-row['q'] > .335
            or min(color[run, 2]) < .96 or min(timing[run, 2]) < .96
            or active[a, 1] < .82 or min(active[run[1:], 1]) < .94):
        return _decline(audit, 'green_timing_or_strength')
    # Check both sides of the reset. Yellow can linger while the key goes idle.
    reset = a
    while reset and timing[reset-1, 0] >= .94:
        reset -= 1
    if reset < 2 or a-reset < 2 or not .04 <= t[a]-t[reset] <= .145:
        return _decline(audit, 'direction_reset')
    yellow = slice(reset-2, reset)
    gaps = np.diff(t[reset-2:a+1])
    if (min(gaps) < .013 or max(gaps) > .057 or min(color[yellow, 0]) < .90
            or min(active[yellow, 1]) < .72 or min(timing[yellow, 2]) < .94
            or active[a-1, 1] > .24):
        return _decline(audit, 'previous_yellow')
    if np.any(scores[:, 1] >= THRESHOLD):
        return _decline(audit, 'pink_present')
    if (np.any((active[:a, 1] > .5) & (color[:a, 1:3].max(1) > .8))
            or np.any((active[b+1:, 1] > .5) & (color[b+1:, :2].max(1) > .8))):
        return _decline(audit, 'other_feedback')
    (light, _, hue), _ = rim
    if (not np.isfinite(light).all() or not np.isfinite(hue).all()
            or np.count_nonzero((light[run, :2] > THRESHOLD) & (hue[run, :2] > THRESHOLD)) >= 2):
        return _decline(audit, 'lamp_disagreement')
    hashes = _hashes(chips, run)
    if len(hashes) != len(run) or hashes & _hashes(chips, range(a)):
        return _decline(audit, 'repeated_evidence')
    score = min(vote[3], min(scores[run, 2]), min(timing[run, 2]), min(color[run, 2]))
    return _proposal(row, times, run, 'GOOD', score, 'optical_green',
                     dict(face=run, direction=run), hashes, effect='green', direction='LATE')


def _previous_yellow(row, lane, final, item):
    earlier = [other for other in lane if other['i'] != row['i']
               and -.32 <= other['q']-row['q'] <= .46]
    if len(earlier) != 1 or any(n['noteId'] != earlier[0]['i'] for n in row.get('nearby', ())):
        return
    other = earlier[0]
    prev = final[other['i']]
    if (not .08 <= row['q']-other['q'] <= .167 or other['kind'] != 'TAP'
            or 'slide' in other or other.get('outside_frame') or other.get('rivals')
            or prev['grade'] != 'NORMAL' or prev.get('effect') != 'yellow'
            or prev.get('direction') != 'LATE' or prev.get('onset') is None):
        return
    stamps = other.get('sample_times', ())
    used = {stamps[k-1] for k in prev.get('track', ()) if 1 <= k <= len(stamps)}
    if (len(used) >= 2 and other['q']-.04 <= prev['onset'] <= row['q']+.04
            and min(used) <= prev['onset']+.02 and max(used) <= item['start']-.085):
        return other['i']


def _strip_chips(tiles):
    import cv2
    return np.stack([cv2.resize(np.asarray(tile), (108, 48), interpolation=cv2.INTER_AREA)
                     [:, :, ::-1] for tile in tiles]).transpose(0, 3, 1, 2)


def terminal(reader, row, tiles, probs, response, span, masked, trace):
    """A complete rail and motion run followed by a separately readable strip.

    Keep the two halves of a shared lane disjoint. Match the original and
    masked text with the arrival reader. Motion can veto, never supply a grade.
    """
    import cv2
    import tail_feedback

    previous, following = span
    gap = min(-previous, following)
    paired = gap < .40
    if (not tail_feedback.eligible(row) or row.get('rivals') or row.get('outside_frame')
            or gap < .20 or (not paired and row['kind'] != 'BREAK')
            or row.get('nearby') or trace.get('_tail_candidate') or trace.get('tail_check')):
        return
    q, t = row['q'], np.asarray(row['times'])
    hit, phase, glyph = response
    if (len(t) != 39 or not all(np.isfinite(x).all() for x in (t, probs, hit, phase, glyph))
            or np.any(np.diff(t) <= 0)):
        return
    left = q + max(-.35, previous/2+.012)
    right = q + min(.42, following/2-.012)
    band = (t >= left) & (t <= right)
    run = _pulse(probs[:, :3].max(1) >= THRESHOLD, t, left, right)
    if (not run or t[run[-1]]-t[run[0]] < .063 or not q-.09 <= t[run[0]] <= q+.137):
        return
    grade = int(probs[run[0]].argmax())
    # Existing isolated drop paths (including early GOOD and TOO LATE)
    # retain priority. An isolated BREAK tail can gain only a visible JUST.
    if grade > 2 or (not paired and grade != 0) or (grade and t[run[-1]]-t[run[0]] < .076):
        return
    others = [k for k in range(3) if k != grade]
    if (np.min(probs[run, grade]) < THRESHOLD or np.min(glyph[run, grade]) < THRESHOLD
            or np.max(probs[band][:, others]) > .61 or np.max(glyph[band][:, others]) > .59
            or np.max(hit[band][:, others]) > .49):
        return
    # An adjacent ribbon may not be split, even across a one-frame dropout.
    if (np.any((t >= t[run[0]]-.06) & (t < t[run[0]]) & (probs[:, :3].max(1) > .6))
            or np.any((t <= t[run[-1]]+.06) & (t > t[run[-1]]) & (probs[:, :3].max(1) > .6))):
        return
    if not np.any((t < t[run[0]]) & band & (phase[:, 0] >= THRESHOLD)):
        return
    if not np.any((t > t[run[0]]) & band & (phase[:, 2] >= THRESHOLD)):
        return
    if paired:
        # A second occurrence must have its own independently timed arrival.
        peaks = _runs(band & (hit[:, grade] >= THRESHOLD), t)
        if (len(peaks) != 1 or abs(t[peaks[0][0]]-t[run[0]]) > .067
                or max(phase[peaks[0], 1]) < THRESHOLD):
            return
    subset = [tiles[k] for k in run]
    wifi = row['slide'].get('shape') == 'wifi'
    if any(tail_feedback._read(cv2, tile, wifi) is not None for tile in subset):
        return
    center = masked(subset)
    if not np.isfinite(center).all() or np.min(center[:, :, grade]) < THRESHOLD:
        return
    # Only spend additional R16 inference on already corroborated text.
    # Take the whole terminal window plus guards so a long shared rail fails.
    chips = _strip_chips(tiles)
    rail = reader.pair('rail', chips)
    track = 2 if row['kind'] == 'BREAK' else 1
    if not np.isfinite(rail).all():
        return
    segment = _pulse(rail[:, track] >= THRESHOLD, t, left, right)
    if (not segment or not t[segment[0]] < q or not q-.127 <= t[segment[-1]] <= q+.095
            or not -.044 <= t[run[0]]-t[segment[-1]] <= .086
            or np.max(rail[band, 3]) >= THRESHOLD or np.max(rail[band, 3-track]) >= THRESHOLD):
        return
    moving = reader.pair('moving', sequence(chips)[segment])[:, 1]
    if not np.isfinite(moving).all() or min(moving) < THRESHOLD:
        return
    hashes = _hashes(chips, sorted(set(segment) | set(run)))
    if len(hashes) != len(set(segment) | set(run)):
        return
    name = ('CRITICAL_PERFECT', 'GREAT', 'GOOD')[grade]
    score = min(min(probs[run, grade]), min(glyph[run, grade]), np.min(center[:, :, grade]),
                min(rail[segment, track]), min(moving))
    item = _proposal(row, row['times'], run, name, score, 'optical_tail',
                     dict(rail=segment, strip=run), hashes, slide_shape=row['slide']['shape'],
                     **({'slide_text': name} if grade else {}))
    # A hidden cabinet can still print a BREAK judgement or a dropped
    # grade. Require the same grade in the timed hit, not just moving stars.
    matched = [k for k in run if hit[k, grade] >= THRESHOLD]
    item['explicit_grade'] = (len(matched) >= 2 and max(phase[matched, 1]) >= THRESHOLD
                              and (grade != 0 or row['kind'] == 'BREAK'))
    if gap >= .24 or item['explicit_grade']:
        return item


def _rail_end(reader, tiles, t, left, right, onset):
    """Require a moving rail *and its disappearance* near an independent hit."""
    ids = np.flatnonzero((t >= max(left, onset-.21)) & (t <= min(right, onset+.16)))
    if len(ids) < 5 or np.any(np.diff(t[ids]) > .057):
        return
    chips = _strip_chips(tiles[k] for k in ids)
    rail = reader.pair('rail', chips)
    runs = _runs(rail[:, 1] >= THRESHOLD, t[ids])
    if (not np.isfinite(rail).all() or np.max(rail[:, 2:]) >= THRESHOLD
            or len(runs) != 1 or len(runs[0]) < 3):
        return
    end = runs[0][-1]
    if (end+2 >= len(ids) or max(rail[end+1:, 1]) > .28
            or not -.045 <= onset-t[ids[end]] <= .082):
        return
    run = runs[0][-3:]
    moving = reader.pair('moving', sequence(chips)[run])[:, 1]
    if np.isfinite(moving).all() and min(moving) >= THRESHOLD:
        return ids[run].tolist()


def _tile_hashes(tiles, indices):
    # Use the exact same BGR, CHW representation as terminal().
    return _hashes(_strip_chips(tiles[k] for k in indices), range(len(indices)))


def _anchor(row, tiles, t, ids, hit, phase, k):
    """A local contact clock for excluding a competitor. Never a grade."""
    if (min(hit[k, 3], phase[k, 1]) < .90 or hit[k, 3] < .96
            or abs(t[k]-row['q']) > .092 or not 0 < k < len(t)-1
            or not .013 <= t[k]-t[k-1] <= .057 or not .013 <= t[k+1]-t[k] <= .057):
        return
    joint = (hit[:, 3] > .80) & (phase[:, 1] > .60)
    groups = _runs(joint & (t >= t[ids[0]]) & (t <= t[ids[-1]]), t)
    if len(groups) != 1 or len(groups[0]) > 4:
        return
    # A one-frame spike or a continuously lit lane is not a second clock.
    if (max(hit[k-1, 3], hit[k+1, 3]) < .80
            or not np.any((abs(t-t[k]) < .16) & (hit[:, 3] < .30))):
        return
    core = groups[0]
    stamps = t[core]
    hashes = _tile_hashes(tiles, core)
    if len(hashes) != len(core):
        return
    return dict(peak=float(t[k]), stamps=stamps.tolist(), hashes=hashes, samples=t.tolist())


def _distinct_peer(row, other, item, anchors):
    """Only a fully corroborated silent end may stand without a graded peer.

    Both oriented windows must contain both native peak times. The peer
    supplies a separate contact on its own side; do not lend it the grade.
    """
    i, j = row['i'], other['i']
    own, peer = anchors.get(i), anchors.get(j)
    if (not own or not peer or item['vote']['source'] != 'optical_arrival'
            or other.get('outside_frame') or other.get('rivals') or other['kind'] != 'SLIDE'
            or other.get('slide', {}).get('stack_ids') or other.get('sequence_trace', {}).get('tail_check')
            or other.get('r8_review', {}).get('reason') not in (None, 'outside_word_scope')
            or peer['samples'] != list(other.get('sample_times', ()))
            or own['peak'] not in peer['samples'] or peer['peak'] not in own['samples']
            or own['peak'] not in {item['times'][z-1] for z in item['vote']['track']}
            or peer['hashes'] & item['fingerprints'] or abs(own['peak']-peer['peak']) < .125):
        return False
    split = (other['q']+row['q'])/2
    if row['q'] < other['q']:
        return (item['end'] < split-.026 and peer['peak'] > split+.026
                and min(peer['stamps']) > item['end']+.055)
    return (item['start'] > split+.026 and peer['peak'] < split-.026
            and max(peer['stamps']) < item['start']-.055 and item['fresh'])


def _timed_ribbon(run, t, hit, phase, k, grade, onset, event, stage, region, band):
    """Use the second reader's local onset on an exceptionally clear arrival.

    Its whole-clip class may be split with blank over the 39-frame window.
    Require a strong independent clock and descent, never just a grade vote.
    """
    a, b = run[0], run[-1]
    peak = int(onset.argmax())
    if (grade.argmax() != 3 or not band[peak] or grade[3] < .50
            or max(grade[:3]) > .12 or min(abs(t[peak]-t[k]), abs(t[peak]-t[a])) > .040
            or onset[peak] < .24 or onset[region].sum() < .68
            or min(hit[k, 3], phase[k, 1]) < .98 or sum(hit[run, 3] >= .93) < 3
            or hit[a-1, 3] > .24 or hit[b+1, 3] > .24
            or not band[a-1] or not band[b+1] or phase[a-1, 0] < .75):
        return
    clock = np.flatnonzero(region & (stage[:, 1] > .68) & (event[:, 3] > .60))
    if (not set(clock).intersection(run)
            or not np.any(band & (t < t[a]) & (t > t[a]-.14) & (stage[:, 0] > .65))
            or not np.any(band & (t > t[k]) & (t < t[k]+.15) & (stage[:, 2] > .65))):
        return
    return sorted(set(clock.tolist()).intersection(run))


def silent_end(reader, row, tiles, probs, response, span, trace):
    """Joint arrival, never a grade from a moving arrow or a blank strip.

    Keep the trained 39-frame input. Partition its *outputs* by native time
    between successive endpoints, including neighbours from other batches.
    Only the final arbitration knows the display mode and all competing votes.
    """
    import tail_feedback

    if (not tail_feedback.eligible(row) or row.get('outside_frame') or row.get('rivals')
            or trace.get('_tail_candidate') or trace.get('tail_check')):
        return
    t, q = np.asarray(row['times']), row['q']
    hit, phase, glyph = response
    if (len(t) != 39 or len(np.unique(t)) < 23 or min(-span[0], span[1]) < .20
            or not all(np.isfinite(x).all() for x in (t, probs, hit, phase, glyph))
            or np.any(np.diff(t) < 0)):
        return
    left = q + max(-.36, span[0]/2+.008)
    right = q + min(.39, span[1]/2-.008)
    band = (t >= left) & (t <= right)
    ids = np.flatnonzero(band)
    if len(ids) < 5:
        return
    k = int(ids[np.argmax(hit[ids, 3]*phase[ids, 1])])
    # A remote repeated PTS or missing frame cannot supply evidence.
    # Restrict timing support to the uninterrupted segment around the hit,
    # retaining grade and competing pulse vetoes over the full original band.
    gaps = np.diff(t[ids])
    cuts = ids[1:][(gaps < .013) | (gaps > .057)]
    local = band.copy()
    for cut in cuts:
        if cut <= k:
            local[:cut] = False
        else:
            local[cut:] = False
    if local.sum() < 5:
        trace['end_check'] = dict(reason='discontinuous_pts')
        return
    check = trace['end_check'] = dict(peak=k+1, hit=round(float(hit[k, 3]), 4),
                                     phase=round(float(phase[k, 1]), 4))
    # Keep the local transition for auditing unresolved rows. These are
    # model outputs indexed into sample_times, never images or hashes.
    z = np.flatnonzero(abs(t-t[k]) <= .174)
    check['local'] = dict(first=int(z[0])+1, hit=hit[z, 3].astype(float).round(4).tolist(),
                          phase=phase[z, :3].astype(float).round(4).tolist())
    if trace.get('_ribbon') is not None:
        grade, onset, event, stage, word = trace['_ribbon']
        if all(np.isfinite(x).all() for x in trace['_ribbon']):
            check['local'].update(onset=onset[z].astype(float).round(4).tolist(),
                                  event=event[z, 3].astype(float).round(4).tolist(),
                                  stage=stage[z, :3].astype(float).round(4).tolist())
    if row['kind'] == 'BREAK':
        # A disappearance cannot distinguish JUST from a noncritical BREAK.
        check['reason'] = 'break_needs_grade'
        return
    check['reason'] = 'grade_conflict'
    if (np.max(probs[band, :3]) > .60 or np.max(glyph[band, :3]) > .46
            or np.max(hit[band, :3]) > .39):
        return
    if min(-span[0], span[1]) < .40:
        anchor = _anchor(row, tiles, t, ids, hit, phase, k)
        if anchor:
            reader.anchors[row['i']] = anchor
            check['anchor'] = anchor['peak']
    check['reason'] = 'no_unique_arrival'
    runs = _runs(hit[:, 3] > .60, t)
    runs = [run for run in runs if t[run[-1]] >= left and t[run[0]] <= right]
    if len(runs) != 1 or not 2 <= len(runs[0]) <= 6:
        return
    run = runs[0]
    a, b = run[0], run[-1]
    check['run'] = [a+1, b+1]
    if (not left < t[a] <= t[b] < right or k not in run or abs(t[k]-q) > .212
            or t[k]-t[a] > .067 or max(hit[run, 3]) < .77 or phase[k, 1] < .58
            or not local[run].all() or not 0 < a <= b < len(t)-1):
        return
    check['reason'] = 'no_reset'
    if (not np.any(local & (t < t[a]) & (t >= t[a]-.18) & (phase[:, 0] > .61))
            or not np.any(local & (t > t[k]) & (t <= t[k]+.20) & (phase[:, 2] > .65))
            or not np.any(local & (t > t[b]) & (hit[:, 3] < .30))):
        return
    check['reason'] = 'no_corroboration'
    tracks = dict(arrival=run)
    score = max(hit[run, 3])
    ribbon = trace.get('_ribbon')
    if ribbon is not None:
        grade, onset, event, stage, word = ribbon
        if (not all(np.isfinite(x).all() for x in ribbon) or max(grade[:3]) > .39
                or np.max(event[band, :3]) > .40 or np.max(word[band, :3]) > .45):
            check['reason'] = 'ribbon_conflict'
            return
        peak = int(onset.argmax())
        check.update(ribbon=round(float(grade[3]), 4), onset=peak+1)
        rel = t-t[peak]
        region = local & (abs(rel) < .071)
        joint = [z for z in run if event[z, 3] > .72]
        if (grade[3] >= .95 and abs(t[peak]-t[a]) <= .057 and local[peak]
                and onset[peak] >= .21 and onset[region].sum() >= .65
                and len(joint) >= 2 and max(event[joint, 3]*stage[joint, 1]) >= .735
                and np.any(local & (rel < 0) & (rel > -.18) & (stage[:, 0] > .55))
                and np.any(local & (rel > 0) & (rel < .18) & (stage[:, 2] > .55))):
            tracks['ribbon'] = joint
            score = min(score, grade[3], max(event[joint, 3]))
        elif grade[3] >= .90 and abs(t[peak]-t[a]) > .088:
            return
        else:
            clock = _timed_ribbon(run, t, hit, phase, k, grade, onset, event, stage, region, local)
            if clock:
                tracks['ribbon_onset'] = clock
                score = min(score, phase[k, 1], max(event[clock, 3]))
    if 'ribbon' not in tracks and 'ribbon_onset' not in tracks:
        if (score < .968 or sum(hit[run, 3] > .81) < 2 or phase[k, 1] < .80
                or abs(t[k]-q) > .158):
            return
        valid = np.flatnonzero(local)
        rail = _rail_end(reader, tiles, t, t[valid[0]], t[valid[-1]], t[a])
        if not rail:
            return
        tracks['rail'] = rail
        score = min(score, THRESHOLD)
    # The isolated strip inspector skips dense lanes. Check their small
    # printed words here too, including FAST/LATE-only and TOO LATE.
    if min(-span[0], span[1]) < .40:
        import cv2
        wifi = row['slide']['shape'] == 'wifi'
        if any(tail_feedback._read(cv2, tiles[z], wifi) is not None for z in ids):
            check['reason'] = 'printed_strip'
            return
    used = sorted({z for track in tracks.values() for z in track})
    hashes = _tile_hashes(tiles, used)
    if len(hashes) != len(used):
        check['reason'] = 'repeated_frames'
        return
    check['reason'] = 'candidate'
    item = _proposal(row, row['times'], run, 'NORMAL', score, 'optical_arrival',
                     tracks, hashes, slide_shape=row['slide']['shape'])
    item['fresh'] = bool(local[a-1] and hit[a-1, 3] < .30)
    return item


def resolve(job, proposals, conflicts, anchors=None, *, panels=None):
    """Commit after base decisions, R8, second view, clipping and duplicate guards.

    Compare complete time intervals, including the motion before a strip, even
    when the corresponding notes were decoded in different batches.
    """
    from sight import duplicate_time
    display = job.get('judge_display', 'auto')
    hidden = job.get('sampling', {}).get('hidden_letters', False)
    keys = defaultdict(list)
    clean, partners, rejected = {}, {}, {}
    yellow = {}
    for row in job['rows']:
        keys[row['label']].append(row)
    for row in job['rows']:
        i = row['i']
        item = proposals.get(i)
        if not item:
            continue
        prev = job['final'][i]
        if prev['grade'] != 'UNCERTAIN':
            if panels and i in panels:
                panels[i]['resolve'] = 'already_decided'
            continue
        trace = row.get('sequence_trace', {})
        tail = 'slide' in row
        if item['vote']['source'] == 'optical_green':
            yellow[i] = _previous_yellow(row, keys[row['label']], job['final'], item)
            if yellow[i] is None:
                rejected[i] = 'unverified_previous'
                continue
        conflict = None
        if i in conflicts:
            conflict = 'earlier_conflict'
        elif item['prior'] != prev:
            conflict = 'prior_changed'
        elif row.get('outside_frame'):
            conflict = 'outside_frame'
        elif row.get('rivals') or row.get('slide', {}).get('stack_ids'):
            conflict = 'rivals'
        elif trace.get('key_word_conflict') or trace.get('flat_before_key') or trace.get('new_hit'):
            conflict = 'sequence_conflict'
        elif (row.get('r8_review', {}).get('reason') not in (None, 'no_strict_pair', 'outside_word_scope')
              and not (i in yellow and row['r8_review']['reason'] == 'same_key_overlap')):
            conflict = 'r8_conflict'
        if conflict:
            if panels and i in panels:
                panels[i]['resolve_reason'] = conflict
            rejected[i] = 'conflicting_evidence'
            continue
        if tail:
            silent = item['vote']['source'] == 'optical_arrival'
            if silent:
                if not (display == 'fast_late' or (display == 'auto' and hidden)):
                    continue
            elif (display == 'fast_late' or hidden) and not item.get('explicit_grade'):
                continue
            if trace.get('tail_check'):
                continue
        elif display != 'fast_late' and not (display == 'auto' and hidden):
            if panels and i in panels:
                panels[i]['resolve'] = 'display_mode'
            continue
        samples = row.get('sample_times', [])
        if list(samples[:len(item['times'])]) != item['times']:
            rejected[i] = 'changed_samples'
            continue
        clean[i] = item
    for lane in keys.values():
        lane.sort(key=lambda row: row['q'])
        for row in lane:
            i = row['i']
            if i not in clean:
                continue
            item = clean[i]
            for other in lane:
                j = other['i']
                delta = other['q']-row['q']
                if i == j or abs(delta) > 1.65:
                    continue
                tail = 'slide' in row
                both = tail and 'slide' in other
                if not both and abs(delta) < .18 and j != yellow.get(i):
                    rejected[i] = 'nearby_contact'
                if both and abs(delta) < .40:
                    # This narrow exception is for an unresolved peer only.
                    # A rejected, clipped or already assigned peer cannot qualify.
                    separate = (j not in proposals and j not in conflicts
                                and job['final'][j]['grade'] == 'UNCERTAIN'
                                and other.get('sequence_trace', {}).get('end_check', {}).get('reason')
                                in ('no_unique_arrival', 'no_reset', 'no_corroboration')
                                and _distinct_peer(row, other, item, anchors or {}))
                    if separate:
                        item['vote'].setdefault('peer_clocks', []).append(
                            dict(noteId=j, peak=anchors[j]['peak']))
                    else:
                        partners.setdefault(i, set()).add(j)
                if j in clean:
                    peer = clean[j]
                    if (item['fingerprints'] & peer['fingerprints'] or
                            round(max(item['start'], peer['start']) - min(item['end'], peer['end']), 9) <= .045
                            or duplicate_time(item['vote']['onset'], peer['vote']['onset'])):
                        rejected[i] = 'shared_evidence'
                    continue
                prior = job['final'][j]
                if prior['grade'] == 'UNCERTAIN':
                    continue
                stamps = other.get('sample_times') or other.get('times', ())
                used = [prior[k] for k in ('onset', 'evidence_time') if prior.get(k) is not None]
                indices = prior.get('track') or [prior.get('frame', 0)]
                used += [stamps[k-1] for k in indices if k is not None and 1 <= k <= len(stamps)]
                if used and (round(item['start']-max(used), 9) <= .045 and round(min(used)-item['end'], 9) <= .045
                             or duplicate_time(min(used), item['vote']['onset'])):
                    rejected[i] = 'already_assigned'
    # All other close neighbours still require a complete graded pair.
    # Propagate conflicts within that connected group across batches.
    visited = set()
    for i in partners:
        if i in visited:
            continue
        group, pending = set(), [i]
        while pending:
            j = pending.pop()
            if j not in group:
                group.add(j)
                pending.extend(partners.get(j, ()))
        visited.update(group)
        if not group.issubset(clean):
            reason = 'missing_peer'
        elif len(group) > 2 and any(clean[j]['vote']['source'] != 'optical_arrival' for j in group):
            reason = 'ambiguous_pair'
        elif group.intersection(rejected):
            reason = 'ambiguous_pair'
        else:
            continue
        for j in group.intersection(clean):
            rejected.setdefault(j, reason)
    accepted = {i: dict(item['vote'], optical_times=item['proof'],
                        prior_reason=item['prior'].get('reason', ''))
                for i, item in clean.items() if i not in rejected}
    return accepted, {**conflicts, **rejected}
