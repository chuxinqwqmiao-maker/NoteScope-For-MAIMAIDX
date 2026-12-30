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


def pink(row, chips, scores, times, span, feedback, rim, signals):
    """A timed, fresh face effect AND independent lamp AND the existing grade reader.

    The four R16 hue/veto outputs are already combined by minimum. The
    per-key lamp reader sees only the physical bezel. FAST/LATE alone and
    every incomplete combination are ineligible for a new grade.
    """
    if (feedback is None or rim is None or len(times) != 13 or 'slide' in row
            or row['kind'] not in ('TAP', 'BREAK') or row.get('rivals') or row.get('nearby')
            or min(-span[0], span[1]) < .285 or row.get('outside_frame')):
        return
    trace = row['sequence_trace']
    if trace['votes'][5] < .75 or any(h.get('ambiguous') or h.get('score', 0) >= .62
                                       for h in signals):
        return
    vote, color, _, active, timing = feedback
    (light, change, hue), pixels = rim
    if vote[2] < .975 or not all(np.isfinite(x).all() for x in
            (vote, color, active, timing, light, change, hue, times, scores)):
        return
    t = np.asarray(times)
    if np.any(np.diff(t) <= 0):
        return
    q = row['q']
    left, right = q+max(-.107, span[0]/2+.015), q+min(.27, span[1]/2-.015)
    window = (t >= left) & (t <= right)
    face = _pulse(scores[:, 1] >= THRESHOLD, t, left, right)
    if not face or t[face[-1]] < q or t[face[0]] > q+.115:
        return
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
        return 'direction_conflict' if readings else None
    direction = readings[0]
    arrow = _pulse(timing[:, direction] >= THRESHOLD, t, left, right)
    lamp = _pulse(light[:, 1] >= THRESHOLD, t, left, right)
    if (not arrow or not lamp or not _pink_light(pixels, lamp)
            or min(hue[lamp, 1]) < .75
            or change[lamp[:2], 1].max() < THRESHOLD or timing[arrow, direction].max() <= .97
            or min(color[face, 1]) < THRESHOLD or min(active[face, 1]) < THRESHOLD):
        return
    common = sorted(set(arrow) & set(lamp) & set(face))
    if (len(common) < 2 or t[common[-1]]-t[common[0]] < .026
            or abs(t[face[0]]-t[arrow[0]]) > .058 or abs(t[face[0]]-t[lamp[0]]) > .058
            or (direction == 1 and t[face[0]] > q+.08) or (direction == 2 and t[face[0]] < q-.04)):
        return
    screen, bezel = _hashes(chips, face), _hashes(pixels, lamp)
    if len(screen) != len(face) or len(bezel) != len(lamp):
        return
    confidence = min(vote[2], min(scores[face, 1]), min(light[lamp, 1]),
                     min(timing[arrow, direction]), min(color[face, 1]), min(active[face, 1]))
    return _proposal(row, times, face, 'GREAT', confidence, 'optical_pink',
                     dict(face=face, lamp=lamp, direction=arrow), screen | bezel,
                     effect='pink', direction=('FAST', 'LATE')[direction-1])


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
            or gap < .240 or (not paired and row['kind'] != 'BREAK')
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
    chips = np.stack([cv2.resize(np.asarray(tile), (108, 48), interpolation=cv2.INTER_AREA)
                      [:, :, ::-1] for tile in tiles]).transpose(0, 3, 1, 2)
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
    return _proposal(row, row['times'], run, name, score, 'optical_tail',
                     dict(rail=segment, strip=run), hashes, slide_shape=row['slide']['shape'],
                     **({'slide_text': name} if grade else {}))


def resolve(job, proposals, conflicts):
    """Commit after base decisions, R8, second view, clipping and duplicate guards.

    Compare complete time intervals, including the motion before a strip, even
    when the corresponding notes were decoded in different batches.
    """
    display = job.get('judge_display', 'auto')
    hidden = job.get('sampling', {}).get('hidden_letters', False)
    keys = defaultdict(list)
    clean, partners, rejected = {}, {}, {}
    for row in job['rows']:
        keys[row['label']].append(row)
    for row in job['rows']:
        i = row['i']
        item = proposals.get(i)
        if not item:
            continue
        prev = job['final'][i]
        if prev['grade'] != 'UNCERTAIN':
            continue
        trace = row.get('sequence_trace', {})
        tail = 'slide' in row
        if (i in conflicts or item['prior'] != prev or row.get('outside_frame') or row.get('rivals')
                or row.get('slide', {}).get('stack_ids') or trace.get('key_word_conflict')
                or trace.get('flat_before_key') or trace.get('new_hit')
                or row.get('r8_review', {}).get('reason') not in
                (None, 'no_strict_pair', 'outside_word_scope')):
            rejected[i] = 'conflicting_evidence'
            continue
        if tail:
            if hidden or display == 'fast_late' or trace.get('tail_check'):
                continue
        elif display != 'fast_late' and not (display == 'auto' and hidden):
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
                if not both and abs(delta) < .18:
                    rejected[i] = 'nearby_contact'
                if both and abs(delta) < .40:
                    partners.setdefault(i, set()).add(j)
                if j in clean:
                    peer = clean[j]
                    if (item['fingerprints'] & peer['fingerprints'] or
                            max(item['start'], peer['start']) <= min(item['end'], peer['end'])+.045
                            or abs(item['vote']['onset']-peer['vote']['onset']) < .088):
                        rejected[i] = 'shared_evidence'
                    continue
                prior = job['final'][j]
                if prior['grade'] == 'UNCERTAIN':
                    continue
                stamps = other.get('sample_times') or other.get('times', ())
                used = [prior[k] for k in ('onset', 'evidence_time') if prior.get(k) is not None]
                indices = prior.get('track') or [prior.get('frame', 0)]
                used += [stamps[k-1] for k in indices if k is not None and 1 <= k <= len(stamps)]
                if used and (max(used) >= item['start']-.045 and min(used) <= item['end']+.045
                             or abs(min(used)-item['vote']['onset']) < .088):
                    rejected[i] = 'already_assigned'
    # A nearby same-key tail requires its own complete second track, not
    # just the lack of a competing grade. Never reopen an existing decision.
    for i, peers in partners.items():
        if len(peers) != 1 or any(j not in clean or partners.get(j) != {i} for j in peers):
            rejected[i] = 'missing_peer'
    for i, peers in partners.items():
        if any(j in rejected for j in peers):
            rejected[i] = 'ambiguous_pair'
    accepted = {i: dict(item['vote'], optical_times=item['proof'],
                        prior_reason=item['prior'].get('reason', ''))
                for i, item in clean.items() if i not in rejected}
    return accepted, {**conflicts, **rejected}
