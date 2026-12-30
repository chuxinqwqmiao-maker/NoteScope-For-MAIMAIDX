"""Reconcile an increasing achievement gauge and the five rim counters.

All outputs are aggregate measurements or requests to re-open visual evidence.
The projection never writes a judgement and never uses elapsed-song fractions.
"""
import bisect
import math
from collections import Counter
from fractions import Fraction

import core

GRADES = ('CRITICAL_PERFECT', 'PERFECT', 'GREAT', 'GOOD', 'MISS')
MODES = ('decrement', 'accumulate')
OPTIONS = ('actual', 'score_source', 'whole_chart', 'baseline', 'delay',
           'score_mode', 'counter_points', 'result_table')
EPS = .000105  # Difference of two four-place, truncated percentage readings.


def mode(value):
    if value not in MODES:
        raise ValueError('score_mode 只能是 decrement 或 accumulate')
    return value


def grade(g):
    return {'P1': 'PERFECT', 'P2': 'PERFECT', 'G1': 'GREAT',
            'G2': 'GREAT', 'G3': 'GREAT'}.get(g, g)


def maximum(info, kind):
    # A complete miss forfeits both the note's base value and its BREAK bonus.
    return core.cost(info, kind, 'MISS')[0]


def checked_counts(rows, window, count):
    """Absent columns stay unknown. Never turn an unreadable digit into zero."""
    if not isinstance(rows, (list, tuple)):
        raise ValueError('计数检查点应为数组')
    seen = {}
    out = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('计数检查点格式错误')
        t, values = row.get('t'), row.get('counts')
        if (type(t) not in (float, int) or not window[0] <= t <= window[1]
                or out and t <= out[-1]['t']):
            raise ValueError('计数时刻应在视频区间内，按时间严格递增')
        if not isinstance(values, dict) or not values or not set(values) <= set(GRADES):
            raise ValueError('只填写本帧能看清的五档累计判定数')
        for g, v in values.items():
            if type(v) != int or not seen.get(g, 0) <= v <= count:
                raise ValueError('各档累计判定数须为非递减整数，且不能超过谱面总数')
        seen.update(values)
        if sum(seen.values()) > count:
            raise ValueError('累计判定总数超过谱面总数')
        out.append(dict(t=t, counts=dict(values)))
    return out


def finish_table(info, rows, actual=None):
    """Enumerate aggregate BREAK subgrades using exact score units.

    A display value n means n <= true percentage * 10000 < n+1.
    Combinations never identify which individual BREAK has each subgrade.
    """
    if (not isinstance(rows, list) or len(rows) != len(core.KINDS)
            or any(not isinstance(r, list) or len(r) != len(GRADES)
                   or any(type(k) != int or k < 0 for k in r) for r in rows)):
        raise ValueError('结算表应为五行五列非负整数')
    if [sum(r) for r in rows] != [info['counts'][k] for k in core.KINDS]:
        raise ValueError('结算表与谱面各类型颗数不符')
    counts = dict(zip(GRADES, map(sum, zip(*rows))))
    losses = sum(counts[g] for g in GRADES[2:]) + rows[-1][1]
    by_type = {k: sum(v[2:]) + (v[1] if k == 'BREAK' else 0)
               for k, v in zip(core.KINDS, rows)}
    result = dict(counts=counts, losses=losses, by_type=by_type, rows=rows,
                  break_perfect=rows[-1][1], status='unverified')
    if actual is None or not info['weight']:
        return result
    unit = Fraction(100, info['weight'])
    loss = sum(unit * w * Fraction(2*r[2] + 5*r[3] + 10*r[4], 10)
               for w, r in zip(core.WEIGHTS[:-1], rows[:-1]))
    b = info['counts']['BREAK']
    _, p, g, good, miss = rows[-1]
    top = 101 if b else 100
    if b:
        loss += unit * (g + 3*good + 5*miss) + Fraction(5*p + 12*g + 14*good + 20*miss, 20*b)
    low = Fraction(round(actual * 10000), 10000)
    high = low + Fraction(1, 10000)
    solutions = []
    total = 0
    # A G2 costs one additional unit, a G3 one and a half.
    # Solve for the number of P2s analytically, then count valid G2/G3 pairs.
    for extra in range(3*g + 1):
        remaining = top - loss - extra * unit / 2
        if not b:
            first, last = 0, 0 if low <= remaining < high else -1
        else:
            first = max(0, math.floor((remaining - high) * 4*b) + 1)
            last = min(p, math.floor((remaining - low) * 4*b))
        if last < first:
            continue
        begin, end = max(0, extra - 2*g), extra // 3
        begin += (extra - begin) % 2
        if end < begin:
            continue
        total += ((end - begin)//2 + 1) * (last - first + 1)
        for p2 in range(first, min(last + 1, first + 64 - len(solutions))):
            for g3 in range(begin, min(end + 1, begin + 2*(64 - len(solutions))), 2):
                g2 = (extra - 3*g3) // 2
                solutions.append(dict(P1=p-p2, P2=p2, G1=g-g2-g3, G2=g2, G3=g3))
    result.update(status='consistent' if total else 'mismatch',
                  possibilities=total, examples=solutions)
    return result

def _notes(p, info):
    events = {e['noteId']: e for e in p['events'] if e.get('noteId') and not e.get('pending')}
    start, end = p.get('window', (0, p['duration']))
    rows = []
    for i, note in enumerate(p['notes'], 1):
        q = core.judgement_time(p, note)
        if not start <= q < end:
            continue
        kind = note['type'].upper()
        e = events.get(i, {})
        g = e.get('grade')
        mx = maximum(info, kind)
        tail = note.get('part') == '滑尾' or note['type'] == 'slide'
        if tail and grade(g) == 'PERFECT':
            g = None
        loss = core.cost(info, kind, g, tail=tail) or [0., 0.]
        hit = e.get('feedback_time')
        if type(hit) in (int, float) and start <= hit < end:
            left, right = hit - .055, hit + .055
        else:
            left, right = (q - .45, q + .80) if tail else (q - .12, q + .30)
        rows.append(dict(i=i, q=q, kind=kind, tail=tail, grade=grade(g), gain=mx,
                         hit=hit if type(hit) in (float,int) and start<=hit<end else q,
                         loss=loss, left=left, right=right))
    return rows


def _boundary(rows, at, start, end):
    if at <= start:
        return set(), set()
    if at >= end:
        return {r['i'] for r in rows}, set()
    sure, edge = set(), set()
    for r in rows:
        if r['right'] <= at:
            sure.add(r['i'])
        elif r['left'] <= at:
            edge.add(r['i'])
    return sure, edge


def _nearest(read, bounds):
    return round(read - min(bounds[1], max(read, bounds[0])), 7)


def projection(p, info, trace, initial, delay, whole):
    """Predict 0+ from chart weights. Keep uncertain boundary orders as ranges."""
    start, end = p.get('window', (0, p['duration']))
    rows = _notes(p, info)
    lookup = {r['i']: r for r in rows}
    groups = list(core.break_adjustments(p['events'], core.cost(info, 'BREAK', 'PERFECT')))
    times = []
    for a in trace:
        if times and a['value'] < times[-1][1]:
            raise ValueError('0% 起加读数不能下降')
        for t in dict.fromkeys((a['t'], a.get('until', a['t']))):
            if not start <= t <= end or times and t <= times[-1][0]:
                raise ValueError('累加检查点应在片段内并按时间严格递增')
            if type(a['value']) != int or not 0 <= a['value'] <= 1010000:
                raise ValueError('累加达成率超出范围')
            times.append((t, a['value']/10000))
    # Keep unassigned observations out of the note-level projection.
    def totals(sure, edge):
        mx = sum(lookup[i]['gain'] for i in sure)
        added = sum(lookup[i]['gain'] for i in edge)
        lo = sum(lookup[i]['loss'][0] for i in sure)
        hi = sum(lookup[i]['loss'][1] for i in sure)
        for ids, increase, decrease in groups:
            if sure.issuperset(ids):
                lo += increase
                hi -= decrease
        upper = mx - lo + added - sum(lookup[i]['loss'][0] for i in edge)
        return (mx-hi, upper), (lo, hi), (mx, mx+added)
    intervals, samples = [], []
    previous = None
    for t, score in times:
        # Only verified endpoints have exact membership. Never round a chord
        # to a single note or infer how many notes have passed from duration.
        at = t if t in (start, end) else t-delay
        sure, edge = _boundary(rows, at, start if whole else -math.inf, end if whole else math.inf)
        if t == start:
            sure, edge = set(), set()
        if t == end:
            sure, edge = set(lookup), set()
        predicted = difference = None
        if initial is not None:
            gain = totals(sure, edge)[0]
            predicted = [round(initial + a, 7) for a in gain]
            difference = _nearest(score, predicted)
        samples.append(dict(t=t, score=score, confirmed_count=len(sure), boundary_count=len(edge),
                            predicted=predicted, difference=difference))
        if previous:
            t0, s0, prev, margin = previous
            fixed = sure - prev - margin
            uncertain = (sure | edge) - prev - fixed
            gain, losses, possible = totals(fixed, uncertain)
            observed = score-s0
            delta = _nearest(observed, gain)
            ids = sorted(fixed | uncertain)
            intervals.append(dict(at=t, window=[max(start, t0-delay-.30), min(end, t-delay+.12)],
                observed_window=[t0,t], before=s0, after=score, source='accumulate',
                observed=round(max(0., possible[0]-observed), 7),
                measured_gain=round(observed, 7), expected_gain=[round(v,7) for v in gain],
                loss_range=[round(max(0., v-observed), 7) for v in possible],
                bounds=[round(v,7) for v in losses], difference=-delta,
                boundary_count=len(uncertain), note_ids=ids,
                matched=[i for i in ids if lookup[i]['grade']]))
        previous = t, score, sure, edge
    return samples, intervals

def _assign(events, steps):
    """Align ordered observations once, allowing several hits on a single frame.

    Expand only the measured increment, never all combinations of note grades.
    A missing column leaves an interval, not a transition at an invented time.
    """
    import numpy as np
    if not events or not steps:
        return set()
    slots = np.repeat(np.arange(len(steps)), [s['observed'] for s in steps])
    if not len(slots):
        return set()
    lower, upper = np.array([s['observed_window'] for s in steps])[slots].T
    # The minimum-cost increasing subsequence may leave a predicted observation
    # unmatched. Do not move unrelated hits across a long blank span.
    history = []
    best = np.zeros(len(slots)+1)
    best[1:] = 1e9
    for event in events:
        when = event['hit']
        cost = np.maximum(0., np.maximum(lower-when+.01, when-upper))
        # A blurred digit can remain unchanged for several frames. Keep a
        # short clock discrepancy visible rather than duplicating an event.
        delta = np.where(cost<=.35,cost,1.e9)
        # State k means the last match used slot k-1, or no matches at k=0.
        prefix = np.minimum.accumulate(best)
        take = np.maximum.accumulate(np.where(best==prefix, np.arange(len(best)), 0))
        new = best + .36
        cand = prefix[:-1] + delta
        use = cand < new[1:]
        history.append(np.where(use,take[:-1],-1).astype(np.int32))
        new[1:] = np.minimum(cand,new[1:])
        best = new
    at = int(best.argmin())
    used = set()
    for row,back in zip(reversed(events), reversed(history)):
        if at and back[at-1]>=0:
            steps[slots[at-1]]['matched'].append(row['i'])
            delta = max(0.,lower[at-1]-row['hit'],row['hit']-upper[at-1])
            if delta>.12:
                steps[slots[at-1]].setdefault('clock_offsets',[]).append(
                    dict(note_id=row['i'],seconds=round(float(delta),5)))
            used.add(row['i'])
            at = int(back[at-1])
    return used


def counter_windows(p, info, points):
    """Compare changes at the rim with the same grade on the gameplay clock."""
    rows = _notes(p, info)
    order = sorted(rows, key=lambda r:r['q'])
    times = [r['q'] for r in order]
    start, end = p.get('window', (0, p['duration']))
    pending = {e.get('noteId') for e in p['events'] if e.get('pending')}
    pending.update(p.get('model_review',{}).get('uncertain',()))
    intervals = []
    for g in GRADES[1:]:
        runs = []
        for point in points:
            n = point['counts'].get(g)
            if n is None:continue
            if runs and runs[-1][0]==n:
                runs[-1][2]=point['t']
            else:
                runs.append([n,point['t'],point['t']])
        if not runs:continue
        steps = []
        for (before,_,left),(after,right,_) in zip(runs,runs[1:]):
            steps.append(dict(source='counter', grade=g, unit='notes',
                observed_window=[left,right], before=before, after=after,
                observed=after-before, matched=[], at=right))
        known = sorted([r for r in rows if r['grade']==g and
                        runs[0][1]-.08<=r['hit']<=runs[-1][2]+.08],key=lambda r:r['hit'])
        used = _assign(known, steps)
        for item in steps:
            a,b = item['observed_window']
            nearby = order[bisect.bisect_left(times,a-.90):bisect.bisect_right(times,b+.55)]
            possible = [r for r in nearby if r['right']>a-.075 and r['left']<=b+.035]
            # A PERFECT on a mixed interval can be a zero-cost ordinary P.
            if g=='PERFECT' and (not possible or any(r['kind']!='BREAK' or r['tail'] for r in possible)):
                continue
            unmarked = [r['i'] for r in possible if not r['grade']]
            uncertain = [i for i in unmarked if i in pending]
            n = len(item['matched'])
            item['matched'].reverse()
            item.update(window=[max(start,a-.8),min(end,b+.45)],
                        bounds=[n,n],difference=item['observed']-n,
                        note_ids=unmarked or [r['i'] for r in possible],
                        pending_ids=uncertain)
            intervals.append(item)
        # A positive claim inside a repeated counter plateau also needs review.
        # Count here only if the hit is clear of both boundary refreshes.
        for r in known:
            if r['i'] in used or g=='PERFECT':continue
            span = next(((n,a,b) for n,a,b in runs if a+.12<r['hit']<b-.12),None)
            if span is None:continue
            n,a,b = span
            intervals.append(dict(source='counter',grade=g,unit='notes',
                window=[max(a,r['hit']-.16),min(b,r['hit']+.16)],observed_window=[a,b],
                before=n,after=n,observed=0,matched=[r['i']],at=r['hit'],
                bounds=[1,1],difference=-1,note_ids=[r['i']]))
    return sorted(intervals,key=lambda a:a['at'])


def supplement(p, report, trace, mode_name, initial, counter_points, result_table):
    """Layer auxiliary checks onto the established 101-minus review contract."""
    info = core.summary(p)
    window = p.get('window', [0, p['duration']])
    if mode_name == 'accumulate':
        samples, intervals = projection(p, info, trace, initial, report['delay'], report['whole_chart'])
        report.update(score_mode=mode_name, start_reading=initial, samples=samples,
                      observations=len(samples), intervals=intervals,
                      conflicts=[r for r in intervals if abs(r['difference']) > EPS])
        if initial is not None and report['baseline'] is not None:
            report['maximum_window_gain'] = report['baseline'] - initial
        report['message'] += ' 0% 起加按已到判定时刻的谱面权重核对，边界不明时保留范围。'
    if counter_points:
        points = checked_counts(counter_points, window, info['total'])
        measures = counter_windows(p, info, points)
        report.update(counter_points=points, counter_intervals=measures)
        report['conflicts'].extend(r for r in measures if r['difference'])
        if report['whole_chart'] and all(e.get('noteId') for e in p['events']):
            import gauge_estimate
            report['counter_estimate']=gauge_estimate.estimate(
                info,_notes(p,info),points,measures,report['predicted'],
                trace if mode_name=='accumulate' else [],report['delay'])
            suffix=report['counter_estimate'].get('closed_tail')
            if suffix and report['actual'] is not None:
                a,b=suffix['display_range']
                if not a<=round(report['actual'],4)<=b:
                    report['needs_human']=True
                    report['message']+=' 末段计数推算与实机结算冲突，请复核原片。'
    if result_table is not None:
        result = finish_table(info, result_table, report['actual'] if report['whole_chart'] else None)
        if report['whole_chart'] and any(n > result['counts'][g] for v in report.get('counter_points', [])
               for g,n in v['counts'].items()):
            raise ValueError('圆屏累计计数超过结算表，请复核反光或遮挡')
        report['board'] = result
        if report['whole_chart']:
            tally = Counter((e.get('nt'), grade(e.get('grade'))) for e in p['events']
                            if not e.get('pending') and e.get('grade'))
            result['missing'] = {k: {g: n-tally[k,g] for g, n in zip(GRADES, row)
                                    if g in GRADES[2:] or (k == 'BREAK' and g == 'PERFECT')}
                                 for k, row in zip(core.KINDS, result_table)}
            report['counter'] = result['counts']
            if counter_points and report['actual'] is not None:
                # Independent evidence is never rewritten. This join is
                # conditional on the visible grade counts being correct.
                import gauge_fusion
                locked=any(not e.get('pending') and (not e.get('noteId') or
                           e.get('grade')!=grade(e.get('grade'))) for e in p['events'])
                if locked:
                    report['fusion']=dict(status='inconclusive',note_edits=0,
                        reason='已有单颗细判或未归属记录，保留原始约束')
                else:
                    report['fusion']=gauge_fusion.join(info,_notes(p,info),points,measures,
                        result,trace if mode_name=='accumulate' else [],window,report['actual'])
            report['needs_human'] |= (result['status'] == 'mismatch' or
                                      any(v for r in result['missing'].values() for v in r.values()))
    report['conflicts'].sort(key=lambda a: a['at'])
    report['first'] = next(iter(report['conflicts']), None)
    if report['conflicts']:
        report['needs_human'] = True
        if mode_name == 'accumulate' or counter_points:
            report['message'] += ' 局部读数与已识别判定有差异，请回看对应区间。'
    return report
