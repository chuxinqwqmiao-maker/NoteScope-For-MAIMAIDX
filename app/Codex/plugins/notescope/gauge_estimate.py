"""A counter-only cross-check independent of any final result or top reading.

Keep matched hits fixed. The one-to-one matching is an estimate, never a label.
The outer interval allows every feasible type allocation; the adjusted ceiling
uses the smallest loss over all distinct candidate assignments. BREAK subgrades span
their full legal costs, not a grade chosen to fit the known percentage.
"""
import bisect
from collections import Counter

import core
from gauge_review import GRADES


def _pair(costs):
    """Shortest augmenting paths for a sparse rectangular assignment."""
    mate={}
    for i in range(len(costs)):
        dist={i:0.}
        prev={}
        queue=[i]
        best=None
        while queue:
            key=queue.pop(0)
            for j,value in costs[key].items():
                here=dist[key]+value
                if j not in mate:
                    if best is None or here<best[0]:best=(here,key,j)
                    continue
                old=mate[j]
                nxt=here-costs[old][j]
                if nxt<dist.get(old,float('inf'))-1e-10:
                    dist[old]=nxt
                    prev[old]=(key,j)
                    if old not in queue:queue.append(old)
        if best is None:return
        _,key,j=best
        while True:
            mate[j]=key
            if key==i:break
            key,j=prev[key]
    return [j for j,i in sorted(mate.items(),key=lambda a:a[1])]


def _stable_cuts(rows,points,trace,delay,prices):
    """A reset requires a sustained reading and a full, stable rim count.

    Selection never uses a final result, the result table or possible subgrades.
    Do not reset in the middle of an unresolved boundary or at the last note.
    """
    stamps=[v['q'] for v in rows]
    columns={g:[] for g in GRADES}
    for item in points:
        for g,n in item['counts'].items():columns[g].append((item['t'],n))
    cuts=[]
    for item in trace:
        a,b=item['t'],item.get('until',item['t'])
        if a<=stamps[0] or b>=stamps[-1] or b-a<.24:continue
        t=(a+b)/2
        n=bisect.bisect_left(stamps,t-delay-.30)
        if not n or n!=bisect.bisect_right(stamps,t-delay+.18):continue
        # Bound the number judged with the last and next *observations*;
        # never fill a missing counter with an inferred or final value.
        lo=hi=0
        for series in columns.values():
            l=bisect.bisect_left(series,(t-.04,-1))-1
            h=bisect.bisect_right(series,(t+.04,float('inf')))
            if l<0 or h==len(series):break
            lo+=series[l][1]
            hi+=series[h][1]
        else:
            if lo!=hi or lo!=n:continue
            progress,known=prices[n]
            val=item['value']/10000
            if val>progress-known+.000105:continue
            loss=progress-val
            if cuts and loss<cuts[-1]['loss']-.000105:continue
            cuts.append(dict(t=round(t,6),n=n,score=val,loss=round(loss,7)))
    return cuts


def _floor(steps,available,info):
    # Couple all columns and simultaneous hits. Two counter increments cannot
    # spend the same key. Only the aggregate minimum goes into the estimate.
    slots=[]
    edges=0
    for s in steps:
        cost={i:core.cost(info,available[i],s['grade'])[0] for i in s['note_ids'] if i in available}
        edges+=len(cost)*s['difference']
        if edges>10000 or len(slots)+s['difference']>128:return
        slots.extend([cost]*s['difference'])
    assigned=_pair(slots)
    if assigned is not None:return sum(s[j] for s,j in zip(slots,assigned))


def _closed_tail(info,rows,points,cuts):
    """Intersect several truncated readings only when every later hit is CP.

    The five independently measured end counts must sum to the chart size.
    Nothing here reads a final percentage, an assigned final rank or a board.
    """
    if len(cuts)<3:return
    last={}
    for row in points:last.update(row['counts'])
    if len(last)!=len(GRADES) or sum(last.values())!=len(rows):return
    total=info['weight']
    breaks=max(1,info['counts']['BREAK'])
    divisor=total*breaks
    weights=dict(zip(core.KINDS,core.WEIGHTS))
    tail=[0]*(len(rows)+1)
    for i in reversed(range(len(rows))):
        name=rows[i]['kind']
        tail[i]=tail[i+1]+1000000*weights[name]*breaks+(10000*total if name=='BREAK' else 0)
    limits=[]
    evidence=[]
    seen=set()
    for cut in reversed(cuts):
        n=cut['n']
        if n in seen:continue
        if any(r['grade'] for r in rows[n:]):break
        before={}
        for item in points:
            if item['t']>=cut['t']-.04:break
            before.update(item['counts'])
        if any(before.get(g)!=last[g] for g in GRADES[1:]):break
        if last[GRADES[0]]-before.get(GRADES[0],-1)!=len(rows)-n:break
        seen.add(n)
        limits.append(round(cut['score']*10000)*divisor+tail[n])
        if len(evidence)<3:
            evidence.append(dict(t=cut['t'],through=n,score=cut['score']))
    if len(limits)<3 or cuts[-1]['n'] not in seen:return
    # Lower bound inclusive, upper bound exclusive. One displayed unit
    # is 0.0001 percent. Do not round an optimistic estimate to the nearest.
    low,high=max(limits),min(limits)+divisor
    if low>=high:return
    return dict(checkpoints=len(limits),through=max(seen),remaining_cp=len(rows)-max(seen),
                readings=evidence[::-1],
                display_range=[(low//divisor)/10000,((high-1)//divisor)/10000],
                upper_exclusive=round(high/(divisor*10000),9))


def estimate(info,rows,points,intervals,prediction,trace,delay):
    """Optimistic ceiling from the model plus rim. No final grade/score input."""
    first,last,seen={},{},{}
    for point in points:
        for g,n in point['counts'].items():
            first.setdefault(g,n)
            last[g]=n
            seen[g]=point['t']
    def skip(why):return dict(status='inconclusive',reason=why)
    if not rows or not prediction:return skip('当前片段缺少完整起点')
    if any(first.get(g)!=0 for g in GRADES[2:]):return skip('没有三档清零读数')
    rows=sorted(rows,key=lambda r:r['q'])
    if min(seen[g] for g in GRADES[2:])<rows[-1]['q']:
        return skip('圆屏最后读数早于谱面结束')
    known=Counter(r['grade'] for r in rows if r['grade'])
    steps=[s for s in intervals if s['grade'] in GRADES[2:] and s['difference']]
    if any(s['difference']<0 for s in steps):
        return skip('反向冲突未解，保留逐段差额')
    if any(sum(s['difference'] for s in steps if s['grade']==g)+known[g]!=last[g]
           for g in GRADES[2:]):
        return skip('存在未匹配的已记判定')
    if not steps:return skip('未发现额外的 GREAT、GOOD 或 MISS')
    available={r['i']:r['kind'] for r in rows if not r['grade']}
    minimum=_floor(steps,available,info)
    if minimum is None:return skip('无法一对一核对全部增量')
    ceiling=prediction[1]-minimum
    if ceiling<0:return skip('计数差额超过可得分值')
    out=dict(status='estimate',count=sum(s['difference'] for s in steps),
             min_extra_loss=round(minimum,7),counter_ceiling=round(ceiling,7),
             note_edits=0)
    prices=[(0.,0.)]
    for r in rows:
        weight,loss=prices[-1]
        prices.append((weight+r['gain'],loss+r['loss'][0]))
    cuts=_stable_cuts(rows,points,trace,delay,prices)
    out['stable_cuts']=len(cuts)
    if not cuts:return out
    cut=cuts[-1]
    after=[s for s in steps if s['observed_window'][0]>=cut['t']]
    if any(s['observed_window'][0]<cut['t']<s['observed_window'][1] for s in steps):
        return out
    available={r['i']:r['kind'] for r in rows[cut['n']:] if not r['grade']}
    extra=_floor(after,available,info)
    if extra is None:return out
    progress,recorded=prices[cut['n']]
    # Rebase on the last eligible intermediate reading. A truncated display
    # can hide up to one unit in the fourth decimal place.
    base=cut['score']+.0001+prices[-1][0]-progress-(prices[-1][1]-recorded)
    if base<extra:return out
    out.update(last_cut=cut,subsequent=sum(s['difference'] for s in after),
               subsequent_min_loss=round(extra,7),
               anchored_ceiling=round(min(ceiling,base-extra),7))
    if not after:
        closed=_closed_tail(info,rows,points,cuts)
        if closed and closed['display_range'][0]<=ceiling+.0000001:
            out['closed_tail']=closed
            out['anchored_ceiling']=min(out['anchored_ceiling'],closed['display_range'][1])
    return out
