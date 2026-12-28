"""Cross-check DX achievement. No event is inferred from a score difference."""
import math, json, bisect
import slide_review
import core
import gauge_review as gauge

EPS=.000105
def check(value):
    if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=101:
        raise ValueError('达成率应是 0 到 101 的有限数')
    return float(value)

def earliest(flags):
    # Prefix OR stays monotone even when a later error cancels an earlier one.
    seen=[];count=0
    for bad in flags:
        count+=int(bad)
        seen.append(count)
    i=bisect.bisect_left(seen,1)
    return i if i<len(seen) else None

def stable(points, increasing=False):
    if increasing:
        flipped = [dict(p, value=-p['value']) for p in points]
        return [dict(p, value=-p['value']) for p in _ordered(flipped,False)]
    return _ordered(points,True)

def _ordered(points,merge_across_gaps):
    # Time-ordered, non-increasing subsequence with the strongest frame support.
    # A brief low misread must not suppress every later, better-supported plateau.
    if not points:return []
    values=sorted({-p['value'] for p in points})
    tree=[(0.,-1)]*(len(values)+1)
    prev=[]
    for i,p in enumerate(points):
        k=bisect.bisect_left(values,-p['value'])+1
        best=(0.,-1)
        h=k
        while h:
            best=max(best,tree[h])
            h-=h&-h
        prev.append(best[1])
        score=(best[0]+max(1,round(30*(p['until']-p['t']))+1),i)
        while k<len(tree):
            tree[k]=max(tree[k],score)
            k+=k&-k
    k=max(tree)[1]
    out=[]
    while k>=0:
        out.append(dict(points[k]))
        k=prev[k]
    result=[]
    for p in reversed(out):
        # An increasing display already arrives in measured runs. Similar
        # endpoints must not turn a few unreadable frames into a stable cut.
        if (result and result[-1]['value']==p['value'] and
                (merge_across_gaps or p['t']<=result[-1]['until'])):
            result[-1]['until']=max(result[-1]['until'],p['until'])
        else:result.append(p)
    return result

def allowance(grade):
    return .20 if grade=='MISS' else .045 if grade=='GOOD' else 0

def compare(p,actual=None,trace=(),source='unreadable',baseline=None,full=None,delay=.06,
            score_mode='decrement',counter_points=(),result_table=None):
    info=core.summary(p)
    increasing=gauge.mode(score_mode)=='accumulate'
    if counter_points is None or not isinstance(counter_points,(tuple,list)):
        raise ValueError('计数检查点应为数组')
    if (increasing or counter_points or result_table is not None) and p.get('model_review',{}).get('mode')=='test':
        raise ValueError('独立推理不能加入外部读数，请另开复核')
    start,end=p.get('window',[0,p['duration']])
    if not math.isfinite(delay) or abs(delay)>.5:raise ValueError('顶屏延迟超出范围')
    all_notes=bool(p['notes']) and all(start<=core.judgement_time(p,n)<end for n in p['notes'])
    whole=all_notes and (not p.get('clip',True) if full is None else bool(full))
    if actual is not None:actual=check(actual)
    base=check(baseline) if baseline is not None else (101. if whole and info['counts']['BREAK'] else 100. if whole else None)
    initial=None
    readings=trace
    if increasing:
        initial=check(baseline) if baseline is not None else (0. if whole else None)
        if whole and initial!=0:raise ValueError('0% 起加整曲应从零开始')
        if initial is not None:
            gain=sum(gauge.maximum(info,n['type'].upper()) for n in p['notes']
                     if start<=core.judgement_time(p,n)<end)
            base=round(initial+gain,12)
            if base>101+EPS:raise ValueError('起点累加读数与片段谱面不符')
            if actual is not None and actual<initial-EPS:raise ValueError('累加显示不能下降')
        readings=[]
        for point in trace:
            if not isinstance(point,dict) or not {'t','value'}<=set(point):
                raise ValueError('无效的累加读数')
            readings.append(dict(point,until=point.get('until',point['t'])))
        if initial is not None:
            if not readings or readings[0]['t']>start:
                readings.insert(0,dict(t=start,until=start,value=round(initial*10000)))
            elif readings[0]['value']!=round(initial*10000):raise ValueError('起点与累加读数冲突')
        if actual is not None:
            if not readings or readings[-1]['until']<end:
                readings.append(dict(t=end,until=end,value=round(actual*10000)))
            elif readings[-1]['value']!=round(actual*10000):raise ValueError('终点与累加读数冲突')
        trace=()
    elif base is not None and actual is not None and actual>base+EPS:raise ValueError('请选择同一局的减分显示和正确的起止读数')
    lo=hi=0.;unknown=0;events=[];stacks={}
    for e in p['events']:
        if e.get('pending') or not e.get('grade'):continue
        note_id=e.get('noteId')
        tail=slide_review.tail(p['notes'][note_id-1]) if note_id else 'slide_shape' in e
        if tail and e['grade'] in ('P1','P2','PERFECT'):continue
        loss=core.cost(info,e['nt'],e['grade'],tail=tail)
        if loss is None:unknown+=1;continue
        i=e.get('noteId')
        # Multiple confirmed tails produce a single timed observation. The
        # price remains the sum of the individual chart notes (including BREAK).
        key=(round(e['t'],6),p['notes'][i-1].get('k')) if e.get('stacked') is True and i else None
        prior=stacks.get(key)
        if prior is not None and slide_review.same_stack(p,i,events[prior][2][0]):
            t,total,ids,pad=events[prior]
            events[prior]=(t,[total[k]+loss[k] for k in range(2)],ids+[i],max(pad,allowance(e['grade'])))
        else:
            if key and slide_review.tail(p['notes'][i-1]):stacks[key]=len(events)
            events.append((e['t'],loss,[i],allowance(e['grade'])))
        lo+=loss[0];hi+=loss[1]
    price=core.cost(info,'BREAK','PERFECT')
    groups=list(core.break_adjustments(p['events'],price)) if price else []
    for _,increase,decrease in groups:
        lo+=increase;hi-=decrease
    if abs(hi-lo)<1e-10:hi=lo
    expected=[base-hi,base-lo] if base is not None else None
    status='unavailable'
    if expected and actual is not None and not unknown:
        status='within_range' if expected[0]-EPS<=actual<=expected[1]+EPS else 'mismatch'
    # Compare independent observed drops, including missing events between drops.
    # No cumulative offset is propagated into the next interval.
    intervals=[];clean=[]
    for point in trace:
        t=point['t'];n=point['value']
        if not (type(n)==int and 0<=n<=1010000 and start<=t<=end):continue
        if clean and t<=clean[-1]['until'] or not t<=point['until']<=end:continue
        clean.append(point)
    clean=stable(clean)
    for a,b in zip(clean,clean[1:]):
        if a['value']<=b['value']:continue
        lower=max(start,a['until']-delay-.11)
        upper=min(end,b['t']-delay+.11)
        intervals.append(dict(window=[lower,upper],observed_window=[a['until'],b['t']],at=b['t'],before=a['value']/10000,after=b['value']/10000,
                              observed=(a['value']-b['value'])/10000,matched=[],bounds=[0.,0.]))
    flat={};runs=[]
    # Group intersecting time windows and align both sequences in time order.
    # Do not use the score or grade range to choose an assignment.
    for t,loss,i,pad in sorted(events,key=lambda e:e[0]):
        # Early slide completion may be visible before the nominal endpoint.
        # Only relax the earlier boundary for actual chart tails.
        early=.19 if i and i[0] and slide_review.tail(p['notes'][i[0]-1]) else 0
        options=[k for k,a in enumerate(intervals) if a['window'][0]-pad<=t<=a['window'][1]+max(pad,early)]
        if options:
            if not runs or options[0]>runs[-1][-1][3][-1]:runs.append([])
            runs[-1].append((t,loss,i,options))
        else:
            point=next((p for p in clean if p['t']<=t+delay<=p['until']),None)
            if not point:continue
            when=max(start,min(end,round(t+delay,5)))
            a=flat.setdefault(when,dict(window=[max(start,t-.11),min(end,t+.11)],at=when,
                before=point['value']/10000,after=point['value']/10000,observed=0.,matched=[],bounds=[0.,0.]))
            a['matched'].extend(i)
            for k in range(2):a['bounds'][k]+=loss[k]
    for run in runs:
        costs={-1:0.}
        path=[]
        for t,loss,i,options in run:
            step={};new={}
            for k in options:
                # Allow same-frame chords. A short extra delay is preferable
                # to collapsing two separate score changes into one.
                cost,prev=min((v+(.10 if h==k else 1. if h>k else 0),h) for h,v in costs.items())
                new[k]=cost+abs(t+delay-intervals[k]['at'])
                step[k]=prev
            costs=new;path.append(step)
        idx=min(costs,key=costs.get)
        for (t,loss,i,_),step in zip(reversed(run),reversed(path)):
            a=intervals[idx]
            a['window'][0]=min(t,a['window'][0])
            a['window'][1]=max(t,a['window'][1])
            a['matched'][:0]=i
            for k in range(2):a['bounds'][k]+=loss[k]
            idx=step[idx]
    intervals=sorted(intervals+list(flat.values()),key=lambda a:a['at'])
    errors=[]
    for a in intervals:
        for ids,increase,decrease in groups:
            if all(i in a['matched'] for i in ids):
                a['bounds'][0]+=increase;a['bounds'][1]-=decrease
        l,h=a['bounds']
        a['difference']=round(a['observed']-max(l,min(h,a['observed'])),7)
        if abs(a['difference'])>EPS:
            a['note_ids']=[i for i,n in enumerate(p['notes'],1) if a['window'][0]<=core.judgement_time(p,n)<=a['window'][1]]
            errors.append(a)
    k=earliest(abs(x['difference'])>EPS for x in intervals)
    first=intervals[k] if k is not None else None
    occluded=[e.get('noteId') for e in p['events'] if e.get('corroborated')]
    pending=sum(bool(e.get('pending')) for e in p['events'])
    warning=('分数不符，请人工复核。' if status=='mismatch' else
             '无法核对完整分数，请检查顶屏或中心达成率及片段边界。' if status=='unavailable' else
             '分数在区间内，局部仍需人工复核。' if errors or pending or occluded else '分数在区间内。')
    report=dict(status=status,source=source,actual=actual,baseline=base,whole_chart=whole,
                predicted=[round(x,7) for x in expected] if expected else None,
                known_loss=[round(lo,7),round(hi,7)],pending=pending,unpriced=unknown,
                needs_human=status!='within_range' or bool(errors) or bool(pending) or bool(occluded),occluded=occluded,
                tolerance=EPS,first=first,conflicts=errors,observations=len(clean),intervals=intervals,delay=delay,
                message=warning+' 区间仅按已记录掉分计算。待核未扣分，顶屏读数不能单独决定单颗判定。')
    if increasing or counter_points or result_table is not None:
        return gauge.supplement(p,report,readings,score_mode,initial,counter_points,result_table)
    return report

def observed(p,obs,trace,whole=False):
    return compare(p,obs.get('actual'),trace,obs.get('score_source','unreadable'),
                   obs.get('baseline'),obs.get('whole_chart',whole),obs.get('delay',.06),
                   obs.get('score_mode','decrement'),obs.get('counter_points',()),obs.get('result_table'))

def review_order(report):
    conflicts=report['conflicts']
    times=[a['at'] for a in conflicts if a.get('source')=='counter']
    def key(a):
        if a.get('source')=='accumulate' and times:
            lo,hi=a['observed_window']
            j=bisect.bisect_left(times,lo)
            if j<len(times) and times[j]<=hi:
                return (1,a['at'])
        return (0,a['at'])
    return sorted(conflicts,key=key) if times else conflicts

def compact_segment(segment):
    if not segment:return None
    data=segment.copy()
    for key in ('note_ids','matched','pending_ids','review_ids'):
        if len(data.get(key,[]))>8:
            data[key+'_count']=len(data[key])
            del data[key]
    return data

def brief(report):
    data={k:v for k,v in report.items() if k not in ('conflicts','intervals','samples','counter_points','counter_intervals','fusion')}
    if 'fusion' in report:
        data['fusion']={k:v for k,v in report['fusion'].items() if k!='anchors'}
        data['fusion']['inside']=max(0,len(report['fusion'].get('anchors',[]))-2)
    if 'counter_points' in report:
        data.update(counter_observations=len(report['counter_points']),
                    counter_conflicts=sum(bool(r['difference']) for r in report['counter_intervals']))
    if 'board' in report:data['board']={k:v for k,v in report['board'].items() if k not in ('rows','examples')}
    data.update(first=compact_segment(report.get('first')),conflict_count=len(report.get('conflicts',[])))
    if len(data.get('occluded',[]))>8:data.update(occluded_count=len(data['occluded']),occluded=data['occluded'][:8])
    return data

def persist(p,folder):
    report=p.get('score_review')
    if not report:return
    (folder/'score-review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
    data=p.get('score_trace',[])
    if data:(folder/'score-trace.json').write_text(json.dumps(data,ensure_ascii=False),'utf8')

def refresh(p):
    old=p.get('score_review')
    if old:
        obs=dict(old,score_source=old.get('source','unreadable'),
                 baseline=old.get('start_reading',old.get('baseline')),
                 result_table=old.get('board',{}).get('rows'))
        p['score_review']=observed(p,obs,p.get('score_trace',[]))
        p['model_review']['score_check']=brief(p['score_review'])
