"""Presentation of observed score evidence. Never edits the judgement stream."""
import bisect
from collections import Counter
from functools import lru_cache

import core
import gauge_review as gauge


def summary(p):
    """Small, self-contained public data. No frame paths or raw model outputs."""
    report=p.get('score_review') or {}
    if p.get('model_review',{}).get('mode')=='test' or not report.get('whole_chart'):
        return
    increasing=report.get('score_mode')=='accumulate'
    if not (increasing or report.get('counter_points') or report.get('board')):
        return
    info=core.summary(p)
    board=report.get('board',{})
    curve=[]
    low=high=0.
    if increasing:
        # A model-only running estimate on the chart clock. HOLD earns its
        # weight at release. Unreadable notes retain their maximum possible gain.
        rows=sorted(gauge._notes(p,info),key=lambda r:r['q'])
        for row in rows:
            low+=row['gain']-row['loss'][1]
            high+=row['gain']-row['loss'][0]
            curve.append([round(row['q'],6),round(low,7),round(high,7)])
        if curve and report.get('predicted'):
            curve[-1][1:]=report['predicted']
    top=[]
    anchors=report.get('fusion',{}).get('anchors',[])
    if anchors:
        by_time={r['t']:r for r in anchors[1:-1]}
        for v in p.get('score_trace',[]) if increasing else ():
            t=round((v['t']+v.get('until',v['t']))*.5,6)
            if t in by_time:
                entry=by_time[t]
                top.append(dict(t=t,a=round(v['t'],6),b=round(v.get('until',v['t']),6),
                                score=entry['score'],pred=entry['visual_prediction'],
                                through=entry['through'],loss=entry['loss']))
    elif increasing:
        samples={a['t']:a for a in report.get('samples',())}
        start,end=p.get('window',(0,p['duration']))
        for v in p.get('score_trace',()):
            s=samples.get(v['t'])
            if s and start<s['t']<end and s['predicted']:
                top.append(dict(t=s['t'],a=s['t'],b=v.get('until',s['t']),
                                score=s['score'],pred=s['predicted']))
    steps=[]
    for r in report.get('counter_intervals',[]):
        if not r['difference']:continue
        ids=r.get('review_ids') or r['note_ids']
        pending=set(r.get('pending_ids',()))
        steps.append(dict(a=r['observed_window'][0],b=r['observed_window'][1],at=r['at'],
            grade=r['grade'],n=r['difference'],before=r['before'],after=r['after'],
            kinds=r.get('possible_types',[]),pending=[i for i in ids if i in pending],
            ids=ids))
    # Include only directly observed values at their own timestamps.
    counts=[dict(t=v['t'],v=[v['counts'].get(g) for g in gauge.GRADES])
            for v in report.get('counter_points',[])]
    return dict(growing=increasing,curve=curve,top=top,steps=steps,counts=counts,
                verified=report.get('fusion',{}).get('status')=='conditional',
                estimate=report.get('counter_estimate'),
                board={k:v for k,v in board.items() if k in ('rows','missing','losses','status','counts')},
                actual=report.get('actual'),pred=report.get('predicted'),
                visual=sum(1 for v in p['events'] if not v.get('pending') and v.get('grade')))


def _range(lo,hi):
    a,b='%.4f'%lo,'%.4f'%hi
    return (a if a==b else a+'–'+b)+'%'


def _gap(read):
    lo,hi=read['pred']
    v=read['score']
    if lo-.000105<=v<=hi+.000105:return '落在模型估算区间'
    return ('模型偏高  ' if v<lo else '模型偏低  ')+_range(min(abs(lo-v),abs(hi-v)),max(abs(lo-v),abs(hi-v)))


def overlay(project):
    """An optional compact cross-check in place of the last four log lines."""
    if not project.get('gauge_overlay',True):return
    data=summary(project)
    if not data or not data['curve'] or not (data['top'] or data['steps']):return
    import arcade as ui
    import appearance
    from PIL import Image,ImageDraw
    curve,top,steps=data['curve'],data['top'],data['steps']
    due=[r[0] for r in curve]
    checks=[a['t'] for a in top]
    times=[a['at'] for a in steps]
    last=due[-1]+1.35
    tail=(data.get('estimate') or {}).get('closed_tail')
    names={'GREAT':'GREAT','GOOD':'GOOD','MISS':'MISS','PERFECT':'绝赞落'}
    base=Image.new('RGB',(510,864),ui.white)
    if appearance.enabled():ui._resource_title(base,630,'顶屏核对','SCORE  CHECK')
    else:ui.section(ImageDraw.Draw(base),630,'顶屏核对','SCORE  CHECK')
    base=base.crop((9,630,501,845))

    @lru_cache(maxsize=32)
    def draw(i,j,k,hot,finished):
        image=base.copy()
        d=ImageDraw.Draw(image)
        put=ui.txt
        ink,muted=ui.ink,ui.muted
        model=curve[i][1:] if i>=0 else (0,0)
        obs=top[j] if j>=0 else None
        d.rectangle((2,39,489,212),'#fffaff')
        d.line((245,48,245,98),'#e2d8f4',2)
        locked=finished and tail
        put(d,122,55,'末段推算' if locked else '模型实时  0%+' if not finished else '模型终值  0%+',17,muted,'mm',230)
        put(d,122,84,_range(*(tail['display_range'] if locked else model)),25,ink,'mm',227)
        actual=data['actual'] if finished else None
        caption='结算实读' if actual is not None else '顶屏  '+core.tm(obs['t']) if obs else '顶屏'
        val='%.4f%%'%actual if actual is not None else '%.4f%%'%obs['score'] if obs else '等待读数'
        put(d,366,55,caption,17,muted,'mm',232)
        put(d,366,84,val,26,'#006a72','mm',227)
        if actual is not None:obs=dict(score=actual,pred=model)
        text=('结算对照   ' if actual is not None else '读数时   ')+_gap(obs) if obs else '反光或遮挡时，保留最近读数'
        if locked:
            text='%d 次顶屏推算相符   ·   末段圆屏 CP +%d'%(tail['checkpoints'],tail['remaining_cp'])
            if actual is not None and not tail['display_range'][0]<=round(actual,4)<=tail['display_range'][1]:
                text='末段推算与结算不符，请核对计数及顶屏'
        d.rounded_rectangle((14,107,477,138),9,'#edeaff')
        put(d,245,122,text,17,'#5c4087','mm',440)
        total=Counter()
        for r in steps[:k+1]:total[r['grade']]+=r['n']
        color='#a5225b'
        if hot:
            a=steps[k]
            kind='/'.join(a['kinds']) or '类型待核'
            info='圆屏  %s  %+d   ·   %s   ·   待复核'%(names[a['grade']],a['n'],kind)
        elif finished and data['board'].get('losses') is not None:
            info='整局掉分   结算 %d  ·  画面 %d  ·  净差 %+d'%(data['board']['losses'],data['visual'],data['board']['losses']-data['visual'])
        else:
            info='圆屏累计计数差  ·  未逐键归属'
            color=muted
        put(d,245,159,info,18,color,'mm',454)
        if finished and data['board'].get('missing'):
            missing=data['board']['missing']
            for pos,g in enumerate(('PERFECT','GREAT','GOOD','MISS')):
                x=13+117*pos
                d.rounded_rectangle((x,177,x+112,207),8,('#ffead4','#ffe0ef','#d8f9ec','#e8e7f3')[pos])
                value=sum(v.get(g,0) for v in missing.values())
                put(d,x+56,192,'%s %+d'%(names[g],value),17,('#884012','#9b164e','#07684b','#494667')[pos],'mm',108)
        else:
            for pos,g in enumerate(('GREAT','GOOD','MISS')):
                x=17+154*pos
                d.rounded_rectangle((x,177,x+148,207),8,('#ffe0ef','#d8f9ec','#e8e7f3')[pos])
                put(d,x+74,192,'%s  %+d'%(g,total[g]),17,('#9b164e','#07684b','#494667')[pos],'mm',141)
        return image.crop((2,0,490,211))

    def stamp(panel,t):
        i=bisect.bisect_right(due,t)-1
        j=bisect.bisect_right(checks,t)-1
        k=bisect.bisect_right(times,t)-1
        pic=panel.copy()
        pic.paste(draw(i,j,k,k>=0 and t-times[k]<1.35 and t<last,t>=last),(11,630))
        return pic
    return stamp
