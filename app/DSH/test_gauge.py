"""In-memory cross-client regression for score direction, glare and count evidence."""
import copy
import itertools
from fractions import Fraction
from test_model import review as mr
import core, focused, workflow, score_review as audit, gauge_review as gauge
import dx_scan as dx


def chart():
    p = dict(title='Gauge', difficulty='MASTER', bpm=180, duration=8., offset=0.,
             window=[0., 8.], clip=False, model_review=dict(mode='practice'),
             notes=[dict(t=t, k=n+1, type=kind, len=length, zone=None, part='')
                    for n, (t,kind,length) in enumerate([
                        (1., 'tap', 0.), (1., 'hold', 2.), (4., 'break', 0.),
                        (5., 'slide', 0.), (6., 'touch', 0.)])],
             events=[dict(t=1., noteId=1, grade='GREAT', feedback_time=1.),
                     dict(t=4., noteId=3, grade='P2', feedback_time=4.)])
    core.enrich(p)
    return p


def rejects(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError((args, kwargs))


def job(p):
    return dict(id='synthetic', project=p, mode_name='practice', window=p['window'],
                whole_chart=True, pending=set(), closed=True, reviewed_segments=[],
                marks={e['noteId']:dict(event=e) for e in p['events']},
                rows=[dict(i=i, q=core.judgement_time(p,n), at_frame=1, score_changes=[])
                      for i,n in enumerate(p['notes'],1)],
                local_trace=[], manual_points={}, requested=set(), reviewed_ids=set(),
                pages_sent=0, splits=0, weak_pages=0)


def board():
    rows=[[346,352,78,36,19],[65,50,13,3,6],[111,0,3,1,1],
          [110,5,0,0,0],[64,49,7,3,0]]
    info=dict(weight=2183, counts=dict(zip(core.KINDS, map(sum,rows))))
    got=gauge.finish_table(info,rows,96.3370)
    assert got['losses']==219 and got['counts']['MISS']==26 and got['possibilities']==2
    assert {tuple(r.values()) for r in got['examples']}=={(40,9,4,3,0),(40,9,5,0,2)}
    assert gauge.finish_table(info,rows,100.)['status']=='mismatch'
    rejects(gauge.finish_table, info, rows[:-1])
    rejects(gauge.finish_table, info, rows[:-1]+[[0,0,0,0,0]])
    # Exhaustive comparison with small legal charts, including display truncation.
    for p,g in itertools.product(range(4), repeat=2):
        if not p+g:continue
        rows=[[0]*5 for _ in range(4)]+[[0,p,g,0,0]]
        info=dict(weight=5*(p+g),counts=dict(zip(core.KINDS, map(sum,rows))))
        choices={}
        for p2,g2,g3 in itertools.product(range(p+1),range(g+1),range(g+1)):
            if g2+g3>g:continue
            cost=Fraction(20,p+g)*(g+g2+Fraction(3*g3,2))+Fraction(5*(p+p2)+12*g,20*(p+g))
            value=int((101-cost)*10000)
            choices.setdefault(value,set()).add((p-p2,p2,g-g2-g3,g2,g3))
        for value,want in choices.items():
            got=gauge.finish_table(info,rows,value/10000)
            assert got['possibilities']==len(want)
            assert {tuple(r.values()) for r in got['examples']}==want


def observe():
    import gauge_estimate as estimate
    import gauge_view
    p=chart()
    p['notes']=[dict(t=float(n), k=n, type='tap', len=0., zone=None, part='') for n in range(1,5)]
    p['events']=[dict(t=1.,noteId=1,grade='GREAT'),dict(t=2.,noteId=2,pending=True)]
    core.enrich(p)
    original=copy.deepcopy(p)
    def read(t,c=0,w=0,m=0):
        return dict(t=t,counts=dict(zip(gauge.GRADES,(c,0,w,0,m))))
    points=[read(.5),read(.99),read(1.1,w=1),read(1.9,w=1),read(2.18,w=1,m=1),
            read(2.9,w=1,m=1),read(3.1,1,1,1),read(3.9,1,1,1),read(4.11,2,1,1)]
    table=[[2,0,1,0,1]]+[[0]*5 for _ in range(4)]
    trace=[dict(t=1.4,until=1.7,value=200000),dict(t=3.46,until=3.73,value=450000)]
    args=dict(trace=trace,score_mode='accumulate',counter_points=points,full=True)
    blind=audit.compare(p,**args)
    estimated=blind['counter_estimate']
    assert estimated['count']==1 and estimated['min_extra_loss']==25.
    assert estimated['last_cut']['n']==3 and estimated['anchored_ceiling']==70.
    assert estimated['counter_ceiling']==70. and estimated['stable_cuts']==2
    r=audit.compare(p,70.,source='result',result_table=table,**args)
    assert r['counter_estimate']==estimated
    assert r['status']=='mismatch' and r['fusion']['status']=='conditional'
    assert r['first']['review_ids']==[2] and r['first']['possible_types']==['TAP']
    assert r['board']['missing']['TAP']['MISS']==1
    assert [a['through'] for a in r['fusion']['anchors']]==[0,1,3,4]
    assert len(r['fusion']['anchors'])==4 and not r['fusion']['note_edits']
    assert 'anchors' not in audit.brief(r)['fusion']
    assert p==original
    view=gauge_view.summary(dict(p,score_review=r,score_trace=trace))
    assert len(view['top'])==2 and view['steps'][0]['pending']==[2] and len(view['curve'])==4
    assert gauge_view.summary(dict(p,score_review=r,model_review=dict(mode='test'))) is None
    changed=audit.compare(p,64.,source='result',result_table=table,**args)
    assert changed['counter_estimate']==estimated and changed['fusion']['status']=='inconclusive'
    clipped=audit.compare(p,**dict(args,counter_points=points[:-1]))
    assert clipped['counter_estimate']['status']=='inconclusive'
    dark=audit.compare(p,**dict(args,trace=[dict(t=1.55,until=1.55,value=200000)]))
    assert dark['counter_estimate']['stable_cuts']==0
    shots=[dict(t=1.5,until=1.55,value=200000),dict(t=2.8,until=2.9,value=200000)]
    assert len(audit.stable(shots,True))==2
    short=[dict(t=1.,until=1.12,value=200000),dict(t=1.23,until=1.35,value=200000)]
    assert audit.stable(short,True)==short
    assert not dx.compress([(1.,0),(1.04,None),(1.08,0)],increasing=True)
    j=job(p)
    j.update(observed={'score_mode':'accumulate'},local_trace=trace)
    assert focused.timeline(j,{},j['observed'],0.)[0][1:]==trace
    # The same key cannot satisfy two advances, even in separate columns.
    assert estimate._pair([{7:2},{7:1}]) is None
    import random
    rnd=random.Random(38)
    for count in range(1,6):
        for _ in range(12):
            cost=[{i:rnd.randint(1,90) for i in range(6) if rnd.random()<.56} for _ in range(count)]
            item=estimate._pair(cost)
            best=min((sum(cost[j].get(i,10000) for j,i in enumerate(perm))
                      for perm in itertools.permutations(range(6),count)),default=10000)
            if best>=10000:assert item is None
            else:
                assert len(set(item))==count
                assert sum(cost[j][i] for j,i in enumerate(item))==best


def camera():
    import numpy as np
    import rim_counter as rc
    import score_local
    import cv2
    t=np.arange(0.,5.,.05)
    times=[1.,2.,3.,4.]
    values=np.zeros((len(t),5),int)
    values[t>=1.,0]=1
    values[t>=2.,4]=1
    values[t>=3.,2]=1
    values[t>=4.,0]=2
    log=np.zeros((len(t),5,3,11),'f')
    log[:,:,:2,10]=7.
    a,b=np.indices(values.shape)
    log[a,b,2,values]=7.
    quality=np.ones(values.shape,'f')
    quality[(t>1.9)&(t<2.4),4]=0.
    log[41,4,2,3]=20.
    pts,proof=rc.decode(t,log,quality,times)
    assert proof['clock_agreement']>.8
    assert {row['counts']['MISS'] for row in pts if 'MISS' in row['counts']}=={0,1}
    assert not any(1.9<row['t']<2.4 and 'MISS' in row['counts'] for row in pts)
    rejects(rc.decode,t,log[:-2],quality,times)
    rejects(rc.decode,t,log,quality*0,times)
    rejects(rc.decode,t,log,quality,[.1,.2,.3,.4,1.,2.,3.,4.])
    j=dict(mode_name='test',whole_chart=True)
    rc.attach(j)
    assert 'observed' not in j
    j=dict(mode_name='practice',project=chart(),counter_status={'method':'rim_counter_onnx'},whole_chart=True)
    measurement=dict(counter_points=[dict(t=1.,counts={'GREAT':2,'GOOD':0})],
                     result_table=[[1,0,0,0,0] for _ in range(5)])
    rc.prefer_manual(j,{},measurement)
    assert measurement['counter_points']==[dict(t=1.,counts={'GOOD':0})]
    assert j['counter_status']['ignored']==['GREAT']
    # Calibrate leading blanks on a changing, right-aligned 0+ display.
    rng=np.random.default_rng(54)
    glyphs=rng.integers(0,2,(10,27,11),dtype=np.uint8)*120
    frames=[]
    anchors={}
    scores=[0,366,1234,5678,9123,10123,208901,300012,1000023]
    for value in scores:
        img=np.full((54,192),55,np.uint8)
        for x,c in zip(score_local.COLS,str(value).zfill(5).rjust(7)):
            if c!=' ':img[15:42,x+4:x+15]+=glyphs[int(c)]
        anchors[len(frames)/dx.FPS]=value
        frames.extend([img]*5)
        frames.extend([np.full_like(img,245)]*3)
    trace=score_local.recognize(frames,anchors,increasing=True)
    assert [p['value']for p in trace]==scores,trace
    assert not score_local.recognize(frames,anchors)
    assert not score_local.recognize([np.full_like(img,255)]*len(frames),anchors,increasing=True)



def illumination():
    import numpy as np
    import score_glare as glare,score_local
    # A repeated bright reflection with a single confident flash is
    # insufficient, even if the number would be legal for a different note.
    times=np.arange(6)*.05
    q=np.ones((len(times),3))
    f=np.zeros((len(times),4,10),'f')
    u=np.zeros((len(times),3,11),'f')
    f[:,:,0]=.75
    u[:,:2,10]=.9
    u[:,2,2]=.92
    assert list(glare.find(times,q,f,u))==[dict(t=0.,until=.25,value=20000)]
    assert not list(glare.find(times,q,f*0,u))
    q[1:4,2]=0
    assert not list(glare.find(times,q,f,u))
    a=((0,[0,0,0,0,0]),0)
    b=((1,[0,0,1,0,0]),200000)
    assert glare.possible(a,b,[1]*4,4,0)
    assert not glare.possible(a,(b[0],200001),[1]*4,4,0)
    # All legal ways of scoring a BREAK, including integer truncation.
    for n,v in enumerate([1010000,1007500,1005000,804000,604000,504000,403000,0]):
        g=[0,1,1,2,2,2,3,4][n]
        totals=[int(k==g) for k in range(5)]
        assert glare.possible(a,((1,totals),v),[5],5,1)
    def row(t,c):return dict(t=t,counts=dict(zip(gauge.GRADES,c)))
    obs=[row(.1,a[0][1]),row(.8,a[0][1]),row(1.1,b[0][1]),row(1.9,b[0][1])]
    trace=[dict(t=1.3,until=1.65,value=200000)]
    ref={.5:0}
    assert glare.select(trace,ref,[1,2,3,4],[1]*4,obs,.06)==trace
    assert not glare.select([dict(trace[0],value=200001)],ref,[1,2,3,4],[1]*4,obs,.06)
    del obs[-1]['counts']['MISS']
    assert not glare.select(trace,ref,[1,2,3,4],[1]*4,obs,.06)
    j=dict(focused=True,mode_name='test',inference=True,observed={'score_mode':'accumulate'})
    assert not score_local.eligible(j)
    j.update(mode_name='analyzeByAI',parent='original')
    assert score_local.eligible(j)
    # An omitted leading digit is not a free match for a missing unit.
    frames=np.zeros((48,54,192,2),np.uint8)+188
    readings={i*.25:v for i,v in enumerate([0,1234,5678,9102,12345,23567,34890,45901])}
    tt=np.arange(len(frames))*.05
    s,ints,_=glare.recognise(frames,tt,readings,lambda:False)
    assert not list(glare.find(tt,np.ones((48,3)),s,ints))


def distinct():
    import gauge_fusion as fusion
    # Two columns jump together. Both type totals fit, but the intervals
    # initially have only one key in common and no other candidate.
    p=chart()
    p['events']=[]
    p['notes']=[dict(t=float(i),k=i,type='tap',len=0.,zone=None,part='') for i in (1,2)]
    core.enrich(p)
    info=core.summary(p)
    rows=gauge._notes(p,info)
    levels=[[0,0,1,0,1]]+[[0]*5 for _ in range(4)]
    table=gauge.finish_table(info,levels,40.)
    table['missing']={k:dict(zip(gauge.GRADES[2:],r[2:])) for k,r in zip(core.KINDS,levels)}
    table['missing']['BREAK']['PERFECT']=0
    pts=[dict(t=t,counts=dict(zip(gauge.GRADES,counts)))
         for t,counts in [(.1,[0]*5),(2.6,levels[0])]]
    def solve(ids):
        steps=[dict(grade=g,note_ids=keys,observed_window=[.1,2.6],at=2.6,difference=1)
               for g,keys in [('GREAT',ids),('MISS',[1])]]
        report=fusion.join(info,rows,pts,steps,table,[],[0.,8.],40.)
        return report,steps
    result,steps=solve([1])
    assert result['status']=='inconclusive' and all('review_ids' not in s for s in steps)
    result,steps=solve([1,2])
    assert result['status']=='conditional' and [s['review_ids'] for s in steps]==[[2],[1]]
    assert not result['note_edits'] and not p['events']


def closing():
    import score_glare as glare
    p=chart()
    p['events']=[]
    p['notes']=[dict(t=float(i),k=i,type='tap',len=0.,zone=None,part='') for i in range(1,7)]
    core.enrich(p)
    points=[]
    for i in range(7):
        c=dict(zip(gauge.GRADES,[max(0,i-1),0,0,0,int(i>=1)]))
        for f in (.1,.9):points.append(dict(t=i+f,counts=dict(c)))
    trace=[dict(t=i+.35,until=i+.65,value=(i-1)*1000000//6) for i in (3,4,5)]
    def run(raw=trace,measured=points,actual=None):
        report=audit.compare(p,actual,raw,'result' if actual is not None else 'unreadable',
                             full=True,score_mode='accumulate',counter_points=measured)
        return report['counter_estimate']
    result=run()
    tail=result['closed_tail']
    assert tail['remaining_cp']==1 and tail['through']==5 and tail['checkpoints']==3
    assert tail['display_range']==[83.3333,83.3333] and result['note_edits']==0
    assert run(actual=81.)==result
    assert 'closed_tail' not in run(trace[1:])
    extra=copy.deepcopy(points)
    for entry in extra[-2:]:del entry['counts']['CRITICAL_PERFECT']
    assert 'closed_tail' not in run(measured=extra)
    extra=copy.deepcopy(points)
    for entry in extra[-2:]:entry['counts'].update(CRITICAL_PERFECT=4,PERFECT=1)
    assert 'closed_tail' not in run(measured=extra)
    cols=[[(r['t'],r['counts'][g]) for r in points] for g in gauge.GRADES]
    def check(vals):
        return glare._coherent(vals,{2.5:166666},list(range(1,7)),[1]*6,cols,.06)
    assert check(trace)==trace and not check(trace[:-1])
    assert not check([dict(a,value=a['value']+100000) for a in trace])
    # The entire number comes from the optical pass. One conflicting digit
    # suppresses a three-plateau cross-check instead of being silently repaired.
    assert not check([*trace[:-1],dict(trace[-1],value=666686)])
    assert glare._combine(trace,[dict(t=3.85,until=3.9,value=11111)])==trace


def workers():
    from unittest.mock import patch
    # Both paths must pass the direction into the actual worker, including
    # after descriptor serialization. Old descriptors still use decrement.
    for mode in ('accumulate', 'decrement', None):
        inputs=dict(score_mode=mode) if mode else {}
        scan=dict(id='abc',state='new',region=[.1,.1,.2,.1],window=[0,1],m={'video':'demo'},inputs=inputs)
        task=dict(scan=scan,host=dx.HOST,m=scan['m'],task_id='t',task_run_id='run',task_dir='dir',stop_file='stop')
        with patch.object(dx.threading,'Thread') as worker,patch.object(dx.session_store,'scan_folder',return_value='blocks'):
            try:
                dx.launch(task,blocks='blocks')
                task['scan']=dx.descriptor(scan)
                dx.resume(task)
                assert worker.call_count==2
                for call in worker.call_args_list:
                    opts=call.kwargs['args'][1]
                    assert opts['score_mode']==(mode or 'decrement') and opts['score_region']==scan['region']
            finally:
                dx.jobs.pop('abc',None)
    assert [v['value'] for v in dx.compress([(0,0),(.03,0),(.06,1),(.09,2),(.12,2)],True)]==[0,2]


def exercise():
    p=chart()
    trace=[dict(t=2.,until=2.6,value=66666),dict(t=3.5,until=3.5,value=233333),
           dict(t=4.4,until=4.4,value=655000)]
    # TAP 8.333333 - 1.666667, HOLD +16.666667 only at release,
    # BREAK 41.666667 + 1 - 0.5. The last two give 33.333333.
    full=98.8333
    r=audit.compare(p,full,trace,'result',score_mode='accumulate')
    assert not r['conflicts'] and r['status']=='within_range',r
    assert r['start_reading']==0. and r['samples'][1]['confirmed_count']==1
    assert abs(next(v for v in r['samples'] if v['t']==4.4)['predicted'][0]-65.5)<1e-6
    assert r['samples'][-1]['predicted']==r['predicted']
    assert r['baseline']==101. and not r['needs_human']
    # Flat periods and opposite errors that cancel at the end must remain visible.
    p0=copy.deepcopy(p)
    bad=audit.compare(p,full,[dict(t=2.,until=3.5,value=66666)],'result',score_mode='accumulate')
    assert bad['status']=='within_range' and len(bad['conflicts'])==2 and bad['needs_human']
    assert bad['first']['note_ids']==[2] and bad['first']['difference']>16
    assert p0==p
    rejects(audit.compare,p,full,list(reversed(trace)),'result',score_mode='accumulate')
    rejects(audit.compare,p,full,trace,'result',score_mode='auto')
    rejects(audit.compare,dict(p,model_review={'mode':'test'}),full,trace,'result',score_mode='accumulate')
    # A clipped excerpt earns just the chart weight inside the excerpt.
    clip=dict(p,window=[2.,3.8],clip=True,events=[])
    rr=audit.compare(clip,23.3333,source='top',score_mode='accumulate',baseline=6.6666)
    assert rr['status']=='within_range' and abs(rr['maximum_window_gain']-100/6)<1e-7
    assert audit.compare(clip,23.3333,source='top',score_mode='accumulate')['status']=='unavailable'
    cc=[dict(t=.1,counts={'MISS':0,'GREAT':0}),dict(t=1.2,counts={'GREAT':1}),
        dict(t=2.4,counts={'MISS':0}),dict(t=3.55,counts={'MISS':1})]
    r=audit.compare(p,full,trace,'result',score_mode='accumulate',counter_points=cc)
    assert r['first']['grade']=='MISS' and r['first']['note_ids']==[2],r['conflicts']
    assert r['first']['difference']==1 and 'samples' not in audit.brief(r)
    assert len(r['counter_points'])==4 and r['needs_human']
    p.update(score_review=r,score_trace=trace)
    audit.refresh(p)
    assert p['score_review']==r
    for values in ({'MISS':-1},{'MISS':False},{'combo':1},{},{'GOOD':5,'MISS':2}):
        rejects(gauge.checked_counts,[dict(t=2,counts=values)],p['window'],5)
    rejects(gauge.checked_counts,cc+[dict(t=4.,counts={'MISS':0})],p['window'],5)
    js=job(p)
    opts=dict(actual=full,score_source='result',score_mode='accumulate',
              checkpoints=[dict(t=e['t'],score=e['value']/10000)for e in trace],counter_points=cc)
    r=focused.prepare(js,opts)
    assert focused.plan(js,r)[:2]==('verify',[2])
    assert workflow.recheck(js)==r and not any(row['score_changes'] for row in js['rows'])
    rejects(focused.prepare,js,dict(checkpoint=dict(t=3.8,score=1)))
    rejects(focused.prepare,js,dict(score_mode='decrement'))
    assert focused.prepare(js,dict(counter_points=[]))['conflicts']==[]
    assert focused.prepare(js,dict(score_mode='decrement',checkpoints=[]))['status']=='within_range'
    js=job(p)
    assert workflow.reconcile(js,dict(opts,action='finish'))[0]['score_review']['counter_conflicts']==1
    assert not any(row['score_changes'] for row in js['rows'])
    rejects(workflow.reconcile,dict(js,mode_name='test'),opts)
    pts=[(0,0),(.04,0),(.08,200),(.12,200),(.16,100),(.20,201),(.24,201)]
    assert [r['value'] for r in dx.compress(pts,True)]==[0,200,201]
    assert [r['value'] for r in dx.compress([(t,999-v)for t,v in pts])]==[999,799,798]
    board()
    observe()
    camera()
    workers()
    illumination()
    distinct()
    closing()


if __name__=='__main__':
    exercise()
    print('gauge tests passed')
