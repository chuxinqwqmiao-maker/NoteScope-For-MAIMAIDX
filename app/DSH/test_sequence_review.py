"""Small synthetic tensor and timestamp tests for optional ONNX bundles."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import json
import numpy as np
from PIL import Image
from test_model import review as mr
import neural, sequence_review as seq, timeline_frames as timeline
import native_review as native
import motion_review as motion
from contextlib import nullcontext


def test_display_location():
    from copy import deepcopy
    from math import hypot
    rows = [dict(i=i, label=str(1+i%4), a=22.5+45*(i%4), kind="TAP", scale=.205,
                 q=.5+i*.2, u=.61, v=.28) for i in range(10)]
    rows += [dict(rows[0], i=20, slide={}), dict(rows[1], i=21, kind="TOUCH")]
    def measure(rows, y, options=None, error=None):
        job = dict(rows=deepcopy(rows), area=(.08,.1,.7,.6), window=(0,10), m={})
        def fake(m, area, picks):
            if error:
                raise error
            return {(r['i'],k): r['i'] for r in picks for k in range(len(r['times']))}
        def detect(i):
            at = y[i] if isinstance(y, list) else y
            return [dict(box=[48,at-13,132,at+13], score=.95)]
        detector = SimpleNamespace(named=True,predict=detect)
        with patch.object(mr,"frames",fake):
            mr.locate_letters(job,options or {},detector)
        return job
    inner = measure(rows,85)
    assert inner['letter_layout']['radius'] == .235 and inner['letter_layout']['support'] == 10
    for r in inner['rows'][:10]:
        assert abs(hypot(r['u']-.5,r['v']-.5)-.235) < 1e-6
        assert all(0 <= n <= 1 for n in r['rect'])
    assert inner['rows'][10:]==rows[10:]
    outer = measure(rows,34)
    assert outer['letter_layout']['radius'] == .348 and outer['rows'] == rows
    for job in (measure(rows,58),measure(rows,85,dict(centers=[.5]*24)),
                measure(rows,85,error=ValueError('seek')),measure(rows,[34,85]*5),
                measure([dict(r,label='1') for r in rows],85),measure(rows[:5],85)):
        assert 'letter_layout' not in job and all(r['u']==.61 for r in job['rows'])


def test_inner_feedback():
    from copy import deepcopy
    probs = [[.001,.001,.993,.002,.001,.002]]
    motion = [[.001,.001,.001,.993,.001,.003]]
    signal = dict(letter=[5]*13,confidence=[.96]*13,effect_votes=probs[0],
                  effect_type=[3]*4+[1]*6+[3]*3,effect_strength=[.96]*13,
                  effect_active=[0]*4+[.93]*6+[0]*3,votes=probs[0],_strike=probs)
    r = dict(q=1.,i=1,kind='TAP',label='1',sequence_trace=signal,
             _votes=(probs,motion,probs),sample_times=[1+(k-4)/30 for k in range(13)])
    span=(-.34,.42)
    pending=dict(grade='UNCERTAIN')
    def run(row,prior=pending,radius=.235):
        job=dict(rows=[row],final={1:prior},letter_layout=dict(radius=radius))
        seq._inner_contacts(job,{'1':[row]},{1:span},30)
        return job['final'][1]
    vote = run(r)
    assert vote['grade']=='GREAT' and vote['onset']==1 and vote['frame']==10
    assert run(r,dict(grade='PERFECT',source='sequence'))==vote
    assert run(r,radius=.348) is pending
    for prior in (dict(grade='GREAT'),dict(grade='MISS'),dict(grade='CRITICAL_PERFECT'),
                  dict(grade='PERFECT',source='sequence',box=[45,45,126,82])):
        assert run(r,prior) is prior
    after = deepcopy(r)
    after['sequence_trace']['letter'][-3:] = [4]*3
    for row in (after,dict(r,kind='BREAK'),dict(r,slide={}),dict(r,sample_times=[1.]*13),
                dict(r,sequence_trace=dict(signal,effect_active=[0]*13))):
        assert run(row) is pending
    assert not seq._inner_feedback(r,(-.08,.31),30)
    assert not seq._inner_feedback(r,span,10)
    # Keep a previous light with its first owner.
    prev=dict(r,i=2,q=.87)
    first=dict(grade='GREAT',frame=5,track=[5,6,7],onset=.955)
    job=dict(final={1:pending,2:first},letter_layout=dict(radius=.235))
    seq._inner_contacts(job,{'1':[prev,r]},{1:(-.13,.4),2:(-.4,.13)},30)
    assert job['final']=={1:pending,2:first}


def test_bundle():
    net = SimpleNamespace(model_id='a'*64, provider='CPUExecutionProvider')
    with TemporaryDirectory() as tmp:
        filename = Path(tmp)/'judge.onnx'
        seq.attach(net, filename)
        assert not hasattr(net, 'temporal')
        cfg = dict(schema=seq.SCHEMA, judge='b'*64, sequence='x')
        manifest = filename.with_suffix('.bundle.json')
        for valid in (False, True):
            if valid:
                cfg['judge'] = net.model_id
                filename.with_suffix('.sequence.onnx').write_bytes(b'not a model')
            manifest.write_text(json.dumps(cfg), 'utf8')
            try:
                seq.attach(net, filename)
            except ValueError:
                pass
            else:
                raise AssertionError('stale, incomplete or unpaired bundle accepted')
        assert not hasattr(net, 'temporal')
    try:
        seq._probability(np.array([[float('nan')]]))
    except ValueError:
        return
    raise AssertionError('non-finite output accepted')


def letters(n, c):
    prob = np.zeros((n, 6), np.float32)
    prob[:, c] = 1
    return prob


def score(c=1, indices=(4,5,6,7), box=True, near=(-.5,.5), fps=30, **kw):
    r = dict(i=7, q=5., kind='BREAK', label='2')
    r.update(kw)
    stamps = seq._times(r['q'], [k/30 for k in range(-3,10)], (0.,8.))
    f = letters(13, 5)
    h = np.zeros(13)
    f[list(indices)] = letters(len(indices), c)
    h[list(indices)] = 1.
    def read(k):
        assert k in indices
        if box is False:
            return []
        if isinstance(box, list):
            return box
        return [dict(box=[20,40,156,85], grade=seq.detector.CLASSES[c], score=.9)]
    v, hits, why = seq.read_sequence(r, near, stamps, letters(1,c)[0], f, h, read, fps)
    json.dumps([v,hits,why], allow_nan=False)
    return v


def test_sequence():
    result = score()
    assert result['grade'] == 'PERFECT' and result['frame'] == 5
    assert abs(result['onset']-5.-1/30)<.00001
    assert score(c=0, box=False)['grade'] == 'CRITICAL_PERFECT'
    assert score(c=4, indices=(8,9,10,11))['grade'] == 'MISS'
    assert score(indices=(4,5))['grade']=='PERFECT'
    assert score(c=4,indices=(8,9,10,11),near=(-.15,.5))['grade']=='MISS'
    for opts in [dict(c=5), dict(c=4), dict(c=4, indices=(8,9,10,11),near=(-.09,.5)),
                 dict(near=(-.5,.04)), dict(near=(-.20,.5),indices=(0,1,2,3,4,5)),
                 dict(near=(-.5,.13),indices=(7,8,9)), dict(indices=(4,)), dict(indices=(4,9)), dict(indices=(4,5),box=False),
                 dict(box=False), dict(c=2,box=False), dict(fps=12),
                 dict(box=[dict(grade='MISS',score=.88,box=[42,40,138,88])])]:
        assert score(**opts)['grade'] == 'UNCERTAIN', opts
    one = dict(i=1,q=1.,label='5',kind='TAP')
    two = dict(one,i=2,q=1.12,kind='BREAK')
    tail = dict(two,i=3,q=1.,slide={})
    spans = seq.neighbors([two,tail,one])
    assert abs(spans[1][1]-.12)<1e-6 and abs(spans[2][0]+.12)<1e-6
    assert np.isfinite(seq.geometry(tail, spans[3])).all()


def test_slides():
    im = Image.new('RGB',(256,256),'#806043')
    for route in ['-5', 'V25', 'p5', 'pp5', '^5', '>5', '<5', 'w5', 'q5', 's5', 'z5']:
        angle = seq.direction(dict(start=3,route=route))
        assert seq.strip(im, dict(label='5',angle=angle)).size == (180,80)
    times = seq._times(1.,[k/30 for k in range(-15,24)],(0.,2.))
    r = dict(i=2, q=1., kind='SLIDE', label='4',slide=dict(start=1,route='w4',shape='wifi'))
    p = np.zeros((39,4),np.float32)
    p[:,3]=1.
    p[24:30]=[0,1,0,0]
    test=lambda:seq.read_strip(r,times,p,(-2.,2.),30)[0]
    v=test()
    assert v['grade']=='GREAT' and v['slide_shape']=='wifi' and v['onset']==times[24]
    r['slide']['stack_ids']=[2,3]
    assert test()['grade']=='UNCERTAIN'
    r['slide'].pop('stack_ids')
    p[22]=[0,0,1,0]
    assert test()['grade']=='UNCERTAIN'
    p[22:30]=[0,0,0,1]
    p[8]=[0,0,1,0]
    assert test()['grade']=='UNCERTAIN'
    p[8:16]=[1,0,0,0]
    r['kind']='BREAK'
    assert test()['grade']=='UNCERTAIN'


def test_pipeline():
    def reader(m,area,rows,tile_fn=None):
        z=Image.new('RGB',(160,160))
        return {(r['i'],k):tile_fn(z,r) if tile_fn else z for r in rows for k in range(len(r['times']))}
    def infer(x,meta):
        n=len(x)
        assert x.shape==(n,13,3,56,72) and meta.shape==(n,13,4)
        a=letters(13,5)
        a[4:10]=letters(6,1)
        return letters(n,1),np.stack([a]*n),np.ones((n,13,2))
    def slide(x):
        assert x.shape==(39,3,48,108)
        probs=np.zeros((39,4))
        probs[:,3]=1
        probs[31:36]=[0,0,1,0]
        return (probs,)
    net=SimpleNamespace(temporal=dict(sequence=infer,strip=slide),temporal_info=dict(sequence='mock',strip='mock'),model_id='mock')
    net.predict=lambda im:[dict(box=[27,49,148,90],grade='PERFECT',score=.88)]
    n=dict(i=1, q=1.,kind='BREAK',label='1',times=[.96,1.06,1.15],u=.62,v=.18,rect=[0,0,.5,.5],a=22.5)
    s=dict(n,i=2,q=2.,label='5',kind='SLIDE',slide=dict(start=1,route='w5',shape='wifi'))
    j=dict(id='synthetic',m=dict(fps='30/1'),rows=[n,s],at=0,area=[0,0,1,1],window=(0,4.),marks={},pending=set())
    j['sampling']={}
    mock = SimpleNamespace(frames=reader,prune=lambda q:None)
    with patch.object(neural,'load',return_value=net),patch.object(timeline,'Sampler',return_value=nullcontext(mock)):
        report,_=neural.run(j,{})
    assert report['recognized']==2 and report['marks']==2 and report['method']=='onnx_only'
    assert j['marks'][2]['event']['slide_shape']=='wifi'
    assert j['marks'][2]['event']['t']>2.45
    p=dict(source_stamp='test',offset=0.,notes=[dict(part='星头',type='break',t=1.,len=0),dict(part='滑尾',type='slide',t=2.,len=0)])
    assert mr.star_feedback(p,j,0.,4.)[1]['t']==j['marks'][2]['event']['t']
    # The actual export passes through ticket validation and core.enrich.
    # An accepted WiFi strip can appear more than 450 ms after the chart.
    import core, sight, arcade
    p.update(title='clock',difficulty='test',bpm=180,duration=4.,
             model_review={'mode':'test'},events=[])
    for note,key in zip(p['notes'],(1,5)):
        note.update(k=key,zone=None)
    meta=dict(video=__file__)
    with patch.dict(sight.tickets,{},clear=True):
        for item in j['marks'].values():
            event=item['event']
            assert event['feedback_time']==event['t']
            key=sight.bind_review(meta,event,item['rect'],item['rotation'],independent=True)
            p['events'].append(dict(event,evidence_id=key))
        p['star_feedback']=mr.star_feedback(p,j,0.,4.)
        sight.filter_events(meta,p,0.,4.,list(p['events']))
        assert len(p['events'])==2 and p['discarded']==0
        core.enrich(p)
        core.enrich(p)
        for e in p['events']:
            nid=e['noteId']
            assert e['chart_time']==float(nid)
            assert e['t']==j['final'][nid]['onset']!=e['chart_time']
            assert e['evidence_time']==j['marks'][nid]['event']['evidence_time']
        assert [x[0] for x in arcade.star_pulses(p,p['events'])]==[x['t'] for x in p['star_feedback']]
        sight.filter_events(meta,p,0.,4.,[dict(p['events'][1],feedback_time=2.)])
        assert not p['events'] and p['discarded']==1
    with TemporaryDirectory() as tmp:
        neural.save(j,p,Path(tmp))
        data=json.loads((Path(tmp)/'inference.json').read_text('utf8'))
        for row in data['rows']:
            d=row['decision']
            assert row['times'][d['frame']-1] >= d['onset']
            assert row['sequence'] and 'score_review' not in row



def test_timestamps():
    import subprocess
    with TemporaryDirectory() as tmp:
        name = str(Path(tmp)/'variable.mp4')
        cmd = ['ffmpeg','-v','error','-nostdin','-f','lavfi','-i','testsrc2=size=96x96:rate=30:duration=1',
               '-vf',"select='not(mod(n,2))+eq(n,11)'",'-fps_mode','vfr',
               '-c:v','libx264','-pix_fmt','yuv420p',name]
        subprocess.run(cmd, check=True)
        frames = list(timeline._decode(dict(video=name), .205, .651, 'format=rgb24', (96,96,3)))
        assert [round(t*30) for t,_ in frames]==[8,10,11,12,14,16,18]
        assert all(rgb.shape==(96,96,3) for _,rgb in frames)
        row = dict(i=4, q=.37, u=.5,v=.5,a=0.,scale=.20, times=[.258,.26,.354,.385,.611])
        j = dict(m=dict(video=name,width=96,height=96),area=[0.,0.,1.,1.],window=(.205,.651),
                 rows=[row],temporal_models={'sequence':'stub'},scene='dual')
        with patch.object(timeline,'cv2',None),timeline.Sampler(j,mr) as reader:
            reader.prune(row['q'])
            tiles = reader.frames(j['m'],j['area'],[row])
            assert len(tiles)==5 and tiles[4,0].size==(180,140)
            assert [round(t*30) for t in row['times']]==[8,8,11,12,18]
            assert .066<j['sampling']['max_gap']<.067
            assert not j['sampling']['bezel']
        assert len(seq._best_run([0,1],row['times']))==1
        # Sparse review uses the same native VFR frames, including clamped requests.
        sparse = dict(row,times=[.258,.26,.354,.385,.611])
        with patch.object(timeline,'cv2',None), timeline.Sampler(j,mr) as reader:
            fast = reader.frames(j['m'],j['area'],[sparse],single_pass=True)
            assert sparse['times']==row['times'] and not reader.history
            assert all(fast[key].tobytes()==tile.tobytes() for key,tile in tiles.items())
    repeated = [1.]*13
    v,_,_=seq.read_sequence(dict(i=4,q=1.,kind='TAP'),(-1.,1.),repeated,letters(1,1)[0],
                            letters(13,1),np.ones(13),lambda k:[],30)
    assert v['grade']=='UNCERTAIN'


def test_one_pass_tiles():
    # Binary fractions make equal-distance cases exact on every platform.
    stamps = [.125, .25, .3125, .375, .5, .5625, .8125]
    asks = [[.99, .0625, .1875, .1875], [.5, .6875, .82, .5625]]
    def decode(*args):
        for n, t in enumerate(stamps):
            yield t, np.full((5, 5, 3), n, dtype=np.uint8)
    job = dict(m=dict(width=640,height=640),area=[0,0,1,1],window=[0.,1.],
               rows=[dict(q=.4),dict(q=.6)],temporal_models={})
    def read(single):
        rows = [dict(i=i,times=ts.copy()) for i,ts in enumerate(asks)]
        with patch.object(timeline,'_decode',decode), patch.object(timeline,'cv2',None), \
             patch.object(mr,'tile',side_effect=lambda pic,r:pic.getpixel((0,0))[0]), \
             patch.object(mr,'stopped',return_value=False), timeline.Sampler(job,mr) as reader:
            assert reader.frames({},[],[],single_pass=single)=={}
            with patch.object(reader,'_project_frame',wraps=reader._project_frame) as project:
                actual = reader.frames({},[],rows,single_pass=single)
                for i, values in enumerate(asks):
                    for k, target in enumerate(values):
                        n = int(np.argmin(np.abs(np.array(stamps)-target)))
                        assert actual[i,k]==n and rows[i]['times'][k]==stamps[n]
                assert reader.stats['frames']==len(stamps) and reader.stats['max_gap']==.25
                if single:
                    assert project.call_count==len(set(actual.values())) and not reader.history
                    try: reader.frames({},[],rows,single_pass=True)
                    except ValueError: pass
                    else: raise AssertionError('reused a one-pass decoder')
                return actual
    assert read(False)==read(True)
    for stopped, empty in [(True,False),(False,True)]:
        if empty: stamps.clear()
        with patch.object(timeline,'_decode',decode), patch.object(timeline,'cv2',None), \
             patch.object(mr,'stopped',return_value=stopped), timeline.Sampler(job,mr) as reader:
            try: reader.frames({},[],[dict(i=1,times=[.1])],single_pass=True)
            except ValueError as exc: assert ('NS_TASK_STOPPED' in str(exc))==stopped
            else: raise AssertionError('accepted cancelled or empty stream')


def test_feedback_evidence():
    v = letters(1,0)[0]
    blank = letters(1,5)[0]
    color = np.zeros((13,4)); color[:,0]=1
    gate = np.zeros((13,2)); gate[4:10,1]=1
    arrows = np.zeros((13,3)); arrows[:,0]=1
    stamps = seq._times(1., [k/30 for k in range(-3,10)], (0.,8.))
    values = (v,color,None,gate,arrows)
    row = dict(i=2,q=1.,kind='BREAK')
    def judge():
        return seq._feedback_vote(row,(-.4,.6),stamps,values,blank,30)
    assert judge() is None
    color[:3] = [0,0,0,1]
    assert judge()['grade']=='NORMAL'
    arrows[5:8]=[0,1,0]
    assert judge() is None
    row['kind']='TAP'
    assert judge()['grade']=='NORMAL'
    # A bright lamp with no pink pulse cannot create a GREAT.
    v[:] = letters(1,2)[0]
    assert judge() is None
    color[4:10] = [0,1,0,0]
    assert judge()['grade']=='GREAT' and judge()['direction']=='FAST'
    arrows[6:9] = [1,0,0]
    assert judge() is None
    row['rivals']=[dict(q=1.15)]
    arrows[5:8]=[0,1,0]
    assert judge() is None


def test_arrow_split():
    first=dict(i=1,q=1.,label='3',kind='TAP')
    second=dict(first,i=2,q=1.15)
    def setup():
        j=dict(rows=[first,second],final={},signals={})
        for r in j['rows']:
            t=[1.06,1.093,1.126,1.16]
            r['sample_times']=t
            r['sequence_trace']=dict(timing=[2,1,1,1],timing_strength=[.99]*4,confidence=[.99]*4)
            j['final'][r['i']]=dict(noteId=r['i'],source='sequence',grade='GREAT',score=.991,
                                     onset=t[0],frame=1,track=[1,2,3,4])
            j['signals'][r['i']]=[dict(frame=k,score=.86,grade='GREAT',box=[40,46,140,84]) for k in (1,2,3)]
        return j
    j=setup()
    seq._lane_consistency(j)
    a,b = j['final'].values()
    assert (a['direction'],b['direction'])==('LATE','FAST')
    assert a['onset']==1.06 and b['onset']==1.093
    assert seq.distinct_repeats(second,b,first,a)
    for mode in ('same','unknown'):
        j=setup()
        for r in j['rows']:
            if mode=='same':
                r['sequence_trace']['timing']=[2]*4
            else:
                r['sequence_trace'].pop('timing')
        seq._lane_consistency(j)
        assert all(v['grade']=='UNCERTAIN' for v in j['final'].values())


def test_reflection():
    import core
    from copy import deepcopy
    p=dict(notes=[
        dict(k=4,zone=None,slide=dict(start=2,route='pp6>4')),
        dict(k=1,zone='D1'),dict(k=2,zone='E2'),dict(k=7,zone='B7'),
        dict(k=0,zone='C'),dict(k=8,zone='A8')])
    original=deepcopy(p['notes'])
    for _ in range(2):
        core.reflect_chart(p,'left-right')
        assert [n['k'] for n in p['notes']]==[5,1,8,2,0,1]
        assert p['notes'][0]['slide']==dict(start=7,route='qq3<5')
        assert [n['zone'] for n in p['notes']][1:]==['D1','E8','B2','C','A1']
    core.reflect_chart(p,'none')
    assert p['notes']==original
    p['events']=[dict(noteId=1)]
    try:
        core.reflect_chart(p,'left-right')
    except ValueError:
        pass
    else:
        raise AssertionError('graded chart was modified')


def test_holds():
    import core
    with TemporaryDirectory() as tmp,patch.object(core,'source_stamp',return_value='synthetic'):
        text=Path(tmp)/'maidata.txt'
        text.write_text('&title=Timed\n&inote_5=(128){4}1h,2h[4:1],3,4,E','utf-8')
        m=dict(duration=6.,width=600,height=800)
        p,errors=core.project(m,chart=str(text),level=5,offset=1.)
        assert not errors and len(p['notes'])==4
        assert p['notes'][0]['type']=='hold' and p['notes'][0]['len']==0.
        assert p['notes'][1]['len']>.4
        text.write_text('&inote_5=(128){4}1-5,2h[],3,4,E','utf-8')
        _,errors=core.project(m,chart=str(text),level=5,offset=1.)
        assert errors>=2


def test_geometric_sync():
    if timeline.cv2 is None:
        return
    import cv2, rim_alignment as rim, rhythm_alignment as rhythm, test_prep
    tilt=np.array([[218.,-9.,259.],[4.,216.,260.],[.044,-.04,1.]])
    image=np.zeros((512,512),np.uint8)
    edge=rim.project(tilt,rim.RAYS)
    markers=rim.project(tilt,rim.DOTS)
    cv2.polylines(image,[np.int32(np.rint(edge))],True,225,2,cv2.LINE_AA)
    assert rim.fit(image) is None
    for x,y in markers:
        cv2.circle(image,(round(float(x)),round(float(y))),6,243,-1,cv2.LINE_AA)
    found=rim.fit(image)
    assert found and found[1]==8
    assert np.linalg.norm(rim.project(found[0],rim.DOTS)-markers,axis=1).max()<4.
    # A single good image among unrelated images must not establish the plane.
    empty=np.zeros_like(image)
    assert rim._estimate([image]+[empty]*8) is None
    rng=np.random.default_rng(317)
    times=np.arange(0.,100.,1/30)
    data=np.zeros((len(times),5,8,4),np.float32)
    chart=[]
    for t,key in zip(np.arange(0.,91.,.245),rng.integers(1,9,372).tolist()):
        chart.append(dict(t=float(t),k=key,type='tap',len=0.))
        # Entirely simulated left-right mirror and small playback drift.
        dt=times-(2.35+1.002*t)
        k=8-key
        data[(dt>=0.)&(dt<=.132),3:,k,1]=150.
        data[(dt>=.080)&(dt<=.19),3:,k,3]=130.
    assert rhythm.align(times,np.zeros_like(data),chart) is None
    best=rhythm.align(times,data,chart)
    assert best and best['mirror']=='left-right' and abs(best['rate']-1.002)<.0006
    assert abs(best['motion_s']-2.35)<.03
    params,_,proof=test_prep.lane_timing({}, {},chart,best,None)
    assert params['mirror']=='left-right' and proof['anchors']==params['anchors']
    assert proof['requires_confirmation'] and proof['agreeing_windows']>=3
    assert abs(proof['anchors'][1][1]-(chart[-1]['t']*1.002+2.35))<.06
    try:
        test_prep.lane_timing({'mirror':'none'},{},chart,best,None)
    except ValueError:
        return
    raise AssertionError('conflicting mirror accepted')


def test_four_way_lane_sync():
    if timeline.cv2 is None:
        return
    import rhythm_alignment as rhythm
    # Expected source sectors in chart order, independent of core.mirror_key.
    lanes={'none':[0,1,2,3,4,5,6,7], 'left-right':[7,6,5,4,3,2,1,0],
           'up-down':[3,2,1,0,7,6,5,4], 'both':[4,5,6,7,0,1,2,3]}
    times=np.arange(0.,100.,1/30)
    data=np.zeros((len(times),5,8,4),np.float32)
    chart=[]
    rng=np.random.default_rng(317)
    for t,key in zip(np.arange(0.,91.,.245),rng.integers(1,9,372).tolist()):
        chart.append(dict(t=float(t),k=key,type='tap',len=0.))
        dt=times-(2.35+1.002*t)
        data[(dt>=0.)&(dt<=.132),3:,key-1,1]=150.
        data[(dt>=.080)&(dt<=.19),3:,key-1,3]=130.
    for mode,order in lanes.items():
        best=rhythm.align(times,data[:,:,order,:],chart)
        assert best and best['mirror']==mode and abs(best['rate']-1.002)<.0006
        assert abs(best['motion_s']-2.35)<.03
    symmetric=data+data[:,:,lanes['up-down'],:]
    assert rhythm.align(times,symmetric,chart) is None


def test_audio_mirror_fallback():
    import test_prep as prep
    meta=dict(video='synthetic.mp4',width=168,height=168,duration=36.)
    view=dict(ring=[0.,0.,1.,1.])
    # Three short windows at a known audio offset. Each key flashes once
    # in each window, two frames after the audio hit. No video is opened.
    frames=range(12,90,10)
    chart=[dict(t=at+i/30-2.,k=k,type='tap',part='',len=0.)
           for at in (1.7,15.4,29.) for k,i in enumerate(frames,1)]
    chart.append(dict(t=30.,k=1,type='hold',part='',len=0.))
    yy,xx=np.mgrid[:168,:168]
    sectors=((np.arctan2(xx-84,84-yy)*4/np.pi)%8).astype(int)
    def flashes(order,paired=False):
        raw=np.zeros((99,168,168,3),np.uint8)
        for key,(frame,lane) in enumerate(zip(frames,order)):
            mask=sectors==lane
            if paired:mask|=sectors==key
            raw[frame+2:frame+4,:,:,0][:,mask]=255
        return raw.tobytes()
    def timing(raw,windows=3,ambiguous=False,**options):
        audio=dict(audio_s=2.,ambiguous=ambiguous)
        with (patch.object(prep,'ticket'),patch.object(prep.sight,'layout',return_value=view),
              patch.object(prep.core,'project',return_value=(dict(notes=chart),0)),
              patch.object(prep,'audio_offset',return_value=audio),
              patch.object(prep.core,'run',side_effect=[raw]*windows+[b'']*(3-windows)) as decode):
            result,_,hint=prep.timing(meta,dict(chart='synthetic.txt',**options))
            assert decode.call_count==(0 if hint['source']=='provided' else 3)
            return result,hint
    for mode,order in (('left-right',[7,6,5,4,3,2,1,0]),('up-down',[3,2,1,0,7,6,5,4]),
                       ('both',[4,5,6,7,0,1,2,3]),('none',list(range(8)))):
        raw=flashes(order)
        params,hint=timing(raw)
        assert hint['mirror']==params['mirror']==mode
        assert hint['source']=='audio_motion' and hint['agreeing_windows']==3
        assert params['offset']==2.05
        params,hint=timing(raw,windows=2,mirror=mode)
        assert params['mirror']==mode and hint['motion_s']==2.05
    both=flashes([4,5,6,7,0,1,2,3])
    params,hint=timing(both,windows=2)
    assert params['mirror']=='none' and hint['source']=='audio_only'
    symmetric=flashes([4,5,6,7,0,1,2,3],paired=True)
    params,hint=timing(symmetric)
    assert params['mirror']=='none' and hint['source']=='audio_only'
    for raw,options in ((both,dict(mirror='up-down')),(symmetric,dict(ambiguous=True))):
        try:
            timing(raw,**options)
        except prep.sight.Reject as exc:
            assert exc.code=='NS_TIMING_UNCERTAIN'
        else:
            raise AssertionError('conflicting or ambiguous motion accepted')
    for timing_args in (dict(offset=2.),dict(anchors=[[0.,2.],[30.,32.]])):
        params,hint=timing(None,mirror='up-down',**timing_args)
        assert params['mirror']==hint['mirror']=='up-down' and hint['source']=='provided'


def test_sidecar_dependencies():
    # A partial copy must fail before loading any of the remaining models.
    net = SimpleNamespace(model_id='a'*64, provider='CPUExecutionProvider')
    with TemporaryDirectory() as tmp:
        filename = Path(tmp)/'judge.onnx'
        path = filename.with_suffix('.bundle.json')
        for key in ('impact', 'glyph', 'motion', 'contact', 'rim', 'arrival', 'strike', 'ribbon'):
            data = dict(schema=seq.SCHEMA, judge=net.model_id, sequence='a'*64)
            data[key] = 'a'*64
            path.write_text(json.dumps(data), 'utf-8')
            with patch.object(seq, 'Model', side_effect=AssertionError('loaded partial bundle')):
                try:
                    seq.attach(net, filename)
                except ValueError:
                    pass
                else:
                    raise AssertionError(key)
        assert not hasattr(net, 'temporal')


def test_critical_break_tail():
    # A positive BREAK ribbon needs the printed word on three distinct
    # frames and a preceding, matching arrival. No flat single-frame shortcut.
    row = dict(i=7, kind='BREAK', q=2., slide=dict(start=1, route='-5', shape='normal'))
    times = [row['q']+(n-15)/30 for n in range(39)]
    values = np.full(39, 3)
    values[15:19] = 0
    trace = dict(letter=values, confidence=np.ones(39)*.98)
    hit = np.zeros((39, 4))
    hit[15, 0] = .98
    phase = np.zeros((39, 3))
    phase[:15, 0] = phase[15, 1] = phase[16:, 2] = .99
    glyph = np.zeros((39, 4))
    glyph[15:19, 0] = .99

    def result(item=row, stamps=times, hidden=False):
        return seq.break_ribbon(item, stamps, (-2.,2.), trace, (hit, phase, glyph), hidden, 30)

    read = result()
    assert read['grade'] == 'CRITICAL_PERFECT' and read['onset'] == times[15]
    assert not result(dict(row,slide={})) and not result(dict(row,kind='TAP'))
    assert not result(dict(row,slide=dict(row['slide'],stack_ids=[7,8])))
    assert not result(hidden=True)
    assert not result(stamps=times[:15]+[times[15]]*4+times[19:])
    hit[15,0] = 0.
    assert not result()
    hit[15,0] = .98
    glyph[14,1] = .8
    assert not result()


def test_arrival():
    # A late ribbon turning green after the head has already left the ring.
    row = dict(i=80, kind='SLIDE', label='2', q=4., slide={'shape':'normal'})
    times = [4. + (k-15)/30 for k in range(39)]
    hit = np.eye(5)[[4]*39]
    phase = np.eye(4)[[3]*39]
    symbol = np.eye(4)[[3]*39]
    hit[20:23] = np.eye(5)[2]
    phase[17:20] = np.eye(4)[0]
    phase[20:22] = np.eye(4)[1]
    phase[22:27] = np.eye(4)[2]
    symbol[21:26] = np.eye(4)[2]
    info = dict(letter=symbol.argmax(1), confidence=np.ones(39))
    def read(item=row, span=(-2., 2.), stamps=times):
        return seq._arrival_vote(item, stamps, span, info, (hit,phase,symbol), False, 30)
    event = read()
    assert event['grade']=='GOOD' and event['onset']==times[20] and event['frame']==22
    assert read(dict(row, slide=dict(shape='normal', stack_ids=[81]))) is None
    assert read(span=(-.25, 2.)) is None
    assert read(stamps=[4.]*39) is None
    hit[8:11] = np.eye(5)[2]
    assert read() is None
    hit[8:11] = np.eye(5)[4]
    phase[17:20] = np.eye(4)[3]
    assert read() is None


def test_impact_and_motion():
    from motion_review import observed_motion, occluded_feedback
    times = [1. + (k-3)/30 for k in range(13)]
    row = dict(i=9, kind='BREAK', label='2', q=1., sample_times=times)
    word = letters(13, 5)
    word[3:6] = np.eye(6)[1]
    arrows = np.array([0]*3 + [1]*3 + [0]*7)
    info = dict(votes=np.eye(6)[1], letter=word.argmax(1), confidence=np.ones(13),
                support=np.ones(13), timing=arrows, timing_strength=np.ones(13))
    state = np.eye(4)[[3]*13]
    state[3:5] = np.eye(4)[1]
    pulse = (np.eye(6)[1], np.eye(13)[3], state, np.eye(3)[1])
    starts = np.eye(7)[[6]*13]
    starts[3:6] = np.eye(7)[2]
    motion = (np.eye(7)[2], starts, state, np.eye(3)[1], starts)
    def read(item=row, stamps=times, hidden=False):
        span = (-.42, .5)
        return (seq._impact_vote(item, span, stamps, info, pulse, word, hidden, 30),
                observed_motion(item, stamps, span, info, pulse, word, motion, hidden, 30))
    for event in read():
        assert event['grade']=='PERFECT' and event['direction']=='FAST'
        assert event['frame']==4 and event['onset']==1.
    assert not any(read(item=dict(row,kind='TAP')))
    assert not any(read(stamps=[1.]*13))
    assert not any(read(hidden=True))
    arrows[4] = 2
    assert not any(read())
    # Yellow feedback from the preceding key cannot prove a new contact.
    choice = dict(grade='NORMAL', source='feedback', onset=1.)
    empty = (np.eye(7)[0], np.eye(7)[[6]*13], np.eye(4)[[3]*13], np.eye(3)[0], starts)
    assert occluded_feedback(row, (-.1,.1), choice, pulse, empty)
    assert not occluded_feedback(row, (-.5,.5), choice, pulse, empty)


def test_fading_word():
    # End of a jack: the first five frames still show the preceding CP.
    import r8_review
    def check(boxes=(), *, revived=False, next_gap=.8, repeat=False, flat=False,
              different=False, late_text=False, boxed=False, far=False):
        q = 2.
        t = [round(q+k/30,6) for k in range(-3,10)]
        if repeat:
            t[10:] = [t[9]]*3
        prev = dict(i=1,q=q-(.45 if far else 4/30),kind='TAP',label='3',
                    sample_times=[round(q+k/30,6) for k in range(-7,6)])
        row = dict(i=2,q=q,kind='TAP',label='3',rect=[.1,.2,.2,.1],a=0,
                   sample_times=t, nearby=[dict(q=prev['q'],noteId=1)])
        word = [0]*5+[5]*8
        support = [.01,.02,.36,.55,.51,.25]+[.01]*7
        if revived:
            word[6:9] = [0]*3
            support[6:9] = [.97]*3
        if late_text:
            word[9:] = [4]*4
        row['sequence_trace'] = dict(letter=word,confidence=[.98]*13,support=support,
                                     flat_before_key=flat)
        first = dict(grade='PERFECT' if different else 'CRITICAL_PERFECT',source='sequence',
                     onset=prev['q'],track=[3,4,5,6,7,8],box_score=.87)
        last = dict(grade='NORMAL',source='feedback',effect='yellow',frame=7,onset=t[3])
        if boxed:
            last.update(grade='CRITICAL_PERFECT',source='sequence',box=[40,40,135,83])
        job = dict(rows=[prev,row],final={1:first,2:last},signals={1:[],2:[]},mode_name='test',
                   marks={},pending=set())
        if next_gap<.8:
            job['rows'].append(dict(i=3,kind='TAP',q=q+next_gap,label='3'))
            job['final'][3] = dict(grade='PERFECT')
        span = seq.neighbors(job['rows'])[2]
        images = {(2,k):Image.new('RGB',(180,140),(k,90,114)) for k in range(13)}
        def predict(net,image):
            r,g,b = image.getpixel((0,0))
            return boxes.get(r,[]) if boxes and g!=b else []
        seq._probe_key_miss(job,row,span,images,None,predict,30)
        seq.guard_key_words(job,30)
        assert job['final'][1]==first
        neural.record(job,row)
        if job['pending']:
            assert r8_review.conflict(row,[],dict(grade='CRITICAL_PERFECT'))
            assert not job['marks']
        if job['marks']:
            event=job['marks'][2]['event']
            assert event['t']==t[9] and event['evidence_time']==t[11]
        return job['final'][2]['grade']
    miss = dict(grade='MISS',box=[63,45,119,78],score=.88)
    pair = {9:[miss],10:[miss],11:[dict(miss,score=.92)]}
    assert check()=='UNCERTAIN'
    assert check(pair)=='MISS'
    assert check(pair,revived=True)=='NORMAL'
    assert check(pair,boxed=True)=='CRITICAL_PERFECT'
    assert check(pair,different=True)=='NORMAL'
    assert check(pair,far=True)=='NORMAL'
    assert check(pair,far=True,late_text=True,boxed=True)=='UNCERTAIN'
    for opts in [dict(repeat=True),dict(flat=True),dict(next_gap=.28)]:
        assert check(pair,**opts)=='UNCERTAIN'
    for hits in [{9:[miss]}, {9:[miss],11:[dict(miss,ambiguous=True)]},
                 {9:[miss],11:[dict(miss,box=[0,45,119,78])]},
                 {9:[miss],11:[dict(miss,box=[89,45,145,78])]},
                 {9:[miss],11:[miss],10:[dict(miss,grade='GOOD')]}]:
        assert check(hits)=='UNCERTAIN'


def test_separate_loss_words():
    # Native frames 60–62 and 64–66 show separate words. Both crops see
    # blank frame 63 and assign the other word to the neighbouring note.
    def pair(code=2,q=2.04,blank=True):
        grade = seq.detector.CLASSES[code]
        def read(i, q, span, first):
            row = dict(i=i, q=q, label='3', kind='TAP', nearby=[dict(noteId=3-i)])
            ids = np.arange(-3,10) + round(q*30)
            times = (ids/30).tolist()
            visible = ((ids >= 60) & (ids <= 66) & ((ids != 63) | (not blank)))
            letters = np.eye(6)[np.where(visible,code,5)]
            support = np.where((ids >= first) & (ids < first+3), .99, .01)
            def find(k):
                return [dict(grade=grade, score=.97, box=[40,46,140,84])] if visible[k] else []
            vote, _, trace = seq.read_sequence(row,span,times,np.eye(6)[code],letters,support,find,30)
            row.update(sample_times=times,sequence_trace=trace)
            return row,vote
        left,a = read(1,q,(-1.,.12),60)
        right,b = read(2,q+.12,(-.12,1.),64)
        job = dict(rows=[left,right],final={1:a,2:b})
        seq._verify_links(job)
        if blank:
            assert b['grade']==grade
        return right,b,left,job['final'][1]
    for code in (2,3):
        assert seq.distinct_repeats(*pair(code))
    assert seq.distinct_repeats(*pair(3,q=2.))
    assert pair(3,q=2.,blank=False)[3]['grade']=='UNCERTAIN'
    right,b,left,a = pair()
    for change in (dict(label='4'),dict(kind='BREAK'),dict(q=2.12),dict(rivals=[{}]),
                   dict(nearby=[dict(noteId=3)]),dict(slide={})):
        assert not seq.distinct_repeats(dict(right,**change),b,left,a)
    for change in (dict(grade='GOOD'),dict(score=.80),dict(box_score=.72),
                   dict(box=[0,46,140,84]),dict(track=b['track'][:2]),dict(onset=a['onset'])):
        assert not seq.distinct_repeats(right,dict(b,**change),left,a)
    times = right['sample_times'][:]
    times[b['track'][1]-1] = b['onset']
    assert not seq.distinct_repeats(dict(right,sample_times=times),b,left,a)
    for field,weak in (('letter',2),('confidence',.60),('support',.70)):
        right,b,left,a = pair()
        left['sequence_trace'][field][left['sample_times'].index(63/30)] = weak
        assert not seq.distinct_repeats(right,b,left,a)
    right,b,left,a = pair()
    left['sequence_trace']['support'][left['sample_times'].index(b['onset'])] = .98
    assert not seq.distinct_repeats(right,b,left,a)


def test_late_key_onset():
    # Onset comes from the first usable box, not an earlier cropped one.
    def check(gap):
        r = dict(i=1,q=2.,kind='TAP',label='3',u=.6,v=.5,a=0,times=[1.965,2.06,2.155])
        j = dict(rows=[r],window=(0.,4.),mode_name='test',m={},area=[],signals={},final={})
        def infer(x,info):
            scores = np.array([[.6,0.,0.,0.,.4,0.]])
            return scores,letters(13,5)[None],np.zeros((1,13,2))
        def late(*args):
            return {1:[2.19,2.25,2.31,2.37]}, {(1,k):k for k in range(4)}
        def frames(*args):
            return {(1,k):Image.new('RGB',(180,140)) for k in range(13)}
        def predict(net,k):
            return [dict(grade='MISS',score=.99 if not k else .87,box=[0 if not k else 65,46,117,78])]
        net = SimpleNamespace(temporal={'sequence':infer})
        reader = SimpleNamespace(frames=frames,late_frames=late)
        seq._read_notes(j,[r],net,reader,{1:(-1.,gap)},30,predict,neural.delayed_miss)
        return j['final'][1]
    assert check(.8)['onset']==2.25
    assert check(.37)['grade']=='UNCERTAIN'


def test_grey_key_views():
    image = Image.new('RGB',(180,140),(10,85,130))
    miss = dict(grade='MISS',box=[63,45,119,78],score=.88)
    def check(original=(),neutral=miss,luma=miss):
        def predict(net,frame):
            r,g,b = frame.getpixel((0,0))
            if r!=b:
                return list(original)
            v = neutral if r==10 else luma
            return [v] if v else []
        return seq._key_miss_boxes(None,image,predict)
    assert check()==[dict(miss,grey_views=True)]
    assert check(luma=dict(miss,score=.82))[0]['score']==.82
    for bad in [None,dict(miss,score=.76),dict(miss,ambiguous=True),
                dict(miss,box=[84,45,140,78]),dict(miss,grade='GOOD')]:
        assert not check(neutral=bad) and not check(luma=bad)
    for raw in [[dict(miss,grade='GOOD')],[dict(miss,ambiguous=True)],[miss,miss]]:
        assert check(original=raw)==raw


def test_same_flash_contact():
    import pending_review
    from copy import deepcopy
    def make(dt=.067, direction='LATE', lane='7', grade='GREAT'):
        # The selected frames are 200 ms apart, the two onsets only 67 ms.
        a = dict(i=1,q=.92,kind='TAP',label='7',rect=[.2,.3,.2,.1],a=0,
                 sample_times=[1.,1.033])
        b = dict(a,i=3,q=1.052,label=lane,sample_times=[1.+dt,1.2])
        first = dict(noteId=1,grade='GREAT',frame=1,onset=1.,source='contact',
                     direction='LATE',track=[1,2],score=.99)
        second = dict(noteId=3,grade=grade,frame=2,onset=1.+dt,source='sequence',
                      direction=direction,track=[1,2],score=.99)
        return dict(mode_name='test',rows=[a,b],final={1:first,3:second},
                    pending=set(),marks={})
    def prepare(j):
        for r in j['rows']:
            neural.record(j,r)
        return j
    # Strictly below 88 ms is ambiguous. Moving the same pair along the
    # timeline must not change the result, including on a second pass.
    for start in (1.06, 68.06, 142.0):
        for gap in (.080, .087999, .088, .088001, .089):
            for reverse in (False, True):
                j = make(gap)
                times = [start, round(start+gap, 6)]
                if reverse:
                    times.reverse()
                for r, t in zip(j['rows'], times):
                    v = j['final'][r['i']]
                    r['q'] = t
                    r['sample_times'] = [t, t+.02]
                    v['onset'] = t
                prepare(j)
                kept = deepcopy(j['marks'][3])
                for _ in range(2):
                    neural.guard_contact_overlap(j)
                    assert j['marks'][3] == kept
                    assert j['pending'] == ({1} if gap < .088 else set())
                    assert set(j['marks']) == ({3} if gap < .088 else {1, 3})
    j = prepare(make())
    kept = deepcopy(j['marks'][3])
    j['rows'].reverse()
    neural.guard_contact_overlap(j)
    assert j['pending']=={1} and j['marks']=={3:kept}
    assert j['final'][1]['grade']=='UNCERTAIN' and j['final'][3]['onset']==1.067
    pending_review.begin(j,True)
    assert j['pending_review']['state']=='skipped'  # 1/2 exceeds 8%
    before = deepcopy(j)
    neural.guard_contact_overlap(j)
    assert j==before
    for j in [make(.09),make(direction='FAST'),make(grade='GOOD'),make(lane='6'),
              dict(make(),mode_name='practice')]:
        prepare(j)
        before = deepcopy(j)
        neural.guard_contact_overlap(j)
        assert j==before
    for change in ('rect','slide','bad_mark','restart'):
        j = make()
        if change=='rect':j['rows'][1]['rect']=[.1,.1,.1,.1]
        if change=='restart':j['final'][1].update(source='native',restart_with=3)
        prepare(j)
        if change=='slide':j['rows'][1]['slide']={}
        if change=='bad_mark':j['marks'][1]['event']['t']+=.005
        before = deepcopy(j)
        neural.guard_contact_overlap(j)
        assert j==before
    j = prepare(make(direction=None))
    neural.guard_contact_overlap(j)
    assert j['pending']=={1}


def test_same_grade_contacts():
    # A 60 fps capture showing two overlapping letters on one button.
    old = dict(sample_times=[.0, .03333, .06667, .10])
    value = dict(grade='GREAT', onset=0., frame=1, track=[1,2,3,4])
    row = dict(sample_times=[.05, .08333, .11667, .15],
               sequence_trace={'new_hit': {'onset':[.09,.61,.25,.05]}})
    new = dict(grade='GREAT', onset=.08333, frame=2, track=[2,3], direction='FAST')
    assert not seq._separate_contacts(row, dict(new,track=[2]), old, value)
    assert seq._separate_contacts(row, new, old, value)
    assert new['onset']==.11667 and new['frame']==3 and new['track']==[3]
    assert value['onset']==0.
    for start in (1.06, 68.06, 142.0):
        for gap in (-.088, .087999, .088, .088001):
            t = round(start+gap, 6)
            prior = dict(value, onset=start, track=[1])
            vote = dict(grade='GREAT', onset=t, frame=1, track=[1])
            assert seq._separate_contacts(dict(sample_times=[t], sequence_trace={}), vote,
                                          dict(sample_times=[start]), prior) == (gap >= .088)
            assert vote['onset'] == t


def test_bloom():
    from motion_review import observed_touch
    row = dict(i=23, kind='TOUCH', label='E7', q=3.)
    times = [3. + (k-3)/30 for k in range(13)]
    phase = np.eye(4)[[0]*3+[1]*2+[2]*5+[3]*3]
    for hidden in (True, False):
        c = 0 if hidden else 1
        event = np.eye(4)[[3]*3+[c]*3+[3]*7]
        symbol = np.eye(5)[[0]*3+[c+1]*3+[4]*7]
        word = letters(13, 5)
        if not hidden:
            word[3:6] = np.eye(6)[0]
        trace = dict(votes=np.eye(6)[5 if hidden else 0],
                     letter=word.argmax(1), confidence=np.ones(13))
        def read(item=row, stamps=times):
            return observed_touch(item, stamps, (-1.,1.), trace, (event,phase,symbol), hidden, 30)
        vote = read()
        assert vote['grade']=='NORMAL' and vote['onset']==3.
        assert read(stamps=[3.]*13) is None
        assert read(dict(row,kind='HOLD')) is None
        event[7] = np.eye(4)[2]
        assert read() is None
        event[7] = np.eye(4)[3]
        trace['letter'][4] = 4
        assert read() is None


def test_contact():
    from motion_review import fresh_contact
    row = dict(i=2, label='7', q=4., kind='BREAK')
    t = [4. + (k-3)/30 for k in range(13)]
    hit = np.eye(6)[[5]*3 + [1]*3 + [5]*7]
    step = np.eye(4)[[0]*3 + [1]*2 + [2]*3 + [3]*5]
    motion = np.eye(7)[[6]*3 + [2]*3 + [6]*7]
    speed = np.eye(3)[[0]*3 + [1]*2 + [0]*8]
    trace = dict(letter=hit.argmax(1), confidence=hit.max(1),
                 timing=speed.argmax(1), timing_strength=speed.max(1))
    pulse = (np.eye(6)[1], np.eye(13)[3], step, np.eye(3)[1])
    model = (np.eye(7)[2], motion, step, np.eye(3)[1], motion)
    cues = (hit, step, hit, np.eye(5)[[0]*13], speed)
    def detect(stamps=t, span=(-.44,.5), item=row):
        return fresh_contact(item, stamps, span, trace, pulse, hit, model, cues, False, 30)
    v = detect()
    assert v['grade']=='PERFECT' and v['direction']=='FAST' and v['source']=='contact'
    assert v['onset']==4. and v['frame']==4 and min(v['track'])==4
    assert detect([4.]*13) is None
    assert detect(span=(-.062,.5)) is None
    assert detect(item=dict(row, kind='TAP')) is None
    step[:3] = np.eye(4)[3]
    assert detect() is None


def test_lamp():
    from motion_review import reflected_light, rim_contact
    t = np.arange(-3,10)/30 + 3.
    row = dict(i=4, label='8', kind='TAP', q=3.)
    rgb = np.full((13,16,80,3), 50, np.uint8)
    # Only two adjacent cells emerge from a sleeve after impact.
    rgb[4:7,1:5,16:32] = (196,129,166)
    hue = np.eye(4)[[3]*4+[1]*3+[3]*6]
    def patch(pixels=rgb, grade=2, stamps=t):
        return reflected_light(stamps, 3, pixels, hue, grade)
    assert np.flatnonzero(patch()).tolist()==[4,5,6]
    assert patch(grade=3) is None
    assert patch(stamps=np.zeros(13)) is None
    assert patch(np.repeat(rgb[4:5],13,axis=0)) is None
    single = rgb.copy()
    single[:,:,24:] = 50
    assert patch(single) is None
    yellow = rgb.copy()
    yellow[4:7,1:5,16:32] = (200,180,100)
    assert patch(yellow) is None
    step = np.eye(4)[[3]*3+[1]*2+[2]*3+[3]*5]
    words = letters(13,5)
    starts = np.eye(7)[[6]*3+[3]*3+[6]*7]
    trace = dict(letter=words.argmax(1), confidence=words.max(1))
    pulse = (np.eye(6)[2], np.eye(13)[3], step, np.eye(3)[0])
    motion = (np.eye(7)[3], starts, step, np.eye(3)[0], starts)
    edge = (words, step, words, np.eye(5)[[4]*13], np.eye(3)[[0]*13])
    rim = (np.eye(4)[[3]*13], step, hue)
    def detect(pixels=rgb, span=(-1.,1.)):
        return rim_contact(row,t.tolist(),span,trace,pulse,words,motion,edge,
                           rim,pixels,False,30)
    v = detect()
    assert v['grade']=='GREAT' and v['onset']==3. and 'direction' not in v
    assert v['frame']==5 and t[v['frame']-1]>=v['onset']
    assert detect(yellow) is None and detect(single) is None
    assert detect(span=(-.15,.15)) is None


def test_late_touch():
    from motion_review import touch_loss, touch_transition
    t = [3. + (k-3)/30 for k in range(13)]
    row = dict(i=6, kind='TOUCH', label='D3', q=3.)
    words = letters(13,5)
    words[-1] = np.eye(6)[4]
    trace = dict(votes=np.eye(6)[4],letter=words.argmax(1),confidence=words.max(1))
    event = np.eye(4)[[3]*12+[2]]
    phase = np.eye(4)[[3]*12+[1]]
    still = np.eye(5)[[4]*12+[3]]
    def read(func=touch_loss):
        return func(row,t,(-1.,1.),trace,(event,phase,still),False,30)
    assert read() is None
    trace['late_touch'] = dict(confirmed=[t[-1],t[-1]])
    assert read() is None
    trace['late_touch']['confirmed'].append(t[-1]+1/30)
    v = read()
    assert v['grade']=='MISS' and v['frame']==13 and v['onset']==t[-1]
    assert read(touch_transition) is None
    trace['touch_conflict'] = True
    assert read() is None
    event = np.eye(4)[[3]*3+[1]*3+[3]*7]
    still = np.eye(5)[[0]*3+[2]*3+[4]*7]
    phase = np.eye(4)[[0]*3+[1]*2+[2]*4+[3]*4]
    trace = dict(votes=np.eye(6)[0],letter=[5]*13,confidence=np.ones(13))
    assert read(touch_transition)['grade']=='NORMAL'
    phase[:3] = np.eye(4)[3]
    assert read(touch_transition) is None


def test_oriented_branches():
    for delta,angle in enumerate((90,52,67,80,90,90,57,23)):
        end = (8-delta)%8+1
        assert seq.direction(dict(start=1,route=f'pp{end}'))==angle
        assert seq.direction(dict(start=1,route=f'qq{delta+1}'))==180-angle
        assert seq.direction(dict(start=5,route=f'-1pp{end}'))==angle
    t = [4. + (k-15)/30 for k in range(39)]
    p = np.eye(4)[[3]*15+[0]*5+[3]*19]
    empty = np.eye(4)[[3]*39]
    def run(b, angle, hidden=False):
        job = dict(rows=[],final={},signals={},sampling=dict(hidden_letters=hidden))
        for i,a,e in [(6,angle,b),(5,52,p)]:
            slide = dict(shape='normal', stack_ids=[5,6])
            job['rows'].append(dict(i=i,q=4.,label='4',slide=slide,kind='SLIDE',
                                    _branch=(t,a,p,e)))
            job['final'][i] = dict(grade='UNCERTAIN')
        seq._apply_branches(job,{5:(-1.,0.),6:(0.,1.)},30)
        assert all('_branch' not in r for r in job['rows'])
        return [v['grade'] for v in job['final'].values()]
    assert run(p,115)==['NORMAL']*2
    assert run(empty,115)==['UNCERTAIN']*2
    assert run(p,52)==['UNCERTAIN']*2
    assert run(p,115,True)==['UNCERTAIN']*2
    bad = p.copy()
    bad[16] = np.eye(4)[1]
    assert run(bad,115)==['UNCERTAIN']*2


def test_ribbon_evidence():
    t = [4. + (k-15)/30 for k in range(39)]
    row = dict(i=14,q=4.,label='3',kind='SLIDE',slide=dict(shape='normal',start=7,route='-3'))
    hit = np.eye(5)[[4]*39]
    phase = np.eye(4)[[3]*39]
    chip = np.eye(4)[[3]*39]
    hit[15:18] = np.eye(5)[0]
    phase[12:15] = np.eye(4)[0]
    phase[15:17] = np.eye(4)[1]
    phase[17:22] = np.eye(4)[2]
    chip[15:19] = np.eye(4)[0]
    trace = dict(letter=chip.argmax(1),confidence=chip.max(1))
    vote = dict(source='strip',onset=t[18],grade='CRITICAL_PERFECT',track=[19])
    signals = (hit,phase,chip)
    assert seq._first_strip(row,vote,t,(-1.,1.),trace,signals)==15
    assert vote['onset']==t[15] and vote['track']==[16,19]
    def read():
        return seq.supplemental_ribbon(row,t,(-1.,1.),trace,signals,False,30,{})
    assert read()['grade']=='NORMAL'
    trace['letter'][16] = 2
    assert read() is None
    trace['letter'][16] = 0
    hit[16] = np.eye(5)[1]
    assert read() is None
    hit[16] = np.eye(5)[0]
    row['slide']['stack_ids'] = [14,15]
    assert read() is None


def test_restarted_word():
    import sight
    stamps = [1+(n-3)/60 for n in range(13)]
    widths = [92,91,89,84,80,75,83,80,77,74,72,70,69]
    boxes = [[dict(grade='GREAT' if n>=3 else 'PERFECT',score=.91,
                   box=[90-w//2,41,90+w//2,72])] for n,w in enumerate(widths)]
    glyph = np.repeat(np.eye(6)[[1]*3+[2]*10,None,:],4,axis=1)
    arrow = np.eye(3)[[2]*3+[1]*10]
    phases = np.eye(4)[[0]*3+[1]*2+[2]*8]
    contact = (glyph[:,0],phases,glyph[:,0],None,None)
    row = dict(i=1,kind='HOLD',label='8',q=1.01,sample_times=stamps,
               _native=(stamps,list(range(13)),glyph,arrow,boxes),
               _votes=((np.eye(6)[2],),None,contact))
    other = dict(i=2,kind='BREAK',label='8',q=1.073)
    following = dict(noteId=2,grade='GREAT',onset=1.05,direction='FAST')
    def check():
        return native.restarted_word(row,other,{},following)
    first,data = check()
    assert first['track']==[4,5,6] and first['onset']==1.0
    assert data['restart']==7 and first['restart_with']==2
    good_box = boxes[6][0]['box']
    boxes[6][0]['box'] = boxes[5][0]['box']
    assert check() is None
    boxes[6][0]['box'] = good_box
    stamps[4]=stamps[3]
    assert check() is None
    stamps[4]=1.+1/60
    other['label']='7'
    assert check() is None
    other['label']='8'
    following['direction']='LATE'
    assert check() is None
    following['direction']='FAST'
    assert check()
    meta=dict(video=__file__)
    with patch.dict(sight.tickets,{},clear=True):
        def run(link=True,lane=8,overlap=False):
            p=dict(notes=[dict(k=k,t=q,type='tap',len=0.,part='',zone=None)
                          for k,q in [(8,1.01),(lane,1.073)]],
                   offset=0.,model_review=dict(mode='test'))
            pairs=sight.confirmed_restarts({1:first,2:following}) if link else {}
            events=[]
            for i,t in [(1,1.),(2,1.05)]:
                ev=dict(noteId=i,t=t,feedback_time=t,grade='GREAT',basis='judge',
                        observed='GREAT',direction='FAST',restart_with=3-i,
                        evidence_time=1.05 if overlap else t)
                key=sight.bind_review(meta,ev,[.1,.1,.3,.2],0,
                                      independent=True,restart=pairs.get(i))
                events.append(dict(ev,evidence_id=key))
            sight.filter_events(meta,p,0.,2.,events)
            return len(p['events'])
        assert run()==2
        assert run(link=False)==run(lane=4)==run(overlap=True)==1


def test_native_pair():
    t = [1. + (k-6)/60 for k in range(19)]
    kinds = [5]*6+[1]+[3]*12
    words = np.repeat(np.eye(6)[kinds,None,:],4,axis=1)
    direction = np.eye(3)[[0]*6+[1]*13]
    boxes = [[] for _ in range(6)]+[
        [dict(grade='PERFECT' if a==1 else 'GOOD',score=.91,box=[51,44,129,75])]
        for a in kinds[6:]]
    def item(n,q):
        return dict(i=n,kind='BREAK',q=q,label='3',sample_times=t[:13],
                    _native=(t,list(range(len(t))),words,direction,boxes))
    a,b = item(5,1.), item(6,1.12)
    def check():
        return native.consecutive_words(a,b,{},{},1.48)
    out=check()
    assert out[0][0]['grade']=='PERFECT' and out[1][0]['grade']=='GOOD'
    assert out[0][0]['track']==[7] and out[1][0]['track']==[8,9,10]
    assert out[1][0]['onset']>out[0][0]['onset']
    words[6,1:] = np.eye(6)[5]
    assert check() is None
    words[6,1:] = np.eye(6)[1]
    direction[8]=np.eye(3)[2]
    assert check() is None
    direction[8]=np.eye(3)[1]
    boxes[6][0]['ambiguous']=True
    assert check() is None


def test_native_sampling():
    stamps=[3.+(n-3)/30 for n in range(13)]
    stamps[2]=stamps[1]
    row=dict(i=1,q=3.,kind='TAP',label='5',sample_times=stamps,
             sequence_trace=dict(letter=[5]*3+[2]*10))
    images={(1,n):Image.new('RGB',(180,140)) for n in range(13)}
    job=dict(final={1:dict(grade='UNCERTAIN')},signals={1:[]})
    def recognize(x):
        assert x.shape==(48,3,56,112)
        scores=letters(48,5)
        scores[12:14] = np.eye(6)[2]
        return scores,
    reads=[]
    def predict(net,crop):
        reads.append(crop)
        return []
    net=SimpleNamespace(temporal=dict(contact=True,glyph=recognize,timing=True))
    seq._observe_native(job,[row],images,net,None,{1:(-1.,1.)},30,predict)
    t,original,views,_,_=row['_native']
    assert len(t)==len(set(t))==12 and 2 not in original and views.shape==(12,4,6)
    assert len(reads)==1


def test_moving_edge_and_clock():
    """Two models, the characters and an independent onset must agree."""
    stamps = [5. + (k-4)/30 for k in range(13)]
    phase = np.eye(4)[[0]*4+[1,1]+[2]*7]
    onset = np.eye(13)[4]
    visible = letters(13,5)
    visible[4:6] = np.eye(6)[2]
    move = np.eye(7)[[6]*4+[3,3]+[6]*7]
    lamp = np.eye(4)[[3]*4+[1,1]+[3]*7]
    direction = np.eye(3)[[0]*4+[1,1]+[0]*7]
    pulse = (np.eye(6)[2],onset,phase,np.eye(3)[1])
    hand = (np.eye(7)[3],move,phase,np.eye(3)[1],move)
    cue = (visible,phase,visible,lamp,direction)
    edge = (lamp,phase,lamp)
    trace = dict(letter=visible.argmax(1),confidence=visible.max(1),
                 timing=direction.argmax(1),timing_strength=direction.max(1))
    r = dict(i=1,q=5.,kind='TAP',label='1',sequence_trace=trace,sample_times=stamps,
             _clock=edge,_votes=(pulse,hand,cue))
    value = dict(noteId=1,grade='GREAT',frame=7,onset=stamps[6],
                 source='sequence',direction='FAST')
    def clock():
        return motion.contact_time(r,value,(-1.,1.),pulse,hand,cue,edge)
    assert clock()==4 and value['onset']==stamps[6]
    value['direction']='LATE'
    assert clock() is None
    value['direction']='FAST'
    r['rivals']=[2]
    assert clock() is None
    r.pop('rivals')
    def vote(before=None,after=None,hidden=False,rim=edge):
        return motion.moving_edge(r,(-1.,1.),pulse,hand,cue,rim,hidden,before or {},after or {})
    assert vote()['direction']=='FAST'
    assert vote(before=dict(used=[stamps[4]])) is None
    assert vote(after=dict(onset=stamps[5],grade='GOOD')) is None
    assert vote(rim=None) is None
    keep = r['sample_times']
    r['sample_times']=[5.]*13
    assert vote() is None
    r['sample_times']=keep
    job=dict(final={1:dict(grade='UNCERTAIN')})
    seq._moving_edges(job,{'1':[r]},{1:(-1.,1.)},False)
    out=job['final'][1]
    assert out['grade']=='GREAT' and out['onset']==5. and out['track']==[5,6]
    assert 'edge' in trace
    job['final'][1] = dict(grade='GOOD')
    seq._moving_edges(job,{'1':[r]},{1:(-1.,1.)},False)
    assert job['final'][1]==dict(grade='GOOD')


def test_short_strip():
    stamps = [3. + (k-15)/30 for k in range(39)]
    row = dict(i=1,q=3.,kind='SLIDE',slide=dict(shape='normal'))
    hit = np.eye(5)[[4]*15+[0,0]+[4]*22]
    phase = np.eye(4)[[0]*15+[1,1]+[2]*22]
    symbol = np.eye(4)[[3]*15+[0,0]+[3]*22]
    trace = dict(letter=symbol.argmax(1),confidence=symbol.max(1))
    def read(hidden=False):
        return seq.short_strip(row,stamps,(-1.,1.),trace,(hit,phase,symbol),hidden,30)
    assert read()['onset']==3. and read()['track']==[16,17]
    assert read(True) is None
    stamps[16]=stamps[15]
    assert read() is None
    stamps[16]=3.+1/30
    trace['letter'][1]=2
    assert read() is None
    trace['letter'][1]=3
    hit[15:17]=np.eye(5)[3]
    symbol[15:17]=np.eye(4)[3]
    trace['letter']=symbol.argmax(1)
    assert read(True)['grade']=='NORMAL' and read() is None
    row['kind']='BREAK'
    assert read(True) is None


def test_touch_petals():
    stamps=[1. + (k-4)/30 for k in range(13)]
    row=dict(i=9,q=1.,kind='TOUCH',sample_times=stamps)
    frame=np.zeros((64,80,3),dtype=np.uint8)
    for x,y in [(29,40),(30,49),(35,35),(44,35),(49,40),(49,49),(44,54),(35,54)]:
        frame[y-1:y+2,x-1:x+2]=(255,206,28)
    assert motion._petals(frame)[0]>=6
    outer=np.zeros((13,64,80,3),dtype=np.uint8)
    outer[4:7]=frame
    trace=dict(letter=[5]*13,confidence=[1.]*13,votes=np.eye(6)[5])
    stage=np.eye(4)[[0]*4+[1]*2+[2]*7]
    event=np.eye(4)[[0]*13]
    still=np.eye(5)[[4]*13]
    def read(span=(-1.,1.)):
        return motion.golden_flower(row,span,trace,(event,stage,still),outer,30)
    assert read()['onset']==1. and read()['track']==[5,6,7]
    assert read((-.18,1.)) is None
    trace['touch_conflict']=True
    assert read() is None
    trace.pop('touch_conflict')
    trace['letter'][5]=4
    assert read() is None
    trace['letter'][5]=5
    outer[5:]=0
    assert read() is None
    outer[0:9]=frame
    assert read() is None
    outer[0:4]=0
    outer[4:]=(255,189,27)
    assert read() is None
    outer[4:7]=frame
    stamps[:]=[1.]*13
    assert read() is None


def test_early_tail_alignment():
    stamps = [1.+(k-13)/30 for k in range(39)]
    p = np.eye(4)[[3]*13+[2]*7+[3]*19]
    row = dict(i=3, q=3., kind='SLIDE', label='5', slide=dict(shape='normal',head_id=1))
    hit = np.eye(5)[[4]*13+[2]*2+[4]*24]
    stage = np.eye(4)[[0]*13+[1]*2+[2]*24]
    glyph = p.copy()
    entry = stamps, p, (hit,stage,glyph), 0, .50, 1
    def read(span=(-3.,1.)):
        return seq._early_good(row,span,entry)
    v = read()
    assert v['onset']==1 and v['early_head']==1 and v['track']==list(range(14,21))
    assert v['grade']=='GOOD' and v['direction']=='FAST'
    assert read((-.5,1.)) is None and read((-3.,.32)) is None
    row['slide']['head_id']=2
    assert read() is None
    row['slide']['head_id']=1
    row['slide']['stack_ids']=[2,3]
    assert read() is None
    row['slide'].pop('stack_ids')
    glyph[15]=np.eye(4)[1]
    assert read() is None
    glyph[15]=p[15]
    original=stamps[:]
    stamps[13:20]=[1.]*7
    assert read() is None
    stamps[:]=original
    def close_tail(shape='wifi', t=.85, grade='GREAT', score=.97):
        previous=dict(i=2,label='5',q=.45,slide=dict(shape=shape))
        r=dict(row,_advance=entry,sequence_trace=dict(letter=[3]*39,confidence=[1]*39))
        j=dict(rows=[previous,r],final={2:dict(onset=t,grade=grade,source='strip',score=score),
                                       3:dict(grade='UNCERTAIN')},signals={})
        seq._apply_early(j,{3:(-2.55,1.)})
        assert '_advance' not in r
        return j['final'][3]['grade']
    assert close_tail()=='GOOD'
    assert close_tail(t=.95)==close_tail('normal')==close_tail(score=.81)=='UNCERTAIN'
    assert close_tail(grade='GOOD')=='UNCERTAIN'


def test_early_evidence():
    import core, sight
    p=dict(notes=[dict(type='tap',part='星头',t=.5,k=1,len=0.,zone=None),
                  dict(type='slide',part='滑尾',t=3.,k=5,len=0.,zone=None,
                       slide=dict(shape='normal',start=1,route='z5',head_id=1))],
           offset=0., title='test',difficulty='MASTER',bpm=120,duration=4.,
           model_review=dict(mode='test'))
    event=dict(t=1.,feedback_time=1.,evidence_time=1.16,grade='GOOD',observed='GOOD',
               slide_text='GOOD',early_head=1,noteId=2,direction='FAST',basis='judge')
    meta=dict(video=__file__)
    def send(head, **params):
        e=dict(event,**params)
        key=sight.bind_review(meta,e,[.1,.1,.1,.1],0.,independent=True,early=head)
        try:
            sight.filter_events(meta,p,0.,4.,[dict(e,evidence_id=key)])
            return not p['discarded'] and bool(p['events'])
        finally:
            sight.tickets.pop(key)
    assert not send(None) and not send(2) and not send(1,direction='LATE')
    assert not send(1,evidence_time=1.48) and not send(1,early_head=2)
    assert send(1)
    core.enrich(p)
    mark=p['events'][0]
    assert mark['t']==1. and mark['chart_time']==3. and mark['evidence_time']==1.16
    assert mark['slide_route']=='1z5'
    d=dict(event,source='early_strip',onset=1.)
    j=dict(rows=[dict(i=2)],final={2:d},pending=set())
    assert mr.star_feedback(p,j,0.,4.)==[dict(noteId=2,t=1.)]
    d['early_head']=2
    assert mr.star_feedback(p,j,0.,4.)==[dict(noteId=2,t=3.)]


def test_touch_continuation():
    # One MISS at the very last frame requires a continuation at the same
    # centre with two independent complete boxes and two glyph readings.
    j=dict(window=(0.,3.),m={},area={})
    row=dict(i=4,q=1.,sample_times=seq._times(1.,[k/30 for k in range(-4,9)],j['window']))
    trace=dict(letter=[5]*12+[4],confidence=[1.]*13,center=(.5,.4,0),
               votes=letters(1,4)[0].tolist(),support=[0.]*12+[1.])
    glyph=letters(13,5)
    glyph[5:8]=letters(3,4)
    net=SimpleNamespace(temporal={'glyph':lambda x:(glyph,)})
    box=dict(grade='MISS',box=[30,35,142,92],score=.91)
    hits=[[box],[box]]
    def frames(m,a,requests):
        assert requests[0]['u']==.5
        return {(4,i):Image.new('RGB',(180,140)) for i in range(13)}
    def check(near=(-1.,1.)):
        observed=iter(hits)
        return seq._edge_touch(j,row,net,SimpleNamespace(frames=frames),near,trace,30,
                               lambda *_:next(observed,[]))
    stamps,(vote,found,proof)=check()
    assert vote['onset']==row['sample_times'][-1] and vote['grade']=='MISS'
    assert vote['track']==[6,7] and len(found)==2 and proof.get('extended_touch')
    assert check((-.1,1.)) is None
    hits[:]=[[box]]
    assert check() is None
    hits.append([dict(box,grade='GREAT')])
    assert check() is None
    hits[1]=[dict(box,ambiguous=True)]
    assert check() is None
    hits[1]=[box]
    glyph[5]=letters(1,0)[0]
    assert check() is None
    glyph[5]=letters(1,4)[0]
    with patch.object(seq,'_times',return_value=[stamps[5]]*13):
        assert check() is None


def test_strike_clock():
    t = [7. + (k-4)/30 for k in range(13)]
    t[2] = t[1]
    row = dict(i=1, q=7., kind='BREAK', label='2', sample_times=t)
    geom = seq._strike_geometry(row, (-.5, .5))
    assert geom.shape == (13, 5) and np.isfinite(geom).all()
    assert geom[2,4] == geom[0,4] == 0 and geom[4,4] > .8
    assert np.all(geom[:,3] == 1)
    moved = dict(row, q=17., sample_times=[x+10. for x in t])
    assert np.allclose(seq._strike_geometry(moved, (-.5,.5)), geom)
    assert np.all(seq._strike_geometry(dict(row,kind='TAP'), (-1.,1.))[:,3] == 0)
    trace = dict(_strike=(1,))
    job = dict(temporal_models={'impact':'mock'}, final={1:dict(grade='UNCERTAIN')},
               rows=[dict(row, sequence_trace=trace)])
    seq._apply_impact(job,30)
    assert '_strike' not in trace and job['final'][1]['grade'] == 'UNCERTAIN'


def test_hidden_break_pair():
    import strike_review as strike, sight
    base = [1. + (n-4)/30 for n in range(16)]
    def item(i, at, q):
        t = base[at:at+13]
        step = np.eye(4)[[0]*4+[1,1]+[2]*7]
        pulse = np.eye(6)[1], np.eye(13)[4], step, np.eye(3)[1]
        frames = np.eye(7)[[6]*4+[2,2]+[6]*7]
        track = np.eye(7)[2], frames, step, np.eye(3)[1], frames
        lit = np.eye(4)[[3]*4+[0,0]+[3]*7]
        clock = lit, step, lit
        trace = dict(effect_votes=np.eye(6)[0],timing=[0]*13,timing_strength=[1.]*13)
        return dict(i=i, q=q, kind='BREAK', label='5', sample_times=t, sequence_trace=trace,
                    _clock=clock, _votes=(pulse,track,None))
    left, right = item(1,0,1.), item(2,2,1.09)
    def read(row=left, hidden=True, before=None, after=None):
        return strike.hidden_perfect(row,(-.09,.09),*row['_votes'],row['_clock'],
                                     hidden,before or {},after or {})
    a, b = read(), read(right)
    assert a['grade'] == b['grade'] == 'PERFECT' and 'direction' not in a
    assert read(hidden=False) is None
    assert read(before=dict(used=[base[4],base[5]])) is None
    assert read(after=dict(grade='GOOD',onset=base[5])) is None
    assert read(dict(left,kind='TAP')) is None
    assert read(dict(left,sample_times=[1.]*13)) is None
    assert strike.renewed_break(left,right,a,b)
    assert not strike.renewed_break(left,dict(right,label='3'),a,b)
    assert not strike.renewed_break(left,right,a,dict(b,onset=base[5]))
    # A light without the second independent attack cannot establish a penalty.
    right['_votes'][1][1][4] = np.eye(7)[6]
    assert read(right) is None and not strike.renewed_break(left,right,a,b)
    right = item(2,2,1.09)
    left['_clock'][2][5] = np.eye(4)[3]
    assert read() is None
    left = item(1,0,1.)
    a.update(restart_with=2,paired_attack=True)
    assert not sight.confirmed_restarts({1:a, 2:b})
    b['paired_previous'] = 1
    assert sight.confirmed_restarts({1:a,2:b})[1][:3] == (1,2,'PERFECT')
    assert not sight.confirmed_restarts({1:a,2:dict(b,onset=base[5])})


def test_rail_reader():
    t = [2. + (k-15)/30 for k in range(39)]
    row = dict(i=2,kind='SLIDE',label='3',q=2.,sample_times=t,slide=dict(shape='normal'))
    hit = np.eye(5)[[4]*15+[0]*3+[4]*21]
    phase = np.eye(4)[[0]*15+[1]*2+[2]*22]
    word = np.eye(4)[[3]*15+[0]*4+[3]*20]
    cue = np.eye(5)[0],np.eye(39)[15],hit,phase,word
    trace = dict(_ribbon=cue,letter=word.argmax(1),confidence=word.max(1))
    response = hit,phase,word
    def read(r=row,times=t,hidden=False):
        return seq.aligned_ribbon(r,times,(-1.,1.),trace,response,hidden,30)
    assert read()['onset'] == 2. and read()['frame'] == 16
    assert read(hidden=True) is None
    assert read(times=[2.]*39) is None
    assert read(dict(row,kind='BREAK')) is None
    assert read(dict(row,slide=dict(shape='normal',stack_ids=[1,2]))) is None
    word[16] = np.eye(4)[1]
    assert read() is None
    word[16] = np.eye(4)[0]
    hit[15:18] = np.eye(5)[3]
    word[:] = np.eye(4)[3]
    trace.update(letter=word.argmax(1),_ribbon=(np.eye(5)[3],*cue[1:]),_arrival=response)
    assert read(hidden=True)['grade'] == 'NORMAL' and read() is None
    job = dict(rows=[dict(row,sequence_trace=trace)],final={2:dict(grade='NORMAL')},
               sampling=dict(hidden_letters=True))
    seq._apply_arrival(job,{2:(-1.,1.)},30)
    assert '_ribbon' not in trace and '_arrival' not in trace


def test_spark_motion():
    if timeline.cv2 is None:
        return
    frames = np.zeros((13,64,80,3),np.uint8)
    rays = np.array([[-.383,-.924],[.924,-.383],[.383,.924],[-.924,.383]])
    for k,scale in enumerate((8.,10.,12.),4):
        for x,y in np.rint(rays*scale+[39.5,44.]).astype(int):
            frames[k,y-1:y+2,x-1:x+2] = (245,210,25)
    t = [2. + (k-4)/30 for k in range(13)]
    row = dict(i=8,kind='TOUCH',sample_times=t,q=2.)
    cue = np.eye(4)[[3]*4+[0]*3+[3]*6]
    phase = np.eye(4)[[0]*4+[1,1]+[2]*7]
    still = np.eye(5)[[4]*4+[1]*3+[4]*6]
    trace = dict(votes=np.eye(6)[0],letter=[5]*13,confidence=[1.]*13)
    def run():
        return motion.expanding_touch(row,(-1.,1.),trace,(cue,phase,still),frames,True,30)
    assert run()['onset']==2. and run()['track']==[5,6,7]
    trace['touch_conflict']=True
    assert run() is None
    trace.pop('touch_conflict')
    frames[4:7]=frames[4].copy()
    assert run() is None
    frames[:]=frames[4].copy()
    assert run() is None


def test_inference_provenance():
    import csv
    note=dict(kind='BREAK',position='4',q=1.5,times=[1.52,1.56])
    rows=[dict(note,noteId=1,decision=dict(grade='PERFECT',frame=2,score=.99,onset=1.52,source='impact',direction='LATE')),
          dict(note,noteId=2,decision=dict(grade='UNCERTAIN',reason='同位置连打可能重复')),
          dict(note,noteId=3,decision=dict(grade='MISS',frame=1,score=.99,late_miss=True))]
    with TemporaryDirectory() as tmp:
        file=Path(tmp)/'inference.csv'
        neural.save_csv(dict(rows=rows),file)
        with file.open(encoding='utf-8-sig',newline='') as f:
            a,b,c=list(csv.DictReader(f))
    assert a['计入掉分']=='1' and a['选中帧（秒）']=='1.56' and a['反馈起点（秒）']=='1.52'
    assert a['判定来源']=='本机 ONNX 自动判定' and a['模型证据']=='击打时序' and a['快慢']=='LATE'
    assert b['待核原因']=='同位置连打可能重复' and not b['计入掉分'] and b['判定来源']=='本机模型待核'
    assert c['模型证据']=='延迟 MISS' and not c['反馈起点（秒）']
    assert neural.decision_source(dict(grade='GREAT'))=='判定字样'


def test_low_contrast_handcam():
    import sight
    rim=dict(motion=.82,strength=.45,outer=.4,ring=[.1,.24,.8,.46],rim_coverage=.81,rim_error=.01)
    plane=dict(markers=8,votes=3,arc=.9,residual=1.9)
    info=sight.classify([rim])
    assert info['code']=='NS_HANDCAM_UNCLEAR' and 'hand_ring' not in info
    with patch.object(sight,'marker_fit',return_value=plane) as fit:
        assert not sight._verified_ring({},dict(info,candidates=[rim,dict(rim)]))
        assert not sight._verified_ring({},dict(info,candidates=[dict(rim,motion=.2)]))
        assert not sight._verified_ring({},dict(info,candidates=[dict(rim,outer=.04)]))
        assert not sight._verified_ring({},dict(info,code='NS_NOT_MAIMAI'))
        fit.assert_not_called()
        assert sight._verified_ring({},info)['hand_ring']==rim['ring']
        for p in [None,dict(plane,markers=7),dict(plane,votes=1),dict(plane,arc=.5),dict(plane,residual=4)]:
            fit.return_value=p
            assert not sight._verified_ring({},info)
    assert 'hand_ring' not in info


def test_bezel_marker_recovery():
    import sight
    rim=dict(motion=.9,strength=.85,ring=[.1,.25,.75,.5],rim_coverage=.85,rim_error=.004)
    plane=dict(markers=7,votes=3,arc=.9,residual=1.,quad=[.2,.3,.8,.3,.2,.7,.8,.7])
    with patch.object(sight,'marker_fit',return_value=plane) as fit:
        assert not sight._inner_markers({},dict(rim,rim_coverage=.6))
        assert not sight._inner_markers({},dict(rim,motion=.21))
        fit.assert_not_called()
        assert sight._inner_markers({},rim)==dict(plane,inset=.05)
        assert np.allclose(fit.call_args.args[1],[.1375,.275,.675,.45])
        for key,v in [('markers',6),('votes',1),('arc',.6),('residual',3.)]:
            fit.return_value=dict(plane,**{key:v})
            assert not sight._inner_markers({},rim)


if __name__=='__main__':
    test_bezel_marker_recovery()
    test_low_contrast_handcam()
    test_inference_provenance()
    test_strike_clock()
    test_hidden_break_pair()
    test_rail_reader()
    test_spark_motion()
    test_early_tail_alignment()
    test_early_evidence()
    test_touch_continuation()
    test_moving_edge_and_clock()
    test_short_strip()
    test_touch_petals()
    test_restarted_word()
    test_native_pair()
    test_native_sampling()
    test_bundle()
    test_display_location()
    test_inner_feedback()
    test_contact()
    test_lamp()
    test_late_touch()
    test_oriented_branches()
    test_ribbon_evidence()
    test_sidecar_dependencies()
    test_arrival()
    test_critical_break_tail()
    test_impact_and_motion()
    test_bloom()
    test_same_grade_contacts()
    test_fading_word()
    test_separate_loss_words()
    test_late_key_onset()
    test_grey_key_views()
    test_same_flash_contact()
    test_sequence()
    test_slides()
    test_pipeline()
    test_timestamps()
    test_one_pass_tiles()
    test_feedback_evidence()
    test_arrow_split()
    test_holds()
    test_reflection()
    test_geometric_sync()
    test_four_way_lane_sync()
    test_audio_mirror_fallback()
    print('OK optional sequence + slide ONNX and fail-closed bundle')
