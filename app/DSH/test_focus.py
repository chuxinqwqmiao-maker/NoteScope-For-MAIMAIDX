"""Protocol regression tests with synthetic scores and in-memory evidence only."""
import os, json, tempfile, copy
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from test_model import call, blocked, review as mr
import core, workflow, server, sight, calibrate, focused, score_review, miss_review


def exercise(home):
    # This file only supplies the stable source stamp. No FFmpeg, movie, OCR or network.
    video=home/'synthetic.dat'
    video.write_bytes(b'local unit test')
    m=dict(video=str(video),width=800,height=800,duration=205.)
    p=dict(duration=205.,title='score test',offset=0.,difficulty='MASTER',bpm=150,events=[],
           notes=[dict(t=1+i*.2,k=i%8+1,type='tap',len=0,part='',zone=None) for i in range(1015)],
           source_stamp=core.source_stamp(m))
    view=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1],quad=None)
    probe,_=call('vision')
    key=probe['check_id']
    vision=call('vision',check_id=key,code=mr.checks[key][1])[0]['vision_id']
    chart=home/'mock.csv'
    chart.write_text('1,1,tap,0')
    args=dict(video=str(video),vision_id=vision,chart=str(chart),scene='handcam',offset=0,scope='full')
    decoded=[]
    def mock_frames(meta,area,rows):
        decoded.extend(r['i'] for r in rows)
        return {(r['i'],k):Image.new('RGB',(180,140)) for r in rows for k in range(len(r['times']))}
    def fake_sheet(meta,times,region,width,cols):
        assert len(times)<=3
        return Image.new('RGB',(width,64))
    with patch.object(server,'probe',return_value=m),patch.object(core,'probe',return_value=m),\
         patch.object(sight,'layout',return_value=view),patch.object(server,'project',side_effect=lambda *a,**kw:(copy.deepcopy(p),0)),\
         patch.object(mr,'frames',side_effect=mock_frames),patch.object(server,'sheet',side_effect=fake_sheet),\
         patch.dict(os.environ,NOTESCOPE_LIBRARY=str(home/'test.db')):
        for mode in ('practice','analyze_by_ai','model_start'):
            intro,image=call(mode,**args)
            rid=intro['review_id']
            assert intro['state']=='score_review' and intro['reviewed']==0 and intro['unreviewed']==1015 and not image and not decoded
            blocked('model_read',review_id=rid)
            detail,pic=call('reconcile',review_id=rid,action='check')
            assert pic and detail['next_action']=='next'
            no,pic=call('reconcile',review_id=rid,action='next',score_source='unreadable')
            assert not pic and no['next_action']=='finish' and no['score_review']['needs_human'] and not decoded
        intro,_=call('practice',score_region=[.1,.1,.3,.1],**args)
        rid=intro['review_id']
        job=mr.get(rid)
        goals=[187,876]
        drop=core.cost(core.summary(p),'TAP','GREAT')[0]
        def score(t):
            return round(100-drop*sum(t>=p['notes'][i-1]['t']+.06 for i in goals),4)
        nxt=dict(review_id=rid,action='next')
        data,pic=call('reconcile',**nxt,actual=score(205),whole_chart=True,score_source='top')
        assert data['state']=='need_checkpoint' and not decoded and len(json.dumps(data))<800
        again,duplicate=call('reconcile',**nxt)
        assert not duplicate and again['frame_times']==data['frame_times']
        blocked('reconcile',**nxt,checkpoint={'t':102.5,'score':100.5})
        seen=set();sequence=[];splits=0;pages=0
        for _ in range(42):
            assert len(json.dumps(data,ensure_ascii=False))<6000
            if data['state']=='need_checkpoint':
                assert pic and len(data['frame_times'])==1 and 'checkpoints' not in data
                t=data['frame_times'][0];splits+=1
                data,pic=call('reconcile',**nxt,checkpoint=dict(t=t,score=score(t)))
            elif data['state']=='verify':
                ids=[item['noteId'] for item in data['items']]
                assert pic and len(ids)<=focused.PAGE and not seen.intersection(ids)
                seen.update(ids);pages+=1
                if pages==1:
                    pin=job['verify_code']
                    fields=('pages_sent','verified_ids','current_segment','at')
                    before=copy.deepcopy([job.get(k) for k in fields])
                    request=dict(review_id=rid,code='wrong',decisions=[])
                    try:call('verify',**request)
                    except ValueError as exc:
                        assert 'NS_VERIFY_CODE' in str(exc)
                        args2=exc.notescope_replay
                        detail=server._failure_details('notescope_verify',request,exc)
                        assert detail['replay_args']==args2==dict(review_id=rid,replay=True)
                        assert detail['checkpoint']['saved_reviews']==0
                    else:raise AssertionError('incorrect code accepted')
                    blocked('verify',**args2,decisions=[])
                    blocked('verify',**args2,code=pin)
                    blocked('verify',review_id=rid,replay=1)
                    again,no_pic=call('verify',review_id=rid)
                    assert no_pic is None and again['replay_args']==args2
                    page2,pic2=call('verify',**args2)
                    assert pic2 and page2['replayed'] and page2['items']==data['items']
                    assert job['verify_code']==pin and 'code' not in page2
                    assert before==[job.get(k) for k in fields]
                votes=[]
                for i in ids:
                    if i in goals:
                        sequence.append(i)
                        votes.append(dict(noteId=i,grade='GREAT',frame=2,box=[10,30,90,47]))
                    else:votes.append(dict(noteId=i,grade='NORMAL'))
                data,pic=call('verify',review_id=rid,code=job['verify_code'],decisions=votes)
                assert data['state']=='score_review' and not pic
                blocked('verify',review_id=rid,replay=True)
            elif data['next_action']=='next':
                data,pic=call('reconcile',**nxt)
            else:break
        assert sequence==goals and splits<=20 and pages<=4 and set(decoded)==seen,(sequence,data,decoded)
        # Isolate the protocol fixture from the real video encoder.
        jobs=[(dict(state=state,job='mock',folder=str(home)),None) for state in ('done','running')]
        with patch.object(server,'start_job',side_effect=jobs):
            done,pic=call('reconcile',review_id=rid,action='finish')
        assert not pic and not done['score_review']['needs_human'] and done['score_review']['status']=='within_range',done
        assert done['collection']['added']==2 and done['collection']['skipped']==1013,done
        assert done['reviewed']==len(seen) and done['unreviewed']==1015-len(seen)
        blocked('reconcile',**nxt)
        print(f'1015 notes, 2 drops: {splits} one-score images, {pages} verify pages, {len(seen)} notes sent, first {sequence}')
        # Persist only JSON and the verified synthetic tiles. No rendering.
        out=home/'review';out.mkdir()
        plan=dict(copy.deepcopy(p),**view,window=[0.,205.],clip=False)
        mr.export(m,plan,dict(args,review_id=rid))
        core.enrich(plan);core.save(plan,out);calibrate.save(job,plan,out)
        rendered=core.load_json(out/'review.notescope.json')
        trace=core.load_json(out/'score-trace.json')
        assert rendered['score_trace']==trace==job['trace']
        assert job['manual_points'] and all(
            any(point['t']-1e-8<=t<=point['until']+1e-8 and point['value']==value for point in trace)
            for t,value in job['manual_points'].items()
        ),'manual checkpoints must survive score reconciliation and project export'
        saved=core.load_json(out/'calibration.json')
        assert saved['verified']==len(seen) and sum(r['captured'] for r in saved['rows'])==len(seen)
        assert saved['rows'][0]['decision']['grade']=='UNREVIEWED'
        decoded.clear()
        resume=dict(video=str(video),folder=str(out),vision_id=vision)
        quiet,pic=call('resume',**resume)
        assert not decoded and not pic and quiet['next_action']=='finish' and quiet['reviewed']==0
        page,pic=call('resume',**resume,note_ids=[3,8])
        assert pic and [r['noteId'] for r in page['items']]==[3,8] and set(decoded)=={3,8}
        decoded.clear()
        corrections=home/'corrections.json'
        corrections.write_text(json.dumps({**{k:saved[k] for k in ('review_id','window','source','revision')},
                                            'decisions':[dict(noteId=187,grade='NORMAL')]}),'utf8')
        page,pic=call('resume',**resume,decisions_file=str(corrections))
        assert not decoded and pic and page['items'][0]['user_decision']['grade']=='NORMAL'
        revision=mr.get(page['review_id'])
        result,_=call('verify',review_id=revision['id'],code=revision['verify_code'],
                      decisions=[dict(noteId=187,grade='GREAT',frame=2)])
        assert result['marks']==1 and result['score_review']['needs_human'] and len(job['marks'])==2
        full,img=call('practice',review_scope='full',**args)
        assert full['state']=='read' and img and len(decoded)==30
        decoded.clear()
        # Correct total, wrong position. A later compensating error must not hide an earlier one.
        z=copy.deepcopy(p)
        z.update(clip=False,window=[0.,205.],events=[dict(noteId=876,t=176.,grade='GREAT',basis='judge')])
        core.enrich(z)
        report=score_review.compare(z,100-drop,[dict(t=0.,until=38.19,value=1000000),dict(t=38.28,until=205.,value=round((100-drop)*10000))],full=True)
        assert report['status']=='within_range' and report['needs_human'] and report['first']['at']==38.28
        # A local trace bypasses manual splitting when the drop is already localized.
        small=mr.get(quiet['review_id'])
        small.update(marks={},observed=dict(actual=100-drop,whole_chart=True,score_source='top'))
        small['local_trace']=[dict(t=0.,until=38.19,value=1000000),dict(t=38.28,until=205.,value=round((100-drop)*10000))]
        page,pic=call('reconcile',review_id=small['id'],action='next')
        assert page['state']=='verify' and pic and 187 in [r['noteId'] for r in page['items']]
        # Page counters are telemetry, not a second budget. Keep each page small.
        continued,_=call('analyze_by_ai',**args)
        job=mr.get(continued['review_id'])
        job.update(requested={187,188,189,190,191},pages_sent=12)
        page,pic=call('reconcile',review_id=job['id'],action='next',score_source='unreadable')
        assert pic and page['state']=='verify' and 1<=len(page['items'])<=focused.PAGE
        assert job['pages_sent']==13
        # A clip needs two compatible readings. An unreadable start is never a full-score baseline.
        part,_=call('analyze_by_ai',**dict(args,scope='clip',start=21.,seconds=10.))
        key=part['review_id']
        res,_=call('reconcile',review_id=key,action='next',actual=99.,whole_chart=False,score_source='top')
        assert res['score_review']['baseline'] is None and res['score_review']['needs_human']
        mr.get(key)['splits']=32
        res,pic=call('reconcile',review_id=key,action='next',baseline=99.5)
        assert pic and res['state']=='need_checkpoint' and res['frame_times']==[26.]
        res,pic=call('reconcile',review_id=key,action='next',checkpoint=dict(t=26.,score=99.5))
        assert res['window']==[26.,31.] and res['frame_times']==[28.5]
        blocked('reconcile',review_id=key,action='next',checkpoint=dict(t=28.5,score=99.6))
        assert mr.get(key)['manual_points']=={26.:995000}
        print('PASS focused starts, unreadable, scoped persistence, resume, explicit full, local trace and cancellation')


def usage_checks(home):
    import run_usage, uuid, time
    key=str(uuid.uuid4()); now=round(time.time()*1000)
    with patch.dict(os.environ,HOME=str(home),USERPROFILE=str(home)):
        folder=home/'.notescope'/'usage';folder.mkdir(parents=True)
        path=folder/(key+'.json')
        path.write_text(json.dumps(dict(input_tokens=250,cached_input_tokens=190,output_tokens=22,
                    cache_write_input_tokens=5,total_tokens=272,status='running',started_at_ms=now-3000)),'utf8')
        def dispatch(name,args,data):
            return run_usage.dispatch('DSH',lambda *_:(data,None),'notescope_'+name,args)[0]
        dispatch('vision',dict(usage_id=key),dict(check_id='a'))
        dispatch('vision',dict(check_id='a'),dict(vision_id='b'))
        dispatch('practice',dict(vision_id='b'),dict(review_id='c'))
        summary=dispatch('reconcile',dict(review_id='c',action='finish'),{})['usage']
        assert summary['input_tokens']==250 and summary['total_tokens']==272 and summary['elapsed_seconds']>=2.9
        dispatch('render',dict(review_id='c'),dict(job='d',state='running'))
        saved=dispatch('status',dict(job='d'),dict(state='done',job='d',folder=str(home)))
        assert saved['usage']['cached_input_tokens']==190 and saved['usage']['total_tokens']==272
        assert core.load_json(home/'usage.json')==saved['usage']
        assert run_usage.snapshot(run_usage.begin('DSH',dict(usage_id='../invalid')))['input_tokens'] is None
    if (Path(__file__).parent/'plugins'/'notescope'/'codex_usage.py').exists():
        import codex_usage
        tmp=home/'sessions'/'2026'/'12'/'01';tmp.mkdir(parents=True)
        log=tmp/f'rollout-time-{key}.jsonl'
        def record(turn,value):
            counts=dict(input_tokens=value,cached_input_tokens=1,output_tokens=2,total_tokens=value+2)
            return dict(type='token_usage_record',payload=dict(thread_id=key,turn_id=turn,turn_token_usage=counts))
        rows=[record('prior',9999),dict(type='event_msg',payload=dict(type='task_started',turn_id='current')),
              record('current',10),record('current',25)]
        log.write_text(''.join(json.dumps(row)+'\n' for row in rows),'utf8')
        with patch.dict(os.environ,CODEX_HOME=str(home),CODEX_THREAD_ID=key):
            stats=run_usage.snapshot(run_usage.begin('Codex',{}))
            assert stats['input_tokens']==25 and stats['total_tokens']==27 and stats['cached_input_tokens']==1
    print('PASS per-run token snapshots, cache accounting, elapsed time and missing data')


def other():
    for badge in ('FC','FC+','AP','AP+'):
        p=dict(notes=[{}]*12,clip=False)
        core.set_result(p,dict(achievement=100.,combo=badge))
        hud=core.result_hud(p)
        assert hud['combo']==badge and hud['max_combo']==12 and hud['achievement']==100.
        p['clip']=True
        assert core.result_hud(p)['combo'] is None
    r=[dict(i=i,kind='TAP',label='1',q=t,miss_hint=dict(start=2.,end=2.09,center=(.2,.3),frames=[7,8])) for i,t in [(1,1.64),(2,1.69)]]
    assert len(miss_review.group(r))==1 and r[0]['miss_hint']['shared_with']==[2]
    assert miss_review.conflicts(r[1],dict(frame=7,grade='MISS',fresh=True),[dict(grade='MISS',noteId=1)],{},[])
    assert mr.delayed_times(r,[0.,1.95])[1]==[1.83,1.89]
    print('PASS result HUD and late MISS grouping')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        usage_checks(Path(folder))
        with patch.dict(os.environ,CODEX_THREAD_ID='invalid'):exercise(Path(folder))
    other()
