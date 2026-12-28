"""Offline smoke tests for real task identity, restart, sparse handoff and soft limits."""
import tempfile, subprocess as sp, sys, os, time, uuid, json
from pathlib import Path
from unittest.mock import patch
from test_model import call, blocked, review as mr
import session_store as store,dx_scan as dx,run_usage,server,core,sight,music_source

HOST=server.HOST
VIEW=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1],quad=None)


def vision(**kwargs):
    probe,_=call('vision',**kwargs)
    key=probe['check_id']
    return call('vision',check_id=key,code=mr.checks[key][1])[0]['vision_id']


def resume(task,**kw):
    return call('task',action='resume',task_id=task,vision_id=vision(),**kw)


def await_scan(scan):
    assert dx.jobs[scan]['done'].wait(30)
    return call('scan',scan_id=scan)[0]


def cycle(folder):
    video=folder/'test.mp4'
    chart=folder/'chart.csv'
    chart.write_text('0,1,tap,0\n.3,2,tap,0\n1.2,3,tap,0\n2,4,tap,0\n','utf8')
    sp.run(['ffmpeg','-v','error','-f','lavfi','-i','color=size=220x220:duration=3.5:rate=30','-c:v','libx264',str(video)],check=True)
    args=dict(video=str(video),scene='handcam',chart=str(chart),offset=.6,vision_id=vision())
    task=str(uuid.uuid4())
    count=0
    def simulate(nets,tiles,leds):
        nonlocal count
        count+=1
        if count==95:store.cancel(HOST,task)
        return [{} for _ in range(8)]
    with patch.object(dx.dx_net,'classify',side_effect=simulate):
        data,_=call('scan',task_id=task,video=str(video),vision_id=args['vision_id'],hand_ring=VIEW['ring'],
                    delegate=True,title='Synthetic',difficulty='Master')
        assert [w['role'] for w in data['work']]==['sources','layout']
        key=data['scan_id']
        paused=await_scan(key)
        assert paused['state']=='paused' and paused['frames']==95,paused
        assert store.status(HOST,task)['frames']==95
        dx.jobs.clear()
        data,_=resume(task)
        assert data['task_id']==task
        done=await_scan(data['scan_id'])
        assert done['state']=='ready' and done['frames']==105 and done['reused_frames']==95 and count==105,(done,count)
        # A change in the weights invalidates every classifier tag.
        fake=folder/'test.npz'
        fake.write_bytes(b'fixture weights')
        with patch.object(dx.dx_net,'load',return_value={}),patch.object(dx.dx_net,'location',return_value=fake):
            data,_=resume(task)
            done=await_scan(data['scan_id'])
            assert done['reused_frames']==0 and count==210,(done,count)
    with patch.object(sight,'layout',return_value=VIEW):
        blocked('analyze_by_ai',**args,scan_id=key,task_id=str(uuid.uuid4()))
        work,img=call('analyze_by_ai',**args,scan_id=key,note_ids=[1],delegate=True)
        assert work['task_id']==task and not img and work['state']=='delegated',work
        packet=work['work'][0]
        assert 'code' not in packet
        item,img=call('task',action='claim',task_id=task,**packet)
        assert img and [a['noteId'] for a in item['items']]==[1] and 'project' not in item
        blocked('task',action='claim',task_id=task,**packet)
        assert call('task',action='fallback',task_id=task,**packet)[1]
        blocked('task',action='fallback',task_id=task,**packet)
        rid=work['review_id']
        old=mr.get(rid)
        assert not old['closed']
        assert call('task',action='stop',task_id=task)[0]['state']=='paused'
        assert not old['closed']
        assert call('verify',review_id=rid)[0]['state']=='paused'
        assert any(t['task_id']==task for t in call('task',action='list')[0]['tasks'])
        mr.sessions.clear()
        mr.verified.clear()
        dx.jobs.clear()
        blocked('task',action='resume',task_id=task)
        # Load in a distinct Python process. No live review or image cache can be shared.
        result=sp.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'recover',task],
                      capture_output=True,timeout=35)
        assert result.returncode==0,result.stderr.decode('utf8','replace')
        assert store.stopped(old)
        try:store.checkpoint(old)
        except ValueError:pass
        else:raise AssertionError('stale writer')
        page,img=resume(task)
        j=mr.get(rid)
        assert page['state']=='score_review' and not img and j['verified_ids']=={1},page
        assert j['scan']['total']==105 and 'frames' not in j['scan']
        data,img=call('reconcile',review_id=rid,action='check')
        assert img
        again,img=resume(task)
        assert img and again['frame_times']==data['frame_times']
        data,img=call('reconcile',review_id=rid,action='next',whole_chart=True,actual=99.,score_source='top')
        assert data['state']=='need_checkpoint' and img
        again,img=resume(task)
        assert img and again['frame_times']==data['frame_times'] and mr.get(rid)['splits']==1
        before=mr.get(rid)['token_usage']
        mr.get(rid)['budget']=1000
        with patch.object(run_usage,'snapshot',return_value=dict(total_tokens=1010,status='snapshot')):
            stop,pic=call('reconcile',review_id=rid,action='next')
            assert stop.get('budget_exhausted') and not pic and stop['task_id']==task
        assert store.status(HOST,task)['consumed']==1010 and before<1010
        # Only the new user command's meter can set a DSH limit, not an inferred tool argument.
        key=str(uuid.uuid4())
        meter=Path(os.environ['NOTESCOPE_HOME'])/'usage'/(key+'.json')
        meter.parent.mkdir(parents=True,exist_ok=True)
        meter.write_text(json.dumps(dict(status='running',mode='continue',task_id=task,
                                         token_budget=3000,total_tokens=0)),'utf8')
        again,img=call('task',action='resume',task_id=task,vision_id=vision(usage_id=key),token_budget=1000000)
        assert img and mr.get(rid)['token_usage']==0 and mr.get(rid)['budget']==3000
        data,_=call('reconcile',review_id=rid,action='finish')
        assert data['score_review']['needs_human'] and data['next_action']=='render'
        done,_=resume(task)
        assert mr.get(rid)['budget'] is None and store.status(HOST,task)['budget'] is None
        assert done['next_action']=='render'
        render_args=dict(review_id=rid,video=str(video),scene='handcam',output_dir=str(folder))
        preview,_=call('render',preview=True,**render_args)
        assert preview['state']=='done' and store.status(HOST,task)['state']!='completed'
        render,_=call('render',**render_args)
        call('task',action='stop',task_id=task)
        server.jobs[render['job']][0].wait(timeout=40)
        outcome,_=call('status',job=render['job'])
        assert outcome['state']=='paused' and store.status(HOST,task)['state']=='paused',outcome
        resume(task)
        render,_=call('render',**render_args)
        assert server.jobs[render['job']][0].wait(timeout=40)==0
        assert store.status(HOST,task)['state']=='completed'
        assert call('task',action='stop',task_id=task)[0]['state']=='completed'
        blocked('task',action='resume',task_id=task,vision_id=vision())
        outcome,_=call('status',job=render['job'])
        assert outcome['state']=='done' and outcome['score_review']['needs_human']
        # A full-read page is reissued only on an explicit full mode.
        review,img=call('analyze_by_ai',**dict(args,vision_id=vision()),review_scope='full')
        task=review['task_id']
        assert img and review['state']=='read'
        again,img=resume(task)
        assert img and again['state']=='read' and review['first']==again['first']
        chart.write_text('0,1,tap,0\n','utf8')
        blocked('task',action='resume',task_id=task,vision_id=vision())
    print('PASS',HOST,'95/105 frames reused, weights invalidation, restart, work packets, stale writer, endpoints, bisection, budget, render pause/finish and READ')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='recover':
        task=sys.argv[2]
        page,img=resume(task)
        assert page['state']=='verify' and img and len(page['items'])==1
        rid=page['review_id']
        data,_=call('verify',review_id=rid,code=mr.get(rid)['verify_code'],decisions=[dict(noteId=1,grade='NORMAL')])
        assert data['state']=='score_review'
    else:
        with tempfile.TemporaryDirectory(prefix='NS-task-') as temp:
            with patch.dict(os.environ,NOTESCOPE_TASK_HOME=temp+'/tasks',NOTESCOPE_DX_MODEL=temp+'/none.npz',
                            NOTESCOPE_LIBRARY=temp+'/library.db',CODEX_THREAD_ID='invalid',DSH_HOME=temp+'/dsh',
                            NOTESCOPE_HOME=temp+'/notescope',HOME=temp+'/home',USERPROFILE=temp+'/home'):
                cycle(Path(temp))
