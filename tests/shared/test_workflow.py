"""Offline hybrid workflow, score checks, keyframe evidence and re-entry."""
import os,time,tempfile,json,subprocess as sp
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
from test_model import call,blocked,review as mr
import core,sight,dx_scan as dx,score_review as audit,hit_effect,calibrate,workflow,server

def exercise(folder):
    os.environ['NOTESCOPE_DX_MODEL']=str(folder/'unused.npz')
    os.environ['NOTESCOPE_LIBRARY']=str(folder/'unused.sqlite')
    assert audit.earliest([False,True,False,True])==1 and audit.earliest([False]) is None
    assert dx.compress([(0,2),(.04,1),(.08,1),(.12,3)])==[dict(t=.04,until=.08,value=1)]
    brief=dx.compress([(0,100),(.03,100),(.06,97),(.09,96),(.12,96)])
    assert [v['value'] for v in brief]==[100,97,96] and brief[1]['single_frame']
    noise=dx.compress([(0,100),(.03,100),(.06,60),(.09,60),(.12,98),(.15,98),(.18,98)])
    assert [v['value'] for v in noise]==[100,98]
    blocked_key=dict(kind='BREAK',q=1.,at_frame=30,dx=dict(amber_led=[31,32],timing_FAST=[32]),score_changes=[dict(frame=32,drop=15)])
    choice=dict(grade='PERFECT',keyframe=31,drop_frame=32,fresh=True)
    assert dx.validate(blocked_key,choice) is None and dx.validate(blocked_key,dict(choice,drop_frame=34))
    assert dx.validate(blocked_key,dict(choice,fresh=False))
    video=folder/'test.mp4';chart=folder/'chart.csv'
    chart.write_text('0,1,break,0\n.5,2,tap,0\n1,3,tap,0\n','utf8')
    sp.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=black:s=400x400:d=3:r=30','-c:v','libx264',str(video)],check=True)
    view=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1],quad=None)
    probe,_=call('vision');cid=probe['check_id']
    vision=call('vision',check_id=cid,code=mr.checks[cid][1])[0]['vision_id']
    args=dict(video=str(video),scene='handcam',chart=str(chart),offset=1,vision_id=vision)
    start,_=call('scan',video=str(video),vision_id=vision,hand_ring=view['ring'])
    key=start['scan_id']
    with patch.object(sight,'layout',return_value=view):
        pre,img=call('chart',**args,preedit=True)
        assert img and pre['state']=='preedited'
        for _ in range(500):
            s,_=call('scan',scan_id=key)
            if s['state']!='running':break
            time.sleep(.04)
        assert s['state']=='ready' and s['frames']==90,s
        j=dx.get(key)
        j['frames'][33][0]={'yellow':1,'timing':'FAST'}
        j['frames'][34][0]={'yellow':1,'timing':'FAST'}
        j['frames'][46][1]={'pink':.3,'red_led':.6}
        j['trace']=[dict(t=.2,until=.99,value=1010000),dict(t=1.09,until=1.43,value=1007500),
                    dict(t=1.57,until=1.93,value=1007400),dict(t=2.1,until=2.7,value=1007300)]
        blocked('analyze_by_ai',**args,scan_id=key,seconds=1.8)
        first,_=call('analyze_by_ai',review_scope='full',**args,scan_id=key,judge_display='fast_late')
        rid=first['review_id'];job=mr.get(rid)
        page,img=call('model_read',review_id=rid,code=job['pin'],marks=[],uncertain=[3])
        assert len(page['items'])==3 and img and page['items'][0]['dx']['yellow']==[33,34]
        choices=[dict(noteId=1,grade='PERFECT',direction='FAST',frame=2,effect='yellow',keyframe=33),
                 dict(noteId=2,grade='GREAT',frame=2,effect='pink',keyframe=46),dict(noteId=3,grade='UNCERTAIN')]
        blocked('verify',review_id=rid,code=job['verify_code'],decisions=[dict(choices[0],direction=None),*choices[1:]])
        final,_=call('verify',review_id=rid,code=job['verify_code'],decisions=choices)
        assert final['marks']==2 and final['uncertain']==[3] and final['score_review']['status']=='unavailable'
        p=workflow.score_project(job)
        v=audit.compare(p,actual=100.74)
        assert v['status']=='unavailable'
        assert audit.compare(p,actual=100.25,full=True)['status']=='mismatch'
        flat=audit.compare(p,actual=101,full=True,trace=[dict(t=.5,until=2.6,value=1010000)])
        assert flat['first']['matched']==[1] and len(flat['conflicts'])==2
        narrow,img=workflow.reconcile(dict(job,trace=[]),dict(action='next',actual=100.5,whole_chart=True,score_source='top'))
        assert narrow['state']=='need_checkpoint' and img and narrow['frame_times'][1]==1.5
        assert audit.compare(p,actual=101-.25-20/7,full=True)['status']=='within_range'
        assert dx.validate(dict(at_frame=45,dx={'pink':[46]}),choices[1])
        assert dx.validate(dict(at_frame=45,dx={'pink':[46,47]},nearby=[dict(q=1.4)],q=1.5),choices[1])
        blocked('reconcile',review_id=rid,actual=99.)
        data,im=call('reconcile',review_id=rid,actual=99.,whole_chart=True,score_source='top')
        assert data['score_review']['needs_human'] and im and data['score_review']['first']['at']==1.57,data
        nxt,_=call('reconcile',review_id=rid,action='next')
        assert nxt['segment']['at']==1.57 and nxt['items'][0]['noteId']==2
        call('verify',review_id=rid,code=job['verify_code'],decisions=choices[1:2])
        nxt,_=call('reconcile',review_id=rid,action='next')
        assert nxt['segment']['at']==2.1
        call('verify',review_id=rid,code=job['verify_code'],decisions=choices[2:])
        data,_=call('reconcile',review_id=rid,action='finish')
        assert data['score_review']['status']=='mismatch'
        render=dict(review_id=rid,output_dir=str(folder),mode='analyzeByAI',judge_style='source',**args)
        preview,frame=call('render',**render,preview=True)
        assert frame and preview['score_review']['status']=='mismatch'
        jobout,_=call('render',**render)
        for _ in range(500):
            st,_=call('status',job=jobout['job'])
            if st['state']!='running':break
            time.sleep(.08)
        assert st['state']=='done',st
        output=Path(st['folder'])
        assert (output/'score-review.json').is_file() and (output/'frames/2-key.png').is_file()
        report=json.loads((output/'calibration.json').read_text('utf8'))
        human=folder/'edits.json'
        human.write_text(json.dumps({**{k:report[k] for k in ('review_id','window','source','revision')},
                                    'decisions':[dict(noteId=2,grade='NORMAL')]}),'utf8')
        resumed,im=call('resume',folder=str(output),video=str(video),vision_id=vision,decisions_file=str(human))
        assert resumed['items'][0]['user_decision']['grade']=='NORMAL' and im
        new=mr.get(resumed['review_id'])
        result,_=call('verify',review_id=new['id'],code=new['verify_code'],decisions=choices[1:2])
        assert result['marks']==1 and len(job['marks'])==2
        preview,_=call('render',video=str(video),review_id=new['id'],scene='handcam',output_dir=str(folder),preview=True)
        assert preview['statistics']['confirmed']==1 and preview['score_review']['status']=='mismatch'
        assert not Path(os.environ['NOTESCOPE_LIBRARY']).exists()
    print('PASS background scan, preedit, DX effects, red light, earliest mismatch, export and resume')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:exercise(Path(t))
