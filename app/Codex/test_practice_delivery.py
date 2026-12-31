"""Exercise Codex finish through the real renderer using only synthetic inputs."""
import base64, io, json, math, os, subprocess, tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from PIL import Image, ImageDraw
from test_model import call, review, blocked
import server, practice_db, session_store, focused, sight, calibrate, core, dx_scan


def vision():
    key=call('vision')[0]['check_id']
    return call('vision',check_id=key,code=review.checks[key][1])[0]['vision_id']


def text_clip(folder):
    """Known clean, clipped and empty regions. The visual votes are scripted."""
    video=folder/'labels.mp4'
    chart=folder/'labels.csv'
    chart.write_text('0,1,tap,0\n.5,2,tap,0\n1,3,tap,0\n1.5,4,tap,0\n','utf8')
    centers=[.30,.30,0, .70,.30,0, .30,.70,0, .70,.70,0]+[.5,.5,0]*4
    labels=[(9,'GREAT',(216,216)),(24,'PERFECT',(504,216)),(39,'GOOD',(354,504))]
    # Moving synthetic rim exercises the real layout check. Only the white
    # words exceed the ink threshold, including in the encoded JPEG sheet.
    def frame(n):
        glow=round(22+20*math.sin(n*math.pi/36))
        im=Image.new('RGB',(720,720),(35+glow,32+glow,85+glow))
        d=ImageDraw.Draw(im)
        d.ellipse((30,30,690,690),fill=(9+glow,12+glow,39+glow),outline='#7882e8',width=9)
        for angle in range(0,360,45):
            d.arc((48,48,672,672),angle+2,angle+43,fill='#4e476f',width=6)
        d.arc((48,48,672,672),-90,n*5-90,fill='#5890b9',width=6)
        d.text((360,360),'SYNTHETIC',font=review.font(19),anchor='mm',fill='#8880a1')
        for start,text,xy in labels:
            if start<=n<start+7:d.text(xy,text,anchor='mm',font=review.font(42),fill='white')
        return im.tobytes()
    cmd=['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','720x720','-r','30','-i','-',
         '-f','lavfi','-i','sine=frequency=440:duration=2.4','-c:a','aac','-c:v','libx264','-pix_fmt','yuv420p',str(video)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for n in range(72):proc.stdin.write(frame(n))
        proc.stdin.close()
        assert proc.wait(timeout=30)==0
    return dict(video=str(video),chart=str(chart),scene='handcam',centers=centers,offset=.3,title='Synthetic labels',
                scope='full',judge_display='text',chain=True,output_dir=str(folder/'out'))


def ink(im):
    return im.convert('L').point(lambda v:255 if v>205 else 0).getbbox()


def text_evidence(folder):
    args=text_clip(folder)
    token=vision()
    info,_=call('inspect',video=args['video'],vision_id=token,times=[.36,.86,1.36])
    layout=info['screening']
    assert layout['layout']=='handcam' and layout['code']=='OK',layout
    scan,_=call('scan',video=args['video'],vision_id=token,hand_ring=layout['hand_ring'])
    key=scan['scan_id']
    assert dx_scan.get(key)['done'].wait(30)
    ready,_=call('scan',scan_id=key)
    assert ready['state']=='ready' and ready['frames']==72,ready
    data,_=call('practice',vision_id=token,delegate=True,scan_id=key,**args)
    assert data['task_id']==scan['task_id']
    j=review.get(data['review_id'])
    task=data['task_id']
    assert j['host']=='Codex' and session_store.directory('Codex',task).is_dir()
    assert not session_store.directory('DSH',task).exists()
    page,pic=call('reconcile',review_id=j['id'],action='finish',score_source='unreadable')
    assert page['state']=='delegated' and not pic and len(page['work'])==1
    page,pic=call('task',action='claim',task_id=task,**page['work'][0])
    assert [item['noteId'] for item in page['items']]==[1,2,3,4] and 'text_issue' in page['instruction']
    with Image.open(io.BytesIO(base64.b64decode(pic['data']))) as sheet:
        assert sheet.size==(1320,466)
        assert all('at_frame' in r for r in j['rows']) and all('at_frame' not in r for r in page['items'])
        for n in range(4):
            x=12+660*(n%2);y=90+204*(n//2)
            assert ink(sheet.crop((x,y,x+180,y+140))) is None
            assert bool(ink(sheet.crop((x+208,y,x+388,y+140))))==(n<3)
    # The boxes are fixed in native 180x140 coordinates. Confirm that each
    # actually encloses the complete glyphs, with no ruler pixels in the PNG.
    votes=[dict(noteId=1,grade='GREAT',frame=2,box=[47,59,133,83],fresh=True),
           dict(noteId=2,grade='PERFECT',frame=2,box=[35,59,147,83],fresh=True),
           dict(noteId=3,grade='UNCERTAIN',text_issue='cropped'),
           dict(noteId=4,grade='UNCERTAIN',text_issue='no_text')]
    for v in votes:
        i=v['noteId']
        with Image.open(calibrate.tile(j,i,2)) as im:bounds=ink(im)
        if i<3:
            assert all(0<=d<=10 for d in [bounds[0]-v['box'][0],bounds[1]-v['box'][1],
                   v['box'][2]-bounds[2],v['box'][3]-bounds[3]]),(i,bounds)
        elif i==3:assert bounds and bounds[2]==180,bounds
        else:assert bounds is None
    submit=dict(review_id=j['id'],code=j['verify_code'])
    blocked('verify',**submit,decisions=[dict(votes[0],text_issue='cropped'),*votes[1:]])
    blocked('verify',**submit,decisions=[*votes[:3],dict(votes[3],text_issue='not_sure')])
    assert not j['reviewed_ids'] and not practice_db.path().exists()
    running,pic=call('verify',**submit,decisions=votes)
    assert not pic and running['delivery']=='rendering' and j['pages_sent']==1,running
    receipt=running['collection']
    assert receipt['eligible']==receipt['added']==receipt['skipped']==2 and receipt['sampling']=='sent'
    assert receipt['skip_reasons']=={'cropped':1,'no_text':1}
    assert running['score_review']['status']=='unavailable'
    assert server.jobs[running['job']][0].wait(timeout=60)==0
    out,_=call('status',job=running['job'])
    assert out['delivery']=='complete' and out['collection']==receipt and out['score_review']['needs_human']
    folder=Path(out['folder'])
    with closing(practice_db.connect()) as db:
        saved=db.execute('SELECT note,grade,decision,png FROM current ORDER BY note').fetchall()
    assert len(saved)==2
    for row,v in zip(saved,votes):
        assert row['note']==v['noteId'] and row['grade']==v['grade'] and json.loads(row['decision'])==v
        assert row['png']==(folder/'frames'/f"{row['note']}-2.png").read_bytes()
    assert core.load_json(folder/'collection.json')==receipt
    report=core.load_json(folder/'calibration.json')
    assert report['rows'][2]['decision']['text_issue']=='cropped'
    assert report['initial_collection']['added']==2 and report['rows'][2]['initial_skip']=='等级字被裁切'
    assert sum('initial_skip' in r for r in report['rows'])==2
    assert all(r['dx_captured'] and (folder/'frames'/f"{r['noteId']}-dx.jpg").is_file() for r in report['rows'])
    meta=core.probe(out['video_file'])
    assert (meta['width'],meta['height'],meta['audio'])==(1920,1080,'aac') and abs(meta['duration']-2.4)<.06
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',out['video_file'],'-f','null','-'],check=True,timeout=30)
    review.sessions.clear()
    summary=call('task',action='status',task_id=task)[0]
    assert summary['score_review']==session_store.score_summary(out['score_review'])
    assert summary['video_file']==out['video_file'] and summary['collection']==receipt
    project=core.load_json(folder/'review.notescope.json')
    assert project['model_review']['centers']==args['centers'] and 'centers' not in out['model_review']
    resumed,_=call('resume',video=args['video'],folder=str(folder),vision_id=vision(),note_ids=[1])
    reopened=review.get(resumed['review_id'])
    assert reopened['params']['centers']==args['centers']
    for old,new in zip(j['rows'],reopened['rows']):
        assert all(old[k]==new[k] for k in ('u','v','a','rect'))
        # Reopening an explicit note can append F4–F8 but cannot retime F1–F3.
        assert new['times'][:len(old['times'])]==old['times']
    assert len(reopened['rows'][0]['times'])==8
    print('PASS labelled clip, real layout and scan, bounded judge, glyph bounds, crop bytes, offline task status, 1080p and AAC decode')

    # Same clip, no eligible decisions. Distinguish missing annotations from
    # reviewer-reported visual problems and leave the previous batch alone.
    page,_=call('practice',vision_id=vision(),note_ids=[1,2,3,4],**args)
    assert all(r.get('late_times') for r in page['items']) and 'F4' in page['instruction']
    j=review.get(page['review_id'])
    before=practice_db.path().read_bytes()
    votes[0].pop('box')
    votes[1].pop('fresh')
    call('verify',review_id=j['id'],code=j['verify_code'],decisions=votes)
    running,pic=call('reconcile',review_id=j['id'],action='finish',score_source='unreadable')
    assert not pic and running['delivery']=='rendering' and j['pages_sent']==1
    receipt=running['collection']
    assert receipt['status']=='empty' and receipt['sampling']=='requested' and receipt['eligible']==0
    assert receipt['skip_reasons']=={'cropped':1,'no_text':1,'missing_fresh':1,'missing_box':1}
    assert receipt['skipped']==sum(receipt['skip_reasons'].values())==4
    assert all(calibrate.SKIP_LABELS[k] in receipt['reason'] for k in receipt['skip_reasons'])
    assert receipt['added']==receipt['updated']==0 and receipt['library_samples']==2
    assert server.jobs[running['job']][0].wait(timeout=60)==0
    out,_=call('status',job=running['job'])
    assert out['delivery']=='partial' and practice_db.path().read_bytes()==before
    assert core.load_json(Path(out['folder'])/'collection.json')==out['collection']==receipt
    # Task status must not advertise a file that is no longer present.
    Path(out['video_file']).rename(Path(out['folder'])/'moved.mp4')
    status=call('task',action='status',task_id=out['task_id'])[0]
    assert status['video_missing'] and 'video_file' not in status and status['collection']==receipt
    print('PASS partial video, four independent skip reasons, explicit IDs, unchanged database, moved video')


def skip_checks():
    vote=dict(grade='GREAT',frame=2,box=[20,30,130,80],fresh=True)
    j=dict(pending=set(),focused=True,verified_ids={1},reviewed_ids={1},score_review={'needs_human':True})
    assert calibrate.sample_skip(j,2,vote)=='unreviewed'
    assert calibrate.sample_skip(j,1,dict(grade='GREAT',effect='pink'))=='non_text'
    assert calibrate.sample_skip(j,1,dict(grade='GREAT',drop_frame=80))=='non_text'
    assert calibrate.sample_skip(j,1,dict(grade='MISS',slide_text='TOO LATE'))=='too_late'
    assert calibrate.sample_skip(j,1,dict(grade='UNCERTAIN'))=='uncertain'
    assert calibrate.sample_skip(j,1,dict(grade='NORMAL'))=='normal'
    for issue in calibrate.TEXT_ISSUES:
        assert calibrate.sample_skip(j,1,dict(grade='UNCERTAIN',text_issue=issue))==issue
    j['pending']={1}
    j['unassigned']=[dict(candidate_ids=[1,2])]
    assert calibrate.sample_skip(j,1,dict(grade='UNCERTAIN'))=='shared_miss'
    j['pending'].clear()
    with tempfile.TemporaryDirectory() as directory:
        j['stash']=session_store.Evidence(Path(directory))
        assert calibrate.sample_skip(j,1,vote)=='missing_frame'
    print('PASS unreviewed, non-text, shared MISS, pending, ordinary, no frame and explicit visual reasons')


def exercise(folder):
    video=folder/'simulation.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=400x400:duration=2:rate=30',
                    '-c:v','libx264',str(video)],check=True)
    chart=folder/'notes.csv'
    chart.write_text(''.join(f'{i/5},{i%8+1},tap,0\n' for i in range(1,10)),encoding='utf8')
    def begin(**options):
        info,_=call('practice',video=str(video),scene='handcam',chart=str(chart),offset=0,vision_id=vision(),
                    scope='full',output_dir=str(folder/'output'),chain=True,**options)
        return review.get(info['review_id'])
    def finish(j):
        return call('reconcile',action='finish',review_id=j['id'],score_source='unreadable')
    def wait(data,expected):
        assert data['next_action']=='status' and Path(data['preview_file']).is_file(),data
        job=data['job']
        server.jobs[job][0].wait(timeout=60)
        out,_=call('status',job=job)
        assert out['state']=='done' and out['delivery']==expected,out
        assert Path(out['video_file']).stat().st_size>1024
        # A macOS temp path may be spelled /var or /private/var.
        # Verify both filesystem identity and the canonical delivery path.
        delivered=Path(out['folder'])
        requested=folder/'output'
        assert delivered.parent.samefile(requested)
        assert delivered.parent==requested.resolve(strict=True)
        assert Path(out['video_file']).resolve(strict=True).parent==delivered
        assert json.loads((Path(out['folder'])/'collection.json').read_text('utf8'))==out['collection']
        task=call('task',action='status',task_id=data['task_id'])[0]
        assert task['delivery']==expected and task['collection']==out['collection'] and task['video_file']==out['video_file']
        assert task['score_review']==session_store.score_summary(out['score_review'])
        return out

    j=begin()
    page,pic=finish(j)
    assert pic and page['state']=='verify' and 1<=len(page['items'])<=4 and j['pages_sent']==1
    task=j['task_id']
    review.sessions.clear()
    page,pic=call('task',action='resume',task_id=task,vision_id=vision(),chain=True)
    j=review.get(page['review_id'])
    assert j['sample_page'] and j['pages_sent']==1
    decisions=[dict(noteId=item['noteId'],grade='NORMAL') for item in page['items']]
    decisions[0].update(grade='PERFECT',frame=2,box=[22,48,154,84],fresh=True)
    if len(decisions)>1:decisions[1].update(grade='PERFECT',frame=2,box=[22,48,154,84])
    out,pic=call('verify',review_id=j['id'],code=j['verify_code'],decisions=decisions)
    assert not pic and out['collection']['added']==1 and out['score_review']['needs_human'],out
    assert out['collection']['sampling']=='sent'
    assert out['collection']['skip_reasons']=={'missing_fresh':1,'normal':2,'unreviewed':5}
    duplicate,_=finish(j)
    assert duplicate['job']==out['job']
    wait(out,'complete')
    assert practice_db.stats()['samples']==1
    assert finish(j)[0]['job']==out['job']
    print('PASS no score, one sampling page across restart, only fresh box written, automatic MP4, idempotent finish')

    j=begin()
    j.update(pages_sent=12,splits=32)
    page,pic=finish(j)
    assert pic and page['state']=='verify' and j['pages_sent']==13
    votes=[dict(noteId=item['noteId'],grade='NORMAL') for item in page['items']]
    out,pic=call('verify',review_id=j['id'],code=j['verify_code'],decisions=votes)
    assert not pic and out['collection']['status']=='empty'
    assert out['collection']['sampling']=='sent'
    wait(out,'partial')
    assert practice_db.stats()['samples']==1
    print('PASS sampling beyond old page and split caps, no repeated sampling, real MP4 and empty receipt')

    j=begin()
    with patch.object(review,'frames',side_effect=subprocess.TimeoutExpired('ffmpeg',12)):
        out,pic=finish(j)
    assert not pic and out['collection']['sampling']=='failed' and not j['pages_sent']
    assert '补采取图失败' in out['collection']['reason']
    wait(out,'partial')
    print('PASS failed sampling decode does not prevent delivery')

    j=begin(judge_display='fast_late')
    out,pic=finish(j)
    assert not pic and out['collection']['sampling']=='no_miss_hint' and not j['pages_sent']
    wait(out,'partial')
    print('PASS no automatic text page without a MISS hint in fast-late mode')

    j=begin(judge_display='fast_late')
    with patch.object(calibrate,'collect',side_effect=OSError('library offline')):
        out,pic=finish(j)
    assert not pic and out['collection']['status']=='failed'
    wait(out,'partial')
    assert practice_db.stats()['samples']==1
    print('PASS library unavailable, still delivers video with explicit failure receipt')

    j=begin(note_ids=[2])
    out,_=call('verify',review_id=j['id'],code=j['verify_code'],
               decisions=[dict(noteId=2,grade='CRITICAL_PERFECT',frame=2,box=[24,52,132,89],fresh=True)])
    with patch.object(server,'start_job',side_effect=OSError('preview offline')):
        failed,_=finish(j)
    assert failed['state']=='failed' and failed['collection']['status']=='written',failed
    task=j['task_id']
    assert call('task',action='status',task_id=task)[0]['state']=='failed'
    batch=failed['collection']['batch']
    review.sessions.clear()
    with patch.object(calibrate,'collect',side_effect=AssertionError('must reuse existing receipt')):
        resumed,pic=call('task',action='resume',task_id=task,vision_id=vision())
    assert not pic and resumed['collection']['batch']==batch
    wait(resumed,'complete')
    print('PASS failed preview recorded, explicit resume reuses existing sample batch')

    j=begin()
    call('task',action='stop',task_id=j['task_id'])
    before=len(server.jobs)
    assert finish(j)[0]['state']=='paused' and len(server.jobs)==before
    print('PASS stopped task cannot collect or render')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with patch.dict(os.environ,NOTESCOPE_LIBRARY=str(root/'library.db'),NOTESCOPE_TASK_HOME=str(root/'tasks'),
                        NOTESCOPE_DX_MODEL=str(root/'missing.npz'),CODEX_HOME=str(root/'codex'),
                        NOTESCOPE_JUDGE_MODEL=str(root/'missing.onnx'),DSH_HOME=str(root/'home'),
                        NOTESCOPE_HOME=str(root/'notescope')):
            skip_checks()
            with patch.dict(os.environ,NOTESCOPE_LIBRARY=str(root/'glyphs.db')):text_evidence(root)
            with patch.object(sight,'layout',return_value=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])):
                exercise(root)
