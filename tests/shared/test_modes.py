"""End-to-end dual-mode regression. Uses generated media and an untrained ONNX fixture."""
from pathlib import Path
from unittest.mock import patch
import json, os, sys, subprocess as sp, tempfile, hashlib
import test_model
from test_model import call,blocked,review as mr
from test_beta import fixture
import neural, detector, server, studio, practice_db as db, sight, calibrate

def expect_error(code,action,**args):
    try:call(action,**args)
    except sight.Reject as e:assert code==e.code,str(e)
    else:raise AssertionError(code)

def finish(key,args,tmp,mode):
    # Exercise aliases on every OS, including machines without symlink privileges.
    sub=tmp/'output alias'
    sub.mkdir(exist_ok=True)
    opts=dict(args,review_id=key,mode=mode,output_dir=str(sub/'..'))
    blocked('render',**dict(opts,mode='practice' if mode=='test' else 'test'))
    blocked('render',**dict(opts,seconds=.75))
    result,img=call('render',**opts,preview=True)
    assert result['state']=='done' and img
    result,_=call('render',**opts)
    server.jobs[result['job']][0].wait(timeout=90)
    result,_=call('status',job=result['job'])
    assert result['state']=='done',result
    export=Path(result['folder'])
    assert export==export.resolve(strict=True) and export.parent==tmp.resolve(strict=True)
    files=[Path(f) for f in result['files']]
    assert all(f.is_file() and f.stat().st_size for f in files)
    assert ('inference.json' if mode=='test' else 'collection.json') in {f.name for f in files}
    if mode=='test':
        import zipfile
        viewer=result['viewer']
        assert {'video','html','zip'}<=viewer.keys()
        assert ('summary' in viewer) != ('summary_warning' in viewer)
        with zipfile.ZipFile(viewer['zip']) as archive:
            assert len(archive.namelist())==2 and archive.testzip() is None
            for name in ('html','video'):
                file=Path(viewer[name])
                assert archive.read(file.relative_to(result['folder']).as_posix())==file.read_bytes()
    else:
        assert 'viewer' not in result
    return Path(result['folder'])

def vote_checks():
    r=dict(i=1,times=[.065,.16,.255],q=.1,kind='TAP')
    z=dict(grade='GREAT',box=[30,52,150,86],score=.93)
    a,b=dict(z,frame=2),dict(z,frame=3)
    assert neural.decide(r,[a,b],30)['grade']=='GREAT'
    for hits in ([],[b],[a,dict(b,grade='GOOD')],[a,dict(b,score=.47)],[a,a,b],[dict(a,ambiguous=True),b],
                 [a,dict(b,box=[0,1,20,35])]):
        assert neural.decide(r,hits,30)['grade']=='UNCERTAIN'
    assert neural.decide(dict(r,times=[.065,.16,.16]),[a,b],30)['grade']=='UNCERTAIN'
    assert not calibrate.loss('TAP','PERFECT') and calibrate.loss('BREAK','PERFECT')
    assert not calibrate.loss('BREAK','CRITICAL_PERFECT')

def exercise(tmp):
    vote_checks()
    vid=tmp/'demo.mp4';other=tmp/'other.mp4';chart=tmp/'chart.csv'
    for path,source in ((vid,'testsrc2'),(other,'testsrc')):
        sp.run(['ffmpeg','-v','error','-f','lavfi','-i',source+'=size=400x400:duration=2:rate=30','-pix_fmt','yuv420p','-c:v','libx264',str(path)],check=True)
    chart.write_text('0,4,tap,0\n.35,5,tap,0\n.7,2,touch,0,B2\n1.1,1,break,0\n1.96,7,tap,0\n','utf8')
    args=dict(video=str(vid),chart=str(chart),offset=0,scene='handcam')
    mr.sight.layout=lambda m,z:dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
    os.environ['NOTESCOPE_LIBRARY']=str(tmp/'isolated.sqlite3')
    path=tmp/'fixed.onnx'
    os.environ['NOTESCOPE_JUDGE_MODEL']=str(path)
    expect_error('NS_MODEL_UNAVAILABLE','ready')
    expect_error('NS_MODEL_UNAVAILABLE','test',**args)
    path.write_bytes(b'bad-model')
    expect_error('NS_MODEL_UNAVAILABLE','ready')
    fixture(path)
    raw=path.read_bytes()
    path.write_bytes(raw.replace(b"CRITICAL_PERFECT",b'INCORRECT_LABEL_'))
    expect_error('NS_MODEL_UNAVAILABLE','test',**args)
    path.write_bytes(raw)
    with patch.object(detector.Detector,'predict',side_effect=RuntimeError('engine stopped')):
        expect_error('NS_INFERENCE_FAILED','test',**args)
    assert not mr.sessions
    blocked('test',**args,events=[])
    blocked('test',**args,pipeline='auto')
    blocked('test',**args,training=True)
    blocked('practice',**args)
    blocked('practice',**args,judge_model=str(path))
    assert call('ready')[0]['ready']
    assert call('library')[0]['samples']==0 and not db.path().exists()
    result,img=call('test',ai_review=False,**args)
    assert result['method']=='onnx_only' and result['marks']==4 and result['uncertain']==[5] and result['coverage']==.8 and not img,result
    assert 'rapidocr_onnxruntime' not in sys.modules and not mr.verified
    key=result['review_id']
    blocked('verify',review_id=key)
    blocked('model_read',review_id=key,marks=[])
    blocked('render',**args,output_dir=str(tmp),review_id=key,achievement=101)
    folder=finish(key,args,tmp,'test')
    import csv
    with (folder/'inference.csv').open(encoding='utf-8-sig') as out:records=list(csv.reader(out))
    assert len(records)==6 and records[-1][4]=='UNCERTAIN' and records[-1][records[0].index('待核原因')] and records[1][4]=='GREAT'
    assert records[-1][-1]=='本机模型待核' and records[1][-1]=='本机 ONNX 自动判定'
    inf=studio.read(folder/'inference.json')
    assert len(inf['rows'])==5 and not inf['ocr'] and not inf['visual_review'] and inf['model_id']==hashlib.sha256(raw).hexdigest()
    project=studio.read(folder/'review.notescope.json')
    assert project['statistics']['pending']==1 and project['statistics']['confirmed']==4
    assert not (folder/'calibration.json').exists() and not (folder/'audit.html').exists() and not db.path().exists()
    dense=tmp/'dense.csv'
    dense.write_text('.35,4,tap,0\n.4,4,tap,0\n','utf8')
    result,_=call('test',**dict(args,chart=str(dense)))
    assert result['uncertain']==[1,2] and result['marks']==0
    with patch.object(detector.Detector,'predict',return_value=[]):
        result,_=call('test',**args)
        assert result['recognized']==0 and len(result['uncertain'])==5
    assert not db.path().exists()
    print('PASS test: runtime, no OCR/vision, conflicts, missing weights, no fallback, isolation, pending, MP4')
    challenge,_=call('vision')
    cid=challenge['check_id']
    token=call('vision',check_id=cid,code=mr.checks[cid][1])[0]['vision_id']
    choices=[dict(noteId=1,grade='GREAT',frame=2,box=[24,50,150,85]),
             dict(noteId=2,grade='CRITICAL_PERFECT',frame=2,box=[24,50,150,85]),
             dict(noteId=3,grade='NORMAL'),dict(noteId=4,grade='PERFECT',frame=2),dict(noteId=5,grade='NORMAL')]
    def collect(video):
        with patch.dict(os.environ,NOTESCOPE_JUDGE_MODEL=str(tmp/'absent.onnx')):
            a,img=call('practice',review_scope='full',vision_id=token,**dict(args,video=str(video)))
            k=a['review_id'];j=mr.get(k)
            data,img=call('model_read',review_id=k,code=j['pin'],marks=[])
            assert len(data['items'])==5 and img
            assert 'text_issue' in data['instruction'] and '180×140' in data['instruction']
            before=db.stats()
            blocked('verify',review_id=k,code=j['verify_code'],decisions=choices[:-1])
            assert db.stats()==before
            done,_=call('verify',review_id=k,code=j['verify_code'],decisions=choices)
            assert done['verified']==5 and done['state']=='score_review' and done['next_action']=='check'
            assert not done.get('collection') and db.stats()==before
            import core
            actual=101-core.cost(core.summary(j['project']),'TAP','GREAT')[0]-.25
            done,_=call('reconcile',review_id=k,action='finish',whole_chart=True,actual=actual,score_source='result')
            assert done['next_action']=='status',done
            server.jobs[done['job']][0].wait(timeout=60)
            out,_=call('status',job=done['job'])
            assert out['state']=='done' and Path(out['video_file']).is_file(),out
            return k,done['collection']
    key,col=collect(vid)
    assert col['added']==2 and col['skipped']==3 and db.stats()['samples']==2
    assert col['skip_reasons']=={'normal':2,'missing_box':1} and col['eligible']==2
    folder=server.jobs[mr.get(key)['export_job']][1]
    assert studio.read(folder/'collection.json')==col and studio.report(folder)['mode']=='practice'
    same=collect(vid)[1]
    assert same['unchanged']==2 and db.stats()['samples']==2
    assert same['status']=='unchanged' and '重复 2' in same['reason'] and '人工' not in same['reason']
    doc=dict(review_id=key,window=studio.report(folder)['window'],source=studio.report(folder)['source'],revision=0,
             decisions=[dict(noteId=1,grade='NORMAL'),dict(choices[1],grade='GOOD')])
    edits=tmp/'edit.json';edits.write_text(json.dumps(doc),'utf8')
    revised=studio.apply(folder,edits,vid)
    changed=studio.read(revised/'collection.json')
    assert changed['withdrawn']==1 and changed['updated']==1
    guarded=collect(vid)[1]
    assert guarded['protected']==2 and '人工标注保护 2' in guarded['reason'] and '重复' not in guarded['reason']
    assert db.stats()['samples']==1 and db.stats()['classes']['GOOD']==1
    assert db.undo(changed['batch'])==2
    assert db.stats()['samples']==2 and db.stats()['human']==0
    collect(other)
    before=db.stats()
    assert before['videos']==2 and before['samples']==4 and before['can_split']
    target=tmp/'snapshot'
    stats=db.export(target)
    assert stats['train']==2 and stats['val']==2
    studio.check_split(target)
    lines=[json.loads(s) for s in (target/'manifest.jsonl').read_text().splitlines()]
    assert len({(r['source'],r['split']) for r in lines})==2
    (target/'manifest.jsonl').write_text('\n'.join(json.dumps(dict(r,source='same')) for r in lines))
    try:studio.check_split(target)
    except ValueError:pass
    else:raise AssertionError('split leak')
    digest=hashlib.sha256(db.path().read_bytes()).digest()
    call('test',**args)
    assert db.stats()==before and digest==hashlib.sha256(db.path().read_bytes()).digest()
    print('PASS practice: two passes, dedup, protected corrections, removal, undo, training/validation source split')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:exercise(Path(t))
