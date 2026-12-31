"""Offline integration on synthetic labels. Optional --onnx tests the real local engines with a constant-output fixture."""
import sys,struct,tempfile,json,subprocess as sp
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root.parent.parent/'engine'),str(root.parent.parent/'plugins'/'DSH')]
import numpy as np
import detector,calibrate,studio,server,model_review as mr
import test_model
from test_model import call,blocked
def fixture(path):
    # Minimal ONNX Identity returning a fixed detector tensor. No trained weights.
    def var(n):
        return bytes([n]) if n<128 else bytes([128+n%128])+var(n>>7)
    def field(i,v):
        if isinstance(v,int):return var(8*i)+var(v)
        if isinstance(v,str):v=v.encode()
        return var(8*i+2)+var(len(v))+v
    def info(n,shape):
        dims=b''.join(field(1,field(1,i)) for i in shape)
        return field(1,n)+field(2,field(1,field(1,1)+field(2,dims)))
    shape=[1,9,1]
    data=struct.pack('<9f',160,160,192,64,0,0,.95,0,0)
    weight=b''.join(field(1,i) for i in shape)+field(2,1)+field(8,'box')+field(9,data)
    node=field(1,'box')+field(2,'pred')+field(4,'Identity')
    graph=field(1,node)+field(2,'test')+field(5,weight)+field(11,info('image',[1,3,320,320]))+field(12,info('pred',shape))
    path.write_bytes(field(1,8)+field(7,graph)+field(8,field(2,13))+field(14,field(1,'names')+field(2,repr(dict(enumerate(detector.CLASSES))))))

def test(tmp):
    assert detector.normalize('Critical PERFECT')=='CRITICAL_PERFECT'
    assert detector.normalize('PERF') is None
    fixture(tmp/'fixture.onnx')
    if '--onnx' in sys.argv:
        from PIL import Image,ImageDraw,ImageFont
        m=detector.Detector(tmp/'fixture.onnx')
        im=Image.new('RGB',(180,140),'black')
        ImageDraw.Draw(im).text((90,70),'GREAT',font=ImageFont.load_default(size=26),anchor='mm',fill='white')
        box=m.predict(im)[0]
        assert box['grade']=='GREAT' and 'ocr_score' in box
        print('fixture',box,flush=True)
    vid=tmp/'test.mp4'
    sp.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=400x400:duration=2:rate=30','-c:v','libx264',str(vid)],check=True)
    chart=tmp/'chart.csv'
    chart.write_text('0,4,tap,0\n.35,5,tap,0\n.7,2,touch,0,B2\n1.1,1,break,0\n','utf8')
    mr.sight.layout=lambda m,z:dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
    a,img=call('vision');key=a['check_id']
    token=call('vision',check_id=key,code=mr.checks[key][1])[0]['vision_id']
    args=dict(video=str(vid),scene='handcam',chart=str(chart),offset=.25,vision_id=token)
    blocked('model_start',pipeline='compare',judge_model=str(tmp/'absent.onnx'),**args)
    jobargs=dict(args,pipeline='compare',judge_model=str(tmp/'fixture.onnx')) if '--onnx' in sys.argv else dict(args,pipeline='vision')
    data,_=call('model_start',review_scope='full',training=True,**jobargs)
    k=data['review_id'];j=mr.get(k)
    assert 'detections' not in data
    if '--onnx' in sys.argv:assert len(j['signals'])==4
    data,img=call('model_read',review_id=k,code=j['pin'],marks=[dict(noteId=1,grade='GOOD',frame=2)],uncertain=[3])
    assert data['state']=='verify' and len(data['items'])==4 and img
    blocked('verify',review_id=k,code='wrong',decisions=[])
    choices=[dict(noteId=1,grade='GREAT',frame=2,box=[35,53,146,85]),dict(noteId=2,grade='NORMAL'),dict(noteId=3,grade='UNCERTAIN'),dict(noteId=4,grade='PERFECT',frame=2)]
    blocked('verify',review_id=k,code=j['verify_code'],decisions=[dict(choices[0],box=[0,0,190,80]),*choices[1:]])
    assert j['marks'][1]['event']['grade']=='GOOD'
    result,_=call('verify',review_id=k,code=j['verify_code'],decisions=choices)
    assert result['state']=='done' and result['marks']==2 and result['uncertain']==[3]
    result,_=call('render',review_id=k,output_dir=str(tmp),**args)
    server.jobs[result['job']][0].wait(timeout=90)
    result,_=call('status',job=result['job'])
    assert result['state']=='done',result
    folder=Path(result['folder'])
    d=studio.report(folder)
    assert (folder/'audit.html').exists() and len(list((folder/'frames').glob('*.png')))==sum(len(row['times']) for row in d['rows'])
    assert d['rows'][0]['first']['grade']=='GOOD' and d['rows'][0]['decision']['grade']=='GREAT'
    assert studio.dataset(tmp/'data',[folder])['train']==1
    doc=dict(decisions=[dict(noteId=1,grade='NORMAL'),dict(noteId=3,grade='MISS',frame=2)],review_id=k,source=d['source'],revision=0,window=d['window'])
    edits=tmp/'decisions.json';edits.write_text(json.dumps(doc),'utf8')
    dest=studio.apply(folder,edits,vid)
    updated=studio.read(dest/'review.notescope.json')
    assert [e['grade'] for e in updated['events']]==['MISS','PERFECT']
    assert updated['events'][0]['position']=='B2区'
    try:studio.revise(studio.report(dest),doc)
    except ValueError:pass
    else:raise AssertionError('stale edit')
    assert (dest/'NoteScope.mp4').is_file()
    print('PASS: independent read, verify, training export, user override and MP4 revision')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:test(Path(d))
