"""Short offline tests. No real game footage, labels, music or credentials."""
from pathlib import Path
import os,sys,tempfile,json,time,subprocess as sp,wave,math
from unittest.mock import patch
import numpy as np
from PIL import Image
from test_model import call,blocked,review as mr
import core,detector,server,sight,music_source,audio_mix,calibrate,practice_db

def wav(p,x):
    with wave.open(str(p),'wb') as out:
        out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000)
        out.writeframes((np.clip(x,-1,1)*30000).astype('<i2').tobytes())

def exercise(folder):
    os.environ['NOTESCOPE_LIBRARY']=str(folder/'unused.sqlite3')
    os.environ['NOTESCOPE_JUDGE_MODEL']=str(folder/'not-installed.onnx')
    vid=folder/'test.mp4';ref=folder/'ref.wav';chart=folder/'test.csv'
    raw=folder/'hand.wav'
    t=np.arange(16000*6)/16000
    rng=np.random.default_rng(3)
    tone=.16*np.sin(2*np.pi*(310*t+58*t*t))+.06*rng.normal(size=t.shape)
    y=tone+.14*np.sin(2*np.pi*1500*t)
    x=np.r_[np.zeros(4000),tone[:-4000]]+.12*np.sin(2*np.pi*910*t)
    wav(ref,y);wav(raw,x)
    sp.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=400x400:duration=6:rate=30',
            '-i',str(raw),'-c:a','aac','-c:v','libx264',str(vid)],check=True)
    m=core.probe(vid)
    mix=music_source.confirm(m,{},ref,audio_mix.pcm(vid))
    assert abs(mix['offset']-.25)<.015,mix
    token='synthetic'
    mix.update(identity=dict(note_total=4),source=dict(site='fixture'))
    music_source.verified[token]=dict(tmp=None,at=time.monotonic(),signature=music_source.sig(m),mix=mix)
    chart.write_text('0,4,tap,0\n.12,4,break,0\n.5,1,hold,.5\n1.4,7,break,0\n','utf8')
    shifted,_=core.project(m,chart=str(chart),anchors=[[1,2.01],[2,3.02]])
    assert abs(shifted['offset']-1)<1e-6 and abs(core.chart_time(shifted,0)-1)<1e-6
    assert abs(shifted['notes'][2]['len']-.505)<1e-6
    # Recalibrating an already exported project must not apply drift twice.
    saved=folder/'saved.notescope.json'
    saved.write_text(json.dumps(shifted),'utf8')
    retimed,_=core.project(m,chart=str(saved),anchors=[[0,.8],[1,1.79],[2,2.80]])
    assert abs(retimed['notes'][2]['len']-.495)<1e-6
    assert abs(core.judgement_time(retimed,retimed['notes'][2])-1.79)<1e-6
    reset,_=core.project(m,chart=str(saved),offset=-.2)
    assert abs(reset['notes'][2]['len']-.5)<1e-6 and abs(reset['offset']+.2)<1e-6
    crossing=folder/'cross.csv'
    crossing.write_text('0,1,hold,3\n.4,5,tap,0\n1.2,2,break,0\n','utf8')
    timing,_=call('chart',video=str(vid),chart=str(crossing),offset=1)
    assert [hit['noteId'] for hit in timing['sync_checks']]==[2,3,1] and timing['last']==4.
    # The TAP is outside the clip but could have left its text on this BREAK.
    edge=mr.make_rows(m,shifted,dict(capture=None,ring=[0,0,1,1]),dict(start=1.05,seconds=.2))
    assert len(edge)==1 and edge[0]['i']==2 and edge[0]['rivals'][0]['noteId']==1
    assert mr.ambiguous(edge[0],dict(grade='GREAT',frame=2))
    assert mr.ambiguous(edge[0],dict(grade='GREAT',frame=1,fresh=True))
    assert not mr.ambiguous(edge[0],dict(grade='GREAT',frame=2,fresh=True))
    limited=mr.make_rows(m,shifted,dict(capture=None,ring=[0,0,1,1]),dict(start=edge[0]['q'],seconds=.2))
    assert mr.ambiguous(limited[0],dict(grade='GREAT',frame=2,fresh=True))
    local,_=call('chart',video=str(vid),chart=str(chart),reference=str(ref),audio_offset=.25,
                 require_music=True,reference_first=.75)
    assert local['offset']==1 and local['mix']['offset']==.25
    blocked('chart',video=str(vid),chart=str(chart),offset=1,require_music=True)
    args=dict(video=str(vid),chart=str(chart),scene='handcam',start=.8,seconds=2.2)
    blocked('analyze_by_ai',**args,offset=1)
    ask,_=call('vision')
    cid=ask['check_id']
    args['vision_id']=call('vision',check_id=cid,code=mr.checks[cid][1])[0]['vision_id']
    blocked('analyze_by_ai',**args,scope='full')
    blocked('analyze_by_ai',**args,offset=1,pipeline='auto')
    blocked('analyze_by_ai',**args,offset=1,require_music=True)
    blocked('analyze_by_ai',**args,offset=1,reference_id=token,reference_first=1.7)
    timing,img=call('chart',video=str(vid),chart=str(chart),offset=1,check_sync=True,vision_id=args['vision_id'])
    assert img and len(timing['sync_checks'])==3
    geom=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
    with patch.object(sight,'layout',return_value=geom),patch.object(detector,'Detector',side_effect=AssertionError('detector in AI mode')):
        result,img=call('analyze_by_ai',review_scope='full',**args,reference_id=token,reference_first=.75,require_music=True)
        assert result['mode']=='analyzeByAI' and result['audio']=='reference_bound'
        key=result['review_id'];job=mr.get(key)
        assert not job['training'] and not job['engine'] and not job['model_id']
        votes=[dict(noteId=1,grade='GREAT',frame=2),dict(noteId=2,grade='GREAT',frame=2),
               dict(noteId=3,grade='GOOD',frame=3),dict(noteId=4,grade='GREAT',frame=2)]
        page,_=call('model_read',review_id=key,code=job['pin'],marks=[votes[1],*votes[2:]])
        assert len(page['items'])==4 and page['items'][0]['rivals'][0]['kind']=='BREAK'
        assert not mr.ambiguous(job['rows'][1],dict(votes[1],fresh=True))
        done,_=call('verify',review_id=key,code=job['verify_code'],decisions=votes)
        assert done['uncertain']==[2] and done['marks']==3 and not done['collection']
        opts=dict(review_id=key,mode='analyzeByAI',output_dir=str(folder),video=str(vid),scene='handcam')
        # Expiring the search cache must not drop a pinned track.
        music_source.verified.clear()
        blocked('render',**dict(opts,mode='practice'))
        blocked('render',**dict(opts,reference_id='other'))
        blocked('render',**dict(opts,offset=1.15))
        pre,_=call('render',**opts,preview=True)
        assert pre.get('audio')=='reference_preview',pre
        out,_=call('render',**opts)
        server.jobs[out['job']][0].wait(timeout=90)
        out,_=call('status',job=out['job'])
        assert out['state']=='done',out
        assert out['audio']=='reference_mixed' and out['audio_check']['verified_aac_packets']>80
        dest=Path(out['folder'])
        p=core.load_json(dest/'review.notescope.json')
        e=p['events']
        assert e[0]['nt']=='TAP' and e[0]['grade']=='GREAT' and e[1]['pending']
        assert p['statistics']['byType']['BREAK']['GREAT']==1
        assert e[2]['nt']=='HOLD' and abs(e[2]['t']-2)<.015 and abs(e[2]['evidence_time']-2.155)<.015
        assert not practice_db.path().exists()
        log=core.load_json(dest/'calibration.json')
        assert log['rows'][1]['pending_reason'] and log['rows'][1]['rivals'][0]['kind']=='TAP'
        # Replacing a local reference in place after preview must stop the export.
        with ref.open('ab') as f:f.write(b'changed')
        blocked('render',**opts)
        # Check the actual final audio for both the original and the reference-only tone.
        raw=core.run(['ffmpeg','-v','error','-i',dest/'NoteScope.mp4','-vn','-ac','1','-ar','16000','-f','f32le','-'])
        signal=np.frombuffer(raw,dtype='<f4')
        spectrum=np.abs(np.fft.rfft(signal[4000:20000]))
        assert min(spectrum[910],spectrum[1500])>150,(spectrum[910],spectrum[1500])
        # The HOLD end (2.0 - 0.8 into the clip) meets the yellow playhead at frame 36.
        raw=core.run(['ffmpeg','-v','error','-ss','1.2','-i',dest/'NoteScope.mp4','-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-'])
        rgb=np.frombuffer(raw,np.uint8).reshape(1080,1920,3)
        assert rgb[934,538,0]>170 and rgb[934,538,1]>160
        assert rgb[934,542,1]>145,rgb[934,542]
    print('PASS AI-only, TAP/BREAK, HOLD and rail, 250ms automatic alignment, AAC mux and spectral checks, no training write')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:exercise(Path(temp))
