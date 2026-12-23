"""Exercise the actual transferred weights and exported video on generated colors and tones."""
from pathlib import Path
from unittest.mock import patch
import os,sys,subprocess as sp,json,tempfile,time
import numpy as np
root = Path(__file__).resolve().parents[1]
if (not __debug__ or len(sys.argv) != 2 or sys.argv[1] not in ('Codex','DSH')
        or Path.cwd() != root/'app'/sys.argv[1] or os.environ.get('NOTESCOPE_TEST') != '1'
        or Path(os.environ.get('NOTESCOPE_LIBRARY','')) != Path.home()/'empty.db'):
    raise SystemExit('Use tests/check_open.py to prepare the sandbox.')
sys.path.insert(0,str(Path.cwd()))
import test_model
from test_model import call
from test_analysis import wav
import core,server,sight,music_source,audio_mix
t0=time.monotonic()
with tempfile.TemporaryDirectory(prefix='仅合成信号-') as tmp:
 folder=Path(tmp); vid=folder/'test.mp4';ref=folder/'reference.wav';chart=folder/'chart.csv';raw=folder/'input.wav'
 t=np.arange(16000*6)/16000
 tone=.16*np.sin(2*np.pi*(310*t+58*t*t))+.06*np.random.default_rng(3).normal(size=t.shape)
 wav(ref,tone+.14*np.sin(2*np.pi*1500*t))
 wav(raw,np.r_[np.zeros(4000),tone[:-4000]]+.12*np.sin(2*np.pi*910*t))
 sp.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=400x400:duration=6:rate=30','-i',raw,'-c:a','aac','-c:v','libx264',vid],check=True)
 info=call('info')[0]
 assert info['version']=='1.0.0'
 assert call('ready')[0]['ready']
 m=core.probe(vid)
 mix=music_source.confirm(m,{},ref,audio_mix.pcm(vid))
 assert abs(mix['offset']-.25)<.015
 chart.write_text('0,4,tap,0\n.12,4,break,0\n.5,1,hold,.5\n1.4,7,break,0\n','utf8')
 refargs=dict(video=str(vid),chart=str(chart),reference=str(ref),audio_offset=mix['offset'],require_music=True,reference_first=.75)
 local,_=call('chart',**refargs)
 assert abs(local['offset']-1)<.015 and len(local['sync_checks'])>0
 geom=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
 with patch.object(sight,'layout',return_value=geom):
  ret,img=call('test',scene='handcam',start=.8,seconds=2.2,**refargs)
  assert ret['method']=='onnx_only' and not img
  opts=dict(video=str(vid),mode='test',output_dir=str(folder),scene='handcam',review_id=ret['review_id'])
  pre,_=call('render',**opts,preview=True)
  assert pre.get('audio')=='reference_preview'
  job,_=call('render',**opts)
  server.jobs[job['job']][0].wait(timeout=90)
  out,_=call('status',job=job['job'])
  assert out['state']=='done' and out['audio']=='reference_mixed' and out['audio_check']['verified_aac_packets']>80
 dest=Path(out['folder'])
 inf=core.load_json(dest/'inference.json')
 assert len(inf['rows'])==4 and not inf['ocr'] and not inf['visual_review']
 video=dest/'NoteScope.mp4'
 assert video.stat().st_size>1000 and (dest/'review.html').is_file()
 assert not Path(os.environ['NOTESCOPE_LIBRARY']).exists()
 assert core.probe(video)['audio']=='aac'
 pcm=np.frombuffer(core.run(['ffmpeg','-v','error','-i',video,'-vn','-ac','1','-ar','16000','-f','f32le','-']),'<f4')
 sec=np.arange(len(pcm))/16000
 bands=[float(abs(np.dot(pcm,np.exp(-2j*np.pi*f*sec)))/len(pcm)) for f in (910,1500)]
 assert min(bands)>.002,bands
 print(json.dumps(dict(host=info['platform'],four_notes=True,method=ret['method'],audio=out['audio'],offset=mix['offset'],packets=out['audio_check']['verified_aac_packets'],present_both_tones=True,video=True,html=True,no_db=True,seconds=round(time.monotonic()-t0,1))))
