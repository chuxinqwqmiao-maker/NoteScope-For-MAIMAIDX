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
sys.path.insert(0,str(root/'tests'/'shared'))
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
 assert info['version']=='1.0.3.6' and info['test_chart_checks'] and info['test_argument_retry']
 assert info['r61']==dict(version='R6.1',scope='word_suggestions',state='enabled',networks=2)
 assert info['local_export_wait'] and info['sync_binding']
 assert call('ready')[0]['ready']
 m=core.probe(vid)
 mix=music_source.confirm(m,{},ref,audio_mix.pcm(vid))
 assert abs(mix['offset']-.25)<.015
 chart.write_text('0,4,tap,0\n.12,4,break,0\n.5,1,hold,.5\n1.4,7,break,0\n','utf8')
 refargs=dict(video=str(vid),chart=str(chart),reference=str(ref),audio_offset=mix['offset'],require_music=True,reference_first=.75)
 local,_=call('chart',**refargs)
 assert abs(local['offset']-1)<.015 and len(local['sync_checks'])>0
 geom=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
 # The synthetic pattern has no cabinet. Supply only the known geometry and screening.
 # Keep real decoding, chart parsing, time binding, ONNX, mixing, export and delivery.
 with patch.object(sight,'layout',return_value=geom),patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}):
  ready,_=call('ready',video=str(vid))
  synced,_=call('chart',test_id=ready['test_id'],scene='handcam',video=str(vid),chart=str(chart),
                offset=local['offset'],start=0.,seconds=6.,scope='full',chart_type='dx')
  assert set(synced['test_args'])=={'video','sync_id'}
  ret,img=call('test',**synced['test_args'],reference=str(ref),audio_offset=mix['offset'],require_music=True)
  assert ret['method']=='onnx_only' and not img
  if ret['state']=='pending_review':
   page,pic=call('pending',**ret['pending_args'])
   assert page['state']=='pending_review' and pic
   ret,_=call('pending',review_id=ret['review_id'],action='finish')
   assert ret['ai_review']['state']=='skipped'
  assert ret['render_args']['review_id']==ret['review_id']
  opts=dict(ret['render_args'],output_dir=str(folder),chart_type='dx',note_total=4,scope='full')
  pre,_=call('render',**opts,preview=True)
  assert pre.get('audio')=='reference_preview'
  job,_=call('render',**opts)
  out,_=call('status',job=job['job'],wait_seconds=90)
  assert out['state']=='done' and out['audio']=='reference_mixed' and out['audio_check']['verified_aac_packets']>80
 dest=Path(out['folder'])
 inf=core.load_json(dest/'inference.json')
 assert len(inf['rows'])==4 and not inf['ocr'] and not inf['visual_review']
 video=dest/'NoteScope.mp4'
 assert video.stat().st_size>1000 and (dest/'review.html').is_file()
 import zipfile
 viewer=out['viewer']
 assert not out['clip'], 'expected full handcam review'
 extra=out.get('r61')
 assert extra and extra['state']=='complete' and extra['examined']>0 and extra['changes_applied']==0,extra
 assert extra==viewer['r61'] and extra['pending_original']==len(inf['uncertain'])
 assert out['model_review']['uncertain']==inf['uncertain'][:16]
 if len(inf['uncertain'])>16:assert out['model_review']['uncertain_count']==len(inf['uncertain'])
 if inf['ai_review']['initial']*100>inf['total']*8:
  assert inf['ai_review']['reason']=='pending_rate_exceeded' and inf['ai_review']['pages']==0
  assert '8%' in out['notice']
 assert 'r61' not in inf and 'r61_word' not in core.load_json(dest/'review.notescope.json')
 assert 'R6.1 待核建议' in Path(viewer['html']).read_text('utf8')
 if info['platform']=='DSH':
  assert out['next_action']=='present'
  paths=[part['path'] for part in out['present_args']['files']]
  assert len(paths)==len(set(paths)) and set(paths)=={viewer[k] for k in ('video','html','zip','summary') if k in viewer}
 else:
  assert out['next_action']=='reply' and 'present_args' not in out
 with zipfile.ZipFile(viewer['zip']) as z:
  assert not z.testzip() and len(z.namelist())==2
  for k in ['html','video']:
   item=Path(viewer[k])
   assert item.is_file() and item.resolve().is_relative_to(dest.resolve())
   assert z.read(item.relative_to(dest).as_posix())==item.read_bytes()
  assert Path(viewer['video']).read_bytes()==video.read_bytes()
 if 'summary' in viewer:
  from PIL import Image
  with Image.open(viewer['summary']) as image:
   assert image.format=='PNG' and image.width==1680
   image.verify()
 else:
  assert 'summary_warning' in viewer
 assert not Path(os.environ['NOTESCOPE_LIBRARY']).exists()
 assert core.probe(video)['audio']=='aac'
 pcm=np.frombuffer(core.run(['ffmpeg','-v','error','-i',video,'-vn','-ac','1','-ar','16000','-f','f32le','-']),'<f4')
 sec=np.arange(len(pcm))/16000
 bands=[float(abs(np.dot(pcm,np.exp(-2j*np.pi*f*sec)))/len(pcm)) for f in (910,1500)]
 assert min(bands)>.002,bands
 print(json.dumps(dict(host=info['platform'],four_notes=True,r61_words=extra['examined'],unchanged=True,sync_binding=True,method=ret['method'],audio=out['audio'],offset=mix['offset'],packets=out['audio_check']['verified_aac_packets'],present_both_tones=True,video=True,html=True,no_db=True,seconds=round(time.monotonic()-t0,1))))
