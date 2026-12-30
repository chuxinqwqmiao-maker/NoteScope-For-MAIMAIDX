from core import *
import audio_mix,session_store,appearance
from contextlib import closing, nullcontext
import functools,math,bisect,time,io
from PIL import Image,ImageFont,ImageDraw,ImageColor
path=Path(sys.argv[1])
render_begin=time.monotonic()
task=load_json(path/'job.json')
def guard():
 if task.get('task_id') and session_store.stopped(task):raise InterruptedError()

def controlled(cmd,**kw):
 guard()
 timeout=kw.pop('timeout',90)
 params=[str(v) for v in cmd]
 with sp.Popen(params,stdout=sp.PIPE,stderr=sp.PIPE,**kw) as proc:
  deadline=time.monotonic()+timeout
  try:
   while True:
    guard()
    try:
     output,error=proc.communicate(timeout=.25)
     break
    except sp.TimeoutExpired:
     if time.monotonic()>=deadline:raise
   if proc.returncode:raise sp.CalledProcessError(proc.returncode,params,output,error)
   return output
  finally:
   if proc.poll() is None:
    proc.kill()
    proc.communicate()

if task.get('task_id'):audio_mix.run=controlled
meta=task['meta'];proj=load_json(path/'review.notescope.json')
duration=meta['duration'];offset=proj['offset'];bpm=proj['bpm'];data=summary(proj)
song=[(i,n['t']+offset,n['k'],KINDS.index(n['type'].upper()),n.get('len',0),n.get('part')) for i,n in enumerate(proj['notes'],1)]
from arcade import (group,source_crop,frame as build_frame,panel as build_panel,border,base,light,sky,navy,ink,white,txt,star,note_colors,heavy,face,grades,pink,lemon,ring,grid,gradient,tile)
from arcade import star_pulses,star_flash,star_positions
events=[e for e in proj['events'] if group(e) is not None]
for e in proj['events']:
 i=e.get('noteId')
 if type(i)==int and 1<=i<=len(proj['notes']):
  chart_identity(e,proj['notes'][i-1])
pulses=star_pulses(proj,events)
pulse_times=[z[0] for z in pulses]
marks=[(e['t'],i,group(e),e['direction']) for i,e in enumerate(events)]
key={e['noteId']:group(e) for e in events if e.get('noteId')}
visible=sum(task['start']<=t+h and t<task['start']+task['seconds'] for i,t,k,m,h,part in song)
template=build_frame(proj,visible,len(song))
import gauge_view
score_stamp=gauge_view.overlay(proj)
effects=proj.get('effects',True)
fps=60 if task.get('frame_rate')==60 else 30
star_slots=star_positions(pulses,fps,task['start'])
side_monitor=task.get('side_monitor')
# Optional time-aligned, rectified track for a moving hand camera.
tracked=task.get('tracked_focus') is True
if tracked and side_monitor:raise ValueError('动态手元轨道不能与双机位监视条合用')
# A single high-quality resample is only for the displayed hand camera.
# The original PTS and every model input remain untouched.
detail=None
detail_stats={}
left_view=proj.get('left_view') or {}
left_quad=left_view.get('quad') or proj.get('quad')
if left_quad and not (tracked or side_monitor or proj.get('scene')=='dual'):
 try:
  import closeup
 except ModuleNotFoundError as exc:
  if exc.name not in ('numpy','cv2'):raise
 else:
  if closeup.cv2 is not None:detail=closeup
graphic_size=(1920,1040 if detail else 706)
strip_y=graphic_size[1]-196
proof_height=154
monitor_height=122
@functools.lru_cache(6)
def proof_strip(n):
 # A short judgement can vanish before the player sees it. Keep its source frame
 # in the lower part of a dual-camera view until the next loss.
 im=Image.new('RGB',(476,proof_height),navy)
 d=ImageDraw.Draw(im)
 if not n:
  txt(d,238,53,'判定回放',27,white,'mm')
  txt(d,238,101,'出现掉分后显示判定原帧',20,'#b1f8ff','mm')
  return im
 e=events[n-1];i=e.get('noteId')
 fn=path/'proof'/f'{i}.png' if type(i)==int and i>0 else None
 w=476
 if fn is not None and fn.is_file():
  with Image.open(fn) as file:
   if file.width<=1024 and file.height<=1024:
    sample=file.convert('RGB')
    ratio=min(258/sample.width,(proof_height-8)/sample.height)
    sample=sample.resize((round(sample.width*ratio),round(sample.height*ratio)),Image.Resampling.LANCZOS)
    im.paste(sample,((258-sample.width)//2,(proof_height-sample.height)//2))
    w=218
 col=light[group(e)]
 x=476-w/2
 txt(d,x,31,'判定原帧' if w<476 else '掉分记录',20,'#c4b4ef','mm',w-20)
 txt(d,x,76,'#'+str(i)+'   '+e.get('position',''),25,white,'mm',w-20)
 txt(d,x,119,tm(e.get('evidence_time') or e['t']),21,col,'mm',w-20)
 d.line((0,0,475,0),col,4)
 return im
@functools.lru_cache(12)
def panel(n,active):
 patch=None
 if active and n and proj.get('judge_style')=='source':
  e=events[n-1]
  if e.get('miss_frame') and e.get('show_zoom',True):
   frame=path/'frames'/f"{e.get('miss_source') or e['noteId']}-{e['miss_frame']}.png"
   if frame.is_file():
    with Image.open(frame) as im:
     patch=Image.new('RGB',(249,148),navy)
     patch.paste(im.convert('RGB').resize((190,148),Image.Resampling.LANCZOS),(29,0))
  if e.get('effect') and e.get('show_zoom',True) and type(e.get('noteId'))==int and e.get('effect_frame') in (1,2,3):
   # Preserve the exact rotated evidence, including the stars above the timing line.
   tile_path=path/'frames'/f"{e['noteId']}-{e['effect_frame']}.png"
   if e.get('keyframe') is not None and (path/'frames'/f"{e['noteId']}-key.png").is_file():
    tile_path=path/'frames'/f"{e['noteId']}-key.png"
   if tile_path.is_file():
    with Image.open(tile_path) as im:
     patch=Image.new('RGB',(249,148),navy)
     sample=im.convert('RGB')
     width=round(148*im.width/im.height)
     patch.paste(sample.resize((width,148),Image.Resampling.LANCZOS),((249-width)//2,0))
  if patch is None:patch=source_crop(meta,e,proj)
 return build_panel(template,proj,events,n,task['seconds'],active,patch)
# Fixed-width tiles avoid allocating a duration-sized strip for a long source video.
scale=203;at=538;X0=176;right=1904;wid=right-X0;chunk=2048
# Keep the full look-ahead and a separate footer below all eight lanes and TOUCH.
track_top=43
lane_step=14
touch_top=8*lane_step
track_height=touch_top+18
def lane(j):return 7+lane_step*j
def px(t):return round(scale*t)+at
def bar(d,x,y,X,Y,c):d.rectangle((x,y,X,Y),fill=c)
touches={}
notes=[]
for i,t,k,m,h,part in song:
 if t+h<task['start'] or t>=task['start']+task['seconds']:continue
 x=px(t);tail=px(t+h);y=lane((k or 4)-1)
 z=proj['notes'][i-1].get('zone')
 if m==3 or z:touches.setdefault(tail,[]).append((z or '?',key.get(i)))
 notes.append((x,y,m,tail-x,part,i,z))
zones=[];last=-100
for x,items in sorted(touches.items()):
 items.sort(key=lambda item:item[1] is None)
 z,g=items[0]
 label='/'.join(s for s,_ in items[:2])+('+' if len(items)>2 else '')
 half=int(face(label,14).getlength(label)/2)
 zones.append((x,label if x-half>last+3 else '',g))
 if zones[-1][1]:last=x+half
@functools.lru_cache(4)
def track_tile(index):
 begin=index*chunk
 tr=Image.new('RGB',(chunk,track_height),'#211744');d=ImageDraw.Draw(tr)
 for j in range(8):
  y=lane(j)
  if j%2:bar(d,0,y-6,chunk,y+6,'#302052')
  bar(d,0,y+7,chunk,y+7,'#3a2865')
 if bpm:
  end=math.ceil(max(0,(begin+chunk-at)/scale-offset)*bpm/54)+2
  for j in range(end):
   x=px(chart_time(proj,60/bpm*j))-begin
   if x< -1:continue
   if x>=chunk:break
   bar(d,x,0,x+(j%4==0),track_height-1,'#805899' if j%4==0 else '#503672')
 for a,y,m,h,part,i,z in notes:
  x=a-begin
  if x+h< -12 or x>chunk+12:continue
  color=note_colors[m]
  if m==3 or z:
   if h:bar(d,x,track_height-4,x+h,track_height-2,'#59c4ab')
   continue
  if h:
   d.rounded_rectangle((x-3,y-3,x+h+3,y+3),3,color)
   bar(d,x,y-1,x+h,y,white)
  if m==2 or part in ('滑尾','星头'):star(d,x,y,7,color,5,.56)
  elif m==4:
   d.rounded_rectangle((x-6,y-6,x+6,y+6),3,'#ff7237','#ffea4a',2)
   star(d,x,y,4,white)
  else:d.ellipse((x-5,y-5,x+5,y+5),navy,color,3)
  if i in key:
   x+=h
   c=light[key[i]]
   d.ellipse((x-7,y-7,x+7,y+7),c,white,1)
   bar(d,x-1,y-4,x+1,y,navy);bar(d,x-1,y+2,x+1,y+4,navy)
 bar(d,0,touch_top,chunk,touch_top,'#4d879d')
 for a,label,g in zones:
  x=a-begin
  if not -100<x<chunk+100:continue
  c=light[g] if g is not None else '#8efce5'
  bar(d,x-1,touch_top+1,x+1,touch_top+3,c)
  if label:txt(d,x,touch_top+10,label,13,c,'mm')
 return tr
rail=gradient((1920,196),'#ff66b9','#fd3298')
grid(rail,22,'#ff90c9')
if appearance.enabled():
 appearance.paste(rail,'pattern',(0,0,1920,196),'fill')
d=ImageDraw.Draw(rail)
for x in [114,1010,1840]:
 ring(d,x,0,93,'#ffc0dc',3);ring(d,x,0,104,'#ffd2ee',1)
d.rounded_rectangle((6,4,1913,193),16,navy,white,3)
d.rounded_rectangle((12,10,133,187),11,'#39206c')
d.rounded_rectangle((15,12,131,39),13,pink)
if appearance.enabled():appearance.paste(rail,'circle/title',(14,9,119,34))
heavy(d,73,25,'NOTES',14 if appearance.enabled() else 16,navy if appearance.enabled() else white,bound=76)
for j in range(8):
 y=track_top+lane(j)
 d.rounded_rectangle((140,y-6,170,y+6),6,'#593688' if j%2 else '#804ab2')
 txt(d,154,y,j+1,13,white,'mm')
txt(d,154,track_top+touch_top+10,'区',14,'#a6dec0','mm')
# Draw once on the static rail. A re-export uses the running plugin's manifest.
txt(d,right-6,181,f'NoteScope v{APP_VERSION} · Designed By chuxin',15,'#c9c0e6','rm')
for j,lab in enumerate(KINDS):
 x=18+(j%2)*59;y=101+29*(j//2)
 heavy(d,x,y,lab,12,note_colors[j],'lm',55)
for j,c in enumerate([sky,lemon,pink]):
 ring(d,90+j*11,159,9,c,3)
start_time=task['start'];length=task['seconds']
def timeline(t):return X0+round(wid*(t-start_time)/length)
bar(d,X0,22,right,26,'#6e5b9e')
if appearance.enabled():
 appearance.paste(rail,'progress_big',(X0,20,right-X0,8),'fill')
ts=[t for t,i,g,dr in marks]
def video(t):
 n=bisect.bisect_right(ts,t+.5/fps-1e-8)
 im=rail.copy();d=ImageDraw.Draw(im)
 a=round(t*scale);left=a+X0;end=a+right
 for j in range(left//chunk,(end-1)//chunk+1):
  x0=max(left,j*chunk);x1=min(end,(j+1)*chunk)
  im.paste(track_tile(j).crop((x0-j*chunk,0,x1-j*chunk,track_height)),(x0-a,track_top))
 bottom=track_top+track_height
 bar(d,at-1,track_top,at+1,bottom-1,'#ffee46')
 if effects:
  for when,idx,k,g in pulses[bisect.bisect_left(pulse_times,t-.29):bisect.bisect_right(pulse_times,t+.5/fps-1e-8)]:
   dx,crowded=star_slots[idx]
   star_flash(d,at+dx,track_top+lane(k-1),max(0.,t-when),g,crowded)
 d.polygon([(at-8,40),(at+8,40),(at,50)],'#ffee46')
 d.polygon([(at-8,bottom+3),(at+8,bottom+3),(at,bottom-7)],'#ffee46')
 x=timeline(t);bar(d,X0,22,x,26,sky)
 for when,idx,g,dr in marks:
  if not start_time<=when<start_time+length:continue
  m=timeline(when)
  bar(d,m-3,14,m+3,34,light[g])
 d.ellipse((x-7,17,x+7,31),white,sky,2)
 txt(d,73,65,tm(t),22,white,'mm',120)
 return im,n
def report(stage,percent,**metrics):
 print(json.dumps(dict(stage=stage,percent=percent,**metrics,render_elapsed_seconds=round(time.monotonic()-render_begin,3))),flush=True)
def graphic_parts(t):
 img,n=video(t)
 active=bool(effects and n and -1/60<=t-ts[n-1]<1.15)
 right=panel(n,active)
 if score_stamp:right=score_stamp(right,t)
 return img,n,right

def graphic(t,close=None):
 canvas=Image.new('RGB',graphic_size,base)
 if close is not None:canvas.paste(close,(1076,0))
 img,n,right=graphic_parts(t)
 canvas.paste(right.transpose(Image.Transpose.ROTATE_90),(0,0))
 canvas.paste(img,(0,strip_y))
 canvas.paste(border(t,events,n,effects),(896,0))
 if side_monitor:canvas.paste(proof_strip(n),(928,0))
 return canvas

def pipe_frame():
 # Reuse one packed RGB frame. All visible regions are overwritten before
 # each synchronous write. No queue, extra encoders, or change of pixel format.
 if not detail:
  return lambda t,tile:graphic(t,tile).tobytes()
 import numpy as np
 packed=np.empty((graphic_size[1],graphic_size[0],3),dtype=np.uint8)
 packed[:]=Image.new('RGB',(1,1),base).getpixel((0,0))
 data=memoryview(packed).cast('B')
 previous=None
 def build(t,tile):
  nonlocal previous
  img,n,right=graphic_parts(t)
  if right is not previous:
   packed[:510,:864]=np.asarray(right.transpose(Image.Transpose.ROTATE_90))
   previous=right
  packed[:844,1076:]=tile
  packed[strip_y:]=np.asarray(img)
  packed[:16,896:912]=np.asarray(border(t,events,n,effects))
  return data
 return build

def graph():
 cap=proj.get('capture')
 focus=focus_filter(meta,cap or proj['ring'],left_quad,844)
 side=crop(meta,proj['cabinet'])
 def fit(w,h):
  return f'scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:0x241654,setsar=1'
 raw=f"[0:v:0]setpts=PTS-STARTPTS,fps={fps},"
 if side_monitor:
  monitor=crop(meta,side_monitor)
  h=844-proof_height-monitor_height
  raw+=(f"split=3[raw][side][score];[raw]{focus}[left];[side]{side},{fit(476,h)}[camera];"
        f"[score]{monitor},{fit(476,monitor_height)}[meter];[1:v]split=4[a][b][c][patch];"
        f"[patch]crop=476:{proof_height}:928:0,setsar=1[proof];"
        "[meter][camera][proof]vstack=inputs=3:shortest=1[right];")
 elif detail:
  # The right panel, border and timeline share one raw pipe with the left tile.
  raw+=(f"{side},{fit(476,844)}[right];[1:v]split=4[a][b][c][z];"
        "[z]crop=844:844:1076:0,setsar=1[left];")
 elif tracked:
  raw+=(f"{side},{fit(476,844)}[right];"
        f"[2:v:0]setpts=PTS-STARTPTS,fps={fps},setsar=1[left];[1:v]split=3[a][b][c];")
 else:
  raw+=(f"split=2[raw][side];[raw]{focus}[left];"
        f"[side]{side},{fit(476,844)}[right];[1:v]split=3[a][b][c];")
 return (raw+
         f"[a]crop=864:510:0:0,transpose=clock[panel];[b]crop=1920:196:0:{strip_y}[rail];"
         "[c]crop=16:16:896:0,scale=1394:884:flags=neighbor,pad=1920:1080:0:0:0xfd54ae,setsar=1,"
         "drawbox=x=20:y=16:w=852:h=852:c=0x241654:t=4,drawbox=x=22:y=18:w=848:h=848:c=white:t=2,"
         "drawbox=x=890:y=16:w=484:h=852:c=0x241654:t=4,drawbox=x=892:y=18:w=480:h=848:c=white:t=2[base];"
         "[base][left]overlay=24:20:shortest=1[one];[one][right]overlay=894:20:shortest=1[pair];"
         "[pair][panel]overlay=1394:12:shortest=1[three];[three][rail]overlay=0:884:shortest=1[out]")
def compose():
 guard()
 start=task['start'];dur=task['seconds'];preview=task['preview']
 base=['ffmpeg','-filter_complex_threads','3','-v','error','-nostdin','-ss',str(start),'-protocol_whitelist','file','-i',meta['video']]
 track=[]
 if tracked:
  focus=path/'tracked-focus.mp4'
  inf=probe(focus)
  if (inf['width'],inf['height'])!=(844,844) or abs(inf['duration']-duration)>.08 or inf['fps']!=f'{fps}/1':
   raise ValueError('动态手元轨道需要与原片等长、与渲染帧率一致且分辨率为 844 × 844')
  track=['-ss',str(start),'-protocol_whitelist','file','-i',str(focus)]
 filt=['-filter_complex',graph(),'-map','[out]']
 tiles=closing(detail.stream(task,left_quad,fps,detail_stats,guard,left_view,as_array=not preview,run=controlled)) if detail else nullcontext()
 if preview:
  with tiles as stream:
   graphic(start,next(stream) if stream is not None else None).save(path/'layout.png')
  controlled(base+['-i',str(path/'layout.png')]+track+filt+['-frames:v','1',str(path/'preview.png')])
  (path/'layout.png').unlink()
  if task.get('mix'):
   lo,hi=audio_mix.overlap(task['mix'],start,dur)
   at=lo+max(0,(hi-lo-10)*.25)
   audio_mix.check_music(task['mix'],start,dur)
   audio_mix.export(meta,task['mix'],path/'mix-preview.mp4',True,at,hi)
  report('preview',100);return
 out=path/'encoding.mp4'
 ac=['-c:a','copy'] if meta['audio']=='aac' and start==0 and dur==duration else ['-c:a','aac','-b:a','192k']
 aud=['-map','0:a:0?',*ac]
 extra=[]
 if task.get('reuse_mix'):
  extra=['-protocol_whitelist','file','-i',task['reuse_mix']]
  aud=['-map','3:a:0' if tracked else '2:a:0','-c:a','copy']
 if task.get('mix'):
  report('mix',0)
  audio_check=audio_mix.check_music(task['mix'],start,dur)
  audio_mix.audio_file(meta,task['mix'],start,dur,path/'mixed.m4a')
  extra=audio_mix.media(path/'mixed.m4a')
  aud=['-map','3:a:0' if tracked else '2:a:0','-c:a','copy']
 cmd=base+['-f','rawvideo','-pix_fmt','rgb24','-s',f'1920x{graphic_size[1]}','-r',str(fps),'-i','-']+track+extra+filt+aud+['-t',str(dur),'-c:v','libx264','-crf','17','-maxrate','22M','-bufsize','36M','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
 frames=max(1,round(dur*fps))
 pack=pipe_frame()
 with tiles as stream,sp.Popen(cmd,stdin=sp.PIPE) as proc:
  try:
   for f in range(frames):
    guard()
    if f%60==0:report('render',round(f*96/frames))
    tile=next(stream) if stream is not None else None
    proc.stdin.write(pack(start+f/fps,tile))
   if stream is not None and next(stream,None) is not None:raise ValueError('近景帧数与导出范围不一致。')
   proc.stdin.close()
   while proc.poll() is None:
    guard()
    try:proc.wait(timeout=.25)
    except sp.TimeoutExpired:pass
   if proc.returncode:raise RuntimeError('FFmpeg 导出失败')
  except BaseException:
   if proc.poll() is None:proc.kill()
   proc.wait()
   raise
 guard()
 if task.get('mix'):
  audio_check['verified_aac_packets']=audio_mix.confirm_mux(path/'mixed.m4a',out)
  (path/'audio-check.json').write_text(json.dumps(audio_check,ensure_ascii=False,indent=2),'utf8')
  (path/'mixed.m4a').unlink(missing_ok=True)
 if task.get('reuse_mix'):
  packets=audio_mix.confirm_mux(Path(task['reuse_mix']),out)
  (path/'audio-check.json').write_text(json.dumps(dict(reused=True,verified_aac_packets=packets)),'utf8')
 if detail:
  if detail_stats['frames']!=frames:raise ValueError('近景缺帧。')
  (path/'closeup.json').write_text(json.dumps(detail_stats,indent=2),'utf8')
 report('verify',98)
 test=probe(out)
 if abs(test['duration']-dur)>.16 or ((meta['audio'] or task.get('mix')) and not test['audio']) or (test['width'],test['height'])!=(1920,1080):raise ValueError('时长、音轨或分辨率检查失败')
 guard()
 extra=None
 if (proj.get('model_review') or {}).get('mode')=='test':
  import r61_review
  extra=r61_review.assist(meta['video'],path,proj,guard)
  if extra:proj['r61_word']=extra
 guard()
 shutil.move(str(out),str(path/'NoteScope.mp4'))
 import recap
 recap.write_page(path,proj,start,dur,visible,fps)
 if proj.get('model_review',{}).get('mode')=='test':
  guard()
  try:viewer=recap.write_test_viewer(path,proj['title'])
  except OSError as error:viewer=dict(warning='观看副本生成失败，仍可使用 review.html 和 NoteScope.mp4。'+type(error).__name__)
  if extra:viewer['r61']=r61_review.brief(extra)
  (path/'viewer.json').write_text(json.dumps(viewer,ensure_ascii=False),'utf8')
 report('done',100,render_frames=frames,video_seconds=round(dur,4))
try:
 compose()
 guard()
 session_store.complete_render(task,path,proj.get('score_review'))
except InterruptedError:
 report('paused',0)
 sys.exit(75)
except Exception as exc:
 if task.get('task_id') and not task.get('preview'):
  session_store.fail_export(task['host'],task['task_id'],task['task_run_id'],exc)
 raise
