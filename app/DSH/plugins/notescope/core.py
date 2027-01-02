"""NoteScope offline project handling. All times in seconds from the start of the source."""
import csv, json, subprocess as sp, sys, os, re, math, shutil
from pathlib import Path
HOME=Path(__file__).resolve().parent
# DSH keeps package.json beside the installed modules and under dsh/ in source.
APP_MANIFEST=HOME/'package.json'
if not APP_MANIFEST.is_file():APP_MANIFEST=HOME.parents[1]/'dsh'/'package.json'
_manifest=json.loads(APP_MANIFEST.read_text('utf-8-sig'))
APP_VERSION=_manifest.get('notescopeVersion',_manifest['version'])
CALIBRATION_SCHEMA='NoteScope/Calibration-1'
KINDS=['TAP','HOLD','SLIDE','TOUCH','BREAK']
WEIGHTS=[1,2,3,1,5]
def run(cmd,**kw):
 return sp.run([str(x) for x in cmd],check=True,stdout=sp.PIPE,stderr=sp.PIPE,timeout=kw.pop('timeout',90),**kw).stdout
def checkfile(s,types):
 if not s or str(s).startswith(('\\\\','//')):raise ValueError('需要本地文件路径')
 path=Path(s).resolve(strict=True)
 if path.suffix.lower() not in types.split() or not path.is_file():raise ValueError('文件格式错误')
 return path
def probe(video):
 p=checkfile(video,'.mp4 .m4v .mov .webm .mkv .avi')
 a=json.loads(run(['ffprobe','-v','error','-protocol_whitelist','file','-show_streams','-show_format','-of','json',p]))
 s=next((x for x in a['streams'] if x['codec_type']=='video' and not x.get('disposition',{}).get('attached_pic')),None)
 if not s:raise ValueError('NS_VIDEO_INVALID · 未找到可解码视频流')
 w,h=s['width'],s['height']
 if any(int(x.get('rotation',0))%180 for x in s.get('side_data_list',[])):w,h=h,w
 dur=float(s.get('duration') or a['format']['duration'])
 if not 0<dur<=36000:raise ValueError('时长无效')
 return dict(video=str(p),width=w,height=h,duration=dur,fps=s.get('avg_frame_rate'),audio=next((x['codec_name'] for x in a['streams'] if x['codec_type']=='audio'),None))
def box(r):
 if len(r)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in r):raise ValueError('选框应为 [x,y,w,h]，按宽高归一化')
 x,y,w,h=r
 if min(x,y)<0 or min(w,h)<.001 or max(x+w,y+h)>1.00001:raise ValueError('选框越界')
 return tuple(r)
def crop(meta,rect):
 x,y,w,h=box(rect);W,H=meta['width'],meta['height']
 return 'crop='+':'.join(str(2*int(i/2)) for i in (max(w*W,2),max(h*H,2),x*W,y*H))
def focus_filter(meta,rect,quad,side):
 # Use the same projection in evidence extraction and the rendered close-up.
 # A tilted ellipse needs shear as well as non-uniform scaling.
 if quad:
  coords=':'.join(str(round(x*meta[['width','height'][i%2]],4)) for i,x in enumerate(quad))
  focus='perspective='+coords+':sense=source'
 else:focus=crop(meta,rect)
 return focus+f',scale={side}:{side}:flags=lanczos,setsar=1'
def frame(meta,t,rect=None,width=600):
 f=([crop(meta,rect)] if rect else [])+[f'scale={int(width)}:-2,format=yuvj420p']
 return run(['ffmpeg','-v','error','-ss',str(max(0,min(t,meta['duration']-.08))),'-protocol_whitelist','file','-i',meta['video'],'-vf',','.join(f),'-frames:v','1','-vcodec','mjpeg','-q:v','2','-f','image2pipe','-'])
def load_json(p):
 path=checkfile(p,'.json')
 if path.stat().st_size>20000000:raise ValueError('工程过大')
 return json.loads(path.read_text('utf-8-sig'))
def parse_position(key,zone=None):
 token=str(key).strip().upper() if key is not None else ''
 if re.fullmatch(r'(?:[ABDE][1-8]|C[12]?)区?',token):
  raw=token.rstrip('区')
  if zone and str(zone).upper().rstrip('区')!=raw:raise ValueError('区域标注冲突')
  zone=raw;token=''
 z=str(zone or '').upper().strip().rstrip('区')
 if z:
  if not re.fullmatch(r'[ABDE][1-8]|C[12]?',z):raise ValueError('无效的触摸区 '+z)
  k=0 if z.startswith('C') else int(z[-1])
  if token and int(token)!=k:raise ValueError('区域与编号不匹配')
  return k,z
 k=int(token) if token else None
 if k is not None and not 0<=k<=8:raise ValueError('键位无效')
 return k,'C' if k==0 else None
def location(k,z,nt):
 if z:return z+'区'
 if nt=='TOUCH':return '区域待核'
 return str(k)+'键' if k is not None else '待核'
def slide_info(path,start=None,branch=1):
 # Retain routing across .simai -> project -> save/resume and raw JSON paths.
 route=str(path.get('route',''))
 if len(route)>256 or not re.fullmatch(r'[-1-8<>^vszpqVwW]*',route):raise ValueError('滑尾路线格式错误')
 shape=path.get('shape') or ('wifi' if re.search(r'[wW][1-8]$',route) else 'normal' if route else 'unknown')
 if shape not in ('wifi','normal','unknown'):raise ValueError('滑尾形状无效')
 if route and shape!='unknown' and (shape=='wifi')!=bool(re.search(r'[wW][1-8]$',route)):raise ValueError('滑尾形状与谱面路线冲突')
 start=path.get('start',start)
 if start is not None and not 1<=int(start)<=8:raise ValueError('滑星起点无效')
 info=dict(shape=shape,start=int(start) if start is not None else None,route=route,branch=int(path.get('branch',branch)))
 head=path.get('head_id')
 if head is not None:
  if type(head)!=int or not 1<=head<=30000:raise ValueError('滑星起点序号无效')
  info['head_id']=head
 return info

def flatten(notes):
 a=[];pairs=[]
 for n in notes:
  t=float(n['t']);typ=str(n['type']).upper()
  if typ not in KINDS:raise ValueError('Note 类型错误')
  tail=n.get('paths') or []
  if not n.get('noHead'):
   k,z=parse_position(n.get('k'),n.get('zone') or n.get('area'))
   if k is None and typ!='TOUCH':raise ValueError('缺少键位')
   a.append(dict(t=t,k=k,zone=z,type='break' if n.get('br') else 'tap' if tail else typ.lower(),len=float(n.get('len',0)) if not tail else 0,part=n.get('part','') or ('星头' if tail else '')))
   if not tail and n.get('slide') and (typ=='SLIDE' or typ=='BREAK' and n.get('part')=='滑尾'):
    a[-1]['slide']=slide_info(n['slide'])
  head=None if n.get("noHead") else a[-1]
  for ix,p in enumerate(tail,1):
   a.append(dict(t=t+float(p['dt']),k=int(p['key']),zone=None,type='break' if p.get('br') else 'slide',
               len=0,part='滑尾',slide=slide_info(p,n.get('k'),ix)))
   if head is not None:pairs.append((a[-1],head))
 a.sort(key=lambda n:n['t'])
 if pairs:
  ids={id(note):k for k,note in enumerate(a,1)}
  for note,head in pairs:note['slide']['head_id']=ids[id(head)]
 if len(a)>30000 or any((n['k'] is not None and not 0<=n['k']<=8) or not -10000<n['t']<36000 or not 0<=n['len']<10000 for n in a):raise ValueError('谱面时间或键位无效')
 return a
def source_stamp(meta):
 # Compare a few media samples without storing a local path in the project.
 import hashlib
 path=Path(meta['video'])
 size=path.stat().st_size
 digest=hashlib.sha256(str(size).encode())
 with path.open('rb') as stream:
  for i in range(5):
   stream.seek(max(0,size-65536)*i//4)
   digest.update(stream.read(65536))
 return digest.hexdigest()

# Mode index is a two-bit mask: horizontal (1), vertical (2).
MIRROR_MODES=('none','left-right','up-down','both')

def mirror_mask(mode):
 if mode not in MIRROR_MODES:raise ValueError('镜像仅支持 none、left-right、up-down、both')
 return MIRROR_MODES.index(mode)

def mirror_key(k,mirror,zone=''):
 """Outer keys and A/B lie between the D/E spokes. The center stays fixed."""
 mask=mirror_mask(mirror)
 if not k or not mask:return k
 if mask==3:return (k+3)%8+1
 # D1/E1 is at twelve o'clock, key 1 is 22.5 degrees clockwise.
 origin=8 if mask==1 else 4
 if (zone or '').startswith(('D','E')):origin+=1
 return (origin-k)%8+1

def mirror_quad(quad,mode):
 """Reorder TL, TR, BL, BR in source coordinates. Never mutate a cached fit."""
 mask=mirror_mask(mode)
 return [quad[2*(i^mask)+axis] for i in range(4) for axis in (0,1)]

def reflect_chart(p,mirror):
 """Set the absolute playfield orientation, including a previously mirrored project."""
 if mirror is None:return
 current=p.get('mirror','none')
 if current not in MIRROR_MODES:raise ValueError('原工程镜像类型未知，请核实原谱面')
 mask=mirror_mask(current)^mirror_mask(mirror)
 if not mask:return
 if p.get('events') or p.get('model_review') or p.get('score_review'):
  raise ValueError('请用未判定的原谱面调整镜像。')
 change=MIRROR_MODES[mask]
 route={str(k):str(mirror_key(k,change)) for k in range(1,9)}
 # Loops reverse handedness on one reflection. Simai < and > are relative
 # to the start's upper/lower half, which itself swaps on vertical flips.
 if mask in (1,2):route.update(p='q',q='p',s='z',z='s')
 if mask&1:route.update({'<':'>','>':'<'})
 table=str.maketrans(route)
 for n in p['notes']:
  zone=n.get('zone') or ''
  if n.get('k'):
   n['k']=mirror_key(n['k'],change,zone)
   if zone.startswith(('A','B','D','E')):n['zone']=zone[0]+str(n['k'])
  slide=n.get('slide')
  if slide:
   if slide.get('start'):slide['start']=mirror_key(slide['start'],change)
   if slide.get('route'):slide['route']=slide['route'].translate(table)
 p['mirror']=mirror

def project(meta,chart=None,level=None,offset=None,title=None,difficulty=None,bpm=None,anchors=None,mirror=None):
 warn=0
 online=None
 p=dict(schema='NoteScope/1',events=[],notes=[],hideScore=True,layout='split',zoom=4)
 stamp=source_stamp(meta)
 if chart:
  import chart_source
  level,rank=chart_source.local_slot(level,difficulty)
  if rank:difficulty=rank
 if chart and str(chart).lower().endswith('.json'):
  p=load_json(chart)
  if p.get('schema')!='NoteScope/1':raise ValueError('请使用 NoteScope/1 工程')
  stored=chart_source.submission_slot(dict(level=level,difficulty=difficulty),p)
  if not (difficulty or p.get('difficulty')) and stored in range(2,7):
   difficulty=chart_source.music.LEVELS[stored-2]
  if p.get('source_stamp')!=stamp or abs(p.get('duration',0)-meta['duration'])>.5 or offset is not None or anchors:
   if offset is None and not anchors:raise ValueError('NS_TIMING_UNCERTAIN · 非同一时间轴，需提供校准后的片段首音偏移或两个锚点')
   # Saved notes already carry the old time warp. Undo it on both
   # endpoints before applying a new offset or a new piecewise map.
   old=p.get('timing',{}).get('anchors')
   if old:
    inverse={'timing':{'anchors':[[v,t] for t,v in old]}}
    if len(old)<2 or any(not(a<c and b<d) for (a,b),(c,d) in zip(old,old[1:])):
     raise ValueError('NS_TIMING_UNCERTAIN · 旧工程锚点无效，请使用原谱面。')
    for n in p['notes']:
     t=p['offset']+n['t']
     raw=chart_time(inverse,t)
     n.update(t=raw,len=chart_time(inverse,t+n.get('len',0))-raw)
   p['events']=[]
   for key in ('rank','combo','max_combo','achievement','score_trace','score_review','model_review','statistics','mix','quad','ring','capture','cabinet'):p.pop(key,None)
 elif chart:
  path=checkfile(chart,'.txt .csv .maidata .simai')
  if path.stat().st_size>4000000:raise ValueError('谱面过大')
  text=path.read_text('utf-8-sig')
  if path.suffix.lower()=='.csv':
   entries=[]
   sheet=text.strip().startswith('序号,')
   for row in csv.reader(text.splitlines()):
    if not row:continue
    if sheet:row=row[1:]
    if row[0].strip().lower() in ('距首音秒','视频参考秒','time','t','秒'):continue
    t=float(row[0]);k,z=parse_position(row[1],row[4] if not sheet and len(row)>4 and row[4].strip()[:1].upper() in list('ABCDE') else None)
    typ=row[2].upper() if len(row)>2 else 'TAP'
    extra=row[3] if len(row)>3 else ''
    entries.append(dict(t=t,k=k,zone=z,kind=typ,part=extra if sheet else '',end=t+(0 if sheet else float(extra or 0))))
   if not entries:raise ValueError('CSV 中没有 Note')
   q=dict(items=sorted(entries,key=lambda n:n['t']),warn=0)
  else:
   node=shutil.which('node.exe' if os.name=='nt' else 'node')
   if not node:raise ValueError('读取 Simai TXT 需要 Node.js，亦可使用 CSV 或已有工程')
   try:
    q=json.loads(run([str(Path(node).resolve()),HOME/'chart-reader.cjs'],input=json.dumps(dict(csv=False,text=text,level=level,ranked=bool(rank))).encode(),timeout=20))
   except sp.CalledProcessError as err:
    log=(err.stderr or b'').decode('utf8','replace')
    if 'Error: Select level:' in log:
     levels=sorted(set(re.findall(r'&inote_(\d+)\s*=',text,re.I)))
     raise ValueError('NS_CHART_LEVEL · 此文件的 inote 编号为 '+', '.join(levels[:12])+'，请核实难度。') from None
    raise ValueError('NS_CHART_PARSE · 本地谱面读取失败。请核对 Simai 文件及 Node.js 环境，停止重复读取。') from None
   except sp.TimeoutExpired:
    raise ValueError('NS_CHART_TIMEOUT · 本地谱面读取超时，请核对文件。') from None
   if not q.get('items'):raise ValueError('NS_CHART_EMPTY · 此谱面没有可计分的音符')
  warn=q['warn'];ns=q['items'];first=ns[0]['t']
  # Display-only movement starts, in unwarped chart seconds (relative
  # to the first note). Keep these out of scoring and model input rows.
  starts={str(i):n['slide']['launch']-first for i,n in enumerate(ns,1)
          if 'launch' in (n.get('slide') or {})}
  if starts:p['slide_timing']=starts
  p['notes']=[dict(t=n['t']-first,k=n['k'],zone=n.get('zone'),type=n['kind'].lower(),len=n['end']-n['t'],part=n['part'],slide=n.get('slide')) for n in ns]
  if path.suffix.lower()!='.csv':
   if q.get('slot') is not None:
    actual=q['slot']
    if q.get('generic') and actual==1:
     p['generic_inote']=True
    elif (level is not None and actual!=level) or (actual==1 and rank):
     raise ValueError('NS_CHART_MISMATCH · 实读谱面编号与所选难度不符')
    p['inote']=level=actual
    if not difficulty and 2<=level<=6:difficulty=chart_source.music.LEVELS[level-2]
   if not warn and text.startswith('&notescope='):online=path
   tag=re.search(r'(?im)^\s*&lv_'+re.escape(str(level))+r'\s*=\s*(\d{1,2}(?:[.]\d|\+)?)\s*$',text)
   if tag:p['chart_level']=tag[1]
  m=re.search(r'&title\s*=\s*([^\r\n&]+)',text,re.I);p['title']=m[1].strip() if m else path.stem
 p['source_stamp']=stamp
 p['notes']=flatten(p['notes'])
 reflect_chart(p,mirror)
 p.update({k:meta[k] for k in ('duration','width','height')})
 for k,v in dict(title=title,difficulty=difficulty,bpm=bpm,offset=offset).items():
  if v is not None:p[k]=v
 p.setdefault('offset',0);p.setdefault('title','舞萌 DX');p.setdefault('difficulty','');p.setdefault('bpm',0)
 if online:
  from chart_source import attach_chart_info
  attach_chart_info(meta,online,p,level)
 if not 0<=p['bpm']<2000 or not -10000<p['offset']<36000:raise ValueError('BPM 或首音不合法')
 if anchors:
  import numpy as np
  x,y=zip(*anchors)
  if len(x)<2 or not all(np.isfinite(q) and q>0 for q in [*np.diff(x),*np.diff(y)]):raise ValueError('请给出递增的 [谱面秒,视频秒] 锚点')
  rates=np.diff(y)/np.diff(x)
  if not np.isfinite([*x,*y]).all() or min(rates)<.9 or max(rates)>1.1:
   raise ValueError('NS_TIMING_UNCERTAIN · 锚点速度不一致，请检查谱面版本、首尾节拍和时间单位。')
  def correct(t):
   if t<x[0]:return float(y[0]+rates[0]*(t-x[0]))
   if t>x[-1]:return float(y[-1]+rates[-1]*(t-x[-1]))
   return float(np.interp(t,x,y))
  if offset is not None and abs(offset-correct(0))>.05:
   raise ValueError('NS_TIMING_UNCERTAIN · 首音偏移和校时锚点不一致。')
  p['offset']=correct(0)
  for n in p['notes']:
   t=n['t'];n.update(t=correct(t)-p['offset'],len=correct(t+n['len'])-correct(t))
  p['timing']=dict(method='anchors',anchors=anchors,rates=[round(float(r),8) for r in rates])
 elif offset is not None or 'timing' not in p:
  p['timing']=dict(method='offset',offset=p['offset'])
 return p,warn

def chart_time(p,t):
 anchors=p.get('timing',{}).get('anchors')
 if not anchors:return p['offset']+t
 import bisect
 k=max(0,min(len(anchors)-2,bisect.bisect_right([z[0] for z in anchors],t)-1))
 a,b=anchors[k];c,d=anchors[k+1]
 return b+(t-a)*(d-b)/(c-a)

def judgement_time(p,n):
 return p['offset']+n['t']+n['len']

# Scoreboard inputs and locally derived chains have independent provenance.
# A sparse list of losses cannot prove a clear badge.
RESULT_FIELDS=('achievement','rank','combo','max_combo')
def clear_badge(value):
 if not isinstance(value,str):return None
 code=re.sub(r'[\s_-]+','',value.upper().replace('＋','+')).replace('PLUS','+')
 return {'FC':'FC','FC+':'FC+','AP':'AP','AP+':'AP+','FULLCOMBO':'FC','FULLCOMBO+':'FC+',
         'ALLPERFECT':'AP','ALLPERFECT+':'AP+'}.get(code)

def clip_baseline(p):
 # The gauge is cumulative. For a clip with two verified readings, give
 # credit for the visible notes only, preserving the observed earlier loss.
 if not p.get('clip') or p.get('model_review',{}).get('mode')=='test':return None
 r=p.get('score_review') or {}
 if r.get('source')!='top' or r.get('whole_chart') is not False:return None
 a,b,total=(r.get(k) for k in ('start_reading','maximum_window_gain','baseline'))
 if not all(type(v) in (int,float) and 0<=v<=101 for v in (a,b,total)):return None
 return total if abs(total-a-b)<.00001 else None

def chart_identity(event,note):
 """Name a star from the chart. A head is an ordinary TAP or BREAK."""
 event.pop('slide_route',None)
 if note.get('part')=='星头':
  event['star_head']=True
  for key in ('slide_shape','slide_text'):event.pop(key,None)
  return
 event.pop('star_head',None)
 if note.get('type')!='slide' and note.get('part')!='滑尾':return
 path=note.get('slide') or {}
 event.setdefault('slide_shape',path.get('shape','unknown'))
 first,route=path.get('start'),path.get('route')
 if (type(first)==int and 1<=first<=8 and isinstance(route,str) and 2<=len(route)<=256
     and re.fullmatch(r'(?:[-pvqsz<>^wW][1-8]|pp[1-8]|qq[1-8]|V[1-8]{2})+',route)
     and note.get('k')==int(route[-1])):
  event['slide_route']=str(first)+route


def _miss_free_bounds(order,notes):
 """Pending notes with unknown timing can fall on either side of a late MISS."""
 from bisect import bisect_right
 resets=sorted((stamp,i) for stamp,i,grade in order if grade=='MISS')
 low=[0]*(len(resets)+1)
 high=low.copy()
 for stamp,i,grade in order:
  if grade=='MISS':continue
  a=b=stamp
  if grade=='UNCERTAIN':
   n=notes[i-1]
   tail=n.get('type')=='slide' or n.get('part')=='滑尾'
   a-=.45 if tail else .20
   b+=.80 if tail else .33
   if tail and n.get('slide'):
    head=n['slide'].get('head_id')
    if type(head)==int and 1<=head<i:
     a=min(a,stamp-(n['t']+n.get('len',0.)-notes[head-1]['t']))
  left=bisect_right(resets,(a,i))
  right=bisect_right(resets,(b,i))
  if left==right:low[left]+=1
  for block in range(left,right+1):high[block]+=1
 return [max(low),max(high)]


def constrain_chain(p):
 """Use a verified miss count or score bound for combo only. Never label notes."""
 model=p.get('model_review') or {}
 c=model.get('chain')
 check=p.get('score_review') or {}
 if (model.get('mode')!='practice' or not c or not c['pending'] or
     not c.get('if_no_more_misses') or c.get('constraint')):
  return
 if p.get('discarded'):
  # A partial recording may explicitly discard the out-of-frame prefix.
  if (not p.get('clip') or not p.get('window') or
      c['total']+p['discarded']!=len(p['notes'])):return
  a,b=p['window']
  if c['total']!=sum(a<=p.get('offset',0.)+n['t']+n.get('len',0.)<b for n in p['notes']):return
 count=(check.get('counter') or {}).get('MISS')
 if type(count)==int:
  if p.get('clip') or count!=c['misses']:return
  why='miss_counter'
 else:
  # The highest possible score with only the confirmed losses leaves
  # an upper bound on the cost of every pending note combined.
  if (check.get('source') not in ('result','top') or
      check.get('status') not in ('within_range','mismatch') or
      check.get('unpriced')!=0 or check.get('pending')!=c['pending'] or
      (not check.get('whole_chart') and
       (not p.get('clip') or check.get('start_reading') is None))):
   return
  value=check.get('actual')
  pred=check.get('predicted')
  if not isinstance(pred,(list,tuple)) or len(pred)!=2:return
  if not all(type(x) in (float,int) and math.isfinite(x) for x in [*pred,value]):return
  if not (0<=value<=101 and 0<=pred[0]<=pred[1]<=101.0001):return
  if check['status']=='mismatch' and (not check.get('conflicts') or value>=pred[0]):return
  tolerance=max(.00021,check.get('tolerance') or 0.)
  remaining=pred[1]-value
  if remaining < -tolerance:return
  weights=dict(zip(KINDS,WEIGHTS))
  if any(n['type'].upper() not in weights for n in p['notes']):return
  total=sum(weights[n['type'].upper()] for n in p['notes'])
  # Even the cheapest MISS is worth at least 100 / chart weight.
  if total<=0 or remaining+tolerance>=100/total:return
  why='score_bound'
 c['constraint']=why
 c['before_constraint']=[c['low'],c['high']]
 c['low'],c['high']=c['if_no_more_misses']
 if not p.get('clip') and not c['misses'] and c.get('below_perfect'):
  c['badge']='FC'


def judgement_chain(p,final,window=None,pending=()):
 """Count hits by observed time, keeping delayed misses in their original order."""
 notes=p.get('notes') or []
 if not notes or not isinstance(final,dict):return
 a,b=window or (float('-inf'),float('inf'))
 pending=set(pending)
 order=[]
 for i,n in enumerate(notes,1):
  q=p.get('offset',0.)+n['t']+n.get('len',0.)
  if not a<=q<b:continue
  decision=final.get(i,{})
  grade='UNCERTAIN' if i in pending else decision.get('grade')
  if grade not in ('CRITICAL_PERFECT','PERFECT','NORMAL','P1','P2','GREAT',
                   'G1','G2','G3','GOOD','MISS','UNCERTAIN'):return
  stamp=decision.get('onset')
  if type(stamp) not in (int,float) or not a<=stamp<b:stamp=q
  order.append((stamp,i,grade))
 if not order:return
 low=high=streak=possible=unknown=misses=0
 perfect=True
 for _,_,grade in sorted(order):
  if grade=='MISS':
   streak=possible=0
   misses+=1
  else:
   possible+=1
   if grade=='UNCERTAIN':
    streak=0
    unknown+=1
   else:
    streak+=1
  if grade in ('GREAT','G1','G2','G3','GOOD','MISS'):perfect=False
  low=max(low,streak)
  high=max(high,possible)
 badge=None
 if len(order)==len(notes) and not unknown and not misses:
  badge='AP' if perfect else 'FC'
 result=dict(low=low,high=high,total=len(order),misses=misses,pending=unknown,badge=badge)
 if unknown:
  result['if_no_more_misses']=_miss_free_bounds(order,notes)
  result['below_perfect']=not perfect
 return result


def review_chain(p,j):
 """A focused sample or missing decisions cannot certify a full clear."""
 if j.get('focused') or j.get('unassigned') or not j.get('closed'):return
 final=j.get('final') or {}
 mapped={}
 for r in j.get('rows',[]):
  i=r['i']
  d=final.get(i)
  if not d:continue
  if 'onset' not in d:
   value=j.get('marks',{}).get(i,{}).get('event',{})
   t=value.get('feedback_time',value.get('t'))
   frames=r.get('sample_times') or r.get('times') or []
   k=d.get('frame')
   if t is None and type(k)==int and 1<=k<=len(frames):t=frames[k-1]
   if t is not None:d=dict(d,onset=t)
  mapped[i]=d
 return judgement_chain(p,mapped,j.get('window'),j.get('pending',()))


def result_hud(p):
 total=len(p.get('notes',[])) or None
 clip=bool(p.get('clip'))
 hidden=p.get('model_review',{}).get('mode')=='test'
 checked=p.get('score_review') or {}
 unconfirmed=p.get('model_review',{}).get('mode')=='practice' and checked.get('source')!='result' and checked.get('needs_human')
 observed_clip=clip and checked.get('source')=='top' and checked.get('status')=='within_range' and clip_baseline(p) is not None
 value=None if hidden or (unconfirmed and not observed_clip) else checked.get('actual')
 if value is None and not hidden and not clip:value=p.get('achievement')
 if type(value) not in (int,float) or not 0<=value<=101:value=None
 badge=maximum=rank=None
 if not hidden and not clip:
  rank=p.get('rank') or None
  badge=clear_badge(p.get('combo'))
  maximum=p.get('max_combo')
  if type(maximum)!=int or maximum<0 or (total and maximum>total):maximum=None
  if badge and total and maximum is None:maximum=total
  if badge and maximum is not None and total and maximum!=total:badge=None
 chain=p.get('model_review',{}).get('chain')
 interval=None
 source='result' if badge or maximum is not None else None
 if chain and (clip or chain['total']==total):
  low,high=chain['low'],chain['high']
  if clip:total=chain['total']
  if maximum is None:
   source='judgements'
   if low==high:maximum=low
   else:interval=[low,high]
  if chain['misses']:
   badge=None
  elif not clip and maximum==total and chain['badge']:
   # AP takes precedence over FC. Keep verified plus grades when present.
   if chain['badge']=='AP' and badge!='AP+':badge='AP'
   elif not badge:badge='FC'
 return dict(achievement=value,rank=rank,combo=badge,max_combo=maximum,total=total,clip=clip,
             max_combo_range=interval,combo_source=source)

def set_result(p,args):
 for k in RESULT_FIELDS:p.pop(k,None)
 if p.get('clip') or p.get('model_review',{}).get('mode')=='test':return
 value=args.get('achievement')
 if value is not None:
  if type(value) not in (int,float) or not 0<=value<=101:raise ValueError('达成率无效')
  p['achievement']=value
 if args.get('rank'):p['rank']=args['rank']
 badge=clear_badge(args.get('combo'))
 if badge:p['combo']=badge
 maximum=args.get('max_combo')
 if maximum is not None:
  total=len(p.get('notes',[]))
  if type(maximum)!=int or maximum<0 or (total and maximum>total):raise ValueError('最大连击须为不超过总 Note 数的非负整数')
  if badge and total and maximum!=total:raise ValueError('全连徽章与最大连击数冲突，请核对结算画面')
  p['max_combo']=maximum

def summary(p):
 ns=p['notes'];c=[sum(n['type']==k.lower() for n in ns) for k in KINDS]
 return dict(title=p['title'],difficulty=p['difficulty'],bpm=p['bpm'],counts=dict(zip(KINDS,c)),total=len(ns),weight=sum(i*j for i,j in zip(WEIGHTS,c)),offset=p['offset'],last=max((judgement_time(p,n) for n in ns),default=None))
def cost(a,kind,g,*,tail=False):
 w=a['weight'];b=a['counts']['BREAK']
 if not w or kind not in KINDS or not a['counts'][kind]:return None
 u=100/w
 if tail and g in ('P1','P2'):return None
 if tail and g=='PERFECT':return [0.,0.]
 if kind=='BREAK' and b:
  return {'PERFECT':[.25/b,.50/b],'P1':[.25/b]*2,'P2':[.50/b]*2,'GREAT':[u+.6/b,2.5*u+.6/b],'G1':[u+.6/b]*2,'G2':[2*u+.6/b]*2,'G3':[2.5*u+.6/b]*2,'GOOD':[3*u+.7/b]*2,'MISS':[5*u+1/b]*2}.get(g)
 r={'GREAT':.2,'GOOD':.5,'MISS':1,'PERFECT':0}.get(g)
 return [r*WEIGHTS[KINDS.index(kind)]*u]*2 if r is not None else None
def enrich(p):
 a=summary(p);out=[];seen=set()
 for e in p['events']:
  g=e.get('grade','');idx=e.get('noteId');t=float(e['t'])
  if not 0<=t<=p['duration']+.05:raise ValueError('掉分时间越界')
  if idx is not None and (type(idx)!=int or not 1<=idx<=len(p['notes'])):raise ValueError('Note 序号越界')
  n=p['notes'][idx-1] if idx else {}
  kind=n.get('type',e.get('nt','')).upper()
  if idx and e.get('basis') in ('judge','manual_review'):
   e.setdefault('evidence_time',t)
   t=judgement_time(p,n)
   e['chart_time']=t
   # A measured onset can precede the clearest evidence frame. Keep both clocks.
   hit=e.get('feedback_time')
   tail=kind=='SLIDE' or n.get('part')=='滑尾'
   limit=.80 if tail and e.get('basis')=='judge' and p.get('model_review',{}).get('mode')=='test' else .45
   early=False
   if tail and limit==.80 and e.get('early_head'):
    import slide_review
    early=slide_review.early_good(p,idx,e,hit)
   if type(hit) in (int,float) and 0<=hit<p['duration'] and (early or -.45<=hit-t<=limit) and hit<=e['evidence_time']+.001:
    t=hit
  if kind and kind not in KINDS:raise ValueError('错误的 Note 类型')
  ez=e.get('zone') or e.get('area')
  if n.get('zone') and ez and n['zone']!=str(ez).upper().rstrip('区'):raise ValueError('标记区域与谱面不符，请核对 noteId')
  key=n.get('k') if n.get('k') is not None else e.get('lane')
  if isinstance(e.get('lane'),str) and not ez:ez=parse_position(e['lane'])[1]
  k,z=parse_position(key,n.get('zone') or ez)
  if z and not kind:kind='TOUCH'
  pos=location(k,z,kind)
  if not kind:e['pending']=True
  if g in ('P1','P2','G1','G2','G3') and kind!='BREAK':raise ValueError('细分判定仅用于 BREAK')
  d='—' if g=='MISS' else e.get('direction') or next((x for x in ['FAST','LATE'] if x in e.get('memo','')),'—')
  if d not in ('FAST','LATE','—'):d='—'
  # A BREAK head and its tail are separate chart entries. Only the head
  # can lose achievement on a yellow PERFECT. Never use the route of its peer.
  tail=kind=='SLIDE' or n.get('part')=='滑尾' or (not idx and 'slide_shape' in e)
  if tail and g in ('P1','P2'):raise ValueError('星星尾不分大小 P，请核对是否选中了星头')
  r=cost(a,kind,g,tail=tail)
  if g and g not in ('PERFECT','GREAT','GOOD','MISS','P1','P2','G1','G2','G3'):raise ValueError('判定类型错误')
  if g=='PERFECT' and kind and (kind!='BREAK' or tail):continue
  e.update(t=t,lane=k,zone=z,position=pos,nt=kind,direction=d,range=r,pending=e.get('pending',False) or not bool(g),judge=bool(g))
  if idx:chart_identity(e,n)
  if z or kind=='TOUCH':
   e['memo']=re.sub(r'(?<![A-Za-z0-9])[0-8C] *号?键',pos,e.get('memo') or '')
  if not e.get('memo'):e['memo']=pos+' '+d
  if g:e.update(delta=r[0]*10000 if r and r[0]==r[1] else None,kind=g)
  if idx:
   if idx in seen:raise ValueError(f'第 {idx} 个 Note 有多条判定，请核对后保留一条')
   seen.add(idx)
  out.append(e)
 p['events']=sorted(out,key=lambda e:e['t'])
 p['statistics']=statistics(p['events'])
def break_adjustments(events,price=None):
 # A verified group can have a known cost while the individual P1/P2
 # assignments remain unknown. Only use the group when all members agree.
 members={}
 for e in events:
  if 'slide_shape' in e:continue
  meta=e.get('break_group')
  if not isinstance(meta,dict) or e.get('pending') or e.get('nt')!='BREAK' or e.get('grade')!='PERFECT':continue
  ids=meta.get('notes');p2=meta.get('p2_count')
  if not isinstance(ids,list) or len(ids)<2 or not all(type(j)==int and j>0 for j in ids):continue
  if type(p2)!=int or not 0<p2<len(ids) or e.get('noteId') not in ids or len(set(ids))!=len(ids):continue
  key=tuple(sorted(ids)),p2
  members.setdefault(key,[]).append(e)
 for (ids,p2),rows in members.items():
  if len(rows)!=len(ids) or sorted(r['noteId'] for r in rows)!=list(ids):continue
  bounds=price or rows[0].get('range')
  if not bounds or (not price and any(r.get('range')!=bounds for r in rows)):continue
  unit=bounds[1]-bounds[0]
  yield ids,p2*unit,(len(ids)-p2)*unit

def statistics(events):
 rows={nt:dict(count=0,PERFECT=0,GREAT=0,GOOD=0,MISS=0,pending=0,lo=0.,hi=0.,unknown=0) for nt in KINDS}
 unknown=0;grouped=[]
 for e in events:
  r=rows.get(e.get('nt'))
  if r is None:unknown+=1;continue
  if e.get('pending'):r['pending']+=1;continue
  g=e.get('grade')
  if 'slide_shape' in e and g in ('P1','P2','PERFECT'):continue
  if g in ('P1','P2'):g='PERFECT'
  if g in ('G1','G2','G3'):g='GREAT'
  if g not in ('PERFECT','GREAT','GOOD','MISS') or (g=='PERFECT' and e['nt']!='BREAK'):continue
  r[g]+=1;r['count']+=1
  if e.get('range'):
   r['lo']+=e['range'][0];r['hi']+=e['range'][1]
  else:r['unknown']+=1
  if e.get('break_group'):grouped.append(e)
 if grouped:
  r=rows['BREAK']
  for _,increase,decrease in break_adjustments(grouped):
   r['lo']+=increase;r['hi']-=decrease
  if abs(r['lo']-r['hi'])<1e-10:r['hi']=r['lo']
 return dict(byType=rows,pending=sum(r['pending'] for r in rows.values())+unknown,untyped=unknown,confirmed=sum(r['count'] for r in rows.values()))
def loss_text(row):
 if row['unknown']:return '—'
 if not row['count']:return '0'
 if abs(row['hi']-row['lo'])<1e-10:return f"{row['lo']:.5f}"
 return f"{row['lo']:.5f}–{row['hi']:.5f}"

def tm(t):
 n=round(t*100);return f'{n//6000:02}:{n//100%60:02}.{n%100:02}'
def save(p,d):
 import score_review
 score_review.persist(p,d)
 (d/'review.notescope.json').write_text(json.dumps(p,ensure_ascii=False),'utf8')
 with (d/'events.csv').open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.writer(h);w.writerow(['视频时间','时间秒','谱面序号','位置','类型','判定','快慢','扣分下限','扣分上限','状态','备注','证据帧时间（秒）'])
  for e in p['events']:
   state='网络识别' if p.get('model_review',{}).get('mode')=='test' else '已核'
   if e.get('strip_method'):state='星星判定条复查'
   if e.get('origin')=='r8_g11':state='R8 多帧补判'
   if e.get('origin')=='r16_late':state='R16 延迟 MISS'
   if e.get('origin')=='ai_pending':state='AI 关键帧复核'
   row=[tm(e['t']),round(e['t'],4),e.get('noteId'),e['position'],e['nt'],e.get('grade'),e['direction'],*(e['range'] or ['','']),'待核' if e['pending'] else state,e.get('memo'),e.get('evidence_time','')]
   w.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v for v in row])

 with (d/'statistics.csv').open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.writer(h);w.writerow(['类型','谱面总数','掉分个数','落','GREAT','GOOD','MISS','待核','扣分下限（百分点）','扣分上限（百分点）'])
  counts=summary(p)['counts']
  for k,v in p['statistics']['byType'].items():
   w.writerow([k,counts[k] if p['notes'] else '',v['count'],v['PERFECT'],v['GREAT'],v['GOOD'],v['MISS'],v['pending'],*(['',''] if v['unknown'] else [round(v['lo'],8),round(v['hi'],8)])])
  if p['statistics']['untyped']:w.writerow(['类型待核','','','','','','',p['statistics']['untyped'],'',''])
