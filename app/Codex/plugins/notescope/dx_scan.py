"""Streaming local scan, independent of chart retrieval. Hints never directly award grades."""
import io, time, math, subprocess as sp, uuid, threading
from collections import OrderedDict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import core,dx_net,session_store
from music_source import sig

jobs=OrderedDict()
FPS=30
HOST='Codex'

def coords(values,n):
    if values is None:return
    if len(values)!=n or any(type(a) not in (int,float) or not 0<=a<=1 for a in values):raise ValueError('坐标须为归一化数值')
    return values

def points(x):
    ring=x.get('capture') or x.get('hand_ring') or x.get('ring')
    if not ring:raise ValueError('请核实手元圆屏或内录位置')
    l,t,w,h=core.box(ring)
    u,v,W,H=core.box(x.get('hand_ring') or ring)
    keys=coords(x.get('key_points'),16);leds=coords(x.get('lamp_points'),16)
    for k in range(8):
        theta=math.radians((k+.5)*45)
        sn,cs=math.sin(theta),math.cos(theta)
        a,b=keys[2*k:2*k+2] if keys else (l+w*(.5+.442*sn),t+h*(.5-.442*cs))
        i,j=leds[2*k:2*k+2] if leds else (u+W*(.5+.666*sn),v+H*(.5-.666*cs))
        yield (a,b,i,j,cs,sn,w,h,W,H)

def patches(im,geometry):
    # Rotate before classification, keeping the key centre at (48,26).
    result=[];leds=[]
    X,Y=im.size
    for a,b,i,j,cs,sn,w,h,W,H in geometry:
        sx=w*X/432;sy=h*Y/432
        transform=(sx*cs,-sx*sn,X*a-sx*(48*cs-26*sn),sy*sn,sy*cs,Y*b-sy*(48*sn+26*cs))
        result.append(np.asarray(im.transform((96,96),Image.Transform.AFFINE,transform,Image.Resampling.BILINEAR)))
        dx,dy=W*X*.068,H*Y*.047
        leds.append(np.asarray(im.resize((32,24),Image.Resampling.BILINEAR,
            box=(max(0,i*X-dx),max(0,j*Y-dy),min(X,i*X+dx),min(Y,j*Y+dy))))
            if 0<=i<=1 and 0<=j<=1 else np.zeros((24,32,3),np.uint8))
    return np.array(result),np.array(leds)

def score_crop(im,region):
    W,H=im.size
    if len(region)==4:
        l,t,w,h=core.box(region)
        return im.crop((l*W,t*H,(l+w)*W,(t+h)*H)).resize((180,42),Image.Resampling.BICUBIC)
    coords(region,8)
    quad=[region[i]*[W,H][i%2] for i in [0,1,4,5,6,7,2,3]]
    return im.transform((180,42),Image.Transform.QUAD,quad,Image.Resampling.BICUBIC)

def stream(m,start,end):
    width=min(m['width'],960)
    height=round(width*m['height']/m['width'])
    cmd=['ffmpeg','-nostdin','-v','error','-ss',str(start),'-protocol_whitelist','file','-i',m['video'],
         '-an','-t',str(end-start),'-vf',f'fps={FPS},scale={width}:{height}:flags=bilinear','-pix_fmt','rgb24','-f','rawvideo','-']
    with sp.Popen(cmd,stdout=sp.PIPE,stderr=sp.DEVNULL) as proc:
        try:
            n=0
            while True:
                buf=proc.stdout.read(width*height*3)
                if not buf:break
                yield n,Image.frombytes('RGB',(width,height),buf)
                n+=1
            if proc.wait()!=0 or n<max(1,(end-start)*FPS-3):raise ValueError('本地扫描解码不完整')
        finally:
            if proc.poll() is None:proc.kill()

def rapid_reader():
    from rapidocr_onnxruntime import RapidOCR
    import re
    rec=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1).text_recognizer
    def read(im):
        words,_=rec([np.asarray(im)[:,:,::-1].copy()])
        if not words:return
        text,confidence=words[0]
        if confidence>=.90 and re.fullmatch(r'\d{1,3}\.\d{4}%?',text):
            n=int(text.rstrip('%').replace('.',''))
            if n<=1010000:return n
    return read

def compress(samples, increasing=False):
    import score_review
    groups=[]
    interrupted=False
    for t,n in samples:
        if n is None:
            interrupted=increasing
            continue
        if groups and not interrupted and groups[-1]['value']==n and 0<t-groups[-1]['until']<.16:
            groups[-1]['until']=t
        else:groups.append(dict(t=t,until=t,value=n))
        interrupted=False
    # Preserve an intermediate single frame only if both adjacent changes
    # are present, in order. Such a reading is still subject to visual review.
    usable=[]
    for i,x in enumerate(groups):
        if x['t']!=x['until']:usable.append(x)
        elif not increasing and 0<i<len(groups)-1:
            left,right=groups[i-1],groups[i+1]
            if (left['value']>x['value']>right['value'] and
                right['t']-left['until']<.12):
                usable.append(dict(x,single_frame=True))
    return score_review.stable(usable,increasing=increasing)

def stopped(j):
    return session_store.stopped(j)


def descriptor(scan):
    # Review rows already carry their tags. Proof needs only the geometry.
    d={k:scan[k] for k in ('id','m','window','geometry','source','region','ring','state','task_id','inputs') if k in scan}
    d['total']=scan.get('total',len(scan.get('frames',())))
    return d


def restore_descriptor(desc):
    scan=dict(desc,window=tuple(desc['window']))
    if isinstance(scan.get('source'),list):scan['source']=tuple(scan['source'])
    if sig(scan['m'])!=scan['source']:raise ValueError('本地扫描原片已变化。')
    return scan


def capacity():
    if sum(j['state']=='running' for j in jobs.values())>=2:raise ValueError('已有两路本地扫描运行中')
    while len(jobs)>=4:
        jobs.pop(next(k for k in jobs if jobs[k]['state']!='running'))


def launch(task,blocks=None,stop_file=None):
    scan=task['scan']
    scan['destination']=task.get('destination',{})
    scan.pop('total',None)
    scan.update(frames=[],state='running',progress=0,done=threading.Event(),
                task_id=task['task_id'],task_run_id=task['task_run_id'],task_dir=task['task_dir'],
                stop_file=stop_file or task['stop_file'],blocks=blocks or str(session_store.scan_folder(task['host'],task['task_id'])))
    jobs[scan['id']]=scan
    options=dict(score_region=scan.get('region'),
                 score_mode=scan.get('inputs',{}).get('score_mode','decrement'))
    thread=threading.Thread(target=run,args=(scan,options,task),daemon=True)
    thread.start()
    return status(scan)


def resume(task):
    capacity()
    data=launch(task)
    data.update(resumed=True,video=task['m']['video'],window=task['scan']['window'],
                inputs=task['scan'].get('inputs',{}),instruction='沿用保存的参数，仅补齐准备工作，ready 后合并同一 scan_id。')
    return data


def nframes(scan):
    return scan['total'] if 'total' in scan else len(scan['frames'])


def scan_key(j,nets,reader):
    import json,hashlib
    path=dx_net.location()
    weights=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    data=['NS-scan-'+core.APP_VERSION,j['source'],j['window'],j['geometry'],j['region'],FPS,sorted(nets),weights,reader]
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def read_blocks(j,key):
    import json,gzip
    scores=[]
    if not j.get('blocks'):return scores,False
    while True:
        path=Path(j['blocks'])/(str(len(j['frames']))+'.json.gz')
        if not path.is_file():break
        try:
            if path.is_symlink() or path.stat().st_size>2_000_000:break
            with gzip.open(path,'rb') as f:block=json.loads(f.read(4_000_000))
            if block['key']!=key or block['start']!=len(j['frames']):break
            if len(block['tags'])>90 or not block['tags'] and not block['end']:break
            if type(block['end'])!=bool or not isinstance(block['scores'],list):break
            if len(block['scores'])>len(block['tags']):break
            if any(not isinstance(a,list) or len(a)!=8 or not all(isinstance(t,dict) for t in a) for a in block['tags']):break
            if any(not isinstance(p,list) or len(p)!=2 or type(p[0]) not in (int,float)
                   or p[1] is not None and type(p[1])!=int for p in block['scores']):break
            expected=(j['window'][1]-j['window'][0])*FPS
            size=len(j['frames'])+len(block['tags'])
            if size>expected+1 or block['end'] and size<max(1,expected-3):break
            scores.extend(block['scores'])
            j['frames'].extend(block['tags'])
            if block['end']:return scores,True
        except (ValueError,KeyError,TypeError,OSError,EOFError):
            break
    return scores,False


def write_block(j,key,start,tags,scores,end):
    if not j.get('blocks') or j.get('task_dir') and session_store.stale(j):return
    import json,gzip
    raw=json.dumps(dict(key=key,start=start,tags=tags,scores=scores,end=end),
                   separators=(',',':'),allow_nan=False).encode()
    session_store.atomic(Path(j['blocks'])/(str(start)+'.json.gz'),gzip.compress(raw,compresslevel=2))


def run(j,x,task=None):
    try:
        nets=dx_net.load()
        j['networks']=list(nets)
        region=x.get('score_region')
        read=None;stride=1
        if region:
            # The legacy network requires seven illuminated digits. An increasing
            # display may leave both leading places blank, even on a quad ROI.
            if 'score' in nets and len(region)==8 and x.get('score_mode')!='accumulate':
                read=lambda im:dx_net.read(nets['score'],im)
            else:
                try:read=rapid_reader();stride=3
                except (ImportError,RuntimeError,OSError) as exc:j['warning']='本地数字 OCR 不可用，请由视觉复核顶屏。'+str(exc)[:120]
        if not nets.get('color'):j['warning']=(j.get('warning','')+' 未加载简约反馈网络，仅提供颜色候选和可用的分数读数。').strip()
        j['score_reader']='dx_digits' if read and stride==1 else 'rapidocr' if read else 'unavailable'
        geom=j['geometry']
        start,end=j['window']
        reader=stride if read else 0
        if x.get('score_mode')=='accumulate':reader=[reader,'accumulate']
        key=scan_key(j,nets,reader)
        scores,done=read_blocks(j,key)
        first=j['reused']=len(j['frames'])
        expected=round((end-start)*FPS)
        j['progress']=min(99,round(first*100/max(1,expected)))
        begin=first
        count=len(scores)
        if stopped(j):raise InterruptedError()
        if not done and (first==0 or (end-start)*FPS-first>.49999):
            for index,im in stream(j['m'],start+first/FPS,end):
                if stopped(j):raise InterruptedError()
                n=first+index
                t=round(start+n/FPS,5)
                tiles,leds=patches(im,geom)
                tags=dx_net.classify(nets,tiles,leds)
                if region and n%stride==0:
                    scores.append((t,read(score_crop(im,region)) if read else None))
                j['frames'].append(tags)
                j['progress']=min(99,round((t-start)*100/(end-start)))
                if len(j['frames'])-begin>=90:
                    write_block(j,key,begin,j['frames'][begin:],scores[count:],False)
                    begin=len(j['frames']);count=len(scores)
                    if task:session_store.checkpoint(task)
        if j['source']!=sig(j['m']):raise ValueError('扫描期间原片已变化')
        if not done:write_block(j,key,begin,j['frames'][begin:],scores[count:],True)
        j['trace']=compress(scores,increasing=x.get('score_mode')=='accumulate')
        if not region or not j['trace']:
            extra='缺少达成率区域，未启动数字 OCR。' if not region else '分数 OCR 未得到稳定读数，请核对区域。'
            j['warning']=(j.get('warning','')+' '+extra).strip()
        if stopped(j):raise InterruptedError()
        j.update(state='ready',progress=100)
    except InterruptedError:
        # Keep the unfinished tail too. A crash can lose at most the last block.
        if 'begin' in locals() and len(j['frames'])>begin:
            write_block(j,key,begin,j['frames'][begin:],scores[count:],False)
        j.update(state='paused')
    except Exception as exc:
        j.update(state='failed',error=str(exc)[:300])
    finally:
        if task:
            try:session_store.checkpoint(task)
            except (OSError,ValueError,TypeError) as exc:j.update(state='failed',error='扫描断点写入失败 '+str(exc)[:140])
        if j.get('done'):j['done'].set()


def status(j):
    return dict(**j.get('destination',{}),scan_id=j['id'],task_id=j.get('task_id'),state='running' if j['state']=='ready' and j.get('done') and not j['done'].is_set() else j['state'],progress=j['progress'],frames=len(j['frames']),reused_frames=j.get('reused',0),
                execution='local_python_cpu',score_ocr='disabled_no_region' if not j.get('region') else j.get('score_reader','pending'),
                networks=j.get('networks',[]),score_plateaus=len(j.get('trace',[])),warning=j.get('warning'),error=j.get('error'))

def start(m,x,*,blocks=None,stop_file=None):
    import model_review as mr
    import gauge_review
    gauge_review.mode(x.get('score_mode','decrement'))
    mr.require(x)
    window=mr.bounds(m,x)
    list(points(x))
    if x.get('score_region'):score_crop(Image.new('RGB',(96,96)),x['score_region'])
    capacity()
    key=session_store.uid(x['task_id']) if x.get('task_id') else str(uuid.uuid4())
    scan=dict(id=uuid.uuid4().hex,m=m,window=window,source=sig(m),frames=[],geometry=list(points(x)),
              progress=0,state='running',region=x.get('score_region'),task_id=key,
              ring=x.get('capture') or x.get('hand_ring') or x.get('ring'))
    scan['inputs']={k:x[k] for k in ('title','difficulty','chart_type','capture','hand_ring','ring','score_region','score_mode','require_music','start','seconds') if k in x}
    import export_dir
    task=dict(id='scan-'+scan['id'],host=HOST,mode_name='scan',m=m,scan=scan,
              destination=export_dir.select(x.get('output_dir')))
    session_store.create(task,HOST,key,budget=x.get('token_budget'))
    return launch(task,blocks,stop_file)

def get(key):
    if key not in jobs:raise ValueError('扫描编号已失效')
    return jobs[key]

def attach(job,key):
    scan=get(key)
    if stopped(scan):raise ValueError('扫描已暂停或过期。')
    if status(scan)['state']!='ready':raise ValueError('本地任务未就绪，请用 notescope_scan 查看状态')
    if (scan['source']!=job['source'] or not np.allclose(scan['window'],job['window'],atol=.00001,rtol=0) or not np.allclose(scan['ring'],job['area'],atol=.002,rtol=0)):
        raise ValueError('扫描与预编辑的片源、窗口或分析圆屏不一致')
    job.update(scan=scan,score_region=scan['region'],trace=scan['trace'])
    score_mode=scan.get('inputs',{}).get('score_mode','decrement')
    if score_mode=='accumulate' or job.get('observed',{}).get('score_mode')=='accumulate':
        obs=job.setdefault('observed',{})
        if obs.get('score_mode','decrement')!=score_mode:obs.pop('baseline',None)
        obs['score_mode']=score_mode
    for row in job['rows']:
        if 'slide' in row or row['kind'] not in ('TAP','HOLD','BREAK') or row['label'] not in tuple('12345678'):continue
        k=int(row['label'])-1
        at=round((row['q']-scan['window'][0])*FPS)
        hits={}
        for n in range(max(0,at-2),min(len(scan['frames']),at+10)):
            tags=scan['frames'][n][k]
            for label in ('pink','green','yellow','red_led','amber_led','pink_fragment','network','timing'):
                if label in tags:
                    name=label+'_'+tags[label] if isinstance(tags[label],str) else label
                    hits.setdefault(name,[]).append(n)
        row['dx']=hits
        row['at_frame']=at
        row['scan_start']=scan['window'][0]
        row['score_changes']=[dict(s,drop=a['value']-s['value'],frame=round((s['t']-scan['window'][0])*FPS)) for a,s in zip(scan['trace'],scan['trace'][1:])
            if -.08<=s['t']-row['q']<=.26 and a['value']>s['value'] and s['t']-a['until']<.35]

def late_color(r):
    # Late feedback can replace the yellow residue of a previous chord
    # after F3. Show the run in the DX strip, never award a grade here.
    at=r.get('at_frame')
    if at is None or 'slide' in r:return
    tags=r.get('dx',{})
    out=[]
    for color in ('pink','green'):
        frames=sorted(n for n in tags.get(color,()) if at+4<=n<=at+9)
        if len(frames)<2 or frames[-1]-frames[0]<1:continue
        if any(0<a['q']-r['q']<=(frames[0]-at)/FPS-.015 for a in r.get('nearby',[])):continue
        if not any(n+1 in frames for n in frames):continue
        corroborated=any(n in tags.get('network_'+color,()) or
                         color=='pink' and n in tags.get('red_led',()) for n in frames)
        if corroborated:out.append(dict(color=color,start=frames[0],end=frames[-1]))
    return out or None

def reasons(r):
    h=r.get('dx',{})
    if not h and not r.get('score_changes'):return []
    why=[]
    if ('pink_fragment' in h or ('red_led' in h and ('pink' in h or r.get('score_changes'))) or any(len(h.get(k,[]))>=2 for k in ('network_pink','network_green'))
        or any(len(h.get(k,[]))>=2 for k in ('pink','green')) and r.get('score_changes')):
        why.append('DX 星色或实体灯变化')
    if late_color(r):why.append('DX 条后段出现新星色，先排除上一颗残留')
    if r['kind']=='BREAK' and ('timing_FAST' in h or 'timing_LATE' in h):why.append('绝赞快慢提示')
    if r.get('score_changes'):why.append('顶屏扣分附近')
    return why

def load_tiles(scan,lo,hi):
    # Decode a bounded window only when selected. The cache spans a few
    # neighbouring chords and never grows with the length of the recording.
    cache=scan.setdefault('_tiles',OrderedDict())
    missing=[n for n in range(lo,hi) if n not in cache]
    if missing:
        start,end=scan['window']
        offset=missing[0]
        stop=min(end,start+(missing[-1]+1)/FPS)
        for i,im in stream(scan['m'],start+offset/FPS,stop):
            n=i+offset
            tiles,leds=patches(im,scan['geometry'])
            strip=Image.new('RGB',(768,120),'#151525')
            strip.paste(Image.fromarray(np.concatenate(tiles,axis=1)))
            for k,led in enumerate(leds):strip.paste(Image.fromarray(led),(k*96+32,96))
            cache[n]=strip
            while len(cache)>60:cache.popitem(last=False)
    return cache


def tile(scan,r,n):
    x=(int(r['label'])-1)*96
    cache=load_tiles(scan,n,n+1)
    if n not in cache:raise ValueError('该帧无法重新解码，请复查画面时间。')
    return cache[n].crop((x,0,x+96,120))

def evidence(scan,r):
    at=r['at_frame']
    end=nframes(scan)
    return list(range(max(0,at-3),min(end,at+10)))

def proof(scan,r):
    indices=evidence(scan,r)
    if indices:load_tiles(scan,indices[0],indices[-1]+1)
    im=Image.new('RGB',(len(indices)*98,141),'#15152b')
    d=ImageDraw.Draw(im)
    for k,n in enumerate(indices):
        im.paste(tile(scan,r,n),(k*98,18));d.text((k*98+4,1),f'F{n}  {n-r["at_frame"]:+d}',fill='white')
    return im

def validate(r,v):
    n=v.get('keyframe')
    if n is None:return None
    h=r.get('dx',{});color=v.get('effect')
    if type(n)!=int or n<0 or abs(n-r.get('at_frame',-100))>9 or n<r.get('at_frame',0)-2:return '关键帧越界'
    if 'drop_frame' in v:
        if not v.get('fresh'):return '遮挡时需确认本颗起始与独立旁证'
        d=v['drop_frame']
        if type(d)!=int or abs(n-d)>4 or not -2<=d-r['at_frame']<=6:return '扣分帧不在本颗窗口内'
        change=next((a for a in r.get('score_changes',[]) if a.get('frame')==d),None)
        if not change:return '无对应顶屏变化'
        if r.get('rivals'):return '相邻异类归属不明'
        if v['grade']=='PERFECT' and r['kind']=='BREAK':
            if n not in h.get('amber_led',[]):return '缺少同键黄灯旁证'
            if not (v.get('direction') or any(abs(z-d)<=3 for key in ('timing_FAST','timing_LATE') for z in h.get(key,[]))):
                return '需核对连打的快慢提示'
        elif v['grade']=='GREAT' and r['kind']=='TAP':
            if not v.get('direction') or n not in h.get('red_led',[]):return '遮挡 TAP 需同键红灯和新快慢'
        else:return '该类判定需明确等级或星色'
        if any(z['q']>r['q'] and z['q']-r['q']<(d-r['at_frame'])/FPS-.05 for z in r.get('nearby',[])):
            return '遮挡扣分与下一颗同键重叠'
        return None
    if color not in ('pink','green','yellow'):return '缺少星色'
    if n not in h.get(color,[]) and not (color=='pink' and n in h.get('pink_fragment',[])):return '判定线缺少对应颜色'
    if any(a['q']>r['q'] and a['q']-r['q']<=(n-r['at_frame'])/FPS-.015 for a in r.get('nearby',[])):
        return '所选关键帧已到下一颗同键，请核对起始帧'
    if r.get('nearby') and not v.get('fresh'):return '同键残留未排除'
    if color=='yellow' and (r['kind']!='BREAK' or not v.get('direction')):return '黄色绝赞需要同键 FAST/LATE'
    if r.get('nearby') and any(z['q']<r['q'] for z in r['nearby']) and n<r['at_frame']:return '连打前帧归属不清'
    multi=any(a!=n and abs(a-n)<=4 for a in h.get(color,[]))
    led=color=='pink' and any(abs(a-n)<=2 for a in h.get('red_led',[]))
    if not (multi or led or (v.get('direction') and r.get('score_changes'))):return '单帧特效缺少独立旁证'
    return None
