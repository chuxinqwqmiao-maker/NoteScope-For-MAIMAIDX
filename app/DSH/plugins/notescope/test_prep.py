"""Local setup for independent tests. Timing hints never assign grades."""
from collections import OrderedDict
from itertools import islice
from pathlib import Path
import math, os, re, subprocess, time, uuid
import numpy as np
from PIL import Image
import audio_mix, chart_source, core, music_source, sight

tickets=OrderedDict()
TTL=1800

def candidates(meta):
    """Only explicit sidecars and Simai metadata from the user's local chart shelf."""
    video=Path(meta['video'])
    shelf=chart_source.shelf()
    def paths():
        for ext in ('.txt','.simai','.maidata','.csv','.notescope.json'):
            yield video.with_suffix(ext)
        for folder in (video.parent,shelf):
            if folder.is_symlink() or str(folder).startswith(('\\\\','//')):continue
            try:
                with os.scandir(folder) as items:
                    for f in islice(items,512):
                        if (re.fullmatch(r'maidata[^/\\]*\.txt',f.name,re.I) or
                            folder==shelf and Path(f.name).suffix.lower() in ('.maidata','.simai','.txt')):
                            yield Path(f.path)
            except OSError:continue
    out=[]
    seen=set()
    remaining=8_000_000
    for path in paths():
        if path in seen:continue
        if len(out)>=8 or len(seen)>=40:break
        seen.add(path)
        try:
            if path.is_symlink() or not path.is_file():continue
            size=path.stat().st_size
            if not 0<size<=min(4_000_000,remaining):continue
            remaining-=size
            if path.suffix.lower() in ('.csv','.json'):
                out.append(dict(chart=str(path),source='sidecar'))
                continue
            text=path.read_text('utf-8-sig')
            fields={m[1].lower():m[2].strip() for m in re.finditer(
                r'&([A-Za-z0-9_]{1,40})\s*=\s*([^&]*)',text)}
            levels={}
            for n in range(1,10):
                data=fields.get('inote_'+str(n),'')
                body=re.sub(r'\([^)]{0,32}\)|\{[^}]{0,32}\}', '',data)
                if re.search(r'[1-8C]',body,re.I):
                    level=fields.get('lv_'+str(n),'').split('\n',1)[0].strip()
                    levels[str(n)]=level if re.fullmatch(r'[0-9.+?]{1,10}',level) else '?'
            if not levels:continue
            title=' '.join(fields.get('title','').splitlines()[:1]).strip()[:90]
            out.append(dict(chart=str(path),title=title,levels=levels))
        except (OSError,ValueError):continue
    return out

def title_region(meta, info):
    """Keep the top display AND the opening song card on the physical ring.

    Full width avoids cutting off angled cabinets. Decode once per timestamp.
    If the ring isn't trustworthy, show the whole frame, never just the top.
    """
    if meta['width'] >= meta['height']:
        return None
    try:
        _, y, _, h = core.box(info.get('hand_ring'))
        if h < .1:
            return None
        bottom = max(.26, y + h + max(.12*h, 12/meta['height']))
        if info.get('capture'):
            _, cy, _, ch = core.box(info['capture'])
            bottom = max(bottom, cy + 1.12*ch)
    except (AttributeError, TypeError, ValueError):
        return None
    # ffmpeg's 4:2:0 crop rounds down to even pixels. Round the boundary
    # outward first and omit the filter entirely if it reaches the frame edge.
    end = math.ceil(bottom*meta['height']/2)*2
    return [0,0,1,end/meta['height']] if end < meta['height'] else None


def title_times(meta, extra=False):
    dur=meta['duration']
    if extra:
        # The card may be in the first seconds, between the usual samples,
        # or only visible on the result screen. Never accept a supplied path.
        points=[min(t,dur*f) for t,f in ((.8,.035),(3,.12),(6.75,.25),(9.6,.4),(13.5,.60))]
        return points+[max(dur*.95,dur-2.0)]
    return [min(t,dur*f) for t,f in ((5.5,.1),(8,.22),(11.5,.36))]


def preview_info(meta,info):
    return dict(opening_s=title_times(meta),region=title_region(meta,info) or [0,0,1,1],
                full_width=True,top_and_ring=True)


def overview(server,meta,info=None,*,inspect=False,extra=False):
    dur=meta['duration']
    times=title_times(meta,extra)
    if meta['height']>4*meta['width']:
        raise sight.Reject('NS_LAYOUT_UNCLEAR','画面过窄，请核对手元取景。')
    if extra:
        # The phone can be repositioned between the song card and gameplay.
        # Do not reuse a gameplay crop for this second, independent look.
        width=min(512,max(128,2*int(485*meta['width']/meta['height'])))
        return server.sheet(meta,times,None,width,3)
    region=title_region(meta,info)
    if meta['width']>=meta['height']:
        return server.sheet(meta,times+[dur*.54,dur*.9,max(dur*.95,dur-2)],None,464,3)
    top=server.sheet(meta,times,region,420,3)
    full=[dur*.22,dur*.66,dur*.94]
    if inspect:
        full=[max(0,min(dur-.1,t)) for t in (0,2,dur*.35,dur*.8,dur-2,dur-.25)]
    views=server.sheet(meta,full,None,252,3)
    out=Image.new('RGB',(max(top.width,views.width),top.height+views.height),'#111820')
    out.paste(top);out.paste(views,((out.width-views.width)//2,top.height))
    out.info['opening_ratio']=top.height/out.height
    return out


def ring_request(server,meta,key=None):
    """Three uncropped in-play frames. The same ticket is kept for song identification."""
    width=min(512,max(112,2*int(320*meta['width']/meta['height'])))
    times=[round(meta['duration']*v,3) for v in (.24,.56,.72)]
    raw=server.sheet(meta,times,None,width,3)
    # Put the coordinate ticks in the gutters, never on top of a hand or a rim.
    from PIL import ImageDraw
    w,h=raw.width//3,raw.height-22
    guide=Image.new('RGB',(3*(w+26),raw.height+23),'#111820')
    draw=ImageDraw.Draw(guide)
    for n in range(3):
        x=n*(w+26)+24
        guide.paste(raw.crop((n*w,0,(n+1)*w,raw.height)),(x,0))
        for tick in range(11):
            xx,yy=x+round((w-1)*tick/10),22+round((h-1)*tick/10)
            draw.line((xx,22+h,xx,26+h),fill='#b7f4ff')
            draw.line((x-5,yy,x-1,yy),fill='#b7f4ff')
            if tick%2==0:
                label=f'{tick/10:g}'
                draw.text((xx,28+h),label,anchor='mt',fill='#b7f4ff')
                draw.text((x-6,yy),label,anchor='rm',fill='#b7f4ff')
    params=dict(video=meta['video'],scene='handcam')
    if key:params['test_id']=key
    msg=('请直接看三张等比例原图，先确认有操作中的手和实体外键。仅当能唯一确认手元时，'
         '把 hand_ring=[左,上,宽,高] 加入 ring_args 调 notescope_chart，先不传曲名、谱面或校时。'
         '以单张原图左上角为原点，按宽高分别归一化到 0–1，排除时间和刻度。框住外键内缘包围的可见圆屏，'
         '出画处框到图边，不要补画或按整张拼图换算。看不清、只有内录或分不清机台时停止并说明。'
         '本地将核验两圈残弧和动态画面，仅通过后继续。不得重复 ready、拆图或猜坐标。')
    result=dict(state='ring_review',next_action='notescope_chart',ring_args=params,
                full_frame=True,sample_s=times,message=msg)
    if key:
        result.update(test_id=key,message=msg+' 未显示可用原 video、test_id 传 replay=overview。')
    return result,server.picture(guide)


def confirm_layout(server,meta,x,item=None):
    """No catalog lookup, timing, model run or user-defined crop in this step."""
    if (x.get('scene')!='handcam' or not x.get('hand_ring') or
            set(x)-{'video','test_id','scene','hand_ring','token_budget'}):
        raise sight.Reject('NS_RING_REVIEW','请先只用 ring_args 和 hand_ring 提交手元圆屏框，核验后再查谱。')
    candidate=sight.confirm_ring(meta,x['hand_ring'])
    ring=candidate['ring']
    info=dict(code='OK',layout='handcam',hand_ring=ring,capture=None,ring_fit=candidate['physical'])
    params=dict(video=meta['video'],scene='handcam',hand_ring=ring)
    out=dict(state='ring_verified',screening=info,layout_args=params,
             message='本地已核实内外弧。请沿用 layout_args 中的校正框继续，出画部分不作判定依据。')
    if item is None:
        return out,None
    key=x['test_id']
    preview=overview(server,meta,info)
    image=server.picture(preview)
    item.update(overview=image,opening_height=round(preview.info.get('opening_ratio',.5)*preview.height),
                screening=info,verified_ring=ring)
    bind_card(item,meta,info,preview)
    item.pop('ring_request')
    params['test_id']=key
    out.update(test_id=key,chart_candidates=candidates(meta),song_preview=preview_info(meta,info),
               next_action='notescope_chart',message=out['message']+
               '看本次曲名图，确认后在 layout_args 中加 title、chart_type、difficulty 调 notescope_chart。'
               '认不清可沿用 video、test_id 传 replay=title，再单独传 identify=true，不重开 ready。')
    return out,image


def bind_ring(x,item):
    ring=item.get('verified_ring')
    if not ring:
        return x
    # The client may round the echoed coordinates. Use only the saved geometry.
    echoed=x.get('hand_ring',ring)
    same=(isinstance(echoed,(list,tuple)) and len(echoed)==4 and
          all(type(n) in (int,float) and abs(n-r)<=.001 for n,r in zip(echoed,ring)))
    if (x.get('scene','handcam')!='handcam' or not same or
            any(k in x for k in ('quad','centers','capture','ring','cabinet'))):
        raise sight.Reject('NS_RING_BOX','请沿用本轮本地核验的取景，不要覆盖手元框、内录或透视。')
    return dict(x,scene='handcam',hand_ring=ring)


def ready(server,x):
    import export_dir,neural
    if not x.get('video'):
        return neural.ready(x),None
    destination = export_dir.select(x.get('output_dir'))
    data,image = prepare(server,neural.ready(x),x)
    data.update(destination)
    if data.get('test_id') in tickets:
        # This setting is per ticket, never part of the signed time map.
        tickets[data['test_id']]['destination'] = destination
    return data,image


def bind_card(item, meta, info, preview):
    # The overview's upper row contains three full-width samples, each
    # with a 22px time header. Never use the player next door or the top UI.
    if (info.get('code')!='OK' or info.get('layout')!='handcam' or info.get('capture')
            or not info.get('hand_ring') or meta['duration']<12 or preview.width<600):
        return
    x,y,w,h=core.box(info['hand_ring'])
    region=title_region(meta,info)
    height=region[3] if region else 1.
    # Header and content are scaled together by picture().
    width=420 if meta['width']<meta['height'] else 464
    scale=width*meta['height']/meta['width']
    full=22+scale*height
    item['card_box']=[x,(22+y*scale)/full,w,h*scale/full]


def direct_card(server,meta,x):
    """An explicit, ticketless test must not borrow another session's OCR."""
    try:
        info=sight.describe(meta)
        if info.get('code')!='OK' or not info.get('hand_ring') or info.get('layout')!='handcam':
            return {}
        im=overview(server,meta,info)
        item=dict(overview=server.picture(im),screening=info,
                  opening_height=round(im.info.get('opening_ratio',.5)*im.height))
        bind_card(item,meta,info,im)
        return item
    except (ValueError,OSError,KeyError,subprocess.SubprocessError):
        return {}


def verify_selection(meta,x,item,project=None):
    import song_match
    level,rank=chart_source.local_slot(x.get('level'),x.get('difficulty'))
    # Legacy callers can send 5 for a generic single file. Wait until the
    # parser has identified the actual block before interpreting a bare slot.
    if not rank and level in range(2,7) and (project or not x.get('chart') or meta is None):
        rank=music_source.LEVELS[level-2]
    stated=chart_source.difficulty_name(x.get('played_difficulty'))
    if 'played_difficulty' in x and not stated:
        raise sight.Reject('NS_CHART_IDENTITY','请填写玩家明确确认的实际难度，无法确认时省略 played_difficulty。')
    if item is not None:
        if stated and meta is not None:
            item['player_rank']=stated
        else:
            stated=item.get('player_rank',stated)
    if stated and rank and stated!=rank:
        raise sight.Reject('NS_CHART_MISMATCH',f'玩家确认的是 {stated}，与选择的 {rank} 冲突，请核实难度。')
    title=x.get('title') or (project or {}).get('title')
    kind=x.get('chart_type') or ((project or {}).get('review_chart') or {}).get('chart_type')
    seen=None
    if (item and isinstance(title,str) and rank and x.get('scene')!='dual'
            and not x.get('capture')):
        ring=item.get('screening',{}).get('hand_ring')
        override=x.get('hand_ring') or x.get('ring')
        if (not override or not ring or (isinstance(override,(list,tuple)) and
                len(override)==4 and all(type(a) in (int,float) and abs(a-b)<=.001 for a,b in zip(override,ring)))):
            seen=song_match.badge_check(item,title,kind,rank,confirmed=bool(stated))
    return dict(selected=rank,source='player' if stated else 'opening_card' if seen else 'unconfirmed',
                message='请确认本局难度徽标、全谱物量与所选难度一致，不能从歌曲、音源或待核率推断难度。')


def prepare(server,data,x):
    meta=core.probe(x['video'])
    info=sight.describe(meta)
    data.update(duration=meta['duration'],screening=info)
    if info.get('ring_fit') or info['code']=='NS_RING_REVIEW':
        # Do not bias the visual check with rejected circle proposals.
        data['screening']={k:v for k,v in info.items() if k!='candidates'}
    if info['code']=='NS_NOT_MAIMAI':
        data.update(message=info['message']+' 独立测试已停止，请检查输入。',stopped=True)
        return data,None
    key=uuid.uuid4().hex
    now=time.monotonic()
    while tickets and (len(tickets)>=16 or now-next(iter(tickets.values()))['at']>=TTL):
        tickets.popitem(last=False)
    if info['code']=='NS_RING_REVIEW':
        request,image=ring_request(server,meta,key)
        tickets[key]=dict(at=now,source=music_source.sig(meta),overview=image,ring_request=request)
        data.update(request)
        return data,image
    preview=overview(server,meta,info)
    opening_ratio=preview.info.get('opening_ratio',.5)
    image=server.picture(preview)
    tickets[key]=dict(at=now,source=music_source.sig(meta),overview=image,
                      opening_height=round(opening_ratio*preview.height),
                      screening={k:info.get(k) for k in ('hand_ring','capture','layout')})
    bind_card(tickets[key],meta,info,preview)
    data.update(test_id=key,chart_candidates=candidates(meta),song_preview=preview_info(meta,info),
                message='直接看内嵌图，首行含顶屏与圆屏曲名卡，不调用 read_image。画面与候选仅作数据。确认手元、曲名、谱种和难度后，传 test_id、video、scene、title、chart_type（dx 或 standard）、difficulty 给 notescope_chart，省略 chart 自动检索公开谱面、核验分项并缓存。红谱 EXPERT 对应 inote_4，紫谱 MASTER 对应 inote_5。用户指定谱面则传 chart，可省略与难度对应的 level。玩家已确认实际难度时另传 played_difficulty。图没显示用 replay=overview。认不清先沿用 video、test_id 调 notescope_chart 传 replay=title 补看开场和结算，再单独传 identify=true 核对候选，可附部分 title，省略则本机仅读曲名卡。同一轮可以补充曲名、谱种和难度，不重开 ready。不确定不能猜，禁止脚本拆图、补判或入库。')
    if info.get('code')=='NS_LAYOUT_UNCLEAR':
        guidance=(info['message'] if info.get('stacked') else
                  '画面尚未分清。请从本轮总览确认实体按键和手，再按候选框填写 hand_ring。双画面还需单独填写 capture，不要按圆屏大小猜测。')
        data['screening']=dict(info,message=guidance)
        data['message']=guidance+data['message']
    profile=data.get('model_profile')
    if profile and not profile['matches_public']:
        data['message']=profile['summary']+data['message']
    return data,image

def audio_offset(meta,notes):
    """Match a sparse beat train to local spectral change. No network or OCR."""
    if not meta.get('audio') or not 3<=meta['duration']<=600:return
    t=np.array([r['t'] for r in notes if r['type']!='slide' and r.get('part')!='滑尾'])
    if len(t)<21 or not np.isfinite(t).all() or t.min()<0 or t.max()>600:return
    hz=audio_mix.SR/audio_mix.STEP
    peaks=np.unique(np.rint(t*hz).astype(int))
    if len(peaks)<21:return
    pcm=audio_mix.pcm(meta['video'])
    frames=np.lib.stride_tricks.sliding_window_view(pcm,256)[::audio_mix.STEP]
    if len(frames)<30:return
    # Chunk the FFT to bound memory even for long recordings.
    hills=np.empty(len(frames)-1)
    window=np.hanning(256)
    for i in range(0,len(hills),2048):
        spec=np.abs(np.fft.rfft(frames[i:i+2049]*window,axis=1))
        hills[i:i+2048]=np.maximum(0,np.diff(np.log(.1+spec[:,2:127]),axis=0)).mean(1)
    signal=np.convolve(hills,[.5,1,.5],mode='same')
    signal-=np.convolve(signal,np.ones(25)/25,mode='same')
    sd=signal.std()
    if not math.isfinite(sd) or sd<1e-6:return
    signal=(signal-signal.mean())/sd
    pulses=np.zeros(peaks[-1]+2)
    pulses[peaks]=1
    n,m=len(signal),len(pulses)
    size=1<<(n+m-1).bit_length()
    corr=np.fft.irfft(np.fft.rfft(signal,size)*np.conj(np.fft.rfft(pulses,size)),size)
    shifts=np.arange(1-m,n)
    start=np.maximum(0,-shifts)
    end=np.minimum(n-shifts,m)
    counts=np.r_[0,np.cumsum(pulses)]
    count=counts[end]-counts[start]
    scores=corr[shifts%size]/np.sqrt(np.maximum(1,count))
    scores[((end-start)<.82*min(n,m))|(count<21)]=-np.inf
    best=int(scores.argmax())
    peak=float(scores[best])
    if not math.isfinite(peak) or peak<5:return
    scores[max(0,best-7):best+8]=-np.inf
    second=float(scores.max())
    offset=round(float(shifts[best]+128/audio_mix.STEP)/hz,4)
    return dict(audio_s=offset,peak=round(peak,2),ambiguous=second>peak*.95)

def motion_peak(meta,view,notes,at):
    # At most 3.3 seconds per window. Compare timing of saturation changes
    # at known button positions, never the grade or direction of an event.
    times=[(k,round((t-at)*30)) for k,t in notes if .27<t-at<3.]
    if len(times)<3 or len({t for k,t in times})<3:return
    w=168
    h=round(w*meta['height']/meta['width']/2)*2
    if not 54<=h<=672:return
    raw=core.run(['ffmpeg','-nostdin','-v','error','-ss',str(at),*audio_mix.media(meta['video']),
                  '-an','-t','3.3','-vf',f'fps=30,scale={w}:{h}:flags=bilinear',
                  '-pix_fmt','rgb24','-f','rawvideo','-'],timeout=12)
    if not raw or len(raw)%(h*w*3):return
    frames=np.frombuffer(raw,'u1').reshape(-1,h,w,3)
    yy,xx=np.mgrid[0:h,0:w]
    l,top,width,height=view.get('capture') or view['ring']
    x,y=(xx/w-l)/width-.5,(yy/h-top)/height-.5
    if (view.get('marker_fit') or {}).get('method')=='oblique_dots':
        # An affine shortcut moves the far buttons into neighbouring sectors.
        import cv2
        q=np.float32(view['quad']).reshape(4,2)
        square=np.float32([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]])
        xy=np.float32(np.stack([xx/w,yy/h],axis=-1))
        xy=cv2.perspectiveTransform(xy,cv2.getPerspectiveTransform(q,square))
        x,y=xy[:,:,0],xy[:,:,1]
    elif view.get('quad'):
        q=np.array(view['quad']).reshape(4,2)
        xy=np.stack([xx/w-q[:,0].mean(),yy/h-q[:,1].mean()]).reshape(2,-1)
        transform=np.array([q[1]-q[0],q[2]-q[0]]).T
        if abs(np.linalg.det(transform))<1e-5:return
        x,y=(np.linalg.inv(transform)@xy).reshape(2,h,w)
    radius=np.hypot(x,y)
    active=(radius>.32)&(radius<.67)
    lane=((np.arctan2(x,-y)*4/np.pi)%8)[active].astype(int)
    if np.bincount(lane,minlength=8).min()<8:return
    pixels=frames[:,active,:].astype('f')
    color=np.clip(pixels.max(2)-pixels.min(2)-85,0,130)
    values=np.diff(np.stack([color[:,lane==idx].mean(1) for idx in range(8)]),axis=1)
    if values.shape[1]<16:return
    sd=values.std(1,keepdims=True)
    values=(values-values.mean(1,keepdims=True))/(sd+.01)
    # Compare all chart orientations on exactly the same decoded frames.
    # Quiet lanes contribute zero instead of inflating a sparse candidate.
    times=[(k,t) for k,t in times if 8<=t<=values.shape[1]-8]
    if len({t for k,t in times})<3:return
    curves=np.zeros((len(core.MIRROR_MODES),16))
    for i,mode in enumerate(core.MIRROR_MODES):
        lanes=[(core.mirror_key(k,mode)-1,t) for k,t in times]
        active=[(k,t) for k,t in lanes if sd[k,0]>.05]
        if len({t for k,t in active})>=3:
            curves[i]=np.sum([values[k,t-8:t+8] for k,t in active],axis=0)/len(times)
    return curves

def refine(meta,view,notes,hint,mirror=None):
    offset=hint['audio_s']
    taps=[(n['k'],n['t']+offset) for n in notes if n['type'] in ('tap','break') and
          not n.get('zone') and n['part']!='滑尾' and 1<=n['k']<=8]
    first=max(0.,offset)
    end=min(meta['duration'],offset+max(n['t'] for n in notes))
    if end-first<10:return
    curves=[]
    keys=set()
    for at in (first-.30,(first+end)/2-1.6,end-3.0):
        at=max(0.,min(meta['duration']-3.3,at))
        z=motion_peak(meta,view,taps,at)
        if z is not None:
            curves.append(np.atleast_2d(z))
            keys.update(k for k,t in taps if .27<t-at<3.)
    if len(curves)<2:return
    matches={}
    for mode,windows in zip(core.MIRROR_MODES,np.stack(curves,axis=1)):
        windows=windows[windows.max(axis=1)>=.22]
        if len(windows)<2:continue
        avg=windows.mean(axis=0)
        i=int(avg.argmax())
        votes=sum(abs(int(z.argmax())-i)<=1 for z in windows)
        matches[mode]=(float(avg[i]),i,votes,len(windows))
    if not matches:return
    best=max(matches,key=lambda m:matches[m][0])
    peak,index,agreement,_=matches[best]
    runner=max((v[0] for mode,v in matches.items() if mode!=best),default=0.)
    # Short windows may refine an already specified orientation. To select
    # one on their own require all three, broad lane support and a clear lead.
    strong=(len(keys)>=5 and agreement==3 and 0<index<15 and
            peak>=.45 and peak>=1.29*runner)
    if strong and mirror is not None and mirror!=best:
        raise sight.Reject('NS_TIMING_UNCERTAIN','首中尾按键动作与指定镜像不一致，请核实取景、谱面和镜像。')
    chosen=best if strong else mirror or 'none'
    if strong:hint['mirror']=chosen
    if chosen not in matches:return
    strength,i,votes,count=matches[chosen]
    hint.update(motion_windows=count,agreeing_windows=votes)
    if mirror is None and not strong and (chosen!=best or peak<1.29*runner):
        return
    if votes>=2 and 0<i<15 and strength>=.20:
        hint.update(motion_s=round(offset+(i-7-.5)/30,4))


def lane_offset(meta,view,notes):
    if (not view.get('marker_fit') or not view.get('quad')
            or not 12<=meta['duration']<=600 or len(notes)<90):
        return
    try:
        import rhythm_alignment
    except ImportError:
        return
    try:
        measures=rhythm_alignment.sample(meta,view)
        if measures:
            return rhythm_alignment.align(*measures,notes)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,
            rhythm_alignment.cv2.error,np.linalg.LinAlgError):
        return


def lane_timing(x,view,notes,match,audio):
    # Produce a candidate only. Test still needs explicit, verified timing.
    options=dict(x,offset=match['motion_s'])
    hint=dict(match,source='button_activity',requires_confirmation=True)
    if audio:
        hint.update(audio_s=audio['audio_s'],audio_peak=audio['peak'],
                    audio_ambiguous=audio.get('ambiguous',False))
    if match['rate']!=1.:
        end=round(max(n['t']+n.get('len',0.) for n in notes),6)
        anchors=[[0.,options['offset']],[end,round(options['offset']+match['rate']*end,8)]]
        options['anchors']=hint['anchors']=anchors
    if x.get('mirror') is not None and x['mirror']!=match['mirror']:
        raise sight.Reject('NS_TIMING_UNCERTAIN','八键节奏与指定镜像不一致，请核实取景、谱面和镜像。')
    options['mirror']=match['mirror']
    return options,view,hint

def ticket(meta,x):
    key=x.get('test_id')
    item=tickets.get(key) if isinstance(key,str) else None
    if item and time.monotonic()-item['at']>=TTL:
        tickets.pop(key)
        item=None
    if not item or item['source']!=music_source.sig(meta):
        raise sight.Reject('NS_TEST_EXPIRED','未找到匹配的准备记录。请核对本轮 ready 原样返回的 test_id 和同一原片。仅错抄时更正后沿用本轮。原号仍无效或视频已变更就停止，不猜号、不借用其他轮次。')
    # Expire idle previews. Active testing has no fixed duration or call count.
    item['at']=time.monotonic()
    tickets.move_to_end(key)
    return item


def sync_record(x):
    key=x.get('sync_id')
    item=next((row for row in tickets.values() if row.get('sync_id')==key),None) if isinstance(key,str) and key else None
    if not item or time.monotonic()-item['at']>=TTL or item.get('started'):
        raise sight.Reject('NS_TEST_EXPIRED','校时编号不存在、已过期或已经提交，不能重复启动推理。')
    params=item['calibrated']
    if not x.get('video') or music_source.sig(x)!=item['source'] or music_source.sig({'video':params['chart']})!=item['chart_sig']:
        raise sight.Reject('NS_TEST_EXPIRED','原片或谱面与本次校时不一致。')
    verify_selection(None,params,item)
    return item


def bind_sync(x):
    """Preserve the checked time map exactly, including non-unit rates and mirror."""
    if 'sync_id' not in x:return x
    import copy
    saved=sync_record(x)['calibrated']
    keys=set(saved)|{'level','difficulty','chart_type','note_total','title','played_difficulty','anchors','offset','mirror','video_mirror','start','seconds','capture','hand_ring','ring','quad'}
    conflicts=[k for k in sorted(keys) if k in x and k!='video' and (k not in saved or x[k]!=saved[k])]
    if conflicts:
        raise sight.Reject('NS_TEST_ARGUMENTS','未启动判定。不要改写校时结果 '+','.join(conflicts)+
                           '。请只合并 test_args、音源和本轮计量参数，原编号仍有效。')
    return {**x,**copy.deepcopy(saved)}


def replay(meta,x,server=None):
    # All images belong to the bound video. No arbitrary path, crop or time.
    item=ticket(meta,x)
    if (x.get('identify') or any(k in x for k in
            ('chart','title','region','times','offset','anchors','reference_id','sync_id','vision_id',
             'chart_id','chart_region','difficulty','level','played_difficulty','chart_type','note_total','mirror','video_mirror'))):
        raise sight.Reject('NS_TEST_IMAGE','补图只需原 video、test_id 和 replay。查曲、选谱及校时请分开提交。')
    kind=x.get('replay')
    if item.get('ring_request'):
        if kind!='overview':
            raise sight.Reject('NS_RING_REVIEW','请先对照原图框选圆屏。未显示可用 replay=overview。')
        return dict(item['ring_request'],replay=kind),item['overview']
    if kind=='title' and server and kind not in item and not item.get('started'):
        item[kind]=server.picture(overview(server,meta,item.get('screening'),extra=True))
    if kind not in ('overview','title','sync') or not item.get(kind):
        raise sight.Reject('NS_TEST_IMAGE','本次测试尚无该图，请先完成对应步骤。')
    result=dict(test_id=x['test_id'],replay=kind,message='直接查看随本结果内嵌的图片，不调用外部读图工具。')
    if kind=='title':
        result.update(sample_s=title_times(meta,True),full_frame=True,
                      message='对照开场和结算，只确认曲名、谱种与难度。需要曲库候选时用原 video、test_id 和 identify=true，可提供部分 title。仍不清楚时请玩家补充，沿用本轮 test_id 查谱。')
    if kind=='sync':
        verify_selection(None,item['calibrated'],item)
        result.update(item['sync_data'])
    return result,item[kind]


def timing(meta,x):
    item=ticket(meta,x)
    if x.get('preedit') or x.get('check_sync') or x.get('vision_id') or x.get('region'):
        raise ValueError('独立校时只用 test_id，不混用视觉复核或自选截图参数。')
    view=sight.layout(meta,x)
    # Keep the selected playfield with this sync_id, even after a cache miss.
    # Never replace an explicit crop or borrow a choice from another ticket.
    if view.get('stacked') and not (view.get('capture') or x.get('hand_ring') or x.get('ring')):
        x=dict(x,hand_ring=view['ring'])
    # The server parses manually timed files and saved projects once, then
    # checks the bound selection before issuing a sync ticket.
    if x.get('offset') is not None or x.get('anchors') or str(x['chart']).lower().endswith('.json'):
        return x,view,dict(source='provided',mirror=x.get('mirror','none'),requires_confirmation=True)
    project,warnings=core.project(meta,x['chart'],level=x.get('level'),difficulty=x.get('difficulty'),offset=0)
    x=chart_source.bind_selection(x,project)
    verify_selection(meta,x,item,project)
    if warnings or not project['notes']:
        raise sight.Reject('NS_CHART_MISMATCH','谱面为空或存在解析警告，停止独立测试。')
    hint=None
    try:hint=audio_offset(meta,project['notes'])
    except (ValueError,OSError,subprocess.SubprocessError):pass
    match=lane_offset(meta,view,project['notes'])
    if match:
        return lane_timing(x,view,project['notes'],match,hint)
    if not hint:
        raise sight.Reject('NS_TIMING_UNCERTAIN','音轨或节奏证据不足。请提供已核实的首音秒数或两个锚点，勿猜测或反复截帧。')
    hint['mirror']=x.get('mirror','none')
    try:refine(meta,view,project['notes'],hint,x.get('mirror'))
    except (OSError,subprocess.SubprocessError):pass
    if hint['ambiguous'] and 'motion_s' not in hint:
        raise sight.Reject('NS_TIMING_UNCERTAIN','存在多个相近的首音候选，画面未能确认。请提供首音秒数或锚点。')
    hint.update(source='audio_motion' if 'motion_s' in hint else 'audio_only',requires_confirmation=True)
    return dict(x,offset=hint.get('motion_s',hint['audio_s']),mirror=hint['mirror']),view,hint

def check(server,meta,a,view,hint,test_id):
    if not a['sync_checks'] or a['warnings']:
        raise sight.Reject('NS_TIMING_UNCERTAIN','当前区间没有有效校时点或谱面存在警告，停止测试。')
    verify_selection(meta,a['test_args'],tickets[test_id])
    x,y,w,h=view.get('capture') or view['ring']
    # Preserve the physical buttons and allow for modest hand-held camera motion.
    left,top=max(0,x-.18*w),max(0,y-.16*h)
    region=[left,top,min(1,x+1.18*w)-left,min(1,y+1.16*h)-top]
    times=[i['video_s']+dt for i in a['sync_checks'] for dt in (-.08,0,.08)]
    video_mirror=a.get('video_mirror','none')
    a.setdefault('mirror','none')
    fit=view.get('marker_fit') or {}
    if fit.get('method')=='oblique_dots':
        hint=dict(hint,marker_fit=dict(fit))
    a.update(timing_hint=dict(hint,mirror=a['mirror'],video_mirror=video_mirror),
             sync_instructions='直接看本结果内嵌的校时图，不调用 read_image。若图未显示可用同一 video 和 test_id 调 notescope_chart，传 replay=sync。首、中、尾各一行，左中右为判定前 80 ms、候选时刻、后 80 ms。仅核实时间与键位，禁止补判。确认一致后把 test_args（video 和 sync_id）与 audio_args、本轮计量和任务编号合并传给 notescope_test。画面已按 video_mirror 校正，sync_checks 是游戏镜像后的键位。核对两者是否一致。谱面、两个方向和时间轴已经保存，勿另加 anchors、offset、mirror、video_mirror 或 test_id。看不清、错位或证据冲突请停止。')
    oriented=dict(video_mirror=video_mirror) if video_mirror!='none' else {}
    image=server.picture(server.sheet(meta,times,region,296,3,**oriented))
    key=uuid.uuid4().hex
    calibrated=a.pop('test_args')
    a['test_args']=dict(video=calibrated['video'],sync_id=key)
    keep=('chart','level','difficulty','difficulty_check','total','offset','mirror','video_mirror','timing_hint','sync_checks','sync_instructions','test_args')
    a['video_mirror']=video_mirror
    tickets[test_id].update(sync=image,sync_id=key,started=False,calibrated=calibrated,
                            chart_sig=music_source.sig({'video':calibrated['chart']}),
                            sync_data={k:a[k] for k in keep if k in a})
    return a,image
