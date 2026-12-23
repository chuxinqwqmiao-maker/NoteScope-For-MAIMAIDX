"""Local soundtrack alignment and mixing. Time mapping is hand = offset + rate * reference."""
import json, os, sys, subprocess as sp, uuid, tempfile, shutil
from pathlib import Path
import numpy as np
from core import checkfile, run, probe

AUDIO = '.mp4 .m4v .mov .webm .mkv .avi .m4a .aac .flac .mp3 .wav .ogg .opus'
SR=8000
STEP=80

def media(path):
    return ['-protocol_whitelist','file','-i',str(path)]

def audio_info(path):
    f=checkfile(path,AUDIO)
    r=json.loads(run(['ffprobe','-v','error','-select_streams','a:0','-show_streams','-show_format','-of','json',*media(f)]))
    if not r['streams']:raise ValueError('谱面确认视频没有音轨，请更换带声音的文件。')
    s=r['streams'][0]
    dur=float(r['format'].get('duration') or s.get('duration') or 0)
    if not 0<dur<=3600:raise ValueError('参考文件时长无效或超过一小时。')
    return str(f),dur

def pcm(path):
    raw=run(['ffmpeg','-nostdin','-v','error',*media(path),'-map','0:a:0','-vn',
             '-af',f'aresample={SR}:async=1:first_pts=0','-ac','1','-t','600','-f','f32le','-'],timeout=90)
    x=np.frombuffer(raw,dtype='<f4')
    if len(x)<3*SR or not np.isfinite(x).all() or np.max(np.abs(x))<1e-5:
        raise ValueError('声音太短或接近静音，请手动指定两段视频的同一拍。')
    return x

def features(x):
    # Standardise each spectral band to tolerate a distant microphone and loud button noise.
    frames=np.lib.stride_tricks.sliding_window_view(x,256)[::STEP]
    win=np.hanning(256)
    chunks=[]
    for i in range(0,len(frames),2048):
        amp=np.abs(np.fft.rfft(frames[i:i+2048]*win,axis=1))[:,3:123]
        chunks.append(np.log(1e-5+amp.reshape(len(amp),30,4).mean(2)))
    z=np.vstack(chunks)
    z-=z.mean(1,keepdims=True)
    z-=z.mean(0)
    z/=np.maximum(.2,z.std(0))
    z=np.clip(z,-3,3)
    return z/np.maximum(2,np.linalg.norm(z,axis=1,keepdims=True))

def align(x,y):
    a,b=features(x),features(y)
    size=1<<(len(a)+len(b)-2).bit_length()
    score=np.zeros(size//2+1,complex)
    for i in range(a.shape[1]):
        score+=np.fft.rfft(a[:,i],size)*np.conj(np.fft.rfft(b[:,i],size))
    lag=np.arange(1-len(b),len(a))
    overlap=np.minimum(len(a)-lag,len(b))-np.maximum(0,-lag)
    minimum=min(1200,max(220,int(min(len(a),len(b))*.55)))
    val=np.fft.irfft(score,size)[lag]/np.sqrt(overlap*min(len(a),len(b)))
    val[overlap<minimum]=-2
    best=int(np.argmax(val))
    shift=int(lag[best])
    height=val[best]
    other=np.max(val[np.abs(lag-shift)>25],initial=-2)
    if height<.052 or height-other<.018:
        raise ValueError('未找到可靠的共同音乐。请检查曲目版本，或手动指定两边的同一拍。')
    # Refine the 10 ms spectral peak using local phase correlation, checking for drift.
    lo=max(0,-shift*STEP)
    hi=min(len(x)-shift*STEP,len(y))
    windows=[]
    length=min(4*SR,(hi-lo)//2)
    if length<SR:raise ValueError('重合音乐太短，请手动对齐。')
    fft=1<<(2*length-1).bit_length()
    win=np.hanning(length)
    for j in np.linspace(lo,hi-length,9,dtype=int):
        k=j+shift*STEP
        z=np.fft.rfft(x[k:k+length]*win,fft)*np.conj(np.fft.rfft(y[j:j+length]*win,fft))
        cc=np.abs(np.fft.irfft(z/np.maximum(np.abs(z),1e-8),fft))
        near=np.arange(-400,401)
        delta=int(near[np.argmax(cc[near])])
        if cc[delta]>max(.027,7*np.median(cc[near])):
            windows.append(((j+length/2)/SR,delta/SR))
    rate=1.
    correction=0.
    if len(windows)>=3:
        u,v=np.asarray(windows).T
        correction=float(np.median(v))
        if np.ptp(u)>15 and len(windows)>=5:
            slope,intercept=np.polyfit(u,v,1)
            if np.max(np.abs(v-u*slope-intercept))<.006 and abs(slope)<.002:
                rate=1+float(slope)
                correction=float(intercept)
            elif np.ptp(v)>.025:
                raise ValueError('音乐前后不同步，请使用片头和片尾两对同拍时间校时。')
    return round(shift*STEP/SR+correction,6),round(rate,9),round(float(height),4)

def camera_clock(path):
    """Identify a small, nearly linear AAC clock error. Never smooth over an edit."""
    raw=run(['ffprobe','-v','error','-select_streams','a:0','-show_entries',
             'stream=codec_name,sample_rate:packet=pts_time','-of','json',*media(path)])
    data=json.loads(raw)
    stream=data['streams'][0]
    if stream.get('codec_name')!='aac':return
    pts=np.array([float(p['pts_time']) for p in data['packets'] if p.get('pts_time')])
    if len(pts)<400 or abs(pts[0])>.001:return
    t=np.arange(len(pts))*1024/int(stream['sample_rate'])
    rate,offset=np.polyfit(t,pts,1)
    error=float(np.max(np.abs(pts-rate*t-offset)))
    if .00025<abs(rate-1)<.006 and abs(offset)<.02 and error<.02 and np.min(np.diff(pts))>0:
        return dict(rate=round(float(rate),9),offset=round(float(offset),6),max_jitter_ms=round(error*1000,2))

def tonal(x):
    # Centre log magnitudes locally. This suppresses room noise and changing microphone gain.
    frames=np.lib.stride_tricks.sliding_window_view(x,768)[::STEP]
    win=np.hanning(768).astype('f')
    out=[]
    for i in range(0,len(frames),1024):
        a=np.abs(np.fft.rfft(frames[i:i+1024]*win,axis=1))[:,5:353]
        out.append(np.log(.001+a.reshape(len(a),174,2).mean(-1)).astype('f'))
    z=np.vstack(out)
    z-=z.mean(axis=1,keepdims=True)
    z-=z.mean(axis=0,keepdims=True)
    z/=np.maximum(.35,z.std(axis=0))
    np.clip(z,-2.5,2.5,out=z)
    z/=np.maximum(4,np.linalg.norm(z,axis=1,keepdims=True))
    cs=np.cumsum(np.pad(z,((63,62),(0,0)),mode='reflect'),axis=0,dtype='d')
    return z-((cs[125:]-cs[:-125])/125).astype('f')

def room_alignment(x,y):
    """For long, noisy recordings require both an isolated spectral peak and phase agreement."""
    if min(len(x),len(y))<SR*30:raise ValueError('录音过短，无法多段校验')
    a,b=tonal(x),tonal(y)
    size=1<<(len(a)+len(b)-2).bit_length()
    acc=np.zeros(size//2+1,complex)
    for i in range(0,a.shape[1],8):
        acc+=(np.fft.rfft(a[:,i:i+8],size,axis=0)*np.conj(np.fft.rfft(b[:,i:i+8],size,axis=0))).sum(axis=1)
    lag=np.arange(1-len(b),len(a))
    overlap=np.minimum(len(a)-lag,len(b))-np.maximum(0,-lag)
    shared=min(len(a),len(b))
    val=np.fft.irfft(acc)[lag]/np.sqrt(overlap*shared)
    val[overlap<.4*shared]=-2
    k=int(val.argmax())
    best=float(val[k]);other=float(val[np.abs(lag-lag[k])>24].max())
    if best<.008 or best<other*1.20 or best-other<.0016:
        raise ValueError('候选曲目的音乐特征不足或对应多个时间位置')
    shift=int(lag[k])*STEP
    lo=max(0,-shift);hi=min(len(y),len(x)-shift)
    width=min(int(7.9*SR),(hi-lo)//5)
    fft=1<<(2*width-1).bit_length()
    near=np.arange(-1080,1081)
    win=np.hanning(width)
    times=np.linspace(lo,hi-width,23,dtype=int)
    checks=[]
    for j in times:
        k=j+shift
        z=np.fft.rfft(x[k:k+width]*win,fft)*np.conj(np.fft.rfft(y[j:j+width]*win,fft))
        r=np.abs(np.fft.irfft(z/np.maximum(np.abs(z)**.9,1e-7),fft))[near]
        delta=int(near[r.argmax()])
        checks.append(((j+width/2)/SR,delta/SR,float(r.max()/max(1e-9,np.median(r)))))
    u,v,strength=np.asarray(checks).T
    clusters=(np.abs(v[:,None]-v[None,:])<.0035)&(strength[None,:]>6.0)
    keep=clusters[clusters.sum(1).argmax()]
    if keep.sum()<8 or np.max(np.abs(v[keep]))>.032:
        raise ValueError('跨段相位证据不足')
    corrected=float(np.median(v[keep]))
    sections=[]
    for seg in np.array_split(np.arange(len(times)),3):
        ok=seg[keep[seg]]
        if len(ok)<2:raise ValueError('至少一段未找到两处相符的波形')
        j=int(ok[np.argmax(strength[ok])])
        residual=(float(v[j])-corrected)*1000
        sections.append(dict(video_s=round(float(u[j]+shift/SR+corrected),3),
                             residual_ms=round(residual,3),peak_ratio=round(float(strength[j]),3),matches=len(ok)))
    return round(shift/SR+corrected,6),round(best,6),sections

def room_plan(meta,reference,x,y):
    clock=camera_clock(meta['video'])
    if clock:
        raw=run(['ffmpeg','-nostdin','-v','error',*media(meta['video']),'-map','0:a:0','-vn',
                 '-af',f'asetpts=N/SR/TB,aresample={SR}','-ac','1','-t','600','-f','f32le','-'])
        x=np.frombuffer(raw,dtype='<f4')
    delta,sim,sections=room_alignment(x,y)
    rate=clock['rate'] if clock else 1.
    delay=clock['offset'] if clock else 0.
    offset=round(delta*rate+delay,6)
    for row in sections:row['video_s']=round(row['video_s']*rate+delay,3)
    left=max(0.,offset);right=min(meta['duration'],offset+rate*len(y)/SR)
    if right-left<.65*meta['duration']:raise ValueError('跨段校验没有覆盖足够长的原片')
    a,b=(left-offset)/rate,(right-offset)/rate
    return dict(reference=reference,offset=offset,rate=rate,hand_db=0.,music_db=-3.,
                ref_from=a,ref_to=b,method='verified_phase',similarity=sim,sections=sections,
                reference_window=[round(a,4),round(b,4)],camera_clock=clock)

def number(value,low,high):
    if type(value) not in (int,float) or not low<=value<=high:
        raise ValueError(f'混音数值须在 {low:g} 到 {high:g} 之间。')
    return float(value)

def plan(meta,args):
    ref,rd=audio_info(args['reference'])
    if Path(meta['video']).samefile(ref):raise ValueError('请选择另一份谱面确认视频或音源。')
    if meta['duration']>1200:raise ValueError('混音最长支持 20 分钟手元。')
    begin=number(args.get('ref_from',0),0,rd)
    end=number(args.get('ref_to',rd),begin,rd)
    hand=number(args.get('hand_db',0),-60,12)
    music=number(args.get('music_db',-3),-60,12)
    anchors=args.get('audio_anchors')
    rate=1.
    score=None
    if anchors is not None:
        if 'audio_offset' in args or len(anchors) not in (1,2) or any(len(row)!=2 for row in anchors):
            raise ValueError('提供一到两对 [手元秒,参考秒]，不要同时传 audio_offset。')
        points=[(number(h,0,meta['duration']),number(r,0,rd)) for h,r in anchors]
        h,r=points[0]
        if len(points)==2:
            h2,r2=points[1]
            if r2-r<1 or h2-h<1:raise ValueError('两组时间应递增，间隔至少一秒。')
            rate=number((h2-h)/(r2-r),.9,1.1)
        offset=h-r*rate
        method='anchors'
    elif 'audio_offset' in args:
        offset=number(args['audio_offset'],-rd,meta['duration'])
        method='manual'
    else:
        if not meta['audio']:raise ValueError('手元没有原声，请用两边同一拍的时间对齐。')
        if max(rd,meta['duration'])>600:raise ValueError('超过十分钟请用手动对齐。')
        offset,rate,score=align(pcm(meta['video']),pcm(ref))
        method='auto'
    m=dict(reference=ref,offset=round(offset,6),rate=rate,hand_db=hand,music_db=music,
           ref_from=begin,ref_to=end,method=method,similarity=score)
    overlap(m,0,meta['duration'])
    return m

def overlap(m,start,seconds):
    left=max(start,m['offset']+m['ref_from']*m['rate'])
    right=min(start+seconds,m['offset']+m['ref_to']*m['rate'])
    if right-left<.025:raise ValueError('参考音乐与导出区间没有重叠，请检查时间。')
    return left,right

def public(m):
    return {k:v for k,v in m.items() if k!='reference'}

def mix_filter(meta,m,start,seconds):
    left,right=overlap(m,start,seconds)
    rate=m['rate']
    a=max(0,(left-m['offset'])/rate)
    b=(right-m['offset'])/rate
    # Work on the complete source timeline before clipping. Keep each stream stereo.
    prep='aresample=48000:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo'
    fx=[]
    ref=1 if meta['audio'] else 0
    src=f'[{ref}:a:0]{prep},atrim=start={a:.8f}:end={b:.8f},asetpts=PTS-STARTPTS'
    # Small transport-clock differences affect pitch and time together. Correct
    # them with the same resampler as the handcam instead of inserting silence.
    hand_prep=prep
    clock=m.get('camera_clock')
    if clock:
        hz=round(48000/number(clock['rate'],.99,1.01))
        delay=round(48000*number(clock['offset'],-.02,.02))
        pad=f'adelay={delay}S:all=1' if delay>=0 else f'atrim=start_sample={-delay},asetpts=PTS-STARTPTS'
        hand_prep=f'asetpts=N/SR/TB,aresample=48000,asetrate={hz},aresample=48000,{pad},aformat=sample_fmts=fltp:channel_layouts=stereo'
    if abs(rate-1)>1e-8:
        if clock or (m.get('method')=='verified' and abs(rate-1)<.002):
            src+=f',asetrate={round(48000/rate)},aresample=48000'
        else:src+=f',atempo={1/rate:.10f}' 
    fade=min(.025,(right-left)/4)
    src+=f",volume={m['music_db']}dB,afade=t=in:d={fade:.6f},afade=t=out:st={right-left-fade:.7f}:d={fade:.6f}"
    src+=f',adelay={round((left-start)*48000)}S:all=1[ref]'
    fx.append(src)
    final='[ref]'
    if meta['audio']:
        fx.append(f"[0:a:0]{hand_prep},atrim=start={start:.8f}:end={start+seconds:.8f},asetpts=PTS-STARTPTS,volume={m['hand_db']}dB[hand]")
        final='[hand][ref]amix=inputs=2:duration=longest:normalize=0,'
    fx.append(final+f'apad,atrim=duration={seconds:.8f},alimiter=limit=0.94:level=0:latency=1[mix]')
    return ';'.join(fx)

def check_music(m,start,seconds):
    lo,hi=overlap(m,start,seconds)
    ref_start=max(0,(lo-m['offset'])/m['rate'])
    duration=(hi-lo)/m['rate']
    raw=run(['ffmpeg','-nostdin','-v','error',*media(m['reference']),'-map','0:a:0','-vn',
             '-af',f'aresample=8000:async=1:first_pts=0,atrim=start={ref_start}:duration={duration}',
             '-ac','1','-f','f32le','-'],timeout=180)
    x=np.frombuffer(raw,dtype='<f4')
    if not len(x) or not np.isfinite(x).all() or len(x)/SR<duration-.18:
        raise ValueError('NS_AUDIO_UNCERTAIN · 参考文件实际音轨未覆盖所选区间')
    db=20*np.log10(max(1e-10,float(np.sqrt(np.mean(x*x)))))+m['music_db']
    if db< -60:raise ValueError('NS_AUDIO_UNCERTAIN · 选中区间的参考音源接近静音')
    return dict(reference_dbfs=round(float(db),2),window=[lo,hi],offset=m['offset'],rate=m['rate'])

def confirm_mux(mixed,output):
    def packets(p):
        info=json.loads(run(['ffprobe','-v','error','-select_streams','a:0','-show_packets',
                             '-show_entries','packet=data_hash','-show_data_hash','sha256','-of','json',*media(p)]))
        return [r['data_hash'] for r in info.get('packets',[]) if r.get('data_hash')]
    a,b=packets(mixed),packets(output)
    if not b or len(b)<len(a)-2 or b!=a[:len(b)]:
        raise ValueError('NS_AUDIO_MISMATCH · 正式成片未包含预期混音轨。')
    return len(b)

def audio_file(meta,m,start,seconds,dest):
    inputs=media(meta['video']) if meta['audio'] else []
    run(['ffmpeg','-nostdin','-v','error',*inputs,*media(m['reference']),'-filter_complex',
         mix_filter(meta,m,start,seconds),'-map','[mix]','-map_metadata','-1','-c:a','aac',
         '-b:a','256k','-ar','48000','-t',str(seconds),'-n',dest],timeout=240)

def export(meta,m,dest,preview=False,at=None,stop=None):
    start=0.
    dur=meta['duration']
    if preview:
        lo,hi=overlap(m,0,dur)
        start=number(at,0,dur) if at is not None else min(lo+max(0,(hi-lo-10)*.25),max(0,dur-10))
        dur=min(dur-start,10.,(stop if stop is not None else dur)-start)
    with tempfile.TemporaryDirectory(prefix='mix-',dir=dest.parent) as td:
        audio=Path(td)/'audio.m4a'
        temp=Path(td)/'video.mp4'
        audio_file(meta,m,start,dur,audio)
        opts=['ffmpeg','-nostdin','-v','error','-ss',str(start),*media(meta['video']),*media(audio),
              '-map','0:V:0','-map','1:a:0','-c:a','copy','-map_metadata','-1','-map_chapters','-1','-t',str(dur),'-movflags','+faststart']
        copied=False
        if not preview:
            try:
                run(opts+['-c:v','copy','-y',temp],timeout=240)
                copied=True
            except sp.CalledProcessError:pass
        if not copied:
            resize=['-vf',"scale='min(960,iw)':-2:force_divisible_by=2:force_original_aspect_ratio=decrease"] if preview else ['-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2']
            run(opts+resize+['-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-y',temp],timeout=900)
        info=probe(temp)
        if not info['audio'] or abs(info['duration']-dur)>.20:raise ValueError('输出时长或音轨异常，请检查源文件。')
        if dest.exists():raise FileExistsError(dest)
        shutil.move(str(temp),str(dest))
    return dict(file=str(dest),start=start,seconds=dur,video_copied=copied,mix=public(m))

def folder(base):
    root=Path(base)
    if not root.is_absolute() or str(root).startswith(('\\\\','//')):raise ValueError('请指定本地绝对输出目录。')
    d=root/('NoteScope-Mix-'+uuid.uuid4().hex[:10])
    d.mkdir(parents=True)
    return d

def anchors_from_console(meta,args):
    while True:
        line=input('输入同一拍的 手元秒 参考秒，可再加一对末尾时间，如 5.2 2.1 105.2 102.1。回车取消  ').strip()
        if not line:return None
        try:
            values=[float(t) for t in line.split()]
            points=[values[i:i+2] for i in range(0,len(values),2)]
            return plan(meta,dict(args,audio_anchors=points))
        except ValueError as exc:print('请检查时间。',exc)

def interactive(meta,base,optional=False,identity=None):
    import music_source as src
    import sight
    identity=identity or {}
    if optional and input('回车自动查找音乐，N 只保留现场声  ').strip().lower()=='n':return None
    layout=sight.describe(meta)
    if layout['code']!='OK':
        print(layout['code'],'无法确认舞萌手元。');return None
    print('自动检索只向检索服务发出曲目信息，不上传你的手元。')
    hint=identity.get('title','')
    if hint=='舞萌 DX':hint=''
    title=input('请确认曲名，回车使用 '+(hint or '未知')+'  ').strip() or hint
    kind=input('谱种 DX 或 SD  ').strip().upper()
    ans=input('难度，例如 MASTER、Re:MASTER  ').strip()
    level=next((s for s in src.LEVELS if src.slug(s)==src.slug(ans)),None)
    if not title or kind not in ('DX','SD') or not level:print('信息不足，保留原声。');return None
    query=dict(title=title,chart_type='dx' if kind=='DX' else 'standard',difficulty=level)
    if identity.get('notes'):query['note_total']=len(identity['notes'])
    result=src.search(meta,query)
    for error in result['diagnostics']:print(error)
    ids=[e['id'] for e in result['candidates']]
    for i in range(0,len(ids),4):
        match=src.verify(dict(search_id=result['search_id'],candidate_ids=ids[i:i+4]))
        if match['matched']:break
    else:print('未确认匹配音源，保留现场声。');return None
    m=src.resolve(meta,match)
    print('已通过分段核对',m['source']['url'],m['reference_window'])
    ref=m['reference']
    args=dict(reference=ref)
    d=folder(base)
    at=None
    while True:
        print(f"参考音乐偏移 {m['offset']:+.3f} 秒  原声 {m['hand_db']:+g} dB  音乐 {m['music_db']:+g} dB")
        dest=d/('试听-'+uuid.uuid4().hex[:6]+'.mp4')
        result=export(meta,m,dest,True,at)
        print(f"试听起点 {result['start']:.3f} 秒",dest,flush=True)
        if os.name=='nt' and not os.getenv('NOTESCOPE_TEST'):
            try:os.startfile(dest)
            except OSError:print('请手动打开上面的试听文件。')
        print('回车确认，N 取消，M 手动对齐，T 截取参考音轨，P 更换试听位置。')
        while True:
            action=input('也可输入 延后毫秒 音乐dB 原声dB，例如 -60 -3 0  ').strip().lower()
            if not action:return m
            if action=='n':return None
            try:
                if action=='p':
                    pos=number(float(input('试听起点（手元秒）  ')),0,meta['duration'])
                    overlap(m,pos,min(10,meta['duration']-pos))
                    at=pos
                    break
                if action=='m':
                    updated=anchors_from_console(meta,args)
                    if not updated:continue
                    edited=dict(updated,hand_db=m['hand_db'],music_db=m['music_db'],ref_from=m['ref_from'],ref_to=m['ref_to'])
                elif action=='t':
                    rd=audio_info(ref)[1]
                    a,b=map(float,input('保留参考视频中的起止秒，例如 3.2 118.5  ').split())
                    edited=dict(m,ref_from=number(a,0,rd),ref_to=number(b,0,rd))
                else:
                    delta,music,hand=map(float,action.split())
                    edited=dict(m,offset=m['offset']+number(delta,-3600000,3600000)/1000,
                                music_db=number(music,-60,12),hand_db=number(hand,-60,12),method='adjusted')
                overlap(edited,0,meta['duration'])
                m=edited
                if at is not None:
                    try:overlap(m,at,10)
                    except ValueError:at=None
                break
            except ValueError as exc:print('请核对输入。',exc)

if __name__=='__main__':
    try:
        print('NoteScope · 给手元补音乐，保留原画面和按键声')
        meta=probe(input('拖入手元视频，再回车  ').strip().strip('"'))
        root=Path(meta['video']).parent
        m=interactive(meta,root)
        if m:
            out=folder(root)/'NoteScope-Mix.mp4'
            export(meta,m,out)
            print('完成，已另存为',out)
    except (KeyboardInterrupt,EOFError):print('已取消')
    except sp.CalledProcessError as exc:sys.exit('音视频处理失败。'+exc.stderr.decode('utf8','replace')[:350])
    except Exception as exc:sys.exit('未完成。'+str(exc)[:350])
