"""NoteScope. Independent first pass and visual verification."""
import hashlib,json,math,subprocess,secrets,uuid,time,copy
import slide_review
from collections import OrderedDict
import session_store
from PIL import Image,ImageDraw,ImageFont
import core,sight,server,calibrate,hit_effect,focused
from music_source import sig

sessions=OrderedDict()
checks={}
verified={}
HOST='Codex'
MSG='当前会话无法确认读图能力。请换到能接收工具图片的视觉模型，新开会话重试。不得使用本地 OCR、脚本读图、动作、结算或计数反推。'

def _checkpoint(j):
    return session_store.checkpoint(j)

def reject(msg):raise sight.Reject('NS_VISION_REQUIRED',msg)
def pin():return str(secrets.randbelow(900000)+100000)
def font(size):return ImageFont.load_default(size=size)
def check(x):
    now=time.monotonic()
    if 'code' not in x:
        key=uuid.uuid4().hex
        value=pin()
        im=Image.new('RGB',(520,146),'#231d49')
        d=ImageDraw.Draw(im)
        d.text((24,18),'NoteScope   /   IMAGE CHECK',font=font(24),fill='#6bf7e3')
        d.text((21,47),' '.join(value),font=font(70),fill='white')
        if len(checks)>=12:checks.pop(next(iter(checks)))
        checks[key]=(now,value)
        return dict(check_id=key,instruction='仅从图片读出六位数，用 vision 再传 check_id 和 code。如果看不到图片，立即报告 NS_VISION_REQUIRED 并停止，不能调用脚本或其他识别服务。'),server.picture(im)
    old=checks.pop(x.get('check_id',''),None)
    if not old or now-old[0]>300 or str(x['code']).replace(' ','')!=old[1]:reject(MSG)
    token=uuid.uuid4().hex
    if len(verified)>12:verified.pop(next(iter(verified)))
    verified[token]=now
    return dict(vision_id=token,message='已验证图片回传。新分析从 notescope_ready 开始，改判已有工程才调用 notescope_resume。'),None

def require(x):
    if time.monotonic()-verified.get(x.get('vision_id'),-1e9)>14400:reject('请先用 notescope_vision 测试当前对话能否读图。'+MSG)

def bounds(m,x):
    start=float(x.get('start',0));stop=min(m['duration'],start+float(x.get('seconds',m['duration'])))
    if not 0<=start<stop<=start+1200:raise ValueError('单次时段最长 20 分钟')
    return start,stop

def binding(m,p,view):
    values=(sig(m),p['source_stamp'],p['offset'],p['notes'],view['scene'],view['ring'],view['capture'],view.get('quad'))
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()

def slot(n,centers):
    zone=n.get('zone') or ''
    k=n['k']
    if not k or zone.startswith('C'):return .5,.5,0
    a=((k-(1 if zone[:1] in ('D','E') else .5))*45+180)%360-180
    if centers and not zone:
        return tuple(centers[3*(k-1):3*k])
    r={'B':.184,'E':.259,'D':.36}.get(zone[:1],.348)
    return .5+r*math.sin(math.radians(a)),.5-r*math.cos(math.radians(a)),a

def _source_plane(quad):
    import cv2
    import numpy as np
    return cv2.getPerspectiveTransform(np.float32([[0,0],[1,0],[0,1],[1,1]]),
                                       np.float32(quad).reshape(4,2))


def source_rect(area,u,v,radius,video_mirror,plane=None):
    # Tiles are rectified, but evidence rectangles address the original frame.
    if plane is not None:
        # The plane already includes video_mirror. Bound the rectified tile
        # in source coordinates, not in the old ellipse around the housing.
        import numpy as np
        import cv2
        square=np.float32([[0,0],[1,0],[0,1],[1,1]])
        patch=(square*2-1)*radius+np.float32([u,v])
        points=cv2.perspectiveTransform(patch[None],plane)[0].clip(0.,1.)
        lo=points.min(0)
        size=points.max(0)-lo
        if min(size)>=.001:
            return np.r_[lo,size].tolist()
    l,t,w,h=area
    mask=core.mirror_mask(video_mirror)
    if mask&1:u=1-u
    if mask&2:v=1-v
    ww=2*radius*w;hh=2*radius*h
    return [min(1-ww,max(0,l+(u-radius)*w)),min(1-hh,max(0,t+(v-radius)*h)),ww,hh]

def make_rows(m,p,view,x):
    start,stop=bounds(m,x)
    pts=x.get('centers')
    if pts is not None and (len(pts)!=24 or not all(type(v) in (float,int) and (0<=v<=1 if i%3<2 else -180<=v<=180) for i,v in enumerate(pts))):
        raise ValueError('centers 需要 8 组相对取景框的 x,y,转正角度')
    area=view['capture'] or view['ring']
    video_mirror=view.get('video_mirror','none')
    oblique=(view.get('marker_fit') or {}).get('method')=='oblique_dots'
    plane=_source_plane(view['quad']) if oblique else None
    placed=[]
    for idx,n in enumerate(p['notes'],1):
        q=core.judgement_time(p,n)
        # Keep context beyond the requested cut. A TAP just before the
        # selection can still be visible inside a BREAK's evidence crop.
        if start-.32<=q<stop+.32:
            placed.append((idx,n,q))
    placed.sort(key=lambda a:a[2])
    rows=[]
    for idx,n,q in placed:
        u,v,a=slot(n,pts)
        # All chart positions are shown, including normal notes and hidden labels.
        times=[round(max(start,min(max(start,stop-.035),q+dt)),4) for dt in (-.035,.06,.155)]
        radius=.27 if slide_review.tail(n) else .23 if n.get('zone') or n['type']=='touch' else .205
        rect=source_rect(area,u,v,radius,video_mirror,plane)
        label=n.get('zone') or ('?' if n['type']=='touch' else str(n['k']))
        rows.append(dict(i=idx,q=q,u=u,v=v,a=a,times=times,rect=rect,scale=radius,quad=view.get('quad'),kind=n['type'].upper(),label=label))
    if plane is not None:
        for row in rows:row['oblique']=True
    slide_review.attach(rows,p['notes'])
    # Track same-lane effects across page boundaries. Keep the shorter text window for TAP/BREAK.
    recent={}
    for r in rows:
        if 'slide' in r or r['kind'] not in ('TAP','BREAK','HOLD'):continue
        lane=r['label']
        group=recent[lane]=[v for v in recent.get(lane,[]) if r['q']-v['q']<=.32]
        for v in group:
            cross={v['kind'],r['kind']}=={'TAP','BREAK'} and r['q']-v['q']<=.19
            for a,b in ((v,r),(r,v)):
                other=dict(noteId=b['i'],kind=b['kind'],q=round(b['q'],5),position=lane)
                a.setdefault('nearby',[]).append(other)
                if cross:a.setdefault('rivals',[]).append(other)
        group.append(r)
    rows=[r for r in rows if start<=r['q']<stop]
    if not rows:raise sight.Reject('NS_TIMING_UNCERTAIN','区间内没有可复核的判定时刻，请核对谱面和偏移。')
    return rows

def ambiguous(r,v):
    if not r.get('rivals') or not calibrate.row_loss(r,v['grade']):return False
    # Estimate the hit from the chosen evidence frame; never move a grade to a different note.
    if 'box' in v:
        x,y,X,Y=v['box']
        if abs((x+X)/2-90)>44 or abs((y+Y)/2-70)>36:return True
    # A GREAT visible after the following note can still be the TAP's old text.
    # Require the earlier frame to have been checked for a fresh onset.
    if any(b['q']<r['q'] for b in r['rivals']):
        if not v.get('fresh') or v['frame']==1 or r['times'][0]>=r['q']:return True
    if v['grade']=='MISS' and v['frame']>3:return not v.get('fresh')
    target=r['times'][v['frame']-1]-.06
    return any(abs(b['q']-target)<=abs(r['q']-target)+.035 for b in r['rivals'])

def tile(img,row):
    a=math.radians(row['a']);c=math.cos(a);s=math.sin(a)
    step=img.width*2*row['scale']/180
    x=img.width*row['u'];y=img.height*row['v']
    return img.transform((180,140),Image.Transform.AFFINE,(step*c,-step*s,x-step*(90*c-70*s),step*s,step*c,y-step*(90*s+70*c)),Image.Resampling.BICUBIC)

def frames(m,area,rows,tile_fn=None):
    # Decode in bounded runs, leaving the original tiles unmodified.
    tasks=sorted([(t,r['i'],k,r) for r in rows for k,t in enumerate(r['times'])])
    out={}
    while tasks:
        first=tasks[0][0]
        batch=[]
        while tasks and tasks[0][0]-first<6:batch.append(tasks.pop(0))
        base=max(0,first-.04)
        indexes={}
        for t,i,k,r in batch:indexes.setdefault(max(0,round((t-base)*30)),[]).append((i,k,r))
        cmd=['ffmpeg','-v','error','-nostdin','-ss',str(base),'-protocol_whitelist','file','-i',m['video'],'-an',
             '-vf','fps=30,'+core.focus_filter(m,area,rows[0].get('quad'),720)+',format=rgb24','-frames:v',str(max(indexes)+1),'-f','rawvideo','-']
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
            last=None
            for j in range(max(indexes)+1):
                raw=proc.stdout.read(720*720*3)
                if len(raw)==720*720*3:last=raw
                elif last is None or base+j/30<m['duration']-.085:raise ValueError('视频解码失败，请缩小复核区间')
                if j in indexes:
                    im=Image.frombytes('RGB',(720,720),last)
                    for i,k,r in indexes[j]:out[i,k]=(tile_fn or tile)(im,r)
            if proc.wait(timeout=12):raise ValueError('FFmpeg 退出异常')
    return out

def locate_letters(job, options, net):
    """Distinguish the inner/outer judgement display using position only."""
    from statistics import median
    if options.get('centers') is not None or not net or not getattr(net, 'named', False):
        return
    if stopped(job):
        raise ValueError('NS_TASK_STOPPED')
    rows = [r for r in job['rows'] if r.get('label') in tuple('12345678')
            and 'slide' not in r and r.get('kind') in ('TAP','HOLD','BREAK')]
    if len(rows) < 6:
        return
    def move(r,radius):
        a=math.radians(r['a'])
        return dict(r,u=.5+radius*math.sin(a),v=.5-radius*math.cos(a))
    # The midpoint puts text from either display inside a single detector view.
    # Make no inference from the predicted grade, outcome or the song.
    lo,hi=job['window']
    start=rows[0]['q']
    picks=[]
    for r in rows[:32]:
        if r['q']-start>11.4:
            break
        at=[r['q']+dt for dt in (.025,.115,.205) if lo<=r['q']+dt<hi-.035]
        if at:picks.append(dict(move(r,.29),times=at))
    if len(picks)<6 or len({r['label'] for r in picks})<3:
        return
    # This optional location survey must not prevent the normal reader
    # from processing a difficult-to-seek file or a truncated preview.
    try:
        tiles=frames(job['m'],job['area'],picks)
    except (OSError, ValueError, subprocess.SubprocessError):
        if stopped(job):
            raise ValueError('NS_TASK_STOPPED')
        return
    samples=[]
    for r in picks:
        if stopped(job):
            raise ValueError('NS_TASK_STOPPED')
        centers=[]
        for k in range(len(r['times'])):
            valid=[]
            for hit in net.predict(tiles[r['i'],k]):
                if hit.get('ambiguous') or hit.get('score',0)<.80:
                    continue
                x,y,X,Y=hit['box']
                if (64<X-x<126 and 16<Y-y<69 and abs((x+X)/2-90)<22
                        and min(x,y)>1 and X<179 and Y<139):
                    valid.append((y+Y)/2)
            if len(valid)==1:centers.extend(valid)
        if centers and max(centers)-min(centers)<=10:
            samples.append((r['label'],median(centers)))
    if not samples:
        return
    middle=median(y for _,y in samples)
    agree=[key for key,y in samples if abs(y-middle)<=6]
    if len(agree)<6 or len(set(agree))<3 or len(agree)<.8*len(samples):
        return
    # The nominal glyph center is y=60 in a 180x140 tile. Only change
    # preset for the well-separated inner band, never for noisy middles.
    radius=.235 if 77<=middle<=92 else .348 if 26<=middle<=42 else None
    if radius is None:
        return
    job['letter_layout']=dict(radius=radius,support=len(agree),observed=len(samples),
                              lanes=len(set(agree)),median_y=round(middle,2))
    if radius==.348:
        return
    plane=_source_plane(rows[0]['quad']) if rows[0].get('oblique') else None
    for r in rows:
        changed=move(r,radius)
        u,v=changed['u'],changed['v']
        r.update(u=u,v=v,rect=source_rect(job['area'],u,v,r['scale'],options.get('video_mirror','none'),plane))


def delayed_times(rows,window):
    from pending_review import TOUCH_OFFSETS
    # MISS text often follows the hit window and can stay behind a hand
    # until 400 ms. Never sample past the selected interval.
    start,end=window
    def offsets(r):
        if r.get('kind')=='TOUCH':return TOUCH_OFFSETS[3:]
        if 'slide' in r and r.get('wide_tail'):return (.01,.105,.195,.315,.43)
        return (.19,.25,.31,.37,.43)
    return {r['i']:[round(r['q']+dt,5) for dt in offsets(r)
                    if start<=r['q']+dt<=end-.035] for r in rows}

def late_frames(m,area,rows,window):
    times=delayed_times(rows,window)
    return times,frames(m,area,[dict(r,times=times[r['i']]) for r in rows])

def capture_batch(j,rows):
    from pending_review import TAIL_OFFSETS
    # Decode both sets together, without adding five images per note to
    # the conversation. Only shortlisted evidence appears in verify.
    for r in rows:
        i=r['i']
        # Never retime a saved decision or an image already shown to a reviewer.
        if (r.get('slide',{}).get('shape')=='normal' and not r['slide'].get('stack_ids')
                and j.get('focused') and not j.get('source_folder') and
                i not in j.get('marks',{}) and i not in j.get('reviewed_ids',()) and
                not calibrate.tile(j,i,1).exists() and r['q']+TAIL_OFFSETS[0]>=j['window'][0]):
            r['wide_tail']=True
            r['times']=[round(r['q']+dt,5) for dt in TAIL_OFFSETS[:3]]
    later=delayed_times(rows,j['window'])
    batch=[dict(r,times=r['times'][:3]+later[r['i']]) for r in rows]
    imgs=frames(j['m'],j['area'],batch)
    normal={(i,k):im for (i,k),im in imgs.items() if k<3}
    calibrate.capture(j,normal,rows)
    for r in rows:
        i=r['i']
        samples=[imgs[i,k+3] for k in range(len(later[i]))]
        calibrate.late(j,r,later[i],samples,keep=bool(j.get('current_segment') or i in j.get('requested',())))
    return normal

def page(job):
    if job.get('image') is not None:return job['page'],job['image']
    rows=job['rows'][job['at']:job['at']+30]
    if not rows:return calibrate.next_page(job)
    if job.get('scan') or job.get('engine') or any('slide' in r for r in rows):
        imgs=capture_batch(job,rows)
    else:
        imgs=frames(job['m'],job['area'],rows)
        calibrate.capture(job,imgs,rows)
    im=Image.new('RGB',(1650,58+math.ceil(len(rows)/3)*174),'#191633')
    d=ImageDraw.Draw(im)
    job['pin']=pin()
    d.text((10,6),'READ   '+job['pin'],fill='#fff171',font=font(34))
    d.text((397,12),'1 BEFORE    2 HIT    3 AFTER     /     '+('GRADE TEXT' if job['judge_display']=='text' else 'PINK = GREAT    GREEN = GOOD    FAST / LATE = TIMING'),fill='white',font=font(23))
    for j,r in enumerate(rows):
        x,y=550*(j%3)+4,58+(j//3)*174
        d.rectangle((x,y,x+543,y+26),fill='#423267')
        d.text((x+6,y+2),f"#{r['i']}    {r['q']:.3f}s    {slide_review.caption(r)}    {r['label']}",font=font(20),fill='white')
        for k in range(3):im.paste(imgs[r['i'],k],(x+k*181,y+27))
    job['image']=server.picture(im)
    job['page']=dict(mode=job['mode_name'],review_id=job['id'],state='read',page=1+job['at']//30,pages=math.ceil(len(job['rows'])/30),
        judge_display=job['judge_display'],first=rows[0]['i'],last=rows[-1]['i'],count=len(rows),
        instruction=hit_effect.guide(job['judge_display'])+'逐格读图，每个 #编号后依次为 1、2、3 帧。按 # 编号、键位和时刻核对本颗判定，不能根据 GREAT 文字推断绝赞。只提交清晰掉分。用 model_read 传图中 READ 数字和 marks，疑点填 uncertain。看不到图必须停止。')
    if any('slide' in r for r in rows):
        job['page']['slides']=[dict(noteId=r['i'],**r['slide']) for r in rows if 'slide' in r]
        job['page']['instruction']+=slide_review.GUIDE
    return job['page'],job['image']

def summary(job):
    if job.get('focused'):
        return dict(review_id=job['id'],state='score_review',**focused.counts(job))
    return dict(review_id=job['id'],state='done',reviewed=job['at'],total=len(job['rows']),marks=len(job['marks']),
                uncertain=sorted(job['pending']),notice='render 传 review_id 和相同片源、取景、校时。只导出此次模型逐图确认的记录。未核实不等于全准。')

def start(m,p,x,mode='review'):
    if mode!='test':require(x)
    if mode in ('practice','analyzeByAI'):
        local=mode=='practice' or bool(x.get('scan_id'))
        x=dict(x,training=mode=='practice',pipeline='auto' if local else 'vision')
    if not p['notes']:raise sight.Reject('NS_CHART_REQUIRED','需要核实的谱面和校时信息。')
    view=sight.layout(m,x)
    rows=make_rows(m,p,view,x)
    key=uuid.uuid4().hex
    job=dict(id=key,m=m,rows=rows,at=0,marks={},pending=set(),area=view['capture'] or view['ring'],
             scene=view.get('scene'),source=sig(m),bind=binding(m,p,view),window=bounds(m,x))
    job['host']=HOST
    job.update(mode_name=mode,stamp=p['source_stamp'],reasons={})
    if x.get('judge_model'):job['judge_model']=str(x['judge_model'])
    if x.get('task_id'):
        key=session_store.uid(x['task_id'])
        job['stop_file']=str(session_store.directory(HOST,key)/'pause.json')
        if stopped(job):raise ValueError('NS_TASK_STOPPED')
    if mode=='test':
        import neural
        result=neural.run(job,x,project=p,view=view)
    else:
        job.update(project=p,whole_chart=x.get('scope')=='full')
        calibrate.init(job,x)
        locate_letters(job,x,job.get('engine'))
        if x.get('scan_id'):
            import dx_scan
            dx_scan.attach(job,x['scan_id'])
        result=focused.setup(job,x) if focused.scope(x)=='focused' else page(job)
    remember(job)
    return result

def register_task(job,x):
    job['delegate']=bool(x.get('delegate')) and bool(job.get('focused'))
    return session_store.create(job,job['host'],x.get('task_id'),budget=x.get('token_budget'))

def upgrade(job,x):
    # Older checkpoints predate per-branch metadata. Never recrop a labelled
    # tile or change its coordinate system on upgrade.
    if job['mode_name'] in ('scan','test'):return
    rows=job['rows']
    slide_review.attach(rows,job['project']['notes'])
    for r in rows:
        if 'slide' not in r:continue
        for key in ('at_frame','dx','scan_start','score_changes','rivals','nearby'):r.pop(key,None)
    if job.get('focused') and job.get('limited') and not (job.get('score_finished') and job['mode_name']=='practice'):
        job.update(pages_sent=0,splits=0,weak_pages=0,limited=False,score_finished=False)
    if not job.get('focused') or job.get('score_finished'):return
    if job.get('mode')=='vision' and (job['mode_name']=='practice' or job.get('scan')) and not job.get('model_id'):
        import detector
        before=job.get('signals',{})
        detector.attach(job,dict(pipeline='auto'))
        job['signals']=before
    import score_local
    try:
        prior=job.get('local_trace',[])
        score_local.calibrate(job,x.get('score_region'))
        if job.get('local_trace') and job['local_trace']!=prior:
            # At most one extra look at previously reviewed notes *only*
            # where the more precise local trace reveals a discrepancy.
            report=focused.prepare(job,{})
            retry={i for a in report['conflicts'] for i in a['note_ids']}
            job['retry_ids']=(retry & job['reviewed_ids'])-set(job.get('prior_human',()))-set(job.get('edits',{}))
    except InterruptedError:raise
    except Exception as exc:
        job['local_score_status']=dict(method='manual',reason='自动校准不可用，保留原检查点。'+str(exc)[:100])

def restart(job):
    # Rebuild only the unsubmitted image. Codes are never persisted.
    remember(job)
    if job['mode_name']=='test' and job.get('pending_review'):
        import pending_review
        return pending_review.result(job)
    if job.get('score_finished') or job['mode_name']=='test':
        return dict(state='restored',next_action='render',review_id=job['id'],mode=job['mode_name'],
                    instruction='已恢复核分结果，沿用本任务参数导出。'),None
    if job.get('queue') and not job['closed']:return calibrate.next_page(job)
    if not job.get('focused'):
        if job['at']<len(job['rows']):return page(job)
        return calibrate.next_page(job)
    pending=job.get('outstanding')
    if pending=='checkpoint' and job.get('last_split'):
        lo,hi=job['last_split']
        t=round((lo+hi)/2,5)
        return dict(state='need_checkpoint',review_id=job['id'],window=[lo,hi],frame_times=[t],
                    instruction='仅追加此处实读 checkpoint={t,score}，看不清请 finish。'),focused.score_picture(job,[t])
    if pending=='endpoints':
        job.pop('checked_endpoints',None)
        return focused.reconcile(job,dict(action='check'))
    return focused.reconcile(job,dict(action='status'))

def remember(job):
    sessions.pop(job['id'],None)
    while len(sessions)>=5:
        stale=sessions.popitem(last=False)[1]
        if 'stash' in stale:stale['stash'].cleanup()
    sessions[job['id']]=job

def get(key):
    if key not in sessions:raise ValueError('复核编号失效，请在同一服务进程中复核。')
    j=sessions[key]
    if sig(j['m'])!=j['source']:raise ValueError('原片已经变化，必须重新复核。')
    return j

def stopped(j):
    return session_store.stopped(j)


def record(job,rows,answers,uncertain,*,conflicts=None,protected=()):
    result={}
    pending=set(uncertain)
    if not pending.issubset(rows):raise ValueError('待核编号越界')
    for a in answers:
        idx=a.get('noteId');g=a.get('grade');k=a.get('frame');direction=a.get('direction')
        if type(idx)!=int or idx not in rows or idx in result or idx in pending:raise ValueError('编号越界、重复或与待核冲突')
        r=rows[idx]
        a=slide_review.normalize(r,a)
        g,direction=a['grade'],a.get('direction')
        if g=='UNCERTAIN' and 'slide' in r:
            pending.add(idx)
            continue
        if g not in ('PERFECT','GREAT','GOOD','MISS') or (g=='PERFECT' and not calibrate.row_loss(r,g)):raise ValueError('普通 PERFECT 与星尾 PERFECT 不扣分。绝赞按键须看清 PERFECT，排除 CRITICAL。')
        if direction not in ('FAST','LATE',None):raise ValueError('快慢未看清应省略')
        if type(k)!=int or not 1<=k<=len(r['times']) or (k>3 and (not job.get('verify') or g!='MISS' and not calibrate.extra_word(r,a))):
            raise ValueError('首读只用 F1–3。复核可用已展示的 MISS、TOUCH 和星尾原字补帧。')
        t=r['times'][k-1]
        ev=dict(noteId=idx,t=t,grade=g,observed=g,basis='judge')
        if g=='MISS' and k>3:ev.update(miss_frame=k,memo=f'延迟 MISS · F{k} · {t:.3f}s')
        hit_effect.check_effect(a,job.get('judge_display','auto'))
        if a.get('effect'):
            ev.update(effect=a['effect'],effect_frame=k,memo=hit_effect.memo(a['effect'],k))
        if 'keyframe' in a:
            n=a['keyframe']
            ev.update(keyframe=n,effect_frame=k)
            ev['t']=round(r.get('scan_start',r['q']-r['at_frame']/30)+n/30,5)
            if 'drop_frame' in a:
                ev.update(drop_frame=a['drop_frame'],corroborated=True,memo=f"遮挡复核 · 同键灯及快慢 · 顶屏 F{a['drop_frame']} · 请复查")
            else:ev['memo']=hit_effect.memo(a['effect'],n)+' · DX 关键帧'
        if g=='MISS' and direction:raise ValueError('MISS 不能带快慢方向')
        if direction:ev['direction']=direction
        slide_review.decorate(ev,r,a)
        if 'slide' in r and t<r['q']-.20 and calibrate.extra_word(r,a):
            ev.update(early_word=True)
        for other,old in {**job['marks'],**result}.items():
            if slide_review.confirmed_pair(r,a,other,old['event']):continue
            if other!=idx and (old['event'].get('keyframe')==ev.get('keyframe') if 'keyframe' in ev and 'keyframe' in old['event'] else sight.duplicate_time(old['event']['t'], ev['t'])) and old['rect']==r['rect'] and old['event']['grade']==g and (not direction or not old['event'].get('direction') or direction==old['event']['direction']):
                # An ambiguous mark must not invalidate unrelated decisions
                # in the same VERIFY submission. Never rewrite human votes.
                if conflicts is None or idx in protected and (other not in result or other in protected):
                    raise ValueError('同一位置的判定可能重复，请检查相邻连打。看不清留待核。')
                if other in result and other not in protected:
                    conflicts[other]=f'与 #{idx} 疑似共用一次反馈，需核对同键残留'
                    pending.add(other)
                    del result[other]
                if idx not in protected:
                    conflicts[idx]=f'与 #{other} 疑似共用一次反馈，需核对同键残留'
                    pending.add(idx)
                    break
        if idx not in pending:result[idx]=dict(event=ev,rect=r['rect'],rotation=r['a'])
    return result,pending

def read(x):
    j=get(x['review_id'])
    if stopped(j):raise ValueError('NS_TASK_STOPPED · 当前任务已停止。')
    if j['mode_name']=='test':raise ValueError('独立测试不接收视觉判定')
    if j.get('focused'):raise ValueError('当前是局部核分，请用 notescope_reconcile 的 next，禁止逐页首读。')
    if j['at']==len(j['rows']):return calibrate.next_page(j)
    if 'code' not in x:
        if x.get('marks') or x.get('uncertain'):reject(MSG)
        return page(j)
    if j.get('image') is None or str(x['code']).strip()!=j.get('pin'):reject('不能核对本页图片。'+MSG)
    group={r['i']:r for r in j['rows'][j['at']:j['at']+30]}
    if 'marks' not in x:raise ValueError('看完这一页再提交 marks，没有明确掉分时传空数组。')
    marks,pending=record(j,group,x['marks'],x.get('uncertain',[]))
    j['marks'].update(marks)
    j['pending'].update(pending)
    j['at']+=len(group)
    j.pop('image',None);j.pop('page',None);j.pop('pin',None)
    return page(j)

def star_feedback(p,j,a,b):
    """Keep visual feedback for accepted stars, including hits with no lost score."""
    import detector
    times=[]
    verified=j.get('verified_ids') if j.get('focused') else None
    for row in j['rows']:
        i=row['i']
        note=p['notes'][i-1]
        if note.get('part')!='星头' and not slide_review.tail(note):continue
        if i in j['pending'] or (verified is not None and i not in verified):continue
        decision=j.get('final',{}).get(i,{})
        if decision.get('grade') not in ('NORMAL',*detector.CLASSES):continue
        q=core.judgement_time(p,note)
        if not a<=q<b:continue
        t=decision.get('onset')
        limit=.80 if slide_review.tail(note) and decision.get('source') in ('strip','arrival','ai_pending') else .45
        early=decision.get('source')=='early_strip' and slide_review.early_good(p,i,decision,t)
        if type(t) not in (int,float) or not a<=t<b or not (early or q-.45<=t<=q+limit):t=q
        times.append(dict(noteId=i,t=t))
    return times

def export(m,p,x):
    if x.get('events') or x.get('scan_id'):reject('此版本只接收已核实的判定，不能直接注入事件。')
    p['events']=[]
    for field in ('model_review','score_review','score_trace','supplement','star_feedback'):p.pop(field,None)
    if x.get('mode') in ('test','resume','practice','analyzeByAI') and not p['notes']:raise sight.Reject('NS_CHART_REQUIRED','分析需要谱面')
    if not p['notes'] and x.get('allow_no_chart') and not x.get('review_id'):
        require(x)
        return
    j=get(x.get('review_id'))
    if stopped(j):raise ValueError('NS_TASK_STOPPED · 当前任务已停止，保留断点且未导出。')
    import pending_review
    if pending_review.awaiting(j):
        raise sight.Reject('NS_PENDING_REVIEW','请先用 notescope_pending 继续复核。无法看图可用 action=finish 保留待核。')
    if j['bind']!=binding(m,p,sight.layout(m,x)):raise ValueError('片源、取景、曲谱或偏移与本次模型复核不符。')
    if not j.get('focused') and j['at']!=len(j['rows']):raise ValueError('NS_REVIEW_INCOMPLETE · 尚有未读的谱面页，请继续 model_read，禁止把抽查当成全曲。')
    if not j['closed']:raise sight.Reject('NS_VERIFY_REQUIRED','请先由当前视觉会话自动完成 notescope_verify，再导出。')
    a,b=bounds(m,x)
    if a<j['window'][0]-.0001 or b>j['window'][1]+.0001:raise ValueError('导出范围超过本轮复核窗口')
    if x.get('mode') and x['mode']!=j['mode_name']:raise ValueError('任务模式不符，请检查 review_id')
    if j['mode_name'] in ('test','resume','practice','analyzeByAI') and (a,b)!=j['window']:
        raise ValueError('请按本次分析区间导出，改变区间请重新分析。')
    if j['mode_name']=='test' and any(k in x for k in core.RESULT_FIELDS):
        raise ValueError('独立测试不允许补入结算数据')
    p['star_feedback']=star_feedback(p,j,a,b)
    restarts=sight.confirmed_restarts(j['final']) if j['mode_name']=='test' else {}
    for item in j['marks'].values():
        n=p['notes'][item['event']['noteId']-1]
        if not a<=core.judgement_time(p,n)<b:continue
        e=item['event']
        key=sight.bind_review(m,e,item['rect'],item['rotation'],independent=j['mode_name']=='test',
                              restart=restarts.get(e['noteId']),early=j['final'][e['noteId']].get('early_head') if j['mode_name']=='test' else None)
        p['events'].append(dict(e,evidence_id=key))
    if j['mode_name']=='test':
        import neural
        p['model_review']=neural.summary(j)
        return
    import workflow,score_review
    p['score_review']=workflow.recheck(j)
    p['score_trace']=j.get('trace',[])
    p['model_review']=dict(score_check=score_review.brief(p['score_review']),parent=j.get('parent'),method='local_plus_conversation' if j.get('scan') else 'conversation_vision',judge_display=j['judge_display'],effect_count=calibrate.effect_count(j),mode=j['mode_name'],pending_reasons=j.get('reasons',{}),review_id=j['id'],verified=len(j['final']),model_id=j['model_id'],reviewed=j['at'],window=j['window'],uncertain=sorted(j['pending']))

    if j.get('focused'):
        p['model_review'].update(**focused.counts(j),score_region=j.get('score_region'))
        p['model_review']['unchecked_note_ids']=[r['i'] for r in j['rows'] if r['i'] not in j['verified_ids']]
def stop(review_id,reason='user'):
    j=get(review_id)
    return session_store.cancel(j['host'],j['task_id'],reason)


def cancel_task(host,task_id):
    return session_store.cancel(host,task_id)


def pending(p,start,dur):
    review=p.get('model_review',{})
    job=get(review['review_id']) if review.get('mode')=='test' else None
    hints={r['i']:r['r16_review']['hint'] for r in job['rows']
           if r.get('r16_review',{}).get('hint')} if job else {}
    for idx in review.get('uncertain',[]):
        n=p['notes'][idx-1]
        t=core.judgement_time(p,n)
        reason=review.get('pending_reasons',{}).get(idx,'模型未能核实，未计入掉分')
        if job:reason=job['final'][idx]['reason']
        if idx in hints:reason+='。R16 线索 · '+hints[idx]+'。仍待核，不计分。'
        if start<=t<start+dur:p['events'].append(dict(t=t,noteId=idx,pending=True,memo=reason))
