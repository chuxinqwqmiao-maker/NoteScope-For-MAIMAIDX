"""Focused visual review. Only local score comparisons see the complete timeline."""
import math, shutil
from pathlib import Path
import core, dx_scan as dx, score_review as audit

PAGE = 4
# PAGE controls sheet readability only. Stop when the candidate set is
# exhausted, not after a fixed number of sheets or timeline subdivisions.

def scope(x):
    mode=x.get('review_scope','focused')
    if mode not in ('focused','full'):raise ValueError('review_scope 仅支持 focused 或 full')
    return mode


def setup(j,x,requested=()):
    ids=set(requested)|set(x.get('note_ids',[]))
    allowed={r['i'] for r in j['rows']}
    if any(type(i)!=int for i in ids) or not ids<=allowed:raise ValueError('指定的音符不在当前时段')
    region=x.get('score_region') or j.get('score_region')
    if region:
        if len(region)==8:dx.coords(region,8)
        else:core.box(region)
    j.update(focused=True,chain=bool(x.get("chain")),closed=True,queue=[],at=0,requested=ids,
             verified_ids=set(j.get('verified_ids',())),reviewed_ids=set(),score_region=region,
             local_trace=j.get('trace',[]),manual_points={},pages_sent=0,splits=0,weak_pages=0)
    j.setdefault('first',{})
    if x.get('quad'):j['counter_quad']=x['quad']
    j.setdefault('why',{})
    for r in j['rows']:
        i=r['i']
        j['first'].setdefault(i,dict(noteId=i,grade='UNREVIEWED'))
        j['why'].setdefault(i,[])
    if j.get('engine') and j.get('scan'):
        import local_review
        local_review.screen(j)
    return reconcile(j,dict(action='next' if ids else 'status'))


def timeline(j,x,obs,base):
    """Manual observations and endpoints take priority over automatic plateaus."""
    start,end=j['window']
    growing=audit.gauge.mode(obs.get('score_mode','decrement'))=='accumulate'
    change=growing!=(j.get('observed',{}).get('score_mode')=='accumulate')
    if change and j['manual_points'] and 'checkpoints' not in x:
        raise ValueError('切换显示模式时请用 checkpoints 替换旧检查点')
    manual=j['manual_points'].copy()
    local=[] if change else j['local_trace']
    if 'checkpoints' in x and 'checkpoint' in x:raise ValueError('一次只能追加一点或替换全部检查点')
    if 'checkpoints' in x:
        manual={};local=[]
    previous=-math.inf
    for point in (x['checkpoints'] if 'checkpoints' in x else [x['checkpoint']] if 'checkpoint' in x else []):
        t=point['t']
        if type(t) not in (int,float) or not start<=t<end or t<=previous:
            raise ValueError('检查点应在片段内并按时间严格递增')
        previous=t
        manual[t]=round(audit.check(point['score'])*10000)
    fixed=manual.copy()
    for t,value in [(start,base),(end,obs.get('actual'))]:
        if value is None:continue
        n=round(audit.check(value)*10000)
        if t in fixed and fixed[t]!=n:raise ValueError('起止达成率与同一时间的检查点冲突')
        fixed[t]=n
    anchors=sorted(fixed)
    if growing and any(fixed[a]>fixed[b] for a,b in zip(anchors,anchors[1:])):
        raise ValueError('累加读数不能下降，请核实百分数或用 checkpoints 修正读数')
    if not growing and any(fixed[a]<fixed[b] for a,b in zip(anchors,anchors[1:])):
        raise ValueError('减分显示不能回升，请核实百分数或用 checkpoints 修正读数')
    # Preserve both ends of a plateau. Never let a long OCR run veto a manual point.
    import bisect
    samples={}
    for p in local:
        for t in (p['t'],p['until']):
            if not start<=t<=end:continue
            k=bisect.bisect_left(anchors,t)
            upper=fixed[anchors[k-1]] if k else 1010000
            lower=fixed[anchors[k]] if k<len(anchors) else 0
            if growing:
                lower=fixed[anchors[k-1]] if k else 0
                upper=fixed[anchors[k]] if k<len(anchors) else 1010000
            if lower<=p['value']<=upper:samples[t]=p['value']
    samples.update(fixed)
    sequence=[dict(t=t,until=t,value=n) for t,n in sorted(samples.items())]
    if growing:
        # Preserve the length of a *measured* plateau. Equal readings on
        # either side of glare do not certify anything in the missing span.
        end_by_start={p['t']:p['until'] for p in local
                      if samples.get(p['t'])==samples.get(p['until'])==p['value']}
        runs=[]
        for row in sequence:
            if (runs and row['value']==runs[-1]['value'] and
                    row['t']<=end_by_start.get(runs[-1]['t'],-1)):
                runs[-1]['until']=row['t']
            else:runs.append(row)
        sequence=runs
    trace=audit.stable(sequence,increasing=growing)
    return trace,manual,local


def prepare(j,x):
    import workflow,rim_counter
    obs={**j.get('observed',{}),**{k:x[k] for k in audit.gauge.OPTIONS if k in x}}
    rim_counter.prefer_manual(j,x,obs)
    if x.get('score_mode') and x['score_mode']!=j.get('observed',{}).get('score_mode','decrement') and 'baseline' not in x:
        obs.pop('baseline',None)
    if obs.get('score_source')=='unreadable':obs.pop('actual',None)
    if obs.get('actual') is not None and obs.get('score_source') not in ('top','center','result'):
        raise ValueError('需要提供实读达成率来源，不能使用连击数')
    project=workflow.score_project(j)
    whole=j.get('whole_chart',False)
    first=audit.observed(project,{k:v for k,v in obs.items() if k not in ('counter_points','result_table')},[],whole)
    growing=obs.get('score_mode')=='accumulate'
    trace,manual,local=timeline(j,x,obs,first.get('start_reading',first['baseline']))
    report=audit.observed(project,obs,trace,whole)
    if 'counter_points' in x:j['counter_status']=dict(method='manual',observations=len(obs['counter_points']))
    if ('checkpoints' in x or obs.get('score_mode')!=j.get('observed',{}).get('score_mode')):
        j.pop('local_score_status',None)
    if 'checkpoints' in x:j.setdefault('original_trace',j.get('trace',[]))
    if trace!=j.get('trace',[]):
        changes=[dict(b,frame=round((b['t']-j['window'][0])*dx.FPS),drop=a['value']-b['value'])
                 for a,b in zip(trace,trace[1:]) if b['t']-a['until']<.35]
        if growing:changes=[]
        for r in j['rows']:
            if 'at_frame' in r:r['score_changes']=[b for b in changes if -.08<=b['t']-r['q']<=.26]
    j.update(observed=obs,trace=trace,manual_points=manual,local_trace=local,score_review=report)
    return report


def score_picture(j,times):
    import server
    region=j.get('score_region')
    if region and len(region)==8:
        xs=region[::2];ys=region[1::2]
        region=[min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys)]
    return server.picture(server.sheet(j['m'],times,region,288 if region else 480,len(times)))


def _inference_tiles(j,rows,mr):
    """Reopen remapped frames by PTS and camera, never by their old page number."""
    import calibrate, timeline_frames as timeline
    groups={}
    for r in rows:
        area=tuple(r.get('review_area',j['area']))
        key=(area,tuple(r.get('quad') or ()),bool(r.get('native_page')))
        groups.setdefault(key,[]).append(r)
    for (area,_,native),group in groups.items():
        if not native:
            calibrate.capture(j,mr.frames(j['m'],area,group),group)
            continue
        for batch in timeline.batches(group):
            clips=[dict(r,times=list(r['times'])) for r in batch]
            lo=min(min(r['times']) for r in clips)
            hi=max(max(r['times']) for r in clips)
            window=(max(j['window'][0],lo-.08),min(j['window'][1],hi+.08))
            # The saved perspective belongs to this view. A new motion fit on a
            # fraction of a second would change the location of the evidence.
            sample=dict(j,area=area,scene='dual',temporal_models={},window=window,
                        rows=[dict(clips[0],q=lo),dict(clips[-1],q=hi)])
            with timeline.Sampler(sample,mr) as reader:
                images=reader.frames(j['m'],area,clips)
            if any(abs(t-s)>.002 for r,c in zip(batch,clips) for t,s in zip(r['times'],c['times'])):
                raise ValueError('复核原帧时间与推理记录不符，请使用同一份原片')
            calibrate.capture(j,images,batch)

def materialize(j,rows):
    """Retrieve just the current evidence, reusing an existing review where possible."""
    import calibrate, model_review as mr, miss_review
    todo=[]
    folder=j.get('source_folder')
    for r in rows:
        i=r['i']
        files=[calibrate.tile(j,i,k+1) for k in range(len(r['times']))]
        if folder and 'native_page' not in r:
            for dest in files+[calibrate.tile(j,i,'dx'),calibrate.tile(j,i,'key')]:
                src=Path(folder)/'frames'/dest.name
                if dest==calibrate.tile(j,i,'dx'):src=src.with_suffix('.jpg')
                if not dest.is_file() and src.is_file():shutil.copyfile(src,dest)
        if not all(path.is_file() for path in files):todo.append(r)
    if todo:
        if j.get('inference'):
            _inference_tiles(j,todo,mr)
        else:mr.capture_batch(j,todo)
    miss_review.group(j['rows'])


def counts(j):
    seen=set(j['verified_ids'])
    unresolved=seen.intersection(j.get('pending',()))
    data=dict(review_scope='focused',reviewed=len(j['reviewed_ids']),verified=len(seen),
              total=len(j['rows']),unreviewed=len(j['rows'])-len(seen),marks=len(j['marks'])+len(j.get('unassigned',[])))
    data['review_counts']=dict(confirmed=len(seen)-len(unresolved),pending=len(unresolved),
                               unreviewed=data['unreviewed'],total=data['total'])
    if j.get('screened'):
        import local_review
        data.update(local_screened=j['screened'],local_only=local_review.count(j))
    return data


def page_ids(rows,ids):
    # Keep a whole stack together when possible. Larger groups keep their
    # full chart IDs on every page, even if only part fits on this page.
    members=set(ids)
    chosen=[]
    for r in rows:
        i=r['i']
        if i not in members:continue
        peers=[k for k in r.get('slide',{}).get('stack_ids',()) if k in members] or [i]
        if chosen and len(peers)>PAGE-len(chosen):break
        chosen.extend(peers[:PAGE])
        members.difference_update(peers)
        if len(chosen)>=PAGE:break
    return chosen

def plan(j,report):
    """Choose one operation, without opening or decoding an evidence page."""
    todo=[r for r in j['rows'] if r['i'] not in j['reviewed_ids'] or r['i'] in j.get('retry_ids',())]
    requested=[r['i'] for r in todo if r['i'] in j['requested']]
    if requested:return 'requested',page_ids(todo,requested),None
    # Compare every available local interval first. Errors can cancel later so a
    # single comparison with the final score cannot certify earlier intervals.
    # Prefer a measured counter jump to a broad score-only split containing
    # the same evidence. Keep chronological order for otherwise equal cues.
    for a in audit.review_order(report):
        lo,hi=a.get('observed_window',a['window'])
        candidates=set(a.get('review_ids') or a['note_ids'])
        counter=a.get('source')=='counter'
        if a['observed']>0 and not counter:
            # Broaden for delayed MISS only when plausible, not for every
            # small, precisely located change. Never derive a grade from it.
            if 'min_miss' not in j:
                info=core.summary(j['project'])
                j['min_miss']=min((v[0] for kind in core.KINDS if (v:=core.cost(info,kind,'MISS'))),default=0.)
            candidates.update(r['i'] for r in todo if lo-.4<=r['q']<a['window'][0] and
                (a['observed']+audit.EPS>=j['min_miss'] or r.get('miss_hint')))
        # The score jump can follow a late pad word or precede the chart
        # endpoint of a slide. Expand the review set, never infer its grade.
        if not counter and a['observed']>0:
            candidates.update(r['i'] for r in todo if r.get('kind')=='TOUCH' and lo-.42<=r['q']<a['window'][0])
        candidates.update(r['i'] for r in todo if 'slide' in r and a['window'][1]<r['q']<=hi+(.18 if counter else .38))
        ids=[r['i'] for r in todo if r['i'] in candidates]
        if counter:
            pending=set(a.get('pending_ids',()))
            ids.sort(key=lambda i:i not in pending)
        if not ids:continue
        if not counter and a['observed']>0 and (hi-lo>1 or hi-lo>.36 and len(ids)>PAGE):
            return 'split',[],a
        order=sorted(todo,key=lambda r:r['i'] not in pending) if counter else todo
        return 'verify',page_ids(order,ids),a
    # With no usable score, consider only corroborated local hints. Never
    # enqueue every BREAK, every uncertain ONNX row or every training example.
    if report['status']=='unavailable':
        hints=[r for r in todo if r['i'] not in j['verified_ids'] and
               (r.get('miss_hint') or dx.reasons(r) or
                j.get('inference') and r['i'] in j['marks'])]
        if hints:
            return 'hint',page_ids(todo,[r['i'] for r in hints if r['q']<=hints[0]['q']+.5]),None
    return 'finish',[],None

def reconcile(j,x):
    import workflow,calibrate
    if j.get('cancel') or j.get('stop_file') and Path(j['stop_file']).is_file():
        return dict(state='paused',review_id=j['id'],task_id=j.get('task_id'),stopped=True,
                    instruction='当前任务已停止。保留断点，使用 notescope_task resume 继续。'),None
    if not j['closed']:raise ValueError('先完成当前局部 verify 页')
    action=x.get('action','check')
    if action not in ('status','check','next','finish'):raise ValueError('未知核分操作')
    if x.get('continue_review'):
        raise ValueError('请直接按 next_action 操作，不支持 continue_review。')
    if j.get('score_finished') and action!='finish':
        raise ValueError('本轮已结束，不能继续取图。请按已有结果交付。')
    if 'counter_points' not in x:
        import rim_counter
        rim_counter.attach(j)
    report=prepare(j,x)
    prior=j.get('local_score_status',{})
    retry=(prior.get('method')=='manual' and
           (len(j['manual_points'])>=prior.get('anchors',0)+4 or 'counter_points' in x))
    if (action=='next' and j.get('score_region') and not j.get('local_trace') and
        j.get('task_dir') and len(j['manual_points'])>=8 and (not prior or retry) and
        len(set(''.join(str(v).zfill(4)[-4:] for v in j['manual_points'].values())))==10):
        import score_local
        try:
            score_local.calibrate(j,j['score_region'])
            if j.get('local_trace'):report=prepare(j,{})
        except InterruptedError:raise
        except Exception as exc:
            j['local_score_status']=dict(method='manual',anchors=len(j['manual_points']),reason=str(exc)[:96])
    if any(k in x for k in (*audit.gauge.OPTIONS,'checkpoint','checkpoints')) or action=='finish':
        j.pop('outstanding',None)
    task,ids,segment=plan(j,report)
    missing=report['actual'] is None or report['baseline'] is None
    if 'score_source' in x and x['score_source']=='unreadable':j['checked_endpoints']=True
    if missing and not j.get('checked_endpoints') and task!='requested' and action!='finish':
        task='check'
    if action=='next' and task in ('requested','verify','hint'):
        why={'requested':'用户指定复核','verify':'最早未核分差','hint':'局部视觉线索'}[task]
        j['current_segment']=audit.compact_segment(segment) if segment else None
        page=workflow.reopen(j,ids,why)
        j['pages_sent']+=1
        if task=='hint':j['weak_pages']+=1
        return page
    if action=='next' and task=='split':
        lo,hi=segment['observed_window']
        at=round((lo+hi)/2,5)
        if j.get('last_split')!=(lo,hi):
            pic=score_picture(j,[at])
            j.update(last_split=(lo,hi),outstanding='checkpoint',splits=j['splits']+1)
            return dict(state='need_checkpoint',review_id=j['id'],window=[lo,hi],frame_times=[at],
                        before=segment['before'],after=segment['after'],
                        instruction='按当前显示模式实读达成率。reconcile 传 action=next 和单点 checkpoint={t,score}。看不清请 finish 并反馈。'),pic
        return dict(state='need_checkpoint',review_id=j['id'],frame_times=[at],
                    instruction='此中点图已给出。请追加 checkpoint={t,score}，无法读取时 finish。'),None
    if action=='finish':
        if j['mode_name']=='practice':
            import practice_delivery
            page=practice_delivery.sample_page(j)
            if page:return page
        j['score_finished']=True
    nxt='finish' if action=='finish' or task=='finish' else 'check' if task=='check' else 'next'
    instruction={'check':'reconcile 用 check 读取起止达成率，整曲确认 whole_chart，片段另给 baseline。',
                 'next':'reconcile 用 next 只处理首个未核区段。无需 model_read 或自行截帧。',
                 'finish':'reconcile 用 finish 结束。保留差异提示和未审数量，不再扩展复核。'}[nxt]
    if action=='finish':instruction='如需成片，按原参数用 notescope_render 预览再正式导出，完成后只交付本次输出。禁止改用脚本制作 HTML 或视频。报告分数区间、未核数、首处未解分差及人工复查提示。'
    data=dict(state='score_review',review_id=j['id'],mode=j['mode_name'],**counts(j),pending=len(j['pending']),
              score_review=audit.brief(report),collection=j.get('collection'),next_action='render' if action=='finish' else nxt,
              limited=False,instruction=instruction)
    if action in ('status','finish') or task=='check':
        data['local']=dict(detector=j.get('provider') if j.get('model_id') else None,model_id=j.get('model_id'),
            score_plateaus=len(j.get('local_trace',())),score_ocr=j.get('local_score_status'),scan=bool(j.get('scan')),
            counter_ocr=j.get('counter_status'),
            training='collection_only' if j.get('training') else None,warning=j.get('warning'))
        if not j.get('score_region') and not j.get('local_trace'):
            data['local']['score_warning']='未提供达成率区域，没有自动读分轨迹。仅按需读取局部检查点。'
    unsent=j['requested']-j['reviewed_ids']
    if unsent:data['remaining_requested']=len(unsent)
    if action in ('check','next') and task=='check' and not j.get('checked_endpoints'):
        start,end=j['window']
        times=sorted(set([start,max(start,end-.12),max(start,min(end-.035,j['rows'][-1]['q']+.52))]))
        picture=score_picture(j,times)
        j['checked_endpoints']=True
        j['outstanding']='endpoints'
        data.update(frame_times=times,next_action='next',
                    instruction='reconcile 用 next 传 actual、score_source、whole_chart，片段另给 baseline。0% 起加传 score_mode=accumulate，途中实读值填 checkpoints，勿填入结算。圆屏五档计数填 counter_points，仅报可见列。结算明细按类型填 result_table。末尾看不清传 score_source=unreadable。')
        return data,picture
    return data,None
