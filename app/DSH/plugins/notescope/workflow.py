"""Hybrid review orchestration. Conversation decisions stay separate from local hints."""
import json,uuid,copy,math
import slide_review
from pathlib import Path
import core,dx_scan as dx,score_review as audit,focused

GUIDE="""默认只计量，不设 token 上限。仅当用户在本轮指令末尾明确写 budget:N 时，首次 vision 或 ready、扫描、启动或恢复传 token_budget=N，独立测试的 ready 和 test 均传。直接看 ready 和 chart 内嵌图，不调用 read_image。图未显示时用同一 video、test_id 调 notescope_chart 传 replay=overview 或 sync。曲名不清时先沿用 video、test_id 调 notescope_chart 传 replay=title 补看曲名卡和结算。仍不清楚再单独用 identify=true 查曲库，可传部分 title，省略时仅在本机读曲名卡。候选不作定论，必要时请玩家补充。同名时按曲师、BPM、物量确认后传 chart_id。只有确认地区才指定 chart_region=cn 或 jp。确认后去掉 identify 和 replay，沿用原编号查谱，不重开 ready。省略时不传且不沿用旧限额。每轮仅启动一次。保存返回的 task_id，使用 notescope_task 的 list、status、stop、resume 进行本地管理。恢复前重新 vision 自检，保留任务 UUID，按返回的未完成步骤继续。仅在宿主允许独立上下文时用 delegate=true，遇到 work 只传票据，主会话独占提交，失败时 task fallback 仅领当前 judge 图。遇到 paused 或达到用户指定的 token 预算立即停止扩查。只有用户新指令才可用原 UUID 恢复，不得自发续页。默认 /ns 先 vision、inspect 核实片源、手元、谱面难度、片段与达成率百分比区域。notescope_scan 已知百分比区域必传 score_region，后台本机扫描，同时用 notescope_chart 传 video、title、chart_type、difficulty 联网获取并缓存谱面，再用返回的 chart、level 核验许可音源，依次校正圆屏、音源与 Note 时间、chart preedit。合并就绪 scan_id 到 analyze_by_ai 或 practice。带 scan_id 的分析和 practice 优先本地权重。单独 analyzeByAI 不传 scan_id，直接视觉。默认 focused，scope=full 仅指完整游玩。只按 next_action 行动，先 reconcile check 读取始末百分数，再 next 传 actual、score_source、whole_chart，片段另需 baseline。看到 0% 起加时 scan、reconcile 都传 score_mode=accumulate，以 0+ 累计值核对，不能当作减分。圆屏五档可读时用 counter_points，只报可见列。整曲五行完整结算表用 result_table。计数推断只辅助复核，不能冒充单颗视觉判定。need_checkpoint 只追加一个实读 checkpoint={t,score} 并 next。verify 只审该小段，提交后重算最早分差。看不清或已无候选则 finish 并反馈，禁止重复轮询、手工拆图遍历或自行切换全量。只有用户明确全量复核才 review_scope=full 逐页 model_read 和 verify。resume 接受原工程与用户修订或指定编号，保留首版。导出同时报告未审数、区间、实际分数、首处未解偏差及人工审核提示。最终答复按 finish 或正式导出 status 的 usage.stages 逐环节列输入、缓存、输出、合计 token 及耗时和总计。本地计算单列 0 大模型 token，缺失项写未知，禁止估算。"""
def register(server):
    tool,field,s,arr=server.tool,server.field,server.s,server.arr
    token=s('视觉自检编号')
    layout=dict(hand_ring=arr('实体圆屏框'),capture=arr('内录框'),ring=arr('主圆屏框'))
    for t in server.tools:
        if t['name']=='notescope_chart':
            t['inputSchema']['properties'].update(test_id=s('仅独立测试。传 ready 的 test_id、scene 和曲目信息自动获取谱面或指定 chart、level。返回本地首音候选与内嵌校时图，勿混用 check_sync'),preedit=field('boolean','校时后返回实际布局和 Note 条预编辑图'),scene=s('handcam 或 dual'),quad=arr('透视四角'),cabinet=arr('手元竖框'),**layout)
    checkpoint=field('object',required=['t','score'],additionalProperties=False,properties=dict(t=field('number'),score=field('number')))
    gauge_mode=field('string','递减或 0% 起加，缺省沿用本局已确认模式',enum=list(audit.gauge.MODES))
    counter_point=field('object',required=['t','counts'],additionalProperties=False,
        properties=dict(t=field('number'),counts=field('object',additionalProperties=False,
            properties={g:field('integer',minimum=0) for g in audit.gauge.GRADES})))
    server.tools.extend([
        tool('scan','第 2 步后启动本地后台逐帧扫描，同时查谱对齐。只传 scan_id 查询。没有训练权重仍提供视觉候选。',[],
            **server.V,**server.T,**layout,vision_id=token,scan_id=s('已启动的本地扫描编号'),
            score_region=arr('顶屏或中心百分比归一化矩形。校准过数字网络时用左上右上左下右下四角'),score_mode=gauge_mode,
            key_points=arr('判定线上 1 至 8 键 x,y，共16个归一化坐标'),lamp_points=arr('外圈 1 至 8 键灯 x,y，共16个归一化坐标')),
        tool('reconcile','核分，next 先二分最早分差，need_checkpoint 追加单点，verify 后重算，再 finish。',['review_id'],
            review_id=s('会话复核编号'),action=field('string',enum=['check','next','finish']),actual=field('number','末尾实际达成率，百分数'),
            baseline=field('number','片段起点实读百分数，采用与途中相同的模式'),score_source=field('string',enum=['top','center','result','unreadable']),
            whole_chart=field('boolean','核实覆盖全曲时传 true'),delay=field('number','顶屏显示相对谱面时刻的延迟秒'),
            score_mode=gauge_mode,counter_points=field('array','圆屏上沿实读累计计数，按时刻递增，遮挡列省略',items=counter_point),
            result_table=field('array','结算五行 TAP HOLD SLIDE TOUCH BREAK，每行依次 CP P GREAT GOOD MISS。看不全请省略',
                               items=field('array',items=field('integer',minimum=0))),
            checkpoint=checkpoint,
            checkpoints=field('array','按时间递增的实读百分数，覆盖自动读数',items=checkpoint)),
        tool('resume','从用户修订或独立测试结果打开新的第 6 步 AI 复核，源结果不变。',['video','folder','vision_id'],
            **server.V,review_scope=field('string','默认局部复核',enum=['focused','full'],default='focused'),
            score_region=arr('顶屏或中心百分数区域'),folder=s('完整工程所在文件夹'),vision_id=token,decisions_file=s('用户主动提交的 decisions.json'),note_ids=field('array',items=field('integer')),scan_id=s('可选新扫描编号'))])
    for t in server.tools:
        if t['name'] in ('notescope_model_start','notescope_analyze_by_ai','notescope_practice','notescope_test','notescope_resume','notescope_scan','notescope_task'):
            t['inputSchema']['properties']['task_id']=s('稳定任务 UUID，用于停止和恢复。DSH /ns 自动传入')
        props=t['inputSchema']['properties']
        if 'task_id' in props or t['name'] in ('notescope_ready','notescope_vision'):
            props['token_budget']=field('integer','仅本轮指令末尾显式 budget:N 时传 N，默认不传。按宿主已报告的 token 计量，可能延迟',minimum=1000,maximum=100000000)
        if t['name'] in ('notescope_model_read','notescope_verify'):
            name='marks' if t['name']=='notescope_model_read' else 'decisions'
            props[name]['items']['properties'].update(slide_review.schema(field))
        if t['name'] in ('notescope_practice','notescope_analyze_by_ai','notescope_task','notescope_resume'):
            props['chain']=field('boolean','聚焦模式下提交 verify 后自动重算并返回下一组，保留页数与预算限制')
        if t['name']=='notescope_task':
            props.update(vision_id=token,score_region=arr('恢复时补充顶屏达成率读数框或左上右上左下右下四角，保留原检查点'),role=field('string',enum=['sources','layout','judge']),ticket=s('单次分工票据'))
        if t['name'] in ('notescope_model_start','notescope_analyze_by_ai','notescope_practice','notescope_resume','notescope_scan','notescope_task'):
            props['delegate']=field('boolean','仅有独立上下文时开启，发一次性短任务，默认本会话处理')
        if t['name']=='notescope_scan':
            props.update(title=s('已核实曲名'),difficulty=s('已核实难度'),chart_type=field('string',enum=['dx','standard']),require_music=field('boolean','是否要求混入参考音源'))
        if t['name'] in ('notescope_model_start','notescope_analyze_by_ai','notescope_practice','notescope_test'):
            t['inputSchema']['properties']['cabinet']=arr('预编辑确认的右侧手元框')

def preedit(m,p,x,mix):
    import server,model_review as mr,sight,tempfile
    mr.require(x)
    view=sight.layout(m,x)
    start,stop=mr.bounds(m,x)
    plan=dict(p,**view)
    # No grade claims are carried forward from an input project.
    for name in ('achievement','model_review','score_review','score_trace','combo','max_combo','rank','mix'):plan.pop(name,None)
    plan.update(events=[],window=[start,stop],clip=True,judge_style='lettering',effects=False,theme='circle')
    if x.get('quad'):plan['quad']=x['quad']
    core.enrich(plan)
    at=next((r['q'] for r in mr.make_rows(m,p,view,x) if r['q']>=start),start)
    with tempfile.TemporaryDirectory(prefix='NS-Preedit-') as temp:
        import subprocess as sp,sys
        dest=Path(temp)
        core.save(plan,dest)
        (dest/'job.json').write_text(json.dumps(dict(meta=m,start=at,seconds=stop-at,preview=True,mix=None)),'utf8')
        sp.run([sys.executable,'-B',str(core.HOME/'render.py'),str(dest)],capture_output=True,check=True,timeout=65)
        return dict(state='preedited',window=[start,stop],frame_time=at,layout=view,timing=p.get('timing'),
                    audio='reference_bound' if mix else 'original_only',instruction='核对实际裁切与 Note 条。扫描 ready 后传 scan_id 和相同参数。'),server.picture(dest/'preview.png')

def score_project(j):
    p=dict(j['project'],events=[],window=j['window'],clip=not j.get('whole_chart',False))
    if j.get('parent') and j.get('mode_name')=='analyzeByAI':
        # The assisted child owns its review. Leave the stored test untouched.
        p['model_review']=dict(p.get('model_review',{}),mode='analyzeByAI')
    p['events']=[dict(v['event']) for v in j['marks'].values()]
    p['events']+=list(j.get('unassigned',[]))
    for r in j['rows']:
        if r['i'] in j['pending']:p['events'].append(dict(noteId=r['i'],t=r['q'],pending=True))
    core.enrich(p)
    return p

def recheck(j):
    obs=j.get('observed',{})
    j['score_review']=audit.observed(score_project(j),obs,j.get('trace',[]),j.get('whole_chart',False))
    return j['score_review']

def reopen(j,ids,why):
    import calibrate,model_review as mr
    target=set(ids)
    rows=[r for r in j['rows'] if r['i'] in target]
    if not rows or len(target)!=len(rows):raise ValueError('没有可复核的有效编号')
    if not j.get('inference') and (j.get('focused') or j.get('source_folder')):
        focused.materialize(j,rows)
    j.update(closed=False,queue=rows)
    for r in rows:
        i=r['i']
        if why not in j['why'][i]:j['why'][i].append(why)
    try:
        return calibrate.next_page(j)
    except Exception:
        j.update(closed=True,queue=[])
        j.pop('verify_code',None)
        raise

def midpoint(j,report,window,at):
    import server
    t0,t1=j['window']
    times=[min(t1-.035,max(t0,at+delta)) for delta in (-.08,0,.08)]
    return dict(state='need_checkpoint',review_id=j['id'],score_review=audit.brief(report),
        frame_times=times,window=window,checkpoints=[dict(t=a['t'],score=a['value']/10000) for a in j.get('trace',[])],
        instruction='读取中点百分数，补上起点、终点和此读数，以时间递增的 checkpoints 重新核分。从最早冲突区继续二分。看不清时请人工复查，仍可 finish 并导出。'),server.picture(server.sheet(j['m'],times,None,420,3))

def reconcile(j,x):
    import server,calibrate
    if j['mode_name']=='test':raise ValueError('请通过 resume 另开 AI 复核，不能改变独立推理结果')
    if j.get('focused'):return focused.reconcile(j,x)
    if not j['closed']:raise ValueError('先完成当前 verify 页')
    if 'counter_points' not in x:
        import rim_counter
        rim_counter.attach(j)
    change=x.get('score_mode',j.get('observed',{}).get('score_mode','decrement'))!=j.get('observed',{}).get('score_mode','decrement')
    if 'checkpoint' in x:
        if 'checkpoints' in x:raise ValueError('请只传 checkpoint 或 checkpoints')
        points={} if change else {t:p['value']/10000 for p in j.get('trace',[]) for t in (p['t'],p['until'])}
        points[x['checkpoint']['t']]=x['checkpoint']['score']
        x=dict(x,checkpoints=[dict(t=t,score=v) for t,v in sorted(points.items())])
    obs={**j.get('observed',{}),**{k:x[k] for k in audit.gauge.OPTIONS if k in x}}
    if 'counter_points' not in x:rim_counter.prefer_manual(j,x,obs)
    if change and 'baseline' not in x:obs.pop('baseline',None)
    growing=audit.gauge.mode(obs.get('score_mode','decrement'))=='accumulate'
    if obs.get('score_source')=='unreadable':obs.pop('actual',None)
    if 'actual' in obs and obs.get('score_source') not in ('top','center','result'):raise ValueError('需要提供实读分数来源')
    trace=[] if change else j.get('trace',[])
    if 'checkpoints' in x:
        trace=[]
        previous_t=-math.inf
        for point in x['checkpoints']:
            t=point['t'];n=round(audit.check(point['score'])*10000)
            if (not j['window'][0]<=t<j['window'][1] or previous_t>=t or trace and
                (trace[-1]['value']>n if growing else trace[-1]['value']<n)):
                raise ValueError('检查点应在片段内，时间递增且与达成率显示方向一致')
            previous_t=t
            if trace and trace[-1]['value']==n:trace[-1]['until']=t
            else:trace.append(dict(t=t,until=t,value=n))
    report=audit.observed(score_project(j),obs,trace,j.get('whole_chart',False))
    if 'counter_points' in x:j['counter_status']=dict(method='manual',observations=len(obs['counter_points']))
    if 'checkpoints' in x or change:
        j.setdefault('original_trace',j.get('trace',[]))
        for r in j['rows']:
            if 'at_frame' not in r:continue
            r['score_changes']=[dict(b,frame=round((b['t']-j['window'][0])*dx.FPS),drop=a['value']-b['value'])
                for a,b in zip(trace,trace[1:]) if -.08<=b['t']-r['q']<=.26 and b['t']-a['until']<.35]
    if growing:
        for r in j['rows']:
            if 'score_changes' in r:r['score_changes']=[]
    if trace!=j.get('trace',[]) or obs!=j.get('observed',{}):j['reviewed_segments']=[]
    j.update(observed=obs,trace=trace,score_review=report)
    seen=j.setdefault('reviewed_segments',[])
    def mark(a):
        # Different columns may advance in the same native camera frame.
        return [a['at'],a['grade']] if a.get('source')=='counter' else a['at']
    action=x.get('action','check')
    if action=='next':
        # If only endpoints are readable, narrow the first discrepant
        # half by requesting a new actual observation at its midpoint.
        if report['status']=='mismatch' and not report['conflicts'] and report['baseline'] is not None:
            start,end=j['window']
            lo=trace[-1]['until'] if trace else start
            if end-lo>.5:
                at=(lo+end)/2
                return midpoint(j,report,[lo,end],at)
        for conflict in audit.review_order(report):
            if mark(conflict) in seen:continue
            lo,hi=conflict['window']
            if conflict.get('source')!='counter' and hi-lo>1. and len(conflict['note_ids'])>4:
                return midpoint(j,report,[lo,hi],(lo+hi)/2)
            seen.append(mark(conflict))
            ids=conflict.get('review_ids') or conflict['note_ids']
            if ids:
                j['current_segment']=conflict
                return reopen(j,ids,'分数复核 · 按时间顺序排查')
    if action=='finish':
        j['score_finished']=True
    data=dict(state='score_review',review_id=j['id'],score_review=audit.brief(report),
              checked_segments=seen,remaining=sum(mark(a) not in seen for a in report['conflicts']),
              counter_ocr=j.get('counter_status'),
              collection=j.get('collection'),instruction='只用达成率，排除连击数。查首个差异用 next，再次核对后用 finish。未消除差异随结果提示人工审核。')
    if action!='check':return data,None
    start,end=j['window']
    times=[start,min(end-.035,max(start,core.summary(j['project'])['last']+.52)),max(start,end-.12)]
    if report['first']:
        times.extend(max(start,min(end-.035,report['first']['at']+dt)) for dt in (-.18,0,.18))
    region=j.get('score_region')
    if region and len(region)==8:
        xs=region[::2];ys=region[1::2]
        region=[min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys)]
    data['frame_times']=times
    return data,server.picture(server.sheet(j['m'],times,region,390 if region else 320,3))

def _review_samples(r, old, source, view):
    """Project long model sequences onto the visual review page without changing the export."""
    times=old['times']
    if len(times)<=8:return old
    lo,hi=source['window']
    if (source.get('schema')!='NoteScope/Inference-1' or len(times)>96
            or old['noteId']!=r['i'] or old['kind']!=r['kind'] or old['position']!=r['label']
            or not math.isclose(old['q'],r['q'],rel_tol=0,abs_tol=1e-5)
            or not all(type(t) in (int,float) and lo<=t<hi and abs(t-r['q'])<1.5 for t in times)
            or times!=sorted(times)):
        raise ValueError('连续帧与原谱面、区间或判定时刻不符')
    vote=old['decision']
    frame=vote.get('frame')
    if vote.get('noteId')!=r['i'] or (frame is not None and
            (type(frame)!=int or not 1<=frame<=len(times))):
        raise ValueError('连续帧判定编号无效')
    if vote.get('view')=='handcam':
        side=source.get('sampling',{}).get('dual_review',{})
        quad=side.get('quad') or []
        if (view['scene']!='dual' or side.get('state')!='complete' or
                side.get('area')!=view['ring'] or len(quad)!=8 or
                not all(type(t) in (int,float) and -.3<=t<=1.3 for t in quad)):
            raise ValueError('实体手元复查与原工程取景不符')
        r.update(review_area=core.box(side['area']),quad=quad)
    center=(old.get('sequence') or {}).get('center')
    if center is not None:
        if len(center)!=3 or not (0<=center[0]<=1 and 0<=center[1]<=1 and -180<=center[2]<=180):
            raise ValueError('连续帧判定位置无效')
        r['u'],r['v'],r['a']=center
    r['rect']=list(core.box(old['rect']))
    r['native_page']=source.get('sampling',{}).get('source')=='native_pts'
    # F1–3 are the primary evidence. F4–8 are reserved for delayed MISS.
    # Preserve the exact timestamp of an existing vote, even on a long slide.
    chosen=[]
    targets=[r['q']+dt for dt in (-.035,.06,.155)]
    late=frame and vote['grade']=='MISS' and times[frame-1]>r['q']+.18
    if frame and not late:
        chosen.append(frame)
        targets.remove(min(targets,key=lambda t:abs(t-times[frame-1])))
    for t in targets:
        used={times[k-1] for k in chosen}
        remaining=[k for k in range(1,len(times)+1) if k not in chosen]
        chosen.append(min(remaining,key=lambda k:(times[k-1] in used,abs(times[k-1]-t))))
    chosen.sort()
    more=[frame] if late and frame not in chosen else []
    for dt in (.19,.25,.31,.37,.43):
        used={times[k-1] for k in chosen+more}
        remaining=[k for k in range(chosen[-1]+1,len(times)+1)
                   if times[k-1]>r['q']+.18 and times[k-1] not in used]
        if not remaining or len(more)>=5:break
        more.append(min(remaining,key=lambda k:abs(times[k-1]-r['q']-dt)))
    chosen+=sorted(more)
    mapping={k:index for index,k in enumerate(chosen,1)}
    decision=dict(vote)
    if frame:decision['frame']=mapping[frame]
    if 'track' in vote:decision['track']=[mapping[k] for k in vote['track'] if k in mapping]
    hits=[dict(hit,frame=mapping[hit['frame']]) for hit in old.get('detections',[])
          if hit.get('frame') in mapping]
    return dict(old,times=[times[k-1] for k in chosen],decision=decision,detections=hits)

def resume(x,host):
    import model_review as mr,server,studio,calibrate,sight
    mr.require(x)
    folder=Path(x['folder']).resolve()
    p=core.load_json(folder/'review.notescope.json')
    m=core.probe(x['video'])
    if core.source_stamp(m)!=p['source_stamp']:raise ValueError('复核文件与原片不符')
    inference=p['model_review']['mode']=='test'
    source=core.load_json(folder/('inference.json' if inference else 'calibration.json'))
    if source['source']!=p['source_stamp'] or source['review_id']!=p['model_review']['review_id'] or source['window']!=p['window']:raise ValueError('复核来源、区间或编号不符')
    edits={}
    if x.get('decisions_file'):
        if inference:raise ValueError('独立测试请先指定 note_ids 开启视觉复核')
        edits=studio.revise(copy.deepcopy(source),studio.read(x['decisions_file']))
    view={k:p.get(k) for k in ('ring','capture','scene','quad','cabinet')}
    a,b=p['window'];args=dict(start=a,seconds=b-a,**view)
    if 'centers' in p['model_review']:args['centers']=p['model_review']['centers']
    rows=mr.make_rows(m,p,view,args)
    data={r['noteId']:r for r in source['rows']}
    if len(data)!=len(source['rows']) or set(data)!={r['i'] for r in rows}:raise ValueError('复核数据缺少音符或编号重复')
    key=uuid.uuid4().hex
    j=dict(id=key,m=m,rows=rows,at=len(rows),marks={},pending=set(),area=view['capture'] or view['ring'],source=dx.sig(m),
           bind=mr.binding(m,p,view),window=(a,b),host=host,mode_name='analyzeByAI',stamp=p['source_stamp'],reasons={},
           project=p,first={},why={},trace=p.get('score_trace',[]),whole_chart=not p.get('clip',True),revision=source.get('revision',0)+int(bool(edits)),
           parent=source['review_id'],edits=edits,unassigned=[e for e in p['events'] if not e.get('noteId') and e.get('grade')])
    previous=p.get('score_review',{})
    j['prior_human']={i for i,row in data.items() if row.get('human')}
    if previous:
        j['observed']=dict(score_source=previous['source'],baseline=previous.get('start_reading',previous.get('baseline')),
            whole_chart=previous['whole_chart'],delay=previous.get('delay',.06))
        for field in ('score_mode','counter_points'):
            if field in previous:j['observed'][field]=previous[field]
        if previous.get('board'):j['observed']['result_table']=previous['board']['rows']
    if previous.get('actual') is not None:j['observed']['actual']=previous['actual']
    calibrate.init(j,dict(pipeline='vision',judge_display=source.get('judge_display','auto')))
    if x.get('scan_id'):
        dx.attach(j,x['scan_id'])
        if p.get('score_trace') and previous.get('source') in ('top','center'):
            j['previous_trace']=p['score_trace']
    j.update(source_folder=folder,inference=inference,verified_ids=set(),score_region=x.get('score_region') or j.get('score_region') or p.get('model_review',{}).get('score_region'))
    for r in rows:
        i=r['i'];old=data[i]
        if inference:old=_review_samples(r,old,source,view)
        if not 3<=len(old['times'])<=8:raise ValueError('复核帧数无效')
        r['times']=old['times']
        for key in ('miss_hint','miss_change','slide_hints'):
            if key in old:r[key]=old[key]
        j['effect_hints'][i]=old.get('effect_candidates',{})
        if not x.get('scan_id') and 'at_frame' in old and 'slide' not in r:
            r.update(dx=old.get('dx',{}),scan_start=a,at_frame=old['at_frame'],score_changes=old.get('score_changes',[]))
        v=old['decision']
        j['first'][i]=old.get('first',v)
        if inference or old.get('verified') or i in edits:j['final'][i]=v
        if not inference and old.get('verified'):j['verified_ids'].add(i)
        j['why'][i]=old.get('reasons',[])
        j['signals'][i]=old.get('detections',old.get('model',[]))
        if v['grade']=='UNCERTAIN':j['pending'].add(i)
    for event in p['events']:
        i=event.get('noteId')
        if i and event.get('grade') and not event.get('pending'):
            r=next(r for r in rows if r['i']==i)
            e=dict(event,t=event.get('evidence_time',event['t']))
            if e.get('basis')=='manual_review':
                e.update(origin='manual_review',basis='judge')
            e.setdefault('observed',e['grade'])
            j['marks'][i]=dict(event=e,rect=event.get('evidence_region',r['rect']),rotation=event.get('evidence_rotation',r['a']))
    ids=set(x.get('note_ids',[]))|set(edits)
    j['requested']=set(ids)
    for event in j.get('unassigned',[]):
        if ids.intersection(event.get('candidate_ids',[])):ids.update(event['candidate_ids'])
    mode=focused.scope(x)
    if mode=='full' and not ids:ids={r['i'] for r in rows}
    args.update(hand_ring=view['ring'],chart=str(folder/'review.notescope.json'),scope='full' if not p.get('clip') else 'clip')
    server.bind_audio(j,args,None)
    if p.get('mix'):
        j.update(reuse_mix=str(folder/'NoteScope.mp4'),mix_meta=p['mix'])
        if not Path(j['reuse_mix']).is_file():raise ValueError('原成片缺失，无法保留上一轮混音')
    j['params']['scene']=view['scene']
    if not p.get('clip') and not inference:j['params'].update({k:p[k] for k in core.RESULT_FIELDS if k in p})
    j['review_file']=str(folder/('inference.json' if inference else 'calibration.json'))
    if edits or x.get('decisions_file'):j['decisions_file']=str(Path(x['decisions_file']).resolve())
    if mode=='focused':result=focused.setup(j,x,ids)
    else:
        j.pop('verified_ids',None)
        result=reopen(j,ids,'用户修订或推理复核 · 先核对原帧再确认')
    mr.register_task(j,x)
    mr.remember(j)
    result[0]['task_id']=j['task_id']
    return result
