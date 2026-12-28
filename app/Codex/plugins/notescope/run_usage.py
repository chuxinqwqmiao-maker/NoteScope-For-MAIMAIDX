"""One host turn per /ns invocation. No token estimates and no message logging."""
from collections import OrderedDict
from pathlib import Path
import json, math, os, re, time, uuid
import usage_stages as stages
import legacy_migration

RUNS=OrderedDict()
FIELDS=('input_tokens','output_tokens','cached_input_tokens','cache_write_input_tokens','total_tokens','reasoning_output_tokens')
ENTRY=('notescope_vision','notescope_ready','notescope_test')
KEYS=('review_id','vision_id','check_id','job','scan_id','task_id','test_id','search_id')


def register(server,host):
    name='usage_id' if host=='DSH' else 'thread_id'
    description=('本次 /ns 指令提供的用量 UUID，首个 vision 或 ready 和 test 原样传入' if host=='DSH'
                 else '当前 Codex 线程 UUID，用于读取本轮用量。未提供时优先使用当前工具请求的线程编号，其次用 CODEX_THREAD_ID')
    for tool in server.tools:
        if host in ('Codex','DSH') and tool['name'] in ENTRY+('notescope_task',):
            tool['inputSchema']['properties'][name]=server.s(description)
        if tool['name'] in ('notescope_music_search','notescope_test'):
            tool['inputSchema']['properties']['meter_ref']=server.s('原样带上本轮 ready 返回的计量编号，只用于串联环节，不含判定或时间轴')
        if tool['name']=='notescope_status':
            tool['description']='查询导出进度，独立测试会在本机等待进度。只传 job，running 时仍用同一 job，切勿另调等待工具。完成后仅交付正式导出的 viewer 或 files 和 usage.stages，空值表示未上报。失败时报告错误和任务号，不另做 HTML 或视频。'
            tool['inputSchema']['properties']['wait_seconds']=server.field('integer',
                '默认省略。独立测试由本机等待，任务结束立即返回。只有用户要求立即查看时传 0。',minimum=0,maximum=120)


def begin(host,x):
    run=dict(host=host,start=time.monotonic(),meter=stages.Meter())
    if host=='DSH':
        key=x.get('usage_id')
        if isinstance(key,str) and re.fullmatch(r'[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}',key):
            # Temporary migration-period fallback in legacy_migration.usage_root().
            run.update(key=key,path=legacy_migration.usage_root()/(key+'.json'))
    elif host=='Codex':
        try:
            import codex_usage,server
            run['codex']=codex_usage.begin(x.get('thread_id'),request_thread=server._usage_thread.get(),diagnostics=run)
        except Exception:pass  # Optional metrics must not prevent a review.
    return run


def snapshot(run):
    result={k:None for k in FIELDS}
    result.update(host=run['host'],status='unavailable',elapsed_seconds=round(time.monotonic()-run['start'],3),
                  scope='截至本次工具返回，不含尚未生成的最终答复')
    raw=None
    try:
        if run.get('path'):
            run.pop('messages',None)
            result.update(usage_id=run['key'],final_report=str(run['path']))
            if run['path'].stat().st_size>8192:return result
            raw=json.loads(run['path'].read_text('utf8'))
            run['messages']=stages.messages(raw)
            if isinstance(raw,dict) and isinstance(raw.get('task_id'),str):
                run['policy']={k:raw.get(k) for k in ('task_id','token_budget','full_review','delegate','mode')}
            stamp=raw.get('started_at_ms')
            if type(stamp) in (float,int) and math.isfinite(stamp):
                end=raw.get('finished_at_ms') or time.time()*1000
                if 0<=end-stamp<7*86400000:result['elapsed_seconds']=round((end-stamp)/1000,3)
        elif run.get('codex'):
            import codex_usage
            raw=codex_usage.read(run['codex'])
        if isinstance(raw,dict):
            for name in FIELDS:
                value=raw.get(name)
                if type(value)==int and value>=0:result[name]=value
            if all(result[k] is not None for k in ('input_tokens','output_tokens')):
                partial=run.get('delegated') and run['host']=='Codex' or raw.get('child_usage_partial') or raw.get('status') in ('partial','unavailable') or raw.get('reported_calls')!=raw.get('calls')
                result['status']='partial' if partial else 'snapshot'
                result['total_tokens']=result['input_tokens']+result['output_tokens']
                result['scope']+='。缓存计入输入，推理计入输出'
            elif result['total_tokens'] is not None:result['status']='partial'
    except Exception:pass
    return result


START=('notescope_model_start','notescope_analyze_by_ai','notescope_practice','notescope_resume','notescope_test')
ADVANCE=('notescope_pending','notescope_verify','notescope_reconcile','notescope_model_read')


def linked_run(x):
    # Only IDs explicitly associated with a live NoteScope tool call by
    # Cordis are considered. No search of unrelated threads or log files.
    for field in KEYS:
        value=x.get(field)
        if not isinstance(value,str) or not re.fullmatch(r'[0-9a-fA-F-]{32,36}',value):continue
        # Temporary migration-period fallback in legacy_migration.usage_root().
        ref=legacy_migration.usage_root()/'refs'/(field+'-'+value+'.json')
        try:
            if ref.is_symlink() or ref.stat().st_size>512:continue
            data=json.loads(ref.read_text('utf8'))
            if not 0<=time.time()-data['time']/1000<300:continue
            run=begin('DSH',dict(usage_id=data['usage_id']))
            if not run.get('path') or run['path'].stat().st_size>8192:continue
            meta=json.loads(run['path'].read_text('utf8'))
            if meta.get('status')=='running':return run
        except (KeyError,ValueError,OSError,TypeError):continue

def report(run,usage=None):
    s=dict(usage if usage is not None else snapshot(run))
    meter=run['meter']
    if usage is None:meter.observe(None,s)
    stages.add_rates(s,run)
    return dict(s,**meter.report(s,run.get('messages')))


def share(host,name,x,run):
    """A test's two entry points omit test_id. Keep only the same pinned invocation."""
    token=run.get('codex') if host=='Codex' else run.get('key')
    if token:
        key=(host,'invocation',token)
        if name not in ('notescope_ready','notescope_vision') and key in RUNS:
            return RUNS[key]
    ref=x.get('meter_ref')
    if not token and isinstance(ref,str) and name in ('notescope_music_search','notescope_test'):
        parent=RUNS.get((host,'meter_ref',ref))
        if parent and not parent.get('codex') and not parent.get('key'):
            return parent
        if parent and name=='notescope_music_search':
            # No host identity was supplied. Share local time only, never a policy,
            # budget, turn identifier or permission to read another host snapshot.
            run.update(meter=parent['meter'],time_only=True)
    return run


def dispatch(host,handler,name,x):
    import session_store as store,model_review as mr,dx_scan
    restoring=name=='notescope_task' and x.get('action')=='resume'
    if name=='notescope_task' and not restoring:return handler(name,x)
    # DSH receives the user's suffix from the command meter, never the model.
    # Codex uses the typed field passed by its skill when the suffix is present.
    if host=='DSH' and 'token_budget' in x:
        x=dict(x)
        x.pop('token_budget')
    # Resolve the authoritative task by its in-process IDs. Never let an
    # untrusted task_id override a review belonging to another invocation.
    job=mr.sessions.get(x.get('review_id'))
    scan=dx_scan.jobs.get(x.get('scan_id'))
    task=(job or scan or {}).get('task_id') or x.get('task_id')
    if task and x.get('task_id') and task!=x['task_id']:raise ValueError('任务与复核编号不匹配。')
    run=None
    for k in KEYS:
        if restoring and k!='vision_id':continue
        key=(host,k,x.get(k))
        if isinstance(key[-1],str) and key in RUNS:
            run=RUNS[key]
            break
    if host=='DSH' and not x.get('usage_id'):
        linked=linked_run(x)
        if linked and (not run or run.get('key')!=linked.get('key')):run=share(host,name,x,linked)
    if run is None and (restoring or name in ENTRY+START+('notescope_render','notescope_scan','notescope_music_search','notescope_mix','notescope_chart')):
        run=share(host,name,x,begin(host,x))
    if job and name in ADVANCE+('notescope_render',) and store.stopped(job):
        return dict(task_id=task,review_id=job['id'],state='paused',stopped=True,
                    instruction='任务已暂停。保留断点，等待用户恢复。'),None
    preparing=(name=='notescope_vision' or name=='notescope_ready' and bool(x.get('video'))
               or name=='notescope_chart' and bool(x.get('test_id')))
    check=bool(run and (preparing or name in ADVANCE+START+(
        'notescope_render','notescope_scan','notescope_chart','notescope_music_search','notescope_music_verify') or restoring))
    usage=snapshot(run) if run else None
    key_stage=stages.category(name,x)
    if run and not run.get('time_only'):run['meter'].observe(key_stage,usage)
    if check and host=='DSH' and run.get('key'):
        policy=run.get('policy',{})
        if policy.get('mode') not in (None,'direct') and policy.get('token_budget') is not None:
            x=dict(x,token_budget=store.check_budget(policy['token_budget']))
        if restoring and task:
            doc=store.document(host,task)
            if doc.get('snapshot',{}).get('invocation')==run['key']:
                raise ValueError('同一回合禁止自行恢复或重置上限，请等待用户新的恢复指令。')
        scoped=policy.get('task_id')
        if scoped and task and scoped!=task:raise ValueError('本次用量与任务编号不一致。')
        if preparing:task=task or scoped
        if name in START or name=='notescope_scan' and not x.get('scan_id') or restoring:
            task=task or scoped or run['key']
            x=dict(x,task_id=task)
            if policy:
                if policy['full_review'] is False and x.get('review_scope')=='full':
                    raise ValueError('当前命令未选择 --full-review，请保持 focused。')
                if policy['mode'] in ('analyzeByAI','test') and (name=='notescope_scan' or x.get('scan_id')):
                    raise ValueError('直接视觉和独立测试不合并本地扫描。')
                if policy['delegate'] is False:x.pop('delegate',None)
    if check:
        # Keep one cap across ready → chart, vision → scan → review and render.
        # A fresh resume uses its new vision / invocation, never the old task cap.
        budget=run.get('budget')
        if job and not restoring:
            budget=job.get('budget')
        if 'token_budget' in x:
            requested=store.check_budget(x['token_budget'])
            if budget is not None and requested!=budget:
                raise ValueError('本轮已指定预算，请沿用原值。')
            budget=requested
        if budget is not None:
            run['budget']=budget
            if restoring or name in START or name=='notescope_scan' and not x.get('scan_id'):
                x=dict(x,token_budget=budget)
        total=usage['total_tokens']
        if total is not None and job:job['token_usage']=total
        if budget is not None and total is not None and total>=budget:
            if task and (store.directory(host,task)/'task.json').is_file():
                store.cancel(host,task,'budget')
                if job:store.checkpoint(job)
            return dict(state='paused',review_id=x.get('review_id'),task_id=task,stopped=True,usage=report(run,usage),
                        budget_exhausted=True,budget=budget,consumed=total,
                        instruction='本轮软预算已达。停止发图、子任务和导出，保留已有断点，等待用户明确恢复。'),None
    before=time.monotonic()
    try:
        data,pic=handler(name,x)
    except Exception as exc:
        if run:
            run['meter'].tool(key_stage,time.monotonic()-before)
            try:exc.notescope_usage=report(run)
            except Exception:pass
        raise
    if run:
        is_preview=x.get('preview') or data.get('preview') or run.get('preview',{}).get(data.get('job'))
        render_time=data.get('render_elapsed_seconds') if data.get('state')=='done' and not is_preview else None
        run['meter'].tool(key_stage,time.monotonic()-before,render_time)
        if render_time is not None:
            run['render_metrics']=stages.render_metrics(data)
    if name in ('notescope_ready','notescope_test') or preparing:
        data['local_elapsed_seconds']=round(time.monotonic()-before,3)
    if (restoring or name in START) and usage and usage.get('total_tokens') is None:
        data['usage_warning']=stages.unavailable(run)[1]+(' 无法核对本轮预算。' if run.get('budget') is not None else '')
    import handoff
    if name=='notescope_scan' and not x.get('scan_id'):handoff.prepare(host,data,x)
    current=mr.sessions.get(data.get('review_id') or x.get('review_id'))
    if current and current.get('task_id'):
        data['task_id']=current['task_id']
        if run and run.get('key'):
            current['invocation']=run['key']
        if usage and usage.get('total_tokens') is not None:current['token_usage']=usage['total_tokens']
        if name in ADVANCE+START or restoring or name=='notescope_render' and data.get('state')=='running':
            store.checkpoint(current)
        if name=='notescope_verify' and x.get('decisions'):handoff.invalidate(current)
        data,pic=handoff.route(current,data,pic)
    if run is None:return data,pic
    if data.get('work'):run['delegated']=True
    if name=='notescope_ready' and data.get('test_id'):
        data['meter_ref']=uuid.uuid4().hex
        RUNS[host,'meter_ref',data['meter_ref']]=run
    token=run.get('codex') if host=='Codex' else run.get('key')
    if token and name in ENTRY+('notescope_scan','notescope_resume'):
        key=(host,'invocation',token)
        RUNS[key]=run
        RUNS.move_to_end(key)
    for k in KEYS:
        if isinstance(data.get(k),str):
            key=host,k,data[k]
            RUNS[key]=run
            RUNS.move_to_end(key)
    while len(RUNS)>256:RUNS.popitem(last=False)
    if name=='notescope_render' and data.get('job'):
        run.setdefault('preview',{})[data['job']]=bool(x.get('preview'))
    final=(name in ('notescope_status','notescope_render') and data.get('state') in ('done','failed')
           and not run.get('preview',{}).get(data.get('job')))
    if final or name=='notescope_reconcile' and x.get('action')=='finish' or name=='notescope_test' or data.get('stopped'):
        usage=report(run)
        data['usage']=usage
        if final and data.get('state')=='done' and data.get('folder'):
            file=Path(data['folder'])/'usage.json'
            try:
                snapshots=run.setdefault('exports',{})
                if data['job'] in snapshots:data['usage']=snapshots[data['job']]
                else:
                    with file.open('x',encoding='utf8') as out:json.dump(usage,out,ensure_ascii=False,indent=2)
                    snapshots[data['job']]=usage
                    stages.save_table(file.parent,usage)
                data.setdefault('files',[]).append(str(file))
                table=file.with_name('usage-stages.csv')
                if table.is_file():data['files'].append(str(table))
            except (OSError,ValueError):
                data['usage_warning']='用量快照未能写入工程，仍可查看本次返回值。'
    return data,pic
