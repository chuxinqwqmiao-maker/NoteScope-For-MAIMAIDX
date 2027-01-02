"""Restartable, per-host NoteScope task records. Persist only bounded JSON and evidence."""
import contextlib, hashlib, json, os, shutil, tempfile, time, uuid
from pathlib import Path

import legacy_migration

SCHEMA='NoteScope/Task-2'
_ACTIVE={'running','paused','ready','failed'}
MAP_FIELDS='marks reasons first final why effect_hints signals edits prior_ai'.split()
SET_FIELDS='pending retry_ids requested verified_ids reviewed_ids applied_edits prior_human'.split()
FIELDS="""id m rows at area source bind window host mode_name stamp project whole_chart
judge_display mode model_id warning training closed trace score_region original_trace
observed parent revision source_folder inference unassigned prior_trace previous_trace
focused local_trace pages_sent splits weak_pages current_segment segment_history counter_status counter_quad
checked_endpoints last_split limited score_finished collection params soundtrack sample_page sample_error sample_status practice_output
ref_id local_ref require_music audio_file_id reuse_mix mix_meta reviewed_segments
miss_cost user_labels invocation provider local_score_status chain screened""".split()
FIELDS += "destination pending_review sampling temporal_models scene task_id task_run_id budget token_usage paused completed delegate outstanding decisions_file review_file judge_model".split()


def uid(value):
    try:key=str(uuid.UUID(value))
    except (ValueError,TypeError,AttributeError):raise ValueError('需要有效的 NoteScope 任务 UUID') from None
    if key!=value.lower() or not value.isascii():raise ValueError('请原样使用带连字符的 UUID')
    return key


def root(host):
    return legacy_migration.tasks_root(host)


def directory(host,task_id,*,migrate=True):
    key=uid(task_id)
    base=root(host)
    path=base/key
    if path.resolve().parent!=base or path.is_symlink():raise ValueError('任务目录无效')
    if not (path/'task.json').is_file():
        # Temporary migration-period fallback; remove with legacy_migration.py later.
        if migrate:legacy_migration.migrate_task(host,key)
        if not (path/'task.json').is_file():
            # A running legacy task stays in its old directory; resume or stop it
            # there, and migrate it once it has a pause marker.
            legacy=legacy_migration.locate_task(host,key)
            if legacy is not None and legacy.resolve()!=path.resolve():
                return legacy
    return path


def atomic(path,raw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent,prefix='.ns-',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        for attempt in range(5):
            try:os.replace(name,path);break
            except PermissionError:
                if attempt==4:raise
                time.sleep(.025)
    finally:Path(name).unlink(missing_ok=True)


def save(path,data):
    atomic(path,json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8'))


def read(path):
    path=Path(path)
    if path.stat().st_size>64*1024*1024:raise ValueError('断点文件超过安全大小')
    return json.loads(path.read_text('utf-8'))


@contextlib.contextmanager
def lock(folder):
    with (folder/'task.lock').open('a+b') as handle:
        if not handle.tell():handle.write(b'0');handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_LOCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX)
        except OSError as exc:raise ValueError('该任务正在提交结果，请等待当前操作完成。') from exc
        yield


def fingerprint(path):
    f=Path(path)
    if not f.is_file():raise ValueError('本地谱面或复核输入已移走，请恢复原路径')
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda:stream.read(262144),b''):h.update(chunk)
    return h.hexdigest()


def input_files(job):
    params=job.get('params',{})
    files={}
    for k in ('chart','decisions_file','review_file'):
        value=params.get(k) or job.get(k)
        if value:
            f=Path(value).resolve()
            files[str(f)]=fingerprint(f)
    return files


def signature(meta):
    import core,music_source
    video=music_source.sig(meta)
    return dict(video=list(video) if isinstance(video,tuple) else video,stamp=core.source_stamp(meta))


def default_budget(host):
    # The host may count tokens even when the user did not request a limit.
    return None


def task_budget(host,requested,previous=None):
    # A checkpoint describes an earlier invocation. A new command always opts in afresh.
    return check_budget(requested) if requested is not None else None


def check_budget(value):
    if type(value)!=int or not 1000<=value<=100_000_000:
        raise ValueError('token_budget 应为 1000 至 100000000 的整数')
    return value


def document(host,key):
    folder=directory(host,key)
    return _document(folder,host,key)


def _document(folder,host,key):
    path=folder/'task.json'
    if not path.is_file() or path.is_symlink():raise ValueError('没有找到本地 NoteScope 断点。')
    d=read(path)
    if d.get('host')!=host or d.get('schema')!=SCHEMA or d.get('task_id')!=uid(key):
        raise ValueError('断点版本或归属不符。')
    return d


def public(doc,folder):
    keys=('task_id','review_id','mode','state','run_id','saved_reviews','current_page','pages_sent',
          'scan_id','progress','frames','budget','consumed','updated_epoch','output','error','next_action','collection','delivery','job','score_review')
    data={k:doc[k] for k in keys if k in doc}
    data.update(doc.get('snapshot',{}).get('destination',{}))
    if doc.get('mode')=='practice' and data['state']=='completed' and data.get('output'):
        video=Path(data['output'])/'NoteScope.mp4'
        try:
            if video.is_file() and video.stat().st_size:data['video_file']=str(video)
            else:data['video_missing']=True
        except OSError:data['video_missing']=True
    if data['state']!='completed' and (folder/'pause.json').is_file():
        data['state']='paused'
        try:data['pause_reason']=read(folder/'pause.json').get('reason')
        except (ValueError,OSError,AttributeError):pass
    # The host can report more requests after the last MCP call, e.g.
    # cancellation by the local budget watcher. Expose that final counter.
    key=doc.get('snapshot',{}).get('invocation')
    if doc.get('host')=='DSH' and key:
        try:
            # Temporary migration-period read fallback for old usage files.
            path=legacy_migration.find_usage(uid(key)+'.json')
            if path is not None and not path.is_symlink() and path.stat().st_size<=8192:
                meter=read(path)
                if meter.get('task_id')==doc['task_id'] and type(meter.get('total_tokens'))==int and meter['total_tokens']>=data.get('consumed',0):
                    data.update(consumed=meter['total_tokens'],usage_status=meter.get('status'),
                                usage={k:meter.get(k) for k in ('input_tokens','output_tokens','cached_input_tokens','total_tokens','elapsed_seconds')})
        except (ValueError,TypeError,OSError):pass
    # Old task snapshots used zero as the placeholder for an absent reading.
    if not data.get('consumed') and not data.get('usage'):
        data.update(consumed=None,usage_status='unavailable')
    return dict(data,folder=str(folder))


def assert_inputs(doc,meta):
    if doc['signature']!=signature(meta):raise ValueError('原视频内容或时间轴已变化，未加载断点。')
    for path,digest in doc.get('files',{}).items():
        if fingerprint(path)!=digest:raise ValueError('谱面或复核输入已变化，未套用旧标注。')
    for path,identity in doc.get('media',{}).items():
        import music_source
        if not Path(path).is_file() or list(music_source.sig(dict(video=path)))!=identity:
            raise ValueError('绑定音源或原成片已变化，请重新核验。')


def paths(j,folder):
    j.update(task_dir=str(folder),stop_file=str(folder/'pause.json'),paused=False,completed=False)
    j.pop('cancel',None)


def stale(j):
    if not j.get('task_id'):return False
    folder=Path(j['task_dir'])
    return (folder/'run').read_text('ascii')!=str(j['task_run_id'])


def stopped(j):
    return bool(j.get('cancel') or j.get('stop_file') and
        (Path(j['stop_file']).exists() or j.get('task_dir') and stale(j)))


def next_action(j):
    if j.get('completed'):return 'done'
    if j['mode_name']=='scan':return 'merge' if j['scan']['state']=='ready' else 'scan'
    if j.get('export_job'):return 'status'
    import pending_review
    if pending_review.awaiting(j):return 'pending_review'
    if j.get('score_finished') or j['mode_name']=='test':return 'render'
    if j.get('queue') and not j.get('closed'):return 'verify'
    if not j.get('focused') and j['at']<len(j['rows']):return 'model_read'
    return j.get('outstanding') or 'reconcile'


def score_summary(report):
    # Keep task listings small, including for charts with thousands of notes.
    return {k:report[k] for k in ('status','source','actual','predicted','needs_human','pending') if k in report}


def _commit(j,folder,doc):
    # Single atomic record: summary and payload always refer to the same revision.
    scan=j.get('scan') or {}
    scanning=j['mode_name']=='scan'
    state=scan['state'] if scanning else 'running'
    if j.get('completed'):state='completed'
    elif (folder/'pause.json').exists():state='paused'
    doc.update(review_id=None if scanning else j['id'],mode=j['mode_name'],state=state,
               updated_epoch=time.time(),run_id=j['task_run_id'],budget=j['budget'],consumed=j['token_usage'],
               saved_reviews=len(j.get('verified_ids',j.get('final',{}))),current_page=len(j.get('queue',[])),
               pages_sent=j.get('pages_sent',0),scan_id=scan.get('id'),next_action=next_action(j),
               snapshot=freeze(j,folder))
    if scanning:doc.update(progress=scan.get('progress',0),frames=len(scan.get('frames',())),error=scan.get('error'))
    if j.get('output'):doc.update(output=j['output'])
    if j.get('export_job'):doc['job']=j['export_job']
    else:doc.pop('job',None)
    if j.get('collection'):doc['collection']=j['collection']
    if j['mode_name']=='practice':
        if j.get('score_finished') and j.get('score_review'):
            doc['score_review']=score_summary(j['score_review'])
        if j.get('export_error') and state!='paused':
            doc.update(state='failed',delivery='failed',next_action='resume',error=j['export_error'][:500])
        elif doc.get('delivery')=='failed' and not j.get('export_job'):
            doc.pop('error',None)
            doc.pop('delivery',None)
    save(folder/'task.json',doc)
    return public(doc,folder)


def checkpoint(job):
    if not job.get('task_id'):return
    # The live snapshot still references its working directory. In particular,
    # a budget pause writes pause.json just before this final checkpoint.
    folder=directory(job['host'],job['task_id'],migrate=False)
    if job.get('task_dir') and Path(job['task_dir']).resolve()!=folder.resolve():
        raise ValueError('旧任务已失效，请使用恢复后返回的编号。')
    with lock(folder):
        doc=_document(folder,job['host'],job['task_id'])
        if doc['run_id']!=job['task_run_id'] or doc['mode']!=job['mode_name'] or doc['snapshot']['id']!=job['id']:
            raise ValueError('旧任务已失效，请使用恢复后返回的编号。')
        if doc['state']=='completed' or doc.get('delivery')=='failed':
            return public(doc,folder)
        if job['mode_name']!='scan':
            assert_inputs(doc,job['m'])
        return _commit(job,folder,doc)


def create(job,host,task_id=None,*,budget=None,invocation=None):
    import music_source
    scan=job.get('scan') or {}
    key=uid(task_id or scan.get('task_id') or str(uuid.uuid4()))
    if scan.get('task_id') and key!=scan['task_id']:raise ValueError('复核任务与扫描任务编号不一致。')
    folder=directory(host,key)
    folder.mkdir(parents=True,exist_ok=True)
    with lock(folder):
        doc=dict(schema=SCHEMA,task_id=key,host=host,created=time.time(),signature=signature(job['m']),
                 run_id=1,video_path=str(Path(job['m']['video']).resolve()))
        if (folder/'task.json').exists():
            doc=document(host,key)
            fallback=doc['state']=='failed' and not scan and job['mode_name'] in ('analyzeByAI','practice','resume')
            if doc['mode']!='scan' or job['mode_name']=='scan' or not fallback and (
                    doc['scan_id']!=scan.get('id') or doc['state']!='ready' or doc['run_id']!=scan.get('task_run_id')):
                raise ValueError('该任务已存在或扫描尚未就绪，请检查编号或使用 resume。')
            assert_inputs(doc,job['m'])
        if (folder/'pause.json').exists():raise ValueError('任务已停止，未开始复核。')
        paths(job,folder)
        job.update(host=host,task_id=key,task_run_id=doc['run_id'],token_usage=doc.get('consumed',0),
                   budget=task_budget(host,budget),
                   invocation=invocation)
        # Keep only the authorized temporary audio needed to re-create the mix.
        if job.get('audio_owner') and job.get('soundtrack'):
            src=Path(job['soundtrack']['reference'])
            dest=folder/('music'+src.suffix)
            if src.resolve()!=dest.resolve():shutil.copyfile(src,dest)
            job['soundtrack']=dict(job['soundtrack'],reference=str(dest))
            job['audio_file_id']=music_source.sig(dict(video=str(dest)))
        doc['files']=input_files(job)
        doc['media']={str(p):list(music_source.sig(dict(video=str(p)))) for p in
                      ((job.get('soundtrack') or {}).get('reference'),job.get('reuse_mix')) if p}
        atomic(folder/'run',str(job['task_run_id']).encode('ascii'))
        return _commit(job,folder,doc)


def cancel(host,task_id,reason='user'):
    folder=directory(host,task_id)
    doc=document(host,task_id)
    if doc['state']!='completed':
        save(folder/'pause.json',dict(task_id=doc['task_id'],run_id=doc['run_id'],reason=str(reason)[:80],time=time.time()))
    return public(doc,folder)


def scan_folder(host,task_id):
    folder=directory(host,task_id)/'scan'
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def status(host,task_id):
    key=uid(task_id)
    # During the migration period, read old and new locations without moving them.
    folder=legacy_migration.locate_task(host,key)
    if folder is None:raise ValueError('没有找到本地 NoteScope 断点。')
    return public(_document(folder,host,key),folder)


def list_recent(host,limit=8):
    # Stat first. Task snapshots include all note traces and can be several MiB each.
    limit=max(1,min(20,int(limit)))
    choices={}
    order=0
    for base in legacy_migration.task_roots(host):
        if not base.is_dir():continue
        for f in base.glob('*/task.json'):
            try:
                if f.parent.is_symlink() or f.is_symlink():continue
                key=uid(f.parent.name)
                stamp=f.stat().st_mtime_ns
                choices.setdefault(key,[]).append((stamp,-order,f.parent))
                order+=1
            except (OSError,ValueError):continue
    # Rank by the newest possible time, but prefer a valid entry in the current
    # root even when an older-format duplicate has a later modification time.
    found=[]
    for key,options in sorted(choices.items(),key=lambda pair:max(pair[1])[:2],reverse=True):
        if len(found)==limit and max(options)[:2]<=found[-1][:2]:
            break
        for stamp,rank,folder in options:
            try:
                data=public(_document(folder,host,key),folder)
            except (OSError,ValueError,KeyError,TypeError,AttributeError):
                continue
            found.append((stamp,rank,data))
            found.sort(reverse=True)
            del found[limit:]
            break
    return [entry[2] for entry in found]


def _pending_snapshot(state):
    """Older readers index a fixed set of omitted reasons, even on resume."""
    groups = state.get("omitted", {})
    if not groups.get("no_eligible_pair"):
        return state
    groups = dict(groups)
    detail = groups.pop("no_eligible_pair")
    groups["insufficient_frames"] = list(dict.fromkeys([*groups.get("insufficient_frames", []), *detail]))
    return dict(state, omitted=groups, ineligible_frame_pairs=list(detail))


def _pending_restore(state):
    """An older reader may have skipped additional notes before it paused again."""
    if "ineligible_frame_pairs" not in state:
        return state
    state = dict(state)
    detail = set(state.pop("ineligible_frame_pairs"))
    groups = state["omitted"] = dict(state.get("omitted", {}))
    fallback = groups.pop("insufficient_frames", [])
    # Only refine existing omissions. Never change who is in the queue.
    insufficient = [i for i in fallback if i not in detail]
    conflicts = [i for i in fallback if i in detail]
    if insufficient:
        groups["insufficient_frames"] = insufficient
    if conflicts:
        groups["no_eligible_pair"] = list(dict.fromkeys([*groups.get("no_eligible_pair", []), *conflicts]))
    return state


def freeze(job,folder):
    import dx_scan
    out={k:job[k] for k in FIELDS+MAP_FIELDS if k in job}
    if out.get('pending_review'):
        out['pending_review']=_pending_snapshot(out['pending_review'])
    for k in SET_FIELDS:
        if k in job:out[k]=sorted(job[k])
    for k in ('source_folder',):
        if k in out:out[k]=str(out[k])
    if 'stash' in job:
        stash=job['stash']
        if not isinstance(stash,Evidence):
            target=Evidence(folder)
            src=Path(stash.name)
            for f in src.iterdir():
                if f.is_file():
                    dest=Path(target.name)/f.name
                    if not dest.exists():
                        shutil.copyfile(f,dest)
            job['stash']=target
            stash.cleanup()
        out['stash']=str(folder/'frames')
    if 'queue' in job:out['queue']=[r['i'] if isinstance(r,dict) else int(r) for r in job['queue']]
    out['manual_points']=[[t,v] for t,v in job.get('manual_points',{}).items()]
    if job.get('scan'):
        scan=job['scan']
        out['scan']=dx_scan.descriptor(scan)
    out['task_id']=job['task_id']
    out['task_run_id']=job.get('task_run_id',1)
    return out


class Evidence:
    def __init__(self,folder):
        self.name=str(folder/'frames')
        Path(self.name).mkdir(exist_ok=True)
    def cleanup(self):pass


def thaw(snapshot,folder,host):
    import dx_scan
    j=dict(snapshot)
    if j.get('pending_review'):
        j['pending_review']=_pending_restore(j['pending_review'])
    if j['host']!=host:raise ValueError('请选择创建断点的客户端。')
    for k in MAP_FIELDS:
        if k in j:j[k]={int(i):v for i,v in j[k].items()}
    for k in SET_FIELDS:
        if k in j:j[k]=set(j[k])
    for k in ('window','last_split','source','audio_file_id'):
        if isinstance(j.get(k),list):j[k]=tuple(j[k])
    j['manual_points']={float(t):int(v) for t,v in j.get('manual_points',[])}
    if 'source_folder' in j:j['source_folder']=Path(j['source_folder'])
    if 'queue' in j:
        rows={r['i']:r for r in j['rows']}
        j['queue']=[rows[i] for i in j['queue']]
    paths(j,folder)
    if j.get('scan'):
        j['scan']=dx_scan.restore_descriptor(j['scan'])
    if j['mode_name']=='scan':return j
    j.update(stash=Evidence(folder),engine=None,restarted=True)
    if j.get('model_id') and j.get('mode') in ('auto','compare') and (j.get('focused') or j['at']<len(j['rows'])):
        import detector
        net=detector.Detector(Path(j.get('judge_model') or detector.default_path()))
        if net.model_id!=j['model_id']:raise ValueError('权重已变更，不能混用复核结果。')
        net.selective=j['mode']=='auto'
        j.update(engine=net,provider=net.provider)
    return j


def restore(host,task_id,meta=None,*,budget=None,invocation=None,output_dir=None):
    folder=directory(host,task_id)
    with lock(folder):
        doc=document(host,task_id)
        if doc['state'] not in _ACTIVE:raise ValueError('此任务已完成，请使用已有的导出结果。')
        if meta is None:
            import core
            meta=core.probe(doc['video_path'])
        assert_inputs(doc,meta)
        state=doc['snapshot']
        if state['task_id']!=doc['task_id'] or state['task_run_id']!=doc['run_id'] or state['m']['video']!=meta['video']:
            raise ValueError('任务、原片或运行代次不一致。')
        # Reject an unusable destination before changing the run generation.
        import export_dir
        destination=export_dir.select(output_dir,previous=export_dir.saved(state))
        j=thaw(state,folder,host)
        j['destination']=destination
        if j['mode_name']=='test' and j.get('closed'):
            # Reconcile old first-pass marks before committing the resumed
            # run. Preserve the original AI queue, progress and 8% decision.
            import neural
            neural.guard_contact_overlap(j)
        j.update(task_run_id=doc['run_id']+1,invocation=invocation,token_usage=0,
                 budget=task_budget(host,budget))
        if j['mode_name']=='scan':
            j['scan'].update(state='running',progress=0,frames=[])
        atomic(folder/'run',str(j['task_run_id']).encode('ascii'))
        (folder/'pause.json').unlink(missing_ok=True)
        if doc.get('delivery')=='failed':
            doc.pop('error',None)
            doc.pop('delivery',None)
        _commit(j,folder,doc)
        return j


def fail_export(host,task_id,run_id,error):
    folder=directory(host,task_id)
    with lock(folder):
        doc=document(host,task_id)
        if (doc['mode']=='scan' or doc['run_id']!=run_id or doc['state'] in ('completed','paused') or doc.get('delivery')=='failed'
                or (folder/'pause.json').exists()):return
        doc.update(state='failed',delivery='failed',next_action='resume',
                   error=str(error)[-500:],updated_epoch=time.time())
        save(folder/'task.json',doc)


def complete_render(task,folder,score_review=None):
    """Commit only after the renderer has validated and written every artifact."""
    if task.get('preview') or not task.get('task_id'):return
    base=directory(task['host'],task['task_id'])
    with lock(base):
        doc=document(task['host'],task['task_id'])
        if doc['run_id']!=task['task_run_id'] or (base/'pause.json').exists():raise InterruptedError()
        if doc.get('delivery')=='failed':
            doc.pop('error',None)
            doc.pop('delivery',None)
        if doc['mode']=='practice' and doc.get('collection'):
            doc['delivery']='complete' if doc['collection'].get('status')=='written' else 'partial'
            if score_review:doc['score_review']=score_summary(score_review)
        doc.update(state='completed',output=str(folder),updated_epoch=time.time(),next_action='done')
        save(base/'task.json',doc)
