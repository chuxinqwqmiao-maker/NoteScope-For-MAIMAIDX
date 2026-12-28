"""One-use, bounded work packets. Child contexts never receive the task snapshot."""
import base64,secrets,time
from pathlib import Path
import session_store as store

ROLES=('sources','layout','judge')


def issue(host,task,role,context,pic=None):
    if role not in ROLES:raise ValueError('未知分工')
    folder=store.directory(host,task)
    run=int((folder/'run').read_text('ascii'))
    ticket=secrets.token_hex(16)
    file=folder/('work-'+role+'.json')
    if (folder/'pause.json').exists():raise ValueError('任务已暂停')
    data=dict(task_id=task,role=role,run=run,ticket=ticket,expires=time.time()+900,context=context)
    if pic:
        if pic.get('mimeType')!='image/jpeg' or len(pic['data'])>4_000_000:raise ValueError('证据图超出分工上限')
        store.atomic(file.with_suffix('.jpg'),base64.b64decode(pic['data'],validate=True))
        data['image']=True
    store.save(file,data)
    return dict(role=role,ticket=ticket)


def prepare(host,data,x):
    import dx_scan,server
    if not x.get('delegate') or not data.get('task_id') or data['state'] in ('failed','paused'):return
    task=data['task_id']
    scan=dx_scan.get(data['scan_id'])
    title=str(x.get('title') or '')[:120]
    packets=[]
    if title and x.get('difficulty'):
        packets.append(issue(host,task,'sources',dict(title=title,difficulty=str(x['difficulty'])[:60],
                       chart_type=x.get('chart_type'),music_required=bool(x.get('require_music')))))
    lo,hi=scan['window']
    try:
        preview=server.picture(server.sheet(scan['m'],[(lo+hi)/2],None,480,1))
        context={k:x[k] for k in ('capture','hand_ring','ring','score_region') if k in x}
        packets.append(issue(host,task,'layout',context,preview))
    except (OSError,ValueError):
        data['layout_warning']='无法生成布局小图，由主会话核实版式。'
    if packets:data.update(work=packets,instruction='只派发一次。选源与布局初查可并行，主会话再核验版本、音源、校时和预编辑。')


def route(j,data,pic):
    if not j.get('delegate') or not j.get('focused') or not pic or data.get('state')!='verify':return data,pic
    if len(data['items'])>4:raise ValueError('局部复核最多四颗')
    context={k:data[k] for k in ('items','segment','judge_display','mode','instruction') if k in data}
    packet=issue(j['host'],j['task_id'],'judge',context,pic)
    return dict(state='delegated',review_id=j['id'],task_id=j['task_id'],work=[packet],
                count=len(data['items']),next_action='delegate',
                instruction='独立视觉只读此页，主会话用返回的 code 和 decisions 提交 verify。不可用时用 task fallback 取本页一次。'),None


def claim(host,x):
    task=store.uid(x['task_id'])
    role=x.get('role')
    if role not in ROLES:raise ValueError('未知分工')
    folder=store.directory(host,task)
    with store.lock(folder):
        path=folder/('work-'+role+'.json')
        data=store.read(path)
        if (data.get('task_id')!=task or not secrets.compare_digest(data['ticket'],str(x.get('ticket','')))
            or data['run']!=int((folder/'run').read_text('ascii')) or data['expires']<time.time()
            or (folder/'pause.json').exists() or store.status(host,task)['state']=='completed'):
            raise ValueError('分工票据已失效')
        key='fallback' if x.get('action')=='fallback' else 'claimed'
        if data.get(key) or data.get('fallback'):raise ValueError('此图已领取，请勿重复派发。')
        if key=='fallback' and role!='judge':raise ValueError('准备阶段请直接在主会话完成。')
        pic=None
        if data.get('image'):
            raw=path.with_suffix('.jpg').read_bytes()
            pic=dict(type='image',mimeType='image/jpeg',data=base64.b64encode(raw).decode())
        data[key]=True
        store.save(path,data)
        return dict(role=role,**data['context']),pic


def invalidate(j):
    if not j.get('task_dir'):return
    folder=Path(j['task_dir'])
    for ext in ('json','jpg'):(folder/('work-judge.'+ext)).unlink(missing_ok=True)
