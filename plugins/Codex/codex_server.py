"""Codex public adapter for local judgement and explicit project review."""
import hashlib,os,re,sys,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def _engine_check(folder,pointer=None):
    folder=Path(folder).expanduser()
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('NoteScope engine 目录不存在：'+str(folder))
    folder=folder.resolve()
    files={}
    for path in sorted(folder.iterdir()):
        if path.name=='__pycache__' or path.name.startswith('.'):continue
        if path.is_symlink() or not path.is_file():
            raise ValueError('NoteScope engine 目录含异常项：'+str(path))
        files[path.name]=path.read_bytes()
    if 'notescope_version.py' not in files:
        raise ValueError('NoteScope engine 缺少 notescope_version.py：'+str(folder))
    match=re.search(r"^VERSION\s*=\s*'([^']+)'\s*$",
                    files['notescope_version.py'].decode('utf-8-sig'),re.M)
    if not match:raise ValueError('NoteScope engine 缺少 VERSION：'+str(folder))
    version=match.group(1)
    digest=hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode('utf8')+b'\0'+hashlib.sha256(files[name]).digest())
    ident=version+'-'+digest.hexdigest()[:16]
    if pointer is not None and (pointer.get('version')!=version or pointer.get('id')!=ident):
        raise ValueError('NoteScope engine.json 与目录内容不一致：'+str(folder))
    return folder
def _engine_pointer(folder):
    pointer=Path(folder)/'engine.json'
    if not pointer.is_file():return None
    try:data=json.loads(pointer.read_text('utf-8-sig'))
    except (OSError,ValueError):raise ValueError('NoteScope engine.json 无法读取：'+str(pointer)) from None
    if not isinstance(data,dict) or not isinstance(data.get('path'),str) or not data['path']:
        raise ValueError('NoteScope engine.json 格式错误：'+str(pointer))
    if not Path(data['path']).is_absolute():
        raise ValueError('NoteScope engine.json 必须使用绝对路径：'+str(pointer))
    return _engine_check(data['path'],data)
def _locate_engine():
    found=_engine_pointer(ROOT)
    if found:return found
    repo=ROOT.parent.parent/'engine'
    if (repo/'notescope_version.py').is_file():return _engine_check(repo)
    for candidate in (ROOT,ROOT/'engine'):
        if (candidate/'notescope_version.py').is_file():return _engine_check(candidate)
    raise ValueError('未找到 NoteScope engine。请保留插件目录内的 engine.json 或重新安装插件。')
# Local marketplace installs remember FFmpeg and Node even for GUI launches.
if os.name=='posix' and (ROOT/'runtime.json').is_file():
    bins=json.loads((ROOT/'runtime.json').read_text('utf8'))['bins']
    if not all(Path(b).is_absolute() and os.pathsep not in b for b in bins):
        raise ValueError('无效的工具搜索目录，请重新安装插件。')
    os.environ['PATH']=os.pathsep.join([*bins,os.environ.get('PATH','')])
sys.path.insert(0,str(_locate_engine()))
import server,model_review as model,calibrate,detector,practice_db,neural,r61_review,r8_review
import workflow,dx_scan,run_usage,session_store
VERSION=server.SERVICE_VERSION
from server import tool,field,s,arr,V,T,C,MIX
base_handle=server.handle

def dispatch(name,x):
    server.public_request(name,x)
    if server.HOST!='Codex' and 'token_budget' in x:
        raise ValueError('此客户端未提供逐轮 token 数据，无法执行指定预算。没有启动任务。')
    return run_usage.dispatch(server.HOST,execute,name,x)

def execute(name,x):
    if name=='notescope_scan':
        if x.get('scan_id'):return dx_scan.status(dx_scan.get(x['scan_id'])),None
        if not x.get('video'):raise ValueError('开始扫描需要视频')
        return dx_scan.start(server.probe(x['video']),x),None
    if name=='notescope_reconcile':return workflow.reconcile(model.get(x['review_id']),x)
    if name=='notescope_resume':return workflow.resume(x,server.HOST)
    if name=='notescope_info':
        import song_match, pending_review, r16_review
        if x.get('check_chart') is True:
            import chart_source
            return chart_source.diagnose(server.HOST,server.progress),None
        return dict(version=VERSION,platform=server.HOST,theme='circle',vision='分析手元、复盘视频和查掉分默认 /ns test。先用 notescope_ready 读取视频，按返回的 test_id 查谱。',local_judgement=True,execution='local_python',ocr='song_lookup_only',training=False,
                    workflow=VERSION,display_version='v'+VERSION,default_workflow='test',natural_workflow='test',delivery_policy='notescope_only',default_command='/ns test',first_tool='notescope_ready',default_review_scope='focused',usage_reporting='per_turn' if server.HOST=='Codex' else 'elapsed_only',restartable=True,work_roles=['sources','layout','judge'],default_token_budget=session_store.default_budget(server.HOST),token_budget_enabled=False,focused_limits={'notes':4,'pages':None,'splits':None},
                    chart_download=True,chart_cache=True,mirror_modes=list(server.MIRROR_MODES),video_mirror_modes=list(server.MIRROR_MODES),partial_ring_fit=True,assisted_ring_check=True,chart_regions=['cn','jp'],inline_replay=True,test_chart_checks=True,test_argument_retry=True,local_export_wait=True,sync_binding=True,preparation_limit=None,dx_model=str(dx_scan.dx_net.location()),dx_enabled=dx_scan.dx_net.location().is_file(),modes=dict(test='onnx_then_review'),ai_review=True,ai_review_limit_percent=pending_review.MAX_PENDING_PERCENT,weights_path=str(detector.default_path()),
                    separate_api=False,calibration='chart_sync',weights_found=detector.default_path().is_file(),r61=r61_review.status(),r8=r8_review.status(),r16=r16_review.status(),video_search=bool(server.music_source.downloader()),tools=[t['name'] for t in server.tools],
                    tail_feedback=neural.tail_status(),chart_sources=['simai','wmc'],
                    song_lookup=song_match.status(),
                    binaries={k:bool(shutil.which(k)) for k in ('ffmpeg','ffprobe','node')}),None
    if name=='notescope_library':return practice_db.stats(),None
    if name=='notescope_ready':
        import test_prep
        return test_prep.ready(server,x)
    if name=='notescope_test':
        import test_prep
        schema=next(t for t in server.tools if t['name']==name)['inputSchema']
        invalid=set(x)-set(schema['properties'])
        x=test_prep.bind_sync(x)
        server.check_test_arguments(x,invalid,{'video','chart','scene'}-set(x))
    if name=='notescope_pending':
        import pending_review
        return pending_review.handle(x)
    if name=='notescope_verify':return calibrate.verify(model.get(x['review_id']),x)
    if name=='notescope_vision':return model.check(x)
    if name=='notescope_model_read':return model.read(x)
    if name not in {t['name'] for t in server.tools}:raise ValueError('未知 NoteScope 工具。')
    if name in ('notescope_inspect','notescope_evidence'):model.require(x)
    return base_handle(name,x)

def main(client='Codex'):
    if client not in ('Codex','Antigravity','ClaudeCode','Cursor','Copilot','TRAE','MCP'):
        raise ValueError('未支持的本地客户端')
    server.HOST=dx_scan.HOST=client
    server.tools[:]=[t for t in server.tools if t['name']!='notescope_changes']
    token=s('vision 看图成功后得到的会话编号')
    for t in server.tools:
        schema=t['inputSchema']
        if t['name'] in ('notescope_inspect','notescope_evidence'):
            schema['properties']['vision_id']=token
            schema['required'].append('vision_id')
        if t['name']=='notescope_evidence':
            t['description']='只补查已定位疑点的局部前后帧，不要遍历全片或用计数推断判定。'
        if t['name']=='notescope_render':
            schema['properties'].pop('events',None)
            schema['properties'].update(review_id=s('本次分析完成后的编号，有谱面必填'),vision_id=token,mode=field('string','分析传 test，明确复核已有工程才传 resume',enum=['test','resume']))
            t['description']='以相同参数和 review_id 预览再导出。新分析用 mode=test，沿用 render_args，不填结算。仅明确改判旧工程时可在核分后用 mode=resume。'
    effect=field('string','只在确认新出现的判定星簇时提交，粉星 GREAT，绿星 GOOD，绝赞黄星与快慢 PERFECT。不要框选特效。',enum=['pink','green','yellow'])
    grade=field('object',required=['noteId','frame','grade'],additionalProperties=False,properties=dict(
        noteId=field('integer','当前页 # 编号'),frame=field('integer','读清的第几帧',enum=[1,2,3]),
        grade=field('string','等级文字或本键判定星簇，普通 PERFECT 不报',enum=['GREAT','GOOD','MISS','PERFECT']),
        effect=effect,direction=field('string','看不清省略',enum=['FAST','LATE'])))
    server.tools.extend([
        tool('info','检查版本与模式。只有排查查谱故障时传 check_chart=true，不需要手元。独立测试用 ready。',[],
             check_chart=field('boolean','联网测试一张公开谱面，返回可分享的分步耗时、版本与错误，不含私人路径。')),
        tool('vision','仅用于已有工程的明确改判或图像自检。新分析先用 notescope_ready。读取返回图片的六位数，再传 check_id 和 code。看不到图停止并报告 NS_VISION_REQUIRED，禁止 OCR、外部脚本及猜测。',[],check_id=s('图片测试编号'),code=s('图片中六位数')),
        tool('model_read','仅在用户明确选择 review_scope=full 且返回 READ 图时提交该页数字、掉分和待核编号。默认局部复核禁用。',['review_id'],
             review_id=s('本次模型复核编号'),code=s('图中 READ 数字'),marks=field('array','本页明确读到的掉分，没有则 []',items=grade,maxItems=30),
             uncertain=field('array','疑似掉分且无法确认的 # 编号，待核不计分',items=field('integer'),maxItems=30))])
    common=dict(**V,**T,**C,scene=field('string','已核实的手元',enum=['handcam','dual']),hand_ring=arr('手元圆屏框'),capture=arr('双画面圆屏框'),ring=arr('圆屏框'),quad=arr('特写透视校正坐标，左上、右上、左下、右下'),**MIX,
             require_music=field('boolean','要求加入并校准谱面确认音源时传 true，缺音源停止，不得静默导出原声'),
             centers=arr('斜拍校正可选。1到8键在取景框内对应判定文字的归一化 x,y,转正角度，共24个数'))
    weights=s('可信本地专用 YOLO ONNX 路径，默认读取已部署权重')
    server.tools.extend([
        tool('ready','新视频、分析手元、复盘、查掉分或 /ns 默认走 /ns test，第一步只调用本工具一次。传 video，检查权重、类别和实际推理。直接看内嵌样帧，勿用 read_image。ring_review 先按 ring_args 加 hand_ring 交给 notescope_chart 本地核验。用 test_id 调 notescope_chart。认不清曲名先传 replay=title 补图，再单独用 identify=true 查候选。确认后沿用原编号查谱。model_profile 显示实际加载的基础网络。',[],judge_model=weights,**V),
        tool('library','统计本机训练库的可用样本、来源数量、缺少的类别及人工标注。不会开始训练。',[]),
        tool('test','/ns test 独立测试。确认校时图后只需传 test_args 里的 video 和 sync_id，另合入 audio_args、任务和计量编号。不要重写时间轴或传 test_id。仅 NS_TEST_ARGUMENTS 表示尚未启动，可更正参数后原轮提交。先由 ONNX 判定，只复核本轮待核关键帧，不入库。推理失败即停。成功按 render_args 预览再导出。',['video'],**common,judge_model=weights,sync_id=s('本轮确认过的校时编号，自动还原谱面、取景、镜像和时间轴。不使用编号时需手动传 chart、scene 和准确校时。'))])
    verdict=field('object',required=['noteId','grade'],additionalProperties=False,properties=dict(
        noteId=field('integer'),fresh=field('boolean','同键连打时，确认本颗新出现判定字或星簇才传 true'),grade=field('string',enum=calibrate.LABELS),frame=field('integer','F4–F8 用于延迟 MISS 或 fresh=true 的 TOUCH 与星尾 GREAT/GOOD 原字。星尾需 slide_text',enum=list(range(1,9))),shared_miss=field('boolean','同键同类重叠且确认只有一次 MISS 时选一颗代表，其他候选留待核'),
        drop_frame=field('integer','遮挡时复核同键灯和快慢对应的单次实读顶屏扣分帧，禁止按分数推断'),keyframe=field('integer','复核图 DX 条全局 F 编号'),effect=effect,direction=field('string',enum=['FAST','LATE']),box=field('array','单图 180×140 中判定文字像素框 x1,y1,x2,y2',items=field('number'),minItems=4,maxItems=4)))
    server.tools.append(tool('verify','仅在 state=verify 时提交当前图 VERIFY 数字和每个编号的决定。回到 score_review 后按 next_action 核分或结束。',['review_id'],
        review_id=s('本次复核编号'),code=s('图片 VERIFY 数字'),decisions=field('array',items=verdict,maxItems=8)))
    workflow.register(server)
    import pending_review
    pending_review.register(server)
    import export_dir
    export_dir.register(server)
    schemas={t['name']:t['inputSchema']['properties'] for t in server.tools}
    for target in ('notescope_test','notescope_render'):
        for key in ('chart_type','note_total'):
            schemas[target][key]=schemas['notescope_chart'][key].copy()
    schemas['notescope_render']['sync_id']=s('通常无需传入。仅接受与判定相同的校时编号。')
    for field_name in ('max_combo','combo','rank'):
        schemas['notescope_reconcile'][field_name]=schemas['notescope_render'][field_name]
    run_usage.register(server,server.HOST)
    if client!='Codex':
        for props in schemas.values():
            props.pop('token_budget',None)
            props.pop('thread_id',None)
    server.handle=dispatch
    server.serve('notescope')
if __name__=='__main__':main()
