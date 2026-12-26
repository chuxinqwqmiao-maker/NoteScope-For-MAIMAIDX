"""Codex adapter for visual analysis, sample collection and independent testing."""
import os,sys,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
# Local marketplace installs remember FFmpeg and Node even for GUI launches.
if os.name=='posix' and (ROOT/'runtime.json').is_file():
    bins=json.loads((ROOT/'runtime.json').read_text('utf8'))['bins']
    if not all(Path(b).is_absolute() and os.pathsep not in b for b in bins):
        raise ValueError('无效的工具搜索目录，请重新安装插件。')
    os.environ['PATH']=os.pathsep.join([*bins,os.environ.get('PATH','')])
import server,model_review as model,calibrate,detector,practice_db,neural,r61_review
import workflow,dx_scan,run_usage,practice_delivery,session_store
VERSION=server.SERVICE_VERSION
from server import tool,field,s,arr,V,T,C,MIX
base_handle=server.handle

def dispatch(name,x):
    if server.HOST!='Codex' and 'token_budget' in x:
        raise ValueError('此客户端未提供逐轮 token 数据，无法执行指定预算。没有启动任务。')
    return run_usage.dispatch(server.HOST,lambda n,a:practice_delivery.execute(execute,n,a),name,x)

def execute(name,x):
    if name=='notescope_scan':
        if x.get('scan_id'):return dx_scan.status(dx_scan.get(x['scan_id'])),None
        if not x.get('video'):raise ValueError('开始扫描需要视频')
        return dx_scan.start(server.probe(x['video']),x),None
    if name=='notescope_reconcile':return workflow.reconcile(model.get(x['review_id']),x)
    if name=='notescope_resume':return workflow.resume(x,server.HOST)
    if name=='notescope_info':
        import song_match
        if x.get('check_chart') is True:
            import chart_source
            return chart_source.diagnose(server.HOST,server.progress),None
        return dict(version=VERSION,platform=server.HOST,theme='circle',vision='AI 直接分析和训练采集先用 notescope_vision，分别调用 notescope_analyze_by_ai 和 notescope_practice。独立测试先用 notescope_ready。',local_judgement=True,execution='local_python',ocr='local_rapidocr_or_dx',training='separate_local_studio',
                    workflow=VERSION,display_version='v'+VERSION,default_workflow='hybrid',default_review_scope='focused',usage_reporting='per_turn' if server.HOST=='Codex' else 'elapsed_only',restartable=True,work_roles=['sources','layout','judge'],default_token_budget=session_store.default_budget(server.HOST),token_budget_enabled=False,focused_limits={'notes':4,'pages':None,'splits':None},
                    chart_download=True,chart_cache=True,chart_regions=['cn','jp'],inline_replay=True,test_chart_checks=True,test_argument_retry=True,local_export_wait=True,sync_binding=True,preparation_limit=None,dx_model=str(dx_scan.dx_net.location()),dx_enabled=dx_scan.dx_net.location().is_file(),modes=dict(analyzeByAI='vision_only',practice='local_first',hybrid='local_first',test='onnx_only'),weights_path=str(detector.default_path()),
                    separate_api=False,calibration='conversation_final',weights_found=detector.default_path().is_file(),r61=r61_review.status(),studio=str(server.HOME/'studio.py'),video_search=bool(server.music_source.downloader()),tools=[t['name'] for t in server.tools],
                    tail_feedback=neural.tail_status(),chart_sources=['simai','wmc'],
                    song_lookup=song_match.status(),
                    binaries={k:bool(shutil.which(k)) for k in ('ffmpeg','ffprobe','node')}),None
    if name=='notescope_library':return practice_db.stats(),None
    if name=='notescope_ready':
        data=neural.ready(x)
        if x.get('video'):
            import test_prep
            return test_prep.prepare(server,data,x)
        return data,None
    if name in ('notescope_test','notescope_practice','notescope_analyze_by_ai'):
        schema=next(t for t in server.tools if t['name']==name)['inputSchema']
        invalid=set(x)-set(schema['properties'])
        if name=='notescope_test':
            import test_prep
            x=test_prep.bind_sync(x)
            server.check_test_arguments(x,invalid,{'video','chart','scene'}-set(x))
        elif invalid:raise ValueError('模式参数不兼容 '+','.join(sorted(invalid)))
    if name=='notescope_verify':return calibrate.verify(model.get(x['review_id']),x)
    if name=='notescope_vision':return model.check(x)
    if name=='notescope_model_read':return model.read(x)
    if name not in {t['name'] for t in server.tools}:raise ValueError('未知 NoteScope 工具。')
    if name in ('notescope_inspect','notescope_evidence'):model.require(x)
    return base_handle(name,x)

def main(client='Codex'):
    if client not in ('Codex','Antigravity','ClaudeCode','Cursor','Copilot','TRAE','MCP'):
        raise ValueError('未支持的本地客户端')
    server.HOST=model.HOST=dx_scan.HOST=client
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
            schema['properties'].update(review_id=s('本次分析完成后的编号，有谱面必填'),vision_id=token,mode=field('string','与本轮任务一致',enum=['practice','test','analyzeByAI','review']))
            t['description']='以相同参数和 review_id 预览再导出。视觉模式先 reconcile 的 finish。全曲结算可传实读 achievement、max_combo 和 combo。'
    effect=field('string','只在确认新出现的判定星簇时提交，粉星 GREAT，绿星 GOOD，绝赞黄星与快慢 PERFECT。不要框选特效。',enum=['pink','green','yellow'])
    grade=field('object',required=['noteId','frame','grade'],additionalProperties=False,properties=dict(
        noteId=field('integer','当前页 # 编号'),frame=field('integer','读清的第几帧',enum=[1,2,3]),
        grade=field('string','等级文字或本键判定星簇，普通 PERFECT 不报',enum=['GREAT','GOOD','MISS','PERFECT']),
        effect=effect,direction=field('string','看不清省略',enum=['FAST','LATE'])))
    server.tools.extend([
        tool('info','检查版本与模式。只有排查查谱故障时传 check_chart=true，不需要手元。独立测试用 ready。',[],
             check_chart=field('boolean','联网测试一张公开谱面，返回可分享的分步耗时、版本与错误，不含私人路径。')),
        tool('vision','视觉自检首次传本轮用量标识（如有）。读取返回图片的六位数，再传 check_id 和 code。看不到图停止并报告 NS_VISION_REQUIRED，禁止 OCR、外部脚本及猜测。',[],check_id=s('图片测试编号'),code=s('图片中六位数')),
        tool('model_start','兼容旧版视觉复核入口。默认先用 reconcile 核分定位。',['video','chart','scene','vision_id'],
             **V,**T,**C,vision_id=token,scene=field('string','已核实的手元',enum=['handcam','dual']),hand_ring=arr('手元圆屏框'),capture=arr('双画面圆屏框'),ring=arr('圆屏框'),quad=arr('特写透视校正坐标，左上、右上、左下、右下'),**MIX,
             require_music=field('boolean','要求加入并校准谱面确认音源时传 true，缺音源停止，不得静默导出原声'),
             centers=arr('斜拍校正可选。1到8键在取景框内对应判定文字的归一化 x,y,转正角度，共24个数')),
        tool('model_read','仅在用户明确选择 review_scope=full 且返回 READ 图时提交该页数字、掉分和待核编号。默认局部复核禁用。',['review_id'],
             review_id=s('本次模型复核编号'),code=s('图中 READ 数字'),marks=field('array','本页明确读到的掉分，没有则 []',items=grade,maxItems=30),
             uncertain=field('array','疑似掉分且无法确认的 # 编号，待核不计分',items=field('integer'),maxItems=30))])
    start=next(t for t in server.tools if t['name']=='notescope_model_start')
    spec=start['inputSchema']
    common={k:v for k,v in spec['properties'].items() if k!='vision_id'}
    # Snapshot test inputs above before adding any conversation-only controls.
    spec['properties'].update(
        review_scope=field('string','默认 focused，先核分再发疑点图。用户明确要求逐颗审查才传 full，和整曲 scope 无关。',enum=['focused','full'],default='focused'),
        score_region=arr('顶屏或中心达成率区域，归一化 [x,y,w,h] 或四角坐标，排除连击数'),
        note_ids=field('array','用户明确指定复核的谱面编号，勿枚举整曲',items=field('integer',minimum=1),uniqueItems=True))
    spec['properties']['judge_display']=field('string','自动兼容隐藏等级。仅显示 FAST/LATE 选 fast_late，仅读等级文字选 text',enum=['auto','fast_late','text'])
    spec['properties']['scan_id']=s('后台扫描完成编号，合并本地 OCR、按键与星簇候选')
    weights=s('可信本地专用 YOLO ONNX 路径，默认读取已部署权重')
    server.tools.extend([
        tool('ready','/ns test 独立测试第一步。传 video，检查权重、类别和实际推理。直接看内嵌样帧，勿用 read_image。用 test_id 调 notescope_chart。认不清曲名先传 replay=title 补图，再单独用 identify=true 查候选。确认后沿用原编号查谱。model_profile 显示实际加载的基础网络。',[],judge_model=weights,**V),
        tool('library','统计本机训练库的可用样本、来源数量、缺少的类别及人工标注。不会开始训练。',[]),
        tool('analyze_by_ai','视觉分析。vision 和 chart 校时后启动。默认先 reconcile 核分、二分首处差异，再 verify 局部。无需权重，不入库。',list(spec['required']),**spec['properties']),
        tool('practice','训练采集。清晰等级字必须给类别、帧及紧框。finish 最多补一页 verify，随后自动入库和导出 MP4。用 status 查 job。',list(spec['required']),output_dir=s('样片输出绝对目录，默认任务目录下 exports'),**spec['properties']),
        tool('test','/ns test 独立测试。确认校时图后只需传 test_args 里的 video 和 sync_id，另合入 audio_args、任务和计量编号。不要重写时间轴或传 test_id。仅 NS_TEST_ARGUMENTS 表示尚未启动，可更正参数后原轮提交。仅 ONNX，无 OCR、补判或入库。推理失败即停。成功按 render_args 预览再导出。',['video'],**common,judge_model=weights,sync_id=s('本轮确认过的校时编号，自动还原谱面、取景、镜像和时间轴。不使用编号时需手动传 chart、scene 和准确校时。'))])
    start['inputSchema']['properties'].update(pipeline=field('string','auto 自动选用已部署的 ONNX，vision 禁用机器，compare 强制对照',enum=['auto','vision','compare']),
        judge_model=s('可信本地专用 YOLO ONNX 绝对路径，可选'),training=field('boolean','采集已核实的清晰文字框，不改变复核范围。'))
    verdict=field('object',required=['noteId','grade'],additionalProperties=False,properties=dict(
        noteId=field('integer'),fresh=field('boolean','同键连打时，确认本颗新出现判定字或星簇才传 true'),grade=field('string',enum=calibrate.LABELS),frame=field('integer','F4–F8 仅用于本页可见的延迟 MISS',enum=list(range(1,9))),shared_miss=field('boolean','同键同类重叠且确认只有一次 MISS 时选一颗代表，其他候选留待核'),
        text_issue=field('string','仅 practice。'+calibrate.TEXT_GUIDE,enum=list(calibrate.TEXT_ISSUES)),
        drop_frame=field('integer','遮挡时复核同键灯和快慢对应的单次实读顶屏扣分帧，禁止按分数推断'),keyframe=field('integer','复核图 DX 条全局 F 编号'),effect=effect,direction=field('string',enum=['FAST','LATE']),box=field('array','单图 180×140 中判定文字像素框 x1,y1,x2,y2',items=field('number'),minItems=4,maxItems=4)))
    server.tools.append(tool('verify','仅在 state=verify 时提交当前图 VERIFY 数字和每个编号的决定。回到 score_review 后按 next_action 核分或结束。',['review_id'],
        review_id=s('本次复核编号'),code=s('图片 VERIFY 数字'),decisions=field('array',items=verdict,maxItems=8)))
    workflow.register(server)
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
