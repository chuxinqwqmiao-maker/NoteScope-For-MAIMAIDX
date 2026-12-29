"""Install the local NoteScope Codex adapter, without touching the DSH profile."""
from pathlib import Path
import hashlib,os,re,sys,shutil,json,subprocess as sp
ROOT=Path(__file__).resolve().parent
PLUGIN=ROOT/'plugins'/'notescope'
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
    return folder,version,ident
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
    explicit=(os.environ.get('NOTESCOPE_ENGINE') or '').strip()
    if explicit:return _engine_check(explicit)
    found=_engine_pointer(PLUGIN)
    if found:return found
    repo=ROOT.parent.parent/'engine'
    if ROOT.parent.name=='app' and (repo/'notescope_version.py').is_file():
        return _engine_check(repo)
    for candidate in (PLUGIN,PLUGIN/'engine'):
        if (candidate/'notescope_version.py').is_file():return _engine_check(candidate)
    raise ValueError('未找到 NoteScope engine。请重新安装插件或设置 NOTESCOPE_ENGINE。')
def _engine_for(folder):
    found=_engine_pointer(folder)
    if found:return found
    for candidate in (Path(folder),Path(folder)/'engine'):
        if (candidate/'notescope_version.py').is_file():return _engine_check(candidate)
    raise ValueError('插件目录缺少 engine.json：'+str(Path(folder)/'engine.json'))
ENGINE,VERSION,IDENT=_locate_engine()
CLI=shutil.which('codex') or str(Path(os.environ.get('LOCALAPPDATA') or Path.home())/'Programs/OpenAI/Codex/bin/codex.exe')
def call(*args):
    return sp.check_output([CLI,*args],cwd=ROOT,timeout=120).decode('utf8','replace')
def market():
    return next((Path(m['root']).resolve() for m in json.loads(call('plugin','marketplace','list','--json'))['marketplaces'] if m['name']=='notescope-local'),None)
def add(p):
    call('plugin','marketplace','add',str(p),'--json')
    call('plugin','add','notescope@notescope-local','--json')
def verify(expected_python='python'):
    item=next((m for m in json.loads(call('mcp','list','--json')) if m['name']=='notescope' and m['enabled']),None)
    if not item:raise ValueError('未能找到已启用的 NoteScope。')
    cfg=item['transport'];folder=Path(cfg['cwd'])
    engine,engine_version,_=_engine_for(folder)
    if engine_version!=VERSION:raise ValueError('NoteScope engine 版本与插件不一致，请重新安装。')
    if cfg['args']!=['-B','-X','utf8','codex_server.py'] or cfg['command']!=expected_python:raise ValueError('未找到 NoteScope 公开版入口。')
    tasks=[('tools/list',{}),('tools/call',dict(name='notescope_info',arguments={})),('tools/call',dict(name='notescope_vision',arguments={}))]
    request=''.join(json.dumps(dict(jsonrpc='2.0',id=i+1,method=k,params=q))+'\n' for i,(k,q) in enumerate(tasks))
    data=sp.check_output([cfg['command'],*cfg['args']],input=request.encode(),cwd=folder,timeout=45)
    names,state,pic=[json.loads(line)['result'] for line in data.splitlines()]
    info=json.loads(state['content'][0]['text'])
    if info.get('tail_feedback',{}).get('revision')!=1 or not (engine/'tail_feedback.py').is_file():
        raise ValueError('未加载星星尾判定条复查，请检查插件实际加载目录。')
    if not info['tail_feedback'].get('opencv'):
        print('星星尾判定条复查需要 OpenCV。可按安装说明补齐视频分析依赖。')
    if info.get('chart_regions') != ['cn','jp']:
        raise ValueError('尚未加载国服与日服自动查谱，请检查插件实际加载目录。')
    schemas={t['name']:t['inputSchema'].get('properties',{}) for t in names['tools']}
    required={'notescope_'+key for key in ('ready','chart','test','pending','render','status','task','resume')}
    if (info['platform']!='Codex' or info['version']!=VERSION or not info['local_judgement']
            or not required.issubset(schemas) or len(schemas)!=20 or pic['content'][1]['type']!='image'
            or info.get('default_workflow')!='test' or info.get('modes')!={'test':'onnx_then_review'}
            or set(schemas).intersection({'notescope_practice','notescope_analyze_by_ai','notescope_model_start'})):
        raise ValueError('运行版本或公开版分析入口不符，请更新 Codex 插件。')
    if (schemas['notescope_test'].get('ai_review',{}).get('default') is not True or
            not {'action','review_id','decisions','code'}<=schemas['notescope_pending'].keys()):
        raise ValueError('待核复核参数不完整，请更新 Codex 插件。')
    chart=next(t['inputSchema'] for t in names['tools'] if t['name']=='notescope_chart')
    if ('chart' in chart['required'] or not {'chart_type','refresh_chart','replay','identify'}<=chart['properties'].keys()
            or 'title' not in chart['properties']['replay'].get('enum',[])
            or not (engine/'song_match.py').is_file()
            or not (engine/'chart_source.py').is_file()):
        raise ValueError('未加载自动查谱、缓存和内嵌图重看功能，请检查插件实际加载目录。')
    if 'checkpoint' not in schemas.get('notescope_reconcile',{}) or any(
        schemas.get('notescope_'+key,{}).get('review_scope',{}).get('default')!='focused'
        for key in ('resume',)
    ):
        raise ValueError('未加载局部复核入口，请核对 Codex 插件版本。')
    if (info.get('default_token_budget',False) is not None or info.get('token_budget_enabled') is not False
            or any(schemas.get('notescope_'+key,{}).get('token_budget',{}).get('type')!='integer'
                   for key in ('vision','ready','test','scan','task','resume'))):
        raise ValueError('未加载仅按本轮指令启用预算的版本，请检查插件来源和已启用的版本。')
    # Exercise the actual installed reader, including the surrounding package.json.
    # Node is optional for clients which use only CSV and saved projects.
    if info['binaries'].get('node'):
        runtime=Path(folder)/'runtime.json'
        bins=json.loads(runtime.read_text('utf8'))['bins'] if runtime.exists() else []
        env=dict(os.environ,PATH=os.pathsep.join([*bins,os.environ.get('PATH','')]))
        sample=dict(csv=False,text='&inote_5=(120){4}1,E\n&inote_6=(120){4}1,2,3,4,E',level=6)
        node=shutil.which('node.exe' if os.name=='nt' else 'node',path=env['PATH'])
        if not node:raise ValueError('校验 Simai 需要可用的 Node.js。')
        probe=sp.run([str(Path(node).resolve()),str(engine/'chart-reader.cjs')],input=json.dumps(sample).encode(),
                     stdout=sp.PIPE,stderr=sp.PIPE,cwd=folder,env=env,timeout=12)
        if probe.returncode!=0:raise ValueError('安装目录内 Simai 读取失败，请核对 Node.js 及安装包。')
        parsed=json.loads(probe.stdout)
        if parsed['warn'] or [n['k'] for n in parsed['items']]!=[1,2,3,4]:
            raise ValueError('安装目录内 Simai 难度或计数核验失败。')
    print(f'Codex · NoteScope v{VERSION} 已通过工具清单、局部复核入口和图片输出检查，已检查可用的谱面读取器。更新后请重启 Codex 并新建会话。')
def install_r8():
    import importlib.util
    plugin=ENGINE/'r8_review.py'
    base=ROOT.parent
    if base.name=='app' and (base.parent/'manage_models.py').is_file():
        base=base.parent
    source=base/'supplements/r8/models'
    if not source.is_dir():
        print('当前目录只有程序。完整包或更新包附带 R8 G11，已安装的模型会保留。')
        return
    spec=importlib.util.spec_from_file_location('r8_review',plugin)
    module=importlib.util.module_from_spec(spec)
    # The full kit loads the R8 module by filename, outside the plugin import path.
    sys.path.insert(0, str(ENGINE))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    print('R8 G11',module.deploy(source),flush=True)

def install_r16():
    import importlib.util
    plugin=ENGINE/'r16_review.py'
    base=ROOT.parent
    if base.name=='app' and (base.parent/'manage_models.py').is_file():
        base=base.parent
    source=base/'supplements/r16/models'
    if not source.is_dir():
        print('当前目录只有程序。完整包或更新包附带 R16 光学网络，已安装的模型会保留。')
        return
    spec=importlib.util.spec_from_file_location('r16_review',plugin)
    module=importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ENGINE))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    print('R16 光学网络',module.deploy(source),flush=True)


def install():
    if sys.version_info<(3,10):raise ValueError('需要 Python 3.10 以上')
    if not all(shutil.which(f) for f in ('ffmpeg','ffprobe')):raise ValueError('未找到 FFmpeg 或 ffprobe')
    try:
        import PIL,numpy
        if tuple(map(int,PIL.__version__.split('.')[:2]))<(10,1):raise ImportError
    except ImportError:sp.check_call([sys.executable,'-m','pip','install','-r',str(ROOT/'requirements.txt')])
    if not shutil.which('node'):print('读取 Simai 需要 Node.js。')
    install_r8()
    install_r16()
    old=market()
    if old==ROOT:
        call('plugin','add','notescope@notescope-local','--json')
        return verify()
    if old:
        oldmeta=json.loads((old/'.agents/plugins/marketplace.json').read_text('utf-8-sig'))
        if [m['name'] for m in oldmeta['plugins']]!=['notescope']:raise ValueError('发现不同的同名来源，未修改。')
        call('plugin','marketplace','remove','notescope-local')
    try:
        add(ROOT)
        verify()
    except Exception:
        if market()==ROOT:call('plugin','marketplace','remove','notescope-local')
        if old:add(old)
        raise
if __name__=='__main__':
    try:
        if sys.argv[1:]==['check']:verify()
        elif not sys.argv[1:] or sys.argv[1:]==['install']:install()
        else:raise ValueError('可选 install 或 check。')
    except Exception as e:sys.exit('未完成。'+str(e)[:400])
