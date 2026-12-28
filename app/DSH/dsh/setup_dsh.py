"""Build a machine-local Cordis bundle and let DSH register it in the selected profile."""
import hashlib,json,os,shutil,subprocess as sp,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PLUGIN=ROOT/'plugins'/'notescope'
sys.path.insert(0,str(PLUGIN))
import notescope_paths
NAME='dsh-notescope'
_manifest=json.loads((HERE/'package.json').read_text('utf-8-sig'))
VERSION=_manifest.get('notescopeVersion',_manifest['version'])
SOURCES=['legacy_migration.py','notescope_paths.py','practice_delivery.py','practice_db.py','neural.py','dual_review.py','sequence_review.py','tail_feedback.py','motion_review.py','native_review.py','strike_review.py','timeline_frames.py','closeup.py','button_rim.py','rim_alignment.py','rhythm_alignment.py','test_prep.py','song_match.py','chart_source.py','detector.py','hit_effect.py','dx_net.py','train_dx.py','dx_scan.py','local_review.py','score_local.py','slide_review.py','miss_review.py','rim_counter.py','gauge_review.py','gauge_fusion.py','gauge_view.py','score_glare.py','gauge_estimate.py','gauge.html','score_review.py','focused.py','handoff.py','session_store.py','run_usage.py','usage_stages.py','workflow.py', 'calibrate.py', 'audit.html', 'studio.py', 'requirements-c.txt']+['server.py','core.py','audio_mix.py','music_source.py','sight.py','render.py','arcade.py','appearance.py','Nunito.b64','Nunito-OFL.txt','Orbit.b64','Orbit-OFL.txt','player.html','recap.py','r61_review.py','r8_review.py','pending_review.py','recap.js','model_review.py','chart-reader.cjs','chart.js','scoring.js']
PROFILES=['desktop','web','tui']
HOME=Path(os.environ.get('DSH_HOME') or Path.home()/'.dsh').expanduser().resolve()
APP=notescope_paths.home()/'plugins'/'DSH'

def cli():
    dsh=(shutil.which('dsh.cmd') if os.name=='nt' else None) or shutil.which('dsh')
    if not dsh:
        raise ValueError('没有找到 dsh 命令。请在 DeepSeek Harness 中安装命令行工具，重开安装器。')
    return Path(dsh).resolve() if os.name=='nt' else Path(dsh).absolute()

def ensure_search():
    import importlib.util
    if importlib.util.find_spec('yt_dlp') or shutil.which('yt-dlp'):return
    print('将尝试用 pip 安装视频检索组件 yt-dlp。若失败，仍可查询曲库。',flush=True)
    try:
        sp.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--timeout','10','--retries','1','yt-dlp[default]'],timeout=90,check=True)
    except (sp.CalledProcessError,sp.TimeoutExpired):print('视频平台检索暂不可用。')
def call(args,cwd=None):
    return sp.run([str(a) for a in args],cwd=cwd,timeout=180,check=True)

def manifest(profile):
    path=HOME/'profiles'/profile/'package.json'
    if not path.is_file():
        if profile=='desktop':raise ValueError('请先打开一次 DeepSeek Harness 桌面版，完成初始化后从托盘彻底退出，再安装。')
        return {}
    return json.loads(path.read_text('utf-8-sig'))

def installed(profile):
    m=manifest(profile)
    return NAME in m.get('dsh',{}).get('profile',{}).get('bundles',[]) and NAME in m.get('dependencies',{})

def check_dependencies(dsh):
    if sys.version_info<(3,10):raise ValueError('需要 Python 3.10 或更新版本。')
    try:
        import PIL,numpy
        if tuple(map(int,PIL.__version__.split('.')[:2]))<(10,1):raise ImportError
    except ImportError:
        print('安装 Pillow 和 NumPy，需要访问 Python 软件源。',flush=True)
        call([sys.executable,'-m','pip','install','-r',ROOT/'requirements.txt'])
    # A rollback does not install or remove Python packages for optional search.
    paths=[]
    for cmd in ['ffmpeg','ffprobe']:
        found=shutil.which(cmd)
        if not found:raise ValueError('请安装带 libx264 的 FFmpeg，并把 ffmpeg、ffprobe 加入 PATH。')
        paths.append(str(Path(found).resolve().parent))
    bundled=dsh.parent.parent.parent/'primary-runtime'/'dependencies'/'node'/'bin'/'node.exe'
    node=str(bundled) if bundled.is_file() else shutil.which('node.exe') or shutil.which('node')
    if node:paths.insert(0,str(Path(node).resolve().parent))
    else:print('未找到 Node.js，可使用 CSV 和已有工程。Simai 需另装 Node.js。')
    return list(dict.fromkeys(paths))

def build(bins):
    files={n:((HERE if n=='model_review.py' else PLUGIN)/n).read_bytes() for n in SOURCES}
    for n in ('dsh_server.py','package.json','command.mjs','workers.mjs','legacy_migration.mjs','paths.mjs'):files[n]=(HERE/n).read_bytes()
    files['LICENSE']=(ROOT/'LICENSE').read_bytes()
    files['runtime.json']=json.dumps(dict(bins=bins),ensure_ascii=False).encode()
    template=(HERE/'cordis.patch.yml').read_text('utf8')
    content=b''.join(files.values())+template.encode()+sys.executable.encode()
    ident=hashlib.sha256(content).hexdigest()[:12]
    dest=(APP/(VERSION+'-'+ident)/'bundle').resolve()
    for key,val in [('__PYTHON__',sys.executable),('__SERVER__',str(dest/'dsh_server.py')),('__DIRECTORY__',str(dest))]:
        template=template.replace(key,json.dumps(val,ensure_ascii=False))
    files['cordis.patch.yml']=template.encode('utf8')
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in files.items():
        target=dest/name
        if target.exists():
            if target.read_bytes()!=data:raise ValueError('本机副本已修改，请先备份。'+str(target))
            continue
        with target.open('xb') as f:f.write(data)
    return dest

def runtime_node(bins):
    # Windows resolves CreateProcess executables before applying the child's PATH.
    # Prefer the binary saved by check_dependencies, even on a desktop without Node.
    program='node.exe' if os.name=='nt' else 'node'
    for folder in bins:
        candidate=Path(folder)/program
        if candidate.is_absolute() and candidate.is_file():return str(candidate.resolve())
    found=shutil.which(program)
    if not found:raise ValueError('无法定位 Node.js，请检查 DSH 自带的 Node.js 安装目录。')
    return str(Path(found).resolve())

def verify(dest):
    conf=(dest/'cordis.patch.yml').read_text('utf8')
    cfg={k.strip():v.strip() for k,v in (line.split(':',1) for line in conf.splitlines() if ':' in line)}
    cmd=[json.loads(cfg['command']),*json.loads(cfg['args'])]
    folder=json.loads(cfg['cwd'])
    if Path(folder).resolve()!=dest.resolve() or Path(cmd[-1]).resolve()!=(dest/'dsh_server.py').resolve():
        raise ValueError('插件启动路径不一致，请重新安装。')
    # Two POSIX venvs can have the same symlink target but different packages.
    target=Path(cmd[0])
    actual=Path(sys.executable)
    match=(target.resolve()==actual.resolve() if os.name=='nt' else target==actual)
    if not match or cmd[1:-1]!=['-B','-X','utf8']:
        raise ValueError('Python 路径或启动参数已变化，请重新安装。')
    calls=[('initialize',dict(protocolVersion='2025-06-18',capabilities={},clientInfo={'name':'notescope-check','version':VERSION})),
           ('tools/list',{}),('tools/call',dict(name='notescope_info',arguments={}))]
    # Smoke-test the required encoder without writing a video to disk.
    call(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i','color=size=240x320','-frames:v','1','-c:v','libx264','-f','null','-'])
    calls.append(('tools/call',dict(name='notescope_vision',arguments={})))
    msgs=[dict(jsonrpc='2.0',id=i,method=m,params=p) for i,(m,p) in enumerate(calls,1)]
    msgs.insert(1,dict(jsonrpc='2.0',method='notifications/initialized'))
    data=''.join(json.dumps(m)+'\n' for m in msgs).encode()
    raw=sp.run(cmd,cwd=folder,input=data,stdout=sp.PIPE,check=True,timeout=55)
    results=[json.loads(line)['result'] for line in raw.stdout.splitlines()]
    names={t['name'] for t in results[1]['tools']}
    wanted={'notescope_'+n for n in ('task','scan','reconcile','resume','info','inspect','chart','mix','render','status','vision','model_read','music_search','music_verify','evidence','verify','ready','library','pending','test')}
    if names!=wanted:raise ValueError('DSH 工具清单不完整。')
    schemas={t['name']:t['inputSchema'].get('properties',{}) for t in results[1]['tools']}
    if (schemas['notescope_test'].get('ai_review',{}).get('default') is not True or
            not {'action','review_id','decisions','code'}<=schemas['notescope_pending'].keys()):
        raise ValueError('待核复核参数不完整，请更新 DSH 插件。')
    chart=next(t['inputSchema'] for t in results[1]['tools'] if t['name']=='notescope_chart')
    if ('chart' in chart['required'] or not {'chart_type','refresh_chart','replay','identify'}<=chart['properties'].keys()
            or 'title' not in chart['properties']['replay'].get('enum',[])
            or not (Path(folder)/'song_match.py').is_file()
            or not (Path(folder)/'chart_source.py').is_file()):
        raise ValueError('未加载自动查谱、缓存和内嵌图重看功能，请检查插件实际加载目录。')
    if 'checkpoint' not in schemas.get('notescope_reconcile',{}) or any(
        schemas.get('notescope_'+key,{}).get('review_scope',{}).get('default')!='focused'
        for key in ('resume',)
    ):
        raise ValueError('未加载局部复核入口，请核对 DSH 插件版本。')
    if results[3].get('isError'):raise ValueError(results[3]['content'][0]['text'])
    if results[3]['content'][-1].get('mimeType')!='image/jpeg':raise ValueError('截图检查失败。')
    info=json.loads(results[2]['content'][0]['text'])
    if info.get('tail_feedback',{}).get('revision')!=1 or not (Path(folder)/'tail_feedback.py').is_file():
        raise ValueError('未加载星星尾判定条复查，请检查插件实际加载目录。')
    if not info['tail_feedback'].get('opencv'):
        print('星星尾判定条复查需要 OpenCV。可按安装说明补齐视频分析依赖。')
    if info.get('chart_regions') != ['cn','jp']:
        raise ValueError('尚未加载国服与日服自动查谱，请检查插件实际加载目录。')
    if info.get('default_workflow')!='test' or info.get('modes')!={'test':'onnx_then_review'}:
        raise ValueError('请更新 DSH 插件，公开版分析应默认使用 /ns test。')
    if info['version']!=VERSION or not info['local_judgement'] or not all((dest/n).is_file() for n in ('command.mjs','workers.mjs','legacy_migration.mjs','paths.mjs')) or 'name: dsh-notescope' not in conf:
        raise ValueError('公开版版本或指令缺失')
    if not all(info['binaries'][n] for n in ('ffmpeg','ffprobe')):raise ValueError('媒体工具不可用。')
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
        node=runtime_node(bins)
        print('校验 Simai 谱面读取器，使用 '+node,flush=True)
        probe=sp.run([node,str(Path(folder)/'chart-reader.cjs')],input=json.dumps(sample).encode(),
                     stdout=sp.PIPE,stderr=sp.PIPE,cwd=folder,env=env,timeout=12)
        if probe.returncode!=0:raise ValueError('安装目录内 Simai 读取失败，请核对 Node.js 及安装包。')
        parsed=json.loads(probe.stdout)
        if parsed['warn'] or [n['k'] for n in parsed['items']]!=[1,2,3,4]:
            raise ValueError('安装目录内 Simai 难度或计数核验失败。')
    print(f'NoteScope v{VERSION} 已通过工具清单、局部复核入口和图片输出检查，已检查可用的谱面读取器。',flush=True)

def legacy_windows_bundle(dest):
    """Recognize the previous Windows layout for registration changes only."""
    if os.name != 'nt':
        return False
    import re
    base = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'NoteScope' / 'DSH'
    if not base.is_absolute() or base.resolve() != base:
        return False
    if dest.name != 'bundle' or dest.parent.parent != base:
        return False
    try:
        for name in ('package.json', 'cordis.patch.yml', 'command.mjs', 'dsh_server.py'):
            item = dest / name
            if not item.is_file() or item.resolve() != item:
                return False
        meta = dest / 'package.json'
        if meta.stat().st_size > 64 * 1024:
            return False
        info = json.loads(meta.read_text('utf-8-sig'))
        version = info.get('notescopeVersion', info.get('version'))
        return bool(info.get('name') == NAME and info.get('main') == './command.mjs'
                    and info.get('dsh', {}).get('bundle', {}).get('patch') == './cordis.patch.yml'
                    and isinstance(version, str) and re.fullmatch(r'1\.0\.\d+(?:\.\d+)?', version)
                    and re.fullmatch(re.escape(version) + '-[0-9a-f]{12}', dest.parent.name))
    except (AttributeError, OSError, ValueError, RuntimeError):
        return False


def registered_path(profile):
    if not installed(profile):raise ValueError('当前配置还未启用 NoteScope。')
    dep=manifest(profile)['dependencies'][NAME]
    if not dep.startswith('file:'):raise ValueError('此同名插件由其他来源安装，当前安装器不会替换它。')
    dest=(HOME/'profiles'/profile/dep[5:]).resolve()
    if not dest.is_relative_to(APP.resolve()) and not legacy_windows_bundle(dest):
        raise ValueError('同名包来自另一目录，请先在 DSH 检查来源。')
    return dest

def verify_registration(profile,dest):
    # The CLI resolves commands from node_modules, and the MCP server from the bundle.
    target=HOME/'profiles'/profile/'node_modules'/NAME
    for name in ('cordis.patch.yml','command.mjs','workers.mjs','legacy_migration.mjs','paths.mjs'):
        if not (target/name).is_file() or (target/name).read_bytes()!=(dest/name).read_bytes():
            raise ValueError('DSH 已注册的 '+name+' 与本机版本不一致，请重新安装。')

def install_r8():
    import importlib.util
    plugin=ROOT/'plugins/notescope/r8_review.py'
    base=ROOT.parent
    if base.name=='app' and (base.parent/'manage_models.py').is_file():
        base=base.parent
    source=base/'supplements/r8/models'
    if not source.is_dir():
        print('当前目录只有程序。完整包或更新包附带 R8 G11，已安装的模型会保留。')
        return
    spec=importlib.util.spec_from_file_location('r8_review',plugin)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print('R8 G11',module.deploy(source),flush=True)


def run(action,profile):
    if profile not in PROFILES:raise ValueError('请选择 desktop、web 或 tui。')
    dsh=cli()
    print('DeepSeek Harness  /  '+profile,flush=True)
    call([dsh,'--version'])
    m=manifest(profile)
    if action=='check':
        dest=registered_path(profile)
        if not dest.is_relative_to(APP.resolve()):
            # Do not start a server from an older registration just to check it.
            raise ValueError('检测到旧版 Windows 插件。请先选择安装或更新，原有副本会保留。')
        verify(dest)
        verify_registration(profile,dest)
        return
    if NAME in m.get('dependencies',{}):
        registered_path(profile)
    opts=['--config.offline=true','--config.package-import-method=copy']
    cmd=[dsh,'plugin','--profile',profile]
    if action=='remove':
        if not installed(profile):print('没有已安装的 NoteScope。');return
        call([*cmd,'remove',NAME,*opts],cwd=HERE)
        if installed(profile):raise ValueError('卸载未生效。')
        print('插件已移除。已保留工程、原片及本地版本副本。')
        return
    if action!='install':raise ValueError('支持 install、check、remove。')
    if profile=='tui' and not m:
        raise ValueError('当前 DSH 没有名为 tui 的配置。请使用桌面版或 Web 版。')
    dest=build(check_dependencies(dsh))
    install_r8()
    verify(dest)
    if not m:
        sp.run([dsh,'--profile',profile,'--dump-config'],stdout=sp.DEVNULL,check=True,timeout=60)
    if not installed(profile) or registered_path(profile)!=dest:
        call([*cmd,'add','file:./bundle',*opts],cwd=dest.parent)
    if registered_path(profile)!=dest:raise ValueError('DSH 注册路径未更新。')
    verify_registration(profile,dest)
    print('NoteScope 已安装到 '+profile+'。重启对应的 DSH，选择可接收图片的模型并新建对话。')
    print('附上手元说“分析手元”，或发送 /ns、/ns test。新分析统一使用本地 ONNX 判定。')

def main():
    print(f'NoteScope · 舞萌 DX 手元分析  v{VERSION}   |   DeepSeek Harness')
    if len(sys.argv)==3:return run(*sys.argv[1:])
    print('请从托盘退出 DSH。安装后附上视频说“分析手元”或发送 /ns test。')
    print('1  安装或更新桌面版（默认）    2  安装 Web 版    3  已有 tui 配置')
    print('4  检查插件                    5  卸载插件       0  退出')
    mode=input('选择数字并按回车  ').strip() or '1'
    if mode=='0':return
    if mode in ('1','2','3'):return run('install',PROFILES[int(mode)-1])
    if mode in ('4','5'):
        profile=input('选择 desktop、web 或 tui，回车默认 desktop  ').strip() or 'desktop'
        return run('check' if mode=='4' else 'remove',profile)
    raise ValueError('选项无效。')

if __name__=='__main__':
    try:main()
    except (EOFError,KeyboardInterrupt):sys.exit('已取消。')
    except sp.CalledProcessError as e:sys.exit('命令失败，请查看上方信息。若桌面版正在运行，请完全退出后重试。返回码 '+str(e.returncode))
    except FileNotFoundError as exc:sys.exit('未完成，缺少文件或程序 '+str(exc.filename or exc))
    except Exception as exc:sys.exit('未完成。'+str(exc)[:600])
