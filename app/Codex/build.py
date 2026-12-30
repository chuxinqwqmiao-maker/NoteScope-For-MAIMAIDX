"""Build the standalone Windows installer and the matching Codex source ZIP."""
import hashlib,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent.parent
sys.path.insert(0,str(REPO))
import engine_build
VERSION=engine_build.version()
ENGINE_FILES=engine_build.files()
ENGINE_ID=VERSION+'-'+engine_build.ident(ENGINE_FILES)
dest=Path(sys.argv[1] if len(sys.argv)>1 else ROOT/'dist').resolve()
dest.mkdir(parents=True,exist_ok=True)
files=['test_training_media.py','TRAINING.md','test_practice_delivery.py','Install.cmd','test_model.py','test_stage_usage.py','test_independent.py','test_recap.py','test_focus.py','test_task_store.py','test_restart.py','test_layout.py','test_beta.py','requirements.txt','sample.csv','LICENSE',
       'setup_codex.py','build.py','README.md','.agents/plugins/marketplace.json']
SHARED=['test_pending.py','test_export_dir.py','test_export_flow.py','test_r16.py','test_optical_evidence.py','test_tail_feedback.py','test_slides.py','test_hotfix.py','test_gauge.py','test_feedback.py','test_sequence_review.py','test_dual_review.py','test_effects.py','test_workflow.py','test_modes.py','test_analysis.py','test_upper.py']
payload={f:(ROOT/f).read_text('utf-8-sig') for f in files}
for name in ('codex_server.py','codex_usage.py','training_media.py','.mcp.json',
             '.codex-plugin/plugin.json','skills/ns/SKILL.md'):
    payload['plugins/notescope/'+name]=(REPO/'plugins/Codex'/name).read_text('utf-8-sig')
payload['plugins/notescope/engine_loader.py']=(REPO/'engine'/'engine_loader.py').read_text('utf-8-sig')
for name in SHARED:
    payload[name]=(REPO/'tests'/'shared'/name).read_text('utf-8-sig')
engine_payload={name:data.decode('utf-8-sig') for name,data in ENGINE_FILES.items()}
for f,s in payload.items():
    if f=='build.py':continue
    if any(t in s for t in ('vd_source=','libfile_','sk-proj-','/new-chat/','asset://',':/Users/',':/Documents/',':/Videos/','\\Users\\')):
        raise ValueError('Review release content: '+f)
for f,s in engine_payload.items():
    if any(t in s for t in ('vd_source=','libfile_','sk-proj-','/new-chat/','asset://',':/Users/',':/Documents/',':/Videos/','\\Users\\')):
        raise ValueError('Review release content: engine/'+f)
tag=hashlib.sha256(repr(payload).encode()).hexdigest()[:10]
def literal(mapping):
    return '{\n'+''.join(repr(k)+':(\n'+''.join(' '+repr(line)+'\n' for line in v.splitlines(True))+'),\n' for k,v in mapping.items())+'}\n'
header='@chcp 65001 >nul & python -B -X utf8 -x "%~f0" %* & (if not defined NOTESCOPE_TEST pause) & exit /b\n'
body="""# NoteScope - MIT - Codex, local installer and sources
from pathlib import Path
import sys,os,subprocess,json,tempfile,shutil
VERSION='__VERSION__'
IDENT='__IDENT__'
def notescope_home():
    override=(os.environ.get('NOTESCOPE_HOME') or '').strip()
    if override:return Path(override).expanduser().resolve()
    if sys.platform=='win32':
        base=(os.environ.get('LOCALAPPDATA') or '').strip()
        base=Path(base) if base and Path(base).is_absolute() else Path.home()/'AppData'/'Local'
    elif sys.platform=='darwin':
        base=Path.home()/'Library'/'Application Support'
    else:
        base=(os.environ.get('XDG_DATA_HOME') or '').strip()
        base=Path(base) if base and Path(base).is_absolute() else Path.home()/'.local'/'share'
    return (base/'NoteScope').resolve()
def install_engine():
    target=notescope_home()/'engine'/IDENT
    expected={name:src.encode('utf8') for name,src in engine.items()}
    def check(folder):
        actual={p.name:(None if p.is_symlink() or not p.is_file() else p.read_bytes()) for p in folder.iterdir() if p.name!='__pycache__' and not p.name.startswith('.')}
        if actual!=expected:sys.exit('共享 engine 内容与标识不一致，请先备份：'+str(folder))
        return folder
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_dir():sys.exit('共享 engine 目录异常：'+str(target))
        return check(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.engine-',dir=target.parent))
    try:
        for name,src in engine.items():
            (stage/name).write_bytes(src.encode('utf8'))
        try:
            stage.rename(target)
        except OSError:
            if target.exists() or target.is_symlink():
                if target.is_symlink() or not target.is_dir():sys.exit('共享 engine 目录异常：'+str(target))
                check(target)
            else:raise
    finally:
        if stage.exists():shutil.rmtree(stage,ignore_errors=True)
    return check(target)
engine=__ENGINE__
files=__PAYLOAD__
def start():
    edest=install_engine()
    home=notescope_home()/'Codex'/'Source-__VERSION__-__TAG__'
    for name,src in files.items():
        f=home/name
        f.parent.mkdir(parents=True,exist_ok=True)
        if f.exists():
            if f.read_text('utf-8-sig')!=src:sys.exit('检测到本机源码已更改，请备份后再试。'+str(f))
        else:
            with f.open('x',encoding='utf8') as out:out.write(src)
    ptr=home/'plugins'/'notescope'/'engine.json'
    ptr.parent.mkdir(parents=True,exist_ok=True)
    ptr.write_bytes(json.dumps({'path':str(edest),'version':VERSION,'id':IDENT},ensure_ascii=False,indent=2).encode('utf8'))
    os.environ['NOTESCOPE_ENGINE']=str(edest)
    return subprocess.call([sys.executable,'-B','-X','utf8',str(home/'setup_codex.py'),*sys.argv[1:]],cwd=home)
if __name__=='__main__':sys.exit(start())
"""
body=body.replace('__VERSION__',VERSION).replace('__IDENT__',ENGINE_ID).replace('__TAG__',tag).replace('__ENGINE__',literal(engine_payload)).replace('__PAYLOAD__',literal(payload))
setup=dest/f'NoteScope-Codex-Setup-{VERSION}.cmd'
setup.write_bytes((header+body).replace('\n','\r\n').encode())
archive=dest/f'NoteScope-Codex-{VERSION}-Windows.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for n,s in payload.items():
        if n.endswith('.cmd'):s=s.replace('\n','\r\n')
        entry=zipfile.ZipInfo('NoteScope-Codex-'+VERSION+'/'+n, (2026,1,1,0,0,0))
        entry.create_system=3
        entry.external_attr=0o100644 << 16
        z.writestr(entry,s.encode('utf8'),compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(archive) as z:
    if z.testzip() is not None or len(z.namelist())!=len(payload):raise ValueError('发行包回读失败')
print('OK',setup.name,archive.name,len(payload),'files')
