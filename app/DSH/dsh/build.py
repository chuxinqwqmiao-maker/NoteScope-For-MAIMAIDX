"""Build the standalone Windows installer and the matching DSH source ZIP."""
import hashlib,sys,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=ROOT.parent.parent
sys.path.insert(0,str(REPO))
import engine_build
VERSION=engine_build.version()
dest=Path(sys.argv[1] if len(sys.argv)>1 else ROOT/'dist').resolve()
dest.mkdir(parents=True,exist_ok=True)
files=['test_practice_delivery.py','Install-DSH.cmd','test_model.py','test_pending.py','test_export_dir.py','test_export_flow.py','test_r16.py','test_optical_evidence.py','test_tail_feedback.py','test_slides.py','test_hotfix.py','test_gauge.py','test_stage_usage.py','test_independent.py','test_feedback.py','test_recap.py','test_sequence_review.py','test_dual_review.py','test_effects.py','test_workflow.py','test_focus.py','test_task_store.py','test_restart.py','test_layout.py','test_beta.py','test_modes.py','test_analysis.py','requirements.txt','sample.csv','LICENSE']
files+=['dsh/'+n for n in ['setup_dsh.py','test_command.mjs','test_workers.mjs','README.md','build.py']]
payload={f:(ROOT/f).read_text('utf-8-sig') for f in files}
for name in ['dsh_server.py','command.mjs','workers.mjs','paths.mjs','cordis.patch.yml','package.json']:
    payload['dsh/'+name]=(REPO/'plugins/DSH'/name).read_text('utf-8-sig')
for name,data in engine_build.files().items():
    payload['plugins/notescope/'+name]=data.decode('utf-8-sig')
payload['README.md']=payload['dsh/README.md']
for f,s in payload.items():
    if f=='dsh/build.py':continue
    if any(t in s for t in ('vd_source=','libfile_','sk-proj-','/new-chat/','asset://',':/Users/',':/Documents/',':/Videos/','\\Users\\')):
        raise ValueError('Review release content: '+f)
tag=hashlib.sha256(repr(payload).encode()).hexdigest()[:10]
header='@chcp 65001 >nul & python -B -X utf8 -x "%~f0" %* & (if not defined NOTESCOPE_TEST pause) & exit /b\n'
body="""# NoteScope - MIT - DeepSeek Harness, local installer and sources
from pathlib import Path
import sys,os,subprocess
files=__PAYLOAD__
def start():
    home=Path(os.environ.get('LOCALAPPDATA') or Path.home())/'NoteScope'/'DSH'/'Source-__VERSION__-__TAG__'
    for name,src in files.items():
        f=home/name
        f.parent.mkdir(parents=True,exist_ok=True)
        if f.exists():
            if f.read_text('utf-8-sig')!=src:sys.exit('检测到本机源码已更改，请备份后再试。'+str(f))
        else:
            with f.open('x',encoding='utf8') as out:out.write(src)
    return subprocess.call([sys.executable,'-B','-X','utf8',str(home/'dsh/setup_dsh.py'),*sys.argv[1:]],cwd=home)
if __name__=='__main__':sys.exit(start())
"""
src='{\n'+''.join(repr(k)+':(\n'+''.join(' '+repr(line)+'\n' for line in v.splitlines(True))+'),\n' for k,v in payload.items())+'}\n'
body=body.replace('__TAG__',tag).replace('__VERSION__',VERSION).replace('__PAYLOAD__',src)
setup=dest/f'NoteScope-DSH-Setup-{VERSION}.cmd'
setup.write_bytes((header+body).replace('\n','\r\n').encode())
archive=dest/f'NoteScope-DSH-{VERSION}-Windows.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for n,s in payload.items():
        if n.endswith('.cmd'):s=s.replace('\n','\r\n')
        entry=zipfile.ZipInfo('NoteScope-DSH-'+VERSION+'/'+n, (2026,1,1,0,0,0))
        entry.create_system=3
        entry.external_attr=0o100644 << 16
        z.writestr(entry,s.encode('utf8'),compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(archive) as z:
    if z.testzip() is not None or len(z.namelist())!=len(payload):raise ValueError('发行包回读失败')
print('OK',setup.name,archive.name,len(payload),'files')
