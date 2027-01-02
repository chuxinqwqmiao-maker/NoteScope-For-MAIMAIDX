"""Build the standalone Windows installer and the matching Codex source ZIP."""
import hashlib,sys,zipfile
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
VERSION=json.loads((ROOT/'plugins/notescope/.codex-plugin/plugin.json').read_text('utf8'))['version']
dest=Path(sys.argv[1] if len(sys.argv)>1 else ROOT/'dist').resolve()
dest.mkdir(parents=True,exist_ok=True)
files=['test_training_media.py','TRAINING.md','test_practice_delivery.py','Install.cmd','test_model.py','test_pending.py','test_compact.py','test_color_trace.py','test_export_dir.py','test_export_flow.py','test_r16.py','test_optical_evidence.py','test_tail_feedback.py','test_slides.py','test_hotfix.py','test_gauge.py','test_stage_usage.py','test_independent.py','test_feedback.py','test_recap.py','test_sequence_review.py','test_dual_review.py','test_effects.py','test_workflow.py','test_focus.py','test_task_store.py','test_restart.py','test_layout.py','test_upper.py','test_beta.py','test_modes.py','test_analysis.py','test_legacy_migration.py','requirements.txt','sample.csv','LICENSE',
       'setup_codex.py','build.py','README.md','.agents/plugins/marketplace.json']
files+=['plugins/notescope/'+n for n in (
    'legacy_migration.py','detector.py','hit_effect.py','dx_net.py','train_dx.py','dx_scan.py','local_review.py','score_local.py','slide_review.py','miss_review.py','rim_counter.py','gauge_review.py','gauge_fusion.py','gauge_view.py','score_glare.py','gauge_estimate.py','gauge.html','score_review.py','focused.py','handoff.py','session_store.py','run_usage.py','usage_stages.py','workflow.py','calibrate.py','audit.html','studio.py','training_media.py','requirements-c.txt','practice_db.py','practice_delivery.py','neural.py','dual_review.py','sequence_review.py','tail_feedback.py','motion_review.py','native_review.py','strike_review.py','timeline_frames.py','closeup.py','button_rim.py','rim_alignment.py','rhythm_alignment.py','test_prep.py','song_match.py','chart_source.py','server.py','core.py',
    'audio_mix.py','music_source.py','sight.py','render.py','arcade.py','appearance.py','Nunito.b64','Nunito-OFL.txt','Orbit.b64','Orbit-OFL.txt',
    'player.html','recap.py','r61_review.py','r8_review.py','r16_review.py','optical_evidence.py','pending_review.py','compact_reply.py','export_dir.py','recap.js','model_review.py','chart-reader.cjs','chart.js','scoring.js','codex_server.py','codex_usage.py','.mcp.json',
    '.codex-plugin/plugin.json','skills/ns/SKILL.md')]
payload={f:(ROOT/f).read_text('utf-8-sig') for f in files}
for f,s in payload.items():
    if f=='build.py':continue
    if any(t in s for t in ('vd_source=','libfile_','sk-proj-','/new-chat/','asset://',':/Users/',':/Documents/',':/Videos/','\\Users\\')):
        raise ValueError('Review release content: '+f)
tag=hashlib.sha256(repr(payload).encode()).hexdigest()[:10]
header='@chcp 65001 >nul & python -B -X utf8 -x "%~f0" %* & (if not defined NOTESCOPE_TEST pause) & exit /b\n'
body="""# NoteScope - MIT - Codex, local installer and sources
from pathlib import Path
import sys,os,subprocess
files=__PAYLOAD__
def start():
    home=Path(os.environ.get('LOCALAPPDATA') or Path.home())/'NoteScope'/'Codex'/'Source-__VERSION__-__TAG__'
    for name,src in files.items():
        f=home/name
        f.parent.mkdir(parents=True,exist_ok=True)
        if f.exists():
            if f.read_text('utf-8-sig')!=src:sys.exit('检测到本机源码已更改，请备份后再试。'+str(f))
        else:
            with f.open('x',encoding='utf8') as out:out.write(src)
    return subprocess.call([sys.executable,'-B','-X','utf8',str(home/'setup_codex.py'),*sys.argv[1:]],cwd=home)
if __name__=='__main__':sys.exit(start())
"""
src='{\n'+''.join(repr(k)+':(\n'+''.join(' '+repr(line)+'\n' for line in v.splitlines(True))+'),\n' for k,v in payload.items())+'}\n'
body=body.replace('__TAG__',tag).replace('__VERSION__',VERSION).replace('__PAYLOAD__',src)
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
