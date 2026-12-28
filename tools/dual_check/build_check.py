# SPDX-License-Identifier: MIT
"""Build a source-only diagnostic ZIP from the public source tree."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
APP = ROOT / 'app'
sys.path.insert(0, str(ROOT))
import engine_build

MODULES = (
    'audio_mix button_rim calibrate core detector dual_review dx_net dx_scan focused gauge_review '
    'hit_effect miss_review model_review motion_review music_source native_review neural '
    'r61_review rim_alignment score_review sequence_review server session_store sight '
    'slide_review strike_review tail_feedback timeline_frames workflow notescope_paths notescope_version'
).split()
VERSION = engine_build.version()
PACKAGE = 'NoteScope-v' + VERSION + '-Dual-Check'


def build(target):
    engine = engine_build.files()
    data = {name:(HERE/name).read_text('utf-8-sig') for name in ('check.py','Check.cmd','README.md')}
    data['使用说明.txt'] = data.pop('README.md').partition('## 从源码构建')[0].strip()+'\n'
    data['Check.cmd'] = data['Check.cmd'].replace('\n','\r\n')
    data['NoteScope-Check-Review.html'] = (HERE/'NoteScope-Check-Review.html').read_text('utf8')
    data['LICENSE'] = (APP/'LICENSE').read_text('utf8')
    version = VERSION
    if version!='1.0.3.4':
        raise ValueError('Revalidate the diagnostic against this new baseline before packaging.')
    data['engine/.codex-plugin/plugin.json'] = json.dumps({'version':version})
    for name in MODULES:
        data['engine/'+name+'.py']=engine[name+'.py'].decode('utf-8-sig')
    for name,text in data.items():
        if name.endswith('.py'):
            compile(text,name,'exec')
        if any(k in text for k in ('vd_source=','libfile_','sk-proj-','/new-chat/','asset://',
                                   ':/Users/',':/Documents/',':/Videos/','\\Users\\','practice\\',
                                   '"source_stamp":','"review_id": "')):
            raise ValueError('Review file before packaging: '+name)
    target.mkdir(parents=True,exist_ok=True)
    dest = target/(PACKAGE+'.zip')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for name,text in sorted(data.items()):
            info = zipfile.ZipInfo(PACKAGE+'/'+name,(2026,1,1,0,0,0))
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,text.encode('utf8'),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        if len(z.namelist())!=len(data) or z.testzip() is not None:
            raise ValueError('ZIP verification failed')
    print(dest.name,len(data),'files',dest.stat().st_size,'bytes',hashlib.sha256(dest.read_bytes()).hexdigest())
    return dest


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('dest',type=Path)
    build(args.parse_args().dest)
