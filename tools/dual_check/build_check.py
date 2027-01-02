# SPDX-License-Identifier: MIT
"""Build a source-only diagnostic ZIP from the public source tree."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'app'
MODULES = (
    'audio_mix button_rim calibrate compact_reply core detector dual_review dx_net dx_scan '
    'export_dir focused gauge_review '
    'hit_effect miss_review model_review motion_review music_source native_review neural '
    'pending_review r61_review rim_alignment score_review sequence_review server session_store sight '
    'slide_review strike_review tail_feedback timeline_frames usage_stages workflow legacy_migration'
).split()
PACKAGE = 'NoteScope-v1.1.0-Dual-Check'


def check_imports(base, files):
    """Fail packaging if the standalone engine would require the full plugin at startup."""
    local = {path.stem for path in base.glob('*.py')}
    included = set(MODULES)
    for name in MODULES:
        body = ast.parse(files['engine/'+name+'.py']).body
        checks = list(body)
        # These functions import helpers only when returning a result.
        for node in body:
            if isinstance(node, ast.FunctionDef) and (name, node.name) in {
                    ('neural', 'summary'), ('compact_reply', '_usage')}:
                checks.extend(node.body)
        for node in checks:
            if isinstance(node, ast.Import):
                deps = {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                deps = {node.module}
            else:
                continue
            missing = (deps & local) - included
            if missing:
                raise ValueError(f'{name}.py requires missing local modules {sorted(missing)}')


def build(target):
    base = ROOT/'Codex/plugins/notescope'
    data = {name:(HERE/name).read_text('utf-8-sig') for name in ('check.py','Check.cmd','README.md')}
    data['使用说明.txt'] = data.pop('README.md').partition('## 从源码构建')[0].strip()+'\n'
    data['Check.cmd'] = data['Check.cmd'].replace('\n','\r\n')
    data['NoteScope-Check-Review.html'] = (HERE/'NoteScope-Check-Review.html').read_text('utf8')
    data['LICENSE'] = (ROOT/'Codex/LICENSE').read_text('utf8')
    version = json.loads((base/'.codex-plugin/plugin.json').read_text('utf-8-sig'))['version']
    if version!='1.1.0':
        raise ValueError('Revalidate the diagnostic against this new baseline before packaging.')
    data['engine/.codex-plugin/plugin.json'] = json.dumps({'version':version})
    for name in MODULES:
        data['engine/'+name+'.py']=(base/(name+'.py')).read_text('utf-8-sig')
    check_imports(base, data)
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
