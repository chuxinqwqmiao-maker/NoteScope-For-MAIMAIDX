"""Local-only NoteScope model preflight and opt-in setup. Python 3.10+.
SPDX-License-Identifier: AGPL-3.0-only
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile

import notescope_paths

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
HEADS = ('sequence', 'strip', 'feedback', 'timing', 'glyph', 'impact', 'arrival',
         'motion', 'bloom', 'contact', 'rim', 'strike', 'ribbon')
FILES = {'judge.onnx', 'dx-simple.npz', 'judge.bundle.json'} | {'judge.'+k+'.onnx' for k in HEADS}
VERSION = 'v1.0.3.6'


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda: f.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def require(condition, text):
    if not condition:
        raise ValueError(text)


def verify(folder):
    expected = json.loads((ROOT / 'data/model-files.json').read_text('utf-8-sig'))
    require(set(expected) == FILES, '清单不完整')
    require(folder.is_dir() and folder.resolve() == folder, '模型目录不存在或经过重定向')
    require({x.name for x in folder.iterdir()} == FILES, '模型目录内容有增减')
    for name, wanted in expected.items():
        path = folder/name
        require(path.is_file() and path.resolve() == path and digest(path) == wanted,
                '文件有变动或缺失 '+name)
    meta = json.loads((folder / 'judge.bundle.json').read_text('utf-8-sig'))
    require(set(meta) == {'schema', 'judge', *HEADS} and meta['schema'] == 'NoteScope/Temporal-1',
            '配套清单与版本不匹配')
    for name in ('judge', *HEADS):
        f = 'judge.onnx' if name == 'judge' else 'judge.'+name+'.onnx'
        require(meta[name] == expected[f], '模型组合不匹配 '+name)


R61 = ROOT / 'supplements' / 'r6.1'
R61_INDEX = '8aa8c1d5225599f9c806f25fb49e0e49497ac6d33a23a901d08cbae98f35f87d'
R61_WORD = ('visual2', 'visual3')


def r61_index():
    index = R61 / 'networks.json'
    require(index.resolve() == index and digest(index) == R61_INDEX, 'R6.1 网络清单校验失败')
    return json.loads(index.read_text('utf8'))


def r8_runtime():
    import importlib.util
    spec = importlib.util.spec_from_file_location('r8_review',ROOT/'engine/r8_review.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R8 = ROOT/'supplements/r8'


def verify_r8():
    runtime = r8_runtime()
    meta = json.loads((R8/'networks.json').read_text('utf8'))
    require({name+'.onnx' for name in meta} == set(runtime.WEIGHTS),'R8 网络清单不完整。')
    for name, info in meta.items():
        runtime.payload(R8/'models',name+'.onnx')
        require(info['sha256']==runtime.WEIGHTS[name+'.onnx'] and
                digest(R8/'parameters'/(name+'.npz'))==info['weights_sha256'],'R8 模型与参数不一致。')


def deploy_r8():
    verify_r8()
    return r8_runtime().deploy(R8/'models')


R16 = ROOT/'supplements/r16'


def r16_runtime():
    import importlib.util
    spec = importlib.util.spec_from_file_location('r16_review',ROOT/'engine/r16_review.py')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT/'engine'))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def verify_r16():
    runtime = r16_runtime()
    meta = json.loads((R16/'networks.json').read_text('utf8'))
    names = {k for k,v in meta.items() if v['group']=='models'}
    require(names==set(runtime.WEIGHTS), 'R16 模型清单不完整。')
    for k in sorted(names):
        runtime.payload(R16/'models',k)
        require(meta[k]['sha256']==runtime.WEIGHTS[k], 'R16 权重不符。')
    research = {s+str(i)+'.onnx' for s in ('top','tally') for i in (0,1)}
    require(set(meta)-names==research and all(meta[k]['group']=='research' and
            digest(R16/'research'/k)==meta[k]['sha256'] for k in research), 'R16 研究附件不符。')


def deploy_r16():
    verify_r16()
    return r16_runtime().deploy(R16/'models')


def verify_supplement():
    verify_r8()
    verify_r16()
    info = r61_index()
    require(len(info) == 15 and all(k in info for k in R61_WORD), 'R6.1 网络清单不完整')
    for section, ext, field in (('models', '.onnx', 'sha256'), ('parameters', '.npz', 'npz_sha256')):
        folder = R61 / section
        require({x.name for x in folder.iterdir()} == {k+ext for k in info}, 'R6.1 文件有增减')
        for key, spec in info.items():
            path = folder / (key+ext)
            require(path.resolve() == path and path.is_file() and digest(path) == spec[field],
                    'R6.1 文件校验失败 '+path.name)


def r61_destination():
    return notescope_paths.home() / 'r6.1'


def verify_words(folder):
    info = r61_index()
    require(folder.resolve() == folder and folder.is_dir() and
            {p.name for p in folder.iterdir()} == {k+'.onnx' for k in R61_WORD},
            'R6.1 目录内已有不同文件，已保留。')
    for k in R61_WORD:
        p = folder / (k+'.onnx')
        require(p.is_file() and p.resolve() == p and digest(p) == info[k]['sha256'],
                'R6.1 原有权重不匹配，已保留。')


def check_word_destination():
    target = r61_destination()
    require(target.resolve() == target and not target.is_symlink(), 'R6.1 目标目录不允许重定向')
    if target.exists():
        verify_words(target)


def deploy_words():
    verify_supplement()
    check_location(destination())
    verify(destination())
    check_word_destination()
    target = r61_destination()
    if target.exists():
        return '两套 R6.1 判定字模型已就绪，未重复写入。'
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='notescope-word-') as tmp:
        staged = Path(tmp) / 'r6.1'
        staged.mkdir()
        for name in R61_WORD:
            file = name+'.onnx'
            shutil.copyfile(R61/'models'/file, staged/file)
        verify_words(staged)
        check_word_destination()
        require(not target.exists(), 'R6.1 目标已存在，取消启用')
        staged.rename(target)
    verify_words(target)
    return 'R6.1 判定字建议已启用。重启客户端，新建会话使用 /ns test。'


def preflight(full=False):
    verify(MODELS)
    verify_supplement()
    print('NoteScope '+VERSION+' · 14 个基础网络、10 个 R8 判定字网络、10 个 R16 光学网络、4 个 R16 研究附件、15 个 R6.1 网络、DX 参数和清单已核验。', flush=True)
    cmd = [sys.executable, '-B', '-u', '-X', 'utf8', str(ROOT/'app/quickcheck.py'), '--models', str(MODELS)]
    if full:
        cmd.append('--full')
    result = subprocess.run(cmd, cwd=ROOT/'app')
    require(result.returncode == 0, '本机自检未完成，请检查提示。没有写入桌面配置。')


def destination():
    return notescope_paths.home() / 'models'


def check_location(target):
    require(target == notescope_paths.home()/'models' and target.resolve() == target,
            '请使用本机用户目录。目标不允许符号链接或目录联接。')


def deploy():
    target = destination()
    check_location(target)
    verify(MODELS)
    if target.exists():
        try:
            verify(target)
        except (ValueError, OSError) as err:
            raise ValueError('原目录中存在其他文件，已保留。请参考说明中的独立目录用法。') from err
        deploy_r8()
        deploy_r16()
        return '同一套模型已经就绪，未重复写入。R8 G11 与 R16 已核验。'
    target.parent.mkdir(parents=True, exist_ok=True)
    check_location(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='notescope-setup-') as tmp:
        staged = Path(tmp)/'models'
        staged.mkdir()
        for path in sorted(FILES):
            shutil.copyfile(MODELS/path, staged/path)
        verify(staged)
        require(not target.exists(), '目标已存在，取消启用')
        check_location(target)
        deploy_r8()
        deploy_r16()
        staged.rename(target)
    verify(target)
    return '模型已启用。安装对应插件后，重启客户端并新建会话。'


def main():
    p = argparse.ArgumentParser(description='NoteScope '+VERSION+' 本机模型。默认只做自检。')
    p.add_argument('action', nargs='?', choices=['check', 'enable', 'enable-r61', 'verify'], default='check')
    p.add_argument('--full', action='store_true', help='再运行应用程序隔离回归')
    args = p.parse_args()
    if args.action == 'verify':
        verify(MODELS)
        verify_supplement()
        print('基础模型目录、R8 G11、R16 和 R6.1 模型、可编辑参数校验通过。尚未调用推理。')
        return
    preflight(args.full)
    if args.action == 'enable-r61':
        if not destination().is_dir():
            raise ValueError('请先用 Enable-Models.cmd 或 python manage_models.py enable 启用基础模型。')
        verify(destination())
        check_word_destination()
        print('准备在独立目录启用两套判定字模型。原判与待核数不会改变。')
        print('目标目录 '+str(r61_destination()))
        if input('启用 R6.1 待核建议？输入 Y 继续，其他输入取消。 ').strip().upper()=='Y':
            print(deploy_words())
        else:
            print('已取消。')
        return
    if args.action == 'enable':
        target = destination()
        print('准备将基础模型复制到 '+str(target)+'，R8 和 R16 分别复制到同级 r8-g11 和 r16-optical。')
        print('不会替换其他权重，不会写入训练库。已设置自定义环境变量时，环境变量优先。')
        if input('确认启用？输入 Y 继续，其他输入取消。 ').strip().upper() == 'Y':
            print(deploy())
        else:
            print('已取消。')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit('未完成。'+str(exc))
    except (KeyboardInterrupt, EOFError):
        sys.exit('已取消。')
