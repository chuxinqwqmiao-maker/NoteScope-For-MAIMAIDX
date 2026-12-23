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

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
HEADS = ('sequence', 'strip', 'feedback', 'timing', 'glyph', 'impact', 'arrival',
         'motion', 'bloom', 'contact', 'rim', 'strike', 'ribbon')
FILES = {'judge.onnx', 'dx-simple.npz', 'judge.bundle.json'} | {'judge.'+k+'.onnx' for k in HEADS}
VERSION = 'v1.0.0'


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


def preflight(full=False):
    verify(MODELS)
    print('NoteScope '+VERSION+' · 已核验 14 个 ONNX、DX 参数和配套清单。', flush=True)
    cmd = [sys.executable, '-B', '-u', '-X', 'utf8', str(ROOT/'app/quickcheck.py'), '--models', str(MODELS)]
    if full:
        cmd.append('--full')
    result = subprocess.run(cmd, cwd=ROOT/'app')
    require(result.returncode == 0, '本机自检未完成，请检查提示。没有写入桌面配置。')


def destination():
    return Path.home().resolve() / '.notescope' / 'models'


def check_location(target):
    home = Path.home().resolve()
    require(target == home/'.notescope'/'models' and target.resolve() == target,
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
        return '同一套模型已经就绪，未重复写入。'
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
        staged.rename(target)
    verify(target)
    return '模型已启用。安装对应插件后，重启客户端并新建会话。'


def main():
    p = argparse.ArgumentParser(description='NoteScope '+VERSION+' 本机模型。默认只做自检。')
    p.add_argument('action', nargs='?', choices=['check', 'enable', 'verify'], default='check')
    p.add_argument('--full', action='store_true', help='再运行应用程序隔离回归')
    args = p.parse_args()
    if args.action == 'verify':
        verify(MODELS)
        print('16 个运行文件校验通过。尚未调用推理。')
        return
    preflight(args.full)
    if args.action == 'enable':
        target = destination()
        print('准备将模型复制到 '+str(target))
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
