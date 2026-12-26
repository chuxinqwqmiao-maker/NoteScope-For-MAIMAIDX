"""Optional OCR for song titles only. Keep all game models and profiles intact."""
from pathlib import Path
import argparse
import hashlib
from importlib import metadata
import os
import subprocess
import sys

NAME = 'ch_PP-OCRv5_rec_mobile.onnx'
SIZE = 16631306
SHA256 = '5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5'
PACKAGE = Path(__file__).resolve().parent
RAPID = 'rapidocr-onnxruntime==1.2.3'


def verified(path):
    return (path.is_file() and not path.is_symlink() and path.stat().st_size == SIZE
            and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256)


def destination():
    if os.environ.get('NOTESCOPE_TASK_HOME'):
        home = Path(os.environ['NOTESCOPE_TASK_HOME']).expanduser()
    else:
        home = Path.home() / '.notescope'
    return home / 'card-reader' / NAME


def compatible():
    # Use the same interpreter as the launcher. Do not load a config from the ZIP.
    test = ('from rapidocr_onnxruntime import RapidOCR\n'
            'import onnxruntime, numpy, cv2')
    proc = subprocess.run([sys.executable, '-I', '-B', '-c', test],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=40)
    if proc.returncode:
        # -I excludes valid per-user installs. Retry from a non-package working
        # directory using normal site initialization, as the plugin does.
        proc = subprocess.run([sys.executable, '-B', '-c', test], cwd=Path(sys.executable).parent,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=40)
    return proc.returncode == 0


def install_if_requested(prompt):
    if compatible():
        return True
    print('当前 Python 无法加载本机读字组件，仍能看补图或按文字查谱。')
    packages = {str(d.metadata.get('Name') or '').lower().replace('_','-') for d in metadata.distributions()}
    if packages.intersection({'opencv-python-headless', 'opencv-contrib-python',
                              'opencv-contrib-python-headless', 'onnxruntime-gpu', 'onnxruntime-directml'}):
        print('检测到另一种 OpenCV 或 ONNX Runtime。为避免冲突，本工具不在此环境安装。')
        return False
    if 'rapidocr-onnxruntime' in packages:
        print('已安装 RapidOCR 但导入失败，请先检查客户端使用的 Python 环境。')
        return False
    if not prompt or not sys.stdin.isatty():
        print('请在插件使用的环境里安装 ' + RAPID + ' 后再试。')
        return False
    print('可用 pip 从配置的软件源下载 RapidOCR 和缺少的依赖，可能更改当前 Python 环境。')
    if input('需要安装请输入 Y，直接回车跳过  ').strip().upper() != 'Y':
        return False
    subprocess.run([sys.executable, '-B', '-m', 'pip', 'install', '--only-binary=:all:', RAPID],
                   check=True, timeout=420)
    return compatible()


def main():
    ap = argparse.ArgumentParser(description='NoteScope 曲名卡组件，默认仅自检')
    ap.add_argument('--enable', action='store_true', help='启用包内多语言文字识别权重')
    ap.add_argument('--prompt-deps', action='store_true', help='缺少组件时可选择是否装入当前 Python')
    args = ap.parse_args()
    src, dst = PACKAGE / NAME, destination()
    if not verified(src):
        print('压缩包内容不完整或校验不通过。请完整解压后再试。')
        return 2
    if dst.is_symlink() or dst.exists() and not verified(dst):
        print('已有同名但内容不同的文件，本工具不会覆盖。请保留旧文件并先核实。')
        return 2
    if not args.enable:
        print('多语言权重已启用。' if verified(dst) else '包内权重完整，尚未启用。')
        print('当前 Python 可以导入读字组件。' if compatible() else '当前 Python 暂时无法导入读字组件。')
        return 0
    if not install_if_requested(args.prompt_deps):
        print('未写入曲名卡权重。可以继续使用补图和文字候选。')
        return 3
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.parent.is_symlink():
            print('曲名卡目录为符号链接，已停止。请先确认目录。')
            return 2
        raw = src.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            return 2
        with dst.open('xb') as stream:
            stream.write(raw)
    if not verified(dst):
        print('未通过写入后校验。')
        return 2
    print('多语言曲名卡权重已就绪。未触碰判定模型。')
    print('重启客户端，新建会话，检查 song_lookup 中的 card_reader_revision=2、')
    print('card_reader_installed=true 和 multilingual_weights=verified。')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, subprocess.SubprocessError, EOFError) as exc:
        print('未完成启用。请检查 Python 环境、网络或目录权限。错误类型为',type(exc).__name__)
        sys.exit(1)
