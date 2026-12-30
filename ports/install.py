"""Install the NoteScope v1.0.3.6 plugins on macOS or Linux, in the current account.
SPDX-License-Identifier: AGPL-3.0-only
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
APP = ROOT / 'app'
SELECTOR = 'notescope@notescope-local'
sys.path[:0] = [str(ROOT/'engine'), str(ROOT), str(APP/'Codex'), str(APP/'DSH/dsh')]
import notescope_paths
from notescope_version import VERSION
import engine_build
USER = notescope_paths.home()
PY_ENV = USER / 'engine' / 'runtime' / ('v' + VERSION)
PYTHON = PY_ENV / 'bin/python'
PLUGINS = USER / 'plugins'
CODEX = PLUGINS / 'Codex'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files():
    import pack_open
    import manage_models
    files = pack_open.verified_files()
    manage_models.verify(ROOT/'models')
    manage_models.verify_supplement()
    require(all(name in files for name in (
        'ports/install.py', 'ports/requirements.txt', 'app/Codex/setup_codex.py',
        'app/DSH/dsh/setup_dsh.py', 'plugins/DSH/command.mjs',
        'plugins/Codex/.mcp.json', 'engine/notescope_paths.py',
        'engine/notescope_version.py', 'engine/engine_loader.py', 'engine_build.py')),
        '安装目录不完整，请重新解压完整版。')
    return files


def engine_files(files):
    result = {name[len('engine/'):]: data for name, data in files.items()
              if name.startswith('engine/')}
    require(result, '安装目录缺少共享 engine 文件。')
    return result


def tool_paths(client):
    names = ['ffmpeg', 'ffprobe', 'node']
    if client in ('codex', 'both'):
        names.append('codex')
    if client in ('dsh', 'both'):
        names.append('dsh')
    missing = [name for name in names if not shutil.which(name)]
    require(not missing, '缺少 ' + '、'.join(missing) + '。请按 README 配置后，在同一终端重试。')
    paths = []
    for name in names[:3]:
        path = Path(shutil.which(name)).absolute()
        for parent in (path.parent, path.resolve().parent):
            require(os.pathsep not in str(parent), '工具路径含冒号，请改用其他安装目录。')
            if str(parent) not in paths:
                paths.append(str(parent))
    return paths


def runtime(args):
    action = args.action
    # Never resolve the venv interpreter symlink to the global Python.
    require(PY_ENV.resolve() == PY_ENV and PLUGINS.resolve() == PLUGINS,
            '安装目录指向其他位置，为保护已有文件，已停止。')
    if not PYTHON.is_file():
        require(action == 'install', '没有找到 NoteScope 的独立 Python 环境，请先安装。')
        require(not PY_ENV.exists() or (PY_ENV/'pyvenv.cfg').is_file(),
                '该目录已有其他文件，已保留。' + str(PY_ENV))
        print('正在创建独立 Python 环境，即将从 Python 软件源安装运行依赖。', flush=True)
        sp.run([sys.executable, '-I', '-m', 'venv', str(PY_ENV)], check=True)
    require((PY_ENV/'pyvenv.cfg').is_file(), '未识别此 Python 环境，已停止。')
    probe = [str(PYTHON), '-I', '-c', 'import sys; print(sys.prefix)']
    require(Path(sp.check_output(probe, text=True).strip()).resolve() == PY_ENV,
            'Python 环境路径不匹配。')
    if action == 'install':
        sp.run([str(PYTHON), '-I', '-m', 'pip', 'install', '--disable-pip-version-check',
                '-q', '-r', str(HERE/'requirements.txt')], check=True)
    sp.run([str(PYTHON), '-I', '-c', 'import cv2, onnxruntime, PIL, numpy; from rapidocr_onnxruntime import RapidOCR'], check=True)
    os.execv(str(PYTHON), [str(PYTHON), '-I', '-B', '-X', 'utf8', str(__file__),
                           action, args.client, '--profile', args.profile, '--in-runtime',
                           *(['--models'] if args.models else []),
                           *(['--r61'] if args.r61 else [])])


def materialize(files, paths, engine):
    # Keep only reviewed plugin files. No user settings, samples, or media.
    prefix = 'app/Codex/'
    mapping = {p[len(prefix):]: b for p, b in files.items()
               if p in (prefix + '.agents/plugins/marketplace.json', prefix + 'LICENSE')}
    for name, data in files.items():
        if name.startswith('plugins/Codex/'):
            mapping['plugins/notescope/' + name[len('plugins/Codex/'):]] = data
    mapping['plugins/notescope/engine_loader.py'] = files['engine/engine_loader.py']
    mapping['plugins/notescope/engine.json'] = engine_build.pointer(engine, engine_files(files))
    config = 'plugins/notescope/.mcp.json'
    data = json.loads(mapping[config])
    data['mcpServers']['notescope']['command'] = str(PYTHON)
    mapping[config] = json.dumps(data, indent=2, ensure_ascii=False).encode()
    mapping['plugins/notescope/runtime.json'] = json.dumps({'bins': paths}, ensure_ascii=False).encode()
    ident = hashlib.sha256()
    for name in sorted(mapping):
        ident.update(name.encode() + b'\0' + hashlib.sha256(mapping[name]).digest())
    dest = CODEX / (VERSION + '-' + ident.hexdigest()[:16])
    require(dest.resolve() == dest, 'Codex 安装目录被重定向。')
    CODEX.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=CODEX) as tmp:
            stage = Path(tmp)/'local'
            for name, content in mapping.items():
                path = stage/name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(content)
            stage.rename(dest)
    for name, content in mapping.items():
        path = dest/name
        require(path.resolve() == path and path.is_file() and path.read_bytes() == content,
                '本地插件文件已改变，已停止。请先备份 ' + str(path))
    return dest


def codex_run(action, files, paths, engine):
    import setup_codex as codex
    require(codex.VERSION == VERSION, 'Codex 插件版本不符。')
    current = codex.market()
    if current:
        require(current.parent == CODEX and current.is_dir(), '同名来源由其他安装方式管理，已保留。')
        catalog = json.loads((current/'.agents/plugins/marketplace.json').read_bytes())
        require([x.get('name') for x in catalog['plugins']] == ['notescope'], '同名来源包含其他插件，已保留。')
    if action == 'remove':
        if current:
            codex.call('plugin', 'remove', SELECTOR)
            codex.call('plugin', 'marketplace', 'remove', 'notescope-local')
            require(not codex.market(), '本地插件源仍在使用。')
        print('Codex 插件已移除。本地版本、权重和复盘数据均保留。')
        return
    if action == 'check':
        require(current, '尚未注册 Codex 插件。')
        return codex.verify(str(PYTHON))
    dest = materialize(files, paths, engine)
    if current == dest:
        codex.call('plugin', 'add', SELECTOR, '--json')
        return codex.verify(str(PYTHON))
    if current:
        codex.call('plugin', 'marketplace', 'remove', 'notescope-local')
    try:
        codex.add(dest)
        require(codex.market() == dest, 'Codex 没有加载本次安装目录。')
        codex.verify(str(PYTHON))
    except Exception:
        if codex.market() == dest:
            codex.call('plugin', 'marketplace', 'remove', 'notescope-local')
        if current:
            codex.add(current)
        raise


def menu():
    print(f'NoteScope v{VERSION}  |  macOS · Linux\n'
          '1  安装 Codex     2  安装 DSH Web     3  两端都安装\n'
          '4  安装 DSH 桌面版（已有桌面环境）      0  退出')
    choice = input('请选择数字，直接回车退出  ').strip()
    if choice in ('', '0'):
        sys.exit(0)
    require(choice in ('1', '2', '3', '4'), '选项无效。')
    client = {'1': 'codex', '2': 'dsh', '3': 'both', '4': 'dsh'}[choice]
    values = ['install', client, '--profile', 'desktop' if choice == '4' else 'web']
    print('将安装到 ' + str(USER) + '，首次安装需要联网下载 Python 依赖。')
    if input('同时启用随包的 14 个基础网络、10 个 R8 网络、10 个 R16 光学网络和 DX 参数？不会覆盖已有的其他权重。输入 Y 启用  ').strip().upper() == 'Y':
        values.append('--models')
        if input('再启用 R6.1 待核建议？它不改分数。输入 Y 启用  ').strip().upper() == 'Y':
            values.append('--r61')
    return values


def main():
    p = argparse.ArgumentParser(description='安装、检查、移除 NoteScope，或仅校验解压内容。')
    p.add_argument('action', choices=('install', 'check', 'remove', 'verify'))
    p.add_argument('client', nargs='?', choices=('codex', 'dsh', 'both'))
    p.add_argument('--profile', choices=('web', 'desktop', 'tui'), default='web',
                   help='DSH 的配置，默认 web')
    p.add_argument('--models', action='store_true', help='安装时启用随包模型，遇到不同文件即停止')
    p.add_argument('--r61', action='store_true', help='搭配 --models 启用 R6.1 待核建议')
    p.add_argument('--in-runtime', action='store_true', help=argparse.SUPPRESS)
    values = sys.argv[1:]
    if not values:
        values = menu() if sys.stdin.isatty() else ['--help']
    args = p.parse_args(values)
    require(sys.version_info >= (3, 10) and sys.maxsize > 2**32, '需要 64 位 Python 3.10 或更新版本。')
    require(not args.models or args.action == 'install', '--models 只适用于 install。')
    require(not args.r61 or args.models, '--r61 需要同时指定 --models。')
    files = verify_files()
    if args.action == 'verify':
        print('发行文件、14 个基础网络、10 个 R8 判定字网络、10 个 R16 光学网络、15 个 R6.1 网络和 DX 参数校验通过。未安装插件。')
        return
    require(sys.platform in ('darwin', 'linux'), '这是 macOS 和 Linux 入口。Windows 请用 .cmd 安装。')
    require(args.client, '请选择 codex / dsh / both。')
    require(os.geteuid() != 0, '请用自己的普通账号运行，不需要 sudo。')
    require(PLUGINS.resolve() == PLUGINS, '安装目录包含符号链接，已停止。')
    import setup_dsh
    import manage_models
    require(setup_dsh.VERSION == VERSION, 'DSH 插件版本不符。')
    if args.client in ('dsh', 'both'):
        setup_dsh.cli()
        if args.action != 'remove':
            setup_dsh.manifest(args.profile)
    if args.client in ('codex', 'both'):
        require(shutil.which('codex'), '未找到 codex 命令，请先安装 Codex CLI。')
    paths = []
    engine = None
    if args.action != 'remove':
        paths = tool_paths(args.client)
        if args.models:
            target = manage_models.destination()
            manage_models.check_location(target)
            if target.exists():
                try:
                    manage_models.verify(target)
                except (OSError, ValueError):
                    raise ValueError('已有不同的模型，文件已保留。请去掉 --models 后安装插件。') from None
        if args.r61:
            manage_models.check_word_destination()
        if not args.in_runtime:
            runtime(args)
        require(Path(sys.prefix).resolve() == PY_ENV and Path(sys.executable) == PYTHON,
                '未进入预期的独立 Python 环境。')
        shared = engine_files(files)
        if args.action == 'install':
            engine = engine_build.install(USER, shared)
            print('共享 engine 已就绪：' + str(engine), flush=True)
        elif args.action == 'check':
            engine = engine_build.destination(USER, shared)
            engine_build.verify(engine, shared)
        manage_models.preflight()
        if args.models:
            print(manage_models.deploy(), flush=True)
        elif args.action=='install' and manage_models.destination().is_dir():
            print('R8 G11', manage_models.deploy_r8(), flush=True)
            print('R16', manage_models.deploy_r16(), flush=True)
        if args.r61:
            print(manage_models.deploy_words(), flush=True)
        if any(os.getenv(k) for k in ('NOTESCOPE_JUDGE_MODEL', 'NOTESCOPE_DX_MODEL')):
            print('检测到自定义模型路径，运行时环境变量优先。')
        elif not (USER/'models/judge.onnx').is_file():
            print('未启用默认权重。独立判定需要模型，可用 install 加 --models 启用。')
    if args.client in ('codex', 'both'):
        codex_run(args.action, files, paths, engine)
    if args.client in ('dsh', 'both'):
        if engine is not None:
            setup_dsh.set_engine(engine)
        setup_dsh.run(args.action, args.profile)
    if args.action == 'install':
        print('请重新启动对应客户端，新建对话并附上手元。独立判定用 /ns test。')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit('已取消。')
    except (ValueError, RuntimeError, OSError, sp.SubprocessError, KeyError) as exc:
        sys.exit('未完成。' + str(exc)[:580])
