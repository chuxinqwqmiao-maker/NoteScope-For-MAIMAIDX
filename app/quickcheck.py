"""NoteScope Windows 自检。只使用合成样例，命令不会安装、登记插件或访问默认训练库。"""
from pathlib import Path
from importlib.util import find_spec
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT.parent / 'engine'
PLUGINS = ROOT.parent / 'plugins'
VERSION = '1.0.3.6'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(argv, cwd, env, data=b'', timeout=90):
    result = subprocess.run(argv, cwd=cwd, env=env, input=data, capture_output=True, timeout=timeout)
    if result.returncode:
        diagnostic = (result.stdout + result.stderr).decode('utf8', 'replace')[-1100:]
        raise RuntimeError(f'{Path(str(argv[0])).name} 自检失败。{diagnostic}')
    return result.stdout


def isolated(directory, models):
    # Fresh paths even when the invoking shell already points to production data.
    inherited = {'SYSTEMROOT', 'SYSTEMDRIVE', 'WINDIR', 'COMSPEC', 'PATHEXT', 'PATH',
                 'PROGRAMFILES', 'PROGRAMW6432', 'PROGRAMFILES(X86)', 'COMMONPROGRAMFILES',
                 'PROCESSOR_ARCHITECTURE', 'NUMBER_OF_PROCESSORS', 'OS', 'TZ', 'LANG', 'LC_ALL'}
    env = {k: v for k, v in os.environ.items() if k.upper() in inherited}
    for sub in ('Local', 'Roaming', 'config'):
        (directory/sub).mkdir(exist_ok=True)
    env.update(USERPROFILE=str(directory), HOME=str(directory), LOCALAPPDATA=str(directory/'Local'),
               APPDATA=str(directory/'Roaming'), XDG_CONFIG_HOME=str(directory/'config'))
    env.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='1', NOTESCOPE_DEVICE='cpu',
               NOTESCOPE_HOME=str(directory / 'notescope'),
               NOTESCOPE_TASK_HOME=str(directory / 'tasks'), NOTESCOPE_LIBRARY=str(directory / 'empty.db'),
               NOTESCOPE_R8_MODELS=str(models.parent / 'supplements/r8/models'),
               NOTESCOPE_R16_MODELS=str(models.parent / 'supplements/r16/models'),
               NOTESCOPE_DX_MODEL=str(models / 'dx-simple.npz'), NOTESCOPE_JUDGE_MODEL=str(models / 'judge.onnx'),
               NOTESCOPE_STATIC='', NOTESCOPE_CHARTS=str(directory / 'charts'),
               CODEX_HOME=str(directory / 'codex'), DSH_HOME=str(directory / 'dsh'),
               CODEX_THREAD_ID='invalid', NOTESCOPE_TEST='1', TEMP=str(directory),
               TMPDIR=str(directory), TMP=str(directory))
    return env


def model_probe():
    # Runs in a subprocess with the shared engine on the module path.
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(ENGINE))
    import neural
    import dx_net
    net = neural.load({})
    neural.predict(net, Image.new('RGB', (180, 140)))
    extra = getattr(net, 'temporal', {})
    for name, model in extra.items():
        args = {v.name: np.zeros([1, *v.shape[1:]], dtype=np.float32)
                for v in model.net.get_inputs()}
        outputs = model.net.run(None, args)
        require(all(np.isfinite(o).all() for o in outputs), f'{name} 输出异常')
    dx = dx_net.load()
    if dx_net.location().is_file():
        require(dx and all(np.isfinite(a).all() for arrays in dx.values() for a in arrays), 'DX 参数不完整')
    import r8_review, r16_review
    r16 = r16_review.status(probe=True)
    if r16['state'] != 'absent':
        require(r16.get('tested') == 10, 'R16 未能通过推理自检')
    r8 = r8_review.status(probe=True)
    if r8['state'] != 'absent':
        require(r8.get('tested') == 10, 'R8 G11 未能通过推理自检')
    print(json.dumps(dict(models=1 + len(extra), r8=r8.get('tested',0), r16=r16.get('tested',0), dx=sorted(dx), provider=net.provider)))


def verify_adapter(name, env, weights):
    folder = PLUGINS / name
    server = 'codex_server.py' if name == 'Codex' else 'dsh_server.py'
    env = dict(env, PYTHONPATH=str(ENGINE))
    requests = [('initialize', {'protocolVersion': '2025-06-18', 'capabilities': {},
                                'clientInfo': {'name': 'notescope-preflight', 'version': VERSION}}),
                ('tools/list', {}), ('tools/call', {'name': 'notescope_info', 'arguments': {}}),
                ('tools/call', {'name': 'notescope_vision', 'arguments': {}})]
    retired = ('notescope_practice', 'notescope_analyze_by_ai', 'notescope_model_start')
    # Some clients keep the previous catalog across upgrades. Probe only empty
    # requests so even an accidentally retained tool cannot create a video job.
    requests.extend(('tools/call', {'name': key, 'arguments': {}}) for key in retired)
    msg = ''.join(json.dumps(dict(jsonrpc='2.0', id=ix, method=k, params=p))+'\n'
                  for ix, (k, p) in enumerate(requests, 1))
    py = [sys.executable, '-B', '-X', 'utf8']
    raw = run([*py, server], folder, env, msg.encode())
    start, tools, state, vision, *old = [json.loads(v)['result'] for v in raw.splitlines()]
    require(len(old) == len(retired) and all(item.get('isError') and '/ns test' in item['content'][0]['text']
                                             for item in old), name+' 不应接受旧版入口。')
    require(all(key in start.get('instructions', '') for key in ('分析手元','/ns test','notescope_ready'))
            and all(key not in start['instructions'] for key in retired), name+' 公开版分析引导不正确。')
    info = json.loads(state['content'][0]['text'])
    require(start['serverInfo']['version'] == info['version'] == VERSION
            and info['display_version'] == 'v'+VERSION and info['platform'] == name
            and info.get('chart_regions') == ['cn','jp'],
            name+' 清单和服务版本不一致')
    names = {k['name'] for k in tools['tools']}
    required = {'notescope_chart', 'notescope_music_search', 'notescope_music_verify',
                'notescope_ready', 'notescope_test', 'notescope_resume',
                'notescope_scan', 'notescope_task', 'notescope_render'}
    require(info.get('default_workflow')=='test' and info.get('modes')=={'test':'onnx_then_review'}
            and names.isdisjoint(retired) and info.get('first_tool')=='notescope_ready',
            name+' 公开版新分析入口必须是 /ns test')
    require(required <= names and len(names) == 20, f'{name} 入口不齐。{sorted(required-names)}')
    props = {t['name']: t['inputSchema']['properties'] for t in tools['tools']}
    require(all({'chart_type', 'note_total'} <= props[k].keys() for k in ('notescope_test','notescope_render'))
            and info.get('test_chart_checks') and info.get('test_argument_retry') and info.get('local_export_wait') and info.get('sync_binding')
            and 'wait_seconds' in props['notescope_status'], name+' 独立测试、参数更正或导出等待功能未生效')
    schema = next(t['inputSchema'] for t in tools['tools'] if t['name'] == 'notescope_chart')
    require('chart' not in schema['required'] and {'chart_type', 'refresh_chart', 'replay'} <= schema['properties'].keys()
            and info.get('chart_download') and info.get('chart_cache') and info.get('inline_replay')
            and info.get('preparation_limit', False) is None
            and info.get('focused_limits') == {'notes': 4, 'pages': None, 'splits': None},
            name+' 自动查谱、图片重看或按需预算功能未生效')
    pic = vision['content'][1]
    require(pic['type'] == 'image' and len(base64.b64decode(pic['data'], validate=True)) > 100,
            name+' 合成图片输出失败')
    print(f'  {name} v{VERSION} · {len(names)} 个工具，服务握手和图像输出正常')
    if shutil.which('node'):
        chart = dict(csv=False, text='&inote_5=(120){4}1,E\n&inote_6=(120){4}1,2,3,4,E', level=6)
        data = run(['node', str(ENGINE / 'chart-reader.cjs')], ENGINE, env, json.dumps(chart).encode())
        score = json.loads(data)
        require(not score['warn'] and [n['k'] for n in score['items']] == [1, 2, 3, 4], 'Simai 难度读取失败')
        print('  本地 Simai 读谱正常')
    if weights:
        result = run([*py, str(ROOT / 'quickcheck.py'), '--probe-models'], ENGINE, env)
        info = json.loads(result.splitlines()[-1])
        print(f"  真实权重自检 · {info['models']} 个基础网络，R8 {info['r8']} 个，R16 {info['r16']} 个，DX {len(info['dx'])} 组，{info['provider']}")
    return names


def main():
    parser = argparse.ArgumentParser(description='只读检查运行环境和双端服务，无需安装插件或登录。')
    parser.add_argument('--models', type=Path, help='可选，可信模型目录，需包含 judge.onnx')
    parser.add_argument('--full', action='store_true', help='另跑隔离回归，需要完整测试依赖和 Node.js')
    args = parser.parse_args()
    require(sys.version_info >= (3, 10), '需要 Python 3.10 或更高版本')
    require(sys.maxsize > 2**32, '请使用 64 位 Python')
    for module in ('PIL', 'numpy'):
        require(find_spec(module), '请先按 README 安装基础依赖')
    import PIL
    require(tuple(map(int, PIL.__version__.split('.')[:2])) >= (10, 1), '需要 Pillow 10.1 或更新版本')
    for cmd in ('ffprobe', 'ffmpeg'):
        require(shutil.which(cmd), f'请把 {cmd} 加入 PATH')
    if not shutil.which('node'):
        print('  缺少 Node.js，跳过 Simai 读谱，仍可使用 CSV。')
        require(not args.full, '完整回归需要 Node.js')
    if args.models:
        args.models = args.models.expanduser().resolve()
        require((args.models / 'judge.onnx').is_file(), '指定目录没有 judge.onnx')
        require(find_spec('onnxruntime'), '请先安装 onnxruntime')
    if args.full:
        require(find_spec('onnxruntime') and find_spec('cv2'), '完整回归需要 onnxruntime 和 OpenCV')
    print(f'NoteScope v{VERSION} · 只使用临时任务目录')
    with tempfile.TemporaryDirectory(prefix='NoteScope-check-') as tmp:
        home = Path(tmp)
        env = isolated(home, args.models or home / 'no-models')
        movie = str(home / '音画检查.mp4')
        run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=s=256x144:r=30:d=1',
             '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1', '-threads', '2',
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', movie], home, env)
        probe = run(['ffprobe', '-v', 'error', '-of', 'json', '-show_streams', movie], home, env)
        require({s['codec_name'] for s in json.loads(probe)['streams']} == {'h264', 'aac'}, '合成音画校验失败')
        print('  FFmpeg · H.264 和 AAC 编码、ffprobe 读回正常')
        require(verify_adapter('Codex', env, args.models) == verify_adapter('DSH', env, args.models),
                '双端工具名不一致')
        require(not (home / 'empty.db').exists(), '自检产生意外的训练库写入')
        if args.full:
            sys.stdout.flush()
            code = subprocess.call([sys.executable, '-B', '-X', 'utf8', 'runall.py', '--client', 'both',
                                    '--no-logs'], cwd=ROOT, env=isolated(home, home/'fixtures'))
            require(code == 0, '至少一项回归未通过')
            code = subprocess.call([sys.executable, '-B', '-X', 'utf8', 'test_release.py'],
                                   cwd=ROOT, env=isolated(home, home/'fixtures'))
            require(code == 0, '发行包验证未通过')
    if not args.models:
        print('  未指定模型目录，已跳过权重自检。可加 --models 并指向完整公开包里的 models 目录。')
    print('自检通过。本次未调用聊天助手或联网查谱，结果不代表手元识别准确率。')


if __name__ == '__main__':
    try:
        if sys.argv[1:] == ['--probe-models']:
            model_probe()
        else:
            main()
    except Exception as exc:
        sys.exit('未通过。'+str(exc))
