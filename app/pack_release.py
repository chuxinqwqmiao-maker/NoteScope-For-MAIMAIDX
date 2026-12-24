"""Build and verify the public distribution without copying the development tree."""
import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import zlib

ROOT = Path(__file__).resolve().parent
ADAPTERS = {
    'Codex': ('Codex/plugins/notescope/.codex-plugin/plugin.json', 'Codex/build.py'),
    'DSH': ('DSH/dsh/package.json', 'DSH/dsh/build.py'),
}
TOP_FILES = ('.gitattributes', '.gitignore', 'README.md', 'PRIVACY.md', 'NOTICE.md', 'CHANGELOG.md',
             'LICENSE', 'runall.py', 'quickcheck.py', 'Check-Windows.cmd',
             'pack_release.py', 'test_release.py')
FONTS = {
    'Nunito.b64': 'ad443e47990c5fc4b263693b3018b7807868263b8c42ccb1115e030158931960',
    'Orbit.b64': '061a67ac93afd3769947c9a7d6c74632d4f6969d7760656710b0910b8a88a46a',
}
TEXT = {'.py', '.cmd', '.cjs', '.js', '.mjs', '.json', '.yml', '.md', '.html', '.csv', '.txt'}
SENSITIVE = re.compile(
    r'(?i)(?:[a-z]:[\\/]+(?:users|documents|videos|downloads|notescopedata)[\\/]|'
    r'(?:/Users/|/home/)[\w.-]+/|(?:sk-(?:proj-)?|gh[pousr]_)[a-z0-9_-]{20,}|'
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----|AGE-SECRET-KEY-1[A-Z0-9]{40,}|'
    r'(?:api[_-]?key|password|access[_-]?token)["\x27]?\s*[:=]\s*["\x27][^"\x27\n]{12,}["\x27]|'
    r'(?:[?&]vd_source|[?&]access_token)=\w{6,}|[A-Za-z0-9+/]{144,}={0,2})')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def version():
    manifests = {name: json.loads((ROOT / path).read_text('utf-8-sig'))
                 for name, (path, _) in ADAPTERS.items()}
    v = manifests['Codex']['version']
    check(re.fullmatch(r'(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2,3}', v), '请使用三段或四段正式版号')
    dsh = manifests['DSH']
    # npm accepts three numeric components. Keep a fourth as build metadata.
    npm = '+'.join(v.rsplit('.', 1)) if v.count('.') == 3 else v
    check(dsh['version'] == npm and dsh.get('notescopeVersion', dsh['version']) == v, '两端版本不一致')
    check((ROOT / 'README.md').read_text('utf-8-sig').splitlines()[0] == '# NoteScope v'+v,
          'README 与清单版本不一致')
    check('## v'+v in (ROOT / 'CHANGELOG.md').read_text('utf-8-sig').splitlines(), '更新记录未同步')
    check(("VERSION = '"+v+"'") in (ROOT/'quickcheck.py').read_text('utf-8-sig').splitlines(),
          '自检版本未同步')
    for client in ADAPTERS:
        page = (ROOT/client/'plugins/notescope/audit.html').read_text('utf-8-sig')
        check('v'+v+'</small>' in page, '校验台版本未同步 '+client)
    return v


def audit(name, data):
    path = PurePosixPath(name)
    check(str(path) == name and path.parts and not path.is_absolute()
          and not any(x in name for x in ('\\', ':', '\x00')) and '..' not in path.parts
          and not any(x.endswith((' ', '.')) for x in path.parts), '不安全的发行路径')
    check(len(data) <= 2_000_000, '文件过大，请复查 '+name)
    if path.name in FONTS:
        check(name in {p+'/plugins/notescope/'+path.name for p in ADAPTERS}, '字体位置不符')
        compressed = base64.b64decode(b''.join(data.split()), validate=True)
        engine = zlib.decompressobj()
        font = engine.decompress(compressed, 200_000)
        check(engine.eof and not engine.unused_data and font.startswith(b'\0\1\0\0')
              and sha256(font).hexdigest() == FONTS[path.name], '字体与已核验版本不符 '+name)
        return
    check(path.name in {'.gitattributes', '.gitignore', 'LICENSE'} or path.suffix in TEXT,
          '不在允许范围的格式 '+name)
    content = data.decode('utf8')
    check('\x00' not in content and not SENSITIVE.search(content), '发现疑似私有数据，请人工检查 '+name)
    # Only the two command parser fixtures use synthetic Windows drive names.
    if name not in ('DSH/dsh/test_command.mjs', 'DSH/dsh/test_workers.mjs'):
        check(not re.search(r'(?i)(?<![\w:])[a-z]:[\\/](?=[\w.-]{2})', content),
              '请移除本机路径 '+name)
    if path.name.endswith('.json'):
        json.loads(content)


def local_bytes(name):
    file = ROOT / name
    check(file.resolve() == file and file.is_file(), '需要本地普通源码文件 '+name)
    source = file.read_text('utf-8-sig')
    if name == '.gitignore':
        source = source.split('# Local workspace only', 1)[0]
    if name.endswith('.cmd'):
        source = source.replace('\n', '\r\n')
    return source.encode('utf8')


def read_adapter(client, stage, v):
    _, script = ADAPTERS[client]
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(ROOT / script), str(stage)],
                   cwd=ROOT, check=True)
    prefix = f'NoteScope-{client}-{v}/'
    archive = stage / f'NoteScope-{client}-{v}-Windows.zip'
    setup = stage / f'NoteScope-{client}-Setup-{v}.cmd'
    # Parse literals only. Do not execute an installer during verification.
    code = setup.read_text('utf8')
    header, body = code.split('\n', 1)
    check(header.startswith('@chcp ') and body.count('\nfiles={') == 1, '安装器格式错误')
    payload = ast.literal_eval(body.split('\nfiles=', 1)[1].split('\ndef start():', 1)[0])
    files = {}
    with ZipFile(archive) as z:
        check(z.testzip() is None and z.comment == b'', '单端 ZIP 校验失败')
        for entry in z.infolist():
            check(entry.filename.startswith(prefix), '单端 ZIP 文件夹不符')
            key = entry.filename[len(prefix):]
            name = client+'/'+key
            data = z.read(entry)
            audit(name, data)
            check(name not in files and data == local_bytes(name), '源码副本不一致 '+name)
            check(payload.pop(key) == data.decode('utf8').replace('\r\n', '\n'),
                  '安装器与 ZIP 内容不同 '+name)
            files[name] = data
    check(not payload, '安装器有额外文件')
    check(('# NoteScope v'+v).encode() in files[client+'/README.md'], '单端 README 版本不符')
    return files


def combined(archive, files, v):
    prefix = f'NoteScope-v{v}/'
    check(len({n.casefold() for n in files}) == len(files), '文件名大小写冲突')
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            item = ZipInfo(prefix+name, (2026, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, data, compress_type=ZIP_DEFLATED)
    with ZipFile(archive) as z:
        check(z.testzip() is None and len(z.infolist()) == len(files)
              and all(z.read(prefix+k) == data for k, data in files.items()), '合并 ZIP 校验失败')


def build(output, v):
    output = output.absolute()
    check(output.resolve() == output, '请选择不经过符号链接的输出目录')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.notescope-', dir=output.parent) as tmp:
        stage = Path(tmp)
        files = {name: local_bytes(name) for name in TOP_FILES}
        for name, data in files.items():
            audit(name, data)
        for client in ADAPTERS:
            files.update(read_adapter(client, stage, v))
        combined(stage / f'NoteScope-v{v}-Windows.zip', files, v)
        records = [sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n'
                   for p in sorted(stage.iterdir())]
        check(len(records) == 5, '发行文件数量不符')
        (stage / 'SHA256SUMS.txt').write_text(''.join(records), 'utf8', newline='\n')
        if output.exists():
            check(output.is_dir() and {p.name for p in output.iterdir()} == {p.name for p in stage.iterdir()}
                  and all((output/p.name).is_file() and (output/p.name).resolve() == output/p.name
                          and (output/p.name).read_bytes() == p.read_bytes() for p in stage.iterdir()),
                  '目标目录已有其他文件，请选一个全新的路径。原文件保持不变')
        else:
            # Rename a child of the temporary directory so its cleanup cannot touch the output.
            ready = stage / 'verified'
            ready.mkdir()
            for p in tuple(stage.iterdir()):
                if p != ready:
                    p.rename(ready / p.name)
            ready.rename(output)
        print(f'NoteScope v{v} · {len(files)} 个公开文件，5 个发行件与校验清单。')
        print(output)


def main():
    parser = argparse.ArgumentParser(description='只打包公开源码及安装器，无需 Git、模型或私人数据。')
    parser.add_argument('output', nargs='?', type=Path, help='新建输出目录，默认 dist/v<版本号>')
    args = parser.parse_args()
    v = version()
    build(args.output or ROOT / 'dist' / ('v'+v), v)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        sys.exit('未完成。'+str(e))
