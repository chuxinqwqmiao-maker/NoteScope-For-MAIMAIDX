"""Build reproducible, code-only adapters from the shared engine and plugins."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile

HERE = Path(__file__).resolve().parent
APP = HERE.parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT))
import engine_build

PLUGINS = ROOT / "plugins"
PROJECT = "https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX"
RUNTIME = ["runtime.py", "setup.py", "launch.mjs", "paths.mjs", "notescope_paths.py", "public-models.sha256", "requirements.txt"]


def encode(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf8")


def bundled_guide(path):
    """Keep links usable both in the source tree and in the flattened ZIP."""
    content = path.read_bytes()
    entries = [(APP / "LICENSE", "LICENSE"), (HERE / "NOTICE.md", "NOTICE.md")]
    for name in ("Nunito-OFL.txt", "Orbit-OFL.txt"):
        entries.append((ROOT / "engine" / name, "engine/" + name))
    for original, packaged in entries:
        relative = Path(os.path.relpath(original, path.parent)).as_posix()
        content = content.replace(f"]({relative})".encode(), f"]({packaged})".encode())
    return content


def make(mobile, open_zip=None):
    dsh = PLUGINS / "DSH"
    dsha = PLUGINS / "DSHA"
    codex = PLUGINS / "Codex"
    antigravity = PLUGINS / "Antigravity"
    manifest = dsh / "package.json" if mobile else codex / ".codex-plugin/plugin.json"
    app = json.loads(manifest.read_text("utf-8-sig"))
    version = engine_build.version()
    semver = "+".join(version.rsplit(".", 1)) if version.count(".") == 3 else version
    kind = "DSHA" if mobile else "Antigravity"
    files = {"VERSION": (version + "\n").encode(), "LICENSE": (APP / "LICENSE").read_bytes(),
             "README.md": bundled_guide((dsha if mobile else antigravity) / "README.md"),
             "NOTICE.md": bundled_guide(HERE / "NOTICE.md")}
    for item in RUNTIME:
        files[item] = (HERE / "runtime" / item).read_bytes()
    if open_zip:
        # Pin the exact finished Windows archive outside its own manifest.
        # Never trust an archive supplied to this build without checking the
        # same public model files the portable importer will use.
        prefix = f"NoteScope-v{version}-Open/"
        with zipfile.ZipFile(open_zip) as z:
            names = z.namelist()
            for line in files["public-models.sha256"].decode("ascii").splitlines():
                digest, name = line.split("  ", 1)
                key = prefix + name
                if (names.count(key) != 1 or z.getinfo(key).file_size > 100_000_000
                        or hashlib.sha256(z.read(key)).hexdigest() != digest):
                    raise ValueError("Unexpected public model: " + name)
        with open_zip.open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        files["release.json"] = encode({"root":prefix, "sha256":h.hexdigest()})
    for name, data in engine_build.files().items():
        files["engine/" + name] = data
    if mobile:
        app.update(main="./mobile.mjs", description="NoteScope for DSHA · 舞萌 DX 手元复盘预览版")
        files["package.json"] = encode(app)
        files["engine/package.json"] = encode(dict(name="notescope-engine", version=semver,
                                                   notescopeVersion=version, type="module"))
        files["engine/runtime.json"] = encode({"bins": []})
        files["engine/dsh_server.py"] = (dsh / "dsh_server.py").read_bytes()
        for item in ("command.mjs", "workers.mjs", "paths.mjs"):
            files[item] = (dsh / item).read_bytes()
        for item in ("mobile.mjs", "cordis.patch.yml"):
            files[item] = (dsha / item).read_bytes()
    else:
        files["engine/.codex-plugin/plugin.json"] = encode(dict(name="notescope", version=version))
        files["engine/codex_server.py"] = (codex / "codex_server.py").read_bytes()
        for item in ("skills/ns/SKILL.md", "mcp_config.json", "notescope.svg"):
            files[item] = (antigravity / item).read_bytes()
        files["plugin.json"] = encode({
            "$schema": "https://antigravity.google/schemas/v1/plugin.json",
            "name": "notescope", "displayName": "NoteScope", "version": semver,
            "description": "分析手元、复盘舞萌 DX 视频、定位掉分，默认走 /ns test（预览版）",
            "logo": "notescope.svg", "homepage": PROJECT, "license": "MIT",
            "suggestedPrompts": ["检查 NoteScope 能否自动查谱", "分析手元，导出复盘视频和交互网页", "帮我定位这局掉分最多的段落"]})
    return f"NoteScope-v{version}-{kind}-preview.zip", files


def add_checksums(files):
    for key, data in files.items():
        if key.endswith(".py"):
            compile(data, key, "exec")
        if re.search(rb'(?i)[a-z]:[\\/]+(?:users|videos|documents|downloads|notescopedata)[\\/]', data):
            raise ValueError("Private development path in " + key)
    files["SHA256SUMS.txt"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {key}\n"
                                         for key, data in sorted(files.items())).encode()


def check_bundle():
    engine = engine_build.files()
    files = {"LICENSE": (APP / "LICENSE").read_bytes()}
    for name in ("notescope_version.py", "notescope_paths.py", "chart_source.py", "appearance.py",
                 "music_source.py", "audio_mix.py",
                 "core.py", "sight.py", "slide_review.py", "chart-reader.cjs", "chart.js", "scoring.js"):
        files["engine/" + name] = engine[name]
    version = engine_build.version()
    files["engine/.codex-plugin/plugin.json"] = encode(dict(name="notescope", version=version))
    files["README.md"] = bundled_guide(HERE / "check/README.md")
    for name in ("chart_check.py", "Check-Codex.cmd"):
        files[name] = (HERE / "check" / name).read_bytes()
    files["Check-Codex.cmd"] = files["Check-Codex.cmd"].replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return f"NoteScope-v{version}-Codex-Chart-Check.zip", files


def build(out, open_zip=None):
    out.mkdir(parents=True, exist_ok=True)
    sums = []
    for filename, files in (make(True, open_zip), make(False, open_zip), check_bundle()):
        add_checksums(files)
        output = out / filename
        with zipfile.ZipFile(output, "w") as z:
            for key, data in sorted(files.items()):
                info = zipfile.ZipInfo(key, date_time=(2026, 12, 24, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=7)
        with zipfile.ZipFile(output) as z:
            if z.testzip() or z.namelist() != sorted(files) or any(z.read(k) != v for k,v in files.items()):
                raise RuntimeError("Archive verification failed")
        sums.append(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {filename}\n")
        print(filename, len(files), output.stat().st_size)
    (out / "SHA256SUMS.txt").write_bytes("".join(sums).encode())
    return [line.strip().split("  ", 1)[1] for line in sums]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=APP / "dist/client-preview")
    parser.add_argument("--open-zip",type=Path,help="Pin the verified Windows Open ZIP for portable import")
    args = parser.parse_args()
    build(args.out, args.open_zip)
