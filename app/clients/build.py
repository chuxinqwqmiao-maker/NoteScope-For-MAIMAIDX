"""Build reproducible, code-only adapters from the two independent sources."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = "https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX"
RUNTIME = ["runtime.py", "setup.py", "launch.mjs", "paths.mjs", "notescope_paths.py", "public-models.sha256", "requirements.txt"]


def encode(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf8")


def bundled_guide(path):
    """Keep links usable both in the source tree and in the flattened ZIP."""
    content = path.read_bytes()
    entries = [(ROOT / "LICENSE", "LICENSE"), (HERE / "NOTICE.md", "NOTICE.md")]
    for name in ("Nunito-OFL.txt", "Orbit-OFL.txt"):
        entries.append((ROOT / "Codex/plugins/notescope" / name, "engine/" + name))
    for original, packaged in entries:
        relative = Path(os.path.relpath(original, path.parent)).as_posix()
        content = content.replace(f"]({relative})".encode(), f"]({packaged})".encode())
    return content


def source_names():
    # Read the existing allowlist as data, without executing a desktop installer.
    def strings(expr):
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return strings(expr.left) + strings(expr.right)
        return ast.literal_eval(expr)
    code = (ROOT / "DSH/dsh/setup_dsh.py").read_text("utf8")
    assignment = next(x for x in ast.parse(code).body if isinstance(x, ast.Assign) and
                      any(isinstance(t, ast.Name) and t.id == "SOURCES" for t in x.targets))
    names = strings(assignment.value)
    if any(not isinstance(name, str) or name != Path(name).name or name.startswith(".")
           or Path(name).suffix not in (".py", ".html", ".js", ".cjs", ".b64", ".txt") for name in names):
        raise ValueError("Invalid runtime source list")
    return [name for name in names if name not in ("requirements-c.txt", "train_dx.py")]


def make(mobile, open_zip=None):
    source = ROOT / ("DSH" if mobile else "Codex") / "plugins/notescope"
    dsh = ROOT / "DSH/dsh"
    manifest = dsh / "package.json" if mobile else source / ".codex-plugin/plugin.json"
    app = json.loads(manifest.read_text("utf-8-sig"))
    version = app.get("notescopeVersion", app["version"])
    semver = "+".join(version.rsplit(".", 1)) if version.count(".") == 3 else version
    kind = "DSHA" if mobile else "Antigravity"
    files = {"VERSION": (version + "\n").encode(), "LICENSE": (ROOT / "LICENSE").read_bytes(),
             "README.md": bundled_guide(HERE / ("dsha" if mobile else "antigravity") / "README.md"),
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
    for name in source_names():
        base = dsh if mobile and name == "model_review.py" else source
        files["engine/" + name] = (base / name).read_bytes()
    if mobile:
        app.update(main="./mobile.mjs", description="NoteScope for DSHA · 舞萌 DX 手元复盘预览版")
        files["package.json"] = encode(app)
        files["engine/package.json"] = encode(dict(name="notescope-engine", version=semver,
                                                   notescopeVersion=version, type="module"))
        files["engine/runtime.json"] = encode({"bins": []})
        files["engine/dsh_server.py"] = (dsh / "dsh_server.py").read_bytes()
        for item in ("command.mjs", "workers.mjs", "legacy_migration.mjs", "paths.mjs"):
            files[item] = (dsh / item).read_bytes()
        for item in ("mobile.mjs", "cordis.patch.yml"):
            files[item] = (HERE / "dsha" / item).read_bytes()
    else:
        files["engine/.codex-plugin/plugin.json"] = encode(dict(name="notescope", version=version))
        files["engine/codex_server.py"] = (source / "codex_server.py").read_bytes()
        for item in ("skills/ns/SKILL.md", "mcp_config.json", "notescope.svg"):
            files[item] = (HERE / "antigravity" / item).read_bytes()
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
    source = ROOT / "Codex/plugins/notescope"
    files = {"LICENSE": (ROOT / "LICENSE").read_bytes()}
    for name in ("notescope_paths.py", "chart_source.py", "appearance.py", "music_source.py", "audio_mix.py",
                 "core.py", "sight.py", "slide_review.py", "chart-reader.cjs", "chart.js", "scoring.js"):
        files["engine/" + name] = (source / name).read_bytes()
    version = json.loads((source / ".codex-plugin/plugin.json").read_text("utf8"))["version"]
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
    parser.add_argument("--out", type=Path, default=ROOT / "dist/client-preview")
    parser.add_argument("--open-zip",type=Path,help="Pin the verified Windows Open ZIP for portable import")
    args = parser.parse_args()
    build(args.out, args.open_zip)
