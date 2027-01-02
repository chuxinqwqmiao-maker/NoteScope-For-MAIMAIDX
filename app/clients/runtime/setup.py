"""Explicit, per-user setup for the portable NoteScope bundles. Python 3.10+."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile

ROOT = Path(__file__).resolve().parent
HOME = Path.home().resolve() / ".notescope"
ENV = HOME / "clients-venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CLIENTS = {"cursor": "Cursor", "claude": "ClaudeCode", "copilot": "Copilot",
           "trae": "TRAE", "antigravity": "Antigravity", "mcp": "MCP"}
# A locally rebuilt adapter pins its matching full bundle in release.json.
# Keep verified earlier public downloads usable as model sources too.
PUBLIC_ARCHIVES = {
    "d3e0bb5a1678ef2b2859cde55bc6fc0d1fa09149a06066e69ab381e58a3b2261": "NoteScope-v1.0.3.7-Open/",
    "25a803542a1b691f440020a2e739e5c75792049de5285b17e6abe09649c1c796": "NoteScope-v1.0.3.6-Open/",
    "6dc225916e31535e4d027064b53a6849ffd356b966c4c8876112f03170ce036a": "NoteScope-v1.0.3.5-Open/",
    "1a47cb0ba23b6988b1d3ce36db982b5905fb30b4df35d96f2c4308a3e01e6a48": "NoteScope-v1.0.3.4-Open/",
    "b79bd1b86ee4b6a2c2e715ff3101ecda6bed16dadbc8668e56918a2e73067e13": "NoteScope-v1.0.3.3-Open/",
    "9f4ddfbe01ceb2c689392ec4349f4c9a129095eaf54895cdcb8650d285b98369": "NoteScope-v1.0.3.2-Open/",
    "dbc202e7a592e5757c0dea33d5401ccd8d9e4ea495552b9837c641dffe96bbe2": "NoteScope-v1.0.3.1-Open/",
    "52b9384ff7899205ad6414634810c3449a6863fbb5ba81f8bfb54aa762852ace": "NoteScope-v1.0.3-Open/",
    "e16576c93ecdf905f7bd047fa0a632eb8114807abe1ef0fe6ee6deb41825e237": "NoteScope-v1.0.2.2-Open/",
    "7cbd944ac6bb83cedb054ac7ad043b86438f5db94c8686eff8d358ca4f328bcf": "NoteScope-v1.0.2.1-Open/",
    "41b9060846835f05a48042ff6cf70a8d7c7810c9912ad7673804bf48264b9d2e": "NoteScope-v1.0.2-Open/",
    "ee7583aa660435dafecf71f0fca1ba7597f2a49586d1efbe272e7f8ff14f4e1d": "NoteScope-v1.0.1.5-Open/",
    "580f72b7b976cf02661c046a13dc227c862d2f0de1a675076e18cd79537eeb4a": "NoteScope-v1.0.1.4-Open/",
    "0c6e48c58d91b4046b727b794450356af5d82ee3d47d9e214ed89005e551a34f": "NoteScope-v1.0.1-Open/",
    "5c1747146b91d29d80c88cff0a9f54342e7eff04d4b764acf283d989c2b9f469": "NoteScope-v1.0.1.2-Open/",
    "f534340e601402522c3ea9c359d33d28c67751a71967a9250e38a2cbcabb31a2": "NoteScope-v1.0.1.3-Open/",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_directory(path):
    require(not path.is_symlink() and path.resolve() == path, "目标是重定向目录，已停止。")
    if path.exists():
        require(path.is_dir(), "目标已被其他文件占用。")


def install(with_cards=False):
    safe_directory(HOME)
    safe_directory(ENV)
    if not ENV.exists():
        venv.EnvBuilder(with_pip=True).create(ENV)
    require((ENV / "pyvenv.cfg").is_file() and PYTHON.is_file(), "请检查已有 clients-venv。")
    # RapidOCR requires opencv-python. Never install two conflicting cv2
    # distributions into the same environment or replace an existing one.
    flags = [str(PYTHON), "-m", "pip", "install", "--only-binary=:all:"]
    installed = json.loads(subprocess.check_output([str(PYTHON), "-c",
        "from importlib.metadata import distributions; import json; "
        "print(json.dumps([d.name.lower() for d in distributions() if d.name]))"]))
    if with_cards and "opencv-python-headless" in installed:
        raise ValueError("现有环境使用无界面版 OpenCV，已保留。可直接补图或输入部分曲名。"
                         "如需本机读字，请在单独的 Python 环境安装 RapidOCR，并用 NOTESCOPE_PYTHON 指定。")
    if with_cards or "opencv-python" in installed:
        requirements = (ROOT / "requirements.txt").read_text("utf8").splitlines()
        deps = [r.replace("opencv-python-headless", "opencv-python") for r in requirements if r.strip()]
        if with_cards:
            deps.append("rapidocr-onnxruntime==1.2.3")
    else:
        deps = ["-r", str(ROOT / "requirements.txt")]
    subprocess.run([*flags,*deps], check=True)
    print("依赖已安装到", ENV)
    check()


def load_models(source, use_r61):
    # Never execute anything from the model package or extract arbitrary members.
    expected = {}
    for entry in (ROOT / "public-models.sha256").read_text("ascii").splitlines():
        sha, name = entry.split("  ", 1)
        group = ("models" if name.startswith("models/") else
                 "r16-optical" if name.startswith("supplements/r16/models/") else
                 "r8-g11" if name.startswith("supplements/r8/models/") else "r6.1")
        if group != "r6.1" or use_r61:
            expected.setdefault(group, {})[name] = sha
    require(len(expected["models"]) == 16 and len(expected["r8-g11"]) == 10 and
            len(expected["r16-optical"]) == 10 and (not use_r61 or len(expected["r6.1"]) == 2),
            "公开权重清单不完整。")
    source = source.expanduser().resolve(strict=True)
    zipped = source.is_file()
    if zipped:
        accepted = PUBLIC_ARCHIVES.copy()
        pin = ROOT / "release.json"
        if pin.is_file():
            release = json.loads(pin.read_text("utf8"))
            version = (ROOT / "VERSION").read_text("utf8").strip()
            require(release["root"] == f"NoteScope-v{version}-Open/", "发布包版本不符。")
            accepted[release["sha256"]] = release["root"]
        prefix = accepted.get(digest(source))
        require(prefix, "ZIP 与已核验的 Open Windows 正式包不一致。也可以指定完整解压目录。")
    else:
        require(source.is_dir(), "请指定公开版根目录或 Open Windows ZIP。")
    # Only legacy ZIPs whose complete bytes are pinned can omit the new models.
    if zipped and prefix in PUBLIC_ARCHIVES.values() and prefix not in (
            "NoteScope-v1.0.3-Open/", "NoteScope-v1.0.3.1-Open/", "NoteScope-v1.0.3.2-Open/",
            "NoteScope-v1.0.3.3-Open/", "NoteScope-v1.0.3.4-Open/", "NoteScope-v1.0.3.5-Open/", "NoteScope-v1.0.3.6-Open/",
            "NoteScope-v1.0.3.7-Open/"):
        del expected["r16-optical"]
        if prefix not in ("NoteScope-v1.0.2-Open/", "NoteScope-v1.0.2.1-Open/", "NoteScope-v1.0.2.2-Open/"):
            del expected["r8-g11"]
        print("旧版模型包不包含 R16。需要新网络时请再导入 v1.1.0 完整包。")
    safe_directory(HOME)
    HOME.mkdir(exist_ok=True)
    pending = []
    for group, files in expected.items():
        target = HOME / group
        safe_directory(target)
        if not target.exists():
            pending.append(group)
            continue
        present = {p.name for p in target.iterdir()}
        require(present == {Path(name).name for name in files},
                group + " 已有不同模型，已保留。请先检查原目录。")
        for name, sha in files.items():
            item = target / Path(name).name
            require(not item.is_symlink() and item.is_file() and digest(item) == sha,
                    group + " 已有不同模型，已保留。")
    with tempfile.TemporaryDirectory(dir=HOME, prefix="import-models-") as tmp:
        for group in pending:
            stage = Path(tmp) / group
            stage.mkdir()
            for name, sha in expected[group].items():
                output = stage / Path(name).name
                if zipped:
                    with zipfile.ZipFile(source) as z:
                        member = prefix + name
                        require(z.namelist().count(member) == 1 and z.getinfo(member).file_size < 100_000_000,
                                "公开权重缺失、重复或过大 " + name)
                        output.write_bytes(z.read(member))
                else:
                    item = source / name
                    require(item.is_file() and item.resolve().is_relative_to(source) and item.stat().st_size < 100_000_000,
                            "找不到公开权重 " + name)
                    shutil.copyfile(item, output)
                require(digest(output) == sha, "公开权重校验不通过 " + name)
        for group in pending:
            target = HOME / group
            require(not target.exists() and not target.is_symlink(), "目标发生变化，未覆盖。")
            (Path(tmp) / group).rename(target)
    print("公开权重已校验。", "已导入 " + "、".join(pending) if pending else "已存在，没有重复写入。")


def as_config(client):
    node = shutil.which("node")
    require(node, "生成配置前请安装 Node.js。")
    record = dict(command=str(Path(node).resolve()), args=[str(ROOT / "launch.mjs"), CLIENTS[client]])
    if client in ("copilot", "cursor"):
        record["type"] = "stdio"
    if client == "copilot":
        record["tools"] = ["*"]
    if client == "antigravity":
        record["timeoutSeconds"] = 900
    return {"mcpServers": {"notescope": record}}


def check():
    executable = os.environ.get("NOTESCOPE_PYTHON") or (PYTHON if PYTHON.is_file() else sys.executable)
    client = "DSHA" if (ROOT / "mobile.mjs").is_file() else "Antigravity"
    raw = subprocess.check_output([str(executable), "-B", "-X", "utf8", str(ROOT / "runtime.py"),
                                   client, "--doctor"], cwd=ROOT, timeout=50)
    facts = json.loads(raw)
    print(json.dumps(facts, ensure_ascii=False, indent=2))
    if not facts["ready"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check")
    actions.add_parser("install").add_argument("--with-cards",action="store_true",
                                               help="在新环境中加入曲名卡文字识别，需要支持桌面版 OpenCV")
    models = actions.add_parser("models")
    models.add_argument("source", type=Path)
    models.add_argument("--r61", action="store_true", help="同时启用两套公开判定字辅助网络")
    if not (ROOT / "mobile.mjs").is_file():
        actions.add_parser("config").add_argument("client", choices=CLIENTS)
    args = parser.parse_args()
    if args.action == "check":
        check()
    elif args.action == "install":
        install(args.with_cards)
    elif args.action == "models":
        load_models(args.source, args.r61)
    elif args.action == "config":
        print(json.dumps(as_config(args.client), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        sys.exit("未完成。" + str(exc)[:240])
