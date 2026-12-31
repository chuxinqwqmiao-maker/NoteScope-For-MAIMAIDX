# SPDX-License-Identifier: AGPL-3.0-only
"""Build v1.0.3.6 archives and SHA256SUMS.txt. Optional OCR inputs stay separate."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pack_open
from ports import pack
from app.clients import build as clients
from tools.dual_check import build_check as dual_check
import manage_models

MODEL_DIR = "NoteScope-v1.0.3.6-Models-R6.1"


def model_zip(dest):
    prefix = "supplements/r6.1/"
    payload = {
        k[len(prefix) :]: v
        for k, v in pack_open.verified_files().items()
        if k.startswith(prefix)
    }
    listing = payload["MANIFEST.sha256"].decode("utf8")
    records = "".join(
        sha256(payload[k]).hexdigest() + "  " + k + "\n"
        for k in sorted(payload)
        if k != "MANIFEST.sha256"
    )
    pack_open.check(records == listing, "R6.1 manifest mismatch")
    with ZipFile(dest, "x") as archive:
        for name in sorted(payload):
            item = ZipInfo(MODEL_DIR + "/" + name, date_time=(2026, 12, 24, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, payload[name], compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(dest) as archive:
        pack_open.check(
            archive.testzip() is None and len(archive.namelist()) == len(payload),
            "Bad model archive",
        )
        for name, blob in payload.items():
            pack_open.check(archive.read(MODEL_DIR + "/" + name) == blob, "Model bytes differ")


def windows_update(base, target):
    # The update carries R8 and runtime R16. Experimental digit models stay in Open.
    # Existing base networks and any locally trained models are left intact.
    prefix = 'NoteScope-v1.0.3.6/'
    files = {prefix+key:value for key,value in pack_open.verified_files().items()
             if key.startswith(('supplements/r8/', 'supplements/r16/models/'))
             or key in ('supplements/r16/README.md', 'supplements/r16/networks.json',
                        'supplements/r16/LICENSE')}
    with ZipFile(base) as src, ZipFile(target,'x') as dst:
        pack_open.check(not files.keys() & set(src.namelist()),'Duplicate update payload')
        for info in src.infolist():
            dst.writestr(info,src.read(info),compress_type=ZIP_DEFLATED,compresslevel=6)
        for key, value in sorted(files.items()):
            info = ZipInfo(key,date_time=(2026,12,27,0,0,0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            dst.writestr(info,value,compress_type=ZIP_DEFLATED,compresslevel=6)
    with ZipFile(target) as archive:
        pack_open.check(archive.testzip() is None and all(archive.read(k)==v for k,v in files.items()),
                        'R8/R16 update verification failed')


def card_packages(stage, sources):
    """Build only from verified upstream OCR files and the current program archives."""
    version = "NoteScope-v1.0.3.6"
    cards = ROOT / "app/clients/cards"
    addon = stage / (version + "-Cards.zip")
    sp.run(
        [sys.executable, "-B", "-X", "utf8", str(cards / "build_cards.py"),
         str(sources.resolve(strict=True)), str(addon)],
        check=True,
    )
    payload = {}
    for archive, prefix in (
        (stage / (version + "-Windows.zip"), ""),
        (stage / (version + "-Codex-Chart-Check.zip"), "Chart-Check/"),
        (addon, ""),
    ):
        with ZipFile(archive) as src:
            for info in src.infolist():
                key = prefix + info.filename
                pack_open.check(
                    not ({"", ".", ".."} & set(key.split("/")))
                    and "\\" not in key and ":" not in key and key not in payload
                    and (info.external_attr >> 16) & 0o170000 in (0, 0o100000),
                    "Unsafe or duplicate file in " + archive.name,
                )
                payload[key] = src.read(info)
    pack_open.check(
        {version + "/Codex/Install.cmd", version + "/DSH/Install-DSH.cmd",
         "Chart-Check/Check-Codex.cmd", "Cards/Enable-Cards.cmd"} <= payload.keys()
        and not {"START-HERE.txt", "SHA256SUMS.txt"}.intersection(payload),
        "Unexpected Windows bundle layout",
    )
    intro = (cards / "START-HERE.txt").read_text("utf-8-sig")
    payload["START-HERE.txt"] = intro.replace("\n", "\r\n").encode("utf-8-sig")
    payload["SHA256SUMS.txt"] = "".join(
        sha256(blob).hexdigest() + "  " + key + "\n" for key, blob in sorted(payload.items())
    ).encode("utf8")
    combo = stage / (version + "-Windows-Cards.zip")
    with ZipFile(combo, "x") as dst:
        for key, blob in sorted(payload.items()):
            item = ZipInfo(combo.stem + "/" + key, date_time=(2026, 12, 26, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            dst.writestr(item, blob, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(combo) as dst:
        pack_open.check(len(dst.namelist()) == len(payload), "Incomplete Windows bundle")
        for key, blob in payload.items():
            pack_open.check(dst.read(combo.stem + "/" + key) == blob, "Bundle bytes differ")


def build(output, cards_from=None):
    output = output.absolute()
    pack_open.check(
        not output.exists() and output.resolve() == output, "Choose a new directory"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    manage_models.verify(ROOT / "models")
    manage_models.verify_supplement()
    pack_open.verified_files()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="notescope-release-") as folder:
        root = Path(folder).resolve()
        stage = root / "artifacts"
        stage.mkdir()
        sp.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(ROOT / "app/pack_release.py"),
                str(root / "app"),
            ],
            check=True,
        )
        name = "NoteScope-v1.0.3.6-Windows.zip"
        windows_update(root / "app" / name, stage / name)
        pack_open.write(root / "windows")
        shutil.copyfile(root / "windows" / pack_open.NAME, stage / pack_open.NAME)
        for system in pack.FORMATS:
            pack.create(stage, system)
        model_zip(stage / (MODEL_DIR + ".zip"))
        adapters = root / "adapters"
        built = clients.build(adapters, stage / pack_open.NAME)
        for name in built:
            pack_open.check(not (stage / name).exists(), "Duplicate adapter")
            shutil.copyfile(adapters / name, stage / name)
        dual_check.build(stage)
        if cards_from is not None:
            card_packages(stage, cards_from)
        names = sorted(stage.iterdir())
        pack_open.check(len(names) == (11 if cards_from is not None else 9), "Missing assets")
        text = "".join(sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n" for p in names)
        (stage / "SHA256SUMS.txt").write_text(text, encoding="ascii", newline="\n")
        pack_open.check(not output.exists(), "Destination already exists")
        stage.rename(output)
        print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cards-from", type=Path,
                        help="build both OCR add-ons from a verified Cards directory")
    args = parser.parse_args()
    build(args.output, args.cards_from)
