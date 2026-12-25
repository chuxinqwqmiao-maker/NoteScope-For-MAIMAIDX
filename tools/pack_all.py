# SPDX-License-Identifier: AGPL-3.0-only
"""Build the nine v1.0.1.3 assets and SHA256SUMS.txt from an audited source checkout."""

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

MODEL_DIR = "NoteScope-v1.0.1.3-Models-R6.1"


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


def build(output):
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
        name = "NoteScope-v1.0.1.3-Windows.zip"
        shutil.copyfile(root / "app" / name, stage / name)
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
        names = sorted(stage.iterdir())
        pack_open.check(len(names) == 9, "Missing assets")
        text = "".join(sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n" for p in names)
        (stage / "SHA256SUMS.txt").write_text(text, encoding="ascii", newline="\n")
        pack_open.check(not output.exists(), "Destination already exists")
        stage.rename(output)
        print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
