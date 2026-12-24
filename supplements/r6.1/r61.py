# SPDX-License-Identifier: AGPL-3.0-only
"""Offline inference and self-test for the optional NoteScope R6.1 networks."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
NAMES = (
    "letter1",
    "num1",
    "r5_counter",
    "r5_display",
    "r5_inner",
    "r5_link",
    "small2",
    "star1",
    "style1",
    "track1",
    "track2",
    "track3",
    "track4",
    "visual2",
    "visual3",
)
GRADES = ("CRITICAL_PERFECT", "PERFECT", "GREAT", "GOOD", "MISS")
SPECS = json.loads((ROOT / "networks.json").read_text("utf-8"))
if sorted(SPECS) != sorted(NAMES):
    raise ValueError("Unexpected R6.1 inventory")


def verified(name, parameter=False):
    if name not in NAMES:
        raise ValueError("Unknown network")
    filename, key = (
        ("parameters/" + name + ".npz", "npz_sha256")
        if parameter
        else ("models/" + name + ".onnx", "sha256")
    )
    path = ROOT / filename
    if path.resolve(strict=True) != path:
        raise ValueError("Redirected file: " + filename)
    data = path.read_bytes()
    if sha256(data).hexdigest() != SPECS[name][key]:
        raise ValueError("Digest mismatch: " + filename)
    return data


def session(payload):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(payload, sess_options=opts, providers=["CPUExecutionProvider"])


def check_values(spec, items, batch=None):
    if set(spec) != set(items):
        raise ValueError(f"Expected arrays {list(spec)}")
    for key, shape in spec.items():
        x = items[key]
        if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != len(shape) + 1:
            raise ValueError(f"Expected {key} as float32 [B, {shape}]")
        if batch is None:
            batch = len(x)
        if batch < 1 or x.shape != (batch, *shape) or not np.isfinite(x).all():
            raise ValueError(f"Invalid shape or nonfinite values in {key}")
    return batch


class Network:
    """Single CPU session with named inputs and outputs, including the batch axis."""

    def __init__(self, name):
        self.session = session(verified(name))
        self.name = name
        self.spec = SPECS[name]
        for meta, key in [
            (self.session.get_inputs(), "inputs"),
            (self.session.get_outputs(), "outputs"),
        ]:
            if [v.name for v in meta] != list(self.spec[key]) or any(
                v.type != "tensor(float)" for v in meta
            ):
                raise ValueError(f"Runtime interface mismatch for {name}")

    def __call__(self, **inputs):
        n = check_values(self.spec["inputs"], inputs)
        outputs = list(self.spec["outputs"])
        result = dict(zip(outputs, self.session.run(outputs, inputs), strict=True))
        check_values(self.spec["outputs"], result, n)
        return result


def synthetic(name, size=2, seed=61):
    """Reproducible shape tests. These inputs contain no gameplay examples."""
    rng = np.random.default_rng(seed)
    data = {
        k: rng.random((size, *shape), dtype=np.float32)
        for k, shape in SPECS[name]["inputs"].items()
    }
    if "context" in data:
        c = data["context"]
        c[:, :, 0] = np.arange(-4, 14, dtype=np.float32) / 25
        c[:, :, 1] = 1
        c[:, 5, 1] = 0
        c[:, :, 3:5] = 0.8
        c[:, :, 2] = (c[:, :, 0] + 0.8).clip(0, 1)
        c[:, :, 5:] = 0
    for key in ("signals", "profile"):
        if key in data:
            data[key][:, :, 0] = [1, 0, 1, 1, 0]
    return data


def check(pytorch=False):
    if pytorch:
        import architecture
        import torch

        torch.set_num_threads(2)
    worst = 0.0
    for name in NAMES:
        verified(name, True)
        model = Network(name)
        if pytorch:
            reference = architecture.load(name)
        difference = 0.0
        for size in (1, 3, 7):
            example = synthetic(name, size, 61 + size)
            result = model(**example)
            if pytorch:
                with torch.inference_mode():
                    tensors = reference(*(torch.from_numpy(v) for v in example.values()))
                if not isinstance(tensors, tuple):
                    tensors = (tensors,)
                for a, b in zip(result.values(), tensors, strict=True):
                    b = b.numpy()
                    if a.shape != b.shape or not np.isfinite(b).all():
                        raise ValueError("Invalid reference output")
                    difference = max(difference, float(np.abs(a - b).max()))
        if difference > 1e-3:
            raise ValueError(f"Parity failed: {name} {difference}")
        worst = max(worst, difference)
        print(name, "OK", f"max abs = {difference:.3g}" if pytorch else "")
    print(
        f"{len(NAMES)}/{len(NAMES)} OK. CPU, batch sizes 1, 3, 7.",
        f"Max abs = {worst:.6g}" if pytorch else "",
    )
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    test = commands.add_parser(
        "check", help="Verify hashes and run all networks without any recordings"
    )
    test.add_argument(
        "--torch", action="store_true", help="Also test editable PyTorch parameters"
    )
    run = commands.add_parser(
        "infer", help="Read a local NPZ and write raw logits to a new NPZ"
    )
    run.add_argument("name", choices=NAMES)
    run.add_argument("inputs", type=Path)
    run.add_argument("outputs", type=Path)
    args = parser.parse_args()
    if args.action == "check":
        check(args.torch)
        return
    with np.load(args.inputs, allow_pickle=False) as pack:
        if sorted(pack.files) != sorted(SPECS[args.name]["inputs"]):
            raise ValueError("Unexpected input fields")
        result = Network(args.name)(**dict(pack))
    with args.outputs.open("xb") as f:
        np.savez_compressed(f, **result)
    print({k: list(x.shape) for k, x in result.items()})


if __name__ == "__main__":
    main()
