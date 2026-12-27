# SPDX-License-Identifier: AGPL-3.0-only
"""Check the G11 network set on generated inputs. Does not open any user media."""
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
NAMES = {f"{s}-{i}" for s in ("anchors","field","lesson","passage","relay") for i in range(2)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(compare=False):
    meta = json.loads((HERE / "networks.json").read_text("utf8"))
    check(set(meta) == NAMES, "Unexpected R8 model list")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    if compare:
        import torch
        import r8

        torch.set_num_threads(1)
    rng = np.random.default_rng(102)
    feeds = dict(frames=rng.random((2,18,40,64,3),dtype=np.float32),
                 context=np.zeros((2,18,9),np.float32))
    feeds["context"][:,:,0] = np.arange(-4,14)/25.
    feeds["context"][:,:,1] = 1.
    feeds["context"][:,:,3:5] = .5
    feeds["context"][1,:,8] = 1.
    for name in sorted(NAMES):
        model = (HERE / "models" / (name + ".onnx")).read_bytes()
        params = HERE / "parameters" / (name + ".npz")
        check(sha256(model).hexdigest() == meta[name]["sha256"], "Bad ONNX " + name)
        check(sha256(params.read_bytes()).hexdigest() == meta[name]["weights_sha256"], "Bad NPZ " + name)
        with np.load(params,allow_pickle=False) as state:
            check(len(state)>0 and all(x.dtype.kind in "iuf" and np.isfinite(x).all()
                                       for x in state.values()),"Invalid tensor " + name)
        session = ort.InferenceSession(model, sess_options=opt, providers=["CPUExecutionProvider"])
        actual = session.run(["grade","letters","location"],feeds)
        sizes = [(2,6),(2,18,6),(2,18)]
        check([x.shape for x in actual] == sizes and all(np.isfinite(a).all() for a in actual),
              "Invalid output " + name)
        if compare:
            with torch.inference_mode():
                expected = r8.load(name)(*(torch.from_numpy(a) for a in feeds.values()))
            error = max(float(np.abs(a-b.numpy()).max()) for a,b in zip(actual,expected,strict=True))
            print(name, "max abs error", error)
            check(error < 0.0001,"CPU comparison failed " + name)
    print("R8 G11: 10 CPU forwards, 10 numeric weight sets OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true", help="Also run corresponding PyTorch networks")
    verify(parser.parse_args().compare)
