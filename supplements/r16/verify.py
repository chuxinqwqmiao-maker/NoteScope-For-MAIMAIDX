# SPDX-License-Identifier: AGPL-3.0-only
"""Verify the 10 optical and 4 research graphs without accessing user media."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent


def verify():
    meta = json.loads((HERE/"networks.json").read_text("utf8"))
    names = {stem+str(i)+".onnx" for i in (0,1)
             for stem in ("late","hue","veto","moving","rail","top","tally")}
    if set(meta) != names:
        raise ValueError("R16 network list differs")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    for name in sorted(names):
        group = "research" if name.startswith(("top","tally")) else "models"
        rec = meta[name]
        path = HERE/group/name
        if rec["group"] != group or path.is_symlink() or path.stat().st_size > 16*1024*1024:
            raise ValueError(name)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError(name+" digest")
        session = ort.InferenceSession(raw, sess_options=options, providers=["CPUExecutionProvider"])
        pattern = np.random.default_rng(16).random((2,*rec["input"]),dtype=np.float32)
        logits, = session.run(["logits"], {"exposures": pattern})
        if logits.shape != (2,rec["classes"]) or not np.isfinite(logits).all():
            raise ValueError(name+" output")
        del session
    print("R16 verified on CPU (10 runtime, 4 research)")


if __name__ == "__main__":
    verify()
