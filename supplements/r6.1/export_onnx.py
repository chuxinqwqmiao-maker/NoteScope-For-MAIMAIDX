# SPDX-License-Identifier: AGPL-3.0-only
"""Rebuild R6.1 networks from editable NPZ files, never from saved Python objects."""

from pathlib import Path
import argparse
import numpy as np
import onnx
import torch
from architecture import PARAMS, load
from r61 import NAMES, Network, SPECS, session, synthetic, verified


def export_one(name, folder, parameters=PARAMS):
    original = parameters.resolve() == PARAMS.resolve()
    if original:
        verified(name, True)
    net = load(name, parameters)
    io = SPECS[name]
    target = folder / (name + ".onnx")
    if target.exists():
        raise FileExistsError(target)
    inputs, outputs = list(io["inputs"]), list(io["outputs"])
    values = synthetic(name, 3)
    sample = tuple(torch.from_numpy(values[k]) for k in inputs)
    torch.onnx.export(
        net,
        sample,
        str(target),
        input_names=inputs,
        output_names=outputs,
        dynamic_axes={k: {0: "batch"} for k in inputs + outputs},
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(str(target), load_external_data=False)
    onnx.helper.set_model_props(
        graph, {"notescope.schema": io["schema"], "notescope.kind": "R6.1-rebuilt"}
    )
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, str(target))
    rebuilt = session(target.read_bytes())
    frozen = Network(name) if original else None
    worst = 0.0
    for n in (1, 3, 7):
        data = synthetic(name, n, n + 100)
        with torch.inference_mode():
            expected = net(*[torch.from_numpy(data[k]) for k in inputs])
        if not isinstance(expected, tuple):
            expected = (expected,)
        values = rebuilt.run(outputs, data)
        refs = [tuple(x.numpy() for x in expected)]
        if frozen is not None:
            refs.append(tuple(frozen(**data).values()))
        for ref in refs:
            for a, b in zip(ref, values, strict=True):
                if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError(f"{name}: output validation failed")
                worst = max(worst, float(np.abs(a - b).max()))
    if worst > 1e-3:
        raise ValueError(f"{name}: numerical mismatch {worst:.6g}")
    print(name, "OK", f"max abs = {worst:.6g}")
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output folder")
    parser.add_argument("--name", choices=NAMES)
    parser.add_argument("--parameters", type=Path, default=PARAMS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    ids = (args.name,) if args.name else NAMES
    worst = max(export_one(name, args.output, args.parameters) for name in ids)
    print(f"{len(ids)}/{len(ids)} rebuilt, maximum absolute difference {worst:.6g}")


if __name__ == "__main__":
    main()
