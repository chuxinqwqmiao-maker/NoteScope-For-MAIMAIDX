"""Read and write numerical PyTorch parameters. No pickle or framework checkpoints.
SPDX-License-Identifier: AGPL-3.0-only
"""
from pathlib import Path
import json
import re
import numpy as np
import torch
import architecture

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUNDLE = ROOT/'models'
PARAMS = HERE/'parameters'
SPECS = json.loads((ROOT/'data/network-io.json').read_text('utf8'))
GRADES = ('CRITICAL_PERFECT', 'PERFECT', 'GREAT', 'GOOD', 'MISS')


def require(value, message):
    if not value:
        raise ValueError(message)


def save_params(net, destination):
    arrays = {}
    for key, t in net.state_dict().items():
        require(re.fullmatch(r'[A-Za-z0-9_.]+', key), 'Invalid parameter name')
        a = t.detach().contiguous().cpu().numpy()
        require(a.dtype.kind in 'fi' and np.isfinite(a).all(), 'Unexpected parameter type or value')
        arrays[key] = a
    path = Path(destination)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def restore(net, filename):
    state = net.state_dict()
    with np.load(filename, allow_pickle=False) as archive:
        require(len(archive.files) == len(state) and set(archive.files) == set(state),
                'The parameter list does not match this architecture')
        loaded = {}
        for key, expected in state.items():
            a = archive[key]
            require(a.dtype == expected.numpy().dtype and a.shape == tuple(expected.shape)
                    and np.isfinite(a).all(), 'Bad parameter '+key)
            loaded[key] = torch.from_numpy(a)
    net.load_state_dict(loaded, strict=True)
    return net


def create(kind):
    """Return the training architecture before optional input adapters."""
    if kind == 'judge':
        from ultralytics.nn.tasks import DetectionModel
        model = DetectionModel(cfg='yolo11n.yaml', nc=len(GRADES), verbose=False)
        model.names = dict(enumerate(GRADES))
        return model
    return architecture.build(kind, with_adapter=False)


def load(kind, directory=PARAMS, *, inference=True):
    """Load from numeric arrays. Pass inference=False for the unfused training module."""
    net = restore(create(kind), Path(directory)/(kind+'.npz'))
    if not inference:
        return net
    net.eval()
    if kind == 'judge':
        net.fuse(verbose=False)
        head = net.model[-1]
        head.export = True
        head.format = 'onnx'
        head.dynamic = False
        return net
    return architecture.adapt(net, kind).eval()


def examples(kind, batch, rng):
    return {key: rng.random(tuple(batch if dim == 'N' else dim for dim in shape), dtype=np.float32)
            for key, shape in SPECS[kind]['inputs'].items()}


def compare(kind, net, onnx_path, *, trials=3):
    """Compare structured predictions. A tiny absolute error is expected after convolution fusion."""
    import onnxruntime as ort
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=settings, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(2026)
    biggest = 0.
    for i in range(trials):
        inputs = examples(kind, i%2+1, rng)
        computed = session.run(None, inputs)
        with torch.inference_mode():
            expected = net(*map(torch.from_numpy, inputs.values()))
        if isinstance(expected, torch.Tensor):
            expected = [expected]
        require(len(expected) == len(computed), kind+' output count')
        for left, right in zip(expected, computed):
            a = left.detach().numpy()
            require(a.shape == right.shape and np.isfinite(a).all() and np.isfinite(right).all(),
                    kind+' output mismatch')
            biggest = max(biggest, float(np.abs(a-right).max()))
            require(np.allclose(a, right, rtol=1e-4, atol=0.001 if kind == 'judge' else 0.00015),
                    f'{kind} differs from ONNX, max abs error {biggest:g}')
    return biggest


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name, spec in SPECS.items():
        error = compare(name, load(name), BUNDLE/spec['file'])
        print(f'{name:12} OK    max absolute error {error:.7g}')
