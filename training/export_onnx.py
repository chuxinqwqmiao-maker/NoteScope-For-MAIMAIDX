"""Convert reviewed numerical parameters into a new, mutually pinned CPU inference bundle.
SPDX-License-Identifier: AGPL-3.0-only
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import shutil
import tempfile

import numpy as np
import onnx
import torch

from parameters import BUNDLE, GRADES, PARAMS, SPECS, compare, examples, load, require


def export_head(key, net, destination, judge_hash):
    spec = SPECS[key]
    names = list(spec['inputs'])
    outputs = list(spec['outputs'])
    inputs = examples(key, 2, np.random.default_rng(2026))
    axes = {n: {0: 'batch'} for n in names+outputs} if key != 'judge' else None
    torch.onnx.export(net, tuple(torch.from_numpy(t) for t in inputs.values()), str(destination),
                      input_names=names, output_names=outputs, dynamo=False, external_data=False,
                      do_constant_folding=True, opset_version=spec['opsets'][0], dynamic_axes=axes)
    obj = onnx.load(destination)
    # Preserve the runtime's fixed non-batch dimensions, including the 39-frame slide track.
    for tensor in obj.graph.output:
        sizes = spec['outputs'][tensor.name]
        require(len(sizes) == len(tensor.type.tensor_type.shape.dim), key+' output rank')
        for axis, wanted in zip(tensor.type.tensor_type.shape.dim, sizes):
            if isinstance(wanted, int):
                axis.ClearField('dim_param')
                axis.dim_value = wanted
    if key == 'judge':
        import ultralytics
        metadata = dict(description='NoteScope custom five-class detector', task='detect',
                        names=repr(dict(enumerate(GRADES))), imgsz='[320, 320]', batch='1',
                        version=ultralytics.__version__, author='NoteScope contributors / Ultralytics',
                        license='AGPL-3.0 (https://ultralytics.com/license)')
    else:
        metadata = {'notescope.kind':key, 'notescope.schema':'NoteScope/Temporal-1',
                    'notescope.judge':judge_hash}
        if spec['declared_labels']:
            metadata['notescope.classes'] = json.dumps(spec['declared_labels'])
    onnx.helper.set_model_props(obj, metadata)
    onnx.checker.check_model(obj)
    onnx.save_model(obj, destination)
    compare(key, net, destination)
    return sha256(destination.read_bytes()).hexdigest()


def export(directory, parameters=PARAMS):
    out = directory.absolute()
    require(not out.exists(), 'Output directory must be new')
    out.parent.mkdir(exist_ok=True, parents=True)
    manifest = {'schema':'NoteScope/Temporal-1'}
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='ns-export-') as tmp:
        stage = Path(tmp)/'models'
        stage.mkdir()
        for k in ['judge']+[h for h in SPECS if h != 'judge']:
            net = load(k, parameters)
            filename = stage/SPECS[k]['file']
            manifest[k] = export_head(k, net, filename, manifest.get('judge'))
            print(k, 'converted and compared against PyTorch', flush=True)
        (stage/'judge.bundle.json').write_text(json.dumps(manifest, sort_keys=True, indent=2)+'\n',
                                               'utf8', newline='\n')
        # The DX NumPy network has a separate trainer and is independent of the ONNX detector.
        shutil.copyfile(BUNDLE/'dx-simple.npz', stage/'dx-simple.npz')
        require(not out.exists(), 'Destination appeared during conversion')
        stage.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export a local bundle. This never replaces desktop models.')
    parser.add_argument('new_directory', type=Path)
    parser.add_argument('--parameters', type=Path, default=PARAMS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    export(args.new_directory, args.parameters)
