"""Inspect a Studio dataset and optionally fine-tune the public five-grade detector.
This command never edits the shipped model bundle or the desktop model directory.
SPDX-License-Identifier: AGPL-3.0-only
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(args, config_dir):
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', YOLO_CONFIG_DIR=str(config_dir),
                      WANDB_MODE='disabled', COMET_MODE='DISABLED')
    from ultralytics import settings
    settings.update({k: False for k in ('sync', 'clearml', 'comet', 'dvc', 'hub', 'mlflow',
                                         'neptune', 'raytune', 'wandb') if k in settings})
    import torch
    from parameters import GRADES, load, save_params
    from recipes.detector import entries, make_trainer, CONFIG
    path = args.dataset.resolve(strict=True)
    if not path.is_dir() or (args.train and path.is_relative_to(ROOT)):
        raise ValueError('Use a separate private dataset directory for training')
    if args.train and (args.epochs < 1 or args.batch < 1 or args.device not in ('cpu', '0')):
        raise ValueError('Choose cpu or 0 and positive integer epochs and batch size')
    # The portable demonstration data uses "." for its reference directory.
    os.chdir(path)
    truth, sources = entries(path)
    counts = Counter(truth.values())
    print('Train only', dict(counts), 'sources', len(set(sources.values())))
    print('Weighted examples per epoch', sum(CONFIG['repeat'][c]*n for c, n in counts.items()))
    if not args.train:
        torch.set_num_threads(2)
        model = load('judge', inference=False).eval()
        with torch.inference_mode():
            model(torch.zeros((1, 3, 320, 320)))
        print('Numeric starter and split checked. No optimizer step or deployment.')
        return
    if not set(GRADES) <= counts.keys():
        raise ValueError('Use reviewed training examples of all five grades')
    if args.output is None or args.output.exists() or args.output.is_relative_to(ROOT):
        raise ValueError('Choose --output outside the repository in a new private directory')
    out = args.output
    _, trainer_type = make_trainer(path)
    options = CONFIG['stages'][-1].copy()
    options.update(data=str(path/'data.yaml'), project=str(out), name='candidate',
                   model='yolo11n.yaml', pretrained=False, task='detect', mode='train',
                   batch=args.batch, epochs=args.epochs, patience=args.epochs,
                   device=args.device, val=True, save_period=-1)
    out.mkdir(exist_ok=False, parents=True)
    trainer = trainer_type(overrides=options)
    trainer.train()
    # Only open the new local result, never an externally supplied checkpoint.
    own = Path(trainer.best).resolve(strict=True)
    if not own.is_relative_to(out):
        raise ValueError('Unexpected checkpoint location')
    from ultralytics import YOLO
    best = YOLO(str(own))
    save_params(best.model.float().cpu(), out/'judge.npz')
    from parameters import compare
    restored = load('judge', out)
    filename = Path(best.export(format='onnx', imgsz=320, batch=1, dynamic=False,
                                nms=False, simplify=False, opset=18)).resolve(strict=True)
    compare('judge', restored, filename)
    print('Validated single-detector candidate', filename)
    print('Keep it separate from the original bundle. Validate on unseen recordings.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('--train', action='store_true', help='explicitly start optimization on your data')
    p.add_argument('--output', type=Path, help='new private directory required for --train')
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--device', default='cpu', choices=['cpu', '0'])
    args = p.parse_args()
    if args.output:
        args.output = args.output.resolve()
    with tempfile.TemporaryDirectory(prefix='notescope-detector-') as scratch:
        run(args, Path(scratch))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(str(error))
