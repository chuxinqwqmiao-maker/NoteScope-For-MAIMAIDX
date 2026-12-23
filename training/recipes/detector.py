"""Single-device sampling and photometric augmentation from the final detector stage.
This public version keeps validation sources separate, takes labels from the supplied
dataset and starts from the public numeric weights. It never imports older checkpoints.
SPDX-License-Identifier: AGPL-3.0-only
"""
from pathlib import Path
from collections import Counter
import json
import math
import random
import sys

import torch
from torch.utils.data import Sampler
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.data.build import InfiniteDataLoader

from parameters import GRADES, ROOT, load

CONFIG = json.loads((ROOT/'data/detector-stages.json').read_text('utf8'))


def entries(data):
    data = Path(data).resolve(strict=True)
    sys.path.insert(0, str(ROOT/'app/Codex/plugins/notescope'))
    try:
        import studio
        studio.check_split(data)
    finally:
        sys.path.pop(0)
    truth, sources = {}, {}
    for line in (data/'manifest.jsonl').read_text('utf8').splitlines():
        r = json.loads(line)
        name = r['image']
        label = data/'labels'/r['split']/(name+'.txt')
        coords = label.read_text('utf8').split()
        grade = 'BACKGROUND'
        if coords:
            if len(coords) != 5 or coords[0] not in tuple(map(str, range(5))):
                raise ValueError('Expected exactly one grade box or an empty label')
            xywh = list(map(float, coords[1:]))
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in xywh) or min(xywh[2:]) <= 0:
                raise ValueError('Invalid normalized box')
            grade = GRADES[int(coords[0])]
        if 'grade' in r and r['grade'] != grade:
            raise ValueError('Manifest and box grade disagree')
        if r['split'] != 'train':
            continue
        if name in truth:
            raise ValueError('Image names must be unique')
        truth[name] = grade
        sources[name] = r['source']
    return truth, sources


def make_trainer(data):
    """Return the sampler and trainer types for one verified external dataset."""
    data = Path(data).resolve(strict=True)
    truth, sourcemap = entries(data)
    factors = CONFIG['repeat']
    seed = CONFIG['stages'][-1]['seed']

    class Balanced(Sampler):

        def __init__(self, ds):
            self.n = 0
            self.meter = Counter()
            self.entries = []
            seen = set()
            observed = Counter()
            for i, im in enumerate(ds.im_files):
                path = Path(im)
                assert path.resolve().parent in [(data / 'images' / s).resolve() for s in ['train']] and path.stem not in seen
                seen.add(path.stem)
                named = truth[path.stem]
                label = ds.labels[i]['cls'].reshape(-1).tolist()
                assert label == ([] if named == 'BACKGROUND' else [GRADES.index(named)])
                observed[named] += factors[named]
                self.meter[sourcemap[path.stem]] += factors[named]
                self.entries.extend([i] * factors[named])
            assert seen == set(truth)
            assert set(self.meter) == set(sourcemap.values())
            print('balanced train presentations', len(self.entries), dict(observed), 'unique', len(seen), flush=True)

        def __len__(self):
            return len(self.entries)

        def __iter__(self):
            positions = list(self.entries)
            random.Random(self.n + seed).shuffle(positions)
            self.n += 1
            return iter(positions)

    class LocalTrainer(DetectionTrainer):

        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.data['nc'] != len(GRADES) or weights is not None:
                raise ValueError('Only the five-grade numeric starter is supported')
            return load('judge', inference=False)


        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            imgs = batch['img']
            per_seen = Counter((sourcemap[Path(f).stem] for f in batch['im_file']))
            if not hasattr(self, 'audit'):
                self.audit = Counter()
            self.audit.update(per_seen)
            b, c, h, w = imgs.shape
            kw = dict(device=imgs.device, dtype=imgs.dtype)

            def rand():
                return torch.rand(b, 1, 1, 1, **kw)
            xx = torch.linspace(0.0, 1.0, w, **kw).view(1, 1, 1, w)
            yy = torch.linspace(0.0, 1.0, h, **kw).view(1, 1, h, 1)
            u = xx - rand() + (yy - 0.5) * (0.32 * rand() - 0.16)
            v = yy - rand()
            strength = (rand() < 0.48) * (0.12 + 0.62 * rand())
            haze = strength * torch.exp(-0.5 * ((u / (0.04 + 0.21 * rand())).square() + (v / (0.08 + 0.5 * rand())).square()))
            base = (rand() < 0.42) * rand() * 0.26
            haze = base + haze * (1 - base)
            imgs = imgs * (1 - haze) + haze
            soft = (rand() < 0.3) * (0.2 + 0.65 * rand())
            imgs = imgs * (1 - soft) + torch.nn.functional.avg_pool2d(imgs, 5, 1, 2) * soft
            imgs = imgs * (0.94 + 0.12 * torch.rand(b, c, 1, 1, **kw))
            imgs = imgs + torch.randn_like(imgs) * (rand() * 0.014)
            batch['img'] = imgs.clamp_(0.0, 1.0)
            return batch

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
            if mode != 'train':
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            if self.world_size not in (0, 1):
                raise ValueError('Use only one device for this sampler')
            ds = self.build_dataset(dataset_path, mode, batch_size)
            return InfiniteDataLoader(ds, batch_size=batch_size, sampler=Balanced(ds), num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=ds.collate_fn, drop_last=False)

    return Balanced, LocalTrainer
