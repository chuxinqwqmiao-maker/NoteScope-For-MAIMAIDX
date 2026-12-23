"""Reference optimization loop for strip. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Strips
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


D = Z = None
FOLDS = dict(full=[])
ids = []


def configure(workspace, *, folds=None, source_groups=()):
    """Bind your own preprocessed data. Never put private training output in this repository."""
    global D, Z, FOLDS, ids
    base = Path(workspace).resolve(strict=True)
    if not base.is_dir() or base.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Choose a private dataset directory outside the source tree')
    D = Z = base
    FOLDS = dict(full=[]) if folds is None else dict(folds)
    ids = list(source_groups)


def augment(x):
    n = len(x)
    device = x.device

    def rand(*shape):
        return torch.rand(n, *shape, device=device)
    ang = (rand() - 0.5) * 0.28
    a = 0.85 + 0.29 * rand()
    b = 0.79 + 0.42 * rand()
    flip = torch.where(rand() < 0.5, -1, 1)
    c = ang.cos() * flip
    s = ang.sin() * flip
    m = torch.stack([c * a, -s * b * 0.46, (rand() - 0.5) * 0.3, s * a * 2.23, c * b, (rand() - 0.5) * 0.42], 1).reshape(n, 2, 3)
    x = F.grid_sample(x, F.affine_grid(m, x.shape, align_corners=False), padding_mode='border', align_corners=False)
    x = x * (0.88 + 0.24 * rand(3, 1, 1)) * (0.68 + 0.69 * rand(1, 1, 1))
    x = x + 0.18 * rand(1, 1, 1) ** 2 * (1.0 - x) + 0.02 * torch.randn_like(x)
    return x.clamp(0, 1)


def fit(name, excluded):
    folder = D / name
    folder.mkdir(exist_ok=True)
    assert not (folder / 'results.json').is_file()
    seed = 1257
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rs = read(D / 'checked.json')
    x = torch.from_numpy(np.load(D / 'checked.npy', allow_pickle=False)).to('cuda').float().permute(0, 3, 1, 2) / 255.0
    classes = np.array([r['c'] for r in rs])
    v = np.array([r['i'] for r in rs])
    y = torch.tensor(classes, device='cuda', dtype=torch.long)
    trainids = np.flatnonzero(~np.isin(v, excluded))
    testids = np.flatnonzero(np.isin(v, excluded)) if excluded else trainids
    weights = np.int32([1, 9, 12, 1])[classes]
    weights[[s.get('hard_negative', False) and s['c'] == 3 for s in rs]] = 3
    ids = np.repeat(trainids, weights[trainids])
    model = Strips().cuda()
    epochs = 28
    batch = 48
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0018, epochs=epochs, steps_per_epoch=math.ceil(len(ids) / batch), pct_start=0.14)
    stats = []
    start = time.time()
    for t in range(epochs):
        model.train()
        order = rng.permutation(ids)
        total = 0.0
        correct = 0
        for u in range(0, len(order), batch):
            idx = order[u:u + batch]
            truth = y[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(augment(x[idx]))
                loss = F.cross_entropy(pred, truth, label_smoothing=0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            schedule.step()
            total += float(loss.detach()) * len(idx)
            correct += int((pred.detach().argmax(1) == truth).sum())
        stats.append(dict(epoch=t + 1, loss=total / len(order), training=correct / len(order), seconds=time.time() - start, seen=dict(Counter((int(i) for i in v[order])))))
        write(folder / 'progress.json', stats)
    model.eval()
    torch.save(model.cpu().state_dict(), folder / 'net.pt')
    with torch.no_grad():
        probs = torch.cat([model(a).softmax(-1) for a in x.cpu().split(48)]).numpy()
    np.save(folder / 'scores.npy', probs)
    final = dict(heldout=excluded, epochs=epochs, used=len(trainids), total=len(rs), manifest=sha(D / 'checked.json'), inputs=sha(D / 'checked.npy'), model=sha(folder / 'net.pt'), validation={}, replay=not bool(excluded))
    for t in (0, 0.85, 0.9, 0.95, 0.98):
        p = probs[testids]
        k = p.argmax(-1)
        cm = np.zeros((4, 5), np.int32)
        np.add.at(cm, (classes[testids], np.where(p.max(1) >= t, k, 4)), 1)
        final['validation'][t] = cm.tolist()
    print(name, final['validation'][0.9], flush=True)
    write(folder / 'results.json', final)
