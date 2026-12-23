"""Reference optimization loop for glyph. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Glyph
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
    d = x.device

    def rand(*s):
        return torch.rand((n, *s), device=d)
    shift = (rand(2) - 0.5) * 0.155
    rot = (rand(1) - 0.5) * 0.113
    scale = rand(1) * 0.13 + 0.935
    theta = torch.cat((scale, -rot, shift[:, :1], rot, scale, shift[:, 1:]), 1).reshape(-1, 2, 3)
    img = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode='border', align_corners=False)
    img = img * (rand(3, 1, 1) * 0.17 + 0.915) * (rand(1, 1, 1) * 0.46 + 0.77) + (rand(1, 1, 1) - 0.5) * 0.13
    yy = torch.linspace(-1, 1, 56, device=d).reshape(1, 1, -1, 1)
    xx = torch.linspace(-1, 1, 112, device=d).reshape(1, 1, 1, -1)
    u = xx * torch.where(rand(1, 1, 1) > 0.5, 1.0, -1.0) + yy * (rand(1, 1, 1) - 0.5) * 1.4
    cutoff = rand(1, 1, 1) * 1.04 - 0.47
    mask = ((u - cutoff) * 30).sigmoid() * (rand(1, 1, 1) < 0.69)
    neutral = rand(1, 1, 1) * 0.87 + 0.05 + rand(3, 1, 1) * 0.13
    x = img * (1 - mask) + neutral * mask
    return (x + torch.randn_like(x) * 0.016).clamp(0, 1)


def fit(tag, hold, epochs=24):
    torch.manual_seed(273)
    folder = D / tag
    folder.mkdir(exist_ok=True)
    rows = read(D / 'examples.json')
    a = np.load(D / 'clips.npy', allow_pickle=False)
    y = torch.tensor([r['c'] for r in rows], device='cuda', dtype=torch.long)
    x = torch.from_numpy(a).cuda().permute(0, 3, 1, 2).float() / 255
    train = torch.tensor([r['i'] not in hold for r in rows], device='cuda')
    counts = y[train].bincount(minlength=6)
    weights = train.float() * counts[y].float().clamp_min(1).pow(-0.68)
    ids = torch.arange(len(rows), device='cuda')
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    net = Glyph().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0028, weight_decay=0.028)
    batch = 128
    n = int(train.sum())
    steps = (int(n * 1.28) + batch - 1) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0029, total_steps=steps * epochs, pct_start=0.12)
    seen = torch.zeros(len(y), device='cuda', dtype=torch.int32)
    history = []
    with (folder / 'seen.jsonl').open('w') as fp:
        for ep in range(epochs):
            net.train()
            order = torch.cat((ids[train], torch.multinomial(weights, batch * steps - n, replacement=True)))
            order = order[torch.randperm(len(order), device='cuda')]
            seen += torch.bincount(order, minlength=len(y)).int()
            fp.write(json.dumps(dict(epoch=ep + 1, indices=order.tolist())) + '\n')
            running = torch.tensor(0.0, device='cuda')
            for b in order.split(batch):
                opt.zero_grad(set_to_none=True)
                inputs = augment(x[b]).to(memory_format=torch.channels_last)
                z = net(inputs)
                loss = F.cross_entropy(z, y[b], label_smoothing=0.011)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                sched.step()
                running += loss.detach()
            history.append(round(float(running / steps), 4))
            if (ep + 1) % 8 == 0:
                print(tag, ep + 1, history[-1], flush=True)
    assert (seen[train] >= epochs).all() and (seen[~train] == 0).all()
    torch.save(net.state_dict(), folder / 'state.pt')
    net.eval()
    evalmask = ~train if hold else train

    def report(z):
        g = y[evalmask]
        q = torch.softmax(z, 1)
        m, p = q.max(1)
        keep = m > 0.96
        return dict(n=int(len(g)), correct=int((g == p).sum()), strong=int(keep.sum()), incorrect_strong=int(((g != p) & keep).sum()), confusion=torch.bincount((g * 6 + p)[keep], minlength=36).reshape(6, 6).tolist())
    with torch.inference_mode():
        plain = report(torch.cat([net(a) for a in x[evalmask].split(160)]))
        masked = report(torch.cat([net(augment(a)) for a in x[evalmask].split(160)]))
    info = dict(hold=hold, epochs=epochs, train=n, counts=counts.tolist(), presentations=int(seen.sum()), samples=sha(D / 'examples.json'), seen=sha(folder / 'seen.jsonl'), state=sha(folder / 'state.pt'), history=history, plain=plain, masked=masked)
    write(folder / 'proof.json', info)
    print(tag, n, 'test', plain['n'], plain['strong'], plain['incorrect_strong'], 'masked', masked['strong'], masked['incorrect_strong'], flush=True)
