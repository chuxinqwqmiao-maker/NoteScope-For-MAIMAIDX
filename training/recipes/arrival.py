"""Reference optimization loop for arrival. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Finish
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


def transform(x, a, b, c):
    n = x.shape[0]
    d = x.device

    def rand(*k):
        return torch.rand((n, *k), device=d)
    rot = (rand(1) - 0.5) * 0.14
    zoom = 1 + (rand(1) - 0.5) * 0.121
    theta = torch.cat((zoom, -rot, (rand(1) - 0.5) * 0.104, rot, zoom, (rand(1) - 0.5) * 0.2), 1).reshape(-1, 2, 3)
    raw = x.reshape(-1, 3, 48, 108)
    y = F.grid_sample(raw, F.affine_grid(theta.repeat_interleave(39, 0), raw.shape, align_corners=False), padding_mode='border', mode='bilinear', align_corners=False).reshape(-1, 39, 3, 48, 108)
    freeze = rand() < 0.13
    flat = (rand() * 39).long()
    y[freeze] = y[torch.arange(n, device=d), flat][freeze, None]
    a[freeze] = 4
    b[freeze] = 3
    c[freeze] = -100
    y = y * (rand(1, 3, 1, 1) * 0.185 + 0.9075) * (rand(1, 1, 1, 1) * 0.5 + 0.75) + (rand(1, 1, 1, 1) - 0.5) * 0.12
    y = y + (rand(39, 1, 1, 1) - 0.5) * 0.045
    return (y + torch.randn_like(y) * 0.014).clamp(0.0, 1.0)


def fit(rows, mat, lab, name, epochs=22):
    dest = D / 'finish15' / name
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / 'proof.json').exists():
        return
    hold = FOLDS[name]
    torch.manual_seed(276341)
    model = Finish().cuda()
    model.body = model.body.to(memory_format=torch.channels_last)
    ids = torch.tensor([k for k, s in enumerate(rows) if s['eligible'] and s['i'] not in hold], device='cuda', dtype=torch.long)
    ys = torch.tensor([max(0, s['c']) for s in rows], device='cuda', dtype=torch.long)
    freq = ys[ids].bincount(minlength=4)
    batch = 24
    count = len(ids)
    steps = math.ceil(count * 1.34 / batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00285, weight_decay=0.024)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.00295, steps * epochs, pct_start=0.134)
    importance = freq[ys[ids]].float().clamp(1).pow(-0.83)
    history = []
    start = time.monotonic()
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.16], device='cuda')
    phase = torch.tensor([0.72, 1.2, 0.72, 0.22], device='cuda')
    seen = torch.zeros(len(rows), device='cuda', dtype=torch.long)
    with (dest / 'seen.jsonl').open('w') as f:
        for ep in range(epochs):
            model.train()
            order = torch.cat((ids, ids[torch.multinomial(importance, batch * steps - count, replacement=True)]))
            order = order[torch.randperm(len(order), device='cuda')]
            seen += torch.bincount(order, minlength=len(rows))
            f.write(json.dumps(dict(epoch=ep + 1, indices=order.tolist())) + '\n')
            total = torch.zeros(3, device='cuda')
            for bz in order.split(batch):
                a, b, c = [y.index_select(0, bz) for y in lab]
                x = mat.index_select(0, bz).permute(0, 1, 4, 2, 3).float() / 255.0
                x = transform(x, a, b, c)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z, v, d = model(x)
                    l1 = F.cross_entropy(z.transpose(1, 2), a, weight=weights, label_smoothing=0.003)
                    l2 = F.cross_entropy(v.transpose(1, 2), b, weight=phase, label_smoothing=0.004)
                    l3 = F.cross_entropy(d.transpose(1, 2), c, label_smoothing=0.009, reduction='sum') / (c != -100).float().sum().clamp_min(1)
                    loss = l1 + l2 * 0.78 + l3 * 0.38
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
                optimizer.step()
                sched.step()
                total += torch.stack([l1, l2, l3]).detach()
            assert torch.isfinite(total).all()
            history.append([round(v, 5) for v in (total / steps).tolist()])
            if ep == 0 or (ep + 1) % 8 == 0 or ep + 1 == epochs:
                print(name, ep + 1, history[-1], round(time.monotonic() - start, 1), flush=True)
    assert (seen[ids] >= epochs).all() and int((seen != 0).sum()) == len(ids)
    torch.save(model.state_dict(), dest / 'state.pt')
    model.eval()
    with torch.inference_mode():
        preds = []
        for bz in mat.split(24):
            raw = model(bz.permute(0, 1, 4, 2, 3).float() / 255.0)
            preds.append([v.softmax(-1).cpu() for v in raw])
        p, q, y = [torch.cat(v) for v in zip(*preds)]
        np.savez_compressed(dest / 'pred.npz', impact=p.numpy(), phase=q.numpy(), chip=y.numpy())
        mask = torch.tensor([s['eligible'] and (s['i'] in hold if hold else True) for s in rows])
        prob = p[mask, :, :4].amax(1)
        m, g = prob.max(1)
        strong = m > 0.96
        cm = torch.bincount((ys.cpu()[mask] * 4 + g)[strong], minlength=16).reshape(4, 4)
        report = dict(n=int(mask.sum()), strong=int(strong.sum()), strong_wrong=int(cm.sum() - cm.trace()), counts=cm.tolist())
        print(name, len(ids), report, flush=True)
    write(dest / 'proof.json', dict(hold=hold, epochs=epochs, training=len(ids), samples=sha(D / 'finish15-index.json'), weights=sha(dest / 'state.pt'), seen=sha(dest / 'seen.jsonl'), presentations=int(seen.sum()), counts=freq.tolist(), history=history, validation=report))
