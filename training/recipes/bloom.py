"""Reference optimization loop for bloom. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Bloom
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


def augment(x, targets):
    n = len(x)
    dev = x.device

    def r(*args):
        return torch.rand(n, *args, device=dev)
    shift = (r() * 5).long() - 2
    idx = torch.arange(n, device=dev)[:, None]
    q = (torch.arange(13, device=dev)[None, :] + shift[:, None]).clamp(0, 12)
    freeze = r() < 0.095
    back = r() < 0.075
    ctrl = freeze | back
    q = torch.where(freeze[:, None], (r(1) * 13).long(), q)
    q = torch.where(back[:, None], 12 - q, q)
    a, b, c = [y[idx, q] for y in targets]
    a[ctrl] = 3
    b[ctrl] = 3
    raw = x[idx, q].permute(0, 1, 2, 5, 3, 4).float() / 255.0
    rot = (r(1) - 0.5) * 0.105
    zoom = 1 + (r(1) - 0.5) * 0.165
    theta = torch.cat((zoom, -rot, (r(1) - 0.5) * 0.095, rot, zoom, (r(1) - 0.5) * 0.12), 1).reshape(n, 2, 3)
    u = raw.reshape(-1, 3, 64, 80)
    raw = F.grid_sample(u, F.affine_grid(theta.repeat_interleave(26, 0), u.shape, align_corners=False), mode='bilinear', padding_mode='border', align_corners=False).reshape(n, 13, 2, 3, 64, 80)
    raw = raw * (r(1, 1, 3, 1, 1) * 0.2 + 0.9) * (r(1, 1, 1, 1, 1) * 0.44 + 0.78) + (r(1, 1, 1, 1, 1) - 0.5) * 0.088
    raw = raw + (r(13, 1, 1, 1, 1) - 0.5) * 0.053
    return ((raw + torch.randn_like(raw) * 0.012).clamp(0, 1), a, b, c)


def train(rows, mat, lab, fold, epochs=24, device='cpu'):
    folder = D / 'bloom' / fold
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / 'proof.json').exists():
        return
    hold = FOLDS[fold]
    torch.manual_seed(638991)
    net = Bloom().to(device)
    net.tower = net.tower.to(memory_format=torch.channels_last)
    ids = torch.tensor([n for n, r in enumerate(rows) if r['eligible'] and r['i'] not in hold])
    freq = torch.tensor([r['label'] for r in rows])[ids].bincount(minlength=3)
    seen = torch.zeros(len(rows), dtype=torch.long)
    bs = 18 if device == 'cpu' else 8
    steps = math.ceil(len(ids) * 1.31 / bs)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.035)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0029, epochs * steps, pct_start=0.12)
    priority = freq[torch.tensor([r['label'] for r in rows])[ids]].float().clamp_min(1).pow(-0.73)
    wt = torch.tensor([1.0, 1.0, 1.0, 0.19], device=device)
    w2 = torch.tensor([0.85, 1.0, 0.8, 0.26], device=device)
    w3 = torch.tensor([0.86, 1.0, 1.0, 0.33, 0.19], device=device)
    hist = []
    start = time.monotonic()
    print(fold, 'starting', device, len(ids), freq.tolist(), flush=True)
    with (folder / 'seen.jsonl').open('w') as f:
        for ep in range(epochs):
            net.train()
            order = torch.cat((ids, ids[torch.multinomial(priority, steps * bs - len(ids), replacement=True)]))
            order = order[torch.randperm(len(order))]
            seen += torch.bincount(order, minlength=len(rows))
            f.write(json.dumps(dict(epoch=ep + 1, indices=order.tolist())) + '\n')
            total = torch.zeros(3, device=device)
            for ix in order.split(bs):
                x, a, b, c = augment(mat.index_select(0, ix).to(device), [u.index_select(0, ix).to(device) for u in lab])
                opt.zero_grad(set_to_none=True)
                z, p, u = net(x)
                loss1 = F.cross_entropy(z.transpose(1, 2), a, weight=wt, label_smoothing=0.003)
                loss2 = F.cross_entropy(p.transpose(1, 2), b, weight=w2, label_smoothing=0.004)
                loss3 = F.cross_entropy(u.transpose(1, 2), c, weight=w3, label_smoothing=0.006)
                loss = loss1 + 0.68 * loss2 + 0.36 * loss3
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 6.0)
                opt.step()
                sched.step()
                total += torch.stack((loss1, loss2, loss3)).detach()
            hist.append([round(x, 5) for x in (total / steps).tolist()])
            if ep == 0 or (ep + 1) % 4 == 0:
                print(fold, ep + 1, hist[-1], round(time.monotonic() - start, 2), flush=True)
    assert int((seen > 0).sum()) == len(ids) and int(seen[ids].min()) >= epochs
    torch.save(net.state_dict(), folder / 'state.pt')
    net.eval()
    with torch.inference_mode():
        y = []
        for batch in mat.split(bs):
            x = batch.to(device).permute(0, 1, 2, 5, 3, 4).float() / 255.0
            y.append([w.softmax(-1).cpu() for w in net(x)])
        a, b, c = [torch.cat(z) for z in zip(*y)]
        np.savez_compressed(folder / 'pred.npz', event=a.numpy(), phase=b.numpy(), still=c.numpy())
        mask = torch.tensor([r['eligible'] and (not hold or r['i'] in hold) for r in rows], dtype=torch.bool)
        mx, k = a[mask, :, :3].amax(1).max(1)
        keep = mx > 0.95
        g = torch.tensor([r['label'] for r in rows])[mask]
        cm = torch.bincount((3 * g + k)[keep], minlength=9).reshape(3, 3)
        stats = dict(total=len(g), strong=int(keep.sum()), wrong=int(cm.sum() - cm.trace()), matrix=cm.tolist())
        print(fold, stats, flush=True)
    write(folder / 'proof.json', dict(device=device, hold=hold, epochs=epochs, train=len(ids), presentations=int(seen.sum()), counts=freq.tolist(), history=hist, examples=sha(D / 'touch-index.json'), seen=sha(folder / 'seen.jsonl'), state=sha(folder / 'state.pt'), validation=stats))
