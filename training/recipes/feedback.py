"""Reference optimization loop for feedback. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Illumination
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
from .sequence import distances, record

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


def fetch_tensors(rows):
    mat = torch.empty((len(rows), 15, 96, 64, 3), device='cuda', dtype=torch.uint8)
    at = 0
    for i in ids:
        m = read(D / f'raw{i}.json')
        assert m['sha256'] == sha(D / f'raw{i}.npy')
        x = np.load(D / f'raw{i}.npy', mmap_mode='c')
        assert rows[at]['i'] == i and rows[at + len(x) - 1]['index'] == len(x) - 1
        for k in range(0, len(x), 64):
            a = torch.from_numpy(x[k:k + 64, 1:16])
            mat[at + k:at + k + len(a)].copy_(a)
        at += len(x)
        del x
    return mat


def sample(mat, y, sel, train=False):
    n = len(sel)
    if train:
        offset = torch.multinomial(torch.tensor([0.2, 0.61, 0.19], device='cuda'), n, True)
    else:
        offset = torch.full((n,), 1, dtype=torch.long, device='cuda')
    t = offset[:, None] + torch.arange(13, device='cuda')[None, :]
    z = mat[sel[:, None], t].float().permute(0, 1, 4, 2, 3) / 255.0
    tags = y[sel[:, None], t + 1]
    if train:

        def rand(*dims):
            return torch.rand(n, *dims, device='cuda')
        ang = (rand() - 0.5) * 0.23
        zoom = 0.885 + rand() * 0.22
        c = ang.cos() * zoom
        s = ang.sin() * zoom
        theta = torch.stack([c, -s + (rand() - 0.5) * 0.06, (rand() - 0.5) * 0.16, s, c + (rand() - 0.5) * 0.07, (rand() - 0.5) * 0.14], 1).reshape(n, 2, 3)
        z = F.grid_sample(z.reshape(n, 39, 96, 64), F.affine_grid(theta, (n, 39, 96, 64), align_corners=False), padding_mode='border', align_corners=False).reshape(n, 13, 3, 96, 64)
        z = z * (0.91 + 0.18 * rand(1, 3, 1, 1)) * (0.79 + 0.46 * rand(1, 1, 1, 1))
        z = z + 0.13 * rand(1, 1, 1, 1) ** 2 * (1.0 - z) + 0.012 * torch.randn_like(z)
        z[:, :, :, 64:] *= rand(1, 1, 1, 1) > 0.1
        z = z.clamp(0, 1)
    return (z, tags)


@torch.inference_mode()
def run_test(net, mat, tags, geo, sel):
    net.eval()
    out = [[] for _ in range(4)]
    for k in range(0, len(sel), 32):
        batch = sel[k:k + 32]
        z, t = sample(mat, tags, batch)
        for acc, v in zip(out, net(z, geo[batch])):
            acc.append(v.softmax(-1).cpu().numpy())
    return tuple((np.concatenate(z) for z in out))


def fit_fx(rows, mat, hold, epochs, name):
    folder = D / name
    folder.mkdir(exist_ok=True)
    assert not (folder / 'results.json').exists()
    seed = 132067
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = np.array([r['grade'] for r in rows])
    views = np.array([r['i'] for r in rows])
    weak = np.array([r['weak'] for r in rows])
    valmask = np.isin(views, hold)
    trainmask = (labels >= 0) & ~weak & ~valmask
    if not hold:
        valmask[:] = True
    fitid = np.flatnonzero(trainmask)
    counts = Counter(map(int, views[fitid]))
    mult = np.array([1, 4, 4, 8, 8, 2])
    use = np.repeat(fitid, mult[labels[fitid]])
    print(name, 'fit', len(fitid), counts, np.bincount(labels[fitid]), 'present', len(use), flush=True)
    yy = torch.as_tensor(labels, device='cuda')
    tags = torch.as_tensor(np.array([r['tags'] for r in rows]), device='cuda')
    geo = torch.as_tensor(distances([dict(r, zone=r['kind'] == 'break') for r in rows]), device='cuda')
    val = torch.as_tensor(np.flatnonzero(valmask), device='cuda')
    net = Illumination().cuda()
    net.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.004)
    b = 36
    sch = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.0022, epochs=epochs, steps_per_epoch=math.ceil(len(use) / b), pct_start=0.125, div_factor=15, final_div_factor=18)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.012, reduction='none')

    def ce(x, y):
        return criterion(x.reshape(-1, x.shape[-1]), y.flatten()).sum() / (y >= 0).sum().clamp_min(1)
    prog = []
    start = time.time()
    for e in range(epochs):
        net.train()
        order = rng.permutation(use)
        losslog = []
        right = 0
        for k in range(0, len(order), b):
            sel = torch.as_tensor(order[k:k + b], device='cuda')
            x, t = sample(mat, tags, sel, True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v, c, d, h = net(x, geo[sel])
                loss = ce(v, yy[sel]) + 0.55 * ce(c, t[:, :, 0]) + 0.35 * ce(d, t[:, :, 1]) + 0.25 * ce(h, t[:, :, 2])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            optimizer.step()
            sch.step()
            losslog.append(float(loss.detach()))
            right += int((v.argmax(1) == yy[sel]).sum())
        log = dict(epoch=e + 1, loss=float(np.mean(losslog)), correct=right, elapsed=round(time.time() - start, 2), seen=dict(Counter(map(int, views[order]))))
        assert sum(log['seen'].values()) == len(use) and set(log['seen']) == set(counts)
        if (e + 1) % 4 == 0 or e + 1 == epochs:
            p, c, d, h = run_test(net, mat, tags, geo, val)
            value = record(p, labels[valmask], (labels[valmask] >= 0) & ~weak[valmask])
            log.update(val=value[0.9])
            torch.save(net.state_dict(), folder / 'checkpoint.pt')
        prog.append(log)
        write(folder / 'progress.json', prog)
        print(name, e + 1, round(log['loss'], 4), round(right / len(use), 4), log['elapsed'], (log.get('val') or {}).get('correct'), (log.get('val') or {}).get('kept'), flush=True)
    p, c, d, h = run_test(net, mat, tags, geo, torch.arange(len(rows), device='cuda'))
    np.savez(folder / 'scores.npz', vote=p, color=c, direction=d, gate=h)
    result = dict(samples=len(fitid), sources=dict(counts), distribution=np.bincount(labels[fitid]).tolist(), examples=len(use), seen=prog[-1]['seen'], hold=hold, epochs=epochs, raw=sha(D / 'events.json'), checkpoint=sha(folder / 'checkpoint.pt'), hidden=record(p, labels, valmask & np.array([bool(r.get('hidden', False)) for r in rows])), all=record(p, labels, valmask))
    write(folder / 'results.json', result)
    write(folder / 'samples.json', fitid.tolist())
    print('COMPLETE', name, result['hidden'][0.9], flush=True)
