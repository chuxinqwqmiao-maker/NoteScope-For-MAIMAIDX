"""Reference optimization loop for sequence. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Sequence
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


def distances(rows):
    return np.array([[[k / 6.0, min(1.0, max(-1.0, (k / 30.0 - s['prior'] - 0.13) * 6.5)), min(1.0, max(-1.0, (s['after'] - k / 30.0) * 6.5)), float(bool(s['zone']))] for k in range(-3, 10)] for s in rows], np.float32)


def clips(mat, ids, index, train=False):
    n = len(ids)
    if train:
        offset = torch.multinomial(torch.tensor([0.22, 0.54, 0.22, 0.02], device='cuda'), n, True)
    else:
        offset = torch.full((n,), 1, dtype=torch.long, device='cuda')
    ts = offset[:, None] + torch.arange(13, device='cuda')[None, :]
    x = mat[ids[:, None], ts, :, :, :].float().permute(0, 1, 4, 2, 3) / 255.0
    y = index[ids[:, None], ts]
    if train:

        def rand(*shape):
            return torch.rand(n, *shape, device='cuda')
        ang = (rand() - 0.5) * 0.28
        zoom = 0.88 + rand() * 0.25
        c = ang.cos() * zoom
        s = ang.sin() * zoom
        theta = torch.stack([c, -s + (rand() - 0.5) * 0.09, (rand() - 0.5) * 0.17, s, c + (rand() - 0.5) * 0.08, (rand() - 0.5) * 0.22], 1).reshape(n, 2, 3)
        x = F.grid_sample(x.reshape(n, 39, 56, 72), F.affine_grid(theta, (n, 39, 56, 72), align_corners=False), padding_mode='border', align_corners=False).reshape(n, 13, 3, 56, 72)
        x = x * (0.9 + 0.2 * rand(1, 3, 1, 1)) * (0.77 + 0.44 * rand(1, 1, 1, 1))
        x = x + 0.185 * rand(1, 1, 1, 1) ** 2 * (1.0 - x)
        x = x + 0.015 * torch.randn_like(x)
        x = x.clamp(0, 1)
    return (x, y)


def record(pred, labels, mask):
    outcome = {}
    result = pred.argmax(1)
    m = pred.max(1)
    valid = mask & (labels >= 0)
    for p in [0.0, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]:
        z = valid & (m >= p)
        cms = np.zeros((6, 6), int)
        np.add.at(cms, (labels[z], result[z]), 1)
        outcome[p] = dict(n=int(valid.sum()), kept=int(z.sum()), correct=int((result[z] == labels[z]).sum()), confusion=cms.tolist())
    return outcome


@torch.inference_mode()
def check(net, mat, tok, near, ids):
    net.eval()
    out = []
    frames = []
    tracks = []
    for b in range(0, len(ids), 64):
        x, _ = clips(mat, ids[b:b + 64], tok)
        a, v, g = net(x, near[ids[b:b + 64]])
        tracks.append(g.softmax(2)[:, :, 1].cpu().numpy())
        out.append(a.softmax(1).cpu().numpy())
        frames.append(v.softmax(2).cpu().numpy())
    return (np.concatenate(out), np.concatenate(frames), np.concatenate(tracks))


def fit(rows, mat, hold, epochs, name):
    folder = D / name
    folder.mkdir(exist_ok=True)
    assert not (folder / 'results.json').exists()
    device = 'cuda'
    seed = 3735
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    y = np.array([s['label'] for s in rows], int)
    v = np.array([s['i'] for s in rows])
    weak = np.array([bool(s.get('weak')) for s in rows])
    holdmask = np.isin(v, hold)
    use = ~holdmask & (y >= 0) & ~weak
    fitid = np.flatnonzero(use)
    valmask = holdmask if hold else np.ones(len(v), bool)
    val = torch.as_tensor(np.flatnonzero(valmask), device=device)
    yy = torch.as_tensor(y, device=device)
    tok = torch.as_tensor(np.array([[s['tok'], s['hit']] for s in rows]).transpose(0, 2, 1), device=device)
    near = torch.as_tensor(distances(rows), device=device)
    net = Sequence().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0021, weight_decay=0.003)
    rng = np.random.default_rng(seed)
    factors = [1, 1, 3, 7, 9, 1]
    ids = np.repeat(fitid, np.array(factors)[y[fitid]])
    batches = math.ceil(len(ids) / 48)
    sch = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.0021, epochs=epochs, steps_per_epoch=batches, pct_start=0.1, div_factor=12, final_div_factor=20)
    count = Counter((int(i) for i in v[fitid]))
    print(name, 'train', len(fitid), count, 'presentation', len(ids), 'dist', np.bincount(y[fitid]), 'excl', hold, flush=True)
    start = time.time()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.015)
    report = []
    for e in range(epochs):
        net.train()
        order = rng.permutation(ids)
        losslog = []
        right = 0
        for b in range(0, len(order), 48):
            k = torch.as_tensor(order[b:b + 48], device=device)
            x, txt = clips(mat, k, tok, True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                a, letters, hit = net(x, near[k])
                loss = criterion(a, yy[k]) + 0.5 * criterion(letters.reshape(-1, 6), txt[:, :, 0].reshape(-1)) + 0.42 * criterion(hit.reshape(-1, 2), txt[:, :, 1].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            optimizer.step()
            sch.step()
            losslog.append(float(loss.detach()))
            right += int((a.argmax(1) == yy[k]).sum())
        log = dict(epoch=e + 1, loss=np.mean(losslog).item(), accuracy=right / len(order), elapsed=time.time() - start, seen=dict(Counter((int(i) for i in v[order]))))
        assert sum(log['seen'].values()) == len(ids) and set(log['seen']) == set(count)
        if (e + 1) % 4 == 0 or e + 1 == epochs:
            pr, fr, tr = check(net, mat, tok, near, val)
            stat = record(pr, y[valmask], (y[valmask] >= 0) & (y[valmask] != 5) & ~weak[valmask])
            log.update(kept=stat[0.9]['kept'], correct=stat[0.9]['correct'], gt=stat[0.9]['n'])
            np.savez(folder / 'last-pred.npz', ids=val.cpu().numpy(), scores=pr, frames=fr, tracks=tr)
            torch.save(net.state_dict(), folder / 'checkpoint.pt')
        report.append(log)
        write(folder / 'progress.json', report)
        print('%02d %.4f %.3f +%ds' % (e + 1, log['loss'], log['accuracy'], log['elapsed']), log.get('correct', ''), log.get('kept', ''), flush=True)
    allids = torch.arange(len(rows), device=device)
    pr, fr, tr = check(net, mat, tok, near, allids)
    np.savez(folder / 'output.npz', scores=pr, frames=fr, tracks=tr)
    info = dict(hold=hold, epochs=epochs, training=len(fitid), sources=dict(count), examples=len(ids), checked=record(pr, y, valmask & (y != 5)), background=record(pr, y, valmask & (y == 5)), replay=not bool(hold), distribution=np.bincount(y[fitid]).tolist(), state=sha(folder / 'checkpoint.pt'))
    write(folder / 'results.json', info)
    print(name, 'complete', info['checked'][0.9], flush=True)
