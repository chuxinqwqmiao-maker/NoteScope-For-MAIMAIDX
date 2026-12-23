"""Reference optimization loop for impact. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Impact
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


def geom(s):
    b = float(s['kind'] == 'BREAK')
    lo, hi = (s['lo'], s['hi'])
    return [[(k - 3) / 6.0, min(1.0, max(-1.0, ((k - 3) / 30 - lo - 0.11) * 6.5)), min(1.0, max(-1.0, (hi - (k - 3) / 30) * 6.5)), b, float(s['pos'][0] in 'ABCDE')] for k in range(13)]


def augment(mat, ids, aux, train=True):
    geo, ys, st, cu, dr = [v.index_select(0, ids) for v in aux]
    b = len(ids)
    data = mat.index_select(0, ids)
    if not train:
        return (data.permute(0, 1, 4, 2, 3).float() / 255.0, geo, ys, st, cu, dr)
    device = ids.device

    def rand(*k):
        return torch.rand((b, *k), device=device)
    time = torch.arange(13, device=device)[None, :]
    shift = ((rand() - 0.5) * 3.0).round().long()
    starts = st.argmax(1)
    shift = torch.where((starts - shift < 1) | (starts - shift >= 11), 0, shift)
    freeze = rand() < 0.062
    steal = rand() < 0.034
    ctrl = freeze | steal
    stamp = (time + shift[:, None]).clamp(0, 12)
    stamp = torch.where(freeze[:, None], (rand(1) * 13).long(), stamp)
    stamp = torch.where(steal[:, None], torch.minimum(stamp, (starts - 2).clamp(0, 12)[:, None]), stamp)
    sel = torch.arange(b, device=device)[:, None]
    st = st[sel, stamp]
    st[ctrl] = 0
    cu = cu[sel, stamp]
    cu[ctrl] = -100
    dr[ctrl] = -100
    ys[ctrl] = 5
    x = data[sel, stamp].permute(0, 1, 4, 2, 3).float() / 255.0
    roi = rand(1, 5)
    rot = (roi[:, :, 0] - 0.5) * 0.054
    zoom = 1 + (roi[:, :, 1] - 0.5) * 0.072
    dx = (roi[:, :, 2] - 0.5) * 0.112
    dy = (roi[:, :, 3] - 0.5) * 0.063
    theta = torch.cat((zoom, -rot, dx, rot, zoom, dy), 1).reshape(b, 2, 3)
    raw = x.reshape(-1, 3, 96, 64)
    raw = F.grid_sample(raw, F.affine_grid(theta.repeat_interleave(13, 0), raw.shape, align_corners=False), mode='bilinear', padding_mode='border', align_corners=False)
    x = raw.reshape(-1, 13, 3, 96, 64) * (rand(1, 3, 1, 1) * 0.19 + 0.905) * (rand(1, 1, 1, 1) * 0.39 + 0.805) + (rand(1, 1, 1, 1) - 0.5) * 0.1
    x = x + (rand(13, 1, 1, 1) - 0.5) * 0.051
    x = (x + torch.randn_like(x) * 0.013).clamp(0, 1)
    return (x, geo, ys, st, cu, dr)


def fit(mat, rows, aux, fold, epochs=21):
    torch.manual_seed(12872)
    where = D / 'impact' / fold
    where.mkdir(exist_ok=True, parents=True)
    if (where / 'proof.json').is_file():
        return
    hold = FOLDS[fold]
    valid = torch.tensor([r['eligible'] for r in rows], device='cuda')
    mask = torch.tensor([r['i'] not in hold for r in rows], device='cuda') & valid
    ids = torch.nonzero(mask).flatten()
    net = Impact().cuda()
    net.body = net.body.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0026, weight_decay=0.022)
    bsz = 64
    labels = aux[1]
    steps = math.ceil(len(ids) * 1.23 / bsz)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00265, steps * epochs, pct_start=0.1)
    freq = labels[ids].bincount(minlength=6)
    prior = mask.float() * freq[labels].clamp_min(1).float().pow(-0.82)
    seen = torch.zeros(len(rows), dtype=torch.long, device='cuda')
    history = []
    print('start', fold, len(ids), freq.tolist(), torch.cuda.mem_get_info()[0] // 1048576, flush=True)
    start = time.monotonic()
    with (where / 'seen.jsonl').open('w') as out:
        for ep in range(epochs):
            net.train()
            order = torch.cat((ids, torch.multinomial(prior, steps * bsz - len(ids), replacement=True)))
            order = order[torch.randperm(len(order), device='cuda')]
            seen += torch.bincount(order, minlength=len(rows))
            out.write(json.dumps(dict(epoch=ep + 1, indices=order.tolist())) + '\n')
            out.flush()
            score = torch.zeros(4, device='cuda')
            for bz in order.split(bsz):
                opt.zero_grad(set_to_none=True)
                x, geo, y, st, cu, dr = augment(mat, bz, aux)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z, t, u, d = net(x, geo)
                    loss1 = F.cross_entropy(z, y, label_smoothing=0.011)
                    loss2 = -(st * F.log_softmax(t, 1)).sum(1).mean()
                    loss3 = F.cross_entropy(u.transpose(1, 2), cu, label_smoothing=0.023)
                    loss4 = F.cross_entropy(d, dr, label_smoothing=0.018)
                    loss = loss1 + 0.41 * loss2 + 0.41 * loss3 + 0.31 * loss4
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 6.5)
                opt.step()
                sched.step()
                score += torch.stack([loss1, loss2, loss3, loss4]).detach()
            assert torch.isfinite(score).all()
            history.append([round(t, 4) for t in (score / steps).tolist()])
            if ep == 0 or (ep + 1) % 4 == 0 or ep == epochs - 1:
                print(fold, ep + 1, history[-1], round(time.monotonic() - start, 2), flush=True)
    assert (seen[mask] >= epochs).all() and (not seen[~mask].any())
    torch.save(net.state_dict(), where / 'state.pt')
    net.eval()
    with torch.inference_mode():
        out = []
        for batch in torch.arange(len(rows), device='cuda').split(64):
            x, geo, *_ = augment(mat, batch, aux, False)
            out.append([v.softmax(-1).cpu() for v in net(x, geo)])
        vals = [torch.cat(z) for z in zip(*out)]
        np.savez_compressed(where / 'pred.npz', **{k: v.numpy() for k, v in zip(['grade', 'onset', 'state', 'd'], vals)})
        evalmask = (valid & ~mask if hold else valid).cpu()
        p = vals[0][evalmask]
        v, k = p.max(1)
        g = labels.cpu()[evalmask]
        keep = v > 0.96
        stats = dict(eligible=len(g), correct=int((g == k).sum()), strong=int(keep.sum()), errors=int((keep & (g != k)).sum()), confusion=torch.bincount((6 * g + k)[keep], minlength=36).reshape(6, 6).tolist())
        print(fold, stats['eligible'], stats['correct'], stats['strong'], stats['errors'], flush=True)
    write(where / 'proof.json', dict(hold=hold, epochs=epochs, train=len(ids), presentations=int(seen.sum()), counts=freq.tolist(), history=history, examples=sha(D / 'sample-imp.json'), seen=sha(where / 'seen.jsonl'), state=sha(where / 'state.pt'), validation=stats))
