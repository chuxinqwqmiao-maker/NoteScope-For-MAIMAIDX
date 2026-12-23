"""Reference optimization loop for strike. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Strike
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


def augmented(raw, aux, index):
    g, c, ph, ev, on, weight, letter, timing = [x[index] for x in aux]
    x = raw[index].float() / 255.0
    b = len(c)
    device = c.device

    def rand(*tail):
        return torch.rand(b, *tail, device=device)
    theta = torch.zeros(b, 2, 3, device=device)
    offset = torch.where(rand() < 0.35, (rand() * 3).long() - 1, 0)
    ix = (torch.arange(13, device=device)[None, :] + offset[:, None]).clamp(0, 12)
    own = torch.arange(b, device=device)[:, None]
    on_old = on
    on = on[own, ix]
    lose = (on_old.sum(1) > 0.5) & (on.sum(1) < 0.4)
    c[lose] = 5
    letter[lose] = -100
    timing[lose] = -100
    on[lose] = 0
    on = on / on.sum(1, keepdim=True).clamp_min(0.0001)
    ev = ev[own, ix]
    ph = ph[own, ix]
    ph[lose] = -100
    x = x[own, ix]
    zoom = 1.0 + (rand() - 0.5) * 0.093
    theta[:, 0, 0] = torch.where(rand() > 0.75, -zoom, zoom)
    theta[:, 1, 1] = zoom
    theta[:, 0, 1] = (rand() - 0.5) * 0.046
    theta[:, 1, 0] = -theta[:, 0, 1]
    theta[:, :, 2] = (rand(2) - 0.5) * 0.094
    u = x.reshape(-1, 3, 64, 48)
    grid = F.affine_grid(theta.repeat_interleave(13, dim=0), u.shape, align_corners=False)
    x = F.grid_sample(u, grid, mode='bilinear', align_corners=False, padding_mode='border').reshape(-1, 13, 3, 64, 48)
    x = x * (0.82 + 0.36 * rand(1, 1, 1, 1)) * (0.89 + 0.22 * rand(1, 3, 1, 1)) + (rand(1, 1, 1, 1) - 0.5) * 0.086 + (0.5 - rand(13, 1, 1, 1)) * 0.05
    ax = torch.arange(b, device=device)
    frozen = rand() < 0.051
    z = x[ax, (rand() * 13).long()]
    x = torch.where(frozen[:, None, None, None, None], z[:, None], x)
    ev[frozen] = 5
    c[frozen] = 5
    ph[frozen] = -100
    on[frozen] = 0
    letter[frozen] = -100
    timing[frozen] = -100
    x = (x + torch.randn_like(x) * 0.012).clamp(0, 1)
    return (x, g, c, ph, ev, on, weight, letter, timing)


def train(name, rows, raw, aux, epochs=32, bs=56):
    path = Z / name
    path.mkdir(exist_ok=True)
    hold = FOLDS[name]
    flag = np.array([r['i'] not in hold for r in rows])
    if (path / 'proof.json').is_file():
        assert sha(path / 'state.pt') == read(path / 'proof.json')['weights']
        return
    torch.manual_seed(921070)
    net = Strike().cuda().to(memory_format=torch.contiguous_format)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.017, fused=True)
    labels = np.array([r['c'] for r in rows])
    counts = np.bincount(labels[flag])
    repeats = np.array([1, 3, 3, 5, 6, 3])[labels]
    expanded = np.repeat(np.arange(len(rows)), repeats * flag)
    chosen = torch.tensor(expanded, dtype=torch.long, device='cuda')
    assert all((rows[z]['i'] not in hold for z in expanded))
    count = Counter((rows[z]['i'] for z in expanded))
    steps = math.ceil(len(chosen) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.002, epochs=epochs, steps_per_epoch=steps, pct_start=0.095)
    w = torch.tensor([1.0, 1.9, 1.9, 2.2, 2.2, 1.35], device='cuda')
    we = torch.tensor([1.0, 2.0, 2.0, 3.0, 3.0, 0.29], device='cuda')
    print('training', name, len(chosen), counts.tolist(), flush=True)
    begin = time.monotonic()
    seen = np.zeros(len(rows), np.int32)
    hist = []
    for epoch in range(epochs):
        net.train()
        sums = torch.zeros(6, device='cuda')
        idx = chosen[torch.randperm(len(chosen), device='cuda')]
        used = idx.cpu().numpy()
        assert np.array_equal(np.bincount(used, minlength=len(rows)), repeats * flag)
        np.add.at(seen, used, 1)
        for sel in idx.split(bs):
            x, z, c, ph, e, on, wt, letter, timing = augmented(raw, aux, sel)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                grade, pos, events, phase, word, speed = net(x, z)
                loss1 = (F.cross_entropy(grade, c, weight=w, label_smoothing=0.005, reduction='none') * wt).mean()
                loss2 = -(F.log_softmax(pos.float(), 1) * on * wt[:, None]).sum() / len(sel)
                loss3 = F.cross_entropy(events.transpose(1, 2), e, weight=we, ignore_index=-100, label_smoothing=0.008)
                loss4 = F.cross_entropy(phase.transpose(1, 2), ph, ignore_index=-100, label_smoothing=0.006)
                loss5 = F.cross_entropy(word, letter, ignore_index=-100, label_smoothing=0.008, reduction='none').sum() / (letter != -100).sum().clamp_min(1)
                loss6 = F.cross_entropy(speed, timing, ignore_index=-100, label_smoothing=0.008, reduction='none').sum() / (timing != -100).sum().clamp_min(1)
                loss = loss1 + 0.52 * loss2 + 0.74 * loss3 + 0.46 * loss4 + 0.46 * loss5 + 0.21 * loss6
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.5)
            opt.step()
            sched.step()
            sums += torch.stack((loss1, loss2, loss3, loss4, loss5, loss6)).detach()
        assert torch.isfinite(sums).all() and torch.isfinite(loss.detach())
        hist.append(dict(epoch=epoch + 1, loss=[round(v, 5) for v in (sums / steps).tolist()], seen=count, presentations=int(len(used)), sec=round(time.monotonic() - begin, 1)))
        write(path / 'progress.json', hist)
        if epoch == 0 or (epoch + 1) % 4 == 0:
            print(name, epoch + 1, hist[-1]['loss'], hist[-1]['sec'], flush=True)
    assert np.array_equal(seen, repeats * flag * epochs)
    torch.save(net.state_dict(), path / 'state.pt')
    net.eval()
    with torch.inference_mode():
        parts = []
        for x, g in zip(raw.split(bs), aux[0].split(bs)):
            pred = net(x.float() / 255.0, g)
            parts.append(tuple((a.softmax(-1).cpu() for a in pred)))
        v = [torch.cat(z).numpy() for z in zip(*parts)]
        np.savez_compressed(path / 'pred.npz', **dict(zip(['grade', 'onset', 'event', 'phase', 'letter', 'timing'], v)))
    select = flag if not hold else ~flag
    ok = select & (labels != 5)
    agree = v[0].max(1) > 0.94
    pred = v[0].argmax(1)
    ii = ok & agree
    cm = np.bincount(labels[ii] * 6 + pred[ii], minlength=36).reshape(6, 6)
    stats = dict(n=int(ok.sum()), strong=int(ii.sum()), wrong=int((pred[ii] != labels[ii]).sum()), matrix=cm.tolist())
    targets = aux[-1].cpu().numpy()
    directed = ok & (targets > 0)
    arrows = v[5].argmax(1)
    stats.update(arrow_total=int(directed.sum()), arrow_right=int((directed & (targets == arrows)).sum()), arrow_matrix=np.bincount(targets[directed] * 3 + arrows[directed], minlength=9).reshape(3, 3).tolist())
    print(name, stats, flush=True)
    proof = dict(hold=hold, epochs=epochs, examples=int(flag.sum()), presentation_count=int(seen.sum()), unique_per_source=Counter((r['i'] for i, r in enumerate(rows) if flag[i])), progress=sha(path / 'progress.json'), code=sha(Path(__file__).resolve().parents[1] / 'architecture.py'), trainer=sha(Path(__file__)), weights=sha(path / 'state.pt'), inputs=sha(Z / 'records.json'), pred=sha(path / 'pred.npz'), classes=counts.tolist(), metric=stats)
    write(path / 'proof.json', proof)
    del net, opt, sched
    torch.cuda.empty_cache()
