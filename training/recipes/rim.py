"""Reference optimization loop for rim. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Rim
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


def augment(ids, mat, lab):
    n = len(ids)
    device = ids.device

    def u(*shape):
        return torch.rand(n, *shape, device=device)
    raw = mat.index_select(0, ids)
    clean = lab.index_select(0, ids)
    t = torch.arange(13, device=device)[None, :]
    q = (t + (u(1) * 5.0).long() - 2).clamp(0, 12)
    freeze = u() < 0.093
    q = torch.where(freeze[:, None], (u(1) * 13).long(), q)
    labels = clean.gather(2, q[:, None, :].expand(-1, 3, -1))
    labels[freeze, 0, :] = 3
    labels[freeze, 1, :] = 3
    x = raw.gather(1, q[:, :, None, None, None].expand(-1, -1, 16, 80, 3)).permute(0, 1, 4, 2, 3).float() / 255.0
    x = torch.where(u(1, 1, 1, 1) > 0.5, x.flip(-1), x)
    zoom = (u(1) - 0.5) * 0.18 + 1.0
    a = torch.zeros_like(zoom)
    theta = torch.cat([zoom, a, (u(1) - 0.5) * 0.217, a, zoom, (u(1) - 0.5) * 0.152], 1).reshape(n, 2, 3)
    raw = x.reshape(-1, 3, 16, 80)
    x = F.grid_sample(raw, F.affine_grid(theta.repeat_interleave(13, 0), raw.shape, align_corners=False), mode='bilinear', align_corners=False, padding_mode='border').reshape(n, 13, 3, 16, 80)
    avg = x.mean(2, keepdim=True)
    x = avg + (x - avg) * (0.49 + 0.88 * u(1, 1, 1, 1))
    x = x * (0.76 + 0.45 * u(1, 1, 1, 1)) * (0.97 + 0.06 * u(1, 3, 1, 1)) + (u(1, 1, 1, 1) - 0.5) * 0.095
    x = x + (u(13, 1, 1, 1) - 0.5) * 0.034
    return ((x + 0.007 * torch.randn_like(x)).clamp(0, 1), labels)


def train(k, rows, mat, lab, epochs=23):
    path = D / 'rim16' / k
    path.mkdir(exist_ok=True, parents=True)
    if (path / 'proof.json').is_file():
        return
    torch.manual_seed(714597)
    hold = FOLDS[k]
    dev = lab.device
    eligible = torch.tensor([r['eligible'] for r in rows], device=dev)
    train = eligible & torch.tensor([r['i'] not in hold for r in rows], device=dev)
    ids = torch.nonzero(train).flatten()
    targets = torch.tensor([r['cls'] for r in rows], device=dev)
    counts = targets[ids].bincount(minlength=3)
    prior = counts[targets[ids]].float().pow(-0.83)
    net = Rim().to(dev)
    for layer0 in [net.patches]:
        layer0.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0026, weight_decay=0.028)
    bs = 72
    steps = math.ceil(1.24 * len(ids) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0028, steps * epochs, pct_start=0.11)
    weights = [torch.tensor(t, device=dev) for t in [[1.0, 1.0, 1.0, 0.21], [0.65, 1.0, 0.69, 0.27], [1.0, 1.0, 1.0, 0.42]]]
    history = []
    seen = torch.zeros(len(rows), device=dev, dtype=torch.long)
    start = time.monotonic()
    print('begin', k, len(ids), counts.tolist(), torch.cuda.mem_get_info()[0] // 2 ** 20, flush=True)
    with (path / 'seen.jsonl').open('w') as f:
        for e in range(epochs):
            idx = torch.cat([ids, ids[torch.multinomial(prior, steps * bs - len(ids), replacement=True)]])
            idx = idx[torch.randperm(len(idx), device=dev)]
            seen += torch.bincount(idx, minlength=len(rows))
            f.write(json.dumps(dict(epoch=e + 1, indices=idx.tolist())) + '\n')
            f.flush()
            acc = torch.zeros(3, device=dev)
            net.train()
            for ix in idx.split(bs):
                x, y = augment(ix, mat, lab)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    logits = net(x)
                    loss = []
                    for n, (z, weight) in enumerate(zip(logits, weights)):
                        target = y[:, n]
                        terms = F.cross_entropy(z.transpose(1, 2), target, ignore_index=-100, label_smoothing=0.009, weight=weight, reduction='none')
                        norm = weight[target.clamp_min(0)] * (target != -100)
                        loss.append(terms.sum() / norm.sum().clamp_min(1))
                    L = loss[0] + 0.45 * loss[1] + 0.57 * loss[2]
                L.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 6.0)
                opt.step()
                sched.step()
                acc += torch.stack(loss).detach()
            assert torch.isfinite(acc).all()
            history.append([round(q, 4) for q in (acc / steps).tolist()])
            if not e or (e + 1) % 4 == 0:
                print(k, e + 1, history[-1], round(time.monotonic() - start, 2), flush=True)
    assert (seen[ids] >= epochs).all() and (seen[~train] == 0).all()
    torch.save(net.state_dict(), path / 'state.pt')
    net.eval()
    with torch.inference_mode():
        out = []
        for x in mat.split(bs):
            x = x.permute(0, 1, 4, 2, 3).float() / 255.0
            out.append([y.softmax(-1).cpu() for y in net(x)])
        pred = [torch.cat(a) for a in zip(*out)]
        np.savez_compressed(path / 'pred.npz', **dict(zip(['event', 'phase', 'hue'], pred)))
        active = (eligible & ~train if hold else eligible).cpu()
        anchor = torch.tensor([r['start'] for r in rows])
        a = pred[0][torch.arange(len(rows)), anchor]
        sc, id_ = a[:, :3].max(1)
        keep = (sc > 0.875) & active
        gold = targets.cpu()
        mat0 = torch.bincount((gold * 3 + id_)[keep], minlength=9).reshape(3, 3)
        stats = dict(total=int(active.sum()), strong=int(keep.sum()), wrong=int(mat0.sum() - mat0.trace()), matrix=mat0.tolist())
        print(k, stats, flush=True)
    write(path / 'proof.json', dict(epochs=epochs, hold=hold, train=len(ids), presentations=int(seen.sum()), counts=counts.tolist(), history=history, examples=sha(D / 'rim16.json'), seen=sha(path / 'seen.jsonl'), state=sha(path / 'state.pt'), validation=stats))
