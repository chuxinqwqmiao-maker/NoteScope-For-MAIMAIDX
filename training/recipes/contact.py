"""Reference optimization loop for contact. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Contact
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

    def u(*d):
        return torch.rand(n, *d, device=device)
    raw = mat.index_select(0, ids)
    clean = lab.index_select(0, ids)
    t = torch.arange(13, device=device)[None, :]
    q = (t + (u(1) * 5.0).long() - 2).clamp(0, 12)
    freeze = u() < 0.073
    reverse = u() < 0.053
    q = torch.where(reverse[:, None], 12 - q, q)
    q = torch.where(freeze[:, None], (u(1) * 13).long(), q)
    labels = clean.gather(2, q[:, None, :].expand(-1, 5, -1))
    no = freeze | reverse
    labels[no, 0, :] = 5
    labels[no, 1, :] = 3
    labels[no, 4, :] = -100
    x = raw.gather(1, q[:, :, None, None, None].expand(-1, -1, 104, 80, 3)).permute(0, 1, 4, 2, 3).float() / 255.0
    rot = (u(1) - 0.5) * 0.068
    zoom = (u(1) - 0.5) * 0.119 + 1.0
    theta = torch.cat([zoom, -rot, (u(1) - 0.5) * 0.109, rot, zoom, (u(1) - 0.5) * 0.061], 1).reshape(n, 2, 3)
    raw = x.reshape(-1, 3, 104, 80)
    x = F.grid_sample(raw, F.affine_grid(theta.repeat_interleave(13, 0), raw.shape, align_corners=False), mode='bilinear', align_corners=False, padding_mode='border').reshape(n, 13, 3, 104, 80)
    x = x * (0.79 + 0.43 * u(1, 1, 1, 1)) * (0.9 + 0.2 * u(1, 3, 1, 1)) + (u(1, 1, 1, 1) - 0.5) * 0.124
    x = x + (u(13, 1, 1, 1) - 0.5) * 0.049
    return ((x + 0.012 * torch.randn_like(x)).clamp(0, 1), labels)


def train(k, rows, mat, lab, epochs=24):
    path = D / 'contacts15' / k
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
    counts = targets[ids].bincount(minlength=5)
    prior = counts[targets[ids]].float().pow(-0.83)
    net = Contact().to(dev)
    for layer0 in [net.face, net.edge]:
        layer0.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0026, weight_decay=0.028)
    bs = 24
    steps = math.ceil(1.24 * len(ids) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0028, steps * epochs, pct_start=0.11)
    weights = [torch.tensor(t, device=dev) for t in [[1.0, 1.0, 1.0, 1.0, 1.0, 0.17], [0.65, 1.0, 0.69, 0.26], [1.0, 1.0, 1.0, 1.0, 1.0, 0.27], [0.94, 1.0, 1.0, 1.0, 0.39], [0.49, 1.0, 1.0]]]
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
            acc = torch.zeros(5, device=dev)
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
                    L = loss[0] + 0.5 * loss[1] + 0.36 * loss[2] + 0.32 * loss[3] + 0.24 * loss[4]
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
        np.savez_compressed(path / 'pred.npz', **dict(zip(['event', 'phase', 'word', 'hue', 'timing'], pred)))
        active = (eligible & ~train if hold else eligible).cpu()
        anchor = torch.tensor([r['start'] for r in rows])
        a = pred[0][torch.arange(len(rows)), anchor]
        sc, id_ = a[:, :5].max(1)
        keep = (sc > 0.875) & active
        gold = targets.cpu()
        mat0 = torch.bincount((gold * 5 + id_)[keep], minlength=25).reshape(5, 5)
        stats = dict(total=int(active.sum()), strong=int(keep.sum()), wrong=int(mat0.sum() - mat0.trace()), matrix=mat0.tolist())
        print(k, stats, flush=True)
    write(path / 'proof.json', dict(epochs=epochs, hold=hold, train=len(ids), presentations=int(seen.sum()), counts=counts.tolist(), history=history, examples=sha(D / 'contacts15.json'), seen=sha(path / 'seen.jsonl'), state=sha(path / 'state.pt'), validation=stats))
