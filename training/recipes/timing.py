"""Reference optimization loop for timing. See training/README.md before use.
Dataset adapters mapped local labels to tensors before these functions ran.
No data, source list, training run, or deployment is selected on import.
SPDX-License-Identifier: AGPL-3.0-only
"""
from . import read, write, sha
from architecture import Arrows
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


def learn(hold, name, epochs=32):
    root = D / name
    root.mkdir(exist_ok=True)
    assert not (root / 'results.json').exists()
    torch.manual_seed(30493)
    rows = read(D / 'rows.json')
    x = torch.tensor(np.load(D / 'raw.npy', allow_pickle=False), device='cuda').permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor([r['grade'] for r in rows], device='cuda')
    g = np.array([r['i'] for r in rows])
    trainid = np.flatnonzero(~np.isin(g, hold))
    val = np.flatnonzero(np.isin(g, hold)) if hold else np.arange(len(x))
    net = Arrows().cuda()
    rng = np.random.default_rng(39103)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.003)
    b = 64
    use = np.repeat(trainid, [1 + (rows[j]['grade'] != 0) for j in trainid])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0024, total_steps=epochs * math.ceil(len(use) / b), pct_start=0.12)
    progress = []
    start = time.time()
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(use)
        right = 0
        for k in range(0, len(order), b):
            ids = torch.as_tensor(order[k:k + b], device='cuda')
            z = x[ids]
            n = len(ids)

            def rand(*shape):
                return torch.rand(n, *shape, device='cuda')
            a = (rand() - 0.5) * 0.2
            f = 0.88 + rand() * 0.26
            c = a.cos() * f
            s = a.sin() * f
            m = torch.stack([c, -s + (rand() - 0.5) * 0.06, (rand() - 0.5) * 0.2, s, c + (rand() - 0.5) * 0.07, (rand() - 0.5) * 0.21], 1).reshape(n, 2, 3)
            z = F.grid_sample(z, F.affine_grid(m, z.shape, align_corners=False), padding_mode='border', align_corners=False)
            z = z * (0.9 + 0.2 * rand(3, 1, 1)) * (0.77 + 0.42 * rand(1, 1, 1))
            z = z + 0.14 * rand(1, 1, 1) ** 2 * (1.0 - z) + 0.012 * torch.randn_like(z)
            opt.zero_grad(set_to_none=True)
            logits = net(z.clamp(0.0, 1.0))
            loss = F.cross_entropy(logits, y[ids], label_smoothing=0.015)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            sch.step()
            right += int((logits.argmax(1) == y[ids]).sum())
        net.eval()
        with torch.inference_mode():
            prob = torch.cat([net(x[k:k + 64]).softmax(1) for k in range(0, len(x), 64)]).cpu().numpy()
        truth = y.cpu().numpy()
        selected = val[prob[val].max(1) > 0.92]
        wrong = selected[prob[selected].argmax(1) != truth[selected]]
        rec = dict(epoch=epoch + 1, trained=len(order), right=right, sources=dict(Counter(map(int, g[order]))), accepted=len(selected), errors=list(map(int, wrong)), seconds=round(time.time() - start, 2))
        assert sum(rec['sources'].values()) == len(order)
        progress.append(rec)
        if epoch + 1 == epochs or (epoch + 1) % 8 == 0:
            print(name, epoch + 1, len(val), len(selected), len(wrong), rec['seconds'], flush=True)
    write(root / 'progress.json', progress)
    torch.save(net.state_dict(), root / 'checkpoint.pt')
    np.save(root / 'votes.npy', prob)
    write(root / 'results.json', dict(hold=hold, training=len(trainid), validation=len(val), sources=dict(Counter(map(int, g[trainid]))), epochs=epochs, checkpoint=sha(root / 'checkpoint.pt'), data=sha(D / 'raw.npy'), last=progress[-1]))
