# SPDX-License-Identifier: AGPL-3.0-only
"""PyTorch definitions for the frozen NoteScope R6.1 auxiliary networks.
These definitions contain no trained examples or links to the original corpus.
The center display network uses convolution weights with BatchNorm folded in.
"""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

L, H, W = 18, 40, 64
K = 49
PARAMS = Path(__file__).resolve().parent / "parameters"


def conv3(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class CounterOCR(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv3(1, 24),
            conv3(24, 32),
            conv3(32, 48, 2),
            conv3(48, 48),
            conv3(48, 64, 2),
            conv3(64, 64),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.12),
            nn.Linear(256, 11),
        )

    def forward(self, x):
        return self.body(x)


class DisplayOCR(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv3(1, 20),
            conv3(20, 32, 2),
            conv3(32, 40),
            conv3(40, 48, 2),
            conv3(48, 56),
            conv3(56, 72, 2),
            conv3(72, 80),
            nn.AvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Dropout(0.11),
            nn.Linear(160, 11),
        )

    def forward(self, x):
        return self.body(x)


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.link = nn.Sequential(
            nn.Linear(K, 28), nn.SiLU(), nn.Dropout(0.1), nn.Linear(28, 16), nn.SiLU()
        )
        self.pred = nn.Sequential(nn.Linear(32, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, bank):
        visible = bank[:, :, 0:1]
        per = self.link(bank) * visible
        ctx = per.max(1, keepdim=True)[0].expand_as(per)
        return self.pred(torch.cat([per, ctx], 2)).squeeze(2) - 18.0 * (1 - visible.squeeze(2))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(
            conv3(4, 16),
            conv3(16, 24, 2),
            conv3(24, 24),
            conv3(24, 32, 2),
            conv3(32, 48),
            nn.AvgPool2d(2, 2),
            nn.Flatten(),
            nn.Dropout(0.19),
            nn.Linear(48 * 2 * 4, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        z = x.permute(0, 3, 1, 2)
        gray = z.mean(1, keepdim=True)
        a = gray - F.avg_pool2d(gray, 5, 1, 2, count_include_pad=False)
        return self.c(torch.cat([(z - 0.5) * 2, a * 3.25], 1))


def block(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Res(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            block(n, n), nn.Conv2d(n, n, 3, 1, 1, bias=False), nn.BatchNorm2d(n)
        )

    def forward(self, x):
        return F.silu(self.net(x) + x)


class GlyphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            block(3, 16, 5, 2),
            block(16, 24, 3, 2),
            Res(24),
            block(24, 48, 3, 2),
            Res(48),
            block(48, 64, 3, 2),
            nn.Flatten(),
            nn.Linear(64 * 3 * 4, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.read = nn.Linear(96, 6)
        self.temporal = nn.Sequential(
            nn.Conv1d(96 + 9, 96, 3, padding=1, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Conv1d(96, 80, 3, padding=1, bias=False),
            nn.BatchNorm1d(80),
            nn.SiLU(),
        )
        self.match = nn.Sequential(nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 1))
        self.vote = nn.Sequential(
            nn.Dropout(0.13),
            nn.Linear(176, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 6),
        )

    def forward(self, seq, ctx):
        x = seq.reshape(-1, H, W, 3).permute(0, 3, 1, 2)
        z = self.cnn((x - 0.5) * 2.0).reshape(-1, L, 96)
        glyph = self.read(z)
        h = self.temporal(torch.cat([z, ctx], 2).transpose(1, 2)).transpose(1, 2)
        raw = self.match(h).squeeze(2) - 14 * (1 - ctx[:, :, 1])
        w = raw.float().softmax(1).unsqueeze(2)
        vote = self.vote((torch.cat([h, z], 2) * w).sum(1))
        return (vote, glyph, raw)


class Letters(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            block(5, 16, 3, 2),
            block(16, 24),
            block(24, 32, 3, 2),
            Res(32),
            block(32, 48, 3, 2),
            Res(48),
            nn.AvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(48 * 2 * 4, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(112, 6),
        )

    def forward(self, x):
        z = x.permute(0, 3, 1, 2)
        v = z.mean(1, keepdim=True)
        act = (v - F.avg_pool2d(v, 5, 1, 2, count_include_pad=False)) * 3.0
        sat = z.max(1, keepdim=True)[0] - z.min(1, keepdim=True)[0]
        return self.cnn(torch.cat([2 * (z - 0.5), act, sat], 1))


class Style(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(4, 16, 5, 2),
            block(16, 24, 3, 2),
            Res(24),
            block(24, 32),
            block(32, 48, 3, 2),
            Res(48),
            nn.AvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(48 * 2 * 4, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.22),
            nn.Linear(96, 5),
        )

    def forward(self, x):
        a = x.permute(0, 3, 1, 2)
        v = a.mean(1, keepdim=True)
        z = a.max(1, keepdim=True)[0] - a.min(1, keepdim=True)[0]

        def edge(x):
            return (x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)) * 3

        return self.net(torch.cat((edge(v), z, edge(z), v - 0.5), 1))


class Track(nn.Module):
    def __init__(self, k, wide=48):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(k, wide),
            nn.SiLU(),
            nn.Dropout(0.145),
            nn.Linear(wide, 28),
            nn.SiLU(),
            nn.Dropout(0.1),
        )
        self.out = nn.Sequential(nn.Linear(84, 28), nn.SiLU(), nn.Linear(28, 1))

    def forward(self, x):
        present = x[:, :, :1]
        h = self.input(x) * present
        a = h.sum(1, keepdim=True) - h
        b = h.max(1, keepdim=True)[0].expand_as(h)
        return self.out(torch.cat([h, a, b], 2)).squeeze(2) - 18.0 * (1 - present.squeeze(2))


class Ensemble(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.members = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x) for n in self.members]).mean(0)


class Trace(nn.Module):
    def __init__(self, width, w):
        super().__init__()
        self.wave = nn.Sequential(
            nn.Conv1d(20, 24, 3, padding=1),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 24, 3, stride=2, padding=1),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(120, 28),
            nn.LayerNorm(28),
            nn.SiLU(),
        )
        self.base = nn.Sequential(
            nn.Linear(width, w), nn.LayerNorm(w), nn.SiLU(), nn.Dropout(0.16)
        )
        self.merge = nn.Sequential(
            nn.Linear(w + 28, 40), nn.LayerNorm(40), nn.SiLU(), nn.Dropout(0.13)
        )
        self.read = nn.Sequential(nn.Linear(120, 36), nn.SiLU(), nn.Linear(36, 1))

    def forward(self, x, trace):
        active = x[:, :, :1]
        z = self.wave(trace.reshape(-1, 20, 20).transpose(1, 2)).reshape(-1, 5, 28)
        h = self.merge(torch.cat([self.base(x), z], 2)) * active
        y = torch.cat(
            (h, h.sum(1, keepdim=True) - h, h.max(1, keepdim=True).values.expand_as(h)), 2
        )
        return self.read(y).squeeze(-1) - 19.0 * (1.0 - active.squeeze(-1))


class Merge(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x, trace):
        return torch.stack([n(x, trace) for n in self.nets]).mean(0)


def folded(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=True), nn.Identity(), nn.SiLU())


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.glyph = nn.Sequential(
            folded(4, 16),
            folded(16, 24, 2),
            folded(24, 24),
            folded(24, 48, 2),
            folded(48, 48),
            folded(48, 64, 2),
            nn.AvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(64 * 3 * 2, 64),
            nn.SiLU(),
            nn.Linear(64, 12),
        )
        self.sign = nn.Sequential(
            folded(4, 16, 2),
            folded(16, 24, 2),
            folded(24, 32, 2),
            folded(32, 32),
            nn.AvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Dropout(0.16),
            nn.Linear(32 * 3 * 8, 72),
            nn.SiLU(),
            nn.Linear(72, 4),
        )

    def forward(self, display):
        s = display.permute(0, 3, 1, 2)
        y = s.mean(1, keepdim=True)
        feat = torch.cat(
            [(s - 0.4) * 2, (y - F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)) * 4], 1
        )
        rows = torch.stack([feat[:, :, :, j - 16 : j + 16] for j in range(28, 101, 12)], dim=1)
        pred = self.glyph(rows.reshape(-1, 4, 48, 32))
        return (pred.reshape(-1, 7, 12), self.sign(feat))


def build(name):
    """Construct one network. Call load() instead to use the released weights."""
    nets = {
        "r5_counter": CounterOCR,
        "num1": CounterOCR,
        "r5_display": DisplayOCR,
        "r5_inner": Rank,
        "r5_link": Rank,
        "visual2": GlyphNet,
        "visual3": GlyphNet,
        "small2": Tiny,
        "star1": Read,
        "letter1": Letters,
        "style1": Style,
    }
    if name in nets:
        return nets[name]()
    widths = {"track1": 98, "track2": 121, "track3": 143}
    if name in widths:
        return Ensemble([Track(widths[name], w) for w in (48, 64, 40, 56)])
    if name == "track4":
        return Merge([Trace(261, w) for w in (56, 72, 48, 64)])
    raise ValueError("Unknown network")


def load(name, parameters=PARAMS):
    """Load only named numerical arrays. Pickle and implicit type conversion are disabled."""
    net = build(name)
    expected = net.state_dict()
    weights = {}
    with np.load(Path(parameters) / (name + ".npz"), allow_pickle=False) as data:
        if sorted(data.files) != sorted(expected):
            raise ValueError("Unexpected parameter names")
        for key, ref in expected.items():
            a = data[key]
            if (
                a.dtype != ref.numpy().dtype
                or a.shape != ref.numpy().shape
                or not np.isfinite(a).all()
            ):
                raise ValueError(f"Invalid tensor {key}")
            weights[key] = torch.from_numpy(a)
    net.load_state_dict(weights, strict=True)
    return net.eval()
