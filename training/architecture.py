"""NoteScope v1.0.0 auxiliary PyTorch architectures, including inference adapters.

Derived from the training definitions. Kept independent of local filenames,
source video indices, result lookups, and dataset-specific exceptions.
Input layouts are documented in data/network-io.json. For networks trained
on resized crops, instantiate via build() to consume inference-size inputs.
SPDX-License-Identifier: AGPL-3.0-only
"""
import torch
from torch import nn
from torch.nn import functional as F



def layer(a, b, k=3, s=1, d=0):
    return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Residual(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.ops = nn.Sequential(layer(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.silu(x + self.ops(x))


class Sequence(nn.Module):

    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 40, 3, 2), Residual(40), layer(40, 64, 3, 2), Residual(64), nn.AvgPool2d(2, 2), nn.Flatten(), nn.Linear(256, 96), nn.LayerNorm(96), nn.SiLU())
        self.letter = nn.Linear(96, 6)
        self.align = nn.Conv1d(64, 2, 1)
        self.join = nn.Sequential(nn.Conv1d(100, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.095), nn.Conv1d(96, 64, 3, 1, 1, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.result = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64 * 13, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15), nn.Linear(96, 6))

    def forward(self, clips, distances):
        frames = clips.reshape(-1, 3, 56, 72)
        features = self.vision(frames * 2.0 - 1.0).reshape(-1, 13, 96)
        letters = self.letter(features)
        merged = self.join(torch.cat((features, distances), dim=2).transpose(1, 2))
        vote = self.result(merged)
        track = self.align(merged).transpose(1, 2)
        return (vote, letters, track)


class Strips(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 32, 3, 2), Residual(32), layer(32, 48, 3, 2), Residual(48), nn.AvgPool2d((3, 2), (3, 2)), nn.Flatten(), nn.Linear(48 * 3, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.18), nn.Linear(64, 4))

    def forward(self, strip):
        return self.body(strip * 2.0 - 1.0)


class Illumination(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 40, 3, 2), Residual(40), layer(40, 56, 3, 2), Residual(56), nn.AvgPool2d(2, 2), nn.Flatten(), nn.Linear(336, 96), nn.LayerNorm(96), nn.SiLU())
        self.color = nn.Linear(96, 4)
        self.direction = nn.Linear(96, 3)
        self.seq = nn.Sequential(nn.Conv1d(100, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.085), nn.Conv1d(96, 64, 3, 1, 1, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.gate = nn.Conv1d(64, 2, 1)
        self.classify = nn.Sequential(nn.Flatten(), nn.Dropout(0.23), nn.Linear(832, 112), nn.LayerNorm(112), nn.SiLU(), nn.Dropout(0.12), nn.Linear(112, 6))

    def forward(self, x, geo):
        v = self.body(x.reshape(-1, 3, 96, 64) * 2.0 - 1.0).reshape(-1, 13, 96)
        p = self.seq(torch.cat([v, geo], 2).transpose(1, 2))
        return (self.classify(p), self.color(v), self.direction(v), self.gate(p).transpose(1, 2))


class Arrows(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(3, 16, 3, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 40, 3, 2), Residual(40), layer(40, 56, 3, 2), Residual(56), nn.AvgPool2d(2, 2), nn.Flatten(), nn.Dropout(0.18), nn.Linear(224, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, x):
        return self.body(x * 2.0 - 1.0)


class Glyph(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 40, 3, 2), Residual(40), layer(40, 56, 3, 2), Residual(56), nn.AvgPool2d((2, 2), 2), nn.Flatten(), nn.Dropout(0.18), nn.Linear(56 * 2 * 3, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 6))

    def forward(self, x):
        return self.body(x * 2.0 - 1.0)


class Impact(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 40, 3, 2), Residual(40), layer(40, 64, 3, 2), nn.AdaptiveAvgPool2d((3, 2)), nn.Flatten(), nn.Linear(384, 96), nn.LayerNorm(96), nn.SiLU())
        self.local = nn.Sequential(nn.Conv1d(101, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.08))
        self.head = nn.Sequential(nn.Conv1d(96, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.12), nn.Conv1d(96, 64, 3, 1, 1, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.cue = nn.Conv1d(96, 4, 1)
        self.stamp = nn.Conv1d(64, 1, 1)
        self.kind = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(832, 112), nn.LayerNorm(112), nn.SiLU(), nn.Dropout(0.11), nn.Linear(112, 6))
        self.dir = nn.Sequential(nn.Flatten(), nn.Linear(832, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, x, geo):
        z = self.body(x.reshape(-1, 3, 96, 64) * 2.0 - 1.0).reshape(-1, 13, 96)
        s = self.local(torch.cat((z, geo), 2).transpose(1, 2))
        f = self.head(s)
        return (self.kind(f), self.stamp(f).squeeze(1), self.cue(s).transpose(1, 2), self.dir(f))


class Finish(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 40, 3, 2), Residual(40), layer(40, 56, 3, 2), nn.AvgPool2d((1, 2)), nn.Flatten(), nn.Dropout(0.1), nn.Linear(56 * 3 * 3, 96), nn.LayerNorm(96), nn.SiLU())
        self.rgb = nn.Linear(96, 4)
        self.time = nn.Sequential(nn.Conv1d(96, 96, 5, 1, 2, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.12), nn.Conv1d(96, 80, 5, 1, 2, bias=False), nn.BatchNorm1d(80), nn.SiLU(), nn.Dropout(0.09), nn.Conv1d(80, 64, 3, 1, 1, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.zone = nn.Conv1d(64, 4, 1)
        self.impact = nn.Conv1d(64, 5, 1)

    def forward(self, seq):
        z = self.body(seq.reshape(-1, 3, 48, 108) * 2.0 - 1.0).reshape(-1, 39, 96)
        v = self.time(z.transpose(1, 2))
        return (self.impact(v).transpose(1, 2), self.zone(v).transpose(1, 2), self.rgb(z))


class Motion(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(6, 16, 5, 2), layer(16, 32, 3, 2), Residual(32), layer(32, 48, 3, 2), Residual(48), layer(48, 64, 3, 2), nn.AvgPool2d((2, 2)), nn.Flatten(), nn.Dropout(0.07), nn.Linear(64 * 3 * 2, 104), nn.LayerNorm(104), nn.SiLU())
        self.cue = nn.Linear(104, 7)
        self.window = nn.Sequential(nn.Conv1d(109, 112, 3, 1, 1, bias=False), nn.BatchNorm1d(112), nn.SiLU(), nn.Dropout(0.1), nn.Conv1d(112, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.115), nn.Conv1d(96, 88, 3, 1, 1, bias=False), nn.BatchNorm1d(88), nn.SiLU())
        self.zone = nn.Conv1d(88, 4, 1)
        self.head = nn.Conv1d(88, 7, 1)
        self.dr = nn.Sequential(nn.Flatten(), nn.Linear(88 * 13, 48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 3))
        self.flat = nn.Sequential(nn.Flatten(), nn.Linear(88 * 13, 88), nn.LayerNorm(88), nn.SiLU(), nn.Dropout(0.12), nn.Linear(88, 7))

    def forward(self, x, geo):
        z = torch.cat((x * 2 - 1, (x - torch.cat((x[:, :1], x[:, :-1]), 1)) * 3), dim=2)
        z = self.body(z.reshape(-1, 6, 104, 80)).reshape(-1, 13, 104)
        u = self.window(torch.cat((z, geo), 2).transpose(1, 2))
        return (self.flat(u), self.head(u).transpose(1, 2), self.zone(u).transpose(1, 2), self.dr(u), self.cue(z))


class Bloom(nn.Module):

    def __init__(self):
        super().__init__()
        self.tower = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 32, 3, 2), Residual(32), layer(32, 48, 3, 2), nn.AvgPool2d(2, 2), nn.Flatten(), nn.Dropout(0.1), nn.Linear(192, 64), nn.LayerNorm(64), nn.SiLU())
        self.stills = nn.Linear(128, 5)
        self.head = nn.Sequential(nn.Conv1d(128, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.15), nn.Conv1d(96, 80, 5, 1, 2, bias=False), nn.BatchNorm1d(80), nn.SiLU(), nn.Dropout(0.11))
        self.phase = nn.Conv1d(80, 4, 1)
        self.event = nn.Conv1d(80, 4, 1)

    def forward(self, x):
        f = self.tower(x.reshape(-1, 3, 64, 80) * 2 - 1).reshape(-1, 13, 128)
        h = self.head(f.transpose(1, 2))
        return (self.event(h).transpose(1, 2), self.phase(h).transpose(1, 2), self.stills(f))


class Channel(nn.Module):

    def __init__(self, height):
        super().__init__()
        self.net = nn.Sequential(layer(3, 16, 5, 2), layer(16, 24, 3, 2), Residual(24), layer(24, 32, 3, 2), Residual(32), layer(32, 48, 3, 2), Residual(48), nn.Flatten(), nn.Linear(height * 5 * 48, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(0.08))

    def forward(self, x):
        return self.net(x).reshape(-1, 13, 80)


class Contact(nn.Module):

    def __init__(self):
        super().__init__()
        self.face = Channel(4)
        self.edge = Channel(3)
        self.word = nn.Linear(80, 6)
        self.glow = nn.Linear(80, 5)
        self.change = nn.Sequential(nn.Conv1d(320, 128, 3, 1, 1, bias=False), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.12), nn.Conv1d(128, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.1))
        self.new = nn.Conv1d(96, 6, 1)
        self.zone = nn.Conv1d(96, 4, 1)
        self.arrow = nn.Conv1d(96, 3, 1)

    def forward(self, x):
        pixels = x.reshape(-1, 3, 104, 80) * 2 - 1
        a = self.face(pixels[:, :, :64])
        b = self.edge(pixels[:, :, 64:])
        c = torch.cat([a, b], dim=2)
        shift = c - torch.cat([c[:, :1], c[:, :-1]], dim=1)
        v = self.change(torch.cat([c, shift], dim=2).transpose(1, 2))
        return (self.new(v).transpose(1, 2), self.zone(v).transpose(1, 2), self.word(a), self.glow(b), self.arrow(v).transpose(1, 2))


class Rim(nn.Module):
    """Local lamp colour and the time a new light appears. No screen pixels."""

    def __init__(self):
        super().__init__()
        self.patches = nn.Sequential(layer(9, 20, 3, 2), layer(20, 24, 3, 2), Residual(24), layer(24, 36, 3, 2), Residual(36), nn.Flatten(), nn.Linear(36 * 2 * 10, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(0.1))
        self.immediate = nn.Linear(80, 4)
        self.sequence = nn.Sequential(nn.Conv1d(160, 96, 3, 1, 1, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Dropout(0.1), nn.Conv1d(96, 72, 3, 1, 1, bias=False), nn.BatchNorm1d(72), nn.SiLU())
        self.arrival = nn.Conv1d(72, 4, 1)
        self.phase = nn.Conv1d(72, 4, 1)

    def forward(self, x):
        d = x - torch.cat([x[:, :1], x[:, :-1]], dim=1)
        a = x - x.mean(dim=2, keepdims=True)
        patch = torch.cat([x * 2 - 1, (a * 12).clamp(-2, 2), (d * 4).clamp(-2, 2)], dim=2)
        tone = self.patches(patch.reshape(-1, 9, 16, 80)).reshape(-1, 13, 80)
        shift = tone - torch.cat((tone[:, :1], tone[:, :-1]), dim=1)
        features = self.sequence(torch.cat((tone, shift), dim=2).transpose(1, 2))
        return (self.arrival(features).transpose(1, 2), self.phase(features).transpose(1, 2), self.immediate(tone))


class Strike(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(9, 24, 5, 2), layer(24, 32, 3, 2), Residual(32), layer(32, 56, 3, 2), Residual(56), layer(56, 80, 3, 2), nn.Flatten(), nn.Linear(80 * 4 * 3, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(0.09))

        def stack(a, b, k):
            return nn.Sequential(nn.Conv1d(a, b, k, 1, k // 2, bias=False), nn.BatchNorm1d(b), nn.SiLU(), nn.Dropout(0.09))
        self.local = stack(144, 128, 3)
        self.event = nn.Conv1d(128, 6, 1)
        self.context = nn.Sequential(stack(133, 128, 5), stack(128, 128, 3))
        self.stage = nn.Conv1d(128, 4, 1)
        self.trigger = nn.Conv1d(128, 1, 1)
        self.flare = nn.Sequential(nn.Linear(384, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.13))
        self.mark = nn.Linear(160, 6)
        self.printed = nn.Linear(160, 5)
        self.speed = nn.Linear(160, 3)

    def forward(self, x, meta):
        delta = x - torch.cat((x[:, :1], x[:, :-1]), dim=1)
        hue = x - x.mean(2, keepdim=True)
        planes = torch.cat((x * 2 - 1, delta * 2.0, hue * 3.0), dim=2).reshape(-1, 9, 64, 48)
        z = self.body(planes).reshape(-1, 13, 144)
        h = self.local(z.transpose(1, 2))
        e = self.event(h).transpose(1, 2)
        y = self.context(torch.cat((h, meta.transpose(1, 2)), dim=1))
        p = self.trigger(y).squeeze(1)
        vote = p.softmax(1).unsqueeze(1)
        lag = torch.cat((vote[:, :, :1] * 0, vote[:, :, :-1]), 2)
        lag2 = torch.cat((vote[:, :, :2] * 0, vote[:, :, :-2]), 2)
        feature = self.flare(torch.cat((y.mean(2), (vote * y).sum(2), ((lag + lag2) * h).sum(2) * 0.5), dim=1))
        return (self.mark(feature), p, e, self.stage(y).transpose(1, 2), self.printed(feature), self.speed(feature))


class Ribbon(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(layer(9, 24, 5, 2), layer(24, 40, 3, 2), Residual(40), layer(40, 56, 3, 2), Residual(56), layer(56, 80, 3, 2), nn.Flatten(), nn.Linear(80 * 2 * 5, 120), nn.LayerNorm(120), nn.SiLU(), nn.Dropout(0.115))

        def block(k, m, n):
            return nn.Sequential(nn.Conv1d(m, n, k, padding=k // 2, bias=False), nn.BatchNorm1d(n), nn.SiLU(), nn.Dropout(0.095))
        self.read = nn.Linear(120, 4)
        self.change = nn.Sequential(block(3, 120, 144), block(5, 144, 128))
        self.event = nn.Conv1d(128, 5, 1)
        self.chain = nn.Sequential(block(5, 128, 128), block(7, 128, 96))
        self.phase = nn.Conv1d(96, 4, 1)
        self.location = nn.Conv1d(96, 1, 1)
        self.category = nn.Sequential(nn.Linear(96 * 2 + 128, 112), nn.LayerNorm(112), nn.SiLU(), nn.Dropout(0.15), nn.Linear(112, 5))

    def forward(self, x):
        diff = x - torch.cat([x[:, :1], x[:, :-1]], dim=1)
        hue = x - x.mean(2, keepdim=True)
        x = torch.cat([x * 2.0 - 1.0, diff * 1.8, hue * 3.0], dim=2)
        h = self.body(x.reshape(-1, 9, 32, 72)).reshape(-1, 39, 120)
        z = self.change(h.transpose(1, 2))
        b = self.chain(z)
        pos = self.location(b)
        weight = pos.softmax(-1)
        out = self.category(torch.cat([(weight * z).sum(-1), (weight * b).sum(-1), b.amax(-1)], dim=1))
        return (out, pos[:, 0], self.event(z).transpose(1, 2), self.phase(b).transpose(1, 2), self.read(h))


class ImpactAdapter(nn.Module):

    def __init__(self, m):
        super().__init__()
        self.model = m

    def forward(self, x, geo):
        f = (x.reshape(-1, 3, 104, 80) * 255.0).round()
        a = (torch.arange(96, device=x.device) * 2 + 1) * 13 - 12
        b = (torch.arange(64, device=x.device) * 2 + 1) * 5 - 4
        wy = (a % 24).float().view(1, 1, 96, 1)
        wx = (b % 8).float().view(1, 1, 1, 64)
        y = f.index_select(2, a // 24) * (24.0 - wy) + f.index_select(2, a // 24 + 1) * wy
        z = (y.index_select(3, b // 8) * (8.0 - wx) + y.index_select(3, b // 8 + 1) * wx) / (8.0 * 24.0)
        return self.model((z.round() / 255.0).reshape(-1, 13, 3, 96, 64), geo)


class StrikeAdapter(nn.Module):

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, geo):
        z = F.interpolate(x.reshape(-1, 3, 104, 80) * 255.0, size=(64, 48), mode='bilinear', align_corners=False)
        return self.net((z / 255.0).reshape(-1, 13, 3, 64, 48), geo)


class RibbonAdapter(nn.Module):

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        z = F.interpolate(x.reshape(-1, 3, 48, 108) * 255.0, size=(32, 72), mode='bilinear', align_corners=False)
        return self.net((z / 255.0).reshape(-1, 39, 3, 32, 72))


FACTORIES = {
    'sequence': Sequence,
    'strip': Strips,
    'feedback': Illumination,
    'timing': Arrows,
    'glyph': Glyph,
    'impact': Impact,
    'arrival': Finish,
    'motion': Motion,
    'bloom': Bloom,
    'contact': Contact,
    'rim': Rim,
    'strike': Strike,
    'ribbon': Ribbon,
}


def build(kind, with_adapter=True):
    """Build a head. Adapter-free modules load the numerical training parameters."""
    model = FACTORIES[kind]()
    if not with_adapter:
        return model
    return adapt(model, kind)


def adapt(model, kind):
    if kind == 'impact':
        # The training activation map here is 6x4. Its 3x2 adaptive pool
        # is equivalent to a fixed 2x2 pool for this export input.
        model.body[6] = nn.AvgPool2d(2, 2)
        return ImpactAdapter(model)
    if kind == 'strike':
        return StrikeAdapter(model)
    if kind == 'ribbon':
        return RibbonAdapter(model)
    return model
