# SPDX-License-Identifier: AGPL-3.0-only
"""Optional supervised adaptation of one R6.1 network on your own verified arrays.
Inputs are local numerical NPZ files, grouped by recording before splitting.
No automatic mining, activation, overwriting, video decoder, or training service.
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from architecture import load
from r61 import SPECS, NAMES, check_values, verified

GRADE_BANKS = {"r5_inner", "r5_link", "track1", "track2", "track3", "track4"}
WORDS = {"visual2", "visual3"}


def read_arrays(path, name):
    spec = SPECS[name]
    required = set(spec["inputs"]) | {"group", "label"}
    if name in WORDS:
        required.update(("visible", "blank"))
    if name == "star1":
        required.add("characters")
    with np.load(path, allow_pickle=False) as file:
        if sorted(file.files) != sorted(required):
            raise ValueError(f"Expected {sorted(required)}")
        data = {k: file[k] for k in required}
    count = check_values(spec["inputs"], {k: data[k] for k in spec["inputs"]})
    for key in ("group", "label"):
        if data[key].dtype != np.int64 or data[key].shape != (count,):
            raise ValueError(f"Need int64 [{count}] for {key}")
    y = data["label"]
    classes = 6 if name in WORDS else 4 if name == "star1" else spec["outputs"]["logits"][0]
    if count < 2 or y.min() < 0 or y.max() >= classes:
        raise ValueError("Need at least two labelled examples and valid class indices")
    if name in GRADE_BANKS:
        valid = data["profile" if name == "track4" else "signals"][:, :, 0]
        if not np.isin(valid, [0, 1]).all() or not valid[np.arange(count), y].all():
            raise ValueError("Training targets must be active; omit unobservable targets")
    if name in WORDS:
        v, b = data["visible"], data["blank"]
        for arr in (v, b):
            if arr.shape != (count, 18) or arr.dtype != np.bool_:
                raise ValueError("Use Boolean [N,18] visibility masks")
        if (v & b).any() or ((v | b) & (data["context"][:, :, 1] < 0.5)).any():
            raise ValueError("Use distinct frames and nonoverlapping masks")
        if (v[y < 5].sum(1) < 2).any() or v[y == 5].any():
            raise ValueError(
                "Require two readable samples per grade. Blank clips cannot contain visible text."
            )
    if name == "star1":
        z = data["characters"]
        if (
            z.dtype != np.int64
            or z.shape != (count, 7)
            or not np.isin(z, [-100, *range(12)]).all()
            or (z[y == 0] != -100).any()
            or ((z[y > 0] == -100).all(axis=1)).any()
        ):
            raise ValueError("Invalid star numeral targets")
    return data


def sample(data, indices):
    return {k: torch.from_numpy(x[indices]) for k, x in data.items() if k != "group"}


def projected_loss(name, net, batch, warm=False):
    """All outputs are logits. Grade-bank scores are independent, masked binary decisions."""
    args = [batch[k] for k in SPECS[name]["inputs"]]
    out = net(*args)
    y = batch["label"]
    if name in GRADE_BANKS:
        active = args[0][:, :, 0]
        target = F.one_hot(y, 5).float()
        losses = F.binary_cross_entropy_with_logits(out, target, reduction="none")
        return (losses * active).sum() / active.sum().clamp_min(1.0)
    if name == "star1":
        chars, width = out
        answer = batch["characters"].reshape(-1)
        loss = 0.46 * F.cross_entropy(width, y, label_smoothing=0.006)
        if (answer != -100).any():
            weights = chars.new_tensor([1.0] * 11 + [0.26])
            loss = loss + F.cross_entropy(
                chars.reshape(-1, 12),
                answer,
                weight=weights,
                ignore_index=-100,
                label_smoothing=0.003,
            )
        return loss
    if name in WORDS:
        grade, letters, location = out
        valid = batch["visible"].float()
        blank = batch["blank"].float()
        logp = letters.log_softmax(-1)
        correct = logp.gather(-1, y[:, None, None].expand(-1, 18, 1)).squeeze(-1)
        w = valid if warm else valid * (0.22 + correct.detach().exp())
        w = w / w.sum(1, keepdim=True).clamp_min(1e-7)
        visible = (y < 5).sum().clamp_min(1)
        local = -(correct * w).sum() / visible
        align = -(location.log_softmax(-1) * w).sum() / visible
        neg = -(blank * logp[:, :, 5]).sum() / blank.sum().clamp_min(1)
        loss = (
            F.cross_entropy(grade, y, label_smoothing=0.012)
            + 0.61 * local
            + 0.20 * align
            + 0.30 * neg
        )
        if (y == 5).any():
            loss = loss - 0.12 * logp[y == 5, :, 5].mean()
        return loss
    smoothing = {
        "num1": 0.004,
        "r5_counter": 0.018,
        "r5_display": 0.018,
        "letter1": 0.008,
        "small2": 0.007,
        "style1": 0.008,
    }
    return F.cross_entropy(out, y, label_smoothing=smoothing[name])


def chunks(ids, size):
    # Merge a final singleton into the preceding batch.
    return np.array_split(ids, min(math.ceil(len(ids) / size), len(ids) // 2))


@torch.inference_mode()
def evaluate(name, net, data, size):
    net.eval()
    n = len(data["label"])
    value = 0.0
    for ids in chunks(np.arange(n), size):
        value += float(projected_loss(name, net, sample(data, ids))) * len(ids)
    if not math.isfinite(value):
        raise ValueError("Nonfinite validation loss")
    return value / n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=NAMES)
    ap.add_argument("train", type=Path)
    ap.add_argument("validation", type=Path)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--dry-run", action="store_true", help="Validate only, no optimization or writes"
    )
    action.add_argument("--output", type=Path, help="New directory to hold the best parameters")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=61)
    args = ap.parse_args()
    if not (args.epochs > 0 and args.batch >= 2 and 0 < args.lr <= 1 and args.seed >= 0):
        ap.error("Invalid optimization settings")
    name = args.name
    tr = read_arrays(args.train, name)
    va = read_arrays(args.validation, name)
    if np.intersect1d(tr["group"], va["group"]).size:
        raise ValueError("Training and validation recording groups overlap")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    verified(name, True)
    net = load(name)
    best = evaluate(name, net, va, args.batch)
    print("Starting validation loss", best)
    if args.dry_run:
        print("Training split loss", evaluate(name, net, tr, args.batch))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02)

    def state():
        return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}

    best_epoch = 0
    chosen = state()
    for epoch in range(1, args.epochs + 1):
        net.train()
        for ids in chunks(rng.permutation(len(tr["label"])), args.batch):
            loss = projected_loss(name, net, sample(tr, ids), warm=epoch <= 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        current = evaluate(name, net, va, args.batch)
        print("Epoch", epoch, "validation loss", current)
        if current < best:
            chosen, best, best_epoch = state(), current, epoch
    with (args.output / (name + ".npz")).open("xb") as handle:
        np.savez_compressed(handle, **chosen)
    print("Saved epoch", best_epoch, "validation loss", best, "(0 = original)")


if __name__ == "__main__":
    main()
