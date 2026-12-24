# SPDX-License-Identifier: AGPL-3.0-only
"""Convert aligned cells or precomputed measurements into R6.1 tensors.
counter_digits is adapted from the NoteScope rim counter (see APP-LICENSE).
Field order is part of the trained model. Never insert an inferred grade into its own features.
"""

import json
from pathlib import Path
import numpy as np
from r61 import SPECS, check_values

COLUMNS = json.loads((Path(__file__).resolve().parent / "columns.json").read_text("utf-8"))


def counter_digits(cells, alignment):
    # Require contrast both against the cell background and the unlit strip
    # above the number. Reflections and passing gloves fail independently.
    rgb = np.asarray(cells, dtype="f")[:, :, :, :34]
    intensity = rgb.mean(4) * 0.36 + rgb.max(4) * 0.64
    dark = np.percentile(intensity[:, :, 2:13, 1:31], 9, axis=(2, 3)).astype("f")
    bright = np.percentile(intensity[:, :, 3:11, 6:30], 94, axis=(2, 3)).astype("f")
    amp = bright - dark
    ink = (intensity - dark[:, :, None, None]) / np.maximum(amp, 47)[:, :, None, None]
    ink = ink.clip(-0.15, 1.3)
    centre = ink[:, :, 4:10, 19:28].mean((2, 3))
    above = ink[:, :, 1:3, 3:31].mean((2, 3))
    quality = (
        np.clip((centre - above) * 2.6, 0, 1)
        * np.clip((150 - dark) / 65, 0, 1)
        * np.clip((amp - 15) / 70, 0, 1)
    )
    quality *= np.clip((np.asarray(alignment)[:, None] - 0.12) / 0.35, 0, 1)
    parts = np.stack([ink[..., k : k + 13] for k in (1, 10, 19)], axis=-3)
    return parts.reshape(-1, 1, 15, 13), quality


def display_digits(chips):
    z = chips.astype("f")
    d = z.std((-2, -1), keepdims=True)
    base = z.mean((-2, -1), keepdims=True)
    return np.clip((z - base) / np.maximum(d, 7), -3.3, 3.3).reshape(-1, 1, 32, 24)


def measurements(name, field, values):
    """Stack complete named feature arrays. Reject missing columns and unexpected labels."""
    cols = COLUMNS[name + "." + field]
    if set(cols) != set(values):
        raise ValueError("Missing or unexpected columns")
    x = np.stack([values[k] for k in cols], axis=-1).astype(np.float32)
    check_values({field: SPECS[name]["inputs"][field]}, {field: x})
    return x


def pack_trace(first, second, extra, first_history, second_history):
    """Two B x 5 x 121 observation banks, 18 comparison columns and two 20 x 10 histories."""
    for v in (first, second):
        check_values(SPECS["track2"]["inputs"], {"signals": v})
    active = np.maximum(first[:, :, :1], second[:, :, :1])
    profile = np.concatenate((active, first, second, extra), axis=-1)
    for v in (first_history, second_history):
        check_values({"history": [5, 20, 10]}, {"history": v})
    trace = np.concatenate((first_history, second_history), axis=-1)
    data = {"profile": profile, "trace": trace}
    check_values(SPECS["track4"]["inputs"], data)
    return data


def masked_scores(signals, logits):
    """Independent probabilities for active candidates. NaN means unavailable."""
    if (
        signals.ndim != 3
        or signals.shape[1] != 5
        or logits.shape != signals.shape[:2]
        or not np.isfinite(logits).all()
        or not np.isin(signals[:, :, 0], [0, 1]).all()
    ):
        raise ValueError("Invalid grade bank")
    return np.where(signals[:, :, 0] > 0, 1 / (1 + np.exp(-np.clip(logits, -60, 60))), np.nan)
