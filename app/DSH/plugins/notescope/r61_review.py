# SPDX-License-Identifier: MIT
"""Optional visual2 + visual3 word evidence for a completed v1.0.x independent review.
The stamp and screen coordinates follow NoteScope app/ (MIT).
No HUD templates, score reconstruction, feedback loop, or edits to existing reviews.
"""

from __future__ import annotations
from contextlib import closing
from heapq import merge
import argparse
from hashlib import sha256
import json
from pathlib import Path
import math
import os

GRADES = ("CRITICAL_PERFECT", "PERFECT", "GREAT", "GOOD", "MISS")
WEIGHTS = {
    "visual2": "925d449935687563114fb1b77ddc66e77874e5a951f1cc772ef4b7960f0428fd",
    "visual3": "ae19138aecffcd7d47941e7682a8caa8ae347b481dd2944b69d39dc46241dd64",
}

JUDGE_SHA = "0d7afa2c37570522bbdf2c53cb444561a9a1fe09d47fe7fe2b12e9e02a0e5611"
OFFSETS = tuple(k / 25.0 for k in range(-4, 14))
PENDING = "UNCERTAIN"


def location():
    override = os.environ.get("NOTESCOPE_R61_MODELS", "").strip()
    if override.lower() in {"off", "0", "disabled"}:
        return None
    return (
        Path(override).expanduser().absolute()
        if override
        else Path.home().resolve() / ".notescope" / "r6.1"
    )


def payload(name, directory):
    if name not in WEIGHTS:
        raise ValueError("Unexpected auxiliary model")
    path = directory / (name + ".onnx")
    if (
        path.is_symlink()
        or not path.is_file()
        or path.resolve() != path.absolute()
        or path.stat().st_size > 2_000_000
    ):
        raise ValueError("Missing or redirected R6.1 network")
    data = path.read_bytes()
    if sha256(data).hexdigest() != WEIGHTS[name]:
        raise ValueError("R6.1 model digest mismatch")
    return data


def status():
    result = dict(version="R6.1", scope="word_suggestions", state="inactive", networks=0)
    try:
        d = location()
        if d is None:
            result["state"] = "disabled"
        elif d.exists():
            for name in WEIGHTS:
                payload(name, d)
            result.update(state="enabled", networks=len(WEIGHTS))
    except (OSError, RuntimeError, ValueError):
        result["state"] = "model_mismatch"
    return result


class Network:
    """Read only fixed, hash-checked ONNX bytes from the selected model directory."""

    def __init__(self, name, directory):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            payload(name, directory), sess_options=opt, providers=["CPUExecutionProvider"]
        )

    def __call__(self, **inputs):
        import numpy as np

        keys = ("grade", "letters", "location")
        values = self.session.run(list(keys), inputs)
        if not all(np.isfinite(x).all() for x in values):
            raise ValueError("Nonfinite output")
        return dict(zip(keys, values, strict=True))


def assist(video, folder, project, guard=lambda: None):
    """Keep suggestions separate from all primary events, scores, reports and training data."""
    base = project.get("model_review") or {}
    if base.get("mode") != "test":
        return None
    s = status()
    if s["state"] in ("disabled", "inactive"):
        return None
    if s["state"] != "enabled":
        return s
    if project.get("scene") not in ("handcam", "dual"):
        return dict(s, state="skipped", reason="unsupported_scene")
    if base.get("model_id") != JUDGE_SHA:
        return dict(s, state="base_mismatch")
    if not base.get("uncertain"):
        return dict(s, state="no_pending", examined=0, suggestions=0, changes_applied=0)
    for name, reason in (("review.notescope.json","missing_project"), ("inference.json","missing_inference")):
        if not (Path(folder) / name).is_file():
            return dict(s, state="skipped", reason=reason)
    try:
        report = review(Path(video), Path(folder), location(), guard)
        guard()
        return dict(
            s,
            **{
                k: report[k]
                for k in (
                    "rows",
                    "examined",
                    "pending_original",
                    "suggestions",
                    "changes_applied",
                )
            },
            state="complete",
        )
    except InterruptedError:
        raise
    except Exception as exc:
        # Only disclose a fixed reason, never a source path, frame or exception text.
        if isinstance(exc, (KeyError, TypeError, ValueError, IndexError)):
            reason = "evidence_mismatch"
        else:
            reason = "review_unavailable"
        if isinstance(exc, VideoError):
            reason = "video_unavailable"
        return dict(s, state="skipped", reason=reason)


class VideoError(ValueError):
    """The video or its timestamps cannot provide trustworthy auxiliary frames."""


def brief(record):
    if not isinstance(record, dict) or record.get("state") not in {
        "no_pending",
        "complete",
        "base_mismatch",
        "model_mismatch",
        "skipped",
    }:
        return None
    result = dict(
        version="R6.1", state=record["state"], scope="word_suggestions", changes_applied=0
    )
    for key in ("examined", "suggestions", "pending_original"):
        n = record.get(key)
        if type(n) is int and 0 <= n <= 1000000:
            result[key] = n
    if result["state"]=="skipped" and record.get("reason") in (
        "missing_project","missing_inference","unsupported_scene","evidence_mismatch",
        "review_unavailable","video_unavailable"
    ):
        result["reason"] = record["reason"]
    return result


def stamp(path):
    length = path.stat().st_size
    h = sha256(str(length).encode())
    with path.open("rb") as handle:
        for i in range(5):
            handle.seek(max(0, length - 65536) * i // 4)
            h.update(handle.read(65536))
    return h.hexdigest()


def read_project(video, folder):
    if not video.is_file() or video.suffix.lower() not in {
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".m4v",
        ".webm",
    }:
        raise VideoError("Expected a local video file")
    p = json.loads((folder / "review.notescope.json").read_text("utf-8-sig"))
    r = json.loads((folder / "inference.json").read_text("utf-8-sig"))
    h = p.get("model_review") or {}
    # v1.0.2 may have a page-bound second pass. Only suggest on the remainder.
    ai = r.get("ai_review") or {}
    reviewed = ai.get("reviewed",0)
    applied = ai.get("applied",0)
    if (type(reviewed) is not int or type(applied) is not int or not 0 <= applied <= reviewed
            or (h.get("ai_review") or {}) != ai):
        raise ValueError("Mismatched AI review")
    if reviewed:
        rows = r.get("rows",())
        if (sum(bool(x.get("ai_review")) for x in rows) != reviewed
                or sum(x.get("decision",{}).get("source")=="ai_pending" for x in rows) != applied):
            raise ValueError("Mismatched reviewed notes")
    if not (
        r.get("schema") == "NoteScope/Inference-1"
        and r.get("method") == h.get("method") == ("onnx_plus_ai" if applied else "onnx_only")
        and r.get("mode") == h.get("mode") == "test"
        and r.get("model_id") == h.get("model_id") == JUDGE_SHA
        and r.get("review_id")
        and r["review_id"] == h.get("review_id")
        and r.get("min_score") == 0.8
        and r.get("ocr") is False
        and r.get("visual_review") is bool(reviewed)
        and p.get("scene") in ("handcam","dual")
    ):
        raise ValueError("Need a matching unedited v1.0.x /ns test project")
    if not stamp(video) == r.get("source") == p.get("source_stamp"):
        raise ValueError("Video stamp mismatch")
    notes = p["notes"]
    # An export can be marked as a clip even when it covers the entire chart.
    # Prove complete coverage of exactly the bound interval, never accept a
    # truncated inference file just because its row count happens to fit.
    window = p.get("window", [0.,p["duration"]])
    low,high = window
    if (not 0 <= low < high <= p["duration"]+1e-6
            or any(item.get("window",window)!=window for item in (h,r))
            or (p.get("clip") and ("window" not in p or "window" not in r))):
        raise ValueError("Review window mismatch")
    if p["scene"]=="dual" and (not p.get("capture") or r.get("area")!=p["capture"]):
        raise ValueError("Capture mismatch")
    allowed = {i for i,n in enumerate(notes,1)
               if low <= p["offset"]+n["t"]+n["len"] < high}
    if (not allowed or len(r["rows"])!=len(allowed) or len(allowed)!=r.get("total")
            or h.get("total",len(allowed))!=len(allowed)
            or (not p.get("clip") and len(allowed)!=len(notes))):
        raise ValueError("Incomplete chart window")
    seq = []
    for row in r["rows"]:
        idx = row["noteId"]
        if type(idx) is not int or idx not in allowed:
            raise ValueError("Unknown note")
        note = notes[idx - 1]
        q = float(row["q"])
        chart_time = float(p["offset"]) + float(note["t"]) + float(note["len"])
        if (
            not math.isfinite(q)
            or not math.isfinite(chart_time)
            or abs(q - chart_time) > 1.1e-5
            or not low <= q < high
            or row["kind"] != note["type"].upper()
        ):
            raise ValueError("Invalid timing or note kind")
        pos = str(row["position"])
        expected = note.get("zone") or ("?" if note["type"] == "touch" else str(note["k"]))
        if expected != pos:
            raise ValueError("Chart position mismatch")
        seq.append(
            dict(
                id=idx,
                q=q,
                pos=pos,
                kind=row["kind"],
                tail=("slide" in row or row["kind"] == "SLIDE"),
                part=note.get("part", ""),
                raw=row["decision"]["grade"],
                onset=row["decision"].get("onset"),
            )
        )
    if {n["id"] for n in seq} != allowed:
        raise ValueError("Duplicate note")
    pending = {n["id"] for n in seq if n["raw"] == PENDING}
    for record in (r,h):
        if "uncertain" in record and sorted(pending)!=sorted(record["uncertain"]):
            raise ValueError("Pending set mismatch")
    seq.sort(key=lambda n: n["q"])
    return seq, p, r


def projection(project, raw):
    import numpy as np
    import cv2

    quad = project.get("quad")
    if not quad:
        x, y, w, h = raw["area"]
        quad = [x, y, x + w, y, x, y + h, x + w, y + h]
    points = np.asarray(quad, np.float32).reshape(4, 2)
    if (
        not np.isfinite(points).all()
        or abs(points).max() > 2
        or not cv2.isContourConvex(points[[0, 1, 3, 2]])
        or cv2.contourArea(points[[0, 1, 3, 2]]) < 0.002
    ):
        raise ValueError("Invalid playfield")
    points *= np.float32([project["width"], project["height"]])
    radius = 0.454
    basis = np.float32([[-1, -1], [1, -1], [-1, 1], [1, 1]]) / (2 * radius)
    transform = cv2.getPerspectiveTransform(basis, points)
    maps = {}
    y, x = np.mgrid[0:58, 0:80].astype("f")
    x = ((x + 0.5) / 80 - 0.5) * 0.346
    y = (y + 0.5 - 29) * 0.346 / 80
    for key in range(1, 9):
        angle = math.radians(((key - 0.5) * 45 + 180) % 360 - 180)
        u = 0.5 + 0.348 * math.sin(angle)
        v = 0.5 - 0.348 * math.cos(angle)
        xx = u + np.cos(angle) * x - np.sin(angle) * y
        yy = v + np.sin(angle) * x + np.cos(angle) * y
        grid = ((np.stack([xx, yy], 2) - 0.5) / radius).astype("f")
        maps[str(key)] = cv2.perspectiveTransform(grid, transform)
    return maps


CROP_BATCH = 64  # two R6.1 batches or four R8 batches


def _requests(seq, indices):
    """Merge 18 time-ordered columns without a full list of all exposures."""
    def column(k, dt):
        for j, i in enumerate(indices):
            yield seq[i]["q"] + dt, j, k

    return merge(*(column(k, dt) for k, dt in enumerate(OFFSETS)))


def _open_video(cv2, path):
    """Limit the FFmpeg frame queue on many-core machines without global settings."""
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        try:
            decoder = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        except (TypeError, cv2.error):
            pass  # Older bindings or a backend without decoder options.
        else:
            if decoder.isOpened():
                return decoder
            decoder.release()
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG)


def extract_batches(video, project, raw, seq, indices, guard=lambda: None):
    """Yield native BGR crops in chart order using one decoder across overlapping batches."""
    import numpy as np
    import cv2

    if not len(indices):
        return
    last_q = -math.inf
    for i in indices:
        q = seq[i]["q"]
        if not math.isfinite(q) or q < last_q:
            raise VideoError("Expected ordered chart times")
        last_q = q
    guard()
    maps = projection(project, raw)
    targets = _requests(seq, indices)
    target = next(targets)
    low, high = project.get("window", [0., project["duration"]])
    final_time = last_q + OFFSETS[-1]
    end = min(high, final_time + .12)
    # A later note can start before the previous batch's final exposure.
    # Retain only the small tiles already due for those overlapping notes.
    waiting = {}
    offset = 0

    def consume(frame, t, until):
        nonlocal target, offset
        cache = {}
        while target is not None and target[0] <= until:
            _, j, k = target
            key = seq[indices[j]]["pos"]
            if key not in cache:
                patch = cv2.remap(frame, maps[key], None, cv2.INTER_LINEAR)
                cache[key] = cv2.resize(patch, (64, 40), interpolation=cv2.INTER_AREA)
            waiting.setdefault(j, []).append((t, cache[key]))
            target = next(targets, None)
            stop = min(offset + CROP_BATCH, len(indices))
            if k != len(OFFSETS) - 1 or j + 1 != stop:
                continue
            guard()
            frames = np.empty((stop - offset, len(OFFSETS), 40, 64, 3), np.uint8)
            times = np.empty(frames.shape[:2], np.float64)
            for idx in range(offset, stop):
                row = waiting.pop(idx)
                if len(row) != len(OFFSETS):
                    raise VideoError("Incomplete native crops")
                for n, (stamp, chip) in enumerate(row):
                    times[idx - offset, n] = stamp
                    frames[idx - offset, n] = chip
            if not np.isfinite(times).all() or (np.diff(times, axis=1) < 0).any():
                raise VideoError("Unusable frame timestamps")
            yield indices[offset:stop], frames, times
            offset = stop
            del frames, times

    cap = _open_video(cv2, str(video.resolve()))
    try:
        if not cap.isOpened():
            raise VideoError("Cannot decode this local video")
        if not 12 <= cap.get(cv2.CAP_PROP_FPS) <= 65:
            raise VideoError("Expected a source between 12 and 65 fps")
        prev = None
        last = -1.0
        count = 0
        while cap.grab():
            count += 1
            if count % 8 == 0:
                guard()
            t = round(cap.get(cv2.CAP_PROP_POS_MSEC) * .001, 7)
            if not math.isfinite(t):
                raise VideoError("Invalid frame time")
            if t >= end:
                break
            if t < low or t <= last or t < target[0] - .25:
                continue
            ok, fr = cap.retrieve()
            if not ok or fr is None or fr.shape != (project["height"], project["width"], 3):
                raise VideoError("Video dimensions or decode mismatch")
            if prev is not None:
                yield from consume(prev, last, (last + t) * .5)
            prev, last = fr, t
            if target is None:
                break
        if prev is None or last < final_time - .18:
            raise VideoError("Insufficient native frame timestamps")
        yield from consume(prev, last, float("inf"))
        if offset != len(indices) or waiting or target is not None:
            raise VideoError("Incomplete native crops")
    finally:
        cap.release()


def extract(video, project, raw, seq, indices, guard=lambda: None):
    """Compatibility API for callers that explicitly need the whole tensor."""
    import numpy as np

    frames = np.empty((len(indices), len(OFFSETS), 40, 64, 3), np.uint8)
    times = np.empty(frames.shape[:2], np.float64)
    order = sorted(range(len(indices)), key=lambda j: seq[indices[j]]["q"])
    ordered = [indices[j] for j in order]
    offset = 0
    with closing(extract_batches(video, project, raw, seq, ordered, guard)) as stream:
        for group, chips, stamps in stream:
            stop = offset + len(group)
            frames[order[offset:stop]] = chips
            times[order[offset:stop]] = stamps
            offset = stop
    return frames, times


def neighbors(seq, i):
    n = seq[i]
    return [
        seq[k]
        for k in range(max(0, i - 36), min(len(seq), i + 37))
        if k != i and seq[k]["pos"] == n["pos"]
    ]


def context(seq, indices, times):
    import numpy as np

    c = np.zeros((len(indices), 18, 9), np.float32)
    for j, i in enumerate(indices):
        n = seq[i]
        same = [x for x in neighbors(seq, i) if x["tail"] == n["tail"]]
        q = n["q"]
        prev = min([q - x["q"] for x in same if x["q"] <= q] + [0.8])
        nxt = min([x["q"] - q for x in same if x["q"] >= q] + [0.8])
        c[j, :, 3:] = [
            prev,
            nxt,
            int(n["tail"]),
            int(n["kind"] == "TOUCH"),
            int(n["kind"] == "HOLD" or n["part"] == "长按"),
            int(n["part"] == "星头"),
        ]
        c[j, :, 0] = times[j] - q
        c[j, :, 1] = np.r_[True, np.diff(times[j]) > 1e-5]
        c[j, :, 2] = np.clip(c[j, :, 0] + c[j, :, 3], 0, 1)
    return c


def softmax(x):
    import numpy as np

    ex = np.exp(x - x.max(-1, keepdims=True))
    return ex / ex.sum(-1, keepdims=True)


def decisions(out, ctx):
    votes = softmax(out["grade"])
    letters = softmax(out["letters"])
    weights = softmax(out["location"])
    found = []
    for i, x in enumerate(votes):
        grade = int(x.argmax())
        confidence = float(x[grade])
        support = (ctx[i, :, 1] > 0.5) & (letters[i, :, grade] >= 0.80) & (weights[i] >= 0.035)
        peak = float(ctx[i, weights[i].argmax(), 0])
        if grade >= len(GRADES) or confidence < 0.95 or support.sum() < 2:
            found.append(None)
        else:
            found.append((GRADES[grade], confidence, support, peak))
    return found


def candidate(seq, i, a, b, times):
    """Suggestions only. No score, achievement, or training truth is inferred here."""
    import numpy as np

    n = seq[i]
    if (
        n["raw"] != PENDING
        or n["kind"] == "TOUCH"
        or n["tail"]
        or n["pos"] not in "12345678"
        or len(n["pos"]) != 1
    ):
        return {"reason": "outside_word_scope"}
    if a is None or b is None or a[0] != b[0]:
        return {"reason": "insufficient_agreement"}
    if abs(a[3] - b[3]) > 0.105 or not np.any(a[2] & b[2]):
        return {"reason": "different_peaks"}
    grade = a[0]
    hold = n["kind"] == "HOLD" or n["part"] == "长按"
    lo, hi = ((-0.04, 0.32) if hold else (0.11, 0.395)) if grade == "MISS" else (-0.099, 0.232)
    if not all(lo <= v[3] <= hi for v in (a, b)):
        return {"reason": "outside_feedback_window"}
    evidence = np.unique(times[a[2] | b[2]])
    if len(evidence) < 2 or np.diff(evidence).min() > 0.112:
        return {"reason": "insufficient_timestamps"}
    for x in neighbors(seq, i):
        if not x["tail"] and abs(x["q"] - n["q"]) < 0.208:
            return {"reason": "same_key_overlap"}
        if (
            abs(x["q"] - n["q"]) < 0.35
            and x["raw"] == grade
            and x["onset"] is not None
            and np.abs(evidence - float(x["onset"])).min() < 0.096
        ):
            return {"reason": "already_assigned"}
    return dict(suggestion=grade, network_score=min(a[1], b[1]), times=evidence.tolist())


def review(video, folder, directory=None, guard=lambda: None):
    import numpy as np

    guard()
    if directory is None:
        directory = Path(__file__).resolve().parent / "models"
    seq, p, r = read_project(video, folder)
    low,high = p.get("window", [0.,p["duration"]])
    findings = {}
    indices = []
    for i, n in enumerate(seq):
        if n["raw"] != PENDING:
            continue
        item = dict(noteId=n["id"], q=n["q"], original=n["raw"])
        findings[i] = item
        if n["tail"] or n["kind"] == "TOUCH" or n["pos"] not in tuple("12345678"):
            item["reason"] = "outside_word_scope"
        elif n["q"]+OFFSETS[0] < low or n["q"]+OFFSETS[-1] >= high:
            item["reason"] = "window_edge"
        else:
            indices.append(i)
    if indices:
        nets = [Network(name, directory) for name in WEIGHTS]
        with closing(extract_batches(video, p, r, seq, indices, guard)) as stream:
            for group, frames, times in stream:
                ctx = context(seq, group, times)
                for start in range(0, len(group), 32):
                    guard()
                    section = slice(start, start + 32)
                    data = dict(frames=frames[section].astype(np.float32), context=ctx[section])
                    data["frames"] /= 255.0
                    left, right = [decisions(m(**data), data["context"]) for m in nets]
                    for i, a, b, t in zip(group[section], left, right, times[section], strict=True):
                        findings[i].update(candidate(seq, i, a, b, t))
                    del data
                del frames, times, ctx
    return dict(
        schema="NoteScope/R6.1-WordSuggestions-1",
        mode="suggestions_only",
        networks=["visual2", "visual3"],
        pending_original=len(findings),
        examined=len(indices),
        suggestions=sum("suggestion" in x for x in findings.values()),
        changes_applied=0,
        rows=list(findings.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "project", type=Path, help="Folder with inference.json and review.notescope.json"
    )
    parser.add_argument("output", type=Path, help="New local JSON filename")
    parser.add_argument(
        "--models", type=Path, help="Directory containing visual2.onnx and visual3.onnx"
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("Use a new .json file")
    report = review(args.video, args.project, args.models)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    main()
