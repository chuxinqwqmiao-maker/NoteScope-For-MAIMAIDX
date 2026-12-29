# SPDX-License-Identifier: MIT
"""R8 G11. Re-read unresolved button glyphs before scoring a local test."""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import os
import tempfile

STAGES = ("anchors", "field", "lesson", "passage", "relay")
WEIGHTS = {
  "anchors-0.onnx": "7683cf06e3b25ef98913cc593f650f9457bf46f78125da5d1effe5d4101f13c1",
  "anchors-1.onnx": "312b79e97ebab21e2482cdb8896e28a99b36f414bb26b1240287c9c85c112427",
  "field-0.onnx": "44ed0c240accc9f551023359935be1f8a935fca1c30b0a4b139a67cb3a60119e",
  "field-1.onnx": "ad1d4a2a2ccf5c898a23da3a43baf47a2f4b451873d59abf3630eb518ce3d8de",
  "lesson-0.onnx": "c1ab83ad4428084f0e6227d7fa09fec8c68b36c36b0738964cbd161649f1e814",
  "lesson-1.onnx": "358d255563fbbd8bde3330f9368d5a44343b803ade9c8a8b412b47e37ac0324d",
  "passage-0.onnx": "17370dcddc10e5de1596fba5f4c1cac97e2214fc4d66c11ffc8789a3a97a9d82",
  "passage-1.onnx": "4973d8d113d6e74f9d2dbfd612368f78602f2b8d817b0477d7666a0b5280b08f",
  "relay-0.onnx": "d5a63e70d6153461e59e211254aa09d1f8475226f546e259f0d0351d5ad856c2",
  "relay-1.onnx": "c76f75804af2b4631b52d6f8126a46e3fd34d2866519cc2aff5ac07115b2db99"
}
FOLDER = "r8-g11"
GROUP = "R8-G11"


def default_path():
    return Path.home() / ".notescope" / FOLDER


def location():
    override = os.environ.get("NOTESCOPE_R8_MODELS", "").strip()
    if override.casefold() in {"0", "off", "disabled"}:
        return None
    if override:
        return Path(override).expanduser()
    embedded = Path(__file__).resolve().parent / FOLDER
    return embedded if embedded.is_dir() else default_path()


def valid(name, data):
    return name in WEIGHTS and sha256(data).hexdigest() == WEIGHTS[name]


def payload(directory, name):
    path = directory / name
    if path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("Invalid R8 file")
    data = path.read_bytes()
    if not valid(name, data):
        raise ValueError("Wrong R8 model digest")
    return data


def install(files):
    """Install an exact, self-contained set. Never replace existing weights."""
    if set(files) != set(WEIGHTS) or not all(valid(k, v) for k, v in files.items()):
        raise ValueError("R8 模型不完整或校验失败，未安装。")
    dest = default_path()
    if dest.is_symlink():
        raise ValueError("R8 安装目录是链接，已保留。")
    if dest.exists():
        try:
            for name in WEIGHTS:
                payload(dest, name)
        except (OSError, ValueError) as exc:
            raise ValueError("已有不同的 R8 模型，已保留。请检查 ~/.notescope/r8-g11。") from exc
        return "present"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".install-r8-") as temp:
        stage = Path(temp) / FOLDER
        stage.mkdir()
        for name, data in files.items():
            (stage / name).write_bytes(data)
            payload(stage, name)
        stage.rename(dest)
    return "installed"


def deploy(directory):
    return install({name: payload(Path(directory), name) for name in WEIGHTS})


def status(probe=False):
    directory = location()
    result = dict(group=GROUP, expected=len(WEIGHTS), verified=0, state="absent")
    if directory is None:
        return dict(result, state="disabled")
    try:
        if not directory.exists():
            return result
        for name in WEIGHTS:
            payload(directory, name)
            result["verified"] += 1
    except (ValueError, OSError):
        return dict(result, state="invalid")
    if probe:
        try:
            import numpy as np

            feeds = dict(frames=np.zeros((1, 18, 40, 64, 3), np.float32),
                         context=np.zeros((1, 18, 9), np.float32))
            for name in WEIGHTS:
                forward(network(directory, name), feeds)
        except Exception as exc:
            return dict(result, state="unavailable", error=type(exc).__name__)
        result["tested"] = len(WEIGHTS)
    return dict(result, state="ready")


def network(directory, name):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(payload(directory, name), sess_options=options,
                                providers=["CPUExecutionProvider"])


def forward(net, feeds):
    import numpy as np

    sizes = dict(grade=(6,), letters=(18, 6), location=(18,))
    values = net.run(list(sizes), feeds)
    outputs = dict(zip(sizes, values, strict=True))
    for key, array in outputs.items():
        if array.shape != (len(feeds["frames"]), *sizes[key]) or not np.isfinite(array).all():
            raise ValueError("Unexpected R8 output")
    return outputs


def predict(nets, frames, context, guard=lambda: None):
    """One bounded batch. A stage is one vote, even if both members are confident."""
    import numpy as np
    import r61_review as rr

    feeds = dict(frames=frames.astype(np.float32), context=context)
    feeds["frames"] /= 255.0
    results = [{} for _ in frames]
    for stage in STAGES:
        guard()
        left, right = [forward(nets[f"{stage}-{k}.onnx"], feeds) for k in range(2)]
        top = (rr.softmax(left["grade"]) + rr.softmax(right["grade"])).argmax(1)
        for i, (a, b) in enumerate(zip(rr.decisions(left, context), rr.decisions(right, context))):
            results[i][stage] = (a, b, (rr.GRADES + ("BLANK",))[int(top[i])])
    return results


def strict(a, b, times, images):
    import numpy as np

    if a is None or b is None or a[0] != b[0] or abs(a[3] - b[3]) > 0.105:
        return []
    keys = np.flatnonzero(a[2] & b[2]).tolist()
    stamps = np.unique(times[keys])
    if len(stamps) < 2 or np.diff(stamps).max() > 0.112:
        return []
    return [(float(times[x]), float(times[y])) for x, y in combinations(keys, 2)
            if 0.005 < times[y] - times[x] <= 0.112 and not np.array_equal(images[x], images[y])]


def chart_guard(seq, i, a, b, times):
    import r61_review as rr

    n = seq[i]
    result = rr.candidate(seq, i, a, b, times)
    if "suggestion" not in result:
        return result["reason"]
    evidence = times[a[2] & b[2]]
    if a[0] == "MISS" and not (n["kind"] == "HOLD" or n["part"] == "长按"):
        if min(evidence) < n["q"] + 0.080:
            return "premature_gray"
    for other in rr.neighbors(seq, i):
        delta = other["q"] - n["q"]
        if other["tail"] or abs(delta) > 0.41:
            continue
        if abs(delta) <= 0.208:
            return "same_key_overlap"
        onset = other["onset"]
        if onset is not None:
            if delta > 0 and other.get("confidence", 0) >= 0.95 and max(evidence) >= onset - 0.003:
                return "following_onset"
            if other["raw"] == a[0] and abs(onset - min(result["times"])) < 0.104:
                return "earlier_glyph"
    return None


def consensus(seq, i, votes, times, images):
    """G11 raw view. Never infer a grade from the song score, combo or a missing print."""
    grades = set()
    pairs = defaultdict(dict)
    refusal = "no_strict_pair"
    for stage in STAGES:
        a, b, _ = votes[stage]
        common = strict(a, b, times, images)
        if not common:
            continue
        grades.add(a[0])
        reason = chart_guard(seq, i, a, b, times)
        if reason:
            refusal = reason
            continue
        for pair in common:
            pairs[pair][stage] = min(a[1], b[1])
    if len(grades) > 1:
        return dict(reason="conflicting_stages")
    if not pairs:
        return dict(reason=refusal)
    grade = grades.pop()
    if votes[STAGES[-1]][2] != grade:
        return dict(reason="latest_top_disagrees")
    best = max(pairs, key=lambda p: (len(pairs[p]), -p[0], -p[1]))
    voters = pairs[best]
    if len(voters) < 2:
        return dict(reason="no_shared_frames")
    return dict(grade=grade, score=round(float(min(voters.values())), 6),
                stages=list(voters), times=list(best))


def eligible(seq, i, low, high):
    import r61_review as rr

    n = seq[i]
    if (n["raw"] != rr.PENDING or n["tail"] or n["kind"] not in ("TAP", "BREAK", "HOLD")
            or n["pos"] not in tuple("12345678")):
        return "outside_word_scope"
    if n["q"] + rr.OFFSETS[0] < low or n["q"] + rr.OFFSETS[-1] >= high:
        return "window_edge"
    if any(not x["tail"] and abs(n["q"] - x["q"]) <= 0.208 for x in rr.neighbors(seq, i)):
        return "same_key_overlap"
    return None


def conflict(row, hits, vote):
    import r61_review as rr

    # An existing confident incompatible reading must remain available for review.
    grade = vote["grade"]
    trace = row.get("sequence_trace", {})
    if trace.get("key_word_conflict"):
        return True
    if grade == "MISS" and trace.get("flat_before_key"):
        return True
    for label, score in zip(rr.GRADES, trace.get("votes", ())):
        if score >= 0.95 and label != grade:
            return True
    for hit in hits:
        if hit.get("ambiguous") or (hit.get("score", 0) >= 0.85 and
                                    hit.get("grade") in rr.GRADES and hit["grade"] != grade):
            return True
    return False


def resolve(job, seq, proposals):
    """Reject reused evidence symmetrically, including across inference batches."""
    import r61_review as rr

    accepted = {}
    for i, vote in proposals.items():
        if "grade" not in vote:
            continue
        row = job["rows"][i]
        v = job["final"][row["i"]]
        if (v["grade"] != rr.PENDING or "重复" in v.get("reason", "")
                or conflict(row, job["signals"].get(row["i"], ()), vote)):
            proposals[i] = dict(reason="base_conflict")
            continue
        t = vote["times"][0]
        stamps = row.get("sample_times") or row["times"]
        k = min(range(len(stamps)), key=lambda n: abs(stamps[n] - t))
        accepted[i] = dict(noteId=row["i"], grade=vote["grade"], frame=k+1, source="r8_g11",
                           score=vote["score"], onset=t, evidence_time=t, r8_times=vote["times"],
                           r8_stages=vote["stages"], prior_reason=v.get("reason", ""))
    blocked = set()
    for i, vote in accepted.items():
        for j in range(max(0, i-36), i):
            if j not in accepted or seq[j]["pos"] != seq[i]["pos"]:
                continue
            if vote["onset"] - accepted[j]["r8_times"][-1] < 0.096:
                blocked.update((i, j))
    for i in blocked:
        proposals[i] = dict(reason="reused_frames")
        del accepted[i]
    return {v["noteId"]: v for v in accepted.values()}


def recover(job, project, view, options, profile, guard):
    import numpy as np
    import r61_review as rr

    info = dict(group=GROUP, state=profile["r8"]["state"], examined=0, applied=0)
    job.setdefault("sampling", {})["r8"] = info
    if info["state"] != "ready":
        return
    if not profile["matches_public"]:
        info.update(state="custom_base")
        return
    if (not project or not view or job.get("scene") not in ("handcam", "dual")
            or options.get("centers") is not None or job.get("mode_name") != "test"):
        info.update(state="outside_scope")
        return
    seq = []
    proposals = {}
    indices = []
    for i, row in enumerate(job["rows"]):
        k = row["i"]
        v = job["final"][k]
        seq.append(dict(id=k, q=row["q"], pos=row["label"], kind=row["kind"],
                        tail="slide" in row or row["kind"] == "SLIDE",
                        part=project["notes"][k-1].get("part", ""), raw=v["grade"],
                        onset=v.get("onset"), confidence=v.get("score", 0)))
    for i, note in enumerate(seq):
        if note["raw"] != rr.PENDING:
            continue
        reason = "outside_frame" if job["rows"][i].get("outside_frame") else eligible(seq, i, *job["window"])
        if reason:
            proposals[i] = dict(reason=reason)
        else:
            indices.append(i)
    if indices:
        guard()
        area = dict(job["m"], window=job["window"], quad=view.get("quad"))
        video = Path(area["video"])
        directory = location()
        nets = {}
        for name in WEIGHTS:
            guard()
            nets[name] = network(directory, name)
        # Keep the decoder open across batches. Commit only after the final validation.
        with closing(rr.extract_batches(video, area, job, seq, indices, guard)) as stream:
            for group, frames, times in stream:
                ctx = rr.context(seq, group, times)
                for start in range(0, len(group), 16):
                    section = slice(start, start+16)
                    votes = predict(nets, frames[section], ctx[section], guard)
                    for k, readings in enumerate(votes, start):
                        i = group[k]
                        expected = seq[i]["q"] + np.asarray(rr.OFFSETS)
                        if np.max(np.abs(times[k] - expected)) > 0.075:
                            proposals[i] = dict(reason="timestamp_gap")
                        else:
                            proposals[i] = consensus(seq, i, readings, times[k], frames[k])
                del frames, times, ctx
                info["examined"] += len(group)
    changes = resolve(job, seq, proposals)
    guard()
    info.update(state="complete", applied=len(changes), pending_before=len(proposals),
                by_grade=dict(Counter(v["grade"] for v in changes.values())),
                skipped=dict(Counter(p["reason"] for p in proposals.values() if "reason" in p)))
    for i, item in proposals.items():
        job["rows"][i]["r8_review"] = item
    job["final"].update(changes)


def review(job, project, view, options, profile, stopped):
    """Commit once, only after all batches pass. Retain the base result on decode failure."""
    def guard():
        if stopped(job):
            raise InterruptedError("NS_TASK_STOPPED")

    try:
        recover(job, project, view, options, profile, guard)
    except InterruptedError as exc:
        raise ValueError("NS_TASK_STOPPED") from exc
    except Exception as exc:
        job.setdefault("sampling", {})["r8"] = dict(group=GROUP, state="unavailable",
                                                  error=type(exc).__name__, applied=0)
