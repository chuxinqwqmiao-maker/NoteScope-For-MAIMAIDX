# SPDX-License-Identifier: MIT
"""R16 local optical evidence. Never reads a result screen or changes a known grade."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import math
import os
import tempfile

GROUP = "R16-Optical"
FOLDER = "r16-optical"
SHAPES = {"late": (3, 40, 64, 2), "hue": (9, 23, 64, 4), "veto": (9, 23, 64, 4),
          "moving": (9, 48, 108, 2), "rail": (3, 48, 108, 4)}
WEIGHTS = {
    "hue0.onnx": "175b33aa7921a746e38f4d86132d59ddae217c913d6dbe3ae8f2726e6c0b5985",
    "hue1.onnx": "bc87a2b35f626142e0b16ac30a85ef22ed71d56f6e004d0a0a02c27e4e7557ac",
    "late0.onnx": "1944e2422ddd3104c339924cc51051281d7ac8fbe72d1754f9619df20da3b37a",
    "late1.onnx": "c38b8192c87592970f6edb496ca10d9e1fc4de087025a736f804e27a5f587e73",
    "moving0.onnx": "c285df75fbb56973a673952150b1d446f7ecba840599435a1d45885558ff06b0",
    "moving1.onnx": "ba2aecb2879d1c5c2c880cf6dd3f58e1ee3c291292b3720e824f0bdd697f3853",
    "rail0.onnx": "c8db2ea759e40f59bcf859f96a830d260d4cbd1c70395b9aeeb130fe70ba5899",
    "rail1.onnx": "86f7614adf91a1f7c004e2cca50c4ea2f2b13b1a2a5690c71585d2869f15d5bf",
    "veto0.onnx": "edc482bd0120cd8362c97cbe5e889019151ac786c75753b28682f7d2f9afc524",
    "veto1.onnx": "9d4213e50adcafd087d6fa28cded83565a1cb1355cb07e07283f970433fee11f"
}
LIMIT = 16 * 1024 * 1024
THRESHOLD = .95


def default_path():
    return Path.home() / ".notescope" / FOLDER


def location():
    override = os.environ.get("NOTESCOPE_R16_MODELS", "").strip()
    if override.casefold() in {"0", "off", "disabled"}:
        return None
    if override:
        return Path(override).expanduser()
    embedded = Path(__file__).resolve().parent / FOLDER
    return embedded if embedded.is_dir() else default_path()


def valid(name, data):
    return name in WEIGHTS and len(data) <= LIMIT and sha256(data).hexdigest() == WEIGHTS[name]


def payload(directory, name):
    path = directory / name
    if name not in WEIGHTS or path.is_symlink() or path.stat().st_size > LIMIT:
        raise ValueError("Invalid R16 file")
    data = path.read_bytes()
    if not valid(name, data):
        raise ValueError("Wrong R16 digest")
    return data


def install(files):
    """Stage a complete group and preserve any pre-existing custom directory."""
    if set(files) != set(WEIGHTS) or not all(valid(k, v) for k, v in files.items()):
        raise ValueError("R16 模型清单或校验值不符，未安装。")
    dest = default_path()
    if dest.is_symlink() or getattr(dest, "is_junction", lambda: False)():
        raise ValueError("R16 目标目录是链接，已保留。")
    if dest.exists():
        try:
            for name in WEIGHTS:
                payload(dest, name)
        except (OSError, ValueError) as exc:
            raise ValueError("已有其他 R16 权重，未覆盖。请检查 ~/.notescope/r16-optical。") from exc
        return "present"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".install-r16-") as tmp:
        stage = Path(tmp) / FOLDER
        stage.mkdir()
        for name, data in files.items():
            (stage / name).write_bytes(data)
            payload(stage, name)
        stage.rename(dest)
    return "installed"


def deploy(directory):
    return install({name: payload(Path(directory), name) for name in WEIGHTS})


def network(directory, name):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(payload(directory, name), sess_options=options,
                                providers=["CPUExecutionProvider"])


def forward(net, kind, batch):
    """Trained input order is current, previous, next. One image for rail and late."""
    import numpy as np

    shape = SHAPES[kind]
    if batch.dtype != np.uint8 or batch.shape[1:] != shape[:3] or not 1 <= len(batch) <= 48:
        raise ValueError("Unexpected R16 input")
    x = np.ascontiguousarray(batch, dtype=np.float32) / 255.
    z, = net.run(["logits"], {"exposures": x})
    if z.shape != (len(batch), shape[3]) or not np.isfinite(z).all():
        raise ValueError("Unexpected R16 output")
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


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

            result["tested"] = 0
            for name in WEIGHTS:
                kind = name[:-6]
                chip = np.zeros((1, *SHAPES[kind][:3]), np.uint8)
                forward(network(directory, name), kind, chip)
                result["tested"] += 1
        except Exception as exc:
            return dict(result, state="unavailable", error=type(exc).__name__)
    return dict(result, state="ready")


def sequence(chips):
    import numpy as np

    i = np.arange(len(chips))
    return np.concatenate((chips, chips[np.maximum(i - 1, 0)],
                           chips[np.minimum(i + 1, len(chips) - 1)]), axis=1)


def streak(times, chips, probabilities, low, high, minimum):
    """A second crop, repeated image or duplicate timestamp never supplies a vote."""
    best, run, seen = [], [], set()
    for k, (t, chip, value) in enumerate(zip(times, chips, probabilities, strict=True)):
        if not low <= t <= high or not math.isfinite(float(value)) or value < THRESHOLD:
            run, seen = [], set()
            continue
        digest = sha256(chip.tobytes()).digest()
        if run and (not .013 <= t - times[run[-1]] <= .057 or digest in seen):
            run, seen = [], set()
        run.append(k)
        seen.add(digest)
        if len(run) > len(best):
            best = list(run)
    if len(best) >= minimum:
        return dict(times=[round(float(times[k]), 6) for k in best],
                    confidence=round(min(float(probabilities[k]) for k in best), 6))


def touch_chip(image, row):
    """Sample the same 80 x 58 pad as the training reader. It used BGR, unlike panel."""
    import cv2
    import numpy as np

    a = math.radians(row["a"])
    u = .346 * image.width / 80
    c, s = math.cos(a) * u, math.sin(a) * u
    x, y = image.width * row["u"], image.height * row["v"]
    transform = np.float32([[c, -s, x - 39.5*c + 28.5*s], [s, c, y - 39.5*s - 28.5*c]])
    crop = cv2.warpAffine(np.asarray(image), transform, (80, 58),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return cv2.resize(crop, (64, 40), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def isolated(row, rows, center):
    """Exclude another close pad or a strike near the same printed word."""
    x, y = center
    for other in rows:
        if other["i"] == row["i"] or abs(row["q"] - other["q"]) > .60:
            continue
        if other["label"] == row["label"]:
            return False
        delta = math.hypot(x - other["u"], y - other["v"])
        if delta < .185:
            # The ends of slide ribbons may enter a pad crop from the side.
            # Exclude the middle band absolutely. Side overlap also requires
            # a repeat read with both edges masked (see Reader.pad).
            a = math.radians(row["a"])
            across = abs((other["u"]-x)*math.cos(a) + (other["v"]-y)*math.sin(a))
            if not other.get("slide") or across < .12:
                return False
    return math.isfinite(x) and math.isfinite(y)


def compatible(row, signals):
    """A conflicting reading always wins over an inferred late MISS."""
    import r8_review

    trace = row.get("sequence_trace", {})
    if trace.get("touch_conflict") or row.get("rivals") or row.get("outside_frame"):
        return False
    if any(k < 4 and p >= .72 for k, p in zip(trace.get("letter", ()), trace.get("confidence", ()))):
        return False
    return not r8_review.conflict(row, signals, {"grade": "MISS"})


class _PanelGate:
    """A necessary condition only. Never trim evidence used by an actual proposal."""
    reasons = ("outside_window", "frame_gap", "repeated_frame", "possible")

    def __init__(self, times, pixels, low, high, audit):
        import numpy as np

        self.audit = audit
        self.slots = np.arange(len(times))
        self.allowed = np.ones((len(times), 2), bool)
        # Record the furthest check passed by each 3-frame start. Compare
        # complete centre images, not the network's overlapping 9-channel inputs.
        self.windows = np.zeros(max(0, len(times)-2), np.uint8)
        centres = [p.tobytes() for p in pixels]
        for k in range(len(self.windows)):
            a, b, c = times[k:k+3]
            if not (low <= a <= high and low <= b <= high and low <= c <= high):
                continue
            self.windows[k] = 1
            if not (.013 <= b-a <= .057 and .013 <= c-b <= .057):
                continue
            self.windows[k] = 2
            if len(set(centres[k:k+3])) == 3:
                self.windows[k] = 3
        audit["input"] = self.reasons[self.windows.max()] if len(self.windows) else "too_short"

    def record(self, name, scores):
        # Per-sample threshold decisions only. "." was not evaluated, "-"
        # was evaluated but neither colour passed. No pixels or hashes persist.
        text = ["."] * len(self.allowed)
        for slot, (pink, green) in zip(self.slots, scores[:, 1:3] >= THRESHOLD, strict=True):
            text[slot] = "P" if pink else "G" if green else "-"
        self.audit[name] = "".join(text)

    def possible(self, stage, scores):
        """Only a unanimous triplet can survive the remaining pointwise minima."""
        import numpy as np

        flags = np.zeros_like(self.allowed)
        flags[self.slots] = scores[:, 1:3] >= THRESHOLD
        self.allowed &= flags
        runs = self.allowed[:-2] & self.allowed[1:-1] & self.allowed[2:]
        possible = False
        for k, color in enumerate(("pink", "green")):
            accepted = self.windows[runs[:, k]]
            reason = self.reasons[accepted.max()] if len(accepted) else "no_triplet"
            if reason == "possible":
                possible = True
            else:
                self.audit.setdefault(color, stage + "/" + reason)
        return possible


class Reader:
    """Single-pass, local only. Keep compact evidence, never retain full images on the job."""
    def __init__(self, state):
        self.info = dict(group=GROUP, state=state, examined=0, applied=0, hints=0)
        self.nets, self.results = {}, {}
        self.proposals, self.conflicts = {}, {}
        self.anchors = {}
        self.panels = {}
        self._panel_gate = None
        self.directory = location()

    def pair(self, kind, chips):
        import numpy as np

        if kind not in self.nets:
            self.nets[kind] = [network(self.directory, f"{kind}{k}.onnx") for k in (0, 1)]
        a, b = self.nets[kind]
        first = forward(a, kind, chips)
        gate = self._panel_gate
        if gate is not None:
            gate.record(kind+"0", first)
            gate.audit[kind] = "first_only"
            if not gate.possible(kind+"0", first):
                return None
        second = forward(b, kind, chips)
        if gate is not None:
            gate.record(kind+"1", second)
        return np.minimum(first, second)

    def _panel_pair(self, gate, kind, chips):
        self._panel_gate = gate
        try:
            scores = self.pair(kind, chips)
            if scores is not None:
                gate.audit[kind] = "paired"
                if gate.possible(kind+"_pair", scores):
                    return scores
        except Exception:
            gate.audit[kind] = "failed"
            raise
        finally:
            self._panel_gate = None

    def inspect(self, kind, *args):
        if self.info["state"] != "ready":
            return
        try:
            getattr(self, kind)(*args)
            self.info["examined"] += 1
        except (InterruptedError, KeyboardInterrupt):
            raise
        except Exception as exc:
            if "NS_TASK_STOPPED" in str(exc):
                raise
            if kind == "panel" and args and isinstance(args[0], dict) and args[0].get("i") in self.panels:
                self.panels[args[0]["i"]]["failed"] = True
            self.info.update(state="unavailable", error=type(exc).__name__)
            self.results.clear()
            self.proposals.clear()
            self.conflicts.clear()
            self.anchors.clear()
            self.nets.clear()

    def pad(self, job, row, sampler):
        import numpy as np
        import sequence_review as sq

        i, q = row["i"], row["q"]
        if not compatible(row, job["signals"][i]):
            return
        # Decide which views can supply independent evidence before running the nets.
        views = []
        for index, region in enumerate((row, sq._touch(row, False), sq._touch(row, True))):
            center = (region["u"], region["v"])
            if (isolated(row, job["rows"], center)
                    and all(math.dist(center, other) >= 1/640 for _, _, other in views)):
                views.append((index, region, center))
        accepted = []
        for n, (index, region, center) in enumerate(views):
            if len(accepted) + len(views) - n < 2:
                break
            request = dict(region, times=sq._times(q, [k / 30 for k in range(-6, 13)], job["window"]))
            tiles = sampler.frames(job["m"], job["area"], [request], tile_fn=touch_chip)
            times = request["times"]
            chips = np.stack([tiles[i,k] for k in range(len(times))]).transpose(0, 3, 1, 2)
            p = self.pair("late", chips)[:, 1]
            # Ignore a pre-existing word, even if the last two frames are unambiguous.
            if any(t < q+.08 and value > .5 for t, value in zip(times, p)):
                continue
            proof = streak(times, chips, p, q+.12, q+.43, 2)
            if not proof:
                continue
            # Verify that the word is at the pad, not a neighbouring ribbon.
            # Keep two distinct source instants in EACH of two radial views.
            ids = [k for k,t in enumerate(times) if round(float(t),6) in proof["times"]]
            core = chips[ids].copy()
            core[:,:,:,:14] = core[:,:,:,-14:] = 0
            inner = self.pair("late", core)[:,1]
            # Motion at the edge can make two otherwise frozen crops look different.
            # Require a changing centre in both views on the very same adjacent PTS.
            support = {}
            for slot, (k, value) in enumerate(zip(ids, inner)):
                if not math.isfinite(float(value)) or value < THRESHOLD:
                    continue
                t = round(float(times[k]), 6)
                support[t] = (k, float(min(p[k], value)), sha256(core[slot].tobytes()).digest())
            if len(support) < 2:
                continue
            for previous, prior, where in accepted:
                common = sorted(support.keys() & prior.keys())
                for t0, t1 in zip(common, common[1:]):
                    if not .013 <= t1 - t0 <= .057:
                        continue
                    if any(s[t1][0] != s[t0][0] + 1 for s in (support, prior)):
                        continue
                    if len({s[t][2] for t in (t0, t1) for s in (support, prior)}) < 4:
                        continue
                    score = min(s[t][1] for t in (t0, t1) for s in (support, prior))
                    self.results[i] = dict(kind="late", views=[previous,index],
                                           centers=[where,list(map(float,center))],
                                           times=[t0,t1], confidence=round(score,6))
                    return
            accepted.append((index, support, list(map(float, center))))

    def suggest(self, row, prior, fn, *args, audit=None):
        item = fn(*args) if audit is None else fn(*args, audit=audit)
        if isinstance(item, str):
            self.conflicts[row['i']] = item
            if audit is not None:
                audit.update(suggest="conflict", reason=item)
        elif item:
            item.update(times=list(row['times']), prior=dict(prior))
            self.proposals[row['i']] = item
            if audit is not None:
                audit["suggest"] = item["vote"]["source"]
        elif audit is not None:
            audit["suggest"] = "declined"

    def endpoint(self, row, prior, tiles, probabilities, response, span, masked, trace, display='auto'):
        import optical_evidence as evidence
        self.suggest(row, prior, evidence.terminal, self, row, tiles, probabilities,
                     response, span, masked, trace)
        if (display != 'text' and row['i'] not in self.proposals
                and self.results.get(row['i'], {}).get('kind') != 'occlusion'):
            self.suggest(row, prior, evidence.silent_end, self, row, tiles, probabilities,
                         response, span, trace)

    def panel(self, row, tiles, context=None):
        import numpy as np

        i, q = row["i"], row["q"]
        times = row["times"]
        audit = self.panels[i] = dict(context=bool(context), veto="not_run", hue="not_run",
                                      suggest="not_run", resolve="no_proposal")
        pixels = np.stack([np.asarray(tiles[i,k])[:23] for k in range(len(times))])
        gate = _PanelGate(times, pixels, q-.107, q+.385, audit)
        if audit["input"] != "possible":
            return
        chips = pixels.transpose(0,3,1,2)
        x = sequence(chips)
        veto = self._panel_pair(gate, "veto", x)
        if veto is None:
            return
        # Preserve ALL of the original veto-selected samples for both colours,
        # including context outside the proof window. They can veto a proposal.
        keep = np.zeros(len(times), dtype=bool)
        for k in (1, 2):
            for start in range(len(times)-2):
                if veto[start:start+3,k].min() >= THRESHOLD:
                    keep[start:start+3] = True
        if not keep.any():
            return
        gate.slots = np.flatnonzero(keep)
        hue = self._panel_pair(gate, "hue", x[keep])
        if hue is None:
            return
        scores = np.zeros_like(veto)
        scores[keep] = np.minimum(hue, veto[keep])
        found = {}
        for k, key in ((1, "pink"), (2, "green")):
            proof = streak(times, chips, scores[:,k], q-.107, q+.385, 3)
            if proof:
                found[key] = proof
                audit[key] = "proof"
            else:
                audit.setdefault(key, "streak/reset")
        if found and not context:
            audit["suggest"] = "no_context"
        if context and 'pink' in found:
            import optical_evidence as evidence
            prior, span, feedback, rim, hits = context
            self.suggest(row, prior, evidence.pink, row, chips, scores, times, span, feedback, rim, hits,
                         audit=audit)
        if context and set(found) == {'green'}:
            import optical_evidence as evidence
            prior, span, feedback, rim, hits = context
            self.suggest(row, prior, evidence.late_green, row, chips, scores, times, span, feedback, rim, hits,
                         audit=audit)
        if len(found) == 1:
            color, proof = next(iter(found.items()))
            label = "粉色" if color == "pink" else "绿色"
            self.results[i] = dict(proof, kind=color, hint=f"按键有连续{label}反馈，未确认判定等级或归属")

    def tail(self, row, tiles):
        import numpy as np
        import cv2

        i, q, times = row["i"], row["q"], row["times"]
        chips = np.stack([cv2.resize(np.asarray(tile), (108, 48),
                          interpolation=cv2.INTER_AREA)[:,:,::-1] for tile in tiles]).transpose(0,3,1,2)
        # Hints have no scoring authority. Pick a single moving triplet locally;
        # the full native-PTS strip pass above has already checked the grade.
        ticks = np.asarray(times)
        dt = np.diff(ticks)
        valid = (dt >= .013) & (dt <= .057)
        candidates = np.flatnonzero(valid[1:] & valid[:-1] & (ticks[:-2] >= q-.50) & (ticks[2:] <= q+.25)) + 1
        if not len(candidates):
            return
        small = chips[:,:,::3,::3].astype(np.int16)
        delta = np.abs(np.diff(small, axis=0)).mean(axis=(1,2,3))
        energy = np.minimum(delta[candidates-1], delta[candidates])
        if energy.max() < .5:
            return
        # Prefer the most sustained track colour, not the largest hand motion.
        blue, green, red = small[:,0], small[:,1], small[:,2]
        chroma = (np.minimum(red, green)-blue if row["kind"] == "BREAK"
                  else np.minimum(blue, green)-red)
        strength = np.maximum(0, chroma-44).mean(axis=(1,2))
        sustained = np.minimum.reduce([strength[candidates+k] for k in (-1,0,1)])
        rank = sustained if sustained.max() > 0 else energy
        mid = int(candidates[np.argmax(np.where(energy >= .5, rank, -1))])
        part = slice(mid-1, mid+2)
        clip = sequence(chips)[part]
        chips, times = chips[part], times[part]
        rail = self.pair("rail", chips)
        index = 2 if row["kind"] == "BREAK" else 1
        if rail[:,index].min() >= THRESHOLD:
            score = np.minimum(rail[:,index], self.pair("moving", clip)[:,1])
            proof = streak(times, chips, score, q-.50, q+.25, 3)
            if proof:
                self.results[i] = dict(proof, kind="arrow", hint="可见移动星轨，星尾等级仍需确认")
                return
        proof = streak(times, chips, rail[:,3], q-.20, q+.25, 3)
        if proof:
            self.results[i] = dict(proof, kind="occlusion", hint="星尾附近有连续遮挡，暂不能确定等级")

    def finish(self, job):
        """Commit only after both views, clipping and R8. Never bypass ambiguity checks."""
        self.nets.clear()
        info = job.setdefault("sampling", {})["r16"] = self.info
        if info["state"] != "ready":
            for row in job.get("rows", ()):
                if row["i"] in self.panels:
                    row["r16_panel"] = dict(self.panels[row["i"]], resolve="reader_unavailable")
            return
        changes, details, rejected = {}, {}, {}
        if self.proposals or self.conflicts:
            import optical_evidence as evidence
            changes, rejected = evidence.resolve(job, self.proposals, self.conflicts, self.anchors,
                                                 panels=self.panels)
            info['optical_checks'] = dict(proposed=len(self.proposals),
                applied=dict(Counter(v['source'] for v in changes.values())),
                blocked=dict(Counter(rejected.values())))
            self.proposals.clear()
            for row in job['rows']:
                i = row['i']
                if i in changes:
                    vote = changes[i]
                    details[i] = dict(kind=vote['source'], confidence=vote['score'],
                                      times=vote['optical_times'])
                elif i in rejected and job['final'][i]['grade'] == 'UNCERTAIN':
                    details[i] = dict(kind='conflict', reason=rejected[i],
                                      hint='相邻反馈或判定证据冲突，未补判')
        self.anchors.clear()
        for row in job["rows"]:
            i = row["i"]
            proof = self.results.get(i)
            if (i in details or not proof or job["final"][i]["grade"] != "UNCERTAIN" or row.get("outside_frame")
                    or row.get("rivals") or row.get("slide", {}).get("stack_ids")):
                continue
            if proof["kind"] == "late":
                if (not compatible(row, job["signals"][i]) or
                        not all(isolated(row, job["rows"], x) for x in proof["centers"])):
                    continue
                t = proof["times"]
                # The delayed read can be later than every frame in the first pass.
                times = row.get("sample_times") or row["times"]
                nearest = min(range(len(times)), key=lambda k: abs(times[k]-t[-1]))
                changes[i] = dict(noteId=i, grade="MISS", frame=nearest+1, source="r16_late",
                                  score=proof["confidence"], onset=t[0], evidence_time=t[-1],
                                  r16_times=t, touch=True, late_miss=True)
            details[i] = proof
        for row in job["rows"]:
            i = row["i"]
            if i in self.panels:
                audit = row["r16_panel"] = self.panels[i]
                if i in changes:
                    audit["resolve"] = "applied"
                elif i in rejected:
                    audit["resolve"] = rejected[i]
            if row["i"] in details:
                row["r16_review"] = details[row["i"]]
            check = (row.get('sequence_trace') or {}).get('end_check')
            if check and (row['i'] in changes or job['final'].get(row['i'], {}).get('grade') != 'UNCERTAIN'):
                check.pop('local', None)
        job["final"].update(changes)
        info.update(state="complete", applied=len(changes), hints=len(details)-len(changes),
                    evidence=dict(Counter(v["kind"] for v in details.values())))


def start(job, options, profile, fps):
    state = profile["r16"]["state"]
    if not profile["matches_public"]:
        state = "custom_base"
    elif job.get("scene") not in ("handcam", "dual") or options.get("centers") is not None or fps < 18:
        state = "outside_scope"
    return Reader(state)
