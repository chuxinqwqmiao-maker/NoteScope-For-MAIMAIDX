# SPDX-License-Identifier: MIT
"""Optional visual review of unresolved test rows in the current conversation.

The local first pass never receives decisions from a model provider. Only this
MCP step can display note crops and accept image-bound, partial corrections.
"""
from collections import Counter
from hashlib import sha256
import secrets

from PIL import Image, ImageDraw, ImageFont

COUNT = 4
MAX_PENDING_PERCENT = 8
RATE_REASON = "pending_rate_exceeded"
OMIT_REASONS = {"outside_frame": "判定中心出画", "same_key_overlap": "同位置判定过密",
                "insufficient_frames": "缺少两帧不同的有效画面",
                "no_eligible_pair": "有效帧不在判定时段或与邻近判定冲突"}
SAME_KEY_GAP = .115
GRADES = ("CRITICAL_PERFECT", "PERFECT", "GREAT", "GOOD", "MISS", "UNCERTAIN")
OFFSETS = (-0.105, -0.035, 0.025, 0.085, 0.145, 0.215, 0.285, 0.365)
# Keep eight tiles, including two before the early slide banner vanishes
# and a closely spaced pair when a hand first lifts off a TOUCH zone.
TAIL_OFFSETS = (-0.270, -0.210, -0.120, -0.025, 0.070, 0.180, 0.305, 0.455)
TOUCH_OFFSETS = (-0.035, 0.060, 0.155, 0.205, 0.240, 0.280, 0.315, 0.425)


def _instruction(rows):
    text = ("只看本页，每颗两行，上 F1–F4 下 F5–F8。用 action=submit、code=图中 READ 六位数及 decisions 提交全页。"
            "每颗填 noteId、grade。仅当两帧同级且唯一归属，填 frames=[早帧号,晚帧号]。"
            "遮挡、残影、特效、仅 FAST/LATE、邻键混淆或看不清均填 UNCERTAIN，省略 frames。禁止按分数反推。")
    if any("slide" in r for r in rows):
        text += ("星尾先看 F1–F3 提前条和等级小字，排除同键星头。普通和绝赞尾的 PERFECT 均无损，不分大小 P。"
                 "灰条 TOO LATE 填 MISS 和 too_late=true。")
    if any(r["kind"] == "TOUCH" for r in rows):
        text += "TOUCH 查 F5–F8 手移开后的原字，排除邻键。"
    return text + "按 next_action 继续。缺图可 show，无法看图用 finish 保留待核。"


def register(server):
    f = server.field
    decision = f("object", additionalProperties=False, required=["noteId", "grade"], properties=dict(
        noteId=f("integer", minimum=1), grade=f("string", enum=list(GRADES)),
        frames=f("array", "两张清晰的证据帧，按时间顺序填 1 至 8", minItems=2, maxItems=2,
                 items=f("integer", minimum=1, maximum=8)),
        direction=f("string", "可见的快慢", enum=["FAST", "LATE"]),
        too_late=f("boolean", "仅星星尾清晰显示 TOO LATE 时填 true")))
    server.tools.append(server.tool(
        "pending", "只在返回 pending_args 时调用。首轮待核率超过 8% 自动跳过并导出。show 取局部关键帧，submit 提交整页并取下一页。"
        "看不到图片、用户拒绝复核或要求跳过时用 finish，余下保留待核。不要重跑 test。",
        ["review_id", "action"], review_id=f("string", "本轮 review_id"),
        action=f("string", enum=["show", "submit", "finish"]),
        code=f("string", "本页图里 READ 后的六位数字"),
        decisions=f("array", "本页逐颗结论", minItems=1, maxItems=COUNT, items=decision)))
    test = next(t for t in server.tools if t["name"] == "notescope_test")
    test["inputSchema"]["properties"]["ai_review"] = f(
        "boolean", "默认开启。首轮待核率不超过 8% 时，仅对待核音符返回局部关键帧给当前对话复核。用户要求纯本地判定时传 false。", default=True)
    test["description"] = (
        "/ns test。校时后传 test_args，按需合入 audio_args 和任务计量编号。仅 NS_TEST_ARGUMENTS 可在原轮更正。"
        "先在本机判定。待核率超过 8% 时跳过 AI，直接导出并告知用户原因。若 next_action=notescope_pending，用 pending_args 看待核图并复核。"
        "收到 render_args 后只用 notescope_render 预览和正式导出，完成后交付 viewer。失败报原错和任务号，不另做 HTML 或视频。禁止注入结算、手填事件或入库。")


def begin(job, enabled):
    if type(enabled) is not bool:
        raise ValueError("ai_review 必须是布尔值。")
    queue = [r["i"] for r in job["rows"] if r["i"] in job["pending"]]
    if len(queue) != len(job["pending"]) or len(set(queue)) != len(queue):
        raise ValueError("待核清单与谱面不一致。")
    job["pending_review"] = dict(enabled=enabled, ids=queue, cursor=0, applied=0, lost=0, pages=0,
                                 state=("awaiting" if queue else "complete") if enabled else "disabled")
    enforce_limit(job)


def _remaining(state):
    """Keep the first-pass denominator and the number of real submissions immutable here."""
    omitted = {i for group in state.get("omitted", {}).values() for i in group}
    return [i for i in state["ids"] if i not in omitted][state["cursor"]:]


def _close_if_empty(state):
    if not _remaining(state):
        state["state"] = "complete" if state["cursor"] else "skipped"


def _screen(job, state):
    """Remove only notes that read_vote unconditionally refuses, including on old snapshots."""
    if "omitted" in state:
        return
    queued = set(state["ids"][state["cursor"]:])
    outside, overlap, last = set(), set(), {}
    for row in job["rows"]:  # make_rows orders by judgement time, not by note ID.
        if row.get("outside_frame"):
            outside.add(row["i"])
        if "label" not in row or "q" not in row:
            continue
        lane = (row["label"], "slide" in row)
        other = last.get(lane)
        if other is not None and round(abs(row["q"] - other["q"]), 9) < SAME_KEY_GAP:
            overlap.update((row["i"], other["i"]))
        last[lane] = row
    omitted = {}
    for reason, ids in (("outside_frame", outside), ("same_key_overlap", overlap - outside)):
        if queued & ids:
            omitted[reason] = sorted(queued & ids)
    state["omitted"] = omitted
    _close_if_empty(state)


def enforce_limit(job):
    """Use the original queue even after resuming a partially reviewed task."""
    s = job.get("pending_review")
    if not s or s["state"] not in ("awaiting", "disabled"):
        return
    total, count = len(job["rows"]), len(s["ids"])
    if not total or count * 100 <= MAX_PENDING_PERCENT * total:
        if s["state"] == "awaiting":
            _screen(job, s)
        return
    # No crop, review prompt, retry or new decision for an over-limit queue.
    if s["state"] == "awaiting":
        s.update(state="skipped", enabled=False, reason=RATE_REASON)
    job.pop("_pending_page", None)


def summary(job):
    s = job.get("pending_review")
    if not s:
        return None
    enforce_limit(job)
    total, count = len(job["rows"]), len(s["ids"])
    out = dict(state=s["state"], enabled=s["enabled"], initial=count, reviewed=s["cursor"],
               applied=s["applied"], losses=s["lost"], pages=s["pages"],
               unreviewed=count-s["cursor"], remaining=len(job["pending"]),
               total=total, limit_percent=MAX_PENDING_PERCENT,
               initial_percent=round(100 * count / total, 6) if total else None)
    if s.get("reason") == RATE_REASON:
        rate = f"{100 * count / total:.2f}%"
        if rate == f"{MAX_PENDING_PERCENT}.00%":
            rate = f"略高于 {MAX_PENDING_PERCENT}%"
        step = "后续 AI 复核" if s["cursor"] else "AI 复核"
        out.update(reason=RATE_REASON, notice=(
            f"首轮 {count}/{total} 颗待核（{rate}），超过 {MAX_PENDING_PERCENT}% 上限。"
            f"为节省 token，已跳过{step}。剩余待核保留，不计入已确认掉分。建议检查取景和校时。"))
    elif s.get("omitted"):
        counts = {reason: len(ids) for reason, ids in s["omitted"].items()}
        out.update(not_sent=sum(counts.values()), not_sent_reasons=counts)
        if s["state"] != "awaiting":
            parts = "、".join(f"{OMIT_REASONS.get(k, '证据不足')} {n} 颗" for k, n in counts.items())
            out["notice"] = f"有 {out['not_sent']} 颗无法可靠复核，未发送给 AI，仍保留待核（{parts}）。"
    return out


def delivery_notice(out):
    """Trim the MCP reply only. The saved project and viewer keep all note IDs."""
    review = out.get("model_review") or {}
    if review.get("mode") != "test":
        return
    ids = review.get("uncertain") or []
    if len(ids) > 16:
        out["model_review"] = dict(review, uncertain=ids[:16], uncertain_count=len(ids),
                                   uncertain_truncated=True)
    notice = (review.get("ai_review") or {}).get("notice")
    if notice:
        out["notice"] = notice
        if review["ai_review"].get("reason") == RATE_REASON:
            out["instruction"] += " 答复务必告知 notice 中的首轮待核数、比例和跳过 AI 复核的原因。不要另行补判。"
        else:
            out["instruction"] += " 说明 notice 中未发送复核的数量和原因。不要另行补判。"


def awaiting(job):
    enforce_limit(job)
    return (job.get("pending_review") or {}).get("state") == "awaiting"


def result(job, data=None):
    import neural

    if data is None:
        data, _ = neural.response(job)
    s = job["pending_review"]
    if "render_args" in data:
        s["render"] = data.pop("render_args")
    data.update(job.get("destination", {}))
    data["ai_review"] = summary(job)
    data["task_id"] = job.get("task_id")
    data["review_id"] = job["id"]
    if awaiting(job):
        data.update(state="pending_review", next_action="notescope_pending",
                    pending_args=dict(review_id=job["id"], action="show"),
                    instruction="首轮结束。用 pending_args 调 notescope_pending 获取剩余待核音符的局部关键帧。"
                    "若不支持图片，传 action=finish 保留待核。请勿重跑首轮或提前导出。")
        data["notice"] = "首轮覆盖率仅表示已有判定的比例。结果以复核完成后为准。"
    else:
        data.update(state="done", next_action="notescope_render",
                    render_args=dict(s["render"], review_id=job["id"]),
                    instruction="沿用 render_args，先传 preview=true。预览确认后沿用返回的 output_dir 并改 preview=false。"
                    "若有 output_notice，请说明实际保存位置。"
                    "只用 notescope_render 和 notescope_status，交付正式导出的 viewer。失败报告任务号和原错，不另做 HTML 或视频。分别报告本地补判、AI 补判和剩余待核数，未核实的音符不计掉分。")
        if job.get("destination"):
            data["render_args"]["output_dir"] = job["destination"]["output_dir"]
        data.pop("pending_args", None)
        if data["ai_review"].get("reason") == RATE_REASON:
            data["notice"] = data["ai_review"]["notice"] + (
                "至少一半音符待核，无法可靠估算达成率，未检出掉分不代表全准。" if data.get("low_coverage") else "")
            data["instruction"] += " 向用户说明 notice 中的原因。禁止再取待核图或另行复核。"
        elif data["ai_review"].get("notice"):
            data["notice"] = (data.get("notice") or "") + data["ai_review"]["notice"]
    return data, None


def capture(job, rows):
    """Reuse source timestamps and the calibrated playfield. Keep one page in RAM."""
    import timeline_frames
    import model_review as mr

    low, high = job["window"]
    batches = []
    for r in rows:
        offsets = TOUCH_OFFSETS if r.get("kind")=="TOUCH" else OFFSETS
        if "slide" in r:
            options=r["slide"]
            offsets = (TAIL_OFFSETS if options.get("shape")=="normal" and not options.get("stack_ids")
                       else (-.165, -.080, .010, .090, .180, .265, .365, .475))
        times = [min(high-0.001, max(low, r["q"]+dt)) for dt in offsets]
        item = dict(r, times=times)
        if not batches or r["q"]-batches[-1][0]["q"] > 1.4:
            batches.append([])
        batches[-1].append(item)
    tiles = {}
    samples = {}
    for batch in batches:
        if mr.stopped(job):
            raise ValueError("NS_TASK_STOPPED")
        local = dict(job, rows=batch, temporal_models={}, _motion_cache=job.setdefault("_motion_cache", {}))
        with timeline_frames.Sampler(local, mr) as reader:
            tiles.update(reader.frames(job["m"], job["area"], batch, single_pass=True))
        for r in batch:
            samples[r["i"]] = r["times"]
    return samples, tiles


def _valid_pair(window, tail, evidence, a, b):
    times, hashes = evidence
    t, u = times[a], times[b]
    return (window[0] <= t < u < window[1] and hashes[a] != hashes[b]
            and .005 < round(u - t, 9) <= (.205 if tail else .155))


def _proof(times, tiles, i):
    # Motion on the very rim of a crop (e.g. a neighbouring effect) cannot
    # make an otherwise identical pair of source images independent.
    hashes = []
    for k in range(8):
        tile = tiles[i, k]
        w, h = tile.size
        rim = min(3, min(w, h) // 40)
        core = tile.crop((rim, rim, w-rim, h-rim))
        hashes.append(sha256(core.tobytes()).digest())
    return times, hashes


def _claimed_times(row, vote, mark):
    """Only the selected detector frames are occupied, never its full search window."""
    import neural

    if not vote or vote["grade"] == "UNCERTAIN" or vote.get("source") == "ai_pending":
        return ()
    event = (mark or {}).get("event", {})
    used = [vote.get("onset"), vote.get("evidence_time")]
    if event.get("grade") == vote["grade"]:
        used.extend([event.get("t"), event.get("evidence_time")])
    # R8 and late R16 work on another timeline. Their 'frame' is a
    # nearest index for display, not proof that this model frame was used.
    source = vote.get("source")
    field = {"r8_g11": "r8_times", "r16_late": "r16_times",
             "detector": "detector_times", "delayed": "detector_times"}.get(source)
    actual = vote.get(field) if field else None
    if isinstance(actual, (list, tuple)) and actual:
        used.extend(actual)
    elif "times" in row or "sample_times" in row:
        stamps = neural.evidence_times(row)
        indices = [] if vote.get("evidence_time") is not None else [vote.get("frame")]
        for key in ("track", "color_track"):
            if isinstance(vote.get(key), (tuple, list)):
                indices.extend(vote[key])
        for k in indices:
            if type(k) is int and 1 <= k <= len(stamps):
                used.append(stamps[k-1])
        # The legacy three-frame detector required two after-contact
        # observations. Only infer the pair when both are unambiguous.
        if source == "detector" and len(stamps) == 3:
            after = [s for s in stamps if s > row["q"]]
            if len(after) == 2 and vote.get("onset") == min(after):
                used.extend(after)
    return tuple(dict.fromkeys(t for t in used if type(t) in (int, float)))


def _neighbours(job, row):
    neighbours = []
    for other in job["rows"]:
        i = other["i"]
        if i == row["i"] or other["label"] != row["label"] or round(abs(other["q"] - row["q"]), 9) > .8:
            continue
        vote = job["final"].get(i)
        stamps = ()
        if row.get("rect") and tuple(row["rect"]) == tuple(other.get("rect") or ()):
            stamps = _claimed_times(other, vote, job.get("marks", {}).get(i))
        neighbours.append((other, vote, stamps))
    return neighbours


def _omit_reason(job, row, proof):
    """Skip a page slot only when every possible reading would be refused.

    FAST is the only direction that can admit an extra pair (early slide).
    No grade is assigned or ranked. Submission rechecks the current neighbours.
    """
    neighbours = _neighbours(job, row)
    reason = "insufficient_frames"
    for b in range(1, 8):
        for a in range(b):
            if not _valid_pair(job["window"], "slide" in row, proof, a, b):
                continue
            t, u = proof[0][a], proof[0][b]
            for grade in GRADES:
                if grade == "UNCERTAIN":
                    continue
                direction = "FAST" if grade in ("GREAT", "GOOD") else None
                if _conflict(row, neighbours, t, u, grade, direction) is None:
                    return None
            reason = "no_eligible_pair"
    return reason


def _page(job, state):
    """Fill gaps locally. A retained row must never count as an AI submission."""
    import model_review as mr

    queue = _remaining(state)
    indices = {r["i"]: r for r in job["rows"]}
    chosen, tiles, evidence = [], {}, {}
    offset = 0
    while len(chosen) < COUNT and offset < len(queue):
        if mr.stopped(job):
            raise ValueError("NS_TASK_STOPPED")
        ids = queue[offset:offset + COUNT - len(chosen)]
        offset += len(ids)
        if any(i not in indices or i not in job["pending"] for i in ids):
            raise ValueError("待核页已变化，请核对当前任务。")
        rows = [indices[i] for i in ids]
        samples, batch = capture(job, rows)
        for r in rows:
            i = r["i"]
            proof = _proof(samples[i], batch, i)
            reason = _omit_reason(job, r, proof)
            if reason:
                state["omitted"].setdefault(reason, []).append(i)
                continue
            chosen.append(r)
            evidence[i] = proof
            for k in range(8):
                tiles[i, k] = batch[i, k]
    if mr.stopped(job):
        raise ValueError("NS_TASK_STOPPED")
    return chosen, tiles, evidence


def _panel(rows, tiles, evidence, pin):
    """Fit four full-resolution rows below the transport's resize limit.

    The 180 x 140 samples have no captions or borders painted on top of them.
    The narrow left column identifies each note even on a mixed page.
    """
    canvas = Image.new("RGB", (800, 32 + 320 * len(rows)), "#111827")
    draw = ImageDraw.Draw(canvas)
    fonts = {}

    def label(x, y, text, size, color, width):
        for n in range(size, 8, -1):
            if n not in fonts:
                fonts[n] = ImageFont.load_default(size=n)
            font = fonts[n]
            if draw.textlength(text, font=font) <= width:
                break
        draw.text((x, y), text, font=font, fill=color, anchor="mm")

    label(99, 15, "READ  " + pin, 26, "#ffe675", 192)
    label(515, 15, "NoteScope   /   F1 - F8    -    time relative to each note (ms)", 18, "#dce7fc", 543)
    notes = []
    for n, r in enumerate(rows):
        i, q = r["i"], r["q"]
        tail = "slide" in r
        y = 32 + n * 320
        draw.rectangle((0, y, 799, y + 319), fill="#1c2d42" if n % 2 == 0 else "#142236")
        label(32, y + 32, f"#{i}", 19, "#7af6ec", 60)
        label(32, y + 80, r["kind"], 16, "white", 60)
        if tail:
            label(32, y + 105, "TAIL", 14, "#ffd095", 60)
        label(32, y + 148, "LANE", 12, "#c1d3e8", 60)
        label(32, y + 173, str(r["label"]), 22, "#dce7fc", 60)
        label(32, y + 237, f"#{i}", 19, "#7af6ec", 60)
        label(32, y + 280, f"{q:.3f}s", 14, "#c1d3e8", 60)
        notes.append(dict(noteId=i, kind=r["kind"], lane=r["label"], slide_end=tail, q=round(q, 4)))
        if tail:
            notes[-1]["route"] = str(r["slide"].get("start", "")) + r["slide"].get("route", "")
        for k, t in enumerate(evidence[i][0]):
            x = 64 + 184*(k % 4)
            top = y + 160*(k // 4)
            label(x+90, top+8, f"F{k+1}    {(t-q)*1000:+.0f} ms", 15,
                  "#ffd095" if t < q else "#d1dcea", 178)
            canvas.paste(tiles[i, k], (x, top+16))
    return canvas, notes


def show(job):
    import server

    if not awaiting(job):
        raise ValueError("本轮已结束或跳过待核复核。")
    state = job["pending_review"]
    start = state["cursor"]
    job.pop("_pending_page", None)
    rows, tiles, evidence = _page(job, state)
    if not rows:
        _close_if_empty(state)
        return result(job)
    pin = str(100000 + secrets.randbelow(900000))
    canvas, notes = _panel(rows, tiles, evidence, pin)
    picture = server.picture(canvas)
    # Excluded from session_store snapshots. Resuming requires a newly drawn page.
    job["_pending_page"] = dict(code=pin, evidence=evidence, cursor=start)
    return dict(state="pending_review", review_id=job["id"], next_action="notescope_pending",
                action="submit", notes=notes, ai_review=summary(job), instruction=_instruction(rows)), picture


def _shared_frames(t, u, other):
    """Use the same time margin within a page and across submitted pages."""
    return round(t-other["evidence_time"], 9) <= .045 and round(other["onset"]-u, 9) <= .045


def _conflict(row, neighbours, t, u, g, direction):
    """Check timing, ownership and previously accepted evidence for one reading."""
    q = row["q"]
    tail = "slide" in row
    touch = row["kind"] == "TOUCH"
    # Source PTS are fractional seconds. Compare relative intervals at
    # nanosecond precision so the same frames survive a timeline shift.
    dt = round(t - q, 9)
    early = (tail and -.37 <= dt < -.19 and round(u-q, 9) < .02 and
             direction == "FAST" and g in ("GREAT","GOOD") and
             not row["slide"].get("stack_ids") and row["slide"].get("shape") == "normal")
    end = .55 if tail else .43 if g=="MISS" else .33 if touch else .27
    if not early and not -.19 <= dt <= end:
        return "outside_feedback_window"
    if tail and g=="MISS" and dt < -.04:
        return "premature_miss"
    if touch and g in ("GREAT", "GOOD") and dt > .21:
        if any(o.get("kind") == "TOUCH" and round(t-o["q"], 9) < .22 and round(o["q"]-u, 9) <= .075 for o, _, _ in neighbours):
            return "same_key_overlap"
    if not tail and row["kind"] == "TAP" and g == "MISS" and dt < .060:
        return "premature_miss"
    # A single word must not be attached to two adjacent notes, including a
    # previously confirmed note or a decision from another page.
    for other, other_v, occupied in neighbours:
        if other_v is None:
            return "same_key_overlap"
        onset = other_v.get("onset")
        end_time = other_v.get("evidence_time")
        paired = other_v.get("source") == "ai_pending" and onset is not None and end_time is not None
        if paired and _shared_frames(t, u, other_v):
            return "shared_evidence"
        # A previous page with two recorded frames gets the same separation
        # checks as this page. An onset alone still needs the 96 ms guard.
        identified = paired and other_v.get("ai_times") == [onset, end_time] and end_time > onset
        if occupied:
            # Reusing one frame of the same word, or both frames of the
            # same physical track with another reading, is not fresh proof.
            hits = sum(any(round(abs(x-s), 9) <= .001 for s in occupied) for x in (t,u))
            if hits == 2 or (hits and other_v["grade"] == g):
                return "shared_evidence"
        if other_v["grade"] == g:
            if not identified and onset is not None and round(t-onset, 9) <= .096 and round(onset-u, 9) <= .060:
                return "already_assigned"
        if ("slide" in other) == tail:
            delta = round(other["q"]-q, 9)
            if (abs(delta) < SAME_KEY_GAP or (delta > 0 and round(other["q"]-t, 9) <= .040) or
                    (delta < 0 and round(t-other["q"], 9) < .135)):
                return "same_key_overlap"
    return None


def read_vote(job, row, item, evidence):
    """Validate the two cited source frames and chart ownership before accepting a reading."""
    import neural

    if set(item) - {"noteId", "grade", "frames", "direction", "too_late"}:
        raise ValueError("复核只接收本页编号、判定、帧号、快慢或 TOO LATE。")
    i, g = row["i"], item.get("grade")
    if g not in GRADES:
        raise ValueError("不支持的判定等级。")
    if row.get("outside_frame") and g!="UNCERTAIN":
        return None, "outside_frame"
    if g == "UNCERTAIN":
        if set(item) != {"noteId", "grade"}:
            raise ValueError("待核请只填 noteId 和 UNCERTAIN。")
        return None, "unclear"
    pair = item.get("frames")
    if not (isinstance(pair, list) and len(pair) == 2 and all(type(k) is int for k in pair)
            and 1 <= pair[0] < pair[1] <= 8):
        raise ValueError("每个可辨认的等级都要提供两个不同帧号，按 F1 至 F8 的先后顺序填写。")
    tail = "slide" in row
    late = item.get("too_late", False)
    if type(late) is not bool or late and (not tail or g != "MISS"):
        raise ValueError("TOO LATE 仅用于星星尾的 MISS。")
    if "direction" in item and (item["direction"] not in ("FAST", "LATE") or
                                g not in ("PERFECT", "GREAT", "GOOD")):
        raise ValueError("该判定的快慢标记无效。")
    a, b = (k-1 for k in pair)
    if not _valid_pair(job["window"], tail, evidence, a, b):
        return None, "insufficient_frames"
    t, u = evidence[0][a], evidence[0][b]
    reason = _conflict(row, _neighbours(job, row), t, u, g, item.get("direction"))
    if reason:
        return None, reason
    stamps = neural.evidence_times(row)
    k = min(range(len(stamps)), key=lambda n: abs(stamps[n]-u))
    v = dict(noteId=i, grade=g, source="ai_pending", frame=k+1, onset=t, evidence_time=u,
             evidence_frames=pair, ai_times=[t, u], prior_reason=job["final"][i].get("reason", ""))
    if tail:
        v["slide_text"] = "TOO LATE" if late else g
    if "direction" in item:
        v["direction"] = item["direction"]
    return v, None


def _duplicate_loss(left, right):
    """Match the exporter's duplicate rule before accepting a new AI loss.

    A submitted page has neither detector restart proof nor stack confirmation.
    Compare the actual marked regions and onsets, including across page boundaries.
    """
    import sight

    a, b = left["event"], right["event"]
    return (left["rect"] == right["rect"] and a["grade"] == b["grade"]
            and sight.duplicate_time(a["t"], b["t"])
            and (not a.get("direction") or not b.get("direction") or a["direction"] == b["direction"]))


def _protect_marks(job, next_job, votes, rejected):
    """Keep committed history. If two new claims collide, accept neither."""
    fresh = {i: next_job["marks"][i] for i in votes
             if i not in rejected and i in next_job["marks"]}
    conflicts = set()
    for i, mark in fresh.items():
        if any(_duplicate_loss(mark, old) for old in job["marks"].values()):
            conflicts.add(i)
        for j, other in fresh.items():
            if i < j and _duplicate_loss(mark, other):
                conflicts.update((i, j))
    for i in conflicts:
        rejected[i] = "shared_evidence"
        next_job["pending"].add(i)
        next_job["final"][i] = job["final"][i]
        next_job["marks"].pop(i)
    return len(fresh) - len(conflicts)


def submit(job, args):
    import neural

    page = job.get("_pending_page")
    state = job["pending_review"]
    if (not page or page["cursor"] != state["cursor"] or args.get("code") != page["code"]):
        raise ValueError("请读取本页 READ 六位数。页面过期时用 show 重新查看当前页。")
    inputs = args.get("decisions")
    allowed = set(page["evidence"])
    if (not isinstance(inputs, list) or len(inputs) != len(allowed) or
            any(not isinstance(d, dict) or type(d.get("noteId")) is not int for d in inputs) or
            {d["noteId"] for d in inputs} != allowed or
            any(i not in job["pending"] or i in job["marks"] or
                job["final"][i]["grade"] != "UNCERTAIN" for i in allowed)):
        raise ValueError("请仅提交当前图的全部编号，每颗一次。不能修改已有判定。")
    rows = {r["i"]: r for r in job["rows"] if r["i"] in allowed}
    votes = {}
    rejected = {}
    for item in inputs:
        i = item["noteId"]
        v, reason = read_vote(job, rows[i], item, page["evidence"][i])
        if reason:
            rejected[i] = reason
        else:
            votes[i] = v
    for i, v in votes.items():
        for j, other in votes.items():
            if i >= j or rows[i]["label"] != rows[j]["label"]:
                continue
            if _shared_frames(v["onset"], v["evidence_time"], other):
                rejected[i] = rejected[j] = "shared_evidence"
    # Build the complete next state before changing any live result.
    next_job = dict(job, pending=job["pending"].copy(), marks=job["marks"].copy(),
                    final=job["final"].copy())
    for i in allowed - set(rejected):
        vote = votes[i]
        next_job["pending"].remove(i)
        next_job["final"][i] = vote
        neural.record(next_job, rows[i])
    losses = _protect_marks(job, next_job, votes, rejected)
    if job.get("stop_file"):
        import model_review as mr
        if mr.stopped(job):
            raise ValueError("NS_TASK_STOPPED")
    job.update({k:next_job[k] for k in ("pending", "marks", "final")})
    for i in allowed:
        rows[i]["ai_review"] = dict(state="retained", reason=rejected[i]) if i in rejected else dict(state="applied")
    state["cursor"] += len(allowed)
    state["pages"] += 1
    state["applied"] += len(allowed)-len(rejected)
    state["lost"] += losses
    job.pop("_pending_page")
    _close_if_empty(state)
    return dict(applied=sorted(allowed-set(rejected)), retained=dict(Counter(rejected.values())))


def handle(args):
    import model_review as mr

    job = mr.get(args.get("review_id"))
    if (job["mode_name"] != "test" or not awaiting(job) or job.get("completed")
            or job.get("export_job") or mr.stopped(job)):
        raise ValueError("当前任务没有待复核页或已停止，不能追加判定。")
    action = args.get("action")
    if action not in ("show", "submit", "finish"):
        raise ValueError("请选择 show、submit 或 finish。")
    fields = {"review_id", "action"}
    if action == "submit":
        fields |= {"code", "decisions"}
    if set(args)-fields:
        raise ValueError("该操作不接受额外参数。")
    if action == "finish":
        job.pop("_pending_page", None)
        job["pending_review"]["state"] = "skipped"
        return result(job)
    cursor = job["pending_review"]["cursor"]
    try:
        batch = submit(job, args) if action == "submit" else None
    except ValueError as exc:
        if (action == "submit" and awaiting(job) and not mr.stopped(job)
                and job["pending_review"]["cursor"] == cursor):
            exc.notescope_replay = dict(review_id=job["id"], action="show")
        raise
    if awaiting(job):
        try:
            data, picture = show(job)
        except Exception as exc:
            if mr.stopped(job) or "NS_TASK_STOPPED" in str(exc):
                raise
            # A bad video frame must not erase any previously accepted page.
            job.pop("_pending_page", None)
            job["pending_review"]["state"] = "unavailable"
            data, picture = result(job)
            data["warning"] = "局部关键帧不可用，未复核部分仍待核。"+type(exc).__name__
    else:
        data, picture = result(job)
    if batch:
        data["last_page"] = batch
    return data, picture
