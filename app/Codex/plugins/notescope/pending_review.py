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
                "insufficient_frames": "缺少两帧不同的有效画面"}
SAME_KEY_GAP = .115
GRADES = ("CRITICAL_PERFECT", "PERFECT", "GREAT", "GOOD", "MISS", "UNCERTAIN")
OFFSETS = (-0.105, -0.035, 0.025, 0.085, 0.145, 0.215, 0.285, 0.365)
# Keep eight tiles, including two before the early slide banner vanishes
# and a closely spaced pair when a hand first lifts off a TOUCH zone.
TAIL_OFFSETS = (-0.270, -0.210, -0.120, -0.025, 0.070, 0.180, 0.305, 0.455)
TOUCH_OFFSETS = (-0.035, 0.060, 0.155, 0.205, 0.240, 0.280, 0.315, 0.425)
INSTRUCTION = (
    "只看本页局部图。每行一颗，左到右 F1–F8。读出页首 READ 六位数，以 action=submit、code 和 decisions "
    "回传本页全部 noteId。只有两帧看清同一等级且能唯一归属时，填 grade 和两帧的编号 frames。"
    "星尾先查 F1–F3 的提前判定条和等级小字，与同键星头分开。TOUCH 查 F5–F8 手移开时的原字，排除邻键。"
    "普通与绝赞星尾的 PERFECT 都无损，不分大小 P。星星尾灰条 TOO LATE 填 MISS 和 too_late=true。FAST/LATE 单独出现不能定等级。"
    "遮挡、残影、只有特效、相邻音符难区分或看不清均填 UNCERTAIN，省略 frames。"
    "禁止按分数反推。按 next_action 继续到结束。图没显示可重新 show，无法看图用 finish 保留待核。"
)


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
        if other is not None and abs(row["q"] - other["q"]) < SAME_KEY_GAP:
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
            parts = "、".join(f"{OMIT_REASONS[k]} {n} 颗" for k, n in counts.items())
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
            and .005 < u - t <= (.205 if tail else .155))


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
            hashes = [sha256(batch[i, k].tobytes()).hexdigest() for k in range(8)]
            proof = samples[i], hashes
            if not any(_valid_pair(job["window"], "slide" in r, proof, a, b)
                       for b in range(1, 8) for a in range(b)):
                state["omitted"].setdefault("insufficient_frames", []).append(i)
                continue
            chosen.append(r)
            evidence[i] = proof
            for k in range(8):
                tiles[i, k] = batch[i, k]
    if mr.stopped(job):
        raise ValueError("NS_TASK_STOPPED")
    return chosen, tiles, evidence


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
    canvas = Image.new("RGB", (1480, 58+203*len(rows)), "#111827")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default
    draw.text((14, 8), "READ   "+pin, font=font(size=32), fill="#f5e568")
    draw.text((395, 16), "NoteScope    /    Pending notes       F1 - F8    /    relative time in ms",
              font=font(size=20), fill="white")
    notes = []
    for n, r in enumerate(rows):
        i, q = r["i"], r["q"]
        y = 57+n*203
        tail = "slide" in r
        title = f"#{i}      {q:.3f}s      {r['kind']}     {r['label']}     " + ("SLIDE END" if tail else "")
        draw.text((13, y), title, font=font(size=19), fill="#76f6ef")
        notes.append(dict(noteId=i, kind=r["kind"], lane=r["label"], slide_end=tail, q=round(q, 4)))
        if tail:
            notes[-1]["route"]=str(r["slide"].get("start",""))+r["slide"].get("route","")
        for k, t in enumerate(evidence[i][0]):
            tile = tiles[i, k]
            x = 8 + k*183
            canvas.paste(tile, (x, y+26))
            draw.text((x+4, y+169), f"F{k+1}    {(t-q)*1000:+.0f} ms", font=font(size=16),
                      fill="#ffd095" if t < q else "#d1dcea")
    picture = server.picture(canvas)
    # Excluded from session_store snapshots. Resuming requires a newly drawn page.
    job["_pending_page"] = dict(code=pin, evidence=evidence, cursor=start)
    return dict(state="pending_review", review_id=job["id"], next_action="notescope_pending",
                action="submit", notes=notes, ai_review=summary(job), instruction=INSTRUCTION), picture


def _shared_frames(t, u, other):
    """Use the same time margin within a page and across submitted pages."""
    return t <= other["evidence_time"] + .045 and other["onset"] <= u + .045


def read_vote(job, row, item, evidence):
    """Validate the two cited source frames and chart ownership before accepting a reading."""
    import neural

    if set(item) - {"noteId", "grade", "frames", "direction", "too_late"}:
        raise ValueError("复核只接收本页编号、判定、帧号、快慢或 TOO LATE。")
    i, g, q = row["i"], item.get("grade"), row["q"]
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
    touch = row["kind"] == "TOUCH"
    early = (tail and t < q-.19 and q-.37 <= t and u < q+.02 and
             item.get("direction") == "FAST" and g in ("GREAT","GOOD") and
             not row["slide"].get("stack_ids") and row["slide"].get("shape") == "normal")
    end = .55 if tail else .43 if g=="MISS" else .33 if touch else .27
    if not early and not q-.19 <= t <= q+end:
        return None, "outside_feedback_window"
    if tail and g=="MISS" and t<q-.04:
        return None, "premature_miss"
    if touch and g in ("GREAT","GOOD") and t>q+.21:
        if any(o["i"]!=i and o.get("kind")=="TOUCH" and o["label"]==row["label"] and
               t-.22<o["q"]<=u+.075 for o in job["rows"]):
            return None, "same_key_overlap"
    if not tail and row["kind"] == "TAP" and g == "MISS" and t < q+0.060:
        return None, "premature_miss"
    # A single word must not be attached to two adjacent notes, including a
    # previously confirmed note or a decision from another page.
    for other in job["rows"]:
        if other["i"] == i or other["label"] != row["label"] or abs(other["q"]-q) > 0.8:
            continue
        other_v = job["final"][other["i"]]
        onset = other_v.get("onset")
        if onset is not None and other_v["grade"] == g and t-0.096 <= onset <= u+0.060:
            return None, "already_assigned"
        if (other_v.get("source") == "ai_pending" and onset is not None and
                other_v.get("evidence_time") is not None and _shared_frames(t, u, other_v)):
            return None, "shared_evidence"
        if ("slide" in other) == tail:
            delta = other["q"]-q
            if (abs(delta) < SAME_KEY_GAP or 0 < delta <= t-q+0.040 or
                    (delta < 0 and t-other["q"] < 0.135)):
                return None, "same_key_overlap"
    stamps = neural.evidence_times(row)
    k = min(range(len(stamps)), key=lambda n: abs(stamps[n]-u))
    v = dict(noteId=i, grade=g, source="ai_pending", frame=k+1, onset=t, evidence_time=u,
             evidence_frames=pair, ai_times=[t, u], prior_reason=job["final"][i].get("reason", ""))
    if tail:
        v["slide_text"] = "TOO LATE" if late else g
    if "direction" in item:
        v["direction"] = item["direction"]
    return v, None


def submit(job, args):
    import neural
    import calibrate

    page = job.get("_pending_page")
    state = job["pending_review"]
    if (not page or page["cursor"] != state["cursor"] or args.get("code") != page["code"]):
        raise ValueError("请读取本页 READ 六位数。页面过期时用 show 重新查看当前页。")
    inputs = args.get("decisions")
    allowed = set(page["evidence"])
    if (not isinstance(inputs, list) or len(inputs) != len(allowed) or
            any(not isinstance(d, dict) or type(d.get("noteId")) is not int for d in inputs) or
            {d["noteId"] for d in inputs} != allowed or
            any(i not in job["pending"] or job["final"][i]["grade"] != "UNCERTAIN" for i in allowed)):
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
    losses = 0
    for i in allowed - set(rejected):
        vote = votes[i]
        next_job["pending"].remove(i)
        next_job["final"][i] = vote
        neural.record(next_job, rows[i])
        losses += int(calibrate.row_loss(rows[i], vote["grade"]))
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
