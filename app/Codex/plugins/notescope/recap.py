"""Build the self-contained review page from the exact events in an export.

Everything here is downstream of scoring. No path back to the model or library.
"""
from __future__ import annotations

import base64
from collections import Counter
from itertools import groupby
import json
from math import isfinite

import core


def _tail(note):
    return note["type"] == "slide" or note.get("part") == "滑尾"


def _slide_pattern(note):
    slide = note.get("slide") or {}
    code = (slide.get("route") or "")[:1]
    if code == "w" or slide.get("shape") == "wifi":
        return "扇形星星"
    if code in ("s", "z"):
        return "S / Z 星星"
    if code in ("v", "V"):
        return "折线星星"
    if code in ("<", ">", "^"):
        return "弧线星星"
    if code in ("p", "q"):
        return "绕圈星星"
    return "直线星星" if code == "-" else "星星"


def _even(delta, base):
    # A bound on drift around a single interval prevents a gradual accelerando
    # or an uneven pair from being called a trill.
    return 0.008 < delta <= 0.240001 and abs(delta - base) <= max(.004, .11 * base)


def _key_patterns(beats, label):
    """Classify attacks by chart order. A group can span the 8 -> 1 boundary."""
    def spacing(i):
        return beats[i][0] - beats[i - 1][0]

    def lanes(i):
        return beats[i][1]

    def paint(first, last, name, priority, extra=""):
        sample = ["+".join(str(n) for n in sorted(lanes(j))) for j in range(first, min(first+6,last))]
        example = " → ".join(sample) + (" …" if last - first > 6 else "")
        detail = f"{example} · 共 {last-first} 拍点"
        if last > first+1:
            detail += f" · 间隔约 {round(spacing(first+1)*1000)} ms"
        if extra:
            detail = extra + " · " + detail
        for j in range(first, last):
            for idx in beats[j][2]:
                label(idx, name, priority, detail)

    # Each pass finds maximal runs. At overlaps a more specific pattern wins.
    def runs(valid, minimum, name, priority, collect=None):
        i, n = 0, len(beats)
        while i < n - 1:
            if not lanes(i):
                i += 1
                continue
            j = i + 1
            base = spacing(j)
            while (j < n and lanes(j) and _even(spacing(j), base) and valid(i,j)):
                j += 1
            if j-i >= minimum:
                if collect is None:
                    paint(i,j,name(i,j),priority)
                else:
                    collect.append((i,j,name(i,j),priority))
                i = j - 1
            else:
                i += 1

    def repeat(i,j):
        return lanes(j) == lanes(i) and len(lanes(i)) in (1,2)

    def alternating(i,j):
        return (len(lanes(i)) == len(lanes(j)) == 1 and lanes(i) != lanes(i+1)
                and lanes(j) == lanes(i + (j-i) % 2))

    def sweep(i,j):
        if len(lanes(i)) != 1 or len(lanes(j)) != 1:
            return False
        def move(k):
            return (next(iter(lanes(k))) - next(iter(lanes(k-1)))) % 8
        return move(j) in (1,7) and move(j) == move(i+1)

    def repeated(i,j):
        if len(lanes(i)) == 2:
            return "双押纵连"
        return "子弹" if j-i <= 3 else "短纵连" if j-i < 8 else "长纵连"

    def axis(parity):
        # A moving key may precede or follow the fixed one. Compare each
        # side with its own previous attack, never infer an actual hand.
        def valid(i,j):
            if len(lanes(i)) != 1 or len(lanes(j)) != 1 or lanes(j) == lanes(j-1):
                return False
            if j == i+1:
                return True
            stationary = (j-i) % 2 == parity
            return (lanes(j) == lanes(j-2)) == stationary
        return valid

    # The ends of a trill can also form a short sweep or axis window.
    # Prefer the longest uninterrupted run and keep its full explanation.
    candidates = []
    runs(alternating, 4, lambda *_: "交互", 7, candidates)
    for side in (0,1):
        runs(axis(side), 4, lambda *_: "轴交互", 7, candidates)
    runs(sweep, 3, lambda i,j: "转圈" if j-i >= 8 else "扫键", 7, candidates)
    occupied = set()
    for first,last,name,priority in sorted(candidates, key=lambda z: z[0]-z[1]):
        if any(j in occupied for j in range(first,last)):
            continue
        extra = ""
        if name == "轴交互":
            axis_pos = first if lanes(first) == lanes(first+2) else first+1
            extra = f"{next(iter(lanes(axis_pos)))} 键作轴"
        paint(first,last,name,priority,extra)
        occupied.update(range(first,last))
    runs(repeat, 2, repeated, 6)
    runs(lambda i,j: len(lanes(i)) == len(lanes(j)) == 1, 4, lambda *_: "散打交互", 2)
    runs(lambda i,j: len(lanes(i)) == len(lanes(j)) == 2 and lanes(j)!=lanes(j-1),
         3, lambda *_: "双押阵", 5)

    # A 2-1-2 or 2-1-1-2 change with overlap is not a clean cut.
    for i, (_, keys, _) in enumerate(beats):
        if len(keys) != 2:
            continue
        for j in range(i+1, min(i+5, len(beats))):
            if not lanes(j) or not _even(spacing(j),spacing(i+1)):
                break
            if len(lanes(j)) == 1:
                continue
            if len(lanes(j)) == 2 and j != i+1:
                common = keys.intersection(*(lanes(k) for k in range(i+1,j+1)))
                if common:
                    paint(i,j+1,"轴叠键",9)
                elif lanes(i).isdisjoint(lanes(i+1)) and lanes(j).isdisjoint(lanes(j-1)):
                    paint(i,j+1,"切键",8)
            break
    for i in range(1,len(beats)):
        if not 0.008 < spacing(i) <= .24 or {len(lanes(i)),len(lanes(i-1))} != {1,2}:
            continue
        if lanes(i) & lanes(i-1):
            paint(i-1,i+1,"叠键",6)


def _star_patterns(notes, launches, hits, label):
    """Use real motion starts. Head time or tail time alone cannot prove a delay."""
    from bisect import bisect_left, bisect_right
    from collections import defaultdict

    points = sorted(hits)
    def nearby(t):
        return points[bisect_left(points,t-.006):bisect_right(points,t+.006)]

    ends = defaultdict(list)
    rails = []
    fans = defaultdict(list)
    for i, n in enumerate(notes, 1):
        if not _tail(n):
            continue
        path = n.get("slide") or {}
        start = path.get("start")
        finish = n.get("k")
        route = path.get("route") or ""
        if not start or not finish:
            continue
        ends[finish].append((n["t"],i))
        mark = f"★{start}{route}★" if route else f"{start} → {finish}"
        label(i, _slide_pattern(n), 1, mark)
        head = path.get("head_id")
        launch = launches.get(i)
        if launch is None or not isfinite(launch) or launch >= n["t"]:
            continue
        rails.append((launch,start,i,mark))
        if not isinstance(head,int) or not 1 <= head <= len(notes):
            continue
        parent = notes[head-1]
        t = parent["t"]
        if (parent.get("part") != "星头" or parent.get("k") != start or
                launch < t or t >= n["t"]):
            continue
        def both(name,priority,extra):
            for target in (head,i):
                label(target,name,priority,mark+" · "+extra)
        # Use sorted onset indexes, never player timings, to recognize rhythm.
        a,b = bisect_right(points,t+.006),bisect_left(points,launch-.006)
        same_key = next((hits[p][start] for p in nearby(launch) if start in hits[p]),None)
        if a < b:
            both("错位",8,"星头与起划之间还有其他按键")
        elif launch > t+.01 and same_key:
            both("拍划",8,"起划时同键有拍点")
        if route == "-"+str(finish) and (finish-start)%8 == 4:
            fans[round(t,3)].append((start,i,head,n["t"]-launch,mark))
    # A one-stroke link must match BOTH the end key and the next movement
    # start. Ties at a fork are left unassigned.
    for k in ends:
        ends[k].sort()
    for launch,start,idx,mark in rails:
        seq=ends[start]
        a=bisect_left(seq,(launch-.008,0))
        b=bisect_right(seq,(launch+.008,len(notes)))
        if b-a==1 and seq[a][1]!=idx:
            prev=seq[a][1]
            for member in (prev,idx):
                label(member,"一笔画",10,f"{start} 键首尾相接 · 起划时间衔接")
    flow=sorted((t,*z[0]) for t,z in fans.items() if len(z)==1)
    for a,b,c in zip(flow,flow[1:],flow[2:]):
        direction=(b[1]-a[1])%8
        if (direction in (1,7) and (c[1]-b[1])%8==direction
                and 0 < b[0]-a[0] < 1.5 and abs(c[0]+a[0]-2*b[0]) < .012
                and max(q[4] for q in (a,b,c))-min(q[4] for q in (a,b,c)) < .012):
            for _,_,idx,head,_,mark in (a,b,c):
                for target in (idx,head):
                    label(target,"风车星",11,mark+" · 连续相邻起点、等时穿心直线")


def patterns(notes, launches=None, reasons=None):
    """Return exactly one display category per scoring note at its chart onset."""
    names, priority, hits = {}, {}, {}
    onsets = []
    def label(idx, name, rank, reason):
        if rank > priority.get(idx, -1):
            names[idx],priority[idx]=name,rank
            if reasons is not None:
                reasons[idx]=reason

    for i,n in enumerate(notes,1):
        if _tail(n):
            label(i,_slide_pattern(n),0,"按星轨形状归类")
        else:
            onsets.append((round(n["t"],3),i,n))
    held_until=float("-inf")
    beats=[]
    for t,items in groupby(sorted(onsets),key=lambda row:row[0]):
        batch=list(items)
        keys = {n["k"]:idx for _,idx,n in batch if n.get("k") in range(1,9)
                and not n.get("zone") and n["type"]!="touch"}
        if keys:
            hits[t]=keys
        taps = []
        for _,idx,n in batch:
            if n.get("zone") or n["type"]=="touch":
                name="TOUCH 长按" if n.get("len",0)>0 else "TOUCH 同押" if len(batch)>1 else "TOUCH 单点"
                note="触摸区 "+str(n.get("zone") or "中心")
            elif n.get("len",0)>0 or n["type"]=="hold" or n.get("part")=="长按":
                name,note="长按","按下至松手"
            elif len(keys)==1 and t < held_until-.001:
                name,note="长按中点按","另一个长按尚未结束"
            elif n.get("k") not in keys:
                name,note="其他","缺少键位"
            else:
                taps.append(idx)
                name="单点" if len(keys)==1 else "双押" if len(keys)==2 else "多押"
                note="+".join(str(x) for x in sorted(keys))+" 键"
            label(idx,name,0,note)
        valid=len(keys)==len(taps)==len(batch)
        beats.append((t,frozenset(keys) if valid else frozenset(),taps))
        held_until=max(held_until,max(t+n.get("len",0) for _,_,n in batch))
    _key_patterns(beats,label)
    _star_patterns(notes, launches or {}, hits, label)
    return names

def _range(event):
    value = event.get("range")
    if event.get("pending") or not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(type(x) in (int, float) and isfinite(x) for x in value):
        return None
    return list(value) if 0 <= value[0] <= value[1] else None


def timeline(project, events, items, start, duration):
    """Attach only display fields. Account for shifted onsets at clip boundaries."""
    launches = {}
    starts = project.get("slide_timing")
    if isinstance(starts,dict):
        for i in range(1,len(project["notes"])+1):
            raw=starts.get(str(i))
            if type(raw) in (int,float) and isfinite(raw):
                launches[i]=core.chart_time(project,raw)-project["offset"]
    reasons = {}
    tags = patterns(project["notes"], launches, reasons)
    breakdown = {}
    totals = Counter()
    unchecked = set((project.get("model_review") or {}).get("unchecked_note_ids", ()))
    event_times = {e.get("noteId"): e["t"] for e in project["events"]}
    for idx, note in enumerate(project["notes"], 1):
        t = event_times.get(idx)
        if t is None:
            t = core.judgement_time(project, note)
        if start <= t < start + duration and idx not in unchecked:
            totals[tags[idx]] += 1
            breakdown.setdefault(tags[idx],Counter())[note['type'].upper()]+=1
    # If a known BREAK group straddles a time bin, never assign its P2s
    # to individual notes. The JS aggregator narrows only provable bounds.
    grouped = {}
    for ids, _, _ in core.break_adjustments(events):
        grouped.update(dict.fromkeys(ids, ids))
    for event, item in zip(events, items, strict=True):
        idx = event.get("noteId")
        item.update(
            pending=bool(event.get("pending")),
            note=idx,
            cfg=tags.get(idx, "未定位"),
            why=reasons.get(idx,"未绑定谱面音符"),
            dir=event.get("direction", "—"),
            bounds=_range(event),
        )
        if idx in grouped and item["bounds"]:
            ids = grouped[idx]
            item["pool"] = [ids[0], len(ids), event["break_group"]["p2_count"]]
    return dict(start=start, duration=duration, counts=dict(totals), exposure=breakdown)


def chart_info(project, catalog=()):
    """Use verified project facts or a unique catalog match. Never fetch on export."""
    import re
    import unicodedata
    def text(value):
        return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()
    def constant(value):
        try:
            n = float(value)
        except (ValueError,TypeError,OverflowError):
            return ""
        if isinstance(value,bool) or not 0 < n < 20 or n != round(n,1):
            return ""
        return f"{n:.1f}"
    def identifier(value):
        return int(value) if re.fullmatch(r"[0-9]{1,6}",str(value)) and int(value) else None
    def base_id(value, family):
        number = identifier(value)
        if number and 10000 < number < 20000 and family != "standard":
            return number - 10000, "dx"
        return number, family
    def chart_type(value):
        rx=r"(?<![A-Z])(DX|SD|STANDARD)(?![A-Z])|标准|標準|豪华|でらっくす"
        m=re.search(rx,str(value or "").upper())
        if not m:
            return ""
        return "dx" if m[0] in ("DX","豪华","でらっくす") else "standard"

    title = text(project.get("title"))
    counts = Counter(n["type"].lower() for n in project.get("notes",[]))
    total = len(project.get("notes",[]))
    levels = ("BASIC","ADVANCED","EXPERT","MASTER","Re:MASTER")
    desc = str(project.get("difficulty") or "")
    kind = chart_type(project.get("chart_type")) or chart_type(desc)
    match = re.search(r"(?<![A-Z])(RE[\s:\-]*MASTER|MASTER|EXPERT|ADVANCED|BASIC)(?![A-Z])",desc.upper())
    rank = ("Re:MASTER" if match[1].startswith("RE") else match[1]) if match else ""
    nr = re.search(r"(?<![\d.])(\d{1,2}(?:\.\d|\+)?)(?![\d.])",desc)
    raw = nr[1] if nr else str(project.get("chart_level") or "")
    if not re.fullmatch(r"\d{1,2}(?:\.\d|\+)?",raw):
        raw = ""
    level = "" if "." in raw else raw
    value = constant(project.get("level_value")) or (constant(raw) if "." in raw else "")
    song, kind = base_id(project.get("song_id"), kind)
    # Some previously saved projects kept the base number in the chart
    # field. A declared DX family disambiguates that legacy value.
    explicit, family = base_id(project.get("chart_id"), kind)
    if explicit and explicit < 10000 and (not song or explicit == song):
        song, kind = explicit, family or "standard"
    mix = project.get("mix") or {}
    identity = mix.get("identity") if isinstance(mix,dict) else None
    region = ""
    for info in (project.get("review_chart"),identity):
        if not isinstance(info,dict) or not title or text(info.get("title")) != title:
            continue
        if info.get("note_total") != total or not total:
            continue
        cts=info.get("counts")
        if cts and (not isinstance(cts,dict) or any(counts[k.lower()]!=v for k,v in cts.items())):
            continue
        chart = chart_type(info.get("chart_type"))
        name = info.get("difficulty")
        known_id, chart = base_id(info.get("song_id"), chart)
        if not known_id and chart:
            known_id, chart = base_id(info.get("chart_id"), chart)
        if (not chart or name not in levels or (rank and rank!=name) or (kind and kind!=chart)
                or (song and known_id and song!=known_id)):
            continue
        kind,rank = chart,name
        if info is project.get("review_chart") and info.get("region") in ("cn", "jp"):
            region = info["region"]
        song = song or known_id
        if not level or not info.get("level") or level == str(info["level"]):
            level = level or str(info.get("level") or "")
            value = value or constant(info.get("level_value"))

    hits = set()
    if region != "jp" and title and total and (not song or not value or not kind or not rank):
        for row in catalog:
            if not isinstance(row,dict) or text(row.get("title"))!=title:
                continue
            sid, family_hint = base_id(row.get("id"), "")
            if not sid or sid >= 10000 or (song and song!=sid):
                continue
            tables=row.get("difficulties")
            if not isinstance(tables,dict):
                continue
            for family in ([kind] if kind else ["dx","standard"]):
                if family_hint and family_hint != family:
                    continue
                group=tables.get(family)
                if not isinstance(group,list):
                    continue
                for item in group:
                    if not isinstance(item,dict):
                        continue
                    index=item.get("difficulty")
                    if type(index) is not int or not 0<=index<len(levels) or (rank and rank!=levels[index]):
                        continue
                    notes = item.get("notes")
                    if not isinstance(notes,dict) or notes.get("total") != total:
                        continue
                    if any(k in notes and notes[k]!=counts[k] for k in ("tap","break","slide","hold","touch")):
                        continue
                    label=str(item.get("level") or "")
                    exact=constant(item.get("level_value"))
                    if level and label and level!=label:
                        exact=""
                    hits.add((sid,family,levels[index],label,exact))
    if len(hits)==1:
        song,kind,rank,tag,ds = hits.pop()
        level = level or tag
        value = value or ds
    # The artwork/audio catalogue is keyed by the base song number.
    # Keep the chart number separate, including when restoring a project.
    chart_id = None
    if song and 0 < song < 10000 and kind in ("dx","standard"):
        chart_id = song + (10000 if kind == "dx" else 0)
    return dict(title=project.get("title"), chart_type=kind, difficulty=rank,chart_id=chart_id,
                level=level, level_value=value, song_id=song,
                note_total=total, counts=dict(counts), **({"region":region} if region else {}))


def review_stem(title):
    """Keep the song's spelling while making one portable filename component."""
    import re
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f\ud800-\udfff]', "_", str(title or ""))
    name = name.strip(" .")[:70].rstrip(" .") or "NoteScope"
    if re.match(r"(?i)^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]) *\.", name):
        name = "_" + name
    return name + "-review"


def review_files(folder, title):
    """Return the public page and video names without copying any private project data."""
    from urllib.parse import quote
    stem = review_stem(title)
    page = (folder / "review.html").read_text("utf8")
    attr = 'src="NoteScope.mp4"'
    if page.count(attr) != 1:
        raise ValueError("找不到唯一的复盘视频入口")
    page = page.replace(attr, 'src="' + quote(stem + ".mp4") + '"', 1)
    return stem, page, folder / "NoteScope.mp4"


def write_review_zip(folder, title, output):
    """Create a two-file viewer on explicit export only. Preserve existing files."""
    from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
    stem, page, video = review_files(folder, title)
    if not video.is_file():
        raise FileNotFoundError(video)
    archive = output / (stem + ".zip")
    with archive.open("xb") as target:
        with ZipFile(target, "w") as viewer:
            viewer.writestr(stem + "/" + stem + ".html", page, compress_type=ZIP_DEFLATED)
            viewer.write(video, stem + "/" + stem + ".mp4", compress_type=ZIP_STORED)
    return archive


def _poster_totals(events):
    """The unfiltered recap.js sum, including provable bounds for partial BREAK pools."""
    lo = hi = 0.
    pending = unknown = 0
    layers = Counter()
    pools = Counter()
    for event in events:
        if event["pending"]:
            pending += 1
        elif not event["bounds"]:
            unknown += 1
        else:
            low, high = event["bounds"]
            lo += low
            hi += high
            layers[event["grade"]] += low
            if event.get("pool"):
                pools[(*event["pool"], high - low)] += 1
    for (_, size, p2, width), seen in pools.items():
        extra = max(0, p2 - (size - seen)) * width
        lo += extra
        layers["PERFECT"] += extra
        hi -= max(0, seen - p2) * width
    if abs(hi - lo) < 1e-10:
        hi = lo
    return dict(events=events, pending=pending, drops=len(events)-pending, unknown=unknown,
                lo=lo, hi=hi, layers=layers)


def _poster_groups(data):
    """Match the viewer's default five-second window and non-pending exposure."""
    from math import ceil
    events, timeline = data["events"], data["timeline"]
    duration = timeline["duration"]
    if not isfinite(duration) or duration <= 0:
        raise ValueError("总结图时长无效")
    step = max(5, ceil(duration / 480))
    windows = [[] for _ in range(ceil(duration / step))]
    grouped = {}
    for event in events:
        windows[min(len(windows)-1, int(event["t"] / step))].append(event)
        grouped.setdefault(event["cfg"], []).append(event)
    bins = [dict(_poster_totals(rows), a=n*step, b=min(duration, (n+1)*step))
            for n, rows in enumerate(windows)]
    weak = []
    for cfg, count in timeline["counts"].items():
        row = _poster_totals(grouped.get(cfg, []))
        seen = max(0, count - row["pending"])
        if seen >= 12 and row["drops"] >= 3:
            weak.append(dict(row, cfg=cfg, seen=seen, ratio=row["drops"]/seen))
    def loss_key(row):
        return row["lo"], row["hi"], row["drops"]
    top = sorted((b for b in bins if b["lo"] > 1e-10), key=loss_key, reverse=True)
    weak.sort(key=lambda row: (row["ratio"], loss_key(row)), reverse=True)
    return _poster_totals(events), step, bins, top[:3], weak[:3]


def _save_summary(page_html, output):
    """Render the default test poster offline. Read only the embedded JSON, never run the page."""
    from math import ceil
    from PIL import ImageDraw
    import arcade
    import appearance

    data, _ = json.JSONDecoder().raw_decode(page_html.partition("\nconst data=")[2])
    total, step, bins, top, weak = _poster_groups(data)
    review, chart = data.get("review") or {}, data["chart"]
    sparse = review.get("mode") == "test" and review.get("low_coverage")
    duration = data["timeline"]["duration"]
    ink, muted, pink, purple = "#241654", "#625985", "#b5226b", "#6852ce"
    palette = dict(PERFECT="#f09622", GREAT="#f34299", GOOD="#1bb787", MISS="#8b8fa7")
    page = arcade.gradient((1680, 1210), "#fce5f3", "#e4dffc")
    draw = ImageDraw.Draw(page)

    def box(x, y, w, h, radius=20, fill="white"):
        draw.rounded_rectangle((x, y, x+w-1, y+h-1), radius=radius, fill=fill)

    def text(x, y, value, size, color=ink, width=None, align="lm"):
        arcade.txt(draw, x, y, value, size, color, align, width)

    def clock(t):
        seconds = int(t + 1e-7)
        return f"{seconds//60:02}:{seconds%60:02}"

    def span(row):
        return clock(row["a"]) + "–" + clock(ceil(row["b"] - 1e-7))

    def loss(row):
        if sparse and not row["drops"]:
            return "待核，损失未知" if row["pending"] else "未检出"
        if row["unknown"] and not row["hi"]:
            return "扣分未知"
        value = f'{row["lo"]:.4f}%'
        if row["hi"] - row["lo"] > 1e-10:
            value += f'–{row["hi"]:.4f}%'
        return value + (" + 未知" if row["unknown"] else "")

    box(0, 0, 1680, 179, 0, ink)
    song = chart.get("song_id")
    jacket = (type(song) is int and 0 < song < 10000 and appearance.enabled()
              and appearance.paste(page, song, (36, 24, 131, 131)))
    left = 197 if jacket else 56
    for r, fill in ((24, "#28d6df"), (17, ink), (10, "#ff59a6")):
        draw.ellipse((left+24-r, 55-r, left+24+r, 55+r), fill=fill)
    text(left+67, 55, "NoteScope   /   手元复盘", 31, "white", 400)
    text(left, 120, data["title"], 49, "white", 826-left)
    badge = data.get("mirrorBadge")
    x = 686 if jacket else 561
    text(x, 31 if badge else 55, "全部判定", 26, "#96f2f0")
    if badge:
        box(x, 51, 206, 36, 11, "#baf8f1")
        text(x+103, 69, badge["label"], 22, "#075864", 190, "mm")
    status = "模型独立测试 · 未核分" if review.get("mode") == "test" else "总分未核实"
    text(1620, 55, status, 27, "#ffdf76", 475, "rm")
    kind = {"dx": "DX", "standard": "标准"}.get(chart["chart_type"], "—")
    value = chart["level_value"] or ("Lv." + str(chart["level"]) if chart["level"] else "—")
    notes = str(chart["note_total"])
    if chart["visible"] != chart["note_total"]:
        notes = f'{chart["visible"]} / {notes}'
    for label, value, x, width in (
        ("谱面类型", kind, 910, 110),
        ("难度 · 定数" if chart["level_value"] else "难度 · 等级",
         (chart["difficulty"] or "—") + " " + value, 1115, 268),
        ("谱面 ID", chart["chart_id"] or "—", 1345, 140), ("NOTE 数", notes, 1532, 188)
    ):
        text(x, 102, label, 19, "#ccbfec", width, "mm")
        text(x, 137, value, 27, "white", width, "mm")

    achievement = data["hud"].get("achievement")
    score = f"{achievement:.4f}%" if achievement is not None else "—"
    metrics = [
        ("判定覆盖率，达成率未知", f'{review["coverage"]:.1%}', ink) if sparse else ("Achievement", score, ink),
        ("达成率损失", loss(total), pink), ("记录到的掉分", f'{total["drops"]} 颗', ink),
        ("本局待核 · 另列", f'{data["stats"]["pending"]} 颗', purple)
    ]
    for i, (label, value, color) in enumerate(metrics):
        x = 56 + i*396
        box(x, 205, 380, 118)
        text(x+24, 237, label, 22, muted, 331)
        text(x+24, 283, value, 38, color, 331)

    box(56, 346, 1568, 320)
    text(85, 387, "分段损失", 32)
    text(253, 390, f"每 {step} 秒一柱", 22, muted)
    for i, (name, color) in enumerate(zip(
            ("绝赞落", "GREAT", "GOOD", "MISS", "区间上限", "待核"),
            (*palette.values(), "#aa9ada", "#7359bb"), strict=True)):
        x = 690 + i*155
        box(x, 379, 20, 20, 10 if i == 5 else 4, color)
        text(x+29, 389, name, 21, muted)
    maximum = max(b["hi"] for b in bins) or 1
    for j in range(3):
        y = round(599 - 155*j/2)
        draw.line((204, y, 1578, y), "#e6dffa", width=2)
        label = f"{maximum*j/2:.4f}%" if total["hi"] else ("" if j else "0")
        text(184, y, label, 19, muted, 115, "rm")
    for row in bins:
        width = 1374 * (row["b"] - row["a"]) / duration
        cx = 204 + 1374 * row["a"] / duration + width/2
        radius = min(35, .39*width)
        left, right = round(cx-radius), round(cx+radius)
        y = 599
        for grade, color in palette.items():
            h = row["layers"][grade] * 155 / maximum
            if h > 0:
                draw.rectangle((left, round(y-h), right, round(y)), color)
                y -= h
        # Keep the interval above the known minimum visually distinct.
        h = row["hi"] - row["lo"]
        if h > 1e-10:
            start, end = round(y - h*155/maximum), round(y)
            draw.rectangle((left, start, right, end), "#e7defb")
            for z in range(left+start, right+end+1, 9):
                a, b = max(left, z-end), min(right, z-start)
                draw.line((a, z-a, b, z-b), "#8c79c8", width=2)
        if row["pending"]:
            r = min(5, .42*width)
            draw.ellipse((cx-r, 429-r, cx+r, 429+r), fill="#7359bb")
    ticks = max(1, min(6, int(duration)))
    for j in range(ticks+1):
        text(204+1374*j/ticks, 632, clock(duration*j/ticks), 20, muted, 120, "mm")

    for i, (name, note, rows) in enumerate((
        ("掉分集中段", "按每段达成率损失的下限排列", top),
        ("本局易错配置", "按掉分占比排列，非待核至少 12 颗且掉分至少 3 颗", weak)
    )):
        x = 56 + i*796
        accent = purple if i else pink
        box(x, 688, 772, 386)
        text(x+28, 729, name, 32)
        text(x+28, 771, note, 21, muted, 716)
        if not rows:
            empty = "暂未达到配置分析门槛" if i else "没有可计损失的片段"
            text(x+30, 875, "可用证据不足，暂不排名" if sparse else empty, 27, muted)
        for j, row in enumerate(rows):
            y = 818 + j*85
            box(x+28, y-18, 42, 36, 9, "#eee9ff" if i else "#ffe6f1")
            text(x+49, y, f"{j+1:02}", 21, accent, 38, "mm")
            if i:
                label, value = row["cfg"], f'{row["ratio"]:.1%}'
                directions = Counter(e["dir"] for e in row["events"] if not e["pending"])
                line = (f'{row["drops"]} / {row["seen"]} 颗掉分   ·   损失 {loss(row)}'
                        f'   ·   FAST {directions["FAST"]}   LATE {directions["LATE"]}')
            else:
                label, value = span(row), loss(row)
                line = f'{row["drops"]} 颗掉分   ·   待核 {row["pending"]} 颗'
            text(x+89, y, label, 26, ink, 340)
            text(x+740, y, value, 29, accent, 305, "rm")
            text(x+89, y+35, line, 21, muted, 648)
            if j+1 < len(rows):
                draw.line((x+28, y+59, x+744, y+59), "#e8e2f7")

    if sparse:
        cue = "至少一半音符待核，仅列出已检出的掉分。请结合原片复查。"
    elif top:
        cue = f"先回看 {span(top[0])} 的集中掉分段。"
    elif total["drops"]:
        cue = "可按时间回看判定原帧。"
    else:
        cue = "当前范围仍有待核项。" if total["pending"] else "当前范围没有检出的掉分。"
    origin = data["timeline"]["start"]
    offset = f"视频起点对应原片 {clock(origin)}。" if origin > .001 else ""
    gross = f'有 {total["unknown"]} 颗缺少扣分依据。' if total["unknown"] else ""
    text(61, 1119, cue, 28, ink, 1550)
    text(61, 1167, offset + gross + "实色表示已知损失下限，斜纹补到上限。仅统计本次检出的判定，待核项另列。",
         22, muted, 1550)
    with output.open("xb") as stream:
        page.save(stream, format="PNG")


def checked_test_viewer(folder, title):
    """Return only this export's existing player files. Never trust a stored path by itself."""
    stem = review_stem(title)
    root = folder.resolve()
    try:
        raw = (root / "viewer.json").read_text("utf8")
        record = json.loads(raw) if len(raw) <= 65536 else None
    except (OSError, ValueError):
        record = None
    if not isinstance(record, dict):
        return {"warning": "观看清单不可用。可在导出目录打开 review.html 和 NoteScope.mp4。"}
    result = {k: record[k] for k in ("warning", "zip_warning", "summary_warning")
              if isinstance(record.get(k), str)}
    for key, ext in (("video", ".mp4"), ("html", ".html"), ("summary", ".png"), ("zip", ".zip")):
        if key not in record:
            continue
        parent = root / stem if key in ("video", "html") else root
        file = parent / (stem + ext)
        if record[key] == str(file) and file.is_file() and file.resolve() == file:
            result[key] = str(file)
        else:
            result["warning"] = "部分观看文件已移动或不属于本次导出，已跳过。"
    if record.get("r61"):
        import r61_review
        summary = r61_review.brief(record["r61"])
        if summary:
            result["r61"] = summary
    return result


def write_test_viewer(folder, title):
    """Keep the editable project separate. Only HTML and MP4 belong in the viewing ZIP."""
    import shutil
    # macOS exposes temporary folders under both /var and /private/var.
    # Store the same canonical export root the reader uses. Keep rejecting
    # redirected files and nested symlinks in checked_test_viewer.
    folder = folder.resolve(strict=True)
    stem, page, source = review_files(folder, title)
    viewer = folder / stem
    viewer.mkdir()
    movie, html = (viewer / (stem + ext) for ext in (".mp4", ".html"))
    try:
        movie.hardlink_to(source)
    except FileExistsError:
        raise
    except OSError:
        with source.open("rb") as src, movie.open("xb") as dest:
            shutil.copyfileobj(src, dest, 1024 * 1024)
    with html.open("x", encoding="utf8", newline="") as out:
        out.write(page)
    result = dict(video=str(movie), html=str(html))
    try:
        result["zip"] = str(write_review_zip(folder, title, folder))
    except OSError as error:
        result["zip_warning"] = "观看包未生成，仍可使用同目录视频与网页。" + type(error).__name__
    try:
        summary = folder / (stem + ".png")
        _save_summary(page, summary)
        result["summary"] = str(summary)
    except Exception as error:
        result["summary_warning"] = "未自动保存 PNG，可在网页点「保存总结图」。" + type(error).__name__
    return result


def mirror_badge(project):
    """Only the saved chart mirror is a player setting. Camera corrections stay internal."""
    names = {"left-right": "左右反", "up-down": "上下反", "both": "全反"}
    mode = project.get("mirror")
    if isinstance(mode, str) and mode in names:
        return dict(label="谱面镜像 · " + names[mode], fill="#baf8f1", ink="#075864")


def write_page(folder, project, start, duration, visible, fps=30):
    """Use the same range rules as the summary table. Embed all offline assets."""
    import arcade

    events = []
    items = []
    for event in project["events"]:
        if not start <= event["t"] < start + duration:
            continue
        if not event.get("pending") and arcade.group(event) is None:
            continue
        events.append(event)
        grade = event.get("grade", "")
        if grade in ("P1", "P2"):
            grade = "PERFECT"
        if grade in ("G1", "G2", "G3"):
            grade = "GREAT"
        nt = event.get("nt", "")
        tag = "待核" if event.get("pending") else (
            ("绝赞 " if nt == "BREAK" else "") + grade + " " + event.get("direction", "—")
        )
        if event.get("star_head"):
            tag = nt + " " + tag
        if event.get("slide_shape") or nt == "SLIDE":
            tag = arcade.star_label(event) + " " + tag
            if event.get("slide_text") == "TOO LATE":
                tag += " · TOO LATE"
        label = core.tm(event["t"]) + "  " + event.get("position", "")
        items.append(dict(t=event["t"] - start, label=label, grade=grade, what=tag,
                          nt=nt, detail=event.get("memo", "")))
    shown = core.statistics(events)
    for row in shown["byType"].values():
        row["loss"] = core.loss_text(row)
    overview = timeline(project, events, items, start, duration)
    data = dict(
        theme="circle", hud=core.result_hud(project), review={k:v for k,v in (project.get("model_review") or {}).items() if k!="unchecked_note_ids"} or None,
        chart=dict(chart_info(project), visible=visible),
        stats=shown, title=project["title"], fileStem=review_stem(project["title"]), fps=fps, timeline=overview,
        subtitle=f"{project['difficulty']}  ·  {visible} / {len(project['notes'])} NOTES",
        events=items,
    )
    badge = mirror_badge(project)
    if badge:
        data["mirrorBadge"] = badge
    extra = project.get("r61_word")
    if extra and extra.get("state") != "no_pending":
        import r61_review
        data["r61"] = r61_review.brief(extra)
        hints = {row["noteId"]: row["suggestion"] for row in extra.get("rows", [])
                 if row.get("original") == "UNCERTAIN" and row.get("suggestion") in r61_review.GRADES}
        for item in items:
            if item.get("pending") and item.get("note") in hints:
                item["r61"] = hints[item["note"]]
                item["detail"] = "R6.1 建议 " + item["r61"] + "，待核，不计分。 " + (item["detail"] or "")
    license_text = (core.HOME / "Orbit-OFL.txt").read_text("utf8").replace("--", "–")
    html = (core.HOME / "player.html").read_text("utf8")
    import appearance
    if project.get("score_review"):
        import gauge_view
        panel = gauge_view.summary(project)
        if panel:
            data["gauge"] = panel
            html = html.replace("</script></html>", "</script>\n" +
                (core.HOME / "gauge.html").read_text("utf8") + "\n</html>")
    html = html.replace("__RECAP_SCRIPT__", (core.HOME / "recap.js").read_text("utf8"))
    data["bpm"]=project.get("bpm") or None
    sheet,images=appearance.web_assets(data,html)
    tags="".join(f'<img data-art="{name}" alt="" src="{uri}">' for name,uri in images.items())
    if images:
        html=html.replace("__CABINET__",'<body class="cabinet"><div hidden id="art-bank">'+tags+'</div>')
    else:
        html=html.replace("__CABINET__","<body>")
    html = html.replace("__ART_FONTS__",sheet)
    html = html.replace("__DISPLAY__", base64.b64encode(arcade.orbit).decode("ascii"))
    html = html.replace("__NOTESCOPE_DATA__", json.dumps(data).replace("<", r"\u003c"))
    (folder / "review.html").write_text(html + "\n<!--\n" + license_text + "\n-->", "utf8")
