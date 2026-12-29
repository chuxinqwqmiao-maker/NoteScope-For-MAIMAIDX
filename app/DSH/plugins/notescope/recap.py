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



def _save_summary(page_html, output):
    """Use the same canvas as the interactive viewer, without loading a video or external URLs."""
    import base64
    from playwright.sync_api import sync_playwright
    with sync_playwright() as engine:
        for channel in (None, "msedge", "chrome"):
            try:
                browser = engine.chromium.launch(channel=channel, headless=True, timeout=10000)
                break
            except Exception:
                if channel == "chrome":
                    raise
        try:
            context = browser.new_context(offline=True, service_workers="block")
            context.route("**/*", lambda route: route.abort())
            page = context.new_page()
            page.set_default_timeout(12000)
            page.set_content(page_html.replace('src="NoteScope.mp4"', 'preload="none"', 1))
            page.wait_for_function("document.querySelector('#poster').getAttribute('aria-label')?.includes('待核')")
            image = page.evaluate("""async () => {
                await document.fonts.ready;
                await Promise.all([...document.images].map(i => i.decode().catch(()=>{})));
                await new Promise(resolve => requestAnimationFrame(resolve));
                return document.querySelector('#poster').toDataURL('image/png').split(',')[1];
            }""")
            with output.open("xb") as stream:
                stream.write(base64.b64decode(image, validate=True))
        finally:
            browser.close()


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
        _save_summary((folder / "review.html").read_text("utf8"), summary)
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
