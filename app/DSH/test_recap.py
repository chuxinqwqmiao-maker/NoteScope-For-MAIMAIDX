"""Regression tests for the offline review timeline. No external media or models."""
from pathlib import Path
import json
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parent / "plugins" / "notescope"))
import core
import recap


def key(t, k=1, part="", kind="tap", length=0):
    return dict(t=t, k=k, part=part, type=kind, len=length, zone=None)


def check_patterns():
    notes = []
    for i, lanes in enumerate(((1, 1, 1), (4, 7, 4, 7), (8, 1, 2, 3), (8, 7, 6, 5))):
        notes.extend(key(i * 2 + j * .18, k) for j, k in enumerate(lanes))
    notes.extend([key(10, 1), key(10, 3), key(11, 5, "长按", "break", 1),
                  key(11.5, 2), key(13, 1, "星头", "break"),
                  dict(key(13.3, 4, "滑尾", "break"), slide={"route": "w4"}),
                  key(14, 2), key(14.5, 2), key(15, 2)])
    tags = recap.patterns(notes)
    assert len(tags) == len(notes)
    assert [tags[n] for n in range(1, 16)] == ["子弹"] * 3 + ["交互"] * 4 + ["扫键"] * 8
    assert [tags[n] for n in range(16, 25)] == [
        "双押", "双押", "长按", "长按中点按", "单点", "扇形星星", "单点", "单点", "单点"]


def check_technique():
    def chords(bars, dt=.1):
        return [key(t*dt,k) for t,lanes in enumerate(bars) for k in lanes]
    def groups(bars):
        return set(recap.patterns(chords(bars)).values())
    assert groups([(1,2),(3,),(4,5)]) == {"切键"}
    assert groups([(1,2),(1,),(1,5)]) == {"轴叠键"}
    assert groups([(1,2),(1,)]) == {"叠键"}
    assert groups([(1,2),(3,4),(5,6)]) == {"双押阵"}
    assert groups([(1,2),(1,2),(1,2)]) == {"双押纵连"}
    assert groups([(x,) for x in (7,8,1,2,3,4,5,6)]) == {"转圈"}
    def singles(seq):
        return groups([(x,) for x in seq])
    for count, name in [(2,"子弹"),(3,"子弹"),(4,"短纵连"),(5,"短纵连"),(6,"短纵连"),(7,"短纵连"),(8,"长纵连"),(9,"长纵连")]:
        assert singles([3]*count) == {name}
    for step in (-1,1):
        for size in range(3,10):
            seq=[(7+step*n)%8+1 for n in range(size)]
            assert singles(seq)=={"扫键" if size < 8 else "转圈"}
    assert singles([1,2]) == {"单点"}
    assert singles([1,2,1,2,1,2]) == {"交互"}
    assert singles([1,4,2,6,3,7]) == {"散打交互"}
    for seq in ([1,4,1,5],[4,1,5,1],[1,4,1,5,1,6],[4,1,5,1,6,1],[1,8,1,2,1,3]):
        why={}
        assert set(recap.patterns(chords([(k,) for k in seq]),reasons=why).values())=={"轴交互"}
        assert all("1 键作轴" in s for s in why.values())
    assert "轴交互" not in singles([1,4,1,4,2,6])
    assert "轴交互" not in groups([(1,),(4,),(1,),(5,6)])
    assert "轴交互" not in recap.patterns(chords([(1,),(4,),(1,),(5,)],.26)).values()
    assert "扫键" not in recap.patterns([key(0,8),key(.1,1),key(.25,2)]).values()
    for route, name in [("-5","直线星星"),("q5","绕圈星星"),("v5","折线星星"),
                        ("^5","弧线星星"),("w5","扇形星星"),("z5","S / Z 星星"),("","星星")]:
        n=dict(key(.8,5,"滑尾","break"),slide={"route":route,"start":1})
        assert recap.patterns([n])=={1:name}
        assert n["part"]=="滑尾" and n["type"]=="break"
    uneven=[key(t,k) for t,k in zip((0,.1,.15,.25),(1,3,1,3))]
    assert "交互" not in recap.patterns(uneven).values()
    star=dict(key(.8,5,"滑尾","slide"), slide={"head_id":1,"route":"-5","start":1})
    line=[key(0,1,"星头"),key(.25,4),star]
    assert recap.patterns(line,{3:.5})[3]=="错位"
    assert recap.patterns(line)[3]=="直线星星"
    line[1]=key(.5,1)
    assert recap.patterns(line,{3:.5})[1]=="拍划"
    line.append(dict(key(1.1,2,"滑尾","slide"),slide={"start":5,"route":"-2"}))
    assert recap.patterns(line,{3:.5,4:.8})[3]=="一笔画"
    assert recap.patterns(line,{3:.5,4:.82})[3]=="拍划"
    wind=[]
    for i in range(3):
        wind.extend([key(.1*i,1+i,"星头"),dict(key(.6+.1*i,5+i,"滑尾","slide"),
            slide={"head_id":i*2+1,"route":"-"+str(5+i),"start":i+1})])
    assert set(recap.patterns(wind,{2:.3,4:.4,6:.5}).values())=={"风车星"}


def check_simai():
    import shutil,subprocess
    path=shutil.which("node")
    if not path:
        return
    chart="(150){4}1-5[4:1],2-6[0.175##0.425],3,,E"
    data=subprocess.check_output([path,str(core.HOME/"chart-reader.cjs")],
            input=json.dumps(dict(csv=False,text=chart,level=5)).encode())
    tails=[n for n in json.loads(data)["items"] if n.get("slide")]
    assert len(tails)==2
    assert abs(tails[0]["slide"]["launch"]-.4)<1e-7 and abs(tails[0]["t"]-.8)<1e-7
    assert abs(tails[1]["slide"]["launch"]-.575)<1e-7 and abs(tails[1]["t"]-1)<1e-7


def make():
    notes = [key(0), key(2, 1, "星头", "break"), key(7, 2, kind="break"),
             key(8, 3), key(9, 5, "长按", "hold", 1.6), key(12, 8)]
    project = dict(title="</script><b>Title", difficulty="MASTER", notes=notes, clip=True,
                   offset=0, duration=14., bpm=180, events=[])
    for idx in (2, 3):
        project["events"].append(dict(t=notes[idx-1]["t"], noteId=idx, grade="PERFECT",
                                      break_group={"notes":[2, 3], "p2_count":1}))
    project["events"].extend([
        dict(t=8, noteId=4, grade="GREAT", pending=True),
        dict(t=10.6, noteId=5, grade="GREAT"),
        dict(t=11.5, grade="MISS", nt="TAP", lane=1)])
    core.enrich(project)
    return project


def check_header():
    from copy import deepcopy
    p = make()
    p.update(title="Sample !!",difficulty="DX MASTER 14")
    row = dict(difficulty=3,level="14",level_value=14.3,notes=dict(total=6,break_count=2,tap=3))
    song=dict(id=1549,title="Sample !!",difficulties=dict(dx=[row]))
    before=deepcopy(p)
    info=recap.chart_info(p,[song])
    assert p==before
    assert info['song_id']==1549 and info['chart_id']==11549 and info['level_value']=='14.3'
    for base in (1,542,1549,9999):
        for kind,chart_id in (('dx',10000+base),('standard',base)):
            data=recap.chart_info(dict(p,chart_type=kind,song_id=base))
            assert data['song_id']==base and data['chart_id']==chart_id
            assert recap.chart_info(dict(p,chart_type=kind,chart_id=chart_id))==data
    assert recap.chart_info(dict(p,song_id=11549))['chart_id']==11549
    assert recap.chart_info(dict(p,chart_id=1549))['chart_id']==11549
    assert recap.chart_info(dict(p,chart_id="000542",difficulty='标准 MASTER'))['chart_id']==542
    assert recap.chart_info(dict(p,song_id=11549,difficulty='MASTER'))['chart_id']==11549
    assert recap.chart_info(dict(p,chart_id=11549,song_id=1549,difficulty='MASTER'))['chart_type']=='dx'
    assert recap.chart_info(dict(p,review_chart=dict(info,song_id=11549)))==info
    assert recap.chart_info(dict(p,review_chart=dict(info,song_id=None)))==info
    assert recap.chart_info(p,[dict(song,id=11549)])==info
    for invalid in (0,-1,10000,20000,100001,True,'0x12'):
        assert recap.chart_info(dict(p,song_id=invalid))['chart_id'] is None
    assert recap.chart_info(dict(p,song_id=1549,difficulty='MASTER'))['chart_id'] is None
    assert recap.chart_info(dict(p,song_id=11549,difficulty='SD MASTER'))['chart_id'] is None
    assert info['chart_type']=='dx' and info['difficulty']=='MASTER'
    assert recap.chart_info(p)['level_value']==''
    assert recap.chart_info(p,[song,dict(song,id=17)])['song_id'] is None
    for wrong in (dict(total=7),dict(total=6,tap=6)):
        other=dict(song,difficulties=dict(dx=[dict(row,notes=wrong)]))
        assert recap.chart_info(p,[other])['song_id'] is None
    assert recap.chart_info(dict(p,difficulty="SD MASTER 14"),[song])['song_id'] is None
    assert recap.chart_info(dict(p,difficulty="DX Re:MASTER 14"),[song])['song_id'] is None
    saved = dict(p,review_chart=info)
    assert recap.chart_info(saved)==info
    assert recap.chart_info(dict(saved,title='Another'))['song_id'] is None
    assert recap.chart_info(dict(saved,difficulty='SD MASTER 14'))['song_id'] is None
    sd = recap.chart_info(dict(p,difficulty="标准 Re:MASTER 13.7"))
    assert sd['chart_type']=='standard' and sd['difficulty']=='Re:MASTER' and sd['level_value']=='13.7'
    assert recap.chart_info(dict(p,difficulty="SD MASTER 13+"))['level']=='13+'
    assert recap.chart_info(dict(p,level_value=14))['level_value']=='14.0'
    assert not recap.chart_info(dict(p,level_value=True))['level_value']
    assert not recap.chart_info(dict(p,level_value='NaN'))['level_value']
    assert recap.chart_info(dict(p,difficulty='DX MASTER 14+'),[song])['level_value']==''
    assert recap.chart_info(dict(p,difficulty='',mix={'identity':info}))==info
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        recap.write_page(folder,saved,0,10,4)
        html=(folder/'review.html').read_text('utf8')
        data=json.JSONDecoder().raw_decode(html.split("const data=",1)[1])[0]
        assert data["chart"]["note_total"]==6 and data["chart"]["visible"]==4
        assert 'id="score-label">Achievement</span>' in html
        assert '<span>COMBO/MAX COMBO</span>' in html
        for field in ('chart-kind','chart-rank','chart-value','song-id','note-count'):
            assert html.count('id="'+field+'"')==1


def check_mirror_badges():
    from copy import deepcopy
    import arcade
    from PIL import ImageChops

    base = dict(make(), title="Mirror sample", difficulty="DX MASTER 14+", chart_id=11818)
    game = {"none": "", "left-right": "左右反", "up-down": "上下反", "both": "全反"}
    with tempfile.TemporaryDirectory() as tmp:
        def view(p):
            before = deepcopy(p)
            recap.write_page(Path(tmp), p, 0, 14, 6)
            html = (Path(tmp)/"review.html").read_text("utf8")
            data = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])[0]
            panel = arcade.frame(p, 6, 6)
            assert before == p
            return data, panel

        old, normal = view(base)
        assert "mirrorBadge" not in old
        # Unchecked candidates, retired values and older projects have no active badge.
        for mode in ("", None, False, "auto", "unknown", ["both"]):
            assert not recap.mirror_badge(dict(mirror=mode, video_mirror="both",
                                                timing_hint={"mirror": "both"}))
        for m, chart in game.items():
            reference = None
            for v in ("none", "left-right", "up-down", "both"):
                data, panel = view(dict(base, mirror=m, video_mirror=v))
                assert ("mirrorBadge" in data) == bool(chart)
                if chart:
                    assert data.pop("mirrorBadge")["label"] == "谱面镜像 · " + chart
                assert data == old
                if reference is None:
                    reference = panel
                assert ImageChops.difference(reference, panel).getbbox() is None
                bounds = ImageChops.difference(normal, panel).getbbox()
                assert bool(bounds) == bool(chart)
                if bounds:
                    assert bounds[1] >= 46 and bounds[3] <= 102, bounds


def check_local_assets():
    # Exercise the real resource loader with a tiny, disposable archive.
    import io, os, zipfile
    from unittest.mock import patch
    from PIL import Image
    import appearance, music_source, arcade

    def clear():
        for fn in (appearance.raw, appearance.picture, appearance.sprite,
                   appearance.enabled, appearance.subset):
            fn.cache_clear()

    with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, NOTESCOPE_TASK_HOME=temp):
        root = Path(temp)
        archive = root / "皮肤 1.zip"
        pointer = root / "static.path"
        out = io.BytesIO()
        Image.new("RGBA", (5, 4), (32, 76, 150, 210)).save(out, format="PNG")
        with zipfile.ZipFile(archive,"w") as z:
            for key in ("circle/b50", "circle/design", "DX"):
                z.writestr("static/mai/pic/" + key + ".png", out.getvalue())
            z.writestr("static/mai/cover/1549.png", out.getvalue())
            z.writestr("static/mai/pic/SD.png", b"invalid")
            for i, code in enumerate(("FC","FCp","AP","APp")):
                # Give the left edge of each fake sprite a transparent margin.
                mark = Image.new("RGBA",(80,80))
                mark.paste((32+40*i,180,80,255),(40,0,80,40))
                buf=io.BytesIO()
                mark.save(buf,format="PNG")
                z.writestr("static/mai/pic/UI_MSS_MBase_Icon_"+code+".png", buf.getvalue())
            z.writestr("static/font/Torus SemiBold.otf", b"invalid")
            z.writestr("../unrelated.txt", b"ignore")
        clear()
        try:
            os.environ.pop("NOTESCOPE_STATIC", None)
            pointer.write_text(str(archive) + "\n", encoding="utf-8-sig")
            assert appearance.archive() == archive
            assert appearance.enabled()
            assert appearance.picture(1549).size == (5, 4)
            assert not appearance.picture(11549) and not appearance.picture("SD")
            assert not appearance.font("latin", 20)
            p = make()
            p.update(title="Sample !!", difficulty="DX MASTER 14", song_id=1549)
            recap.write_page(root, p, 0, 14, 6)
            page = (root/"review.html").read_text("utf8")
            assert '<body class="cabinet">' in page
            assert "kind.setAttribute('aria-label',chartKind)" in page and "kind.after(" not in page
            for name in ("family", "bar", "jacket", "back"):
                assert 'data-art="'+name+'" alt="" src="data:image/png;base64,' in page
            assert str(archive) not in page and "unrelated.txt" not in page
            captions = []
            for i, code in enumerate(("FC","FC+","AP","AP+")):
                demo = dict(p,clip=False,events=[],combo=code,max_combo=len(p['notes']))
                canvas = Image.new("RGB",(510,166))
                arcade._resource_header(canvas,demo,recap.chart_info(demo))
                caption = canvas.crop((441,105,498,123))
                assert len(caption.getcolors())>1
                captions.append(caption.tobytes())
                assert canvas.getpixel((469,143)) == (32+40*i,180,80)
                assert appearance.badge_name(code).endswith(code.replace("+","p"))
                assert not core.result_hud(dict(demo,clip=True))["combo"]
            assert len(set(captions))==1
            assert appearance.badge_name("CLEAR") is None
            assert all(f.name in (archive.name,pointer.name,"review.html") for f in root.iterdir())
            os.environ["NOTESCOPE_STATIC"] = ""
            clear()
            assert not appearance.enabled()
            recap.write_page(root,p,0,14,6)
            page=(root/"review.html").read_text("utf8")
            assert '<body class="cabinet">' not in page and '__CABINET__' not in page
            assert json.JSONDecoder().raw_decode(page.split("const data=",1)[1])[0]["chart"]["chart_id"]==11549
            os.environ["NOTESCOPE_STATIC"] = str(root/"missing.zip")
            clear()
            assert not appearance.enabled()
            (root/"missing.zip").write_bytes(b"invalid")
            clear()
            assert not appearance.enabled()
            row=dict(level="14",level_value=14.3,difficulty=3,notes=dict(total=6,tap=3))
            music_source.store_facts([dict(id=1549,title=p["title"],private="LOCAL_ONLY",
                                     difficulties={"dx":[dict(row,path="LOCAL_ONLY")]})])
            facts = root / "music-facts-v1.json"
            assert "LOCAL_ONLY" not in facts.read_text("utf8")
            with patch.object(music_source, "cache", None):
                assert recap.chart_info(p,music_source.chart_catalog())["level_value"]=="14.3"
                facts.write_bytes(b"broken")
                assert not music_source.chart_catalog()
        finally:
            clear()


def check_share():
    import zipfile
    from urllib.parse import unquote
    assert recap.review_stem("Trrricksters!!") == "Trrricksters!!-review"
    assert recap.review_stem(" .. ") == "NoteScope-review"
    assert recap.review_stem("con.mp3").startswith("_")
    assert recap.review_stem("../a:*?") == "_a___-review"
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        song = "舞曲 #%&!!"
        project = make()
        project["title"] = song
        recap.write_page(folder, project, 0, 14, 6)
        (folder / "NoteScope.mp4").write_bytes(b"test-only")
        (folder / "training.sqlite3").write_bytes(b"private")
        target = recap.write_review_zip(folder, song, folder)
        stem = song + "-review"
        assert target.name == stem + ".zip"
        with zipfile.ZipFile(target) as z:
            assert set(z.namelist()) == {stem+"/"+stem+ext for ext in (".html",".mp4")}
            html = z.read(stem+"/"+stem+".html").decode()
            assert 'src="'+stem+'.mp4"' in unquote(html)
            assert '<video controls playsinline src="NoteScope.mp4"' not in html
            assert b"test-only" == z.read(stem+"/"+stem+".mp4")
        try:
            recap.write_review_zip(folder, song, folder)
        except FileExistsError:
            pass
        else:
            raise AssertionError("preserve an existing review")
        target.unlink()
        from unittest.mock import patch
        # The caller and the status request may use different spellings
        # of the same export root (Finder, symlinked parent, relative path).
        sub = folder / "child"
        sub.mkdir()
        alias = sub / ".."
        if sys.platform != "win32":
            alias = folder / "root-alias"
            alias.symlink_to(folder, target_is_directory=True)
        with patch.object(recap, "_save_summary", side_effect=ImportError):
            viewer = recap.write_test_viewer(alias, song)
        for name in ("video", "html", "zip"):
            assert Path(viewer[name]).is_absolute()
            assert Path(viewer[name]) == Path(viewer[name]).resolve(strict=True)
        assert "summary_warning" in viewer and "summary" not in viewer
        assert Path(viewer["video"]).read_bytes() == b"test-only"
        assert Path(viewer["html"]).read_bytes() == html.encode()
        manifest = folder / "viewer.json"
        manifest.write_text(json.dumps(viewer), "utf8")
        assert recap.checked_test_viewer(folder, song) == viewer
        assert recap.checked_test_viewer(alias, song) == viewer
        if sys.platform != "win32":
            html_path = Path(viewer["html"])
            saved = html_path.rename(html_path.with_suffix(".original"))
            try:
                html_path.symlink_to(folder / "training.sqlite3")
                safe = recap.checked_test_viewer(alias, song)
                assert "html" not in safe and "warning" in safe
            finally:
                if html_path.is_symlink():
                    html_path.unlink()
                saved.rename(html_path)
        for key, wrong in (("html", folder / "review.html"), ("zip", folder / "NoteScope.mp4"),
                           ("video", folder.parent / "other.mp4"), ("summary", folder / "job.json")):
            manifest.write_text(json.dumps({**viewer, key: str(wrong), "project": "private"}), "utf8")
            safe = recap.checked_test_viewer(folder, song)
            assert key not in safe and "project" not in safe and "warning" in safe
        manifest.write_text("{", "utf8")
        assert set(recap.checked_test_viewer(folder, song)) == {"warning"}
        with zipfile.ZipFile(viewer["zip"]) as z:
            assert len(z.namelist()) == 2
            assert all(name.endswith((".mp4", ".html")) for name in z.namelist())


def check_offline_summary():
    import arcade
    from PIL import Image
    from unittest.mock import patch

    project = dict(make(), mirror="both", video_mirror="left-right", difficulty="DX MASTER 14+",
                   chart_id=11549, title="本机测试 </script> # 曲名",
                   model_review=dict(mode="test", low_coverage=False, coverage=5/6))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        recap.write_page(folder, project, 0, 14, 6)
        html = (folder / "review.html").read_text("utf8")
        data = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])[0]
        total, step, bins, top, weak = recap._poster_groups(data)
        assert step == 5 and len(bins) == 3 and top and not weak
        assert total["pending"] == 1 and total["drops"] == 4
        assert total["layers"]["PERFECT"] == .375
        assert all(b["hi"] > b["lo"] for b in bins[:2])  # Separate members of one BREAK group.
        assert bins[1]["pending"] == 1 and bins[1]["drops"] == 1

        (folder / "NoteScope.mp4").write_bytes(b"synthetic only")
        with patch.dict(sys.modules, {"playwright": None, "playwright.sync_api": None}), \
                patch("subprocess.Popen", side_effect=AssertionError("no browser")), \
                patch.object(arcade, "txt", wraps=arcade.txt) as drawn:
            viewer = recap.write_test_viewer(folder, project["title"])
        assert "summary" in viewer and "summary_warning" not in viewer, viewer
        png = Path(viewer["summary"])
        assert png == folder.resolve() / (data["fileStem"] + ".png")
        with Image.open(png) as im:
            assert im.format == "PNG" and im.size == (1680, 1210)
            im.load()
            assert im.getpixel((565, 68)) == (186, 248, 241)  # Game mirror badge.
            assert im.getpixel((940, 429)) == (115, 89, 187)  # Pending marker.
            assert (240, 150, 34) in im.crop((204, 443, 1578, 600)).getdata()
        labels = [str(call.args[3]) for call in drawn.call_args_list]
        assert {"谱面镜像 · 全反", "DX", "11549", "6", "4 颗", "1 颗", "模型独立测试 · 未核分"} <= set(labels)
        assert not any("左右反" in label for label in labels)
        (folder / "viewer.json").write_text(json.dumps(viewer), "utf8")
        assert recap.checked_test_viewer(folder, project["title"]) == viewer
        before = png.read_bytes()
        try:
            recap._save_summary(html, png)
        except FileExistsError:
            pass
        else:
            raise AssertionError("preserve an existing summary")
        assert png.read_bytes() == before

        # Sparse coverage must never turn into an achievement or a zero loss claim.
        project["model_review"].update(low_coverage=True, coverage=0)
        project["events"] = [e for e in project["events"] if e.get("pending")]
        project["achievement"] = 101.
        recap.write_page(folder, project, 5, 5, 3)
        with patch.object(arcade, "txt", wraps=arcade.txt) as drawn:
            recap._save_summary((folder / "review.html").read_text("utf8"), folder / "sparse.png")
        labels = [str(call.args[3]) for call in drawn.call_args_list]
        assert {"判定覆盖率，达成率未知", "0.0%", "待核，损失未知", "3 / 6"} <= set(labels)
        assert "Achievement" not in labels and "101.0000%" not in labels and "0.0000%" not in labels

        # Exclude pending notes from the configuration ranking's denominator.
        data["timeline"]["counts"] = {"单点": 13}
        sample = dict(cfg="单点", t=1, grade="GOOD", pending=False, bounds=[.1, .1])
        data["events"] = [sample]*3 + [dict(sample, pending=True)]
        weak = recap._poster_groups(data)[4]
        assert weak[0]["seen"] == 12 and weak[0]["ratio"] == .25
        data["timeline"]["counts"]["单点"] = 12
        assert not recap._poster_groups(data)[4]


def check_page():
    p = make()
    before = json.dumps(p)
    with tempfile.TemporaryDirectory() as root:
        def load(start=1., duration=11.):
            recap.write_page(Path(root), p, start, duration, 4, 60)
            html = (Path(root) / "review.html").read_text("utf8")
            assert "__RECAP_SCRIPT__" not in html and "__NOTESCOPE_DATA__" not in html
            assert p["title"] not in html and 'id="poster"' in html
            return json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])[0]

        data = load()
        assert json.dumps(p) == before
        assert data["fps"] == 60 and data["title"] == p["title"]
        assert data["timeline"]["counts"] == {"单点": 3, "长按": 1}
        a, b, todo, hold, unknown = data["events"]
        assert a["pool"] == b["pool"] == [2, 2, 1] and a["t"] == 1.
        assert a["cfg"] == "单点" and a["nt"] == "BREAK"
        assert todo["pending"] and todo["bounds"] is None
        assert hold["cfg"] == "长按" and hold["bounds"][0] > 0
        assert unknown["cfg"] == "未定位" and unknown["note"] is None
        assert data["stats"]["byType"]["BREAK"]["loss"] == "0.37500"
        assert "pool" not in load(1, 6)["events"][0]
        assert not load(12, 2)["events"]
        p["events"].clear()
        p["notes"].clear()
        assert not load()["timeline"]["counts"]


if __name__ == "__main__":
    check_patterns()
    check_page()
    check_share()
    check_offline_summary()
    check_header()
    check_mirror_badges()
    check_local_assets()
    check_technique()
    check_simai()
    print("recap OK")
