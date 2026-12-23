"""Optional local artwork. The application package contains no user archive."""
from __future__ import annotations

import base64
from functools import lru_cache
import io
import os
from pathlib import Path
import zipfile

from PIL import Image, ImageFont

FONTS = {
    "latin": "Torus SemiBold.otf",
    "display": "FOT-NewRodin Pro EB.otf",
    "cn": "ResourceHanRoundedCN-Bold.ttf",
}
LEVELS = ("BASIC","ADVANCED","EXPERT","MASTER","Re:MASTER")


def home():
    override = os.environ.get("NOTESCOPE_TASK_HOME")
    return Path(override).expanduser() if override else Path.home()/".notescope"


def archive():
    custom = os.environ.get("NOTESCOPE_STATIC")
    if custom is not None:
        if not custom.strip():
            return None
        file = Path(custom).expanduser()
    else:
        file = home()/"static.zip"
        pointer = home()/"static.path"
        if not file.is_file() and pointer.is_file() and pointer.stat().st_size < 4096:
            file = Path(pointer.read_text("utf-8-sig").strip()).expanduser()
    if file.is_absolute() and not str(file).startswith(("\\\\","//")) and file.suffix.lower()==".zip" and file.is_file():
        return file


@lru_cache(maxsize=48)
def raw(name):
    # Only fixed resource names and numeric jacket IDs are requested. Never
    # extract arbitrary archive members into the working or install directory.
    try:
        file=archive()
        if file is None:
            return
        with zipfile.ZipFile(file) as z:
            entry=z.getinfo("static/"+name)
            if not 0 < entry.file_size <= 20*1024*1024:
                return
            return z.read(entry)
    except (OSError,KeyError,RuntimeError,ValueError,zipfile.BadZipFile):
        return


@lru_cache(maxsize=36)
def picture(name):
    path="mai/cover/"+str(name)+".png" if type(name) is int else "mai/pic/"+name+".png"
    data=raw(path)
    if not data:
        return
    try:
        with Image.open(io.BytesIO(data),formats=["PNG"]) as img:
            if img.width*img.height <= 5500000:
                return img.convert("RGBA")
    except (OSError,ValueError,Image.DecompressionBombError):
        return


@lru_cache(maxsize=1)
def enabled():
    return picture("circle/b50") is not None and picture("circle/design") is not None


@lru_cache(maxsize=72)
def sprite(name,w,h,fit="contain"):
    pic=picture(name)
    if pic is None:
        return
    # These icons have an asymmetric transparent margin in the artwork.
    # Align the visible medal below the caption, including the plus sign.
    if isinstance(name, str) and name.startswith("UI_MSS_MBase_Icon_"):
        bounds = pic.getbbox()
        if not bounds:
            return
        pic = pic.crop(bounds)
    if fit=="contain":
        scale=min(w/pic.width,h/pic.height)
        w,h=max(1,round(pic.width*scale)),max(1,round(pic.height*scale))
    return pic.resize((w,h),Image.Resampling.LANCZOS)


def paste(im,name,rect,fit="contain"):
    x,y,w,h=rect
    part=sprite(name,w,h,fit)
    if part is None:
        return False
    im.paste(part,(x+(w-part.width)//2,y+(h-part.height)//2),part)
    return True


def font(role,size):
    data=raw("font/"+FONTS[role])
    if data:
        try:
            return ImageFont.truetype(io.BytesIO(data),size)
        except (OSError,ValueError):
            return


def image_uri(key,w,h):
    img=sprite(key,w,h)
    if img is None:
        return ""
    out=io.BytesIO()
    img.save(out,format="PNG",optimize=True)
    return "data:image/png;base64,"+base64.b64encode(out.getvalue()).decode("ascii")


@lru_cache(maxsize=10)
def subset(role,letters):
    # Avoid shipping full CJK fonts. If the optional subsetting tools or
    # permission to embed are absent, keep the page's system-font fallback.
    try:
        from fontTools import subset as ft
        from fontTools.ttLib import TTFont
        data=raw("font/"+FONTS[role])
        if not data:
            return ""
        face=TTFont(io.BytesIO(data),recalcTimestamp=False)
        if face["OS/2"].fsType & (2|0x100|0x200):
            return ""
        options=ft.Options()
        options.recalc_timestamp=False
        sub=ft.Subsetter(options=options)
        sub.populate(text=letters)
        sub.subset(face)
        face.flavor="woff"
        target=io.BytesIO()
        face.save(target)
        return "data:font/woff;base64,"+base64.b64encode(target.getvalue()).decode("ascii")
    except Exception:
        return ""


def badge_name(combo):
    if combo in ("FC","FC+","AP","AP+"):
        return "UI_MSS_MBase_Icon_"+combo.replace("+","p")


def rank_name(rank):
    name=str(rank or "").upper().replace("＋","+")
    if name in ("D","C","B","BB","BBB","A","AA","AAA","S","S+","SS","SS+","SSS","SSS+"):
        return "circle/UI_TTR_Rank_"+name.replace("+","p")


def web_assets(data,ui):
    if not enabled():
        return "",{}
    chart=data["chart"]
    scripts = set(chr(i) for i in range(32,127))
    scripts.update(ui+"达成率当前未核实待核已识别掉分百分比集中段筛选颗长纵连短子弹扫键轴交互星错位散打触摸全谱面暂缺少样本权限标准绝赞转圈绿灰黄橙粉")
    scripts.update(str(data))
    latin="".join(chr(i) for i in range(32,127))+"−–—…·★☆↑↓→×"
    specs=[("Torus","latin",latin),("Rodin","display",latin),("RoundCN","cn","".join(sorted(scripts)))]
    sheet=[]
    for family,role,letters in specs:
        uri=subset(role,letters)
        if uri:
            sheet.append("@font-face{font-family:"+family+";src:url("+uri+") format('woff');font-weight:100 1000;font-display:swap}")
    kind={"dx":"DX","standard":"SD"}.get(chart.get("chart_type"))
    rank=rank_name(data["hud"].get("rank"))
    badge=badge_name(data["hud"].get("combo"))
    assets={
        "back":("circle/b50",1120,1280),
        "title":("circle/title_lengthen",450,100),
        "bar":("circle/design",950,90),
        "band":("progress_big",993,43),
        "colors":("sl_diff",250,20),
        "jacket":(chart.get("song_id"),244,244),
        "family":(kind,140,52),
        "medal":(badge,80,80),
        "rank":(rank,256,120),
        "spark":("UI_GAM_Gauge_DXScoreIcon_03",60,36),
        "tag":("d_"+str(LEVELS.index(chart['difficulty'])),70,30) if chart.get('difficulty') in LEVELS else None,
    }
    urls={}
    for name,source in assets.items():
        if not source or not source[0]:
            continue
        uri=image_uri(*source)
        if uri:
            urls[name]=uri
    return "\n".join(sheet),urls
