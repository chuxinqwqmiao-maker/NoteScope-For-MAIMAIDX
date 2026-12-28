"""NoteScope circle graphics. Unit coordinates are 1080p pixels."""
import base64,functools,io,math,os,zlib
from pathlib import Path
import appearance
from PIL import Image,ImageDraw,ImageFont,ImageColor,ImageChops
from core import KINDS,tm,statistics,loss_text,run,box,crop,mirror_mask
import subprocess as sp

HOME=Path(__file__).resolve().parent
nunito=zlib.decompress(base64.b64decode((HOME/'Nunito.b64').read_bytes()))
navy='#241654';ink='#352457';sky='#20dfeb';white='#ffffff';muted='#72658a'
base='#5d2b94'
grades=['PERFECT','GREAT','GOOD','MISS']
light=['#ff892e','#ff419f','#32ed72','#b2b5c0']
deep=['#915100','#ae075a','#036f38','#454953']
note_colors=['#ff8ec5','#ffe15b','#4de2ff','#60efba','#ff8a43']
labels={'P1':0,'P2':0,'PERFECT':0,'GREAT':1,'G1':1,'G2':1,'G3':1,'GOOD':2,'MISS':3}
def group(e):
    if e.get('pending'):return None
    g=e.get('grade')
    if g in ('P1','P2','PERFECT','G1','G2','G3') and e.get('nt')!='BREAK':return None
    return labels.get(g)
def recent_hits(events,n):
    """Keep two nearby slide results readable even when the tail times differ."""
    if not n:return
    end=events[n-1]
    for i in range(n-1,-1,-1):
        hit=events[i]
        elapsed=end['t']-hit['t']
        if elapsed>.125:break
        if elapsed<=.045 or star_role(end)==star_role(hit)=='tail':
            if group(hit) is not None:yield hit

def border(t,events,n,enabled):
    # Split the frame horizontally by judgment for simultaneous losses.
    tile=Image.new('RGB',(16,16),base)
    if not enabled or not n:return tile
    last=events[n-1]['t']
    age=t-last
    if not -1/60<=age<.48:return tile
    groups=[]
    for e in recent_hits(events,n):
        g=group(e)
        if g not in groups:groups.append(g)
    mix=min(1,max(0,(.48-age)/.37))**1.4
    # A sustained orange frame can otherwise hide the second BREAK.
    # Dip before the next same-colour hit, never on its own display frame.
    # Adjacent frames and simultaneous split colours stay fully visible.
    if enabled and n < len(events) and len(groups)==1 and group(events[n])==groups[0]:
        gap=events[n]['t']-last
        if .031<=gap<.40:
            # The first displayed frame may be up to half a 30 Hz
            # refresh late. Never dim it, even in a 60 Hz burst.
            hold=min(.086,max(.0167,gap*.29))
            transition=max(0.,min(1.,(age-hold)/(gap*.88-hold)))
            mix=min(mix,.15+.85*(1.-transition)**1.35)
    for i,g in enumerate(groups):
        rgb=tuple(round(a+(b-a)*mix) for a,b in zip(ImageColor.getrgb(base),ImageColor.getrgb(light[g])))
        tile.paste(rgb,(0,round(16*i/len(groups)),16,round(16*(i+1)/len(groups))))
    return tile

@functools.lru_cache(192)
def font(size,cjk=False):
    custom=os.getenv('NOTESCOPE_CJK_FONT' if cjk else 'NOTESCOPE_FONT')
    if custom and Path(custom).is_file():
        try:return ImageFont.truetype(custom,size)
        except OSError:pass
    if appearance.enabled():
        loaded=appearance.font('cn' if cjk else 'latin',size)
        if loaded:return loaded
    if cjk:
        for f,i in [('msyhbd.ttc',0),('msyh.ttc',0),('simhei.ttf',0),('YuGothB.ttc',0),('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',2),('/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc',2),
                    ('/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc',2),('/usr/share/fonts/OTF/NotoSansCJKsc-Bold.otf',0),
                    ('/System/Library/Fonts/PingFang.ttc',0),('/System/Library/Fonts/Supplemental/Songti.ttc',0),
                    ('/System/Library/Fonts/STHeiti Medium.ttc',0),('PingFang.ttc',0)]:
            try:return ImageFont.truetype(f,size,index=i)
            except OSError:pass
    return ImageFont.truetype(io.BytesIO(nunito),size)
def face(s,z):
    return font(z,any(ord(c)>0x2fff for c in str(s)))
def txt(d,x,y,s,z,c=white,align='lm',width=None,bold=0):
    s=' '.join(str(s).split())[:100]
    f=face(s,z)
    if width:
        while z>13 and f.getlength(s)>width:
            z-=1;f=face(s,z)
        if f.getlength(s)>width:
            while s and f.getlength(s+'…')>width:s=s[:-1]
            s+='…'
    # Center the visible glyphs, independent of the local font's vertical metrics.
    b=f.getbbox(s)
    x-=0 if align[0]=='l' else (b[2]+b[0])/(2 if align[0]=='m' else 1)
    d.text((round(x),round(y-(b[1]+b[3])/2)),s,c,f,stroke_width=bold,stroke_fill=c)
def gradient(size,a,b):
    im=Image.new('RGB',(1,2),a);im.putpixel((0,1),ImageColor.getrgb(b))
    return im.resize(size,Image.Resampling.BILINEAR)
def star(d,x,y,r,c,arms=4,inner=.34):
    pts=[]
    for i in range(arms*2):
        a=math.pi*i/arms;l=r if i%2==0 else r*inner
        pts.append((round(x+l*math.sin(a)),round(y-l*math.cos(a))))
    d.polygon(pts,c)
def source_crop(meta,event,proj):
    """Read only the verified source frame. No class art, text drawing or inpainting."""
    if event.get('basis')!='judge' or event.get('pending') or not event.get('show_zoom',True):
        return None
    if 'evidence_region' not in event or 'evidence_time' not in event:return None
    try:
        x,y,w,h=box(event['evidence_region'])
        W,H=meta['width'],meta['height']
        cx,cy=x+w/2,y+h/2
        angle=event.get('evidence_rotation')
        if angle is None:
            angle=0
            for area in (proj.get('capture'),proj.get('ring')):
                if not area:continue
                a,b,c,d=area
                if a<=cx<=a+c and b<=cy<=b+d:
                    dx=(cx-a)/c-.5;dy=(cy-b)/d-.5
                    if math.hypot(dx,dy)>.16:angle=math.degrees(math.atan2(dx,-dy))
                    break
        radians=math.radians(angle)
        co,si=math.cos(radians),math.sin(radians)
        # Use the longer dimension of the tight pre-rotation box. Pad the
        # decoder crop with actual neighbouring pixels so corners are real.
        span=max(w*W,h*H)*1.07
        if min(w*W,h*H)<9 or span<35 or w*h>.35:return None
        tw,th=284,169
        step=span/tw
        dx=step*(abs(co)*tw+abs(si)*th)/2
        dy=step*(abs(si)*tw+abs(co)*th)/2
        X,Y=cx*W,cy*H
        if min(X-dx,W-X-dx,Y-dy,H-Y-dy)<0:return None
        l=max(0,2*int((X-dx-4)/2));top=max(0,2*int((Y-dy-4)/2))
        r=min(W//2*2,2*math.ceil((X+dx+4)/2));bt=min(H//2*2,2*math.ceil((Y+dy+4)/2))
        t=max(0,min(event['evidence_time'],meta['duration']-.08))
        raw=run(['ffmpeg','-v','error','-nostdin','-ss',str(t),'-protocol_whitelist','file','-i',meta['video'],
                 '-vf',f'crop={r-l}:{bt-top}:{l}:{top}','-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-'],timeout=15)
        if len(raw)!=(r-l)*(bt-top)*3:return None
        im=Image.frombytes('RGB',(r-l,bt-top),raw)
        ac=co*step;bs=si*step
        # Rotation is measured in the upright cabinet, center in the raw frame.
        mask=mirror_mask(proj.get('video_mirror','none'))
        sx,sy=(-1 if mask&1 else 1),(-1 if mask&2 else 1)
        transform=(sx*ac,-sx*bs,X-l-sx*(tw*ac/2-th*bs/2),
                   sy*bs,sy*ac,Y-top-sy*(tw*bs/2+th*ac/2))
        return im.transform((tw,th),Image.Transform.AFFINE,transform,Image.Resampling.BICUBIC)
    except (OSError,ValueError,TypeError,sp.SubprocessError):
        return None

orbit=zlib.decompress(base64.b64decode((HOME/'Orbit.b64').read_bytes()))
pink='#fb369a';lemon='#fff354';purple='#742ed4';pale='#fff3fb'
@functools.lru_cache(64)
def headline(z):
    custom=os.getenv('NOTESCOPE_DISPLAY_FONT')
    if custom and Path(custom).is_file():
        try:return ImageFont.truetype(custom,z)
        except OSError:pass
    if appearance.enabled():
        loaded=appearance.font('display',z)
        if loaded:return loaded
    return ImageFont.truetype(io.BytesIO(orbit),z)
def heavy(d,x,y,text,z,color,align='mm',bound=None):
    f=headline(z)
    while bound and f.getlength(text)>bound and z>10:z-=1;f=headline(z)
    a,b,c,e=f.getbbox(text)
    x-=0 if align=='lm' else c if align=='rm' else (a+c)/2
    d.text((round(x),round(y-(b+e)/2)),text,color,f)
def ring(d,x,y,r,c,w):
    d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=w)
def grid(im,step,col):
    d=ImageDraw.Draw(im)
    for i in range(-im.height,im.width+step,step):d.line((i,0,i+im.height*.28,im.height),col)
    for i in range(-im.width,im.height+step,step):d.line((0,i,im.width,i-im.width*.12),col)
def tile(d,x,y,r,front):
    d.polygon([(x,y-r),(x+r,y-r//2),(x+r,y+r//2),(x,y+r),(x-r,y+r//2),(x-r,y-r//2)],ink)
    d.polygon([(x,y-r+2),(x+r-2,y-r//2),(x,y),(x-r+2,y-r//2)],lemon)
    d.polygon([(x+1,y+1),(x+r-2,y-r//2+2),(x+r-2,y+r//2-1),(x+1,y+r-2)],sky)
    d.polygon([(x-1,y+1),(x-r+2,y-r//2+2),(x-r+2,y+r//2-1),(x-1,y+r-2)],front)
def section(d,y,title,tag):
    d.rounded_rectangle((9,y,500,y+38),13,navy)
    d.rectangle((9,y+19,500,y+38),navy)
    d.ellipse((23,y+6,49,y+32),pink,white,2)
    ring(d,36,y+19,6,white,2)
    d.ellipse((38,y+9,45,y+16),lemon)
    txt(d,61,y+18,title,21,white)
    heavy(d,464,y+18,tag,15,'#ffcbea','rm')
    d.polygon([(473,y+12),(486,y+19),(473,y+26)],lemon)
@functools.lru_cache(4)
def medal(code):
    # Draw oversized so the bevel and the small plus stay clear after encoding.
    im=Image.new('RGBA',(252,174))
    d=ImageDraw.Draw(im)
    gold=code.startswith('AP')
    plus=code.endswith('+')
    front,back,edge=('#fff392','#ffac30','#6b3017') if gold else ('#adfff2','#27e2e9','#173477')
    points=[(10,84),(36,20),(204,20),(240,84),(209,149),(40,149)]
    d.polygon([(x,y+9) for x,y in points],edge)
    d.polygon(points,white)
    d.polygon([(21,84),(44,29),(199,29),(228,84),(201,139),(47,139)],back)
    d.polygon([(21,84),(44,29),(199,29),(217,62),(41,109)],front)
    heavy(d,124,85,code,68,edge,bound=169)
    if plus:
        for x,y,r in [(36,30,27),(208,134,21)]:
            star(d,x,y,r,edge);star(d,x,y,r-7,white)
    return im.resize((84,58),Image.Resampling.LANCZOS)

def result_strip(im,proj):
    from core import result_hud
    data=result_hud(proj)
    d=ImageDraw.Draw(im)
    badge=data['combo']
    d.rounded_rectangle((10,99,500,164),13,navy)
    d.line((210,109,210,153),'#6b5096',2)
    d.line((412,109,412,153),'#6b5096',2)
    txt(d,455,115,'FC/AP',15,'#cebdeb','mm')
    if badge:
        chip=medal(badge).resize((63,40),Image.Resampling.LANCZOS)
        im.paste(chip,(424,123),chip)
    else:
        unresolved=(proj.get('model_review',{}).get('chain') or {})
        pending=unresolved.get('pending') and not unresolved.get('misses') and not data['clip']
        txt(d,455,143,'待核' if pending else '—',17 if pending else 22,'#cebdeb','mm')
    score=data['achievement']
    title='Achievement'
    if data['rank']:title+='   '+str(data['rank'])
    txt(d,109,115,title,15,'#f8cbf1','mm',183)
    if score is None:txt(d,109,143,'—',23,lemon,'mm')
    else:heavy(d,109,143,f'{score:.4f}%',24,lemon,bound=183)
    maximum=data['max_combo'];total=data['total']
    caption='COMBO/MAX COMBO'
    txt(d,312,115,caption,15,'#b1f8ff','mm',184)
    value=f'{maximum:,}' if maximum is not None else '—'
    if data.get('max_combo_range'):
        value='–'.join(f'{v:,}' for v in data['max_combo_range'])
    txt(d,311,143,value+' / '+(f'{total:,}' if total else '—'),26,white,'mm',183,0)

def _mirror_row(d,proj,left,y):
    from recap import mirror_badge
    badge=mirror_badge(proj)
    if not badge:return False
    label=badge['label']
    w=math.ceil(face(label,16).getlength(label))+14
    d.rounded_rectangle((left,y-10,left+w,y+10),6,badge['fill'])
    txt(d,left+w/2,y,label,16,badge['ink'],'mm')
    return True


def _resource_header(im,proj,meta):
    from core import result_hud
    hud=result_hud(proj)
    d=ImageDraw.Draw(im)
    # The art uses the song ID. The visible number belongs to the chart.
    jacket=meta.get('song_id')
    if jacket and appearance.picture(jacket) is not None:
        d.rounded_rectangle((10,46,128,164),9,white,navy,2)
        appearance.paste(im,jacket,(15,51,109,109))
        grade=appearance.rank_name(hud.get("rank"))
        if grade:appearance.paste(im,grade,(53,124,83,43))
        left=134
    else:
        left=10
    d.text((14,23),'NoteScope',white,headline(20),anchor='lm',stroke_width=2,stroke_fill=navy)
    family={'dx':'DX','standard':'SD'}.get(meta['chart_type'])
    if not family or not appearance.paste(im,family,(163,5,95,35)):
        txt(d,210,23,{'DX':'DX','SD':'标准'}.get(family,'—'),17,navy,'mm',96)
    rank=meta.get('difficulty') or '—'
    value=meta['level_value'] or ('Lv.'+meta['level'] if meta['level'] else '')
    idx=appearance.LEVELS.index(rank) if rank in appearance.LEVELS else None
    d.rounded_rectangle((277,6,410,40),10,white)
    if idx is None or not appearance.paste(im,'d_'+str(idx),(279,8,130,31),'fill'):
        d.rounded_rectangle((279,8,408,38),9,navy)
    txt(d,344,23,(rank+' '+value).strip(),19,navy if idx in (1,4) else white,'mm',122)
    txt(d,497,23,('%g BPM'%proj['bpm']) if proj['bpm'] else 'BPM  —',17,navy,'rm',80)
    d.rounded_rectangle((left,46,500,164),11,white,navy,2)
    d.rounded_rectangle((left+3,49,497,102),9,white)
    title=' '.join(str(proj['title']).split())
    large=face(title,26).getlength(title)<=500-left-24
    tag='ID '+str(meta['chart_id'] or '—')
    if _mirror_row(d,proj,left+9,89):
        txt(d,(left+500)/2,63,title,23,navy,'mm',500-left-18)
    else:
        txt(d,(left+500)/2,68,title,26 if large else 23,navy,'mm',500-left-18)
        appearance.paste(im,'sl_diff',(left+13,87,82,7))
    txt(d,487,90,tag,15,'#605282','rm',95)
    d.rounded_rectangle((left,102,500,164),10,navy)
    d.rectangle((left,102,500,118),navy)
    mid=(500+left-60)//2
    for i in (mid,439):d.line((i,111,i,155),'#7762b4',1)
    x=(left+mid)//2
    txt(d,x,118,'Achievement',15,'#ffaede','mm',mid-left-8)
    score=hud['achievement']
    txt(d,x,143,'—' if score is None else f'{score:.4f}%',25,lemon,'mm',mid-left-10,0)
    x=(mid+439)//2
    txt(d,x,118,'COMBO/MAX COMBO',14,'#a6f6ff','mm',439-mid-8)
    maximum=hud['max_combo']
    value=f'{maximum:,}' if maximum is not None else '—'
    if hud.get('max_combo_range'):
        value='–'.join(f'{v:,}' for v in hud['max_combo_range'])
    total=hud['total']
    txt(d,x,143,value+' / '+(f'{total:,}' if total else '—'),23,white,'mm',432-mid)
    medal_name=appearance.badge_name(hud.get('combo'))
    txt(d,469,115 if medal_name else 118,'FC/AP',14,'#dcc9ff','mm')
    if not medal_name or not appearance.paste(im,medal_name,(444,124,50,38)):
        state=proj.get('model_review',{}).get('chain') or {}
        unknown=state.get('pending') and not state.get('misses') and not hud['clip']
        txt(d,469,143,hud.get('combo') or ('待核' if unknown else '—'),17,white,'mm',52)


def _resource_title(im,y,title,tag):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((9,y,500,y+38),13,'#6f2e91')
    d.rectangle((9,y+19,500,y+38),'#6f2e91')
    if not appearance.paste(im,'circle/design',(10,y-3,490,44)):
        d.rounded_rectangle((22,y+2,488,y+36),10,white)
    txt(d,63,y+19,title,20,navy,'lm',158)
    heavy(d,446,y+19,tag,14,'#8739b4','rm',177)


@functools.lru_cache(maxsize=1)
def _resource_stage():
    im=gradient((488,148),'#482090','#24164d')
    appearance.paste(im,'UI_CMN_BG_grid_00',(0,-165,488,488))
    appearance.paste(im,'bg_shines',(0,-35,488,216))
    for x in (-137,375):appearance.paste(im,'center',(x,-51,250,250))
    appearance.paste(im,'UI_GAM_Gauge_DXScoreIcon_03',(21,13,44,27))
    appearance.paste(im,'UI_GAM_Gauge_DXScoreIcon_03',(423,108,44,27))
    return im


def frame(proj,visible,total):
    from recap import chart_info
    meta=chart_info(proj)
    skin=appearance.enabled()
    if skin:
        im=appearance.sprite("circle/b50",756,864).convert('RGB').crop((123,0,633,864))
        _resource_header(im,proj,meta)
        d=ImageDraw.Draw(im)
    else:
        im=gradient((510,864),'#ff91cf','#ff3095')
        grid(im,22,'#ffaddb')
        d=ImageDraw.Draw(im)
        for x,y,r in [(432,81,132),(76,659,138),(55,55,63)]:
            ring(d,x,y,r,'#ffccdf',4);ring(d,x,y,r-10,white,1)
        # Keep the stage below the result strip, also for raw evidence.
        d.ellipse((14,9,47,42),white,navy,2)
        ring(d,30,25,12,pink,5);ring(d,30,25,6,sky,3)
        d.ellipse((34,10,46,22),lemon,navy,2)
        d.text((56,24),'NoteScope',white,headline(21),anchor='lm',stroke_width=2,stroke_fill=navy)
        kind={'dx':'DX','standard':'标准'}.get(meta['chart_type'],'—')
        rank=meta['difficulty']
        value=meta['level_value'] or ('Lv.'+meta['level'] if meta['level'] else '')
        diff=' '.join(filter(None,[rank,value])) or '—'
        accent={'Re:MASTER':'#9c58c6','MASTER':'#7935cd','EXPERT':'#d22052',
                'ADVANCED':'#b9500c','BASIC':'#008566'}.get(rank,'#534599')
        d.rounded_rectangle((211,8,262,42),15,{'DX':'#c82071','标准':'#007e89'}.get(kind,navy),white,2)
        txt(d,237,25,kind,18,white,'mm',43)
        d.rounded_rectangle((267,8,407,42),15,accent,white,2)
        txt(d,337,25,diff,18,white,'mm',127)
        txt(d,497,25,('%g BPM'%proj['bpm']) if proj['bpm'] else 'BPM  —',18,navy,'rm',84)
        d.rounded_rectangle((10,50,500,97),12,white,navy,2)
        tag="ID "+str(meta['chart_id'] or '—')
        safe=486-math.ceil(face(tag,15).getlength(tag))-11
        title=proj['title']
        if _mirror_row(d,proj,22,84):
            txt(d,255,63,title,20,navy,'mm',464)
        else:
            x=min(255,round(safe-min(face(title,29).getlength(title),safe-23)/2))
            txt(d,x,73,title,29,navy,'mm',min(safe-23,2*(x-23)))
        txt(d,486,82,tag,15,'#73658f','rm',95)
        result_strip(im,proj)
    d.rounded_rectangle((9,332,500,620),15,white,navy,2)
    heading=(_resource_title if skin else section)
    heading(im if skin else d,332,'片段掉分' if proj.get('clip') else '累计掉分','JUDGE DATA')
    d.rectangle((11,371,498,405),'#ffebf6')
    heavy(d,58,388,'NOTE',14,navy)
    txt(d,130,388,'总计',16,ink,'mm')
    for g,color in enumerate(light):
        x=179+41*g
        d.ellipse((x-14,374,x+14,402),color,ink,1)
    txt(d,410,387,'达成率损失',16,ink,'mm')
    for j,kind in enumerate(KINDS):
        y=424+36*j
        if j%2:d.rectangle((11,y-18,498,y+18),'#f7f3ff')
        d.rounded_rectangle((18,y-13,100,y+13),12,navy)
        heavy(d,59,y,kind,14,note_colors[j],bound=72)
    d.line((22,587,487,587),'#efddee',2)
    coverage=proj.get('model_review',{}).get('review_counts')
    suffix='未逐颗复核 %d'%coverage['unreviewed'] if coverage else '仅统计已识别判定'
    txt(d,482,602,suffix,16 if coverage else 15,muted,'rm',185)
    d.rounded_rectangle((9,630,500,854),16,white,navy,2)
    heading(im if skin else d,630,'掉分记录','JUDGE LOG')
    return im
@functools.lru_cache(40)
def letters(word,color,secondary=False):
    # Curve the baseline gently. Use a flat face with a single dark keyline.
    from PIL.ImageFilter import MaxFilter
    z=65 if not secondary else 39
    f=headline(z*2)
    w=math.ceil(f.getlength(word))+56
    mask=Image.new('L',(w,z*3+55))
    pen=28
    for letter in word:
        advance=f.getlength(letter)
        u=(pen+advance*.5-w*.5)/w
        cell=Image.new('L',(z*4,z*4))
        a,b,c,v=f.getbbox(letter)
        ImageDraw.Draw(cell).text((z*2-(a+c)/2,z*2-(b+v)/2),letter,255,f)
        cell=cell.rotate(-u*(12 if secondary else 21),resample=Image.Resampling.BICUBIC)
        pt=(round(pen+advance/2-z*2),round(mask.height/2-z*2+u*u*z*(.26 if secondary else .75)))
        mask.paste(255,pt,cell)
        pen+=advance
    outline=mask.filter(MaxFilter(11 if secondary else 15))
    out=Image.new('RGBA',mask.size)
    out.paste('#1e102f',(0,5),outline.filter(MaxFilter(5)))
    out.paste(white if secondary else '#241131',(0,0),outline)
    out.paste(color,(0,0),mask)
    out=out.crop(out.getbbox())
    fscale=min(.5,(190 if secondary else 407)/out.width)
    return out.resize((round(out.width*fscale),round(out.height*fscale)),Image.Resampling.LANCZOS)
def center(im,pic,x,y):
    im.paste(pic,(round(x-pic.width/2),round(y-pic.height/2)),pic)
def remaining(stats,baseline=101.):
    """Only known losses reduce the displayed estimate. A range stays a range."""
    rows=list(stats['byType'].values())
    if any(r.get('unknown') for r in rows):return None
    if not all(math.isfinite(r[k]) and r[k]>=0 for r in rows for k in ('lo','hi')):return None
    low=baseline-sum(r['hi'] for r in rows)
    high=baseline-sum(r['lo'] for r in rows)
    if low<-.00001 or high<low-1e-10:return None
    return (max(0,low),max(0,high))

def remaining_text(stats,baseline=101.):
    r=remaining(stats,baseline)
    if r is None:return '—'
    # The cabinet truncates to four fractional digits.
    a,b=(f'{math.floor(v*10000+1e-7)/10000:.4f}' for v in r)
    return (a if a==b else a+' – '+b)+'%'

def star_role(e):
    if e.get('nt')=='SLIDE' or e.get('slide_shape') or e.get('slide_text'):return 'tail'
    if e.get('star_head'):return 'head'
    return None

def star_pulses(proj,events):
    """One pulse per confirmed star; a WiFi route is a single note."""
    notes=proj.get('notes',[])
    hits={e.get('noteId'):e for e in events if group(e) is not None}
    unknown={e.get('noteId') for e in proj.get('events',[]) if e.get('pending')}
    times={}
    for item in proj.get('star_feedback',[]):
        if not isinstance(item,dict):continue
        i=item.get('noteId')
        t=item.get('t')
        if type(i)==int and i not in unknown and type(t) in (int,float) and 0<=t<=proj.get('duration',0):
            times[i]=t
    out=[]
    for index,note in enumerate(notes,1):
        if note.get('part') not in ('星头','滑尾') and note.get('type')!='slide':continue
        if note.get('k') not in range(1,9):continue
        e=hits.get(index)
        if not e and index not in times:continue
        out.append((e['t'] if e else times[index],index,note['k'],group(e) if e else None))
    return sorted(out)

def star_positions(pulses, fps, start=0.):
    """Keep same-frame stars on one key distinct. A loss stays on the line."""
    groups={}
    for t,idx,key,g in pulses:
        # Same rounding as video(), including the half-frame tie.
        bucket=math.floor((t-start+1.e-8)*fps+.5)
        groups.setdefault((bucket,key),[]).append((g is None,idx))
    positions={}
    for items in groups.values():
        for slot,(_,idx) in enumerate(sorted(items)):
            positions[idx]=(-32*slot,len(items)>1)
    return positions


def star_flash(d,x,y,age,g,crowded=False):
    """Visualise the instant of a star judgement on the corresponding rail."""
    if not 0<=age<.29:return
    radius=12-7*(age/.29)
    c=light[g] if g is not None else lemon
    star(d,x,y,radius+2,navy,5,.58)
    star(d,x,y,radius,c,5,.58)
    star(d,x,y,max(2,radius*.42),white,5,.54)
    if crowded:return
    for sign in (-1,1):
        star(d,x+sign*(13+round(age*53)),y,4*(1-age/.29),c,4,.51)

def star_label(e):
    if star_role(e)!='tail':return e['nt']
    route=e.get('slide_route')
    name='★'+route+'★' if route else 'WiFi' if e.get('slide_shape')=='wifi' else 'SLIDE'
    if e.get('nt')=='BREAK':name+=' BREAK'
    return name


def note_label(d,x,y,label,size,color,bound,align='mm'):
    """Use the chart's case-sensitive path and draw both stars without a font dependency."""
    if not label.startswith('★') or '★' not in label[1:]:
        return txt(d,x,y,label,size,color,align,bound)
    path,extra=label[1:].split('★',1)
    def measure():
        f=font(size)
        return (f.getlength(path),f.getlength(extra),round(size*.86)+3)
    length,suffix,icon=measure()
    while size>12 and length+suffix+2*icon>bound:
        size-=1
        length,suffix,icon=measure()
    if length+suffix+2*icon>bound:
        # Preserve both ends of an unusually long chained path. The complete
        # route is available in the review file and the HTML player.
        raw=path
        for n in range(min(len(path)-1,20),0,-1):
            path=raw[:(n+1)//2]+'…'+(raw[-(n//2):] if n>=2 else '')
            length,suffix,icon=measure()
            if length+suffix+2*icon<=bound:break
    width=length+suffix+2*icon
    left=x if align=='lm' else x-width if align=='rm' else x-width/2
    for shift in (0,icon+length):
        star(d,left+shift+(icon-1)/2,y,size*.47,color,5,.46)
    txt(d,left+icon,y,path,size,color,'lm')
    if extra:txt(d,left+2*icon+length+3,y,extra.lstrip(),size,color,'lm')


def stage(im,proj,n,seconds,e,patch,stats=None):
    from core import clip_baseline
    initial=clip_baseline(proj)
    live=remaining_text(stats,101. if initial is None else initial) if stats and proj.get('notes') else '—'
    review=proj.get('model_review') or {}
    sparse=review.get('mode')=='test' and review.get('low_coverage')
    if sparse:live='—'
    if appearance.enabled():
        stage=_resource_stage().copy()
        d=ImageDraw.Draw(stage)
    else:
        stage=gradient((488,148),'#39206c','#24164d')
        grid(stage,25,'#493177')
        d=ImageDraw.Draw(stage)
        for x,y,c in [(-8,72,pink),(496,70,sky)]:
            ring(d,x,y,86,'#674099',3);ring(d,x,y,70,c,5);ring(d,x,y,55,'#ae65ba',1)
        for x,y,r,c in [(45,37,7,lemon),(453,108,9,lemon),(425,22,5,white),(26,113,5,white)]:star(d,x,y,r,c)
    source=proj.get('judge_style')=='source'
    if e and source and patch is not None:
        stage.paste(patch.resize((249,148),Image.Resampling.LANCZOS),(0,0))
        d.rectangle((249,0,253,147),light[group(e)])
        if e.get('effect'):
            label=' '.join(x for x in (e['grade'],e.get('direction')) if x and x!='—')
            heavy(d,276,26,label,21,light[group(e)],'lm',190)
        else:txt(d,276,26,'判定原帧',17,white)
        note_label(d,267,70,star_label(e),22,white,129,'lm')
        txt(d,467,70,e['position'],21,white,'rm',65)
        txt(d,371,117,live,22,lemon,'mm',212)
    elif e and e.get('pair'):
        triple=len(e['pair'])==3
        h=16 if triple else 22
        for row,hit in enumerate(e['pair']):
            y=22+36*row if triple else 32+53*row
            g=group(hit)
            d.rounded_rectangle((12,y-h,476,y+h),13,'#160f35')
            ring(d,30,y,8,light[g],4)
            note_label(d,48,y,star_label(hit),18,white,113,'lm')
            name='TOO LATE' if g==3 and star_role(hit)=='tail' and hit.get('slide_text')=='TOO LATE' else grades[g]
            heavy(d,235,y,name,23 if triple else 30,light[g],'mm',140)
            direction=hit.get('direction')
            if direction in ('FAST','LATE') and g!=3:
                heavy(d,356,y,direction,22,'#78caff' if direction=='FAST' else '#ff8890','mm',81)
            txt(d,462,y,hit['position'],18,white,'rm',62)
        txt(d,244,127,live,23,lemon,'mm',431)
    elif e:
        g=group(e)
        direction=e.get('direction')
        show_dir=direction in ('FAST','LATE') and g!=3
        center(stage,letters(grades[g],light[g]),244,38 if show_dir else 56)
        if show_dir:
            center(stage,letters(direction,'#1881ef' if direction=='FAST' else '#fc3b46',True),244,91)
        d.rounded_rectangle((12,115,476,144),13,'#160f35')
        txt(d,126,129,live,19,lemon,'mm',212)
        label=star_label(e)
        if e.get('grade') not in grades:label+=' '+e['grade']
        if e.get('multiplicity',1)>1:label+=' x'+str(e['multiplicity'])
        if e.get('slide_route'):
            note_label(d,319,129,label,20,light[g],160)
        else:
            heavy(d,301,129,label,16,light[g],bound=125)
        txt(d,464,129,e['position'],18,white,'rm',60 if e.get('slide_route') else 94)
    elif sparse:
        txt(d,244,26,'判定覆盖率  ·  达成率暂不可估算',18,'#ffd7f3','mm',412)
        txt(d,244,74,f"{review['coverage']*100:.1f}%",47,lemon,'mm',377,1)
        txt(d,244,124,f"已判 {review['recognized']} / {review['total']} 颗  ·  待核 {proj['statistics']['pending']} 颗",17,white,'mm',366)
    else:
        caption='片段达成率估算' if proj.get('clip') else '实时达成率'
        formula='·101%- （已识别）' if initial is None else '·起始值- （已识别）'
        txt(d,244,26,caption+formula,18,'#ffd7f3','mm',412)
        if live=='—':txt(d,244,74,live,39,lemon,'mm')
        else:txt(d,244,74,live,47,lemon,'mm',377,1)
        tag='   '.join(filter(None,[proj.get('rank') if proj.get('combo') else None, '已记掉分  %d'%n if n else '暂无已记录掉分']))
        if proj.get('model_review',{}).get('mode')=='test':
            ai=(proj['model_review'].get('ai_review') or {}).get('applied',0)
            tag=('ONNX + AI' if ai else '本地 ONNX')+'   ·   全段待核 %d'%proj['statistics']['pending']
        txt(d,244,124,tag or ('已核实掉分   %d'%n if n else '暂无已核实的掉分'),17,white,'mm',366)
    mask=Image.new('L',stage.size)
    ImageDraw.Draw(mask).rounded_rectangle((0,0,487,147),13,255)
    ImageDraw.Draw(im).rounded_rectangle((8,170,501,323),16,white)
    im.paste(stage,(11,173),mask)
def panel(template,proj,events,n,seconds,active,patch=None):
    im=template.copy();d=ImageDraw.Draw(im)
    e=events[n-1] if active and n else None
    if e and proj.get('judge_style')!='source' and n>1:
        pairs=list(recent_hits(events,n))
        if len(pairs)>1:
            # Make the star readable when a tap lands on the same video frame.
            e=next((hit for hit in pairs if star_role(hit)=='tail'),e)
            if all((star_label(hit),group(hit),hit['direction'])==(star_label(e),group(e),e['direction']) for hit in pairs):
                pos=[hit['position'] for hit in reversed(pairs)]
                label='+'.join(v[:-1] for v in pos)+'键' if all(v.endswith('键') for v in pos) else '/'.join(pos)
                count=len(pairs)
                if len(set(pos))==1:label=pos[0]
                e=dict(e,position=label if len(label)<8 else '多键',multiplicity=count)
            elif len(pairs)<=3 and any(star_role(hit)=='tail' for hit in pairs):
                e=dict(e,pair=pairs)
            else:e=dict(e,position=e['position']+' 等')
    stats=statistics(events[:n])
    stage(im,proj,n,seconds,e,patch,stats)
    for j,v in enumerate(stats['byType'].values()):
        y=424+36*j
        txt(d,130,y,v['count'] if events else '—',21,ink,'mm',46)
        for k,name in enumerate(grades):
            val=v[name]
            x=179+41*k
            if val:d.rounded_rectangle((x-17,y-14,x+17,y+14),7,light[k])
            txt(d,x,y,val if events and (k or j==4) else '–',20,navy if val else muted,'mm',33)
        txt(d,413,y,(loss_text(v)+('%' if not v.get('unknown') else '')) if events else '—',18,ink if v['count'] else muted,'mm',159)
    neural=proj.get('model_review',{}).get('mode')=='test'
    label=('复盘掉分  %d  ·  待核  %d' if (proj.get('model_review',{}).get('ai_review') or {}).get('applied') else '神经网络掉分  %d  ·  待核  %d')%(stats['confirmed'],proj['statistics']['pending']) if neural else '已核实  %d  个'%stats['confirmed']
    if not neural and proj.get('score_review',{}).get('needs_human'):
        label='已记 %d · 待核 %d'%(stats['confirmed'],proj['statistics']['pending'])
    coverage=proj.get('model_review',{}).get('review_counts')
    if coverage:
        label='已确认 %d · 待核 %d'%(coverage['confirmed'],coverage['pending'])
    txt(d,25,602,label,18,'#9a2473','lm',253)
    if not n:
        sparse=neural and proj['model_review'].get('low_coverage')
        txt(d,255,749,'判定证据不足' if sparse else '暂未检出掉分' if neural else '暂无已核实的掉分',22,muted,'mm')
        txt(d,255,790,'判定出现后将在这里记录',16,muted,'mm')
    for j,e in enumerate(reversed(events[max(0,n-4):n])):
        g=group(e)
        if g is None:continue
        y=693+j*43
        d.rounded_rectangle((18,y-19,491,y+19),9,('#ffebf6' if j%2==0 else '#faf7ff'))
        d.rounded_rectangle((18,y-19,25,y+19),3,light[g])
        txt(d,33,y,tm(e['t']),18,ink,'lm',85)
        if e.get('slide_route'):
            note_label(d,162,y,star_label(e),18,ink,86)
        else:
            txt(d,157,y,e['position'],17,ink,'mm',68)
        msg=('绝赞落' if g==0 else '绝赞粉' if e['nt']=='BREAK' and g==1 else grades[g])
        if star_role(e)=='tail' and e.get('slide_text')=='TOO LATE':msg='TOO LATE'
        if e.get('corroborated'):msg+='*'
        txt(d,248,y,msg,17,deep[g],'mm',80)
        txt(d,320,y,e['direction'],16,{'FAST':'#006dbf','LATE':'#d42542'}.get(e['direction'],muted),'mm')
        r=e.get('range')
        loss='—' if not r else ('−%.5f%%'%r[0] if r[0]==r[1] else '区间')
        txt(d,479,y,loss,18,deep[g],'rm',124)
    return im

