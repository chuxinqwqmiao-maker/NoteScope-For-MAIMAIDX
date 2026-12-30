"""Judge slide tails separately from tap particles. Only the chart supplies note IDs."""
import math
from collections import defaultdict
from functools import lru_cache
import numpy as np

TEXTS=('TOO LATE','MISS','GREAT','GOOD','FAST GREAT','LATE GREAT','FAST GOOD','LATE GOOD',
       'PERFECT','FAST PERFECT','LATE PERFECT','FAST','LATE')
GUIDE=('滑尾看判定条，圆弧是 WiFi，直条是普通滑尾。逐颗填 slide_text 为实读文字，'
       'slide_shape 为 wifi 或 normal。灰条 TOO LATE 是 MISS，不填 direction。'
       'FAST/LATE 仅方向，即使仅快慢模式也查下方 GREAT/GOOD 小字，不能靠条色定级。'
       '同尾同刻 stack_ids 逐个核对，确认多条一起掉分时在各自决定加 stacked=true，'
       '一条 WiFi 只算一次。普通和绝赞星尾的 PERFECT 都无损。只看见一条且无法确认其余时留 UNCERTAIN。')

def tail(note):
    return note.get('type')=='slide' or note.get('type')=='break' and note.get('part')=='滑尾'

def early_good(project, index, mark, stamp):
    """An isolated, long slide can finish before the ordinary tail window."""
    notes=project['notes']
    head=mark.get('early_head')
    if (type(index)!=int or type(head)!=int or not 1<=head<index<=len(notes) or
            type(stamp) not in (float,int) or mark.get('grade')!='GOOD' or
            mark.get('slide_text')!='GOOD' or mark.get('direction')!='FAST'):
        return False
    first, last=notes[head-1],notes[index-1]
    path=last.get('slide') or {}
    if (not tail(last) or last.get('type')!='slide' or path.get('shape')!='normal'
            or path.get('head_id')!=head or first.get('part')!='星头'
            or first.get('k') not in range(1,9) or first['k']!=path.get('start')):
        return False
    origin=project.get('offset',0.)+first['t']
    end=project.get('offset',0.)+last['t']+last.get('len',0.)
    return .80<=end-origin<=3.50 and origin+.10<=stamp<end-.45


def attach(rows,notes):
    """Group simultaneous chart tails only. Keep later hits and star heads independent."""
    groups=defaultdict(list)
    for r in rows:
        note=notes[r['i']-1]
        if not tail(note):continue
        meta=note.get('slide') or {}
        r['slide']={key:meta[key] for key in ('start','route','branch') if key in meta}
        r['slide']['shape']=meta.get('shape','unknown')
        head=meta.get('head_id')
        if type(head)==int and 1<=head<r['i'] and note.get('type')=='slide':
            first=notes[head-1]
            if (first.get('part')=='星头' and first.get('k')==meta.get('start')
                    and .80<=note['t']-first['t']<=3.50):
                r['slide']['head_id']=head
        if note.get('k') in range(1,9) and not note.get('zone'):
            groups[(r['label'],round(r['q'],6))].append(r)
    for group in groups.values():
        if len(group)<2:continue
        ids=[r['i'] for r in group]
        for r in group:r['slide']['stack_ids']=ids

def caption(r):
    if 'slide' not in r:return r['kind']
    meta=r['slide']
    name='WiFi' if meta.get('shape')=='wifi' else 'SLIDE'
    if r['kind']=='BREAK':name+=' BREAK'
    if meta.get('stack_ids'):name+=f" x{len(meta['stack_ids'])}"
    return name

def same_stack(project,i,k):
    if not i or not k or i==k or not 1<=i<=len(project['notes']) or not 1<=k<=len(project['notes']):return False
    a,b=project['notes'][i-1],project['notes'][k-1]
    return (tail(a) and tail(b) and a.get('k')==b.get('k') and a.get('k') in range(1,9)
            and abs((a['t']+a.get('len',0))-(b['t']+b.get('len',0)))<=.000001)

def confirmed_pair(r,v,other,prior):
    """Do not waive same-position deduplication for ordinary repeated notes."""
    ids=(r.get('slide') or {}).get('stack_ids',())
    return (r.get('i') in ids and other!=r['i'] and other in ids
            and v.get('stacked') is True and prior.get('stacked') is True)

def normalize(r,item):
    """Read the complete phrase before interpreting timing. Never infer grade from colour."""
    v=dict(item)
    tag=str(v.get('grade','')).replace('_',' ').strip().upper()
    if tag=='TOO LATE':
        if v.get('slide_text') not in (None,'TOO LATE'):raise ValueError('滑尾文字冲突')
        v.update(slide_text='TOO LATE',grade='MISS')
    slide=r.get('slide')
    if slide is None and r.get('kind')=='SLIDE':slide={}
    if slide is None:
        if any(k in v for k in ('slide_text','slide_shape','stacked')):raise ValueError('只有谱面滑尾能提交滑条信息')
        return v
    if any(k in v for k in ('effect','keyframe','drop_frame','shared_miss')):
        raise ValueError('滑尾不能用按键星簇、实体灯或同键合并代判')
    shape=v.get('slide_shape')
    if shape is not None and shape not in ('normal','wifi'):raise ValueError('滑尾形状无效')
    if 'stacked' in v:
        if type(v['stacked'])!=bool:raise ValueError('叠星确认必须是布尔值')
        if v['stacked'] and (r['i'] not in slide.get('stack_ids',[]) or len(set(slide['stack_ids']))<2):
            raise ValueError('相同终点和时刻没有多条谱面滑尾')
    word=v.get('slide_text')
    if word is None:
        if v.get('stacked') and v.get('grade') in ('NORMAL','UNCERTAIN','CRITICAL_PERFECT'):
            raise ValueError('未确认本条掉分时请省略 stacked')
        if v.get('grade')=='MISS' and v.get('direction'):raise ValueError('滑尾 MISS 无快慢方向')
        return v
    if not isinstance(word,str):raise ValueError('滑尾文字无效')
    word=' '.join(word.upper().replace('_',' ').split())
    if word not in TEXTS:raise ValueError('滑尾文字不支持')
    v['slide_text']=word
    if word=='TOO LATE':
        if v.get('box') is not None:raise ValueError('TOO LATE 不可作为 MISS 四字母训练框')
        v['grade']='MISS'
        v.pop('direction',None)
        return v
    parts=word.split()
    if parts[0] in ('FAST','LATE'):
        if v.get('direction') and v['direction']!=parts[0]:raise ValueError('滑尾快慢冲突')
        v['direction']=parts[0]
        if len(parts)==1:
            v['grade']='UNCERTAIN'
            v.pop('direction',None)
            v.pop('box',None)
            v.pop('stacked',None)
            return v
    if v.get('grade')!=parts[-1]:raise ValueError('滑尾等级与画面文字冲突')
    return v

def reason(r,v,display):
    if r.get('slide') is None or v['grade']=='UNCERTAIN':return
    meta=r['slide']
    if v.get('slide_shape') and meta.get('shape','unknown') not in ('unknown',v['slide_shape']):
        return '滑条形状与谱面不符，请核对 WiFi 圆弧与直条归属'
    text=v.get('slide_text')
    if display=='fast_late' and v['grade'] in ('GREAT','GOOD','PERFECT','CRITICAL_PERFECT') and not text:
        return '滑尾须实读附带的等级字，仅看快慢或底色无法确认'
    if v['grade']=='NORMAL' and r['kind']=='BREAK' and not v.get('fresh'):
        return '绝赞滑尾等级不清'
    if v.get('stacked') and not (text or v.get('fresh')):
        return '同终点的多条滑尾需要逐颗确认本次反馈'
    evidence=r.get('slide_hints',{})
    if any(v['frame']==hit['frame'] and hit.get('text')=='TOO LATE' for hit in evidence.get('candidates',())):
        if v['grade']!='MISS':return '灰色 TOO LATE 候选与判级冲突，核实滑尾及残留'

def decorate(event,r,v):
    if r.get('slide') is None:return
    event['slide_shape']=v.get('slide_shape',r['slide'].get('shape','unknown'))
    if v.get('slide_text'):event['slide_text']=v['slide_text']
    if v.get('stacked'):event['stacked']=True
    if v.get('source')=='early_strip' and v.get('early_head'):
        event['early_head']=v['early_head']
    if r['slide'].get('stack_ids'):event['stack_ids']=r['slide']['stack_ids']
    if v.get('slide_text')=='TOO LATE':
        event['memo']='滑尾灰判 · TOO LATE'
        event.pop('direction',None)

def schema(field):
    return dict(slide_text=field('string','仅滑尾，提交判定条及小字，TOO LATE 记 MISS',enum=list(TEXTS)),
                slide_shape=field('string','仅填画面可确认的滑尾形状，圆弧 wifi，直条 normal',enum=['normal','wifi']),
                stacked=field('boolean','仅在谱面 stack_ids 内确认多条滑尾一起掉分时逐颗填 true，不自动复制判定'))

@lru_cache(maxsize=1)
def _cv():
    # Same optional dependency as local OCR. Vision review works without it.
    try:import cv2
    except (ImportError,OSError):return None
    return cv2

def _too_late(cv,gray,rgb,*,in_lane=False):
    """Find the paired counters of OO followed by the four aligned block letters.
    The outline survives colour shifts, fading grey and reversed camera angles.
    The visual hint is orientation independent. A straightened strip used
    for automated review requires the word on its own horizontal centre line.
    """
    for block,threshold in ((27,6),(17,3),(27,-2)):
        ink=cv.adaptiveThreshold(gray,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,block,threshold)
        contours,tree=cv.findContours(ink,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
        if tree is None or len(contours)>1800:continue
        letters=[];rings=[]
        for ix,contour in enumerate(contours):
            x,y,w,h=cv.boundingRect(contour)
            if not (7<=min(w,h) and max(w,h)<=84 and .46<=w/h<=2.15):continue
            area=cv.contourArea(contour)
            if area<.3*w*h:continue
            center=(x+w/2,y+h/2)
            letters.append((*center,math.sqrt(w*h)))
            child=tree[0,ix,2]
            if child<0 or tree[0,ix,3]<0 or area<.50*w*h:continue
            a,b,c,d=cv.boundingRect(contours[child])
            if (.015<=c*d/(w*h)<=.24 and abs(a+c/2-center[0])<w*.17 and abs(b+d/2-center[1])<h*.17):
                rings.append((*letters[-1],tree[0,ix,3]))
        if not 2<=len(rings)<=48:continue
        for x,y,s,group in rings:
            for u,v,z,g in rings:
                if group!=g or not .72<=s/z<=1.38:continue
                dx,dy=u-x,v-y
                span=math.hypot(dx,dy)
                if not .72<=span/s<=1.27:continue
                if in_lane and (abs(dy)>.28*abs(dx) or
                        abs(y+2*dy-gray.shape[0]*.5)>.16*gray.shape[0]):
                    continue
                # Positions are measured along the text baseline in letter spacings.
                coords=[]
                for xx,yy,size in letters:
                    if not .55<=size/s<=1.5:continue
                    along=((xx-x)*dx+(yy-y)*dy)/(span*span)
                    across=abs((yy-y)*dx-(xx-x)*dy)/(span*span)
                    if 1.72<along<6.3 and across<.47:coords.append(along)
                chain=[]
                for q in sorted(coords):
                    if not chain or q-chain[-1]>.5:chain.append(q)
                if len(chain)==4 and 1.78<chain[0]<2.75 and 4.25<chain[-1]<5.95 and all(.52<t-r<1.4 for r,t in zip(chain,chain[1:])):
                    # Gold PERFECT lettering can also contain two small
                    # counters. Check the six glyph patches, not the HUD.
                    areas=[]
                    radius=max(2,round(s*.45))
                    for q in (0,1,*chain):
                        cx,cy=round(x+q*dx),round(y+q*dy)
                        a=rgb[max(0,cy-radius):cy+radius,max(0,cx-radius):cx+radius]
                        if a.size:areas.append(a.reshape(-1,3))
                    if len(areas)!=6:continue
                    pixels=np.concatenate(areas)
                    bright=pixels.max(1)
                    saturated=(bright-pixels.min(1))>.45*bright
                    if np.mean(saturated)<.30 and np.mean(saturated&(bright>130))<.18:return True
    return False

def _ribbon(cv,rgb):
    """Fit a centre line to an elongated red, pink or blue judgement banner.
    Measure bending in the banner's own axes, not in image coordinates.
    """
    h,s,v=np.moveaxis(cv.cvtColor(rgb,cv.COLOR_RGB2HSV),-1,0)
    out=[]
    for name,band in [('red',(h<21)|(h>=157)),('blue',(h>=103)&(h<=130))]:
        mask=(band&(s>94)&(v>77)).astype(np.uint8)
        mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((7,7),np.uint8))
        _,ids,stats,_=cv.connectedComponentsWithStats(mask)
        for ix in np.argsort(-stats[1:,4])[:2]+1:
            if stats[ix,4]<.04*mask.size:continue
            yy,xx=np.where(ids==ix)
            points=np.column_stack((xx,yy)).astype('f')
            center=points.mean(0)
            points-=center
            axis=np.linalg.eigh(points.T@points)[1][:,1]
            x=points@axis
            y=points@np.array([-axis[1],axis[0]],'f')
            lo,hi=np.percentile(x,[1,99])
            length=hi-lo
            if length<.35*rgb.shape[1]:continue
            bins=np.clip(((x-lo)*12/length).astype(int),0,11)
            centerline=[];heights=[]
            for k in range(12):
                stripe=y[bins==k]
                if len(stripe)<12:break
                a,b=np.percentile(stripe,[10,90])
                centerline.append((a+b)/2)
                heights.append(b-a)
            if len(heights)<12:continue
            height=float(np.median(heights))
            if not .048<height/length<.36 or min(heights[2:10])<height*.4:continue
            t=np.linspace(-1,1,12)
            coeff=np.polyfit(t,centerline,2)
            residual=np.abs(np.polyval(coeff,t)-centerline).mean()/height
            if residual>.19:continue
            bend=abs(coeff[0])/length
            out.append((int(stats[ix,4]),name,round(float(bend),3)))
    if not out:return {}
    _,name,bend=max(out)
    if bend>=.055:return {'shape':'wifi','band':name}
    if bend<=.040:return {'shape':'normal','band':name}
    return {'band':name}

def inspect_image(frame):
    cv=_cv()
    if cv is None:return {}
    im=frame.convert('RGB')
    size=min(360/im.width,480/im.height)
    rgb=cv.resize(np.asarray(im),(max(1,round(size*im.width)),max(1,round(size*im.height))),interpolation=cv.INTER_LINEAR)
    if _too_late(cv,cv.cvtColor(rgb,cv.COLOR_RGB2GRAY),rgb):return {'text':'TOO LATE'}
    return _ribbon(cv,rgb)

def inspect(r,samples,first):
    if 'slide' not in r:return
    candidates=[]
    for k,im in enumerate(samples,first):
        hit=inspect_image(im)
        if hit:candidates.append(dict(frame=k,**hit))
    if candidates:
        prior=r.get('slide_hints',{}).get('candidates',[])
        r['slide_hints']=dict(candidates=[a for a in prior if a['frame']<first]+candidates)
