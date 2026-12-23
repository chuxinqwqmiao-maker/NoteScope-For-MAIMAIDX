"""Find hit-effect candidates in oriented judgement tiles, for visual verification only."""
import numpy as np

GRADES={'pink':'GREAT','green':'GOOD','yellow':'PERFECT'}
GUIDE=('若只显示 FAST/LATE，按本键判定线刚炸开的星簇判级。粉色星簇为 GREAT，绿色星簇为 GOOD。'
       '普通 TAP 快慢仅表示方向。BREAK 本颗新出现的 FAST/LATE 至少是落，黄星配快慢为 PERFECT，粉星 GREAT，绿星 GOOD。无星色时黄落与粉绿未分，待核。'
       '排除飞入的粉色音符、滑星、箭头、灯光及残留。颜色须跨帧核实，提交 effect=pink、green 或 yellow、对应 grade 和帧号，'
       '无等级文字时不标训练框。遮挡、冲突或归属不明填 UNCERTAIN。')

def guide(display):
    if display=='text':return '仅凭清晰的等级文字判级，FAST/LATE 只表示方向。'
    mode=('本局仅显示快慢，GREAT 和 GOOD 必须有星簇证据。同键 BREAK 有快慢且黄星可确认落。' if display=='fast_late' else
          '优先读清晰等级文字，隐藏等级时看击中特效。')
    return mode+GUIDE

def check_effect(item,display='auto'):
    color=item.get('effect')
    if color is None:return
    if display=='text' or not isinstance(color,str) or color not in GRADES or GRADES[color]!=item.get('grade'):
        raise ValueError('特效与等级或显示方式不符。粉星 GREAT，绿星 GOOD。')
    if color=='yellow' and item.get('direction') not in ('FAST','LATE'):raise ValueError('黄星必须有同键快慢提示')
    if item.get('box') is not None:raise ValueError('特效和 FAST/LATE 不可当作判定文字标框')

def memo(color,frame):
    return {'pink':'粉色星簇','green':'绿色星簇','yellow':'黄色绝赞星簇与快慢提示'}[color]+f' · F{frame} · 会话视觉复核'

def particles(mask):
    # Count distinct regions at half resolution to suppress isolated compression noise.
    cells=mask[:58].reshape(29,2,48,2).any(axis=(1,3))
    active=set(zip(*np.where(cells)))
    result=0
    while active:
        todo=[active.pop()]
        size=0
        while todo:
            y,x=todo.pop()
            size+=1
            for pos in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if pos in active:
                    active.remove(pos)
                    todo.append(pos)
        if size>=7:result+=1
        if result>=3:break
    return result

def measure(im):
    # The outer timing line is above the text in a rotated 180x140 tile.
    # A sparse distribution spanning the timing point is only a hint for visual review.
    h,s,v=np.moveaxis(np.asarray(im.crop((42,2,138,61)).convert('HSV')),-1,0)
    vivid=(v>=98)&(s>=67)
    out={}
    for color,mask in (('pink',(h>=220)&(h<=248)),('green',(h>=78)&(h<=103)&(s>=97))):
        mask=mask&vivid
        count=int(mask.sum())
        if not 48<=count<=2400:continue
        y,x=np.where(mask)
        if x.max()-x.min()<25 or y.max()-y.min()<13:continue
        if min(mask[:,:42].sum(),mask[:,54:].sum())<9:continue
        if max(mask[:,:30].sum(),mask[:,66:].sum())<24:continue
        if mask[:38].sum()<18 or mask[21:].sum()<15:continue
        if mask.mean()>.46 or count>.72*(int(x.max()-x.min())+1)*(int(y.max()-y.min())+1):continue
        n=particles(mask)
        # A banner/track crossing the ROI edge is not a compact hit effect.
        if n<2 or np.count_nonzero(mask[:,0]|mask[:,-1])>=7:continue
        out[color]=(n,min(int(mask[:,:30].sum()),int(mask[:,66:].sum())),mask)
    return out

def inspect(row,images):
    if 'slide' in row or row.get('kind') in ('SLIDE','TOUCH') or not str(row.get('label',row.get('position',''))).isdigit():return {}
    samples=[measure(im) for im in images]
    hits={}
    for color in ('pink','green'):
        frames=[k+1 for k,s in enumerate(samples) if color in s]
        if not frames or max(frames)==1:continue
        # A small ring travelling up the centre rarely spans both outer bands.
        if not any(n>=3 and spread>=22 for n,spread,_ in (s[color] for s in samples if color in s)):continue
        if len(frames)==3:
            first=samples[0][color][2]
            if all(np.count_nonzero(first^s[color][2])<.15*first.sum() for s in samples[1:]):continue
        hits[color]=frames
    return hits

def reason(row,hits,v):
    color=v.get('effect')
    if not color:return None
    if color=='yellow':
        if row['kind']!='BREAK' or not v.get('direction'):return '只有绝赞黄星与快慢同时出现才算落'
        if row.get('nearby') and not v.get('fresh'):return '需确认本颗绝赞新出现快慢'
        if hits:return '黄星与粉绿候选冲突，需核对关键帧'
        return None
    frames=hits.get(color,[])
    if len(hits)>1:return '击中特效颜色冲突'
    if v['frame'] not in frames or len(frames)<2:return '击中特效缺少相同颜色的多帧证据'
    times=[row['times'][k-1] for k in frames]
    if max(times)-min(times)<.05 or not any(t>row['q'] for t in times):return '击中特效采样时刻不足'
    near=row.get('nearby',[])
    if near:
        if not v.get('fresh'):return '同键连打需确认本颗新出现的星簇'
        if any(z['q']<row['q'] for z in near) and (1 in frames or row['times'][0]>=row['q']):
            return '前一颗同键星簇可能残留，缺少本颗起始帧'
        onset=min(times)
        if any(row['q']<=z['q']<=onset+.035 for z in near):
            return '星簇首次出现时间与下一颗同键重叠'
    return None

def yellow(im):
    h,s,v=np.moveaxis(np.asarray(im.crop((36,0,144,61)).convert('HSV')),-1,0)
    mask=(h>=24)&(h<=73)&(s>=39)&(v>=100)
    return int(mask.sum())>=60 and min(mask[:,:48].sum(),mask[:,60:].sum())>=8
