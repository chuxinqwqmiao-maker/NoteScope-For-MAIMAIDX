"""Late MISS evidence for the visual review. Pixel scores only request a second look."""
import math
import slide_review
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw

@lru_cache(maxsize=1)
def shapes():
    # Synthetic block letters at several sizes and camera angles.
    pen=Image.new('L',(168,50));d=ImageDraw.Draw(pen)
    d.polygon([(0,49),(0,0),(19,0),(26,21),(32,0),(51,0),(51,49),(37,49),(37,23),(30,49),(21,49),(14,23),(14,49)],255)
    d.rectangle((59,0,74,49),255)
    for x in (82,127):
        d.rounded_rectangle((x,0,x+40,49),10,255)
        d.rectangle((x+15,13,x+40,18),0)
        d.rectangle((x,31,x+25,36),0)
    bank=[]
    for w in (18,22,27,34):
        h=round(w*.31)
        for angle in (-18,0,18):
            im=Image.new('L',((w+6)*4,(h+8)*4))
            im.paste(pen.resize((w*4,h*4)),(12,16))
            im=im.rotate(angle,Image.Resampling.BICUBIC)
            bank.append(np.asarray(im.resize((w+6,h+8),Image.Resampling.BILINEAR),dtype='f')/255)
    return bank

def response(im):
    a=np.asarray(im.crop((0,20,180,120)).resize((90,50),Image.Resampling.BILINEAR),dtype='f')
    low=a.min(2);high=a.max(2)
    return (low-.7*(high-low)).clip(0,185)


@lru_cache(maxsize=1)
def filters():
    kernels=[]
    for k in shapes():
        centered=k-k.mean()
        h,w=k.shape
        kernels.append(np.pad(centered/np.linalg.norm(centered),((0,50-h),(0,90-w))))
    return np.conj(np.fft.rfft2(np.stack(kernels)))

def block(a,h,w):
    return a[h:,w:]+a[:-h,:-w]-a[h:,:-w]-a[:-h,w:]

def locate(im):
    v=response(im)
    if v.max()<55:return (0,0,0,0)
    # Cross-correlate the normalized letter shapes using one shared FFT.
    dots=np.fft.irfft2(filters()*np.fft.rfft2(v))
    a=np.pad(np.stack([v,v*v]),((0,0),(1,0),(1,0))).cumsum(1,dtype='d').cumsum(2)
    best=(0,0,0,0)
    for k in range(0,len(dots),3):
        h,w=shapes()[k].shape
        sums=block(a[0],h,w)
        var=block(a[1],h,w)-sums**2/(h*w)
        top=dots[k:k+3,:51-h,:91-w].max(0)/np.sqrt(np.maximum(var,h*w*13**2))
        y,x=np.unravel_index(top.argmax(),top.shape)
        score=float(top[y,x])
        if score<=best[0]:continue
        best=(round(score,3),int(2*x+w),int(20+2*y+h),2*w-12)
    return best

def candidates(r,samples):
    # Vertical height is relative to the rotated 180x140 evidence tile.
    hits=[]
    for k,im in enumerate(samples,4):
        score,x,y,w=locate(im)
        if score<.65 or not 41<=y<=100:continue
        color=np.asarray(im,dtype='f')[y-8:y+9,x-18:x+18]
        light=color.min(2)
        if light.std()<13 or (light>74).mean()<.09 or (color[:,:,2]-color[:,:,0]).mean()<-14:continue
        hits.append((k,x,y,score))
    pairs=[(a,b) for n,a in enumerate(hits) for b in hits[n+1:]
           if b[0]-a[0]<=2 and abs(a[1]-b[1])<=8 and abs(a[2]-b[2])<=8 and max(a[3],b[3])>=.69]
    if not pairs:return
    frames=sorted(set(t for pair in pairs for t in pair))
    k,x,y,score=max(frames,key=lambda t:t[3])
    theta=math.radians(r['a']);step=2*r['scale']/180
    u=r['u']+step*((x-90)*math.cos(theta)-(y-70)*math.sin(theta))
    v=r['v']+step*((x-90)*math.sin(theta)+(y-70)*math.cos(theta))
    return dict(frames=[a[0] for a in frames],best=k,center=[round(u,4),round(v,4)],
                start=r['times'][frames[0][0]-1],end=r['times'][frames[-1][0]-1])

def group(rows):
    # The same word can appear in two rotated crops and multiple adjacent notes.
    active=[];tracks=[]
    for r in sorted((r for r in rows if r.get('miss_hint')),key=lambda r:r['miss_hint']['start']):
        h=r['miss_hint']
        active=[t for t in active if h['start']-t['end']<=.085]
        match=next((t for t in active if math.dist(h['center'],t['center'])<.045
                    and h['start']-t['start']<.25),None)
        if match is None:
            match=dict(center=h['center'],start=h['start'],end=h['end'],rows=[])
            tracks.append(match);active.append(match)
        match['end']=max(match['end'],h['end'])
        match['rows'].append(r)
    for t in tracks:
        ids=sorted(r['i'] for r in t['rows'])
        for r in t['rows']:
            r['miss_hint']['shared_with']=[i for i in ids if i!=r['i']]
    return tracks

def score_hint(r,trace,loss):
    # Only a reason to inspect text. A score decrease can have many causes.
    if not loss:return False
    return any(.06<=b['t']-r['q']<=.4 and b['t']-a['until']<.20
               and abs(a['value']-b['value']-loss[0]*10000)<=1.05
               for a,b in zip(trace,trace[1:]))

def conflicts(r,v,values,marks,unassigned):
    if v['grade']!='MISS':return
    hint=r.get('miss_hint',{})
    others=set(hint.get('shared_with',[]))
    # An identical crop can show several scored tails, but never several taps.
    if v.get('stacked') and 'slide' in r:
        by_id={i:a['event'] for i,a in marks.items()}
        by_id.update({a['noteId']:a for a in values})
        others={i for i in others if not slide_review.confirmed_pair(r,v,i,by_id.get(i,{}))}
    peer_ids=[a['noteId'] for a in r.get('nearby',[]) if abs(a['q']-r['q'])<.19]
    if (others or peer_ids or r.get('rivals')) and not v.get('fresh'):
        return 'MISS 与邻近判定重叠，需要确认本颗新出现的文字'
    if v['frame']==1 and r['times'][0]<r['q']-.01:return '判定前的 MISS 可能为上一颗残留'
    if v['frame']>3 and hint and v['frame'] not in hint['frames'] and not v.get('fresh'):
        return '所选延迟帧与文字候选不一致'
    if any(e.get('noteId') in others and e.get('grade')=='MISS' for e in values):
        return '相邻裁切共用一处 MISS，不能重复计分'
    if any(i in others and val['event']['grade']=='MISS' for i,val in marks.items()):
        return '相邻裁切的同一处 MISS 已计入'
    if any(r['i'] in e.get('candidate_ids',[]) for e in unassigned):
        return '这次 MISS 已作为未分配记录计入'

def shared_event(j,r,v,values):
    """Keep a single visually confirmed but unattributed same-key MISS."""
    i=r['i'];h=r.get('miss_hint',{})
    if ('slide' in r or v['grade']!='MISS' or 'box' in v or v['frame'] not in h.get('frames',[]) or
        not r['label'].isdigit() or r['kind'] not in ('TAP','BREAK','HOLD')):
        raise ValueError('仅能合并目视确认且未标框的同键 MISS 补帧')
    ids={i}|{a['noteId'] for a in r.get('nearby',[]) if a['noteId'] in h.get('shared_with',[])
              and a['kind']==r['kind'] and a['position']==r['label']}
    if len(ids)<2:raise ValueError('没有同键同类的共享 MISS 证据')
    if any(a['noteId'] in ids-{i} and a['grade']!='UNCERTAIN' for a in values):
        raise ValueError('同一次 MISS 未定位时，其余候选请保留 UNCERTAIN')
    if any(a in j['marks'] for a in ids-{v['noteId']}) and not ids.issubset({a['noteId'] for a in values}):
        raise ValueError('请先重查已计分的同键候选')
    t=r['times'][v['frame']-1]
    return dict(noteId=None,nt=r['kind'],lane=int(r['label']),grade='MISS',basis='judge',observed='MISS',
                t=t,evidence_time=t,evidence_rotation=r['a'],evidence_region=r['rect'],
                candidate_ids=sorted(ids),miss_source=i,miss_frame=v['frame'],origin='shared_miss',
                memo='同键 MISS 仅记一次，归属待核 '+ ' / '.join('#'+str(a) for a in sorted(ids)))
