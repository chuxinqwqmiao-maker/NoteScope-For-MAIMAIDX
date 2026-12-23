"""Conservative recovery of reflected 0+ readings on the 3.4 top display.

The only glyph labels are verified percentages from this clip. Independently
observed counters and chart weights can reject an image observation, never
supply a digit. This routine has no access to results or judgement labels.
"""
from bisect import bisect_left,bisect_right

import numpy as np
import cv2

from gauge_review import GRADES


def _offsets(frame,ref,box):
    x,y,w,h=box
    pad=8
    values=cv2.matchTemplate(frame[y-pad:y+h+pad,x-pad:x+w+pad],ref,cv2.TM_CCOEFF_NORMED)
    _,q,_,(u,v)=cv2.minMaxLoc(values)
    def sub(row):
        a,b,c=map(float,row)
        return .5*(a-c)/min(a-2*b+c,-1e-7)
    sx=sub(values[v,u-1:u+2]) if 0<u<2*pad else 0.
    sy=sub(values[v-1:v+2,u]) if 0<v<2*pad else 0.
    return np.float32([u+sx-pad,v+sy-pad]),q


def _geometry(w,h,quad):
    corners=np.float32(quad).reshape(4,2)*np.float32([w,h])
    dest=np.float32([[0,0],[192,0],[0,54],[192,54]])
    matrix=cv2.getPerspectiveTransform(dest,corners)
    cols,lines=np.meshgrid(np.arange(192),np.arange(54))
    grid=cv2.perspectiveTransform(np.stack([cols,lines],axis=-1).astype('f'),matrix)
    if not np.isfinite(grid).all() or np.max(abs(grid))>max(w,h)*2:
        raise ValueError('分数区透视无效')
    tl=np.maximum(0,np.floor(grid.min((0,1))-[18,58])).astype(int)
    br=np.minimum([w,h],np.ceil(grid.max((0,1))+[18,16])).astype(int)
    gap=grid-tl.astype('f')
    left=int(gap[0,:,0].min())
    bottom=int(gap[0,:,1].min()-3)
    box=(max(9,left),bottom-30,int(min(br[0]-tl[0]-left-10,grid[0,-1,0]-grid[0,0,0])),30)
    return grid,tuple(map(int,tl)),tuple(map(int,br)),box


def decode(meta,region,window,refsec,stop):
    grid,(left,upper),(right,lower),box=_geometry(meta['width'],meta['height'],region)
    grid-=np.float32([left,upper])
    x,y,w,h=box
    if (x<8 or y<8 or w<40 or (right-left)*(lower-upper)>750000 or
            x+w+8>right-left or y+h+8>lower-upper):
        raise ValueError('顶屏参考栏不足')
    cap=cv2.VideoCapture(str(meta['video']),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    times,images,registration=[],[],[]
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC,refsec*1000)
        ok,img=cap.read()
        if not ok:raise ValueError('达成率参考帧不可用')
        ref=cv2.cvtColor(img[y+upper:y+upper+h,x+left:x+left+w],cv2.COLOR_BGR2GRAY)
        if np.std(ref)<6:raise ValueError('达成率上方缺少固定纹理')
        cap.set(cv2.CAP_PROP_POS_MSEC,max(0.,window[0]-.35)*1000)
        while cap.grab():
            if len(times)%25==0 and stop(): raise InterruptedError()
            ok,im=cap.retrieve()
            if not ok:break
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if t<window[0] or times and t<=times[-1]:continue
            if t>=window[1]:break
            if times and t-times[-1]<.025:continue
            if len(times)>=7200:raise ValueError('分数区域帧数过多')
            area=im[upper:lower,left:right]
            delta,quality=_offsets(cv2.cvtColor(area,cv2.COLOR_BGR2GRAY),ref,box)
            registered=cv2.remap(area,grid+delta,None,cv2.INTER_CUBIC)
            images.append(cv2.cvtColor(registered,cv2.COLOR_BGR2YCrCb)[:,:,:2].copy())
            registration.append([float(delta[0]),float(delta[1]),quality])
            times.append(t)
    finally:
        cap.release()
    if not times:raise ValueError('没有达成率原生帧')
    return np.array(images),np.array(times),np.float32(registration)


def norm(a,axis=-1):
    return a/(np.linalg.norm(a,axis=axis,keepdims=True)+.01)


def visible(x):
    # Separate display colour changes before subtracting the stationary glare.
    frac=x[:,8:51,80:164].astype('f')
    red=frac[:,:,:,1].mean((1,2))>128.
    # Process only the small rectified display, one frame at a time.
    v=frac
    for frame in v:
        frame-=.68*cv2.GaussianBlur(frame,(0,0),3.8)+.32*cv2.GaussianBlur(frame,(0,0),9.)
    for rows in (red,~red):
        if rows.sum()>=30:v[rows]-=v[rows].mean(0)
    v-=.72*v.clip(-7.,7.).mean(2,keepdims=True)
    np.clip(v,-8.,8.,out=v)
    v[:,:,:,1]*=.45
    v[red,:,:,1]=0.
    pieces=np.stack([v[:,6:36,k:k+18] for k in [5,23,41,59]],1)
    ink=np.minimum(x[:,11:46,:71,0].astype('f'),190.)
    units=np.stack([ink[:,:,k:k+21] for k in (10,30,50)],1)
    units=(units-units.mean(0)).clip(-65.,65.)
    del frac,v
    yy,xx=np.indices(units.shape[2:])
    # A diagonal reflection often covers the upper-right part of the units
    # digit. Use its lower outline for a second, independent match.
    units[:,2,yy<=xx*1.15+1]=0.
    return pieces,units


def anchor(images,t,pts):
    lab=[];example=[]
    for at,v in sorted(pts.items()):
        ind=abs(t-at)<=.075
        if ind.sum()==0:continue
        lab.append([10 if c==' ' else int(c) for c in str(v).zfill(5).rjust(7)])
        example.append(images[ind].mean(0))
    if len(lab)<8:raise ValueError("可用校准点不足")
    return np.array(lab),np.array(example)


def recognise(images,t,pts,stop):
    frac,units=visible(images)
    labels,proto=anchor(frac,t,pts)
    names=labels[:,3:].ravel()
    if len(set(names))<10:raise ValueError('缺少四位小数校准样本')
    tmpl=proto.reshape(-1,30,18,2)
    ele=norm(tmpl[:,2:-2,1:-1].reshape(len(tmpl),-1))
    avg=norm(np.stack([ele[names==i].mean(0)for i in range(10)]))
    M=np.concatenate([ele,avg],0)
    sim=np.full((len(t),4,10),-1.,'f')
    for c in range(4):
        if stop():raise InterruptedError()
        for y,x in [(0,0),(0,1),(0,-1),(1,0),(-1,0)]:
            sample=norm(frac[:,c,2+y:28+y,1+x:17+x].reshape(len(t),-1))
            a=sample@M.T
            s=np.stack([a[:,:-10][:,names==i].max(1) for i in range(10)],1)
            sim[:,c]=np.maximum(sim[:,c],a[:,-10:]*.65+s*.35-.015*(abs(y)+abs(x)))
    _,pro=anchor(units,t,pts)
    ints=np.full((len(t),3,11),-1.,'f')
    for c in range(3):
        v=norm(units[:,c].reshape(len(t),-1))
        m=norm(pro[:,c].reshape(len(pro),-1))
        sims=v@m.T
        for i in set(labels[:,c]):
            ints[:,c,i]=sims[:,labels[:,c]==i].max(1)
    small=tmpl[:,:,:,0].reshape(-1,540)
    templates=np.stack([norm(small[names==i]).mean(0).reshape(30,18) for i in range(10)])
    return sim,ints,templates


def find(t,q,s,ints,cm=.065,sim=.30,run=3):
    if len(t)<run:return
    digits=ints.argmax(2)
    step=min(.12,1.65*float(np.median(np.diff(t))))
    good=((np.diff(t,prepend=t[0])<step) & (q[:,2]>.78) & (np.max(abs(q[:,:2]),axis=1)<7.8))
    good&= (digits[:,0]==10)|(digits[:,1]!=10)
    values=np.where(digits<10,digits,0)@[1000000,100000,10000]+s.argmax(2)@[1000,100,10,1]
    good&=(values>=0)&(values<=1010000)
    idx=np.flatnonzero((np.diff(values,prepend=-1)!=0)|~good|~np.roll(good,1))
    for i,j in zip(idx,np.r_[idx[1:],len(values)]):
        if j-i<run or not np.all(good[i:j]) or t[j-1]-t[i]<.045:continue
        v=int(values[i])
        m=np.sort(s[i:j].mean(0),axis=1)
        if min(m[:,-1])<sim or min(m[:,-1]-m[:,-2])<cm:continue
        l=np.sort(ints[i:j].mean(0),axis=1)
        if (l[:,-1]<[.36,.69,.57]).any() or min(l[:,-1]-l[:,-2])<.115:continue
        yield dict(t=float(t[i]),until=float(t[j-1]),value=v)


def _index(t,stamps,series,delay):
    """Require all five independent columns to bracket the same chart count."""
    counts=[]
    for seq in series:
        i=bisect_left(seq,(t-.04,-1))-1
        j=bisect_right(seq,(t+.04,10**9))
        if i<0 or j==len(seq) or seq[i][1]!=seq[j][1]:return
        counts.append(seq[i][1])
    n=sum(counts)
    if not bisect_left(stamps,t-delay-.30)<=n<=bisect_right(stamps,t-delay+.18):return
    if 0<n<len(stamps) and stamps[n]==stamps[n-1]:return
    return n,counts


def possible(a,b,weights,total,breaks):
    """Necessary condition on two truncated readings (1/10000 percent).

    Base loss is an integer number of tenths of a TAP. Bonus loss uses
    twentieths of a BREAK bonus. Test the score lattice and grade bounds,
    allowing strictly less than one display unit of truncation difference.
    """
    (start,left),score=a
    (end,right),goal=b
    if goal<score or start>end:return False
    span=weights[start:end]
    if not span:return goal==score
    base=sum(span)*10
    stars=span.count(5)
    denominator=20*max(breaks,1)*total
    base_unit=100000*20*max(breaks,1)
    bonus_unit=10000*total
    change=[h-l for h,l in zip(right,left)]
    if min(change)<0:return False
    _,p,g,d,m=change
    most=25*g+30*d+50*m if stars else max(span)*(2*g+5*d+10*m)
    least=2*g+5*d+10*m
    target=base*base_unit+20*stars*bonus_unit-(goal-score)*denominator
    high=min(20*stars,10*p+12*g+14*d+20*m)
    for bonus in range(high+1):
        if bonus%5 and not (g+d):continue
        residual=target-bonus*bonus_unit
        x=(residual+base_unit//2)//base_unit
        if least<=x<=min(most,base) and abs(residual-x*base_unit)<denominator:
            return True
    return False


def select(trace,anchors,stamps,weights,points,delay):
    total=sum(weights)
    breaks=weights.count(5)
    cols=[[(r['t'],r['counts'][g]) for r in points if g in r['counts']] for g in GRADES]
    fixed=[]
    for t,n in sorted(anchors.items()):
        x=_index(t,stamps,cols,delay)
        if x:fixed.append((t,(x,n)))
    out=[]
    for row in trace:
        v=row['value']
        t=(row['t']+row['until'])/2
        x=_index(t,stamps,cols,delay)
        if not x:continue
        if any((v>n and row['t']<=a) or (v<n and row['until']>=a) for a,n in anchors.items()):continue
        neighbours=[(s,pt) for s,pt in fixed if abs(pt[0][0]-x[0])<=60]
        if not neighbours:continue
        for s,pt in neighbours:
            a,b=(pt,(x,v)) if s<=t else ((x,v),pt)
            if not possible(a,b,weights,total,breaks):break
        else:
            out.append(row)
    # Drop both members of a reversal. Never resolve it by producing an
    # alternative number that happens to agree with the chart.
    return [r for r in out if not any(
        (w['value']>r['value'] and w['until']<r['t']) or
        (w['value']<r['value'] and w['t']>r['until']) for w in out)]


def _integers(images):
    ink=images[:,6:49,:82,0].astype('f')
    for frame in ink:
        frame-=cv2.GaussianBlur(frame,(0,0),3.5)
    ink=np.clip(ink,-34.,34.)
    ink-=.5*ink.clip(-12.,12.).mean(2,keepdims=True)
    return np.stack([ink[:,5:40,k:k+21] for k in (10,30,50)],1)


def _transfer(targets,templates):
    # Four small decimal cells and the two illuminated integer cells use
    # the same face. A digit missing in one position may be legible in another.
    feats=norm(targets[:,3:-3,2:-2].reshape(len(targets),-1))
    result=np.full((len(feats),10),-1.,'f')
    for h,w in [(35,21),(33,20),(37,23)]:
        pro=np.array([cv2.resize(r,(w,h),interpolation=cv2.INTER_CUBIC) for r in templates])
        pro=np.pad(pro,((0,0),(6,6),(6,6)))
        for dx in range(-4,5):
            for dy in range(-4,5):
                x=(w-17)//2+6+dx
                y=(h-29)//2+6+dy
                a=norm(pro[:,y:y+29,x:x+17].reshape(10,-1))
                result=np.maximum(result,feats@a.T-.003*(dx**2+dy**2))
    return result


def _flat(t,q,stamps,cols,delay):
    ids=[]
    for j,v in enumerate(t):
        state=_index(v,stamps,cols,delay)
        sharp=q[j,2]>.78 and max(abs(q[j,:2]))<7.8
        ids.append(state[0] if state and 0<state[0]<len(stamps) and sharp else -1)
    edge=np.flatnonzero((np.diff(ids,prepend=-2)!=0)|
                         (np.diff(t,prepend=t[0])>min(.12,float(np.median(np.diff(t)))*1.65)))
    for i,j in zip(edge,np.r_[edge[1:],len(ids)]):
        if ids[i]<0 or j-i<10 or t[j-1]-t[i]<.52:continue
        yield i,j,ids[i]


def _long_readings(images,t,q,pts,s,ints,templates,stamps,weights,points,delay):
    """Average native frames within a sustained five-column plateau.

    Cross-size reading is restricted to two lit integer places. The unit
    also needs support from that exact slot. The first half is used only
    for agreement: a rolling display can lag behind the counter change.
    """
    cols=[[(r['t'],r['counts'][g]) for r in points if g in r['counts']] for g in GRADES]
    spans=list(_flat(t,q,stamps,cols,delay))
    if len(spans)<3:return []
    bank=_integers(images)
    raw=np.array([bank[i:j].mean(0) for i,j,n in spans])
    scores=_transfer(raw[:,1:].reshape(-1,35,21),templates).reshape(-1,2,10)
    candidates=[]
    for row,(i,j,n),digits in zip(raw,spans,scores):
        if row[0].std()>.65*min(row[1].std(),row[2].std()) or min(row[1].std(),row[2].std())<10:continue
        if min(digits.max(1))<.34 or min(np.diff(np.sort(digits,1),axis=1)[:,-1])<.03:continue
        mid=(i+j)//2
        integer=ints[mid:j].mean(0)
        if integer[0].argmax()!=10 or integer[2].argmax()!=digits[1].argmax():continue
        f=s[mid:j].mean(0)
        decimal=f.argmax(1)
        if not np.array_equal(s[i:j].mean(0).argmax(1),decimal):continue
        if min(f.max(1))<.20 or min(np.diff(np.sort(f,axis=1),axis=1)[:,-1])<.015:continue
        if min((s[mid:j].argmax(2)==decimal).mean(0))<.60:continue
        v=int(digits.argmax(1)@[100000,10000]+decimal@[1000,100,10,1])
        if not 100000<=v<1000000:continue
        candidates.append(dict(t=float(t[mid]),until=float(t[j-1]),value=v))
    return _coherent(candidates,pts,stamps,weights,cols,delay)


def _coherent(candidates,anchors,stamps,weights,cols,delay):
    # Repeated OCR errors may survive a temporal vote. Require three
    # different score plateaus whose independent CP increments agree with
    # the truncated percentages. Reject absolute offsets against calibration.
    def at(t):return _index(t,stamps,cols,delay)
    fixed=[(x,v) for t,v in anchors.items() if (x:=at(t))]
    if not fixed:return []
    offsets=[]
    total=sum(weights)
    breaks=weights.count(5)
    for row in candidates:
        v=row['value']
        if any((v>n and row['t']<=a) or (v<n and row['until']>=a) for a,n in anchors.items()):continue
        x=at((row['t']+row['until'])/2)
        if not x:continue
        for end,value in fixed:
            first,second=sorted([(end,value),(x,v)],key=lambda pair:pair[0][0])
            if not possible(first,second,weights,total,breaks):break
        else:
            offsets.append((row,x))
    # For an all-CP run, score - perfect progress is constant up to
    # truncation. Intersect integer intervals, allowing no inserted digit.
    divisor=total*max(1,breaks)
    progress=[0]
    for w in weights:
        progress.append(progress[-1]+w*1000000*max(1,breaks)+(10000*total if w==5 else 0))
    votes=[(row,x[0],x[1][1:],row['value']*divisor-progress[x[0]]) for row,x in offsets]
    keep=set()
    for _,n,others,bottom in votes:
        peers=[(r,i) for r,i,counts,level in votes if counts==others and abs(i-n)<=60
               and level<=bottom<level+divisor]
        if len({i for r,i in peers})>=3:keep.update(r['t'] for r,i in peers)
    return [row for row,x in offsets if row['t'] in keep]


def _combine(primary,extra):
    output=list(primary)
    for row in extra:
        if any(r['t']<=row['until'] and r['until']>=row['t'] for r in output):continue
        if any((r['t']-row['t'])*(r['value']-row['value'])<0 for r in output):continue
        output.append(row)
    return sorted(output,key=lambda r:r['t'])


def scan(meta,region,window,anchors,chart,points,delay,stop):
    lo=max(window[0],chart[0][0]-1.3)
    # Stop the top reader before the last judgement. Only the separate
    # counter reader may see the final totals in the narrow rim strip.
    hi=min(window[1],chart[-1][0]-.20)
    pts={k:v for k,v in anchors.items() if lo<=k<hi}
    if len(pts)<8 or not points or len(set(pts.values()))<6:return []
    if not set(GRADES).issubset({g for r in points for g in r['counts']}):return []
    if len(pts)>48:
        keys=sorted(pts)
        pts={keys[i]:pts[keys[i]] for i in np.linspace(0,len(keys)-1,48,dtype=int)}
    ref=min(pts,key=lambda t:abs(t-(lo+hi)/2))
    images,t,q=decode(meta,region,(lo,hi),ref,stop)
    if not np.isfinite(q).all() or np.median(q[:,2])<.80:return []
    ids=np.array([np.argmin(abs(t-v)) for v in pts])
    pts={k:v for (k,v),i in zip(pts.items(),ids) if abs(t[i]-k)<.06 and q[i,2]>.8}
    if len(pts)<8:return []
    if stop():raise InterruptedError()
    sim,ints,templates=recognise(images,t,pts,stop)
    if stop():raise InterruptedError()
    stamps,weights=map(list,zip(*chart))
    primary=select(find(t,q,sim,ints),pts,stamps,weights,points,delay)
    extra=_long_readings(images,t,q,pts,sim,ints,templates,stamps,weights,points,delay)
    if stop():raise InterruptedError()
    return _combine(primary,extra)
