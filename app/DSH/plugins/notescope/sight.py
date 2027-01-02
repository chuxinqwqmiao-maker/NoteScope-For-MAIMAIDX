"""Frame geometry, evidence ledger and clip-only review."""
import io,time,uuid,math
import slide_review
import numpy as np
from PIL import Image
from core import box,frame,mirror_quad,mirror_mask
from music_source import sig
samples={};tickets={}
class Reject(ValueError):
    def __init__(self,code,why):
        self.code=code
        super().__init__(code+' · '+why)

def frames(meta):
    k=sig(meta)
    if k in samples:return samples[k]
    if min(meta['width'],meta['height'])<120 or meta['duration']<.45:
        raise Reject('NS_HANDCAM_UNCLEAR','画面尺寸过小或片段太短，无法确认手元')
    w=min(640,round(410*meta['width']/meta['height']))
    images=[]
    for pos in (.09,.24,.41,.56,.72,.86,.94):
        im=Image.open(io.BytesIO(frame(meta,pos*meta['duration'],width=w)))
        images.append(np.asarray(im.convert('L'),dtype='f'))
    arr=np.stack(images)
    if len(samples)>5:samples.pop(next(iter(samples)))
    samples[k]=arr
    return arr

def bound(cx,cy,ww,hh,W,H):
    ww=min(W,ww);hh=min(H,hh)
    return [round(float(a),6) for a in (min(max(0,cx-ww/2),W-ww)/W,min(max(0,cy-hh/2),H-hh)/H,ww/W,hh/H)]

def dark_regions(gray):
    # Connected components give tilted displays a seed when radial votes
    # are dominated by a second display or on-screen text.
    h,w=gray.shape
    for threshold in (60,88,125):
        prev=[]
        groups=[]
        for y,row in enumerate(gray<threshold):
            runs=[]
            for start,stop in np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2):
                if stop-start<3:continue
                links=[]
                for l,r,k in prev:
                    if l>=stop:break
                    if r<=start:continue
                    while groups[k][0]!=k:k=groups[k][0]
                    if k not in links:links.append(k)
                if not links:
                    links=[len(groups)]
                    groups.append([links[0],start,y,stop,y+1,0])
                k=links[0];g=groups[k]
                for idx in links[1:]:
                    old=groups[idx];old[0]=k
                    g[1]=min(g[1],old[1]);g[2]=min(g[2],old[2])
                    g[3]=max(g[3],old[3]);g[5]+=old[5]
                g[1]=min(g[1],start);g[3]=max(g[3],stop);g[4]=y+1;g[5]+=stop-start
                runs.append((start,stop,k))
            prev=runs
        for i,(owner,x,y,X,Y,count) in enumerate(groups):
            if owner!=i:continue
            a,b=X-x,Y-y
            if min(a,b)<max(40,h*.15) or not .62<a/b<1.58 or not .42<count/(a*b)<.92:continue
            yield ((x+X-1)/2,(y+Y-1)/2,a/2,b/2)

def confirmed_rim(images,gx,gy,meta):
    """Recover a partially obscured portrait rim only with independent frame support."""
    _,h,w=images.shape
    if w>=h:return
    median=np.median(images,axis=0)
    seeds=[]
    for args in dark_regions(median):
        cx,cy,rx,ry=args
        if not (.22*w<rx<.45*w and .12*h<ry<.29*h):continue
        fit=rim_shape(gx,gy,*args,meta)
        if not fit or fit['rim_error']>.020 or fit['rim_coverage']<.55 or fit['roundness']<.62:continue
        seeds.append((args,fit))
    if not seeds:return
    # Require consistent independent centre, size and radial edge fits. A single
    # dark object, fixed title overlay or cropped arc is insufficient.
    peaks=[]
    for a in images:
        sm=(a*4+np.roll(a,1,0)+np.roll(a,-1,0)+np.roll(a,1,1)+np.roll(a,-1,1))/8
        dy,dx=np.gradient(sm)
        matches=[]
        for args in dark_regions(a):
            if not any(abs(args[0]-x)<rx*.23 and abs(args[1]-y)<ry*.23 and
                       abs(args[2]-rx)<rx*.15 and abs(args[3]-ry)<ry*.15 for (x,y,rx,ry),_ in seeds):continue
            f=rim_shape(dx,dy,*args,meta)
            if f and f['rim_error']<=.018 and f['rim_coverage']>=.61:matches.append(f)
        if matches:peaks.append(matches)
    for (cx,cy,rx,ry),fit in seeds:
        x,y,a,b=fit['ring']
        def agrees(candidate):
            l,t,c,d=candidate['ring']
            return (abs(l+c/2-x-a/2)<.095*a and abs(t+d/2-y-b/2)<.095*b
                    and abs(c/a-1)<.15 and abs(d/b-1)<.15 and abs(fit['roundness']-candidate['roundness'])<.14)
        support=sum(any(agrees(f) for f in group) for group in peaks)
        if support<2:continue
        yy,xx=np.ogrid[:h,:w]
        rho=np.hypot((xx-cx)/rx,(yy-cy)/ry)
        diff=images.std(0)
        moving=float((diff[rho<.9]>11).mean())
        outer=float((diff[(rho>1.04)&(rho<1.26)]>10).mean())
        if moving<.16 or outer<.10:continue
        strength=fit['rim_coverage']-2*fit['rim_error']
        yield dict(seed=(cx,cy,rx,ry),strength=round(strength,3),motion=round(moving,3),
                   outer=round(outer,3),rim_support=support,**fit)

def _snow(images):
    strip=images[:,::5,:].astype(np.float32,copy=False)
    return np.mean(abs(np.diff(strip,axis=2))>28)>.60


def locate(meta):
    a=frames(meta);_,h,w=a.shape
    if np.mean(a.std(0)>9)<.006:return []
    # White noise has strong gradient peaks at practically every radius.
    if _snow(a):return []
    avg=np.median(a,axis=0)
    # Vote for centres across a range of radii from stable oriented edges.
    sm=(avg*4+np.roll(avg,1,0)+np.roll(avg,-1,0)+np.roll(avg,1,1)+np.roll(avg,-1,1))/8
    gy,gx=np.gradient(sm)
    mag=np.hypot(gx,gy)
    ys,xs=np.nonzero(mag>max(9,np.percentile(mag,86)))
    if len(xs)<100:return []
    v=mag[ys,xs];dx=gx[ys,xs]/v;dy=gy[ys,xs]/v
    votes=np.zeros((h//4+1,w//4+1))
    for r in range(23,int(min(w,h)*.53),3):
        for sign in (1,-1):
            X=np.rint((xs+r*sign*dx)/4).astype(int)
            Y=np.rint((ys+r*sign*dy)/4).astype(int)
            keep=(X>=0)&(Y>=0)&(X<votes.shape[1])&(Y<votes.shape[0])
            votes+=np.bincount((Y[keep]*votes.shape[1]+X[keep]),weights=np.minimum(55,v[keep]),minlength=votes.size).reshape(votes.shape)
    votes=sum(np.roll(votes,(u,v),(0,1)) for u in range(-1,2) for v in range(-1,2))
    theta=np.arange(120)*math.pi/60
    ca,sa=np.cos(theta),np.sin(theta)
    candidates=[]
    diff=a.std(0)
    for _ in range(36):
        i,j=np.unravel_index(votes.argmax(),votes.shape)
        votes[max(0,i-4):i+5,max(0,j-4):j+5]=0
        cx,cy=j*4,i*4
        maxr=min(cx,cy,w-cx,h-cy)*1.04
        if maxr<26:continue
        best=None
        for aspect in (.82,.9,1.,1.1,1.19):
            R=np.arange(22,int(min(cx,w-cx,cy/aspect,(h-cy)/aspect)*1.035))
            if len(R)<7:continue
            X=(cx+R[:,None]*ca).round().astype(int).clip(0,w-1)
            Y=(cy+R[:,None]*sa*aspect).round().astype(int).clip(0,h-1)
            radial=np.abs(gx[Y,X]*ca+gy[Y,X]*sa)
            tangent=np.abs(gx[Y,X]*sa-gy[Y,X]*ca)
            z=np.clip((radial-.46*tangent-5)/24,0,1)
            z=np.maximum.reduce([z[4:],z[3:-1],z[2:-2],z[1:-3],z[:-4]])
            scores=z.mean(1)*.7+np.percentile(z.reshape(len(z),8,15).mean(2),25,axis=1)*.3
            at=int(np.argmax(scores));r=R[at+2];score=float(scores[at])
            if not best or score>best[0]:best=(score,r,aspect)
        if not best:continue
        score,r,aspect=best
        if score<.26:continue
        yy,xx=np.ogrid[:h,:w]
        rho=np.hypot((xx-cx)/r,(yy-cy)/(r*aspect))
        moving=float((diff[rho<.94]>11).mean())
        outer=float((diff[(rho>1.04)&(rho<1.26)]>10).mean())
        if moving<.055:continue
        candidates.append(dict(seed=(cx,cy,r,r*aspect),ring=bound(cx,cy,2*r*1.1,2*r*aspect*1.1,w,h),strength=round(score,3),motion=round(moving,3),outer=round(outer,3)))
    for cx,cy,rx,ry in dark_regions(avg):
        fit=rim_shape(gx,gy,cx,cy,rx,ry,meta)
        if not fit or fit['rim_coverage']<.76 or fit['rim_error']>.024:continue
        yy,xx=np.ogrid[:h,:w]
        rho=np.hypot((xx-cx)/rx,(yy-cy)/ry)
        moving=float((diff[rho<.94]>11).mean())
        if moving<.055:continue
        outer=float((diff[(rho>1.04)&(rho<1.26)]>10).mean())
        score=fit['rim_coverage']-5*fit['rim_error']
        candidates.append(dict(seed=(cx,cy,rx,ry),ring=fit['ring'],
                               strength=round(score,3),motion=round(moving,3),outer=round(outer,3)))
    if not any(c['strength']>=.49 and c['motion']>=.12 and c['ring'][3]>.19 for c in candidates):
        candidates.extend(confirmed_rim(a,gx,gy,meta))
    result=[]
    for c in candidates:
        shape=rim_shape(gx,gy,*c.pop('seed'),meta)
        if shape:
            c.update(shape)
            q=np.array(c['rim_quad']).reshape(4,2)*[w,h]
            directions=np.column_stack((ca,sa))@((q[1:3]-q[0])/2)
            radial=np.linspace(.84,.98,17)[:,None,None]
            xy=np.rint(q.mean(0)+radial*directions).astype(int)
            profile=np.median(avg[xy[:,:,1].clip(0,h-1),xy[:,:,0].clip(0,w-1)],axis=1)
            c['rim_contrast']=round(float(max(0,profile[5:12].max()-max(np.median(profile[:4]),np.median(profile[-4:])))),2)
    def rank(c):
        return (c['strength']+.35*c.get('rim_coverage',0)-2*c.get('rim_error',.06))*min(1,c['ring'][3]/.35)
    for c in sorted(candidates,key=rank,reverse=True):
        x,y,b,d=c['ring']
        if any(abs(x+b/2-X-B/2)<max(b,B)*.42 and abs(y+d/2-Y-D/2)<max(d,D)*.42 for X,Y,B,D in (v['ring'] for v in result)):continue
        result.append(c)
        if len(result)==4:break
    return result[:4]

def rim_shape(gx,gy,cx,cy,rx,ry,meta):
    """Refine the detected rim in pixel space. Use a trimmed conic fit, allowing tilt."""
    H,W=gx.shape
    angles=2*math.pi*np.arange(144)/144
    a,b=np.cos(angles),np.sin(angles)
    # Search either side of the coarse rim. Prefer nearby radial edges.
    steps=np.linspace(-.14,.14,max(13,round(min(rx,ry)*.38)))[:,None]
    X=np.rint(cx+rx*(1+steps)*a).astype(int)
    Y=np.rint(cy+ry*(1+steps)*b).astype(int)
    valid=(X>0)&(Y>0)&(X<W-1)&(Y<H-1)
    X=X.clip(0,W-1);Y=Y.clip(0,H-1)
    radial=np.abs(gx[Y,X]*a+gy[Y,X]*b)
    tangent=np.abs(gx[Y,X]*b-gy[Y,X]*a)
    quality=np.maximum(0,radial-.45*tangent)*valid/(1+(steps/.085)**2)
    j=np.arange(len(a));i=quality.argmax(0)
    good=quality[i,j]>8
    x=(X[i,j]-cx)/rx;y=(Y[i,j]-cy)/ry
    A=np.stack([x*x,2*x*y,y*y,x,y],axis=1)
    keep=good.copy()
    for _ in range(3):
        if keep.sum()<65 or np.count_nonzero(keep.reshape(12,12).sum(1)>=4)<9:return None
        try:
            coeff,_,rank,_=np.linalg.lstsq(A[keep],np.ones(keep.sum()),rcond=None)
        except np.linalg.LinAlgError:return None
        if rank<5:return None
        err=np.abs(A@coeff-1)*.5
        keep=good & (err<max(.027,1.4/min(rx,ry),2.6*np.median(err[keep])))
    if keep.sum()<65 or np.count_nonzero(keep.reshape(12,12).sum(1)>=4)<9:return None
    # Convert axis lengths to original display pixels, before padding or clipping.
    scale=np.array([rx*meta['width']/W,ry*meta['height']/H])
    q,r,s,_,_=coeff
    axes=np.linalg.eigvalsh(np.array([[q,r],[r,s]])/np.outer(scale,scale))
    if axes[0]<=0 or not np.isfinite(axes).all():return None
    ratio=math.sqrt(axes[0]/axes[1])
    residual=float(np.median(err[keep]))
    if residual>.047:return None
    # Restore the fitted ellipse to a circle without rotating the lanes.
    A=np.array([[q,r],[r,s]])
    shift=-.5*np.linalg.solve(A,coeff[3:])
    center=np.array([cx/W,cy/H])+shift*np.array([rx/W,ry/H])
    vals,vecs=np.linalg.eigh(A/np.outer(scale,scale))
    transform=(vecs*np.sqrt((1+shift@A@shift)/vals))@vecs.T
    transform/=np.array([meta['width'],meta['height']])[:,None]
    ext=np.linalg.norm(transform,axis=1)
    margin=min(1.135,float(np.min(np.minimum(center,1-center)/ext)))
    if margin<.985 or np.linalg.norm(shift)>.20:return None
    hw=ext*margin
    ring=np.r_[center-hw,hw*2].round(7).tolist()
    for i in (0,1):
        ring[i]=max(0,ring[i]);ring[i+2]=min(ring[i+2],1-ring[i])
    quad=[float(round(value,7)) for corner in ((-1,-1),(1,-1),(-1,1),(1,1))
          for value in center+margin*transform@corner]
    return dict(roundness=round(ratio,4),rim_error=round(residual,4),rim_coverage=round(float(keep.mean()),3),
                ring=ring,rim_quad=quad)

def _ranked_layout(found):
    viable=[c for c in found if c['motion']>=.12 and c['strength']>=.49 and c['ring'][3]>.19]
    if not viable:
        return dict(code='NS_HANDCAM_UNCLEAR' if any(c['strength']>.42 and c['ring'][3]>.20 for c in found) else 'NS_NOT_MAIMAI',message='未能确认舞萌 DX 手元，请核实圆屏、外键与操作画面。',candidates=found)
    main=viable[0];cap=None
    x,y,w,h=main['ring']
    partners=[]
    for alt in viable[1:]:
        u,v,b,d=alt['ring']
        if min(h,d)>.23 and abs(x+w/2-u-b/2)>(w+b)*.41:partners.append(alt)
    if len(partners)>1:
        # A stationary high-contrast rim persists around the full circumference.
        # Ignore busy logos only when two distinct high-quality rims are present.
        strong=[v for v in [main,*partners] if v.get('rim_contrast',0)>=32 and
                v.get('rim_coverage',0)>.82 and v.get('rim_error',1)<.017]
        if len(strong)==2 and main in strong and all(v in strong or v.get('rim_contrast',100)<28 for v in partners):
            partners=[v for v in strong if v is not main]
    if partners:
        alt=partners[0]
        pair=[main,alt]
        ranked=sorted(pair,key=lambda c:c.get('roundness',0),reverse=True)
        first,second=ranked
        delta=first.get('roundness',0)-second.get('roundness',0)
        tolerance=max(.05,1.6*sum(c.get('rim_error',1) for c in pair))
        # Resized recordings can be slightly elliptical. Require strong rim support
        # and a wider gap in that case. A tie never falls back to frame area.
        crisp=(first.get('rim_coverage',0)>=.90 and first.get('rim_error',1)<.015 and delta>=.08)
        minimum=.88 if crisp else .92
        if (len(partners)>1 or any('roundness' not in c for c in pair)
                or first.get('roundness',0)<minimum or delta<tolerance):
            return dict(code='NS_LAYOUT_UNCLEAR',layout='ambiguous',candidates=found,
                        message='圆屏轮廓不完整、形状相近或存在多路画面。请模型查看 inspect 样帧，双画面明确填写 hand_ring 和 capture，单手元填写 hand_ring。')
        main=second;cap=first['ring']
    code='OK' if main['strength']>.55 and main['outer']>.055 else 'NS_HANDCAM_UNCLEAR'
    return dict(code=code,candidates=found,hand_ring=main['ring'],capture=cap,layout='dual' if cap else 'handcam')

def _moving_ellipse(meta,below):
    """An almost invisible rim can still outline a moving disk over seven frames.

    This is a veto only. Never put a variance-based proposal in the list that
    can authorize a hand_ring, an automatic crop or a calibration plane.
    """
    images=frames(meta)
    diff=images.std(0)
    mask=np.where(diff>11,0.,255.).astype('f')
    gy,gx=np.gradient(mask)
    yy,xx=np.ogrid[:diff.shape[0],:diff.shape[1]]
    seen=set()
    for seed in dark_regions(mask):
        if seed in seen:continue
        seen.add(seed)
        cx,cy,rx,ry=seed
        if cy<.46*len(mask):continue
        fit=rim_shape(gx,gy,*seed,meta)
        if not fit or fit['rim_coverage']<.85 or fit['rim_error']>.012:continue
        rho=np.hypot((xx-cx)/rx,(yy-cy)/ry)
        inside=diff[rho<.90]
        outside=diff[(rho>1.04)&(rho<1.26)]
        if (inside.size and outside.size and (inside>11).mean()>=.35 and
                (outside>10).mean()>=.10 and below(fit['ring'])):
            return True
    return False


def _stacked_layout(meta,info,found):
    """A title/score display can outvote the physical playfield in portrait shots."""
    if info.get('capture') or (meta and meta['width']>=meta['height']):
        return info
    # Position only triggers a second look. A distant cabinet is valid here.
    def high(rect):
        x,y,w,h=rect
        return y+h/2<=.39 and y+h<=.54 and h<=.33

    top=info.get('hand_ring')
    # Arc screening can already have withheld a unique cabinet solely because
    # a high, bright circle competed with it. Reuse that full-frame search.
    review=info['code']=='NS_RING_REVIEW'
    if review:
        if len(info.get('candidates',[]))!=1:return info
        top=next((c['ring'] for c in found if high(c['ring']) and
                  c['strength']>=.49 and c['motion']>=.12),None)
    if not top or not high(top):
        return info
    x,y,w,h=top

    def below(rect,measured=False):
        a,b,u,v=rect
        overlap=min(x+w,a+u)-max(x,a)
        return (b>=y+.85*h and b+v/2>.46 and overlap>.30*min(w,u)
                and u*v>(1.1 if measured else 1.65)*w*h)

    moving=[c for c in found if below(c['ring']) and c['motion']>=.12 and c['outer']>=.055]
    lower=[c for c in moving if c['strength']>.31]
    # Very dim but well-supported ellipses can veto a bad crop. They never
    # authorize either automatic placement or the normal manual matching path.
    weak=any(c['motion']>=.35 and c['outer']>=.10 and c.get('rim_coverage',0)>=.72
             and c.get('rim_error',1.)<=.016 for c in moving if c['strength']<=.31)
    # A dark playfield may not even survive locate(). Search the full frames
    # for independently supported inner/outer button arcs before trusting top.
    arcs=info['candidates'] if review else (_arc_fits(meta) if meta else [])
    physical=[c for c in arcs if below(c['ring'],measured=True)]
    if not physical and review:return info
    if not (physical or lower or weak):
        if not meta or not _moving_ellipse(meta,below):return info
        weak=True
    if meta:
        upper_keys=button_fit(meta,top)
        if not arcs:
            # recover() and the local two-ring fit have different seed sources.
            for c in lower:
                fit=button_fit(meta,c['ring'])
                if fit and fit['votes']>=4:
                    physical.append(c)
        if len(physical)==1 and len(arcs)<=1 and not upper_keys:
            c=physical[0]
            checked=dict(code='OK',layout='handcam',hand_ring=c['ring'],capture=None,
                         candidates=[c]+[v for v in found if v is not c][:3],stacked=True,
                         message='上下画面已按动态圆屏及多帧实体外键区分。请核实操作中的手和按键。')
            if c.get('physical'):checked['ring_fit']=c['physical']
            return checked
        if upper_keys and upper_keys['votes']>=4 and not physical and not arcs:
            return info
    # A visual override must still pass layout's moving-region and dual-view
    # checks. Do not send this conflict back through single-candidate rescue.
    if weak and not lower and not arcs:
        return dict(code='NS_RING_REVIEW',candidates=[],ambiguous=True,
                    message='上方小屏下还有较暗的动态轮廓。请看全图，确认实体按键和操作中的手后提交圆屏框，勿选曲名或达成率顶屏。')
    candidates=list(arcs)
    for c in [*found,*info['candidates']]:
        if c not in candidates:candidates.append(c)
    return dict(code='NS_LAYOUT_UNCLEAR',layout='ambiguous',candidates=candidates,stacked=True,
                message='上下画面有多个候选，不能按亮度或大小选屏。请看完整总览，排除曲名、达成率顶屏，确认手和实体外键后填写 hand_ring。双画面另填 capture。看不清请停止。')


def classify(found):
    return _stacked_layout(None,_ranked_layout(found),found)


layouts={}

def moving_layout(meta):
    from pathlib import Path
    import subprocess
    if not meta.get('video') or not Path(meta['video']).is_file():
        return
    try:
        import rim_alignment
    except ImportError:
        return
    try:
        recovered=rim_alignment.moving_candidate(meta,dark_regions)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,
            rim_alignment.cv2.error,np.linalg.LinAlgError):
        return
    if recovered:
        candidate,plane=recovered
        key=sig(meta),tuple(candidate['ring'])
        if len(_marker_fits)>=24:
            _marker_fits.pop(next(iter(_marker_fits)))
        _marker_fits[key]=plane
        return classify([candidate])

def _verified_ring(meta,info):
    """Recover a dim cabinet only when an independent eight-marker fit agrees."""
    if info.get('hand_ring') or info.get('code')!='NS_HANDCAM_UNCLEAR':
        return
    moving=[c for c in info['candidates'] if c['motion']>.12 and c['strength']>.31
            and c['ring'][3]>.19]
    if len(moving)!=1:
        return
    c=moving[0]
    if (c['motion']<.35 or c['strength']<.42 or c.get('outer',0)<.1
            or c.get('rim_coverage',0)<.72 or c.get('rim_error',1)>.016):
        return
    plane=marker_fit(meta,c['ring'])
    if (not plane or plane['markers']!=8 or plane['votes']<3 or plane['arc']<.75
            or plane['residual']>2.5):
        return
    return dict(info,code='OK',layout='handcam',hand_ring=c['ring'],capture=None,
                message='已用圆屏外缘与八个判定点交叉定位，仍需核实手部操作。')


_button_fits={}
_arc_detail={}


def _detail_frames(meta,width):
    images=[]
    for pos in (.09,.24,.41,.56,.72,.86,.94):
        image=frame(meta,pos*meta['duration'],width=width)
        with Image.open(io.BytesIO(image)) as raw:
            images.append(np.asarray(raw.convert('L')))
    return images


def _arc_fits(meta,hint=None,*,edge_seed=None):
    """A second search, independent of the inscribed-circle score and timing markers."""
    import subprocess
    try:
        import button_rim
    except ImportError:
        return []
    errors=(ValueError,OSError,subprocess.SubprocessError,button_rim.cv2.error,np.linalg.LinAlgError)
    try:
        images=frames(meta)
        # Keep at most one failed pass for the immediate guided check. No
        # extra disk cache, at most seven 864 x 960 grayscale images in RAM.
        width=min(meta['width'],864,round(960*meta['width']/meta['height']))
        key=sig(meta),width
        previous=_arc_detail.pop(key,None)
        _arc_detail.clear()
        found=button_rim.recover(images,hint,edge_seed=edge_seed)
        if not found and meta.get('video') and width>1.35*images.shape[2]:
            if previous and time.monotonic()-previous[0]<120:
                detail=previous[1]
            else:
                detail=_detail_frames(meta,width)
            found=button_rim.recover(detail,hint,edge_seed=edge_seed)
            if hint is None and not found:
                _arc_detail[key]=(time.monotonic(),detail)
        return found
    except errors:
        return []


def _arc_screening(meta,info):
    if (not meta.get('video') or info.get('capture') or
            info.get('code') not in ('NS_HANDCAM_UNCLEAR','NS_NOT_MAIMAI')):
        return
    images=frames(meta)
    if np.mean(images.std(0)>9)<.006 or _snow(images):
        return
    found=_arc_fits(meta)
    if len(found)==1:
        c=found[0]
        x,y,w,h=c['ring']
        # Do not select between a cabinet and a second plausible moving screen.
        if not any(other['strength']>=.49 and other['motion']>=.12 and b>.19 and
                   (abs(i+a/2-x-w/2)>.42*(a+w) or abs(j+b/2-y-h/2)>.42*(b+h))
                   for other in info['candidates'] for i,j,a,b in [other['ring']]):
            return dict(code='OK',layout='handcam',hand_ring=c['ring'],capture=None,
                        candidates=[c,*info['candidates'][:3]],ring_fit=c['physical'],
                        message='多帧外键内外弧已通过本地检验。请查看样帧确认实体按键和手部操作。')
    if info.get('hand_ring') and not found:
        # Clamping a weak candidate against the frame edge shifts its centre.
        # Keep a legacy in-frame crop or an independently calibrated plane.
        x,y,w,h=info['hand_ring']
        if min(x,y,1-x-w,1-y-h)>.002 or marker_fit(meta,info['hand_ring']):
            return
    return dict(code='NS_RING_REVIEW',candidates=found,ambiguous=bool(found),
                message='圆屏定位待确认。仅在原图能分清实体机台与操作中的手时框选可见圆屏，交由本地核验。')


_guided_fits={}


def has_guided_fit(meta):
    source=sig(meta)
    return any(k[0]==source for k in _guided_fits)


def confirm_ring(meta,hint):
    """An assistant may point to a cabinet. Only measured pixels can approve it."""
    try:
        if not isinstance(hint,(list,tuple)) or any(type(t) not in (int,float) for t in hint):
            raise ValueError()
        rect=box(hint)
    except (TypeError,ValueError,OverflowError):
        raise Reject('NS_RING_BOX','请按一张原图填写可见圆屏的 [左,上,宽,高]，坐标按原图宽高归一化到 0–1。')
    source=sig(meta)
    if (source,rect) in _guided_fits:
        return _guided_fits[source,rect]
    found=_arc_fits(meta,rect)
    if len(found)!=1:
        raise Reject('NS_RING_UNVERIFIED','框内无法唯一核实多帧内外弧、圆心及动态画面。已停止，请提供能看清更多实体外键的原片。')
    candidate=found[0]
    if len(_guided_fits)>=24:
        _guided_fits.pop(next(iter(_guided_fits)))
    _guided_fits[source,tuple(candidate['ring'])]=candidate
    return candidate


def button_fit(meta,ring):
    return _button_geometry(meta,ring)[0]


def _button_geometry(meta,ring):
    """Cache both fits, never the source frames. The bezel alone is display-only."""
    if not meta.get('video'):
        return None,None
    key=sig(meta),tuple(ring)
    if key in _button_fits:
        return _button_fits[key]
    try:
        import button_rim
    except ImportError:
        return None,None
    import subprocess
    # Portrait overviews can shrink the bezel to a few pixels. Recheck the
    # same physical area at source detail, never by upscaling the thumbnail.
    result=None
    errors=(ValueError,OSError,subprocess.SubprocessError,button_rim.cv2.error,np.linalg.LinAlgError)
    try:
        samples=frames(meta)
        width=min(meta['width'],960,round(1280*meta['width']/meta['height']),
                  round(344/max(.1,ring[2])))
        if ring[2]*samples.shape[2]<190 and width>1.25*samples.shape[2]:
            try:
                detail=_detail_frames(meta,width)
                result=button_rim.detect(detail,ring)
                if result:samples=detail
            except errors:
                pass
        if not result:result=button_rim.detect(samples,ring)
    except errors:
        result=None
    plane=None
    if result and result['votes']>=4:
        try:
            import rim_alignment
            # Undo the close-up's plastic margin in cabinet coordinates.
            # The resulting corners only guide the search for screen dots.
            corners=button_rim.CORNERS
            matrix=button_rim.cv2.getPerspectiveTransform(corners*button_rim.MARGIN,
                                                        np.float32(result['quad']).reshape(4,2))
            seed=button_rim.project(matrix,corners).ravel().tolist()
            x,y,w,h=ring
            rect=[x,y,x+w,y,x,y+h,x+w,y+h]
            plane=rim_alignment.refine_arc_plane(samples,seed,baseline=rect)
        except (ImportError,RuntimeError,*errors):
            pass
    if len(_button_fits)>=24:_button_fits.pop(next(iter(_button_fits)))
    _button_fits[key]=(result,plane)
    return result,plane


def _physical_handcam(meta,info):
    # A single weak circular candidate may be a machine with timing markers off.
    # Never use a lone circle, a static photo or a choice between two views.
    if info.get('code') not in ('NS_HANDCAM_UNCLEAR','NS_NOT_MAIMAI'):
        return
    candidates=[c for c in info['candidates'] if c['motion']>.12 and c['strength']>.31 and c['ring'][3]>.19]
    if len(candidates)!=1:return
    c=candidates[0]
    if c.get('outer',0)<.055:return
    fitted=button_fit(meta,c['ring'])
    if not fitted:return
    # A weak box may stop short of the frame edge when stripes or a hand
    # hide part of the rim. Do not stretch this visible slice to a full screen.
    x,y,w,h=c['ring']
    near_edge=min(x/w,y/h,(1-x-w)/w,(1-y-h)/h)<=.1
    if (near_edge and not info.get('capture') and
            (c.get('rim_coverage',0)<.72 or c.get('rim_error',1.)>.024)):
        found=_arc_fits(meta,edge_seed=c['ring'])
        if len(found)==1:
            alt=found[0]
            arc=alt['physical']
            import button_rim
            if (arc['clipped'] and button_rim._agreement(alt['ring'],c['ring'])>=.65 and
                    arc['residual']<=min(.006,.8*fitted['residual']) and
                    arc['votes']>=fitted['votes'] and not marker_fit(meta,c['ring'])):
                return dict(info,code='OK',layout='handcam',hand_ring=alt['ring'],capture=None,
                            candidates=[alt,*info['candidates'][:3]],ring_fit=arc,
                            message='已通过多帧内外弧校正出画圆屏，请确认操作中的手和实体按键。')
    return dict(info,code='OK',layout='handcam',hand_ring=c['ring'],capture=None,
                message='已由多帧外键内外圈定位。请核实操作中的手和实体按键。')


def display_view(meta,scene,ring,quad,matched):
    """Use manual framing or the physical cabinet. Never chase a software ring."""
    if scene=='dual':return None
    if quad:return dict(method='manual_quad',quad=list(quad))
    if matched:
        fitted=button_fit(meta,ring)
        if fitted:return fitted
    # With only a partial rim keep a steady, untracked selection. In particular
    # don't silently use marker_fit (the judgement model's geometry) here.
    x,y,w,h=ring
    return dict(method='fixed_region' if matched else 'manual_region',
                quad=[x,y,x+w,y,x,y+h,x+w,y+h])


def _suspect_small_ring(meta,info):
    if info.get('layout')!='handcam' or not info.get('hand_ring'):
        return False
    c=next((c for c in info['candidates'] if c['ring']==info['hand_ring']),{})
    width,height=meta['width'],meta['height']
    _,_,w,h=info['hand_ring']
    return (max(w*width,h*height)<.30*min(width,height) and
            (c.get('rim_error',1.)>.024 or c.get('rim_coverage',0)<.72))


def describe(meta):
    k=sig(meta)
    if k in layouts:return layouts[k]
    if len(layouts)>20:layouts.pop(next(iter(layouts)))
    found=locate(meta)
    previous=_ranked_layout(found)
    if _suspect_small_ring(meta,previous):
        ring=previous['hand_ring']
        if not button_fit(meta,ring) and not marker_fit(meta,ring):
            previous=dict(code='NS_HANDCAM_UNCLEAR',candidates=found,
                          message='候选圆屏偏小且轮廓不足，请核实完整机台位置。')
    if previous['code'] in ('NS_HANDCAM_UNCLEAR','NS_NOT_MAIMAI'):
        result=_physical_handcam(meta,previous)
        arcs=None if result else _arc_screening(meta,previous)
        if arcs and (arcs['code']=='OK' or arcs.get('ambiguous')):result=arcs
        previous=result or moving_layout(meta) or _verified_ring(meta,previous) or arcs or previous
    # Check the final decision, including a high screen recovered by a fallback.
    # Never cache a provisional selection before that check completes.
    layouts[k]=_stacked_layout(meta,previous,found)
    return layouts[k]

def portrait(meta,ring,cap,cabinet=None):
    W,H=meta['width'],meta['height']
    x,y,w,h=ring;cx=(x+w/2)*W;cy=(y+h/2)*H
    if cabinet:
        a,b,c,d=box(cabinet)
        if not (a<=cx/W<=a+c and b<=cy/H<=b+d):raise Reject('NS_LAYOUT_UNCLEAR','框体区域未覆盖手元圆屏')
        return [a,b,c,d]
    lower=0.;upper=float(W)
    if cap:
        a,b,c,d=cap
        if a+c<=cx/W:lower=(a+c)*W
        elif a>=cx/W:upper=a*W
    # Retain the full button rim, and shift up for the marquee when space permits.
    ww=min(upper-lower,max(w*W*1.31,h*H*1.14))
    hh=min(H,ww*16/9)
    ww=min(upper-lower,max(ww,hh*9/16))
    xx=min(max(cx-ww/2,lower),upper-ww)
    yy=min(max(cy-.625*hh,0),H-hh)
    return [xx/W,yy/H,ww/W,hh/H]

def match_rim(info,rect):
    # Preserve a caller's manual crop, but accept the rounded coordinates
    # returned by a chat client as the original fitted rim.
    x,y,w,h=box(rect)
    def distance(candidate):
        a,b,c,d=candidate['ring']
        return max(abs(a-x)/w,abs(b-y)/h,abs(c-w)/w,abs(d-h)/h)
    best=min(info['candidates'],key=distance,default=None)
    return list(best['ring']) if best and distance(best)<=.025 else list(rect)


_marker_fits={}

def marker_fit(meta,focus):
    """Estimate the judgement plane once. Manual quads always take precedence."""
    from pathlib import Path
    import subprocess
    if not meta.get('video') or not Path(meta['video']).is_file():
        return
    key=sig(meta),tuple(focus)
    if key in _marker_fits:
        return _marker_fits[key]
    try:
        import rim_alignment
    except ImportError:
        return
    try:
        result=rim_alignment.measure(meta,focus)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,
            rim_alignment.cv2.error,np.linalg.LinAlgError):
        result=None
    if len(_marker_fits)>=24:
        _marker_fits.pop(next(iter(_marker_fits)))
    _marker_fits[key]=result
    return result

def _arc_plane(meta,fitted,prior=None):
    """Refine only a verified cabinet. Sample physical arcs and side views once."""
    import subprocess
    from pathlib import Path
    physical=fitted.get('physical') or {}
    arcs=physical.get('fit') in ('arcs','guided_arcs') and fitted.get('plane')
    ring=fitted['ring']
    aspect=ring[2]*meta['width']/(ring[3]*meta['height'])
    side=.38<aspect<.83 and not physical.get('clipped')
    if (physical.get('calibration') or not (arcs or side) or meta.get('duration',0)<12
            or not meta.get('video') or not Path(meta['video']).is_file()):
        return
    try:
        import rim_alignment
    except ImportError:
        return
    seed=fitted['plane'] if arcs else prior
    key=(sig(meta),'arc_plane',tuple(ring),tuple(seed or ()),bool(arcs),side)
    if key in _marker_fits:
        return _marker_fits[key]
    result=None
    try:
        w=min(meta['width'],864,round(960*meta['width']/meta['height']))
        frames=[]
        for t in np.linspace(.15,.85,15):
            with Image.open(io.BytesIO(frame(meta,t*meta['duration'],width=w))) as img:
                frames.append(np.asarray(img.convert('L')))
        if arcs:
            result=rim_alignment.refine_arc_plane(frames,seed)
            if not result:
                result=rim_alignment.refine_arc_plane(frames[::2],seed)
        if not result and side:
            result=rim_alignment.oblique_plane(frames,ring,seed)
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError,
            rim_alignment.cv2.error,np.linalg.LinAlgError):
        result=None
    if len(_marker_fits)>=24:
        _marker_fits.pop(next(iter(_marker_fits)))
    _marker_fits[key]=result
    return result


def _inner_markers(meta,candidate):
    """The detected dark rim may include the housing. Verify the inner lane separately."""
    if (candidate.get('motion',0)<.35 or candidate.get('strength',0)<.5
            or candidate.get('rim_coverage',0)<.75 or candidate.get('rim_error',1)>.016):
        return
    x,y,w,h=candidate['ring']
    plane=marker_fit(meta,[x+.05*w,y+.05*h,.9*w,.9*h])
    if (plane and plane.get('markers',0)>=7 and plane.get('votes',0)>=3
            and plane.get('arc',0)>=.75 and plane.get('residual',float('inf'))<=2.):
        return dict(plane,inset=.05)


def layout(meta,args):
    scene=args.get('scene')
    if scene=='other':raise Reject('NS_NOT_MAIMAI','未识别到舞萌 DX 游玩画面，已停止分析')
    if scene=='screen_only':raise Reject('NS_CAPTURE_ONLY','仅有内录，未见实体按键与手部操作')
    if scene=='unclear':raise Reject('NS_HANDCAM_UNCLEAR','机台或手部遮挡，无法可靠识别')
    info=describe(meta)
    if info['code']=='NS_LAYOUT_UNCLEAR' and (not (args.get('hand_ring') or args.get('ring')) or (scene=='dual' and not args.get('capture'))):
        raise Reject('NS_LAYOUT_UNCLEAR',info['message'])
    ring=args.get('hand_ring') or args.get('ring') or info.get('hand_ring')
    if info['code']=='NS_RING_REVIEW':
        if scene!='handcam' or not ring or args.get('capture'):
            raise Reject('NS_RING_REVIEW',info['message'])
        candidate=confirm_ring(meta,ring)
        ring=candidate['ring']
        info=dict(info,code='OK',candidates=[candidate],hand_ring=ring)
    if not ring or info['code']=='NS_NOT_MAIMAI':
        raise Reject(info['code'],'未确认舞萌圆屏、实体按键及手部操作，已停止分析')
    ring=match_rim(info,ring)
    if scene not in ('handcam','dual'):
        raise Reject('NS_HANDCAM_UNCLEAR','需先由视觉模型查看 inspect 样帧，核实实体按键、圆屏和操作中的手')
    x,y,w,h=ring
    if not any(c['motion']>.07 and c['strength']>.31 and abs(a+b/2-x-w/2)<.27*w and abs(u+v/2-y-h/2)<.27*h
        and .5<b/w<1.7 and .5<v/h<1.7 for c in info['candidates'] for a,u,b,v in [c['ring']]):
        raise Reject('NS_LAYOUT_UNCLEAR','指定手元圆屏与视频中运动的圆形区域不符')
    cap=(args.get('capture') or info.get('capture')) if scene=='dual' else None
    if scene=='dual' and not cap:raise Reject('NS_LAYOUT_UNCLEAR','请根据样帧定位内录和手元两个区域')
    if cap:
        cap=match_rim(info,cap)
        a,b,c,d=cap
        if a<x+w/2<a+c and b<y+h/2<b+d:raise Reject('NS_LAYOUT_UNCLEAR','内录选框覆盖了手元圆屏')
        if not any(candidate['motion']>.07 and candidate['strength']>.31 and
                   abs(A+C/2-a-c/2)<.18*c and abs(B+D/2-b-d/2)<.18*d and .73<C/c<1.36 and .73<D/d<1.36
                   for candidate in info['candidates'] for A,B,C,D in [candidate['ring']]):
            raise Reject('NS_LAYOUT_UNCLEAR','所选内录未匹配完整动态圆屏，请核对内录裁切框。')
        overlap=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
        if overlap>.08*min(w*h,c*d):raise Reject('NS_LAYOUT_UNCLEAR','内录与手元选框重叠过多')
        if info.get('capture') and info.get('hand_ring')==cap and info['capture']==ring:
            raise Reject('NS_LAYOUT_UNCLEAR','内录和手元疑似对调，请重新核实')
    side=portrait(meta,ring,cap,args.get('cabinet'))
    focus=cap or ring
    fitted=next((c for c in info['candidates'] if c['ring']==focus),{})
    quad=args.get('quad')
    if quad is not None and (len(quad)!=8 or not all(type(i) in (float,int) and -.3<=i<=1.3 for i in quad)):
        raise Reject('NS_LAYOUT_UNCLEAR','透视校正需要八个归一化坐标')
    physical=fitted.get('physical')
    if physical and physical['fit']=='guided_arcs' and (quad or args.get('centers')):
        raise Reject('NS_LAYOUT_UNCLEAR','辅助框选已由本地校验，不可另行覆盖透视或按键坐标。')
    if physical and physical.get('calibration')=='fixed_dots' and not (cap or quad or args.get('centers')):
        # The screen and the raised plastic bezel are different planes.
        # Keep the spot projection for note coordinates and lane timing.
        plane=dict(quad=fitted['plane'],markers=physical['markers'],method='fixed_dots',
                   residual=physical['marker_error_px'],interval=round(meta['duration']*.85,4))
    else:
        plane=None if quad or args.get('centers') or (physical and physical['clipped']) else marker_fit(meta,focus)
    if not (cap or plane or quad or args.get('centers') or args.get('hand_ring') or args.get('ring')):
        plane=_inner_markers(meta,fitted)
    if not (cap or plane or quad or args.get('centers')) and physical:
        plane=_arc_plane(meta,fitted)
        if plane:
            # Keep the bezel quad for the exported left view. Only the note
            # sampler uses the more accurate, slightly inset display surface.
            physical=dict(physical,calibration=plane['method'],markers=plane['markers'])
    if plane:quad=plane['quad'][:]
    if physical and not quad:quad=fitted['plane'][:]
    if not quad and fitted.get('rim_quad') and (fitted['rim_coverage']>.73 or fitted.get('rim_support',0)>=2) and fitted['rim_error']<.024:
        corners=fitted['rim_quad']
        if max(abs(corners[0]-corners[4]),abs(corners[1]-corners[3]))>.002:quad=corners
    display=(physical if physical and not args.get('quad') and not cap else
             display_view(meta,scene,ring,args.get('quad'),bool(fitted)))
    # Retain the observed tilt of a well-covered physical rim even when
    # the second boundary is missing. This remains a fixed view, independent
    # of the judgement markers, with the original padding from rim_shape.
    if (display and display['method']=='fixed_region' and fitted.get('rim_quad')
            and fitted.get('rim_coverage',0)>=.75 and fitted.get('rim_error',1.)<=.016):
        display=dict(display,quad=list(fitted['rim_quad']))
    if (not (quad or cap or physical or args.get('centers') or args.get('hand_ring') or args.get('ring'))
            and display and display.get('method')=='button_rings'):
        _,plane=_button_geometry(meta,focus)
        if plane:quad=plane['quad'][:]
    # The visible dark oval may include the entire housing. Check inside
    # it before using the fallback quad for lane timing and inference.
    if (fitted and not (physical or cap or plane or args.get('quad') or args.get('centers'))):
        plane=_arc_plane(meta,fitted,quad)
        if plane:quad=plane['quad'][:]
    # The raw image can itself be reversed, independently of the game's
    # chart setting. Correct both planes in the original sampling pass.
    video_mirror=args.get('video_mirror','none')
    if mirror_mask(video_mirror):
        if not quad:
            x,y,w,h=focus
            quad=[x,y,x+w,y,x,y+h,x+w,y+h]
        quad=mirror_quad(quad,video_mirror)
        if display:
            display=dict(display,quad=mirror_quad(display['quad'],video_mirror))
    return dict(scene=scene,ring=ring,capture=cap,cabinet=side,quad=quad,left_view=display,
                **({'stacked':True} if info.get('stacked') else {}),
                video_mirror=video_mirror,
                focus_source='capture' if cap else 'handcam',focus_roundness=fitted.get('roundness'),
                marker_fit={k:v for k,v in plane.items() if k!='quad'} if plane else None)

def ticket(meta,x):
    t=float(x['t']);dur=meta['duration']
    if not 0<=t<dur:raise Reject('NS_EVIDENCE_INVALID','候选时间超出视频')
    rect=list(box(x['region']))
    if rect[2]*rect[3]>.35 or min(rect[2]*meta['width'],rect[3]*meta['height'])<5:
        raise Reject('NS_EVIDENCE_INVALID','需框住具体判定字或单个计数格')
    angle=x.get('rotation')
    if angle is not None and (type(angle) not in (int,float) or not -180<=angle<=180):
        raise Reject('NS_EVIDENCE_INVALID','判定转正角度应在正负 180 度之间')
    times=sorted(set(round(min(max(0,t+s),max(0,dur-.05)),4) for s in (-.18,-.08,0,.07,.16)))
    key=None
    return dict(evidence_id=key,times=times,region=rect,rotation=angle,notice='辅助看图。仅通过 model_read 提交判定，计数变化不能代替等级文字或判定星簇。'),times

def confirmed_restarts(final):
    """Bind two time-separated hits from a verified animation restart."""
    links = {}
    for i,left in final.items():
        other = left.get('restart_with')
        if not other or i==other:
            continue
        right = final.get(other, {})
        grade = left.get('grade')
        # Hidden BREAKs may have no word at all. A short interval requires
        # reciprocal proof from two disjoint temporal peaks in both windows.
        if left.get('source')!='native' and not (
                grade=='PERFECT' and left.get('source')=='motion' and
                left.get('paired_attack') is True and right.get('paired_previous')==i
                and 'onset' in left and 'onset' in right
                and .053<round(right['onset']-left['onset'], 9)<.088):
            continue
        if (grade not in ('GREAT','GOOD','PERFECT') or right.get('grade')!=grade
                or 'onset' not in left or 'onset' not in right
                or not .039<right['onset']-left['onset']<.136):
            continue
        # Retain the pairing only in the two independent evidence tickets.
        # Neither user event fields nor two different timestamps suffice.
        pair = (i,other,grade,left['onset'],right['onset'])
        links[i] = links[other] = pair
    return links

def _restarted(ticket, event, previous, notes):
    if len(ticket)!=6:
        return False
    prior = tickets.get(previous.get('evidence_id'))
    if not prior or len(prior)!=6 or ticket[5]!=prior[5]:
        return False
    a,b,grade,t0,t1 = ticket[5]
    if {a,b}!={previous.get('noteId'),event.get('noteId')} or not notes:
        return False
    if not (1<=a<=len(notes) and 1<=b<=len(notes)):
        return False
    first,second = notes[a-1],notes[b-1]
    if (not first.get('k') or first.get('k')!=second.get('k') or
            not .05<second['t']-first['t']<.155):
        return False
    earlier,later = (previous,event) if a==previous['noteId'] else (event,previous)
    return (earlier['grade']==later['grade']==grade and
            earlier['t']==t0 and later['t']==t1 and
            t0<=earlier['evidence_time']<t1<=later['evidence_time'])

def bind_review(meta, event, rect, rotation, *, independent=False, restart=None, early=None):
    # The model observes the first flash and chooses its clearest frame
    # separately. Bind both timestamps before filtering the export.
    key=uuid.uuid4().hex
    ticket=(sig(meta),event['t'],rect,rotation)
    if not independent and event.get('early_word') is True:
        ticket+=(('early_word',event.get('noteId'),event.get('grade'),event.get('slide_text')),)
    if independent and 'feedback_time' in event:
        ticket+=(event['evidence_time'],)
        if early is not None:
            ticket+=(None,(event.get('noteId'),early))
        elif restart is not None:
            ticket+=(restart,)
    tickets[key]=ticket
    return key

def duplicate_time(a, b):
    """Use the same 88 ms boundary for local, review and export decisions."""
    return round(abs(a-b), 9) < .088


def filter_events(meta,p,start,dur,events):
    good=[];used=set();rejected=0
    for e in events:
        t=e.get('t');key=e.get('evidence_id')
        if type(t) not in (float,int) or not start<=t<start+dur:continue
        evidence=tickets.get(key) if isinstance(key,str) else None
        idx=e.get('noteId');grade=e.get('grade')
        if not evidence or evidence[0]!=sig(meta) or abs(t-evidence[1])>.06 or key in used or e.get('pending') or not grade:
            rejected+=1;continue
        measured=len(evidence) in (5,6,7) and p.get('model_review',{}).get('mode')=='test'
        if measured:
            if (e.get('basis')!='judge' or t!=evidence[1] or e.get('feedback_time')!=t or
                    not start<=evidence[4]<start+dur or evidence[4]+.001<t):
                rejected+=1;continue
        if e.get('basis')=='judge':
            # A judgment must be on the physical screen or the capture, never a result table.
            x,y,w,h=evidence[2]
            areas=[p.get('capture'),p.get('ring')]
            if any(areas) and not any(a<=x+w/2<=a+c and b<=y+h/2<=b+d for a,b,c,d in filter(None,areas)):
                rejected+=1;continue
        if e.get('basis')=='counter':
            if type(e.get('after'))!=int or type(e.get('before'))!=int or e['before']<0 or e.get('after')!=e['before']+1 or grade in ('P1','P2','G1','G2','G3'):
                rejected+=1;continue
        elif e.get('basis')!='judge' or e.get('observed')!=grade:
            rejected+=1;continue
        if p['notes']:
            if type(idx)!=int or not 1<=idx<=len(p['notes']):rejected+=1;continue
            n=p['notes'][idx-1];q=n['t']+p['offset']
            if (not measured and slide_review.tail(n) and len(evidence)==5 and
                    evidence[4]==('early_word',idx,grade,'FAST '+grade) and grade in ('GREAT','GOOD')
                    and e.get('direction')=='FAST' and e.get('slide_text')=='FAST '+grade):
                inside=q+n['len']-.38<=t<q+n['len']-.20
            elif measured and slide_review.tail(n):
                inside=-.45<=round(t-q-n['len'],9)<=.80
                if not inside and len(evidence)==7 and evidence[6]==(idx,e.get('early_head')):
                    inside=slide_review.early_good(p,idx,e,t) and evidence[4]-t<=.343
            else:
                # Test evidence uses the same relative time comparisons as
                # the review page. Keep exact identity and clip bounds above.
                end=.45 if grade=='MISS' else .33
                inside=(round(t-q,9)>=-.20 and round(t-q-n['len'],9)<=end
                        if measured else q-.20<=t<=q+n['len']+end)
            if not (start<=q+n['len'] and q<start+dur and inside):
                rejected+=1;continue
            if e.get('nt') and e['nt'].lower()!=n['type'] or e.get('lane') is not None and n['k'] is not None and e['lane']!=n['k'] or e.get('zone') and n['zone'] and e['zone'].upper().rstrip('区')!=n['zone']:
                rejected+=1;continue
        elif not e.get('nt') or idx is not None:rejected+=1;continue
        if any((idx and idx==g.get('noteId')) or ((e['keyframe']==g['keyframe'] if 'keyframe' in e and 'keyframe' in g else duplicate_time(t,g['t'])) and grade==g['grade'] and (not e.get('direction') or not g.get('direction') or e['direction']==g['direction']) and
            (g['evidence_region']==evidence[2] or not idx) and not (measured and _restarted(evidence,e,g,p['notes'])) and not (
             g.get('stacked') is True and e.get('stacked') is True and slide_review.same_stack(p,idx,g.get('noteId')))) for g in good):
            rejected+=1;continue
        used.add(key)
        selected=evidence[4] if measured else evidence[1]
        good.append(dict(e,evidence_region=evidence[2],evidence_time=selected,evidence_rotation=evidence[3]))
    p['events']=good
    p['discarded']=rejected
