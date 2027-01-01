"""Recover the plane of the cabinet from the eight fixed judgement markers."""
import math
import numpy as np
import cv2

N=720
S=512
R=220.
HALF=S*.5
A = np.arange(N)*math.tau/N
RAYS = np.float32(np.stack((np.sin(A),-np.cos(A)),1))
LABELS = (np.arange(8)*N/8+N/16).astype(int)
DOTS = RAYS[LABELS]
def project(h,points):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1,1,2),h).reshape(points.shape)


def normalize(rgb,rect):
    h,w=rgb.shape[:2]
    a,b,dx,dy=np.array(rect)*[w,h,w,h]
    xstep,ystep=.473*dx/R,.473*dy/R
    mtx=np.float64([[xstep,0,a+dx/2-HALF*xstep],[0,ystep,b+dy/2-HALF*ystep],[0,0,1]])
    crop = cv2.warpAffine(rgb,mtx[:2],(S,S),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    return crop,mtx


def ring(gray):
    # Sample the bright narrow rim. The ellipse only selects a search band.
    xx=np.arange(-42,43,dtype=np.float32)
    pos=RAYS[:,None,:]*(R+xx[None,:,None])+HALF
    scan=cv2.remap(gray,pos,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    scan=cv2.GaussianBlur(scan,(3,3),.74)
    scores=scan.copy()
    for distance in [7,13]:
        scores-=np.minimum(220.,np.maximum(np.roll(scan,distance,axis=1),np.roll(scan,-distance,axis=1)))*.38
    scores-=np.abs(xx)*1.8
    scores[:,np.abs(xx)>36]=-999
    init=np.argmax(scores,axis=1)
    points=pos[np.arange(N),init]
    keep=scores.max(axis=1)>37
    if keep.sum()<N*.35:return
    for tol in [15,9,5,3,2.5]:
        if keep.sum()<N*.33:return
        center,size,deg=cv2.fitEllipse(points[keep])
        if not all(355<v<515 for v in size) or max(abs(v-HALF) for v in center)>34:return
        alpha=math.radians(deg)
        vec=np.float32([[math.cos(alpha),-math.sin(alpha)],[math.sin(alpha),math.cos(alpha)]])
        transform=vec@np.diag(np.float32(size)/2)@vec.T
        circle=RAYS@transform.T+np.float32(center)
        inv=np.linalg.inv(transform)
        residual=R*(np.linalg.norm((points-np.array(center))@inv.T,axis=1)-1.)
        keep=(np.abs(residual)<tol)&(scores.max(axis=1)>37)
    if keep.mean()<.32:return
    return circle,keep


def peaks(gray,circle):
    # Score width and contrast on both sides of the line, to distinguish
    # the eight equally spaced white disks from letters on the cabinet.
    n=np.roll(circle,2,axis=0)-np.roll(circle,-2,axis=0)
    n=np.float32(np.stack((-n[:,1],n[:,0]),1))
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),.001)
    grid=circle[:,None,:]+np.arange(-13,14,dtype=np.float32)[None,:,None]*n[:,None,:]
    patch=cv2.remap(gray,grid,None,cv2.INTER_LINEAR).astype(np.float32)
    med=np.median(patch[:,11:16],axis=1)
    peaks=[]
    for d in range(4,10):
        bright=np.minimum(patch[:,13+d],patch[:,13-d])*.70+med*.30
        for offset in [7,12]:
            base=np.maximum(np.roll(patch,offset,axis=0)[:,13+d],np.roll(patch,-offset,axis=0)[:,13+d])
            other=np.maximum(np.roll(patch,offset,axis=0)[:,13-d],np.roll(patch,-offset,axis=0)[:,13-d])
            val=bright-.5*(base+other)
            val=np.minimum(val,med*.75)
            peaks.append(val)
    s=np.max(peaks,axis=0)
    s=(np.roll(s,1)+s*2+np.roll(s,-1))/4
    inds=[]
    for idx in np.argsort(-s):
        if s[idx]<25 or len(inds)==18:break
        if all(min(abs(idx-a),N-abs(idx-a))>24 for a in inds):inds.append(int(idx))
    return inds,s

def _angles(index):
    return (index+N/2)%N-N/2


def fit(gray):
    seen=ring(gray)
    if seen is None:
        return
    circle,ok=seen
    idx,s=peaks(gray,circle)
    idx=np.array(idx)
    if len(idx)<6:
        return
    best=None
    visited=set()
    for shift in range(-50,51,8):
        delta=np.abs(_angles(idx[None,:]-LABELS[:,None]-shift))
        rating=s[idx][None,:]-delta*1.95
        rating[delta>39]=-1
        valid=rating.max(axis=1)>8
        assignment=idx[rating.argmax(axis=1)]
        if valid.sum()<6 or tuple(assignment) in visited:
            continue
        visited.add(tuple(assignment))
        matrix,mask=cv2.findHomography(DOTS[valid],circle[assignment[valid]],cv2.RANSAC,5.5,maxIters=180)
        if matrix is None or mask.sum()<6 or not np.isfinite(matrix).all():
            continue
        # Match all disks again against the fitted perspective, and refit
        # with least squares. No sector may share a dot with another one.
        for _ in range(2):
            dist=np.linalg.norm(project(matrix,DOTS)[:,None,:]-circle[idx][None,:,:],axis=-1)
            assignment=idx[dist.argmin(axis=1)]
            valid=dist.min(axis=1)<6.5
            if valid.sum()<6 or len(set(assignment[valid]))!=int(valid.sum()):
                matrix=None
                break
            matrix,_=cv2.findHomography(DOTS[valid],circle[assignment[valid]],0)
            if matrix is None or not np.isfinite(matrix).all():
                matrix=None
                break
        if matrix is None:
            continue
        pos=project(matrix,DOTS)-HALF
        angle=np.arctan2(pos[:,0],-pos[:,1])*N/math.tau
        error=_angles(angle-LABELS)
        if (max(abs(error[[0,7]]))>41 or np.mean(abs(error))>46
                or np.max(abs(error))>83 or np.linalg.det(matrix[:2,:2])<=0
                or np.linalg.norm(matrix[2,:2])>.34):
            continue
        err=np.linalg.norm((pos+HALF)[valid]-circle[assignment[valid]],axis=-1)
        if err.max()>5.5 or np.mean(err)>2.8:
            continue
        # Verify unsupported arcs as well as the fitted markers.
        plane=project(np.linalg.inv(matrix),circle)
        residual=R*abs(np.linalg.norm(plane,axis=1)-1)
        if np.quantile(residual,.91)>4.8:
            continue
        rating=float(valid.sum())*2+float(np.mean(np.minimum(s[assignment[valid]],110)))/100-float(np.mean(err))*.2
        if best is None or rating>best[0]:
            best=rating,matrix,int(valid.sum()),round(float(err.max()),3), round(float(ok.mean()),3)
    if best:
        return best[1:]


def _stable_spots(frames,gray,center,extent,*,inner=.70):
    """Persistent compact screen markers. A bright circular timing line is optional."""
    scale=float(np.sqrt(np.prod(extent)))
    candidates=[]
    # Use a few exposure levels. Glare or a passing hand can merge disks in
    # one segmentation; identical detections on other levels get one vote.
    for level in (152,128,176):
        _,_,stats,xy=cv2.connectedComponentsWithStats(np.uint8(gray>level),8)
        radius=np.linalg.norm((xy-center)*2/extent,axis=1)
        near=(radius>inner)&(radius<1.09)
        for i in np.flatnonzero(near&(stats[:,4]>=max(5.,.000045*scale**2))&
                                (stats[:,4]<.0032*scale**2)):
            x,y,w,h,area=stats[i]
            if min(w,h)<.30*max(w,h) or area<.42*w*h or max(w,h)>.092*scale:
                continue
            around=np.rint(xy[i]+RAYS[::45]*max(4.,max(w,h)*.90)).astype(int)
            inside=((around>=0)&(around<[gray.shape[1],gray.shape[0]])).all(1)
            if inside.sum()<12:
                continue
            a,b=around[inside].T
            # Do not count a bright dot that only appeared on one or two frames.
            disk=np.percentile(frames[:,y:y+h,x:x+w],80,axis=(1,2))
            contrast=disk-np.median(frames[:,b,a],axis=1)
            votes=(disk>=115)&(contrast>45)
            if votes.sum()<max(3,math.ceil(.4*len(frames))):
                continue
            quality=votes.mean()+.25*area/(w*h)+min(.25,np.median(contrast[votes])/720.)
            candidates.append((quality,xy[i],votes))
    keep=[]
    for p in sorted(candidates,key=lambda v:-v[0]):
        if all(np.linalg.norm(p[1]-q[1])>.032*scale for q in keep):
            keep.append(p)
            if len(keep)>=20:
                break
    return keep


def oblique_plane(frames, rect, quad):
    """Recheck the sampling plane of an accepted side view, never admit a cabinet.

    The dark rim can enclose the plastic bezel, not the gameplay surface.
    Seek one recurrent octagon within it. Do not assign each point to its
    nearest prior key: foreshortening can move a key across that boundary.
    """
    if len(frames)<7:
        return
    h,w=frames[0].shape
    x,y,a,b=np.array(rect)*[w,h,w,h]
    if min(a,b)<135 or not .38<a/b<.83:
        return
    extent=np.array([a,b])
    center=np.array([x+a/2,y+b/2])
    frames=np.asarray(frames,dtype=np.uint8)
    gray=np.median(frames,axis=0).astype(np.uint8)
    # Replayed stills are not independent observations.
    if len({im.tobytes() for im in frames})<5:
        return
    spots=_stable_spots(frames,gray,center,extent,inner=.43)
    if len(spots)<7:
        return
    weights,xy,seen=map(np.array,zip(*spots))
    dx,dy=((xy-center)/extent).T
    delta=_angles(np.arctan2(dx,-dy)[None,:]*N/math.tau-LABELS[:,None])
    limit=max(2.,.011*math.sqrt(a*b))
    matches=[]
    tried=set()
    for shift in range(-54,55,6):
        diff=np.abs(_angles(delta-shift))
        index=(diff-weights*10).argmin(1)
        valid=diff[np.arange(8),index]<44
        key=tuple(np.where(valid,index,-1))
        if key in tried or valid.sum()<6 or np.unique(index[valid]).size!=valid.sum():
            continue
        tried.add(key)
        matrix,mask=cv2.findHomography(DOTS[valid],xy[index[valid]],cv2.RANSAC,limit,maxIters=150)
        if matrix is None or mask.sum()<6 or not np.isfinite(matrix).all():
            continue
        dist=np.linalg.norm(project(matrix,DOTS)[:,None]-xy[None],axis=2)
        valid=dist.min(1)<limit
        ids=dist.argmin(1)[valid]
        if len(ids)<7 or len(np.unique(ids))!=len(ids):
            continue
        support=seen[ids].sum(0)
        votes=np.flatnonzero(support>=5)
        if (len(votes)<math.ceil(.55*len(frames)) or votes[-1]-votes[0]<len(frames)//2
                or (support>=6).sum()<3):
            continue
        m,_=cv2.findHomography(DOTS[valid],xy[ids],0)
        if m is None or not np.isfinite(m).all() or np.linalg.det(m)<=0:
            continue
        # Side views have perspective mostly along the horizontal axis.
        # Reject a 45-degree cyclic alias or an ambiguous camera roll.
        dx,dy=m[2,:2]
        if not .09<abs(dx)<.36 or abs(dy)>.55*abs(dx):
            continue
        axes=(m[:2,:2]-np.outer(m[:2,2],m[2,:2]))/extent[:,None]
        roll=math.atan2(axes[1,0]-axes[0,1],axes.trace())
        if abs(roll)>math.radians(28):
            continue
        border=project(m,RAYS)
        size=np.ptp(border,axis=0)
        offset=(border.max(0)+border.min(0))*.5-center
        if (np.any(size<.53*extent) or np.any(size>1.12*extent)
                or np.any(abs(offset)>.14*extent)):
            continue
        pred=project(m,DOTS)
        error=np.linalg.norm(pred[valid]-xy[ids],axis=1)
        if error.max()>limit or error.mean()>.50*limit:
            continue
        matches.append((len(ids),float(error.max()),len(votes),m))
    if not matches:
        return
    count,error,votes,best=max(matches,key=lambda v:(v[0],-v[1]))
    pos=project(best,DOTS)
    if any(np.linalg.norm(project(m,DOTS)-pos,axis=1).max()>2*limit
           for _,_,_,m in matches):
        return
    import timeline_frames as tf
    corners=np.float32([[-1,-1],[1,-1],[-1,1],[1,1]])/(2*tf._RADIUS)
    if quad is None:
        quad=[x/w,y/h,(x+a)/w,y/h,x/w,(y+b)/h,(x+a)/w,(y+b)/h]
    prior=project(tf._initial(quad,w,h),DOTS)
    change=np.linalg.norm(pos-prior,axis=1)
    if not np.isfinite(change).all() or np.median(change)<2*limit or (change<limit).sum()>=4:
        return
    points=project(best,corners)/[w,h]
    if not np.isfinite(points).all() or points.min()<-.295 or points.max()>1.295:
        return
    return dict(method='oblique_dots',quad=points.ravel().round(9).tolist(),
                markers=count,votes=votes,residual=round(error,3),
                median_shift_px=round(float(np.median(change)),3),sample_width=w)


def spot_plane(frames,gray,rect):
    """Fit at least seven distinct, recurrent disks with no continuous line.

    Only a proposal: the caller must still measure the physical annulus
    independently of the display before accepting any camera geometry.
    """
    h,w=gray.shape
    x,y,a,b=np.array(rect)*[w,h,w,h]
    extent=np.array([a,b])
    if (len(frames)<5 or min(extent)<135 or
            not .40<min(extent)/max(extent)<.82):
        return
    center=np.array([x+a/2,y+b/2])
    spots=_stable_spots(np.asarray(frames),gray,center,extent)
    if len(spots)<7:
        return
    weights,xy,seen=map(np.array,zip(*spots))
    dx,dy=((xy-center)/extent).T
    angles=np.arctan2(dx,-dy)*N/math.tau
    delta=_angles(angles[None,:]-LABELS[:,None])
    scale=float(np.sqrt(a*b))
    limit=max(2.25,.012*scale)
    tried=set()
    matches=[]
    for shift in range(-48,49,6):
        diff=np.abs(_angles(delta-shift))
        index=(diff-weights*4).argmin(1)
        valid=diff[np.arange(8),index]<38
        key=tuple(np.where(valid,index,-1))
        if valid.sum()<7 or key in tried or np.unique(index[valid]).size!=valid.sum():
            continue
        tried.add(key)
        matrix,mask=cv2.findHomography(DOTS[valid],xy[index[valid]],cv2.RANSAC,limit,maxIters=150)
        if matrix is None or not np.isfinite(matrix).all() or mask.sum()<7:
            continue
        distance=np.linalg.norm(project(matrix,DOTS)[:,None]-xy[None],axis=2)
        index=distance.argmin(1)
        valid=distance.min(1)<limit
        ids=index[valid]
        if len(ids)<7 or np.unique(ids).size!=len(ids):
            continue
        if ((seen[ids].sum(0)>=5).sum()<3 or
                (seen[ids].sum(0)>=6).sum()<2):
            continue
        matrix,_=cv2.findHomography(DOTS[valid],xy[ids],0)
        if matrix is None or not np.isfinite(matrix).all() or np.linalg.det(matrix)<=0:
            continue
        tilt=np.linalg.norm(matrix[2,:2])
        if not .105<tilt<.36:
            continue
        pred=project(matrix,DOTS)
        error=np.linalg.norm(pred[valid]-xy[ids],axis=1)
        if error.max()>limit or error.mean()>.55*limit:
            continue
        # Resolve cyclic label aliases by the top two targets, not by the
        # nearest individual key in a strongly foreshortened side of the ring.
        px,py=((pred-center)/extent).T
        rot=np.abs(_angles(np.arctan2(px,-py)*N/math.tau-LABELS))
        if rot[[0,7]].max()>42 or rot.max()>86 or rot.mean()>48:
            continue
        score=valid.sum()-error.mean()/limit-rot[[0,7]].mean()/60.
        matches.append((score,matrix,int(valid.sum()),float(error.max())))
    if not matches:
        return
    matches.sort(key=lambda v:-v[0])
    _,best,count,error=matches[0]
    if any(np.linalg.norm(project(m,DOTS)-project(best,DOTS),axis=1).max()>2*limit
           for _,m,_,_ in matches[1:]):
        return
    return best,count,error


def _crop(meta,rect):
    x,y,w,h=np.float64(rect)*np.float64([meta['width'],meta['height']]*2)
    if min(w,h)<118:
        return
    # Align the crop exactly to the even source coordinates used by FFmpeg.
    a=int(max(0,x-.17*w)//2)*2
    b=int(max(0,y-.17*h)//2)*2
    width=int((min(meta['width'],x+1.17*w)-a)//2)*2
    height=int((min(meta['height'],y+1.17*h)-b)//2)*2
    # Use exact integer pixels even when the crop abuts an image edge.
    return ((x-a)/width,(y-b)/height,w/width,h/height),a,b,width,height


def _estimate(frames):
    if len(frames)<7:
        return
    # At least two independent subsets must support the same projection.
    location=[]
    for subset in (frames,frames[::2],frames[1::2]):
        image=np.median(np.stack(subset),axis=0).astype('uint8')
        result=fit(image)
        if result is None:
            continue
        m,count,error,coverage=result
        if coverage<.52:
            continue
        location.append((m,count,error,coverage))
    if len(location)<2:
        return
    first=location[0]
    pos=project(first[0],DOTS)
    votes=[x for x in location if np.linalg.norm(project(x[0],DOTS)-pos,axis=1).max()<6.]
    if len(votes)<2 or max(v[1] for v in votes)<7:
        return
    matrix,count,error,coverage=max(votes,key=lambda r:r[1]-r[2]*.13)
    return matrix,dict(markers=count,residual=error,arc=coverage,votes=len(votes))


def measure(meta,rect,window=None):
    import core
    crop=_crop(meta,rect)
    if not crop:
        return
    sub,x,y,w,h=crop
    width=min(max(w,480),720)
    vf=f'crop={w}:{h}:{x}:{y},scale={width}:-2,format=yuvj420p'
    window=window or (0.,meta['duration'])
    dur=window[1]-window[0]
    if dur<.65:
        return
    mid=window[0]+dur*.5
    for span in dict.fromkeys([dur*.31,min(dur*.31,1.45)]):
        frames=[]
        for t in np.linspace(mid-span,mid+span,9):
            raw=core.run(['ffmpeg','-nostdin','-v','error','-ss',str(float(t)),
                          '-protocol_whitelist','file','-i',meta['video'],'-map','0:V:0',
                          '-an','-sn','-dn','-vf',vf,'-frames:v','1','-vcodec','mjpeg',
                          '-q:v','2','-f','image2pipe','-'],timeout=12)
            gray=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
            if gray is None:
                return
            sample,origin=normalize(gray,sub)
            frames.append(sample)
        estimate=_estimate(frames)
        if not estimate:
            continue
        matrix,info=estimate
        scale=np.array([[w/gray.shape[1],0,x],[0,h/gray.shape[0],y],[0,0,1]])
        world=scale@origin@matrix
        corners=np.float32([[-1,-1],[1,-1],[-1,1],[1,1]])*1.095
        values=project(world,corners)/[meta['width'],meta['height']]
        if not np.isfinite(values).all() or values.min()<-.295 or values.max()>1.295:
            continue
        return dict(quad=values.reshape(-1).round(9).tolist(),interval=round(2*span,4),**info)


def moving_candidate(meta,regions):
    """Recover a moving portrait cabinet when the long-run median smears the rim."""
    import core
    if meta['width']>=meta['height'] or meta['duration']<4 or meta['height']>3.4*meta['width']:
        return
    span=min(meta['duration']*.31,1.45)
    images=[]
    for step in np.linspace(-span,span,9):
        raw=core.frame(meta,meta['duration']*.5+float(step),width=540)
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        if im is None:
            return
        images.append(im)
    stack=np.stack(images)
    median=np.median(stack,axis=0).astype('uint8')
    h,w=median.shape
    deviation=stack.std(0)
    if np.mean(deviation>11)<.02:
        return
    tested=0
    for cx,cy,rx,ry in regions(median):
        if not (.17*w<rx<.46*w and .10*h<ry<.33*h):
            continue
        tested+=1
        if tested>6:
            break
        for scale in (.94,1.):
            width=2*rx*scale
            height=2*ry*scale
            rect=[(cx-width/2)/w,(cy-height/2)/h,width/w,height/h]
            found=[]
            for z,img in enumerate(images):
                gray,origin=normalize(img,rect)
                fit_frame=fit(gray)
                if fit_frame is None:
                    continue
                matrix,count,residual,arc=fit_frame
                if arc<.57:
                    continue
                found.append((z,origin@matrix,count,residual,arc))
            if len(found)<4:
                continue
            points=np.stack([project(m,DOTS) for _,m,*_ in found])
            dist=np.linalg.norm(points-np.median(points,axis=0),axis=2)
            support=[v for v,d in zip(found,dist) if d.max()<.08*min(rx,ry)]
            if (len(support)<4 or sum(s[2]>=7 for s in support)<2 or
                    support[-1][0]-support[0][0]<4):
                continue
            mat=cv2.findHomography(DOTS,np.median([project(m,DOTS) for _,m,*_ in support],axis=0),0)[0]
            if mat is None or not np.isfinite(mat).all():
                continue
            # The rim alone cannot identify a handcam. Require time-varying
            # content both inside and around the physical buttons.
            angles=np.arange(N//6)*6
            sample=RAYS[angles,None,:]*np.linspace(.60,1.35,28,dtype=np.float32)[None,:,None]
            levels=[]
            for z,m,*_ in support:
                xy=project(m,sample)
                levels.append(cv2.remap(images[z],xy,None,cv2.INTER_LINEAR))
            change=np.std(levels,axis=0)
            motion=round(float((change[:,:12]>11).mean()),3)
            outer=round(float((change[:,17:]>10).mean()),3)
            if motion<.14 or outer<.095:
                continue
            corners=np.float32([[-1,-1],[1,-1],[-1,1],[1,1]])*1.095
            quad=project(mat,corners)/[w,h]
            if quad.min()<-.29 or quad.max()>1.29:
                continue
            line=project(mat,RAYS*1.055)
            left,top=np.maximum(0,line.min(0)/[w,h])
            right,bottom=np.minimum(1,line.max(0)/[w,h])
            center=np.array([left,top,right-left,bottom-top])
            if min(center[2:])<.19:
                continue
            ring_box=center.round(7).tolist()
            plane=dict(quad=quad.reshape(-1).round(9).tolist(),interval=round(2*span,4),
                       markers=max(s[2]for s in support),votes=len(support),
                       residual=max(s[3]for s in support),arc=min(s[4]for s in support))
            return dict(ring=ring_box,motion=motion,outer=outer,strength=plane['arc']),plane


def refine_arc_plane(frames, quad, *, baseline=None):
    """R16. Refine the sampling plane only after the two physical rims are verified.

    No continuous judgement line is needed. A moving camera, repeated hotspots,
    missing landmarks or a weak improvement leave the physical fit unchanged.
    """
    import timeline_frames as tf

    if len(frames) < 5:
        return
    h,w = frames[0].shape
    if min(h,w)<180 or any(im.shape!=(h,w) for im in frames):
        return
    seed = tf._initial(quad,w,h)
    ref = tf._project(seed,tf._MARKS)
    radius = float(np.median(np.linalg.norm(ref-ref.mean(0),axis=1)))
    if not 105 < radius < .60*max(w,h):
        return
    frames = np.asarray(frames,dtype=np.uint8)
    gray = np.median(frames,axis=0).astype(np.uint8)
    template = cv2.GaussianBlur(tf._TEMPLATE,(5,5),1.)
    # Partial arcs already use the unpadded physical plane. With a full
    # bezel the model may still be using a rectangle. Measure improvement
    # against that actual sampling plane, never against the search seed.
    prior = seed if baseline is None else tf._initial(baseline,w,h)
    _,base,_ = tf._refine(gray,prior,template)
    if base>=6:
        return
    # Detect the broad, repeatedly light centre of each diamond. A thin
    # line or one bright frame cannot produce a valid disk.
    s = radius / 430.
    raw = cv2.GaussianBlur(gray,(5,5),max(.7,1.6*s))
    peaks = []
    pad = round(36*s)
    y,x = np.ogrid[-pad:pad+1,-pad:pad+1]
    d2 = (x*x+y*y)/(s*s)
    core,edge = d2<80,(d2>800)&(d2<1260)
    kernel = np.ones((2*max(3,round(12*s))+1,)*2,np.uint8)
    for threshold in (95,110,125,140,155,170,185):
        dt = cv2.distanceTransform((raw>threshold).astype(np.uint8),cv2.DIST_L2,5)
        ys,xs = np.nonzero((dt==cv2.dilate(dt,kernel))&(dt>max(2.,7.2*s))&(dt<29*s))
        if len(xs)>2048:
            return
        for y,x in zip(ys,xs):
            if min(x,y,w-x-1,h-y-1)<pad or np.linalg.norm(ref-[x,y],axis=1).min()>.36*radius:
                continue
            chip = raw[y-pad:y+pad+1,x-pad:x+pad+1]
            contrast = float(chip[core].mean()-np.median(chip[edge]))
            if contrast<29:
                continue
            patches = frames[:,y-pad:y+pad+1,x-pad:x+pad+1]
            ok = (patches[:,core].mean(1)-np.median(patches[:,edge],axis=1)>26)
            if ok.sum()<max(3,len(frames)//2+1):
                continue
            peaks.append((x,y,contrast*.65+threshold*.2+min(dt[y,x]/s,16)*3))
    if len(peaks)<6:
        return
    spots = np.asarray(peaks)
    src,dst = [],[]
    for index,center in enumerate(ref):
        dist = np.linalg.norm(spots[:,:2]-center,axis=1)
        near = np.flatnonzero(dist<.36*radius)
        if not len(near):
            continue
        k = near[np.argmax(spots[near,2]-.22*dist[near]/s)]
        close = ((np.linalg.norm(spots[:,:2]-spots[k,:2],axis=1)<9*s)&
                 (spots[:,2]>spots[k,2]-30))
        src.append(tf._MARKS[index])
        dst.append(np.median(spots[close,:2],axis=0))
    if len(src)<6:
        return
    fitted,mask = cv2.findHomography(np.float32(src),np.float32(dst),cv2.RANSAC,max(2.5,8*s))
    if fitted is None or mask is None or mask.sum()<6 or not np.isfinite(fitted).all():
        return
    dots = tf._project(fitted,tf._MARKS)
    if (not np.isfinite(dots).all() or np.linalg.norm(dots-ref,axis=1).max()>.34*radius
            or np.linalg.norm(dots.mean(0)-ref.mean(0))>.13*radius):
        return
    refined,count,_ = tf._refine(gray,fitted,template)
    if count<max(6,base+2) or not np.isfinite(refined).all():
        return
    final = tf._project(refined,tf._MARKS)
    if np.linalg.norm(final-dots,axis=1).max()>max(3.,8*s):
        return
    votes = sum(tf._refine(im,refined,template)[1]>=4 for im in frames)
    if votes<max(3,len(frames)//2+1):
        return
    corners = np.float32([[-1,-1],[1,-1],[-1,1],[1,1]])/(2*tf._RADIUS)
    xy = tf._project(refined,corners) / [w,h]
    polygon = np.float32(xy[[0,1,3,2]])
    if (not np.isfinite(xy).all() or xy.min()<-.295 or xy.max()>1.295 or
            not cv2.isContourConvex(polygon) or cv2.contourArea(polygon,oriented=True)<=0):
        return
    return dict(quad=xy.ravel().round(9).tolist(), method="r16_fiducials", markers=count,
                previous_markers=base, votes=votes, inliers=int(mask.sum()))
