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

