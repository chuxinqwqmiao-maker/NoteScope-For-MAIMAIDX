"""Clip-local score OCR. Read a fixed percentage ROI without touching judgement labels."""
import math, json, subprocess as sp
from pathlib import Path
import numpy as np
import core, dx_scan as dx, score_review as audit, session_store

# Full-width 3.4-digit top display, rectified to 192 x 54. Leading zeros
# are not synthesized. Other layouts keep the general OCR/manual route.
COLS=(12,31,51,83,102,121,140)
MAX_BANK=48

def geometry(region):
    if len(region)==4:
        l,t,w,h=core.box(region)
        return [l,t,l+w,t,l,t+h,l+w,t+h]
    dx.coords(region,8)
    x,y,X,Y,u,v,U,V=region
    if min(math.hypot(X-x,Y-y),math.hypot(U-u,V-v),math.hypot(u-x,v-y),math.hypot(U-X,V-Y))<.003:
        raise ValueError('分数区四角过近')
    return region

def read_profile(j):
    path=Path(j['task_dir'])/'score-profile.json'
    if not path.is_file():return
    if path.is_symlink() or path.stat().st_size>32768:raise ValueError('无法读取分数校准')
    spec=json.loads(path.read_text('utf-8-sig'))
    if spec.get('source')!=j['stamp'] or spec.get('task_id')!=j['task_id']:
        raise ValueError('分数校准与来源不一致')
    geometry(spec['region'])
    points={}
    for t,v in spec['readings']:
        if not (j['window'][0]<=t<j['window'][1]):raise ValueError('分数校准时间越界')
        points[t]=round(audit.check(v)*10000)
    return spec['region'],points

def frames(j,region):
    # Crop in the decoder. No full images, frames or templates are persisted.
    import cv2
    m=j['m']
    W,H=m['width'],m['height']
    quad=(np.array(geometry(region)).reshape(4,2)*[W,H]).astype('f')
    l,t=(np.floor(quad.min(0)/2)*2).astype(int)
    r,b=np.minimum([W,H],np.ceil(quad.max(0)/2)*2).astype(int)
    w,h=r-l,b-t
    if min(w,h)<12 or w*h>1500000:raise ValueError('请选择清晰且紧贴分数的区域')
    dest=np.array([[0,0],[192,0],[0,54],[192,54]],'f')
    mat=cv2.getPerspectiveTransform(quad-np.array([l,t],'f'),dest)
    a,z=j['window']
    args=['ffmpeg','-v','error','-nostdin','-ss',str(a),'-protocol_whitelist','file','-i',m['video'],
          '-an','-t',str(z-a),'-vf',f'fps={dx.FPS},crop={w}:{h}:{l}:{t}:exact=1','-pix_fmt','gray','-f','rawvideo','-']
    out=[]
    with sp.Popen(args,stdout=sp.PIPE,stderr=sp.DEVNULL) as proc:
        try:
            while True:
                buf=proc.stdout.read(w*h)
                if not buf:break
                if len(out)%30==0 and session_store.stopped(j):raise InterruptedError('核分暂停')
                out.append(cv2.warpPerspective(np.frombuffer(buf,np.uint8).reshape(h,w),mat,(192,54)))
            if proc.wait()!=0 or len(out)<(z-a)*dx.FPS-3:raise ValueError('分数区解码不完整')
        finally:
            if proc.poll() is None:proc.kill()
    return out

def features(images,x=0,y=0):
    import cv2
    result=[]
    for im in images:
        line=im[10+y:48+y]
        result.append([cv2.resize(line[:,k+x:k+x+19],(12,18),interpolation=cv2.INTER_AREA) for k in COLS])
    v=np.asarray(result,np.float32).reshape(len(images),7,-1)
    v-=v.mean(axis=2,keepdims=True)
    return v/(np.linalg.norm(v,axis=2,keepdims=True)+.01)

def detrend(pictures):
    """Remove slow glare and coloured background bands in a rectified ROI."""
    import cv2
    x=np.array(pictures,dtype='f')
    for frame in x:
        frame-=cv2.GaussianBlur(frame,(0,0),3.7)
    # Limit the influence of the reflection boundary on the horizontal average.
    x-=.65*x.clip(-10,10).mean(axis=2,keepdims=True)
    return x.clip(-24,24)


def growing_trace(pictures,anchors,start):
    """Use labelled integer slots, including unlit leading places.

    Blanks are valid only where the calibration actually shows a blank.
    In particular, obscured units and decimal places never become zero.
    """
    import cv2
    crops,values=zip(*anchors)
    labels=np.array([[10 if c==' ' else int(c) for c in str(n).zfill(5).rjust(7)] for n in values])
    if len(set(labels[:,3:].flat))<10:return []
    ref=detrend(crops)
    banks=np.stack([features(ref,x,y) for x in (-2,0,2) for y in (-2,0,2)])
    spaces=[]
    for col in range(7):
        ix=slice(col,col+1) if col<3 else slice(3,7)
        names=np.tile(labels[:,ix].flatten(),len(banks))
        bank=banks[:,:,ix].reshape(-1,216)
        spaces.append([(k,np.ascontiguousarray(bank[names==k].T)) for k in np.unique(names)])
    samples=[]
    for first in range(0,len(pictures),192):
        clipped=detrend(pictures[first:first+192])
        block=features(clipped)
        valid=np.ones(len(block),bool)
        lit=np.zeros(len(block),bool)
        number=np.zeros(len(block),int)
        for col,classes in enumerate(spaces):
            vec=np.ascontiguousarray(block[:,col])
            best=np.full((len(vec),11),-1.,'f')
            for k,bank in classes:
                best[:,k]=cv2.gemm(vec,bank,1,None,0).max(1)
            x=COLS[col]
            # Truly unlit slots can have zero variance, hence zero correlation.
            dark=clipped[:,10:48,x:x+19].std(axis=(1,2))<1.4
            if col<2 and 10 in labels[:,col]:best[dark,10]=1.
            top=np.sort(best,axis=1)
            digit=best.argmax(1)
            blank=digit==10
            valid &= ((top[:,-1]>.84)&(top[:,-1]-top[:,-2]>.032)
                      & (~blank | (~lit & (col<2))) & (~dark | blank))
            lit |= ~blank
            number=10*number+np.where(blank,0,digit)
        for ix in np.flatnonzero(valid & (number<=1010000)):
            samples.append((round(start+(first+int(ix))/dx.FPS,5),int(number[ix])))
    # Accept only repeated direct observations. Joining two end points across
    # a gap must not count as three consecutive frames.
    groups=[]
    for t,n in samples:
        if groups and n==groups[-1]['value'] and t-groups[-1]['until']<1.5/dx.FPS:
            groups[-1]['until']=t
        else:groups.append(dict(t=t,until=t,value=n))
    return audit.stable([a for a in groups if a['until']-a['t']>1.9/dx.FPS],increasing=True)


def recognize(pictures,points,start=0,increasing=False):
    """Match only observed digits, requiring separation from competing classes."""
    import cv2
    anchors=[]
    for t,n in sorted(points.items()):
        index=round((t-start)*dx.FPS)
        if 0<=index<len(pictures) and (0 if increasing else 1000000)<=n<=1010000:
            anchors.append((pictures[index],n))
    if len({v for _,v in anchors})<5:return []
    if len(anchors)>MAX_BANK:anchors=[anchors[k] for k in np.linspace(0,len(anchors)-1,MAX_BANK,dtype=int)]
    if increasing:return growing_trace(pictures,anchors,start)
    crops,values=zip(*anchors)
    labels=np.array([list(map(int,str(n))) for n in values])
    if len(set(labels[:,3:].flat))<10:return []
    # Small translated exemplars handle perspective and hand-camera shake.
    banks=np.stack([features(crops,x,y) for x in (-2,0,2) for y in (-2,0,2)])
    spaces=[]
    for col in range(7):
        ix=slice(col,col+1) if col<3 else slice(3,7)
        names=np.tile(labels[:,ix].flatten(),len(banks))
        bank=banks[:,:,ix].reshape(-1,216)
        spaces.append([(k,np.ascontiguousarray(bank[names==k].T)) for k in np.unique(names)])
    samples=[]
    for first in range(0,len(pictures),256):
        block=features(pictures[first:first+256])
        valid=np.ones(len(block),bool)
        number=np.zeros(len(block),int)
        for col,classes in enumerate(spaces):
            vec=np.ascontiguousarray(block[:,col])
            best=np.zeros((len(vec),10),'f')
            for k,bank in classes:
                best[:,k]=cv2.gemm(vec,bank,1,None,0).max(1)
            top=np.sort(best,axis=1)
            valid &= (top[:,-1]>.935)&(top[:,-1]-top[:,-2]>.012)
            number=10*number+best.argmax(1)
        for ix in np.flatnonzero(valid & (number<=1010000)):
            samples.append((round(start+(first+int(ix))/dx.FPS,5),int(number[ix])))
    return dx.compress(samples)

def eligible(j):
    if not j.get('focused') or j.get('score_finished') and not j.get('limited'):return False
    if j.get('mode_name') not in ('analyzeByAI','practice','resume'):return False
    growing=j.get('observed',{}).get('score_mode')=='accumulate'
    # A review opened from a test is a separate child. Only that child can
    # acquire additional evidence, never the independent inference task.
    if j.get('inference') and not (j.get('parent') and growing and j['mode_name'] in ('resume','analyzeByAI')):
        return False
    return bool(j['mode_name']=='practice' or j.get('scan') or growing)


def _glare(j,region,anchors):
    obs=j.get('observed',{})
    if (len(region)!=8 or len(anchors)<8 or not obs.get('counter_points')
            or not obs.get('whole_chart',j.get('whole_chart'))):return []
    import score_glare
    p=j['project']
    weight=dict(zip(core.KINDS,core.WEIGHTS))
    chart=sorted((core.judgement_time(p,r),weight[r['type'].upper()]) for r in p['notes'])
    a,b=j['window']
    if not chart or not a<=chart[0][0]<=chart[-1][0]<b:return []
    try:
        return score_glare.scan(j['m'],region,j['window'],anchors,chart,
                                obs['counter_points'],obs.get('delay',.06),
                                lambda:session_store.stopped(j))
    except (ValueError,score_glare.cv2.error):
        # A featureless or cropped reference leaves the ordinary OCR route.
        return []


def calibrate(j,region=None):
    if not eligible(j):return
    spec=read_profile(j) if j.get('task_dir') else None
    if region is None and not spec:return
    anchors=dict(j.get('manual_points',{}))
    if spec:
        if region is None:region=spec[0]
        if list(region)==list(spec[0]):
            for t,n in spec[1].items():anchors.setdefault(t,n)
    geometry(region)
    if (j.get('local_trace') and j.get('local_score_status',{}).get('method') in ('local_calibrated_cpu','local_glare_cpu')
            and j.get('score_region')==region):
        return
    j['score_region']=region
    if len(anchors)<5:
        return
    increasing=j.get('observed',{}).get('score_mode')=='accumulate'
    trace=_glare(j,region,anchors) if increasing else []
    method='local_glare_cpu' if trace else 'local_calibrated_cpu'
    if not trace:
        trace=recognize(frames(j,region),anchors,j['window'][0],increasing=increasing)
    # Never trust a locally read plateau in conflict with a verified timestamp.
    comparisons=[abs(n-a['value']) for t,n in anchors.items() for a in trace if a['t']<=t<=a['until']]
    if len(comparisons)<4 or any(v>(0 if increasing else 1) for v in comparisons) or len(trace)<3:
        j['local_score_status']=dict(method='manual',anchors=len(anchors),reason='本段数字校准未通过，沿用已核检查点')
        return
    j['local_trace']=trace
    j['local_score_status']=dict(method=method,anchors=len(anchors),checked=len(comparisons),plateaus=len(trace))
    if j.get('outstanding')=='checkpoint':
        j.pop('last_split',None)
        j.pop('outstanding',None)
