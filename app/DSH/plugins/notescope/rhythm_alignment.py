"""Chart synchronization using only aggregate button activity and event positions."""
import numpy as np
from contextlib import closing
import cv2
import core
import timeline_frames as frames
import math


def _rays():
    a,r=np.meshgrid(np.linspace(-.218,.218,19),np.linspace(.52,1.18,24))
    a=a[None]+np.radians(22.5+np.arange(8)*45)[:,None,None]
    return np.float32(np.stack((r*np.sin(a),-r*np.cos(a)),axis=-1))

RAYS=_rays()


def sample(meta,view,window=None):
    """Discard frames after measuring four rings on the eight buttons."""
    start,end=window or (0.,meta['duration'])
    w,h=meta['width'],meta['height']
    base=frames._initial(view['quad'],w,h)
    track=None
    if (view.get('marker_fit')or{}).get('interval',end-start)<min(4.,.22*(end-start)) and view.get('scene')!='dual':
        track=frames.movement(meta,view['quad'],(start,end),lambda:False)
    if track:
        left,top,right,bottom=0,0,w,h
        size=416
    else:
        corners=frames._project(base,RAYS).reshape(-1,2)
        left,top=np.maximum(np.int32(corners.min(0))//2*2-4,0)
        right,bottom=np.minimum(np.int32(corners.max(0))//2*2+6,[w,h])
        size=240
    if min(right-left,bottom-top)<96:
        return
    xy=np.float64([[size/(right-left),0,-left*size/(right-left)],
                   [0,size/(bottom-top),-top*size/(bottom-top)],[0,0,1.]])
    coord=frames._project(xy@base,RAYS).reshape(-1,19,2)
    times,values=[],[]
    vf=f'crop={right-left}:{bottom-top}:{left}:{top},scale={size}:{size}:flags=area,format=rgb24'
    last=None
    with closing(frames._decode(meta,start,end,vf,(size,size,3))) as images:
        for t,image in images:
            if track:
                coord=frames._project(xy@frames._matrix(track,t),RAYS).reshape(-1,19,2)
            pix=np.float32(cv2.remap(image,coord,None,cv2.INTER_LINEAR)).reshape(8,24,19,3)
            if last is None:
                last=pix
            red,green,blue=pix.transpose(3,0,1,2)
            motion=np.abs(pix-last).mean(3)
            neutral=np.minimum(np.minimum(red,blue),green)
            saturation=np.maximum(np.maximum(red,blue),green)-neutral
            contrast=(red+green)*.5-blue
            warm=np.maximum(green-blue,0)*np.maximum(red-blue,0)/180.
            last=pix
            obs=np.stack((motion,neutral,saturation,contrast,warm)).reshape(5,8,4,6,19).mean((3,4))
            times.append(t)
            values.append(obs)
    if len(times)<60:
        return
    return np.asarray(times),np.asarray(values)

_FPS=100
# The same chart-to-camera lane indices serve both the spectral search
# and the final per-key onset check. Never transform the input chart here.
_LANES={mode:np.array([core.mirror_key(key,mode)-1 for key in range(1,9)])
        for mode in core.MIRROR_MODES}

def _signals(times,pixels):
    # Hue contrast changes sharply on the hit line. Remove sustained light
    # and changes common to every button before looking for the chart rhythm.
    grid=np.arange(0.,times[-1],1./_FPS)
    motion,light,saturation,contrast,warm=pixels.transpose(1,0,2,3)
    def energy(values):
        arr=np.stack([np.interp(grid,times,channel) for channel in values.T])
        arr-=cv2.blur(arr,(55,1))
        arr-=arr.mean(0,keepdims=True)*.82
        return np.clip(arr/(arr.std(1,keepdims=True)+.002),-3.,3.)
    near=.54*energy(contrast[:,:,1])+.46*energy(warm[:,:,1])
    outside=.55*energy(warm[:,:,3])+.45*energy(contrast[:,:,3])
    inner=.3*energy(saturation[:,:,1])+.7*energy(light[:,:,1])
    edge=.4*energy(motion[:,:,1])+.6*energy(motion[:,:,3])
    return np.stack([near,outside,inner,edge])


def _sync_candidates(sig,t,k):
    data=sig[0]+.19*sig[1]+.12*sig[2]
    n=data.shape[-1]
    count=len(t)
    size=1<<int(n+int(np.ceil(t.max()*_FPS*1.01))+16).bit_length()
    waves=np.fft.rfft(data,size)
    candidates=[]
    for rate in np.arange(.997,1.0041,.0005):
        ref=np.zeros((8,size))
        frames=np.rint(t*rate*_FPS).astype(int)
        np.add.at(ref,(k,frames),1.)
        spectra=np.fft.rfft(ref).conj()
        m=frames.max()
        # Require sufficient overlap, including for a cut starting mid-song.
        shifts=np.arange(-int(m),n,2)
        lo=np.searchsorted(frames,-shifts)
        hi=np.searchsorted(frames,n-shifts)
        overlap=hi-lo
        ok=((np.minimum(n-shifts,m)-np.maximum(-shifts,0))>=.77*min(n,m))&(overlap>=max(38,.22*count))
        shifts,overlap=shifts[ok],overlap[ok]
        if len(shifts)==0:continue
        for mode,lanes in _LANES.items():
            a=waves[lanes]
            score=np.fft.irfft((a*spectra).sum(0),size)[shifts]/np.sqrt(overlap)
            for _ in (0,1):
                z=int(score.argmax())
                candidates.append((float(score[z]),float(shifts[z]/_FPS),round(float(rate),6),mode))
                score[abs(shifts-shifts[z])<.22*_FPS]=-np.inf
    return sorted(candidates,reverse=True)


def _onset(curves,offsets,which=None):
    # Entry lane contrast either rises within the disc or is followed by
    # a delayed pulse at the outer key on displays with no grade lettering.
    s=offsets[4:-4]
    diff=(curves[:,8:]-curves[:,:-8])*.42+(curves[:,6:-2]-curves[:,2:-6])*.58
    inner,outer,_,movement=diff
    if which is None:
        which=bool(outer[(s>=9)&(s<=22)].max()>.42 and
                   movement[(s>=-9)&(s<=0)].max()>.47 and
                   inner[(s>=-8)&(s<=1)].max()>inner[(s>=-17)&(s<-8)].max())
    v=outer if which else inner
    test=(s>=7)&(s<=23) if which else (s>=-19)&(s<=1)
    k=int(np.where(test,v,-np.inf).argmax())
    local=np.abs(s-s[k])<=3
    weights=np.maximum(0.,v[local]-.25*v[k])
    if weights.sum()<=0:
        return int(s[k]),0.,which
    dt=np.average(s[local],weights=weights)
    # Outside light is refreshed one 30-fps tick after the judgement.
    return dt-(3.0 if which else 0.),v[k],which


def align(times,pixels,notes):
    stamps=sorted((n['t'],int(n['k'])-1) for n in notes
                  if n['type'] in ('tap','break') and not n['len'] and
                  not n.get('slide') and not n.get('zone') and 1<=n['k']<=8)
    if (len(stamps)<90 or stamps[0][0]<0 or stamps[-1][0]>720 or
            times[-1]>720 or len(times)<80):
        return
    t,k=np.array(stamps).T
    k=k.astype(int)
    sig=_signals(times,pixels)
    ranked=_sync_candidates(sig,t,k)
    if not ranked:
        return
    score,coarse,rate,mode=ranked[0]
    if score<9. or not math.isfinite(score):
        return
    runner=next((z[0]for z in ranked[1:] if z[3]!=mode or
                 abs(z[1]+z[2]*t.mean()-coarse-rate*t.mean())>.240),0.)
    if score<1.29*runner:
        return
    if rate!=1:
        same=next((c for c in ranked if c[2]==1 and c[3]==mode),None)
        if same and same[0]>.945*score and abs(same[1]-coarse+(1-rate)*t.mean())<.16:
            score,coarse,rate,mode=same
    k=_LANES[mode][k]
    centers=np.rint((t*rate+coarse)*_FPS).astype(int)
    idx=np.flatnonzero((centers>32)&(centers<sig.shape[-1]-32))
    if len(idx)<75 or len(np.unique(k[idx]))<5:
        return
    offsets=np.arange(-29,30)
    series=sig[:,k[idx,None],centers[idx,None]+offsets]
    where,strength,outside=_onset(series.mean(1),offsets)
    if strength<.30:
        return
    agree=[]
    for ids in np.array_split(np.arange(len(idx)),5):
        dt,power,_=_onset(series[:,ids].mean(1),offsets,outside)
        agree.append(abs(dt-where)<4.5 and power>.18)
    if sum(agree)<3:
        return
    start=round(coarse+float(where)/_FPS,4)
    return dict(motion_s=start,rate=rate,mirror=mode,
                matches=int(len(idx)),power=round(float(strength),3),
                peak=round(float(score),3),runner=round(float(runner),3),
                motion_windows=5,agreeing_windows=int(sum(agree)),outer=bool(outside))

