"""Offline circularity and layout tests. No video uploads."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent/'plugins'/'notescope'))
import numpy as np
import sight

def ring(cx,r,ratio,**kwargs):
    return dict(ring=[cx-r/2,.5-r,r,2*r],roundness=ratio,strength=.8,outer=.24,
                rim_error=.009,rim_coverage=.98,motion=.6,**kwargs)

def run():
    # A small capture can be on either side of a larger camera feed.
    for x in (.2,.8):
        a,b=ring(x,.14,.985),ring(1-x,.36,.818)
        for pair in ([a,b],[b,a]):
            d=sight.classify(pair)
            assert d['capture']==a['ring'] and d['hand_ring']==b['ring']
    m=dict(width=1280,height=640)
    a,b=ring(.2,.26,.98),ring(.78,.35,.968)
    d=sight.classify([a,b])
    assert d['code']=='NS_LAYOUT_UNCLEAR' and not d.get('capture')
    old=sight.describe
    try:
        sight.describe=lambda meta:d
        for args in ({},{'capture':a['ring']},{'hand_ring':b['ring']}):
            try:sight.layout(m,dict(scene='dual',**args))
            except sight.Reject as e:assert e.code=='NS_LAYOUT_UNCLEAR'
            else:raise AssertionError('ambiguous pair assigned')
        v=sight.layout(m,dict(scene='dual',capture=a['ring'],hand_ring=b['ring']))
        assert v['ring']==b['ring'] and v['capture']==a['ring']
    finally:sight.describe=old
    # A host may round normalized coordinates when replaying a review.
    b['ring']=[.60431,.15023,.35022,.69911]
    b['roundness']=.79
    b['rim_quad']=[.598,.14,.94,.165,.612,.83,.96,.86]
    try:
        sight.describe=lambda meta:sight.classify([a,b])
        near=lambda box:[round(t,3) for t in box]
        h=sight.layout(m,dict(scene='handcam',hand_ring=near(b['ring'])))
        assert h['quad']==b['rim_quad'] and h['ring']==b['ring']
        manual=[.59,.145,.37,.71]
        assert sight.layout(m,dict(scene='handcam',hand_ring=manual))['ring']==manual
        try:sight.layout(m,dict(scene='dual',hand_ring=near(a['ring']),capture=near(b['ring'])))
        except sight.Reject:pass
        else:raise AssertionError('rounded reversal accepted')
    finally:sight.describe=old
    a.pop('roundness')
    assert sight.classify([a,b])['code']=='NS_LAYOUT_UNCLEAR'
    assert sight.classify([b])['layout']=='handcam'
    assert sight.classify([])['code']=='NS_NOT_MAIMAI'
    y,x=np.mgrid[-120:120,-200:200]
    for angle,rad in [(0.,78.),(.42,62.),(-.35,67.)]:
        c,s=math.cos(angle),math.sin(angle)
        r=np.hypot((x*c-y*s)/78,(x*s+y*c)/rad)
        dy,dx=np.gradient(210*np.exp(-((r-1)*45)**2))
        fit=sight.rim_shape(dx,dy,200,120,78,rad,dict(width=1600,height=960))
        assert fit and abs(fit['roundness']-rad/78)<.03,fit
    assert sight.rim_shape(dx*0,dy*0,200,120,78,78,m) is None
    print('PASS: ellipse, rotated rim, left/right, small capture, ambiguity, explicit regions')


def physical_keys(line=False,cover=False,outer=True,inner=True,tilt=.08,n=0,dx=0,dy=0):
    """A warped plastic annulus; no sprites, fonts, source videos or weights."""
    import cv2,button_rim as br
    side=400
    H=np.float64([[104,2,side/2+dx],[2,93,side/2+dy],[0,0,1]])@np.float64([[1,0,0],[0,1,0],[tilt,-.48*tilt,1]])
    y,x=np.mgrid[:side,:side]
    world=br.project(np.linalg.inv(H),np.stack((x,y),axis=-1))
    r=np.linalg.norm(world,axis=2)
    phi=np.arctan2(world[...,0],-world[...,1])
    image=np.where(r<1.,42.+21*np.sin(phi*7+n+4*r),139.+10*np.sin(4*phi+n))
    if not inner:image[:]=144
    if outer:image[r>1.325]=216
    if inner and outer:image[(r>1)&(r<1.325)&(np.cos(phi*8)>.997)]=66
    if line:
        image[abs(r-.90)<.012]=250
        for dot in .90*br.RAYS[10::20]:
            image[np.linalg.norm(world-dot,axis=-1)<.028]=250
    if cover:image[(world[...,1]>.4)&(world[...,0]>0)]=94
    image+=np.random.default_rng(n).normal(0,3,image.shape)
    return cv2.GaussianBlur(np.uint8(np.clip(image,0,255)),(3,3),.55),H


def check_button_rings():
    from unittest.mock import patch
    try:import cv2,button_rim as br
    except ImportError:return
    cv2.setNumThreads(1)
    centers=[]
    for line in (False,True):
        pairs=[physical_keys(line=line,cover=True,n=n,tilt=.105) for n in range(5)]
        samples=np.stack([im for im,_ in pairs])
        with patch.object(sight,'frames',return_value=samples.astype('f')):
            candidates=sight.locate(dict(width=400,height=400))
        ring=candidates[0]['ring']
        result=br.detect(samples,ring)
        assert result and abs(result['ratio']-1.325)<.026,result
        assert result['method']=='button_rings' and result['votes']>=3
        H=cv2.getPerspectiveTransform(br.CORNERS*br.MARGIN,np.float32(result['quad']).reshape(4,2)*400)
        delta=np.linalg.inv(pairs[0][1])@H
        for radius in [1.,1.325]:
            error=abs(np.linalg.norm(br.project(delta,br.RAYS*radius),axis=1)-radius)
            assert error.max()<.018,error.max()
        centers.append(H[:2,2])
        moving,target=physical_keys(line=not line,cover=True,tilt=.105,dx=3,dy=-2)
        motion=br.follow(moving,H,result['ratio'],np.zeros(3))
        assert motion is not None and np.linalg.norm((H@br.placement(motion))[:2,2]/(H@br.placement(motion))[2,2]-target[:2,2])<1.5
        assert br.follow(np.zeros_like(moving),H,result['ratio'],motion) is None
    assert np.linalg.norm(centers[0]-centers[1])<1.
    for edge in ('inner','outer'):
        images=[physical_keys(line=True,n=n,**{edge:False})[0] for n in range(3)]
        assert not br.detect(images,[.20,.23,.60,.54]),edge
    # A manual crop and a separate digital feed must not be reframed. A strong
    # judgement marker fit is allowed for model sampling, never for the display.
    q=[.08,.11,.89,.10,.12,.94,.91,.92]
    c=dict(ring=ring,roundness=.88,strength=.66,motion=.5,outer=.15)
    with patch.object(sight,'describe',return_value=sight.classify([c])),\
         patch.object(sight,'marker_fit',return_value=dict(quad=q,markers=8)),\
         patch.object(sight,'button_fit',return_value=result) as physical:
        auto=sight.layout(dict(width=400,height=400),dict(scene='handcam'))
        assert auto['quad']==q and auto['left_view']==result and result['quad']!=q
        assert sight.display_view({},'dual',ring,None,True) is None
        assert sight.display_view({},'handcam',ring,q,True)==dict(method='manual_quad',quad=q)
        assert sight.display_view({},'handcam',ring,None,False)['method']=='manual_region'
        physical.assert_called_once()
        physical.return_value=None
        fallback=sight.layout(dict(width=400,height=400),dict(scene='handcam'))
        assert fallback['left_view']['method']=='fixed_region' and fallback['left_view']['quad']!=q
    # Portrait recovery uses fresh source frames and caches just the fit.
    from io import BytesIO
    from PIL import Image
    sample=BytesIO()
    Image.fromarray(samples[0]).save(sample,'PNG')
    with patch.object(sight,'sig',return_value='portrait-fixture'),\
         patch.object(sight,'frames',return_value=np.zeros((7,150,150),np.float32)),\
         patch.object(sight,'frame',return_value=sample.getvalue()) as read_frame:
        meta=dict(video='fixture',duration=10.,width=400,height=400)
        found=sight.button_fit(meta,ring)
        assert found and found['method']=='button_rings'
        assert sight.button_fit(meta,ring)==found and read_frame.call_count==7
        assert read_frame.call_args.kwargs['width']==400
    print('PASS physical rings, line off/on, tilt, occlusion, motion, missing boundaries and user framing')


if __name__=='__main__':
    run()
    check_button_rings()
