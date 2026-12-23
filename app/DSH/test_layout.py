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
if __name__=='__main__':run()
