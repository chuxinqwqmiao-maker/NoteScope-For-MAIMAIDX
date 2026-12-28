"""Offline circularity and layout tests. No video uploads."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent.parent.parent/'engine'))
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




def steep_camera(*,side=1,markers=8,inner=True,outer=True,activity=True,keys=True,glare=False,off_grid=False):
    """Two planes, partial outer arcs, perspective and isolated dots without a timing line."""
    import cv2,button_rim as br,rim_alignment as ra
    w,h=432,768
    roll=math.radians(-15*side)
    c,s=math.cos(roll),math.sin(roll)
    K=np.float64([[1,0,w*(.5+.152*side)],[0,1,h*.52],[0,0,1.]])
    P=K@np.float64([[128*c,-128*s,0],[221*s,221*c,0],[.247*side,.05,1.]])
    B=P@np.float64([[1.14,0,.084*side],[0,1.14,.03],[0,0,1]])
    y,x=np.mgrid[:h,:w]
    grid=np.stack((x,y),axis=-1)
    surface=br.project(np.linalg.inv(B),grid)
    radial=np.linalg.norm(surface,axis=2)
    phi=np.arctan2(surface[...,0],-surface[...,1])
    disks=np.zeros((h,w),np.uint8)
    for j,point in enumerate(ra.DOTS[:markers]):
        center=point*(.92 if off_grid and j%2 else 1.)
        shape=br.project(P,center+.029*br.RAYS)
        cv2.fillConvexPoly(disks,np.rint(shape).astype('int32'),1)
    seq=[]
    for n in range(7):
        screen=38.+20*np.sin(phi*5.0+(n if activity else 0)+radial*3.)
        buttons=124.+15*np.sin(4*phi+(n if keys else 0))
        image=np.where((radial<1.)&inner,screen,buttons)
        if outer:image[radial>1.34]=220.
        image[disks==1]=225.
        if glare and n in (0,3):image[(x>w*.48)&(y<h*.35)]=195.
        image+=np.random.default_rng(24+n).normal(0,2.,image.shape)
        seq.append(cv2.GaussianBlur(np.uint8(image),(3,3),.58))
    roi=br._bounds(B,[w,h])[0]
    return np.stack(seq),P,B,roi.tolist()


def check_steep_camera():
    import button_rim as br, tempfile
    from unittest.mock import patch
    for opts in ({},{'side':-1,'glare':True},{'markers':7}):
        seq,P,B,hint=steep_camera(**opts)
        found=br.recover(seq,hint)
        assert len(found)==1,(opts,found)
        result=found[0]
        physical=result['physical']
        assert physical['fit']=='guided_arcs' and physical['calibration']=='fixed_dots'
        assert physical['markers']==opts.get('markers',8)
        assert physical['votes']>=4 and .28<=physical['outer_visible']<.80
        for name,plane,scale in [('screen',P,1.095),('plastic',B,br.MARGIN)]:
            quad=result['plane'] if name=='screen' else physical['quad']
            measured=np.array(quad).reshape(-1,2)*[432,768]
            back=br.project(np.linalg.inv(plane),measured)
            delta=np.linalg.norm(back-br.CORNERS*scale,axis=1)
            assert delta.max()<.025,(name,delta)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'oblique.avi'
        path.touch()
        meta=dict(video=str(path),duration=10.,width=432,height=768)
        with patch.object(sight,'frames',return_value=seq.astype('f')),\
             patch.object(sight,'describe',return_value=dict(code='NS_RING_REVIEW',message='needs box')),\
             patch.object(sight,'marker_fit',side_effect=AssertionError('must use calibrated screen plane')),\
             patch.dict(sight._guided_fits,{},clear=True):
            c=sight.confirm_ring(meta,hint)
            args=dict(scene='handcam',hand_ring=c['ring'])
            view=sight.layout(meta,args)
            assert view['quad']==c['plane'] and view['quad']!=view['left_view']['quad']
            assert view['marker_fit']['markers']==7 and view['marker_fit']['method']=='fixed_dots'
            sight._guided_fits.clear()
            assert sight.layout(meta,args)==view
    for opts in ({'markers':6},{'inner':False},{'outer':False},{'activity':False},
                 {'keys':False},{'off_grid':True}):
        seq,_,_,hint=steep_camera(**opts)
        assert not br.recover(seq,hint),opts
    print('PASS steep perspective, parallax, fixed markers, glare, restart and invalid cabinets')



def check_arc_recovery():
    """Physical geometry only. The ground truth is the known camera matrix."""
    from unittest.mock import patch
    import tempfile
    try:import cv2,button_rim as br
    except ImportError:return
    cv2.setNumThreads(1)

    check_steep_camera()

    def sequence(**opts):
        pairs=[physical_keys(n=i,tilt=.05,**opts) for i in range(7)]
        return np.stack([im for im,_ in pairs]),pairs[0][1]

    for dx,dy,cover in [(0,-125,True),(-125,0,True),(0,143,False),(147,0,False)]:
        images,truth=sequence(dx=dx,dy=dy,cover=cover)
        found=br.recover(images)
        assert len(found)==1,(dx,dy,found)
        c=found[0]
        view=c['physical']
        assert view['clipped'] and view['votes']>=4 and view['fit']=='arcs'
        assert max(c['ring'][0]+c['ring'][2],c['ring'][1]+c['ring'][3])<=1.00001
        assert np.linalg.norm(np.array(view['center'])*400-truth[:2,2])<2.
        # A visible-only rectangle stretched to a square would fail at the missing arc.
        restored=cv2.getPerspectiveTransform(br.CORNERS,np.float32(c['plane']).reshape(4,2)*400)
        for r in (1.,1.325):
            points=br.project(np.linalg.inv(truth)@restored,br.RAYS*r)
            assert abs(np.linalg.norm(points,axis=1)-r).max()<.045
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'geometry.avi'
        path.touch()
        meta=dict(video=str(path),duration=8.,width=400,height=400)
        # No surviving first-pass candidates, no timing markers, no user crop.
        with patch.object(sight,'frames',return_value=images.astype('f')),\
             patch.object(sight,'locate',return_value=[]),\
             patch.object(sight,'moving_layout',return_value=None),\
             patch.object(sight,'marker_fit',return_value=None):
            info=sight.describe(meta)
            assert info['code']=='OK' and info['ring_fit']['fit']=='arcs'
            v=sight.layout(meta,dict(scene='handcam'))
            assert v['quad']!=v['left_view']['quad'] and max(v['quad'])>1.
            assert v['left_view']['clipped'] and v['left_view']['method']=='button_rings'
            assert not v.get('marker_fit')
            q=[.1,.2,.9,.2,.1,.8,.9,.8]
            manual=sight.layout(meta,dict(scene='handcam',quad=q))
            assert manual['left_view']==dict(method='manual_quad',quad=q)
            other=path.with_name('still.avi')
            other.touch()
            with patch.object(sight,'frames',return_value=np.repeat(images[:1],7,0)):
                still=sight.describe(dict(meta,video=str(other)))
                assert still['code']=='NS_NOT_MAIMAI'
    hint=[.59,.27,.41,.47]
    # Stationary plastic, alternating stills, grain, missing boundaries, and
    # extreme extrapolation must not become a cabinet just because AI drew a box.
    for negative in (np.repeat(images[:1],7,0),np.repeat(images[:2],3,0),
                     np.random.default_rng(42).integers(0,255,images.shape).astype('uint8'),
                     sequence(dx=147,outer=False,line=True)[0],
                     sequence(dx=147,inner=False)[0],sequence(dx=185)[0]):
        assert not br.recover(negative)
        assert not br.recover(negative,hint)
    # A weak, clipped candidate without a plane must not turn into a stretched crop.
    with patch.object(sight,'frames',return_value=images),patch.object(sight,'_arc_fits',return_value=[]),\
         patch.object(sight,'marker_fit',return_value=None) as plane:
        weak=dict(motion=.68,outer=.42,strength=.52,ring=[.47,.03,.53,.47])
        prior=sight.classify([weak])
        assert prior['code']=='NS_HANDCAM_UNCLEAR'
        assert sight._arc_screening(meta,prior)['code']=='NS_RING_REVIEW'
        plane.return_value={'markers':8}
        assert sight._arc_screening(meta,prior) is None
        plane.return_value=None
        prior=sight.classify([dict(weak,ring=[.26,.23,.53,.47])])
        assert sight._arc_screening(meta,prior) is None
    # A narrow foreground obstruction can leave an inscribed ellipse just
    # inside the frame. Its visible box overlaps the correct partial circle.
    blocked,truth=sequence(dx=147)
    for column in range(5):
        blocked[:,:,column::42]=222
    weak=dict(motion=.80,outer=.34,strength=.33,ring=[.575,.262,.401,.491],
              rim_error=.026,rim_coverage=.65)
    for box in ([.57,.25,.43,.50],weak['ring']):
        fit,=br.recover(blocked,box)
        assert fit['physical']['clipped']
        assert np.linalg.norm(np.array(fit['physical']['center'])*400-truth[:2,2])<1.
    with patch.object(sight,'frames',return_value=blocked.astype('f')),\
         patch.object(sight,'marker_fit',return_value=None) as marker,\
         patch.object(sight,'sig',return_value='partial-legacy'),\
         patch.object(sight,'locate',return_value=[weak]),\
         patch.object(br,'_oblique',side_effect=AssertionError('requires a guided box')):
        capture=dict(video='synthetic',duration=7.,width=400,height=400)
        view=sight.layout(capture,dict(scene='handcam'))
        assert view['left_view']['fit']=='arcs' and view['left_view']['clipped']
        assert max(view['quad'])>1.
        assert np.linalg.norm(np.array(view['left_view']['center'])*400-truth[:2,2])<1.
        # Never replace an independently calibrated screen or choose a view
        # between two moving candidates.
        marker.return_value={'markers':8}
        prior=sight._physical_handcam(capture,sight.classify([weak]))
        assert prior['hand_ring']==weak['ring'] and 'ring_fit' not in prior
        assert sight._physical_handcam(capture,sight.classify([weak,weak])) is None
    # Multiple independent views must not be selected by score or size alone.
    whole=sequence()[0]
    both=np.concatenate([whole,whole],axis=2)
    fits=br.recover(both)
    assert len(fits)==2, fits
    with patch.object(sight,'frames',return_value=both),patch.object(sight,'_arc_fits',return_value=fits):
        assert sight._arc_screening(dict(video='multi'),sight.classify([]))['code']=='NS_RING_REVIEW'
    assert not br.recover(both,[0,0,1,1])
    print('PASS partial arcs, camera projection, occlusion, no timing line, negative scenes and ambiguity')


def check_full_bezel_sampling():
    """A clean, unflipped screen and a raised bezel occupy different planes."""
    from unittest.mock import patch
    try:import cv2,button_rim as br,timeline_frames as tf
    except ImportError:return
    ring=[.08,.08,.84,.84]
    target=[.06,.09,.88,.06,.145,.94,.96,.86]
    rect=[.08,.08,.92,.08,.08,.92,.92,.92]
    screen=tf._initial(target,520,520)
    expected=tf._project(screen,tf._MARKS)
    frames=np.full((7,520,520),35,np.uint8)
    for x,y in np.rint(expected).astype(int):
        for gray in frames:cv2.circle(gray,(int(x),int(y)),7,220,-1)
    meta=dict(video='synthetic',duration=35.,width=520,height=520)
    info=dict(code='OK',hand_ring=ring,candidates=[dict(ring=ring,motion=.64,strength=.8)])
    for case,seed in [('offset',rect),('aligned',target),('flash',rect),('blank',rect)]:
        # Mock only the measured annulus. Fit the actual screen markers from pixels.
        matrix=cv2.getPerspectiveTransform(br.CORNERS,np.float32(seed).reshape(4,2))
        padded=br.project(matrix,br.CORNERS*br.MARGIN).reshape(-1).tolist()
        bezel=dict(method='button_rings',quad=padded,ratio=1.36,inner=.9,outer=.6,votes=7,residual=.004)
        images=frames.copy()
        if case=='flash':images[1:]=35
        if case=='blank':images[:]=35
        with patch.object(sight,'sig',return_value='full-rings-'+case), \
             patch.object(sight,'describe',return_value=info), \
             patch.object(sight,'frames',return_value=images) as read, \
             patch.object(sight,'marker_fit',return_value=None), \
             patch.object(br,'detect',return_value=bezel):
            view=sight.layout(meta,dict(scene='handcam'))
            assert view['left_view']==bezel
            if case in ('blank','flash'):
                assert view['quad'] is None and view['marker_fit'] is None
                continue
            assert view['quad'] and view['quad']!=padded,case
            assert view['marker_fit']['markers']>=6 and view['marker_fit']['votes']>=4
            measured=tf._initial(view['quad'],520,520)
            # Check the inner sample centers separately from the marker circle.
            points=tf._MARKS*(.348/tf._RADIUS)
            old=tf._project(tf._initial(rect,520,520),points)
            actual=tf._project(screen,points)
            errors=np.linalg.norm(tf._project(measured,points)-actual,axis=1)
            assert errors.max()<3 and np.max(np.linalg.norm(old[4:7]-actual[4:7],axis=1))>12,errors
            print('marker alignment',case,'before',np.linalg.norm(old-actual,axis=1).round(2),'after',errors.round(2))
            assert sight.layout(meta,dict(scene='handcam',mirror='left-right'))==view
            assert sight.layout(meta,dict(scene='handcam',quad=rect))['quad']==rect
            assert sight.layout(meta,dict(scene='handcam',centers=[.5,.5,0]*8))['quad'] is None
            assert sight.layout(meta,dict(scene='handcam',hand_ring=ring))['quad'] is None
            assert read.call_count==1

    # End-to-end optical fit in a portrait crop. Only the initial coarse
    # region and source frames are supplied; both ring edges are detected.
    for tilt in (.105,-.105):
        images=[]
        for n in range(7):
            img,H=physical_keys(n=n,tilt=tilt)
            camera=np.float64([[1.8,0,0],[0,1.8,280],[0,0,1]])@H
            surface=camera@np.float64([[.9,0,.032],[0,.9,-.018],[0,0,1]])
            img=cv2.copyMakeBorder(cv2.resize(img,(720,720)),280,280,0,0,cv2.BORDER_CONSTANT,value=22)
            for x,y in np.rint(br.project(surface,tf._MARKS)).astype(int):
                cv2.circle(img,(int(x),int(y)),6,240,-1)
            images.append(img)
        ring=[.215,.37,.57,.26]
        info=dict(code='OK',hand_ring=ring,candidates=[dict(ring=ring,motion=.64,strength=.8)])
        with patch.object(sight,'sig',return_value='portrait-rings-'+str(tilt)), \
             patch.object(sight,'describe',return_value=info), \
             patch.object(sight,'frames',return_value=np.stack(images)), \
             patch.object(sight,'marker_fit',return_value=None):
            view=sight.layout(dict(meta,width=720,height=1280),dict(scene='handcam'))
        assert view['left_view']['method']=='button_rings'
        assert view['quad'] and view['marker_fit']['markers']>=6
        points=tf._MARKS*(.348/tf._RADIUS)
        actual=br.project(surface,points)
        measured=tf._project(tf._initial(view['quad'],720,1280),points)
        errors=np.linalg.norm(measured-actual,axis=1)
        assert errors.max()<3,errors
        print('marker alignment portrait',tilt,'after',errors.round(2))

def check_display_geometry():
    """Exercise the render-only repair without changing stored judgement geometry."""
    from unittest.mock import patch
    try:
        import cv2, button_rim as br, closeup
    except ImportError:
        return
    cv2.setNumThreads(1)
    bias = np.float64([[.91, .02, .09], [0, 1.03, -.06], [0, 0, 1.]])
    for tilt in (0., -.18, .16, .08):
        pairs = [physical_keys(n=i, tilt=tilt, cover=tilt==.08) for i in range(3)]
        samples = [im for im, _ in pairs]
        truth = pairs[0][1]
        assert br.display_fit(samples, truth, 1.325) is None
        for sx, sy in ((1,1), (-1,1), (1,-1), (-1,-1)):
            flip = np.diag([sx, sy, 1.])
            prior = truth @ bias @ flip
            fit, details = br.display_fit(samples, prior, 1.325)
            assert abs(details['ratio'] - 1.325) < .015
            mapped = br.project(np.linalg.inv(fit) @ truth, br.RAYS)
            assert np.max(abs(np.linalg.norm(mapped, axis=1)-1.)) < .01
            assert np.min(np.sum(mapped * (br.RAYS * [sx,sy]), axis=1)) > .99
        if tilt == .16:
            # Without a projective prior use the offset of the two ellipses.
            rect = br._bounds(truth, [400,400])[0] * 400
            seed = np.diag([*rect[2:]/2, 1.])
            seed[:2,2] = rect[:2] + rect[2:]/2
            fit, _ = br.display_fit(samples, seed, None)
            for r in (1., 1.325):
                arc = br.project(np.linalg.inv(fit) @ truth, r*br.RAYS)
                assert np.max(abs(np.linalg.norm(arc, axis=1)-r)) < .01

    for opts in (dict(inner=False), dict(outer=False), dict(dx=147)):
        pairs = [physical_keys(n=i, line=True, **opts) for i in range(3)]
        assert br.display_fit([im for im,_ in pairs], pairs[0][1] @ bias, 1.325) is None
    dark = [np.zeros((400,400),np.uint8)]*3
    assert br.display_fit(dark, truth, None, retry=lambda:dark+[dark[0]]) is None
    clear = [physical_keys(n=i)[0] for i in range(4)]
    retry, _ = br.display_fit(dark, truth@bias, 1.325, retry=lambda:clear)
    arc = br.project(np.linalg.inv(retry)@truth, br.RAYS)
    assert np.max(abs(np.linalg.norm(arc,axis=1)-1)) < .01

    # The fitted rim may be rotated even when there is no second contour.
    region = [.2,.2,.6,.6]
    ellipse = [.19,.18,.77,.22,.23,.78,.81,.82]
    markers = [.22,.22,.78,.22,.22,.78,.78,.78]
    c = dict(ring=region, motion=.5, strength=.7, outer=.2, rim_quad=ellipse,
             rim_error=.01, rim_coverage=.9)
    meta = dict(width=400, height=400, duration=1.)
    with patch.object(sight,'describe',return_value=sight.classify([c])), \
         patch.object(sight,'marker_fit',return_value=dict(quad=markers,markers=8)), \
         patch.object(sight,'button_fit',return_value=None):
        layout = sight.layout(meta, dict(scene='handcam'))
        assert layout['quad']==markers and layout['ring']==region
        assert layout['left_view']==dict(method='fixed_region',quad=ellipse)
        c['rim_coverage'] = .5
        assert sight.layout(meta, dict(scene='handcam'))['left_view']['quad']!=ellipse

    def source(meta, start, count, fps, window, guard):
        for i in range(count):
            yield i/fps, np.full((window[3],window[2],3), 160, np.uint8)
    task = dict(meta=meta, start=0, seconds=.3, preview=True)
    with patch.object(closeup, 'frames', source), patch.object(closeup, '_check_display') as check:
        for plan in [dict(method='manual_quad'), dict(method='manual_region'),
                     dict(method='button_rings',fit='guided_arcs',ratio=1.325),
                     dict(method='button_rings',clipped=True,ratio=1.325)]:
            q = [-.1,0,.9,0,-.1,1,.9,1]
            tiles = list(closeup.stream(task,q,30,{},lambda:None,plan,as_array=True))
            assert len(tiles)==1
            if plan.get('clipped'):
                assert not tiles[0][:,:60].any()
        check.assert_not_called()


def check_closeup_motion():
    """Track the same screws across changing lights, a real step and an occlusion."""
    from unittest.mock import patch
    try:
        import cv2, closeup, button_rim as br
    except ImportError:
        return
    side = 400
    camera = np.float64([[108,3,198],[3,122,204],[0,0,1]]) @ np.float64(
        [[1,0,0],[0,1,0],[.065,-.025,1]])
    y,x = np.mgrid[:side,:side]
    poses = [0]*6 + [11]*10 + [0]*6
    def source():
        for i, dx in enumerate(poses):
            p = br.project(np.linalg.inv(camera), np.stack((x-dx,y),axis=-1))
            r = np.linalg.norm(p,axis=2)
            theta = np.arctan2(*p.transpose(2,0,1))
            gray = np.where(r<1., 65+20*np.sin(7*theta+i), np.where(r<1.33,138,202))
            lit = (np.cos(2*theta+i)>0)
            gray[lit & ((abs(r-1.)<.024) | (abs(r-1.33)<.024))] = 235
            for pos in br.RAYS[10::20]*1.16:
                gray[np.linalg.norm(p-pos,axis=2)<.031] = 28
            if 9<=i<13:
                gray[:] = 144
            yield i/30, cv2.cvtColor(np.uint8(gray), cv2.COLOR_GRAY2RGB)
    stats = dict(frames=0, locked=0, moving=False, method='button_rings')
    initial = camera @ np.diag([2*closeup.view._RADIUS*br.MARGIN]*2+[1.])
    with patch.object(closeup,'warp',side_effect=lambda rgb,matrix,**kw:matrix):
        results = list(closeup.stabilise(source(), initial, 1.33, 30, stats))
    assert len(results)==stats['frames']==len(poses) and stats['moving']
    for dx, fitted in zip(poses, results):
        step = fitted @ np.linalg.inv(initial)
        assert np.linalg.norm(step[:2,2]-[dx,0])<.45, step
        assert np.max(abs(step[:2,:2]-np.eye(2))) < .002


if __name__=='__main__':
    run()
    check_display_geometry()
    check_closeup_motion()
    check_button_rings()
    check_arc_recovery()
    check_full_bezel_sampling()
