# SPDX-License-Identifier: MIT
"""Projection and real sampler regression, with synthetic pixels only."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import numpy as np
import cv2
from test_model import review
import core
import sight
import timeline_frames as tf
import test_prep
import rim_alignment as ra
import neural


def cabinet(hidden=(), tilt=-.18):
    # A tilted, off-axis playfield in a much larger dark housing.
    center=np.array([246.,463.])
    jac=np.array([[143.,-45.],[48.,245.]])
    matrix=np.eye(3)
    matrix[2,:2]=[tilt,.016]
    matrix[:2,2]=center
    matrix[:2,:2]=jac+np.outer(center,matrix[2,:2])
    points=ra.project(matrix,ra.DOTS)
    frames=np.full((15,960,540),30,np.uint8)
    for i,im in enumerate(frames):
        cv2.circle(im,(235+i*7,376+i*9),18,244,-1)
        for j,(x,y) in enumerate(np.rint(points).astype(int)):
            if j not in hidden and not (j==i%8 and i<9):
                cv2.ellipse(im,(x,y),(5,8),9,0,360,196,-1)
    return frames,matrix


RING=[.045,.09,.91,.79]
PRIOR=[.06,.11,.92,.08,.02,.90,.88,.87]


def layout(path,frames,physical,mode,**kw):
    meta=dict(video=str(path),width=540,height=960,duration=90.)
    candidate=dict(ring=RING,motion=.81,strength=.79,rim_quad=PRIOR,
                   rim_coverage=.95,rim_error=.009)
    bezel=dict(method='button_rings',quad=PRIOR,ratio=1.34,fit='arcs',clipped=False)
    if physical:
        candidate.update(physical=bezel,plane=PRIOR)
    info=dict(code='OK',candidates=[candidate],hand_ring=RING)
    def decode(m,t,width):
        i=round((t/m['duration']-.15)*20)
        return cv2.imencode('.png',frames[i])[1].tobytes()
    with patch.object(sight,'describe',return_value=info), \
         patch.object(sight,'marker_fit',return_value=None), \
         patch.object(sight,'frame',side_effect=decode), \
         patch.object(sight,'display_view',return_value=bezel):
        view=sight.layout(meta,dict(scene='handcam',video_mirror=mode,**kw))
    return meta,view


def exercise(path,physical,mode):
    frames,truth=cabinet(hidden=(5,) if physical else ())
    mask=core.mirror_mask(mode)
    if mask&1:frames=frames[:,:,::-1]
    if mask&2:frames=frames[:,::-1]
    meta,view=layout(path,frames,physical,mode)
    assert view['left_view']['quad']==core.mirror_quad(PRIOR,mode)
    fit=view['marker_fit']
    assert fit and fit['method']=='oblique_dots' and fit['markers']==8-int(physical),fit
    notes=[dict(k=k,t=k,type='tap',len=0.,part='') for k in range(1,9)]
    rows=review.make_rows(meta,dict(offset=0.,notes=notes),view,{})
    assert all(row['quad']==view['quad'] for row in rows)
    job=dict(rows=rows,m=meta,area=RING,scene='handcam',window=(0.,9.))
    reader=tf.Sampler(job,review)
    reader.lamps=True
    _,shape=tf._init_view(reader,True)
    canvas=np.zeros(shape,np.uint8)
    for radius in (1.,.348/tf._RADIUS,.235/tf._RADIUS):
        expected=ra.project(truth,ra.DOTS*radius)
        if mask&1:expected[:,0]=539-expected[:,0]
        if mask&2:expected[:,1]=959-expected[:,1]
        pixels=ra.project(reader.roi,expected)
        sampled=ra.project(reader.initial,tf._MARKS*radius)
        assert np.linalg.norm(pixels-sampled,axis=1).max()<2.5,(mode,pixels,sampled)
        for i,point in enumerate(np.rint(pixels).astype(int)):
            cv2.circle(canvas,tuple(point),4,(80+i*20,0,0),-1)
        desk,_=tf._desk(reader,canvas,0.)
        for i,(x,y) in enumerate(np.rint((.5+tf._MARKS*radius*tf._RADIUS)*reader.side).astype(int)):
            assert abs(desk.getpixel((x,y))[0]-(80+i*20))<5
    neural.guard_clipped(job,view)
    assert job['sampling']['marker_fit']==fit
    for row in rows:
        x,y,w,h=core.box(row['rect'])
        pt=ra.project(tf._initial(view['quad'],1,1),tf._MARKS[int(row['label'])-1: int(row['label'])]*.348/tf._RADIUS)[0]
        assert x<=pt[0]<=x+w and y<=pt[1]<=y+h
    _,manual=layout(path,frames,physical,mode,quad=PRIOR)
    assert not manual['marker_fit'] and manual['quad']==core.mirror_quad(PRIOR,mode)
    _,preset=layout(path,frames,physical,mode,centers=[.5,.5,0]*8)
    assert not preset['marker_fit']


def negatives():
    frames,matrix=cabinet()
    aligned=ra.project(matrix,np.float32([[-1,-1],[1,-1],[-1,1],[1,1]])/(2*tf._RADIUS))
    assert not ra.oblique_plane(frames,RING,(aligned/[540,960]).ravel().tolist())
    assert not ra.oblique_plane(frames,[.045,.24,.91,.52],PRIOR)
    for case in (cabinet(hidden=(1,5))[0],cabinet(tilt=0.)[0],
                 np.repeat(frames[:1],15,axis=0),np.zeros_like(frames)):
        assert not ra.oblique_plane(case,RING,PRIOR)
    frames[3:]=0
    assert not ra.oblique_plane(frames,RING,PRIOR)


if __name__=='__main__':
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as folder:
        for mode in core.MIRROR_MODES:
            for physical in (False,True):
                path=Path(folder)/(mode+str(physical)+'.mp4')
                path.touch()
                exercise(path,physical,mode)
    negatives()
    print('handcam geometry OK')
