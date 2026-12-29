# SPDX-License-Identifier: MIT
"""Isolated optical gates, geometric fallback and classification provenance."""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_model import call
import neural
import r16_review as opt
import sequence_review as sequence
import rim_alignment as rim
import timeline_frames as tf


def touch():
    row = dict(i=5, q=2., label="D4", kind="TOUCH", a=135, u=.75456, v=.75456,
               times=[2+k/30 for k in range(10)], sample_times=[2+k/30 for k in range(10)],
               rect=[0,0,1,1], sequence_trace={})
    ribbon = dict(i=6, q=2.04, label="4", kind="SLIDE", slide={"route":"6-4"}, u=.63, v=.82)
    job = dict(m={},area={},rows=[row,ribbon], signals={5:[]}, marks={}, pending=set(),
               final={5:neural.pending(5,"no glyph"),6:neural.pending(6,"no arrow")}, window=[0,4])
    return job, row


class Pad:
    def __init__(self, mode):
        self.mode = mode
        self.reads = 0

    def frames(self, m, area, rows, tile_fn):
        self.reads += 1
        r, = rows
        assert tile_fn == opt.touch_chip
        tiles = {}
        for k, t in enumerate(r["times"]):
            value = 0 if k<17 else k+1
            if self.mode=="one_view" and self.reads>1:
                value = 0
            if self.mode=="stale" and k==1:
                value = 20
            if self.mode=="duplicate" and k==18:
                value = 18
            if self.mode=="same_pts" and k==18:
                r["times"][k] = r["times"][k-1]
            if self.mode=="gap" and k==18:
                r["times"][k-1] -= .10
            chip = np.full((40,64,3), value, np.uint8)
            if value and self.mode!="same_crop":
                chip[8,18] = self.reads
            if self.mode=="edge":
                chip[:,14:-14] = 0
            if self.mode=="frozen_core" and value:
                chip[:,14:-14] = 22 + self.reads
            if self.mode=="one_frozen_core" and value and self.reads!=1:
                chip[:,14:-14] = 22 + self.reads
            tiles[r["i"],k] = chip
        return tiles


def fake_pair(kind, x):
    assert kind == "late" and x.shape[1:] == (3,40,64)
    p = np.where(x.max((1,2,3))>0,.995,.001)
    return np.stack((1-p,p),axis=1)


def gates():
    for mode in ("clean","one_view","duplicate","same_pts","gap","edge","stale","outside",
                 "same_crop","frozen_core","one_frozen_core",
                 "known","conflict","same_pad","rival","failed"):
        job,row=touch()
        reader=opt.Reader("ready")
        reader.pair=fake_pair
        reader.inspect("pad",job,row,Pad(mode))
        if mode=="known":
            job["final"][5]=dict(grade="GREAT")
        if mode=="outside":
            row["outside_frame"]=True
        if mode=="rival":
            row["rivals"]=[2]
        if mode=="conflict":
            row["sequence_trace"]["touch_conflict"]=True
        if mode=="same_pad":
            job["rows"].append(dict(row,i=7,q=2.05))
        if mode=="failed":
            reader.pair=lambda *_: (_ for _ in ()).throw(RuntimeError("bad net"))
            reader.inspect("pad",job,row,Pad(mode))
        reader.finish(job)
        info=job["sampling"]["r16"]
        assert info["state"]==("unavailable" if mode=="failed" else "complete")
        assert info["applied"]==int(mode=="clean"), (mode,info)
        assert job["final"][6]["grade"]=="UNCERTAIN"
        if mode=="clean":
            hit=job["final"][5]
            assert hit["source"]=="r16_late" and hit["grade"]=="MISS"
            assert hit["evidence_time"]>max(row["sample_times"])
            neural.record(job,row)
            assert job["marks"][5]["event"]["origin"]=="r16_late"
            assert not job["pending"] and "R16" in neural.decision_source(hit)
        else:
            assert job["final"][5]["grade"]==("GREAT" if mode=="known" else "UNCERTAIN")
    # Two copies of a single region cannot verify a MISS. No queries are needed.
    job,row=touch()
    sampler=Pad("clean")
    with patch.object(sequence,"_touch",return_value=row):
        reader=opt.Reader("ready")
        reader.pair=fake_pair
        reader.inspect("pad",job,row,sampler)
        assert reader.info["state"]=="ready" and not reader.results and sampler.reads==0
    # With no evidence in the first two views, the third view alone cannot win.
    job["rows"]=[row]
    sampler=Pad("stale")
    reader.inspect("pad",job,row,sampler)
    assert not reader.results and sampler.reads==2
    job,row=touch()
    optical=opt.Reader("ready")
    optical.results[6]=dict(kind="arrow",hint="星轨可见")
    optical.finish(job)
    assert job["final"][6]["grade"]=="UNCERTAIN" and job["sampling"]["r16"]["hints"]==1
    assert not job["marks"]
    pr=dict(matches_public=False,r16={"state":"ready"})
    assert opt.start(job,{},pr,30).info["state"]=="custom_base"


def controls():
    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ,NOTESCOPE_R16_MODELS="off"):
            assert opt.status()["state"]=="disabled"
        with patch.dict(os.environ,NOTESCOPE_R16_MODELS=tmp):
            assert opt.status()["state"]=="invalid"
            assert not opt.valid("late0.onnx",b"broken")
        root=Path(tmp)/"r16"
        files={k:k.encode() for k in opt.WEIGHTS}
        pins={k:opt.sha256(b).hexdigest() for k,b in files.items()}
        with patch.object(opt,"WEIGHTS",pins),patch.object(opt,"default_path",return_value=root):
            assert opt.install(files)=="installed"
            assert opt.install(files)=="present"
            (root/"late0.onnx").write_bytes(b"private")
            try:
                opt.install(files)
            except ValueError:
                pass
            else:
                raise AssertionError("must never overwrite existing custom weights")
            assert (root/"late0.onnx").read_bytes()==b"private"
    with patch.dict(os.environ,NOTESCOPE_R16_MODELS="0"):
        info,_=call("info")
        assert info["r16"]["state"]=="disabled" and info["ai_review_limit_percent"]==8
    chips=np.arange(3,dtype=np.uint8).reshape(3,1,1,1)
    assert opt.sequence(chips).reshape(3,3).tolist()==[[0,0,1],[1,0,2],[2,1,2]]
    assert opt.streak([.1,.13,.16],chips,[.99,.95,.97],0,.2,3)
    assert not opt.streak([.1,.13,.16],chips,[.99,.949,.97],0,.2,3)


def geometry():
    cv=rim.cv2
    frames=np.zeros((7,520,520),np.uint8)+35
    seed=[.08,.08,.92,.08,.08,.92,.92,.92]
    assert rim.refine_arc_plane(frames,seed) is None
    target=[.06,.09,.88,.06,.145,.94,.96,.86]
    actual=tf._project(tf._initial(target,520,520),tf._MARKS)
    for img in frames:
        for x,y in np.rint(actual).astype(int):
            cv.circle(img,(int(x),int(y)),7,220,-1)
    # A single bright frame is insufficient, even with all eight disks.
    sparse=frames.copy()
    sparse[1:]=30
    assert rim.refine_arc_plane(sparse,seed) is None
    plane=rim.refine_arc_plane(frames,seed)
    assert plane and plane["markers"]>=6 and plane["votes"]>=4, plane
    measured=tf._project(tf._initial(plane["quad"],520,520),tf._MARKS)
    assert np.max(np.linalg.norm(measured-actual,axis=1))<3.
    assert rim.refine_arc_plane(frames,target) is None


if __name__=="__main__":
    controls()
    gates()
    geometry()
    print("PASS R16 late TOUCH, spatial and temporal conflicts, advisory hints, custom weights, marker fallback")
