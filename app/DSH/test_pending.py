# SPDX-License-Identifier: MIT
"""Check G11 consensus and the complete, isolated pending-page protocol."""
import csv
import hashlib
import json
import os
import subprocess as sp
import tempfile
from pathlib import Path
from unittest.mock import patch

from test_model import call, blocked, review as mr
from test_modes import finish, fixture
import numpy as np
import detector
import neural
import pending_review as pending
import r8_review as g11
import session_store


def gates(tmp):
    times = 1 + np.arange(-4,14)/25
    pictures = np.arange(18, dtype="uint8").reshape(18,1,1)
    support = np.isin(np.arange(18), [5,6,7])
    def pair(g):
        one = (g, .99, support, .08)
        return one, one, g
    votes = {s:pair("GREAT") for s in g11.STAGES}
    seq = [dict(id=1, pos="3", kind="TAP", raw="UNCERTAIN", q=1., tail=False, part="", onset=None)]
    def decide():
        return g11.consensus(seq, 0, votes, times, pictures)
    assert decide()["grade"] == "GREAT"
    votes["anchors"] = pair("GOOD")
    assert decide()["reason"] == "conflicting_stages"
    votes["anchors"] = pair("GREAT")
    votes["relay"] = (None,None,"BLANK")
    assert decide()["reason"] == "latest_top_disagrees"
    votes["relay"] = pair("GREAT")
    seq.append(dict(seq[0],id=2,q=1.196))
    assert decide()["reason"] == "same_key_overlap"
    seq.pop()
    assert not g11.strict(*pair("GREAT")[:2],times,pictures*0)
    assert not g11.strict(*pair("GREAT")[:2],np.ones(18),pictures)
    assert g11.conflict({},[dict(grade="MISS",score=.99)],decide())
    flat = dict(sequence_trace=dict(flat_before_key=True))
    assert g11.conflict(flat,[],dict(grade="MISS"))
    assert not g11.conflict({},[],dict(grade="MISS"))
    assert not g11.conflict(flat,[],decide())
    assert g11.conflict(dict(sequence_trace=dict(votes=[0,0,0,.99,.01])),[],decide())
    for field, val in (("tail",True),("kind","TOUCH"),("raw","NORMAL"),("raw","GOOD")):
        assert g11.eligible([dict(seq[0],**{field:val})],0,0,3)=="outside_word_scope"
    assert g11.eligible(seq,0,.9,3)=="window_edge"
    with patch.object(g11,"default_path",return_value=tmp/"test-g11"), patch.dict(
            os.environ,{"NOTESCOPE_R8_MODELS":""}):
        assert g11.status()["state"]=="absent"
        fake={n:n.encode() for n in g11.WEIGHTS}
        with patch.object(g11,"WEIGHTS",{n:hashlib.sha256(v).hexdigest() for n,v in fake.items()}):
            assert g11.install(fake)=="installed"
            assert g11.install(fake)=="present"
            p=g11.default_path()/next(iter(fake))
            p.write_bytes(b"keep this")
            assert g11.status()["state"]=="invalid"
            try:g11.install(fake)
            except ValueError:pass
            else:raise AssertionError("overwrote existing weights")
            assert p.read_bytes()==b"keep this"
    with patch.dict(os.environ,{"NOTESCOPE_R8_MODELS":"off"}):
        assert g11.status()["state"]=="disabled"


def exercise(tmp):
    gates(tmp)
    video,chart,model=tmp/"input.mp4",tmp/"notes.csv",tmp/"test.onnx"
    sp.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=400x400:duration=4:rate=30",
            "-pix_fmt","yuv420p","-c:v","libx264","-threads","1",str(video)],check=True)
    chart.write_text(".45,1,tap,0\n.92,3,break,0\n1.35,4,tap,0\n1.83,2,touch,0,B2\n2.35,6,tap,0\n2.97,7,tap,0\n","utf8")
    fixture(model)
    os.environ["NOTESCOPE_JUDGE_MODEL"]=str(model)
    os.environ["NOTESCOPE_LIBRARY"]=str(tmp/"no.sqlite")
    mr.sight.layout=lambda m,z:dict(scene="handcam",ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
    args=dict(video=str(video),chart=str(chart),scene="handcam",offset=0.)
    snapshots = []
    create = session_store.create
    def save_first(job, *a, **kw):
        reply = create(job, *a, **kw)
        snapshots.append(session_store.document(job["host"], job["task_id"])["snapshot"])
        return reply
    with patch.object(detector.Detector,"predict",return_value=[]), patch.object(session_store,"create",save_first):
        first,_=call("test",**args)
        pure,_=call("test",**args,ai_review=False)
    assert len(snapshots)==2
    for snap in snapshots:
        assert snap["pending_review"]["render"]["video"]==str(video)
        assert "_pending_page" not in snap
    # Even an interruption before the normal post-response save must be resumable.
    resumed=session_store.thaw(snapshots[0],tmp,snapshots[0]["host"])
    assert pending.result(resumed)[0]["next_action"]=="notescope_pending"
    resumed["pending_review"]["state"]="skipped"
    assert pending.result(resumed)[0]["render_args"]["scene"]=="handcam"
    assert first["state"]=="pending_review" and "render_args" not in first
    assert pure["state"]=="done" and pure["pending_count"]==6
    blocked("pending",review_id=pure["review_id"],action="show")
    key=first["review_id"]
    job=mr.get(key)
    blocked("render",**args,output_dir=str(tmp),preview=True,review_id=key)
    page,img=call("pending",**first["pending_args"])
    assert img and img["type"]=="image" and len(page["notes"])==4, page
    secret=job["_pending_page"]["code"]
    assert secret not in json.dumps(page) and "_pending_page" not in session_store.freeze(job,tmp)
    answers=[dict(noteId=k,grade="UNCERTAIN") for k in range(1,5)]
    answers[0].update(grade="GREAT",frames=[4,5],direction="FAST")
    answers[1].update(grade="PERFECT",frames=[4,5])
    answers[2].update(grade="CRITICAL_PERFECT",frames=[4,5])
    send=dict(action="submit",review_id=key,code=secret,decisions=answers)
    for bad in [dict(code="9999999"),dict(decisions=answers[:-1]),
                dict(decisions=answers[:3]+[answers[0]]),dict(decisions=answers[:3]+[dict(noteId=6,grade="MISS",frames=[3,4])]),
                dict(decisions=[dict(answers[0],frames=[3,3])]+answers[1:]),dict(events=[])]:
        blocked("pending",**dict(send,**bad))
        assert len(job["pending"])==6 and not job["marks"]
    nxt,img=call("pending",**send)
    assert img and nxt["last_page"]["applied"]==[1,2,3],nxt
    assert nxt["ai_review"]["losses"]==2 and not any("confidence" in m["event"] for m in job["marks"].values())
    blocked("pending",**send)
    assert session_store.next_action(job)=="pending_review"
    restored=session_store.thaw(session_store.freeze(job,tmp),tmp,job["host"])
    assert "_pending_page" not in restored and pending.summary(restored)==pending.summary(job)
    assert pending.result(restored)[0]["pending_args"]["action"]=="show"
    row=next(r for r in job["rows"] if r["i"]==5)
    gray=dict(noteId=5,grade="MISS",frames=[5,6],too_late=True)
    evidence=job["_pending_page"]["evidence"][5]
    assert pending.read_vote(job,dict(row,slide={}),gray,evidence)[0]["slide_text"]=="TOO LATE"
    assert pending.read_vote(job,dict(row,slide={}),gray,(evidence[0],["x"]*8))[0] is None
    final,img=call("pending",review_id=key,action="submit",code=job["_pending_page"]["code"],
                   decisions=[dict(noteId=5,grade="MISS",frames=[5,6]),dict(noteId=6,grade="UNCERTAIN")])
    assert not img and final["method"]=="onnx_plus_ai" and final["next_action"]=="notescope_render",final
    assert final["ai_review"]["applied"]==4 and final["uncertain"]==[4,6] and final["marks"]==3
    blocked("pending",review_id=key,action="show")
    folder=finish(key,args,tmp,"test")
    report=json.loads((folder/"inference.json").read_bytes())
    assert report["visual_review"] and report["uncertain"]==[4,6]
    assert report["rows"][0]["decision"]["source"]=="ai_pending"
    assert report["rows"][0]["decision"]["direction"]=="FAST"
    assert report["rows"][3]["ai_review"]["state"]=="retained"
    with (folder/"inference.csv").open(encoding="utf-8-sig") as f:
        records=list(csv.reader(f))
    assert records[1][-1]=="AI 关键帧复核" and records[1][6]==""
    with (folder/"events.csv").open(encoding="utf-8-sig") as f:
        assert sum(row["状态"]=="AI 关键帧复核" for row in csv.DictReader(f))==3
    assert not (tmp/"no.sqlite").exists()
    print("PASS G11, frozen/duplicate frames, review ownership, 2 pages, resume, star, CSV and movie")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as t:
        exercise(Path(t))
