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


def late_words(tmp):
    import calibrate, focused, sequence_review as seq, sight, core
    from PIL import Image
    # Scores and timing arrows alone cannot set a grade.
    if seq.slide_review._cv() is not None:
        def glyph(ids):
            def predict(chips):
                assert len(chips)==6
                return (np.eye(6)[ids],)
            return predict
        a=np.zeros((140,180,3),dtype=np.uint8)
        b=a.copy()
        b[78:91,53:119]=(202,51,136)
        b[104:117,61:115]=(205,40,38)
        c=b.copy()
        c[78:89,61:67]=0
        imgs=[Image.fromarray(x) for x in (a,b,c)]
        times=[.20,.24,.28]
        read=seq._pad_evidence
        net=glyph([5,5,2,2,2,2])
        assert read(times,imgs,net)[1:3]==('GREAT','LATE')
        assert read(times,imgs,glyph([5,5,2,2,3,3])) is None
        assert read(times,imgs,glyph([2,2,2,2,2,2])) is None
        assert read(times,imgs,glyph([5,5,5,5,5,5])) is None
        assert read([.20,.24,.24],imgs,net) is None
        assert read(times,[imgs[0],imgs[1],imgs[1]],net) is None
        assert read(times,[imgs[1],imgs[1],imgs[2]],net) is None
        # Only confirm a grade that started in the 13 model frames. The
        # extra sample must not turn a late, new or repeated word into a hit.
        from types import SimpleNamespace
        source=SimpleNamespace(temporal={'glyph':net})
        r=dict(i=25,q=1.,kind='TOUCH',label='E5',scale=.23,u=.5,v=.5,
               sample_times=[1.+i/30 for i in range(-3,10)])
        job=dict(rows=[r],window=(0.,2.),m={},area=None)
        class Reader:
            def __init__(self,onset=6,freeze=False,delta=0):
                self.onset,self.freeze,self.delta=onset,freeze,delta
            def frames(self,meta,area,rows):
                ts=rows[0]['times']
                if len(ts)>7:ts[-1]+=self.delta
                return {(25,k):imgs[0 if k<self.onset else
                                     1 if k==self.onset or self.freeze else 2]
                        for k in range(len(ts))}
        def extra(reader):
            return seq._pad_word(job,r,source,reader,(-.5,.5),{},30)
        confirmed=extra(Reader())
        assert confirmed['grade']=='GREAT' and confirmed['direction']=='LATE'
        assert confirmed['track']==[13,14] and confirmed['onset']==r['sample_times'][12]
        assert 1.33<confirmed['evidence_time']<1.365 and len(r['sample_times'])==13
        assert extra(Reader(onset=7)) is None and extra(Reader(freeze=True)) is None
        assert extra(Reader(delta=-1/30)) is None and extra(Reader(delta=.1)) is None
        assert extra(Reader(onset=5))['track']==[12,13]
        job['window']=(0.,1.35)
        assert extra(Reader()) is None
        job['window']=(0.,2.)
        job['rows'].append(dict(r,i=26,q=1.39))
        assert extra(Reader()) is None
        job['rows'].pop()
        job.update(temporal_models={'bloom':True},signals={25:[]},final={25:dict(grade='UNCERTAIN')})
        def apply(grade,direction=None):
            r['sequence_trace']=dict(_bloom=np.zeros((3,1)),_pad_word=confirmed)
            with patch('motion_review.observed_touch',return_value=dict(grade=grade,direction=direction)):
                seq._apply_bloom(job,{25:(-.5,.5)},30)
        apply('GOOD')
        assert job['final'][25]['grade']=='UNCERTAIN' and len(r['sample_times'])==13
        apply('GREAT','FAST')
        assert job['final'][25]['grade']=='UNCERTAIN' and len(r['sample_times'])==13
        apply('GREAT','LATE')
        assert len(r['sample_times'])==14 and r['sample_times'][13]==confirmed['evidence_time']
        assert job['final'][25]['grade']=='GREAT' and r['sequence_trace']['pad_check']['verified']
        # A single model crop, a cue without a grade, or a repeated frame is not evidence.
        b[74:98]=0
        assert read(times,[imgs[0],Image.fromarray(b),imgs[2]],net) is None
    def sample(i,q,kind,lane,offsets,**kw):
        return dict(i=i,kind=kind,label=lane,q=q,a=0,rect=[.1,.1,.2,.2],
                    times=[q+x for x in offsets],**kw)
    slide=sample(3,3.,'SLIDE','7',pending.TAIL_OFFSETS,slide=dict(start=4,route='^7',shape='normal'))
    head=sample(2,2.7,'TAP','7',pending.OFFSETS)
    touch=sample(1,1.,'TOUCH','B2',pending.TOUCH_OFFSETS)
    job=dict(rows=[touch,head,slide],window=(0.,4.),final={i:dict(grade='UNCERTAIN') for i in (1,2,3)})
    job['final'][2]=dict(grade='GOOD',onset=2.67)
    def vote(row,frames,direction='FAST',grade='GREAT'):
        return pending.read_vote(job,row,dict(noteId=row['i'],grade=grade,frames=frames,direction=direction),
                                 (row['times'],list('abcdefgh')))
    # The banner appears only briefly. At 30 fps two distinct samples
    # must hit its fully visible section, excluding onset and occlusion.
    # A delayed TOUCH can occupy the last two frames before 330 ms.
    def inside(offsets, start, end):
        return len({round(t*30) for t in offsets if start <= t <= end})
    assert inside(pending.TAIL_OFFSETS,-.280,-.195)>=2
    assert inside(pending.TOUCH_OFFSETS,.273,.330)>=2
    assert mr.delayed_times([touch],job["window"])[1]==[round(t,5) for t in touch["times"][3:]]
    assert vote(slide,[1,2])[0]['grade']=='GREAT'
    assert vote(slide,[1,2],'LATE')[0] is None
    assert vote(slide,[1,2],grade='GOOD')[0] is None
    assert vote(touch,[6,7],'LATE')[0]['grade']=='GREAT'
    job['rows'].append(dict(touch,i=4,q=1.285))
    assert vote(touch,[6,7],'LATE')[0] is None
    job['rows'].pop()
    job.update(verified_ids={1,2},reviewed_ids={1,2},pending={1,3},marks={})
    assert focused.counts(job)['review_counts']==dict(confirmed=1,pending=1,unreviewed=1,total=3)
    task=dict(marks={},verify=True)
    def confirmed(row,**kw):
        return calibrate.validate(row,dict(grade='GREAT',fresh=True,**kw),'text')
    a=confirmed(touch,frame=6,direction='LATE')
    b=confirmed(slide,frame=1,slide_text='FAST GREAT')
    marks,remain=mr.record(task,{1:touch,3:slide},[a,b],[])
    assert not remain and marks[3]['event']['early_word'] and marks[1]['event']['direction']=='LATE'
    for r,kw in [(head,dict(frame=6)),(slide,dict(frame=1,slide_text='LATE GREAT')),
                 (touch,dict(frame=8)),(touch,dict(frame=7,fresh=False))]:
        try:calibrate.validate(r,dict(dict(fresh=True,grade='GREAT'),**kw),'text')
        except ValueError:pass
        else:raise AssertionError("accepted stale or unsupported evidence")
    video=tmp/'evidence.bin'
    video.write_bytes(b'local')
    m=dict(video=str(video))
    info=dict(notes=[dict(t=t,k=k,type=kind,len=0.,zone=z) for t,k,kind,z in
                     [(1.,2,'touch','B2'),(2.7,7,'tap',None),(3.,7,'slide',None)]],offset=0.)
    events=[]
    for item in marks.values():
        e=item['event']
        ticket=sight.bind_review(m,e,item['rect'],item['rotation'])
        events.append(dict(e,evidence_id=ticket))
    sight.filter_events(m,info,0.,4.,events)
    assert not info['discarded'] and len(info['events'])==2
    sight.filter_events(m,info,0.,4.,[dict(events[-1],grade='GOOD',observed='GOOD')])
    assert info['discarded']==1
    for event in events:sight.tickets.pop(event['evidence_id'],None)


def camera_cache(tmp):
    import timeline_frames as tf
    video=tmp/"motion-fixture.bin"
    video.write_bytes(b"original")
    quad=[.1,.1,.9,.1,.1,.9,.9,.9]
    job=dict(m=dict(video=str(video),width=500,height=500),area=[0,0,1,1],
             rows=[dict(i=i,q=2*i,quad=quad) for i in range(1,5)],window=[0.,10.],scene="handcam")
    def read():
        return tf.camera_motion(job,quad,lambda:False)
    with patch.object(tf,'movement',return_value=None) as scan, \
         patch.object(tf.Sampler,'frames',return_value={}),patch.object(mr,'stopped',return_value=False):
        pending.capture(job,job['rows'])
        pending.capture(job,job['rows'])
        assert scan.call_count==1 and read() is None and scan.call_count==1
        assert "_motion_cache" not in session_store.FIELDS
        scan.return_value={'motion':.14,'fraction':.83}
        quad[0]=.11
        assert read() is read() and scan.call_count==2
        job["window"][1]=9.
        read()
        job["area"][2]=.98
        read()
        video.write_bytes(b"replacement")
        read()
        assert scan.call_count==5
        try:tf.camera_motion(job,quad,lambda:True)
        except ValueError as exc:assert "NS_TASK_STOPPED" in str(exc)
        else:raise AssertionError("ignored cancellation on a cache hit")
        job["window"][1]=8.
        scan.side_effect=ValueError("fail")
        try:read()
        except ValueError:pass
        else:raise AssertionError
        scan.side_effect=None
        read()
        assert scan.call_count==7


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


def gate_boundary():
    for count, total, skip in [(0, 9, False), (1, 13, False), (8, 100, False),
                               (2, 25, False), (2, 24, True), (501, 6262, True), (51, 100, True)]:
        job = dict(rows=[{"i": i} for i in range(total)], pending=set(range(count)))
        pending.begin(job, True)
        meta = pending.summary(job)
        assert meta["initial"] == count and meta["limit_percent"] == 8
        assert pending.awaiting(job) == (count > 0 and not skip)
        assert (meta.get("reason") == "pending_rate_exceeded") == skip
        if skip:
            assert "8%" in meta["notice"] and not meta["enabled"]
            job["pending_review"].update(state="awaiting", enabled=True, cursor=1, pages=1)
            job["pending_review"].pop("reason")
            job["pending"].remove(0)
            job["_pending_page"] = {}
            job["mode_name"] = "test"
            assert session_store.next_action(job) == "render"
            assert not pending.awaiting(job) and "_pending_page" not in job
            assert pending.summary(job)["remaining"] == count-1
            assert pending.summary(job)["reviewed"] == 1
    info = dict(mode="test", uncertain=list(range(100)), ai_review=meta)
    out = dict(model_review=info, instruction="ok")
    pending.delivery_notice(out)
    assert len(info["uncertain"]) == 100 and len(out["model_review"]["uncertain"]) == 16
    assert out["model_review"]["uncertain_count"] == 100 and "notice" in out


def eligible_pages(tmp):
    from PIL import Image

    def fixture(count=8):
        order = [7, 2, 3, 8, 1, 4, 5, 6] + list(range(9, 101))
        rows = [dict(i=i, kind="TAP", q=float(n+1), label=str(i%8+1),
                     times=[n+1.0, n+1.04], rect=[.1,.1,.2,.2], a=0.) for n,i in enumerate(order)]
        targets = set(order[:count])
        final = {i:neural.pending(i,"test") if i in targets else dict(noteId=i,grade="PERFECT") for i in order}
        return dict(rows=rows, final=final, id="demo", model_id="fixture", pending=targets, marks={},
                    task_id="fixture", host="test", mode_name="test", window=(0.,110.), area=[0,0,1,1],
                    signals={i:[] for i in order})

    def start(j, enabled=True):
        pending.begin(j,enabled)
        return pending.result(j,dict(render_args=dict(scene="handcam")))[0]

    def reply(j, action, **fields):
        with patch.object(mr,"get",return_value=j), patch.object(mr,"stopped",return_value=False):
            return pending.handle(dict(review_id=j["id"],action=action,**fields))

    def snapshot(j):
        raw = json.loads(json.dumps(session_store.freeze(j,tmp)))
        assert "_pending_page" not in raw
        return session_store.thaw(raw,tmp,j["host"])

    def submit(j, ids, good=None):
        choices = [dict(noteId=i,grade="PERFECT",frames=[2,3]) if i==good else
                   dict(noteId=i,grade="UNCERTAIN") for i in ids]
        return reply(j,"submit",code=j["_pending_page"]["code"],decisions=choices)

    def capture(j, rows):
        times = {r["i"]:[r["q"]+.03*(k if r["i"]!=8 else 0) for k in range(8)] for r in rows}
        images = {(i,k):Image.new("RGB",(180,140),(0 if i==3 else k,50,10))
                  for i in times for k in range(8)}
        return times,images

    # Older task readers can only name three reasons. Let them add
    # their own omissions while keeping our precise evidence diagnostics.
    old=fixture()
    start(old)
    state=old["pending_review"]
    state["omitted"]={"no_eligible_pair":[2,8],"insufficient_frames":[3]}
    original=json.dumps(state)
    raw=json.loads(json.dumps(session_store.freeze(old,tmp)))
    assert json.dumps(state)==original
    backup=raw["pending_review"]
    assert backup["omitted"]=={"insufficient_frames":[3,2,8]}
    assert pending._remaining(backup)==pending._remaining(state)
    backup["omitted"]["insufficient_frames"].append(4)
    backup["ineligible_frame_pairs"].append(999)
    restored=session_store.thaw(raw,tmp,old["host"])
    expected={"no_eligible_pair":[2,8],"insufficient_frames":[3,4]}
    assert restored["pending_review"]["omitted"]==expected
    assert backup["omitted"]=={"insufficient_frames":[3,2,8,4]}
    assert pending._remaining(restored["pending_review"])==[7,1,5,6]
    assert pending.summary(snapshot(restored))["not_sent_reasons"]=={k:len(v) for k,v in expected.items()}

    # Screening must never turn 9/100 into a billable 1/100.
    with patch.object(pending,"capture",side_effect=AssertionError) as never:
        too_many=fixture(9)
        for r in too_many["rows"][:8]:r["outside_frame"]=True
        info=start(too_many)
        assert info["ai_review"]["reason"]==pending.RATE_REASON and "pending_args" not in info
        assert "omitted" not in too_many["pending_review"]
        clipped=fixture(1)
        clipped["rows"][0]["outside_frame"]=True
        info=start(clipped)
        assert info["next_action"]=="notescope_render" and "pending_args" not in info
        assert info["ai_review"]["not_sent_reasons"]=={"outside_frame":1}
        assert info["ai_review"]["reviewed"]==0 and clipped["pending"]=={7}
        assert "超过" not in info["notice"] and "未发送" in info["notice"]
        assert start(fixture(),False)["ai_review"]["state"]=="disabled"
        never.assert_not_called()

    # Only 5 of 8 have a usable pair. IDs are not in timestamp order.
    j=fixture()
    j["rows"][1]["outside_frame"]=True
    with patch.object(pending,"capture",side_effect=capture) as grabs:
        assert start(j)["ai_review"]["initial_percent"]==8
        data,image=reply(j,"show")
        assert image and [n["noteId"] for n in data["notes"]]==[7,1,4,5]
        assert [r["i"] for c in grabs.call_args_list for r in c.args[1]]==[7,3,8,1,4,5]
        assert data["ai_review"]["not_sent_reasons"]=={"outside_frame":1,"insufficient_frames":2}
        assert data["ai_review"]["reviewed"]==0 and len(j["pending"])==8
        j=snapshot(j)
        page,_=reply(j,"show")
        assert page["notes"]==data["notes"]
        page,image=submit(j,[7,1,4,5],good=1)
        assert image and [n["noteId"] for n in page["notes"]]==[6]
        assert page["ai_review"]["reviewed"]==4 and page["ai_review"]["applied"]==1
        j=snapshot(j)
        reply(j,"show")
        info,pic=submit(j,[6])
        assert not pic and info["next_action"]=="notescope_render"
        ai=info["ai_review"]
        assert (ai["initial"],ai["reviewed"],ai["not_sent"],ai["remaining"],ai["pages"])==(8,5,3,7,2)
        assert ai["unreviewed"]==3 and ai["state"]=="complete" and not j["marks"]
        assert j["pending"]=={2,3,4,5,6,7,8}
        dest=tmp/"screened"
        dest.mkdir()
        neural.save(j,dict(source_stamp="fixture"),dest)
        raw=json.loads((dest/"inference.json").read_text("utf8"))
        assert raw["ai_review"]==ai and sum("ai_review" in r for r in raw["rows"])==5
        assert {r["noteId"] for r in raw["rows"] if r.get("ai_not_sent")}=={2,3,8}
        out=dict(model_review=raw,instruction="ok")
        pending.delivery_notice(out)
        assert info["notice"].endswith(out["notice"]) and "8%" not in out["notice"]

        # With only frozen frames no PIN, AI page or implied submission may remain.
        frozen=fixture(1)
        frozen["rows"][0]["i"], frozen["rows"][2]["i"]=3,7
        frozen["pending"]={3}
        frozen["final"][7],frozen["final"][3]=dict(noteId=7,grade="PERFECT"),neural.pending(3,"test")
        start(frozen)
        out,img=reply(frozen,"show")
        assert not img and "_pending_page" not in frozen and "pending_args" not in out
        assert out["next_action"]=="notescope_render" and out["ai_review"]["reviewed"]==0
        assert out["ai_review"]["not_sent_reasons"]=={"insufficient_frames":1}

        # Resume a pre-screening checkpoint. Never erase an earlier submitted row.
        old=fixture(6)
        start(old)
        old["pending_review"].pop("omitted")
        old["pending_review"].update(cursor=4,pages=1)
        old["rows"][0]["outside_frame"]=old["rows"][4]["outside_frame"]=True
        page,_=reply(snapshot(old),"show")
        assert [n["noteId"] for n in page["notes"]]==[4]
        assert page["ai_review"]["reviewed"]==4 and page["ai_review"]["not_sent"]==1

    # A resolved neighbor still competes for the same label. A head and tail do not.
    for tail in (False,True):
        j=fixture(1)
        a,b=j["rows"][:2]
        b.update(label=a["label"], q=a["q"]+.10)
        if tail:b.update(slide=dict(shape="normal"),kind="SLIDE")
        data=start(j)
        assert ("pending_args" in data)==tail
        if not tail:assert data["ai_review"]["not_sent_reasons"]=={"same_key_overlap":1}
        else:
            j["final"][b["i"]]=dict(grade="GREAT",source="ai_pending",onset=1.02,evidence_time=1.09)
            _,why=pending.read_vote(j,a,dict(noteId=a["i"],grade="GOOD",frames=[1,2]),
                                    ([1.03,1.08],["a","b"]))
            assert why=="shared_evidence"


def compact_reply():
    import server
    payload = dict(note="测试, 片段 1:05", levels=[1,2,3], verdict=dict(state="待核",frames=None))
    image = dict(type="image",data="fixture")
    with patch.object(server,"handle",return_value=(payload,image)):
        reply=server.rpc(dict(method="tools/call",params=dict(name="notescope_pending")))
    text,picture=reply["content"]
    assert json.loads(text["text"])==payload and picture==image
    assert len(text["text"])<len(json.dumps(payload,ensure_ascii=False))


def check_pending_precision():
    """Exercise native pixels, frame admission and the exporter's duplicate margin."""
    from PIL import Image
    import sight

    def job():
        rows = [dict(i=i, q=float(i), label=str(i % 8 + 1), kind="TAP", rect=[.4,.4,.2,.2],
                     times=[float(i), i+.04], a=0.) for i in range(1,101)]
        rows[1].update(q=1.14, label=rows[0]["label"], times=[1.14, 1.17])
        final = {i:neural.pending(i, "test") if i <= 2 else dict(grade="NORMAL") for i in range(1,101)}
        return dict(rows=rows, final=final, window=(0.,101.), pending={1,2}, marks={}, mode_name="test")

    j = job()
    a, b = j["rows"][:2]
    times = [1.07,1.09,1.10,1.12,1.13,1.15,1.16,1.20]
    chips = {(1,k):Image.new("RGB", (180,140), "#202030") for k in range(8)}
    for k in range(8):
        chips[1,k].putpixel((1,48), (k,3,20))
    proof = pending._proof(times, chips, 1)
    assert pending._omit_reason(j, a, proof) == "insufficient_frames"
    item = dict(noteId=1, grade="GREAT", frames=[1,2])
    assert pending.read_vote(j, a, item, proof)[1] == "insufficient_frames"
    chips[1,1].putpixel((140,51), (1,3,22))
    proof = pending._proof(times, chips, 1)
    assert pending._omit_reason(j, a, proof) is None
    assert pending.read_vote(j, a, item, proof)[0]["onset"] == times[0]
    past = ([1.46 + k*.02 for k in range(8)], list(range(8)))
    assert pending._omit_reason(j, a, past) == "no_eligible_pair"
    early = ([.67, .72] + [.72]*6, list(range(8)))
    tail = dict(a, slide={"shape":"normal"})
    assert pending._omit_reason(j, tail, early) is None
    assert pending.read_vote(j, tail, dict(item, direction="FAST"), early)[0]["grade"] == "GREAT"
    assert pending._omit_reason(j, dict(a, slide={"shape":"other"}), early) == "no_eligible_pair"
    # A prior reviewed page can make every pair unusable, even across head/tail.
    j["final"][2] = dict(grade="GOOD", source="ai_pending", onset=1.06, evidence_time=1.14)
    assert pending._omit_reason(j, tail, proof) == "no_eligible_pair"

    # Packing cannot rescale, crop, annotate or change a single sample pixel.
    rows = [dict(a, i=i, label=str(i), q=1200+i/11) for i in (2, 23, 456, 12345)]
    rows[1].update(kind="TOUCH", label="B4")
    rows[2].update(kind="SLIDE", slide=dict(start=2, route="^1"))
    images = {(r["i"],k): Image.new("RGB", (180,140), (r["i"]%255,k*32,50)) for r in rows for k in range(8)}
    for key, im in images.items():
        im.putpixel((0,0),(20,100,20))
        im.putpixel((179,139),(12,15,33))
    meta = {r["i"]:([r["q"]+dt for dt in pending.OFFSETS], list(range(8))) for r in rows}
    for count in range(1,5):
        canvas, notes = pending._panel(rows[:count], images, meta, "675029")
        assert canvas.width * canvas.height < 1480 * (58 + 203 * count)
        assert [note["noteId"] for note in notes] == [r["i"] for r in rows[:count]]
        for n, r in enumerate(rows[:count]):
            for k in range(8):
                x = 64 + 184*(k%4)
                y = 48 + 320*n + 160*(k//4)
                assert canvas.crop((x,y,x+180,y+140)).tobytes() == images[r["i"],k].tobytes()
        text = pending._instruction(rows[:count])
        assert ("TOUCH" in text) == (count >= 2) and ("TOO LATE" in text) == (count >= 3)
        assert "UNCERTAIN" in text and "禁止按分数反推" in text

    def decide(gap, *, directions=(None,None), previous=False):
        j = job()
        evidence = {1:([1.070,1.090],["a","b"]), 2:([1.070+gap,1.100+gap],["c","d"])}
        if previous:
            j["pending"].remove(2)
            # A previous confirmed event has no explicit onset, as in older snapshots.
            j["final"][2] = dict(grade="GREAT", frame=1, score=1.)
            j["rows"][1]["times"][0] = 1.070+gap
            neural.record(j, j["rows"][1])
            saved = json.dumps(j["marks"][2])
            evidence.pop(2)
        pending.begin(j, True)
        j["_pending_page"] = dict(cursor=0, code="124680", evidence=evidence)
        votes = [dict(item, noteId=i) for i in evidence]
        for decision, direction in zip(votes, directions):
            if direction:
                decision["direction"] = direction
        result = pending.submit(j, dict(code="124680", decisions=votes))
        info = pending.summary(j)
        assert info["applied"] == info["losses"] == len(result["applied"])
        assert info["reviewed"] == len(votes)
        if previous:
            assert json.dumps(j["marks"][2]) == saved and j["final"][2]["score"] == 1.
        p = dict(notes=[dict(k=1, t=r["q"], len=0, type="tap") for r in j["rows"]],
                 offset=0., model_review=dict(mode="test"))
        with patch.object(sight, "sig", return_value="test"), patch.object(sight, "tickets", {}):
            events = []
            for mark in j["marks"].values():
                event = mark["event"]
                key = sight.bind_review({}, event, mark["rect"], 0, independent=True)
                events.append(dict(event, evidence_id=key))
            sight.filter_events({}, p, 0, 101, events)
        assert p["discarded"] == 0 and len(p["events"]) == len(j["marks"])
        return result, j

    refused, j = decide(.080)
    assert refused == dict(applied=[], retained={"shared_evidence":2})
    assert j["pending"] == {1,2} and not j["marks"]
    assert decide(.089)[0]["applied"] == [1,2]
    assert decide(.080, directions=("FAST","LATE"))[0]["applied"] == [1,2]
    assert decide(.080, directions=("FAST",None))[0]["applied"] == []
    refused, j = decide(.080, previous=True)
    assert refused["retained"] == {"shared_evidence":1} and j["pending"] == {1}
    assert decide(.089, previous=True)[0]["applied"] == [1]

    # Shifting a clip along the timeline must not move an exact decimal
    # boundary to the other side of a comparison.
    for start in (1., 2., 8., 16., 600., 1100.):
        for gap, tail, permitted in ((.005,False,False), (.005001,False,True),
                                     (.155,False,True), (.155001,False,False),
                                     (.205,True,True), (.205001,True,False)):
            data = ([start, start+gap], ["a","b"])
            assert pending._valid_pair((0.,1200.), tail, data, 0, 1) == permitted
        assert not sight.duplicate_time(start, start+.088)
        assert sight.duplicate_time(start, start+.087999)
        for gap, eligible in ((.114999,False), (.115,True), (.115001,True)):
            j = job()
            j["window"] = (0., 1200.)
            first, second = j["rows"][:2]
            first["q"], second["q"] = start, start+gap
            for r in j["rows"][2:]:
                r["label"] = "unused"
            pending.begin(j, True)
            assert pending.awaiting(j) == eligible
            evidence = ([start+.025,start+.058], ["a","b"])
            assert (pending.read_vote(j,first,item,evidence)[0] is not None) == eligible

    # Exactly 330 ms after a TOUCH can round down in absolute time.
    # Keep inclusive endpoints and still reject events 1 microsecond late.
    for q in (1.75,1.753,1.757):
        for dt in (.329999,.330,.330001):
            r=dict(i=1,q=q,kind="TOUCH",label="A1",a=0.,rect=[.1,.1,.2,.2],times=[q,q+.12])
            t=round(q+dt,6)
            local=dict(rows=[r],final={1:neural.pending(1,"test")},marks={},window=(0.,4.))
            v,why=pending.read_vote(local,r,item,([t,t+.1],["x","y"]))
            assert (v is not None)==(dt<=.33)
            e=dict(noteId=1,basis="judge",grade="GREAT",observed="GREAT",t=t,
                   feedback_time=t,evidence_time=t+.10,origin="ai_pending")
            project=dict(notes=[dict(k=1,t=q,len=0,type="touch",zone="A1")],
                         offset=0.,model_review={"mode":"test"})
            with patch.object(sight,"sig",return_value="test"), patch.object(sight,"tickets",{}):
                key=sight.bind_review({},e,r["rect"],0,independent=True)
                sight.filter_events({},project,0.,4.,[dict(e,evidence_id=key)])
                assert project["discarded"] == int(dt>.33)

    # An accepted 13-frame observation can share a middle frame with the
    # proposed reading even if the clearest frame and onset are both earlier.
    j = job()
    old, row = j["rows"][:2]
    row["q"] = 1.20
    old.update(sample_times=[k/30 for k in range(27,40)])
    j["final"][1] = dict(grade="GREAT", frame=6, score=.97, source="sequence",
                        track=[6,7,8,9,10,11], onset=32/30)
    j["pending"].remove(1)
    neural.record(j,old)
    saved = json.dumps(j["marks"])
    def read_pair(t,u,grade="GREAT"):
        return pending.read_vote(j,row,dict(item,noteId=2,grade=grade),([t,u],["a","b"]))
    assert read_pair(35/30,37/30)[1] == "shared_evidence"
    assert read_pair(37/30,39/30)[1] == "shared_evidence"
    assert read_pair(35/30,37/30,"GOOD")[1] == "shared_evidence"
    assert read_pair(39/30,40/30)[0] and read_pair(39/30,40/30,"GOOD")[0]
    row["label"] = "8"
    assert read_pair(35/30,37/30)[0]
    row["label"] = old["label"]
    assert json.dumps(j["marks"]) == saved
    # R8 and R16 only own actual proof timestamps, never the nearest
    # display index. An interior frame of a detector track still counts.
    for source, field in (("r8_g11","r8_times"),("r16_late","r16_times"),
                          ("detector","detector_times"),("delayed","detector_times")):
        vote = dict(grade="GREAT",source=source,frame=13,onset=32/30,evidence_time=32/30)
        vote[field] = [32/30,35/30,37/30]
        j["final"][1] = vote
        assert read_pair(35/30,38/30)[1] == "shared_evidence"
        assert read_pair(37/30,39/30)[1] == "shared_evidence"
        assert read_pair(39/30,40/30)[0]
    sample=dict(i=1,q=1.,times=[.98,1.04,1.16],late_times=[1.21,1.3,1.37])
    hits=[dict(grade="GREAT",score=.999-k*.001,frame=k,box=[60,50,120,90]) for k in (2,3)]
    v=neural.decide(sample,hits,30)
    assert v["frame"]==2 and v["detector_times"]==[1.04,1.16]
    v.pop("detector_times")
    assert 1.16 in pending._claimed_times(dict(sample,late_times=[]), v, None)
    late=neural.delayed_miss(sample,[dict(hits[0],grade="MISS",frame=k) for k in (4,5,6)],30)
    assert late["detector_times"]==[1.21,1.3,1.37]
    assert 1.3 in pending._claimed_times(sample,late,None)
    # Two independently sampled pairs, 95.238 ms apart. A page break and a
    # JSON round trip cannot turn an admitted hit into 'already_assigned'.
    row["q"] = 1.12
    j["final"][1] = json.loads(json.dumps(dict(grade="GREAT", source="ai_pending",
                            onset=22/21,evidence_time=23/21, ai_times=[22/21,23/21])))
    assert read_pair(24/21,25/21)[0]
    assert read_pair(23/21,25/21)[1] == "shared_evidence"
    j["final"][1].pop("ai_times")
    assert read_pair(24/21,25/21)[1] == "already_assigned"


def exercise(tmp):
    check_pending_precision()
    gate_boundary()
    compact_reply()
    eligible_pages(tmp)
    gates(tmp)
    video,chart,model=tmp/"input.mp4",tmp/"notes.csv",tmp/"test.onnx"
    sp.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=400x400:duration=6:rate=30",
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
        # At 100% pending the plugin must move straight to export, without a review page.
        with patch.object(pending, "capture", side_effect=AssertionError("no AI keyframes")) as capture:
            high,pic=call("test",**args,ai_review=True)
            assert not pic and "pending_args" not in high and high["next_action"]=="notescope_render"
            assert high["ai_review"]["reason"]=="pending_rate_exceeded" and high["low_coverage"]
            assert "6/6" in high["notice"] and "8%" in high["notice"] and "render_args" in high
            blocked("pending",review_id=high["review_id"],action="show")
            blocked("pending",review_id=high["review_id"],action="submit",code="000000",decisions=[])
            capture.assert_not_called()
        pure,_=call("test",**args,ai_review=False)
        assert pure["ai_review"]["state"]=="disabled"
        # Six unresolved out of 75 is exactly 8%. Keep testing both pages and resume.
        more=tmp/"at-limit.csv"
        more.write_text(chart.read_text("utf8")+"".join(
            f"{3.25+i*.03:.3f},{1+i%8},tap,0\n" for i in range(69)), "utf8")
        args=dict(args,chart=str(more))
        original=neural._evaluate
        def partial(job,*a,**kw):
            original(job,*a,**kw)
            for row in job["rows"][6:]:
                i=row["i"]
                job["final"][i]=dict(noteId=i,grade="CRITICAL_PERFECT",frame=1,score=1.)
        with patch.object(neural,"_evaluate",partial):
            first,_=call("test",**args)
        assert first["ai_review"]["initial_percent"]==8 and first["total"]==75
    assert len(snapshots)==3
    high_resume=session_store.thaw(snapshots[0],tmp,snapshots[0]["host"])
    assert pending.result(high_resume)[0]["next_action"]=="notescope_render"
    assert not pending.awaiting(high_resume) and not high_resume["marks"]
    for snap in snapshots:
        assert snap["pending_review"]["render"]["video"]==str(video)
        assert "_pending_page" not in snap
    # Even an interruption before the normal post-response save must be resumable.
    resumed=session_store.thaw(snapshots[2],tmp,snapshots[2]["host"])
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
    # Reject a stale page without exposing its PIN or losing the active batch.
    import server
    request=dict(method="tools/call",params=dict(name="notescope_pending",arguments=dict(send,code="stale")))
    denied=server.rpc(request)
    assert denied["isError"]
    notice=json.loads(denied["content"][0]["text"])
    assert notice["next_action"]=="notescope_pending" and "READ" in notice["message"]
    assert notice["replay_args"]==dict(review_id=key,action="show")
    assert notice["task_id"]==job["task_id"] and "checkpoint" in notice
    retried,picture=call("pending",**notice["replay_args"])
    assert picture and retried["notes"]==page["notes"] and len(job["pending"])==6
    send["code"]=job["_pending_page"]["code"]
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
        late_words(Path(t))
        camera_cache(Path(t))
        exercise(Path(t))
