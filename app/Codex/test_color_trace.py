# SPDX-License-Identifier: MIT
"""R16 panel witnesses, early exits and local-only stage diagnostics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import test_optical_evidence as fixture
import neural
import r16_review as r16
import session_store


HEADS = ("veto0", "veto1", "hue0", "hue1")


def fake_reader(reader):
    reader.nets = {"veto": HEADS[:2], "hue": HEADS[2:]}


def signal(text, ids, confidence=.99):
    p = np.zeros((len(ids),4), dtype=np.float64)
    for i, k in enumerate(ids):
        p[i, "-PG".index(text[int(k)])] = confidence
    return p


def run_panel(times, votes, ids=None, confidence=.99, broken=None):
    row = dict(i=1, q=0., label="3", kind="TAP", times=times)
    j = fixture.job([row], "fast_late")
    reader = j.pop("_r16")
    fake_reader(reader)
    tiles = {(1,k):np.full((23,64,3), k if ids is None else ids[k], np.uint8)
             for k in range(len(times))}
    calls = {}
    def forward(net, kind, x):
        calls[net] = x[:,0,0,0].tolist()
        if net == broken:
            raise RuntimeError("do not leak exception details")
        return signal(votes.get(net, "P"*len(times)), calls[net], confidence)
    with patch.object(r16, "forward", forward):
        reader.inspect("panel",row,tiles)
    assert reader._panel_gate is None
    reader.finish(j)
    assert j["final"][1]["grade"] == "UNCERTAIN"
    return row["r16_panel"], calls, row.get("r16_review")


def check_windows():
    for times, ids, reason in (
        ([0,.03],None,"too_short"),
        ([-.108,-.07,-.04],None,"outside_window"),
        ([.31,.35,.386],None,"outside_window"),
        ([0,.03,.03],None,"frame_gap"),
        ([0,np.nextafter(.013,0),.03],None,"frame_gap"),
        ([0,np.nextafter(.057,1),.09],None,"frame_gap"),
        ([0,.03,.06],[0,1,0],"repeated_frame"),
        ([0,.03,.06],[1,1,1],"repeated_frame"),
    ):
        trace, calls, proof = run_panel(times, {}, ids)
        assert trace["input"] == reason and not calls and not proof
        assert trace["hue"] == trace["veto"] == "not_run"
    for times in ([-.107,-.07,-.04],[.31,.35,.385],[0,.013,.026],[0,.057,.114]):
        trace, calls, proof = run_panel(times, {}, confidence=.95)
        assert list(calls) == list(HEADS) and proof["kind"] == "pink"
        assert trace["suggest"] == "no_context" and trace["pink"] == "proof"
    trace, calls, proof = run_panel([0,.03,.06,.09], {}, ids=[0,1,0,2])
    assert trace["pink"] == "streak/reset" and len(calls) == 4 and not proof
    # A gap before the valid tail cannot remove the last three samples.
    trace, calls, proof = run_panel([0.,0.,.03,.06], {})
    assert proof["times"] == [0.,.03,.06] and calls["hue1"] == [0,1,2,3]


def check_network_order():
    times = [(k-3)/30 for k in range(13)]
    for step, head in enumerate(HEADS):
        trace, calls, proof = run_panel(times, {head:"-"*13})
        assert not proof and list(calls)==list(HEADS[:step+1])
        assert trace["pink"] == ("veto0","veto_pair","hue0","hue_pair")[step]+"/no_triplet"
        assert trace["hue"] == ("not_run","not_run","first_only","paired")[step]
        assert all(name not in trace for name in HEADS[step+1:])
    trace, calls, proof = run_panel(times, {}, confidence=np.nextafter(.95,0))
    assert not proof and list(calls)==["veto0"] and trace["veto0"]=="-"*13
    trace, calls, proof = run_panel(times, {"veto0":"---PPP-------"})
    assert calls["hue0"]==calls["hue1"]==[3,4,5] and proof["kind"]=="pink"
    assert trace["hue0"]=="...PPP......." and trace["hue1"]==trace["hue0"]
    for head in HEADS:
        trace, calls, proof = run_panel(times, {}, broken=head)
        assert not proof and trace["failed"] and trace["resolve"] == "reader_unavailable"
        assert trace[head[:-1]] == "failed" and "do not leak" not in str(trace)


def check_remote_conflicts():
    # The whole keep mask must reach both hue readers. A distant pink vetoes
    # late green, and a single high green can invalidate a pink despite no streak.
    for green in (True,False):
        original = r16.Reader.panel
        calls = {}
        def panel(reader, row, tiles, context):
            reader.pair = r16.Reader.pair.__get__(reader)
            fake_reader(reader)
            if green:
                row["times"][:3] = [.74,.78,.82]
                row["sample_times"][:3] = row["times"][:3]
            return original(reader,row,tiles,context)
        def forward(net, kind, x):
            ids = x[:,0,0,0].astype(int) - (27 if green else 60)
            calls[net] = ids.tolist()
            text = "PPP------GGGG" if green else ("---PPPP-GGG--" if kind=="veto" else "---PPPP--G---")
            return signal(text, ids)
        with patch.object(r16.Reader,"panel",panel), patch.object(r16,"forward",forward):
            j = fixture.green("clean") if green else fixture.feedback("clean")
        tr = j["rows"][-1]["r16_panel"]
        assert j["pending"] == ({2} if green else {1}) and not j["marks"]
        assert calls["hue0"] == calls["hue1"] == ([0,1,2,9,10,11,12] if green else [3,4,5,6,8,9,10])
        if green:
            assert tr["green"]=="proof" and tr["pink"]=="veto0/outside_window"
            assert tr["reason"]=="pink_present" and tr["suggest"]=="declined"
        else:
            assert tr["pink"]=="proof" and tr["reason"]=="color_conflict"
            assert tr["suggest"]=="conflict" and tr["resolve"]=="color_conflict"


def check_abort():
    rows = [dict(i=i, q=0., label="3", kind="TAP", times=[0.,.03,.06]) for i in (1,2)]
    j = fixture.job(rows, "fast_late")
    reader = j.pop("_r16")
    fake_reader(reader)
    tiles = {(i,k):np.full((23,64,3),k,np.uint8) for i in (1,2) for k in range(3)}
    with patch.object(r16, "forward", return_value=signal("PPP",range(3))):
        reader.inspect("panel",rows[0],tiles)
    assert reader.results[1]["kind"] == "pink"
    with patch.object(r16, "forward", side_effect=RuntimeError("private failure detail")):
        reader.inspect("panel",rows[1],tiles)
    reader.finish(j)
    assert j["sampling"]["r16"]["state"] == "unavailable"
    assert not reader.results and not reader.proposals and not reader.conflicts
    assert all("r16_review" not in r and r["r16_panel"]["resolve"] == "reader_unavailable" for r in rows)
    assert all(v["grade"] == "UNCERTAIN" for v in j["final"].values())
    assert "private failure detail" not in str(rows)


def check_local():
    for mode, key, expected in (
        ("clean","resolve","applied"), ("text","suggest","no_context"),
        ("stale","reason","lamp_onset"), ("no_arrow","reason","no_direction"),
        ("weak_vote","reason","weak_grade"), ("duplicate_lamp","reason","repeated_evidence"),
        ("visible_word","resolve","letter_conflict"), ("two_directions","resolve","direction_conflict"),
        ("auto","resolve","display_mode"), ("claimed","resolve","already_assigned"),
        ("settled","resolve","already_decided"), ("changed","resolve","changed_samples"),
        ("r8","resolve_reason","r8_conflict"), ("clipped","resolve_reason","outside_frame"),
    ):
        j = fixture.feedback(mode)
        tr = j["rows"][0]["r16_panel"]
        assert tr.get(key)==expected,(mode,tr)
        assert all(isinstance(value,(str,bool)) for value in tr.values())
        assert "r16_panel" not in json.dumps(j["sampling"])
    for mode,key,expected in (
        ("clean","resolve","applied"),("shared","resolve","unverified_previous"),
        ("visible","resolve","display_mode"),("short","reason","green_run"),
        ("stale","reason","direction_reset"),("blocked","resolve_reason","r8_conflict"),
    ):
        tr = fixture.green(mode)["rows"][1]["r16_panel"]
        assert tr.get(key)==expected, (mode,tr)
    for mode in ("clean","stale","auto","clipped","two_directions"):
        j = fixture.feedback(mode)
        j.update(id="synthetic",model_id="fixture")
        j["rows"][0]["sequence_trace"].pop("_rim",None)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            j.update(host="local",task_id="synthetic")
            frozen = session_store.freeze(j,folder)
            restored = session_store.thaw(json.loads(json.dumps(frozen, allow_nan=False)),folder,"local")
            assert j["rows"][0]["r16_panel"] == restored["rows"][0]["r16_panel"]
            response = neural.response(j)
            summary = neural.summary(j)
            neural.save(restored, {"source_stamp":"fixture"}, folder)
            body = json.loads((folder/"inference.json").read_text("utf8"))
            csv = (folder/"inference.csv").read_bytes()
            local = session_store.public(dict(snapshot=frozen,state="completed"),folder)
            trace = j["rows"][0].pop("r16_panel")
            assert body["rows"][0].pop("r16_panel") == trace
            assert "r16_panel" not in json.dumps([response,summary,local])
            assert response == neural.response(j) and summary == neural.summary(j)
            neural.save(j, {"source_stamp":"fixture"}, folder)
            assert body == json.loads((folder/"inference.json").read_text("utf8"))
            assert csv == (folder/"inference.csv").read_bytes()


if __name__ == "__main__":
    check_windows()
    check_network_order()
    check_remote_conflicts()
    check_abort()
    check_local()
    print("PASS R16 colour stages, exact bounds, full conflict context, local evidence only")
