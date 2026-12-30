# SPDX-License-Identifier: MIT
"""Deterministic model-output fixtures. These exercise attribution, not model accuracy."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from test_model import review as mr
import calibrate
import core
import gauge_fusion
import gauge_review
import neural
import optical_evidence as evidence
import pending_review
import r16_review as r16
import sequence_review as seq


def dist(n, width, default):
    x = np.zeros((n, width), np.float32)
    x[:, default] = .999
    return x


def job(rows, display):
    return dict(m={}, area={}, window=[0., 5.], scene='handcam', mode_name='test',
                sampling=dict(bezel=True), judge_display=display, _r16=r16.Reader('ready'),
                rows=rows, marks={}, pending=set(), signals={r['i']: [] for r in rows},
                final={r['i']: neural.pending(r['i'], 'no glyph') for r in rows})


def finish(j):
    reader = j.pop('_r16')
    assert reader.info['state'] == 'ready', reader.info
    reader.finish(j)
    for r in j['rows']:
        neural.record(j, r)
    neural.guard_contact_overlap(j)
    json.dumps([j['final'], j['sampling'], j['marks']], allow_nan=False)
    return j


def feedback(mode='clean'):
    times = [1+(k-3)/30 for k in range(13)]
    if mode == 'same_pts':
        times[4] = times[3]
    light, phase, hue = dist(13, 4, 3), dist(13, 4, 0), dist(13, 4, 3)
    color, arrows, gate = dist(13, 4, 3), dist(13, 3, 0), dist(13, 2, 0)
    pixels = np.zeros((13, 16, 80, 3), np.uint8)
    direction = 2 if mode == 'late' else 1
    for k in range(3, 7):
        pixels[k] = [237, 22+k, 114]
        for a, c in [(light,1), (phase,1), (hue,1), (color,1), (arrows,direction), (gate,1)]:
            a[k] = 0
            a[k, c] = .995
    votes = [0.]*5+[1.]
    trace = dict(votes=votes, letter=[5]*13, confidence=[.99]*13, support=[0.]*13,
                 _rim=((light, phase, hue), pixels))
    r = dict(i=1, label='3', kind='BREAK' if mode=='break' else 'TAP', q=1.,
             times=times, sample_times=times, rect=[0,0,1,1], a=112.5, sequence_trace=trace)
    j = job([r], 'text' if mode=='text' else 'auto' if mode.startswith('auto') else 'fast_late')
    if mode == 'dual':
        j['scene'] = 'dual'
    if mode == 'nearby':
        r['nearby'] = [dict(noteId=2, q=1.23, kind='TAP')]
    if mode == 'other_glyph':
        j['signals'][1] = [dict(grade='GOOD', score=.97)]
    if mode == 'stale':
        pixels[:3] = pixels[3]
    if mode == 'duplicate_lamp':
        pixels[4] = pixels[3]
    if mode == 'two_directions':
        arrows[7] = [0, 0, .999]
    if mode == 'opposite':
        light[7] = [0, 0, .999, 0]
    if mode == 'late_lamp':
        light[:] = np.roll(light, 4, axis=0)
    if mode == 'lamp_off':
        j['sampling']['bezel'] = False
    if mode == 'bad_hue':
        hue[5] = [0, 0, .999, 0]
    if mode == 'visible_word':
        trace['letter'][4] = 3
    if mode == 'no_change':
        phase[:] = [1,0,0,0]
    if mode == 'no_arrow':
        arrows[:] = [1,0,0]
    grade = dist(1,6,2)
    if mode == 'weak_vote':
        grade[0,2] = .974
    def pair(key, x):
        assert x.shape[1:] == (9,23,64)
        if key == 'veto':
            result = dist(13,4,3)
            result[3:7] = [0,.99,0,0]
            return result
        assert key == 'hue'
        result = dist(len(x),4,1)
        if mode == 'weak_face':
            result[:,1] = .949
        return result
    def frames(m, area, rows, tile_fn):
        return {(1,k):Image.new('RGB', (64,96), (60 if mode=='frozen' else 60+k,3,32))
                for k in range(13)}
    net = SimpleNamespace(temporal=dict(timing=lambda x:(arrows,),
        feedback=lambda x,g:(grade, color[None], np.zeros((1,13,3)), gate[None])))
    j['_r16'].pair = pair
    seq._observe_feedback(j, [r], net, SimpleNamespace(frames=frames), seq.neighbors([r]), 30)
    seq._apply_feedback(j)
    assert j['final'][1]['grade']=='UNCERTAIN', (mode, j['final'])
    if mode == 'auto_hidden':
        j['sampling']['hidden_letters'] = True
    if mode == 'clipped':
        r['outside_frame'] = True
    if mode == 'changed':
        r['sample_times'] = [t+.2 for t in times]
    if mode == 'r8':
        r['r8_review'] = dict(reason='shared_evidence')
    if mode == 'reused':
        r['r8_review'] = dict(reason='reused_frames')
    if mode == 'settled':
        j['final'][1] = dict(noteId=1, grade='NORMAL', source='sequence', frame=4, score=1.)
    if mode == 'claimed':
        j['rows'].append(dict(i=2, q=1.34, label='3', kind='TAP', sample_times=times))
        j['final'][2] = dict(noteId=2,grade='NORMAL',frame=5,onset=1.03)
    return finish(j)


def check_pink():
    for name in ('clean','break','late','auto_hidden'):
        j = feedback(name)
        v = j['final'][1]
        assert v['grade']=='GREAT' and v['source']=='optical_pink', (name, j['sampling'], v)
        assert v['direction'] == ('LATE' if name=='late' else 'FAST')
        assert j['marks'][1]['event']['effect']=='pink' and not j['pending']
        assert set(v['optical_times'])=={'face','lamp','direction'}
    for name in ('same_pts','stale','weak_vote','weak_face','frozen','no_change','late_lamp',
                 'nearby','two_directions','opposite','no_arrow','duplicate_lamp','other_glyph',
                 'text','auto','dual','bad_hue','visible_word','reused','lamp_off','changed','clipped','r8','claimed'):
        j = feedback(name)
        assert j['pending']=={1} and not j['marks'], (name, j['final'])
    assert feedback('settled')['final'][1]['source']=='sequence'


class Strip:
    """A pair of flashes on one physical lane, viewed in adjacent 39-frame windows."""
    def __init__(self, mode):
        self.mode = mode
        self.temporal = {'strip':self.strip, 'arrival':self.arrival}
        self.solo = mode in ('single', 'single_no_motion')
        self.strong = self.solo or mode=='break_pair'
        self.current = 0

    def frames(self, m, area, rows, tile_fn):
        row, = rows
        self.current = row['i']
        if self.mode=='same_pts':
            row['times'][15] = row['times'][14]
        frames = {}
        for k,t in enumerate(row['times']):
            n = 12+k if self.mode=='repeated' else 12+round(t*30)
            frames[row['i'],k] = Image.new('RGB', (180,80), (n,n,n))
        return frames

    def label(self):
        return 0 if self.solo or self.mode=='just' else self.current

    def strip(self, x):
        if len(x)==39:
            a = dist(39,4,3)
            a[15:19] = dist(4,4,self.label())
            if self.mode=='continuous':
                a[10:25] = dist(15,4,self.label())
            elif self.mode=='neighbor':
                a[11] = dist(1,4,2)[0]
            return a,
        a = dist(len(x),4,self.label())
        if self.mode=='mask':
            a[0] = [0,0,0,1]
        return a,

    def arrival(self, x):
        c = self.label()
        hits, phase, glyph = dist(39,5,4), dist(39,4,0), dist(39,4,3)
        phase[15], phase[16:] = [0,1,0,0], [0,0,1,0]
        glyph[15:19] = dist(4,4,c)
        if not self.solo and self.mode!='no_hit':
            hits[15] = dist(1,5,c)[0]
        if self.mode=='glyph':
            glyph[17] = [0,0,0,1]
        return hits[None], phase[None], glyph[None]

    def pair(self, name, x):
        if name=='moving':
            assert x.shape[1:] == (9,48,108)
            return dist(len(x),2,int(self.mode not in ('no_motion','single_no_motion')))
        assert x.shape[1:]==(3,48,108) and name=='rail'
        a = dist(len(x),4,0)
        if len(x)==39 and not (self.mode=='one_only' and self.current==2):
            a[12:15] = dist(3,4,2 if self.strong else 1)
            if self.mode=='occlusion':
                a[16] = [0,0,0,1]
        return a


def tails(mode):
    reader = Strip(mode)
    gap = .2 if mode=='too_close' else 1/3
    rows = [dict(i=n, label='5', kind='BREAK' if reader.strong else 'SLIDE',
                 slide=dict(start=1, shape='normal', route='1-5'), q=1.+gap*(n-1),
                 rect=[0,0,1,1], a=202.5, times=[1.]) for n in ([1] if reader.solo else [1,2])]
    if mode=='stack':
        for r in rows:
            r['slide']['stack_ids'] = [1,2]
    j = job(rows, 'fast_late' if mode=='hidden' else 'auto')
    j['_r16'].pair = reader.pair
    spans = seq.neighbors(rows)
    # Separate batches must not accidentally turn a shared flash into independent proof.
    for r in rows:
        seq._read_tails(j, [r], reader, reader, spans, 30)
    seq._apply_arrival(j, spans, 30)
    seq._apply_tail_checks(j)
    assert all(v['grade']=='UNCERTAIN' for v in j['final'].values()), (mode,j['final'])
    if mode=='settled':
        j['final'][2] = dict(noteId=2,grade='NORMAL',frame=16,source='sequence')
    if mode=='prior_changed':
        j['final'][1]['reason'] = 'different evidence'
    return finish(j)


def check_tails():
    for name in ('pair','break_pair','just','single'):
        j = tails(name)
        assert not j['pending'], (name, j['sampling'], j['final'])
        assert all(v['source']=='optical_tail' for v in j['final'].values())
        if name in ('just','single'):
            assert not j['marks'] and j['final'][1]['grade']=='CRITICAL_PERFECT'
        else:
            a,b = (j['marks'][k]['event'] for k in (1,2))
            assert (a['grade'], b['grade']) == ('GREAT','GOOD')
            assert a['evidence_time']<b['t'] and a['origin']==b['origin']=='optical_tail'
    for name in ('no_hit','one_only','repeated','same_pts','stack','hidden','too_close',
                 'no_motion','continuous','neighbor','occlusion','glyph','mask','prior_changed'):
        j = tails(name)
        assert j['pending']=={1,2} and not j['marks'], (name,j['final'])
    assert tails('single_no_motion')['pending']=={1}
    assert tails('settled')['pending']=={1}


def check_scores():
    p = dict(title='Checks', difficulty='MASTER', duration=5., bpm=140, offset=0., window=[0., 5.], clip=False,
             notes=[dict(t=float(i), k=i, type='break', len=0., zone=None, part=part)
                    for i,part in enumerate(('星头','滑尾','长按'), 1)],
             events=[dict(noteId=i, t=float(i),grade='PERFECT') for i in (1,2,3)])
    core.enrich(p)
    assert [e['noteId'] for e in p['events']]==[1,3]
    info = core.summary(p)
    assert core.cost(info,'BREAK','PERFECT',tail=True)==[0,0]
    assert core.cost(info,'BREAK','PERFECT')[0]>0
    assert core.cost(info,'BREAK','GREAT',tail=True)[0]>0
    for grade in ('P1','P2'):
        p['events']=[dict(noteId=2,t=2.,grade=grade)]
        try:
            core.enrich(p)
        except ValueError as exc:
            assert '星星尾' in str(exc)
        else:
            raise AssertionError(grade)
    p['events'] = []
    rows = gauge_review._notes(p, info)
    board = dict(missing={'BREAK':dict(PERFECT=1, GREAT=1)})
    steps = [dict(grade='GREAT',note_ids=[1,2],difference=1)]
    ledger = gauge_fusion._Ledger(info, rows[:2], [], steps, board)
    first, last = dict(index=0,pos=0), dict(index=2,pos=1)
    assert ledger._distinct(first,last,(0,),(1,),1)[0]=={2}
    assert ledger._distinct(first,last,(0,),(1,),0)[0]=={1,2}
    try:
        gauge_fusion._Ledger(info, rows[1:2], [], [], dict(missing={'BREAK':dict(PERFECT=1)}))
    except gauge_fusion._Skip:
        pass
    else:
        raise AssertionError('a tail received a missing key PERFECT')

    r = dict(i=1, q=1., label='3', times=[1.,1.04], rect=[0]*4, a=90,
             kind='BREAK', slide=dict(shape='normal'))
    j = job([r],'auto')
    item = dict(noteId=1,grade='PERFECT',frames=[1,2])
    vote, error = pending_review.read_vote(j, r, item, (r['times'], ['a','b']))
    assert not error and vote['grade']=='PERFECT'
    j['final'][1] = vote
    finish(j)
    assert not j['marks'] and not j['pending']
    assert calibrate.row_loss(dict(kind='BREAK'),'PERFECT')
    assert not calibrate.row_loss(dict(kind='BREAK',slide={}),'PERFECT')
    for case, value in [(j,'0'),(feedback(),'1'),(tails('break_pair'),'1'),(tails('single'),'0')]:
        case.update(id='synthetic',model_id='fixture')
        for row in case['rows']:
            row.get('sequence_trace',{}).pop('_rim',None)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            neural.save(case, dict(source_stamp='fixture'), folder)
            result = json.loads((folder/'inference.json').read_text('utf-8'))
            assert result['recognized']==len(case['rows'])
            with (folder/'inference.csv').open(encoding='utf-8-sig',newline='') as f:
                csv_rows = list(csv.DictReader(f))
            assert len(csv_rows)==len(case['rows'])
            assert all(r['计入掉分']==value for r in csv_rows)
            if case is not j:
                assert all(r['判定来源']=='本机多帧交叉核对' for r in csv_rows)
                for row in result['rows']:
                    assert row['r16']['times']==row['decision']['optical_times']


def check_conflict():
    for conflict in (False,True):
        rows = [dict(i=n,label='3',q=n,kind='TAP',
                sequence_trace=dict(votes=[0]*5+[1.])) for n in range(1,21)]
        j = job(rows,'auto')
        trace = rows[0]['sequence_trace']
        trace['proposal'] = dict(grade='GREAT',source='feedback')
        if conflict:
            trace['optical_conflict'] = 'direction_conflict'
        seq._apply_feedback(j)
        assert j['sampling']['hidden_letters']
        assert j['final'][1]['grade']==('UNCERTAIN' if conflict else 'GREAT')
    profile = dict(r16=dict(state='ready'), matches_public=False)
    assert r16.start(dict(scene='handcam'),{},profile,30).info['state']=='custom_base'
    profile['matches_public']=True
    assert r16.start(dict(scene='handcam'),{},profile,12).info['state']=='outside_scope'


if __name__ == '__main__':
    check_pink()
    check_tails()
    check_scores()
    check_conflict()
    print('Optical evidence and score ownership OK')
