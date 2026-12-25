"""Local slide-tail regressions with synthetic lettering. No player data or weights."""
import copy
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from test_model import call
import dual_review as dual
import neural
import sequence_review as sequence
import tail_feedback
import timeline_frames as timeline

cv = timeline.cv2
PINK = (235,58,162)
GREEN = (25,184,39)
BLUE = (28,70,216)
RED = (228,33,17)


def banner(word, colour=(132,134,136), small=''):
    """Draw independent vector strokes rather than reusing the detector's bitmaps."""
    rgb = np.full((80,180,3),26,np.uint8)
    rgb[25:55,17:159] = colour

    def paint(text,x,y,width,height,ink,border,base):
        mask = np.zeros((50,48*len(text)),np.uint8)
        for i,ch in enumerate(text):
            a = mask[:,48*i:48*i+48]
            def line(*points):
                cv.polylines(a,[np.int32(points)],False,255,12)
            if ch=='T':
                line((10,8),(38,8))
                line((24,8),(24,42))
            if ch=='O':
                cv.rectangle(a,(10,8),(38,42),255,12)
            if ch=='L':
                line((10,8),(10,42),(38,42))
            if ch=='A':
                line((9,42),(22,8),(26,8),(39,42))
                line((14,30),(34,30))
            if ch in ('E','F'):
                line((38,8),(10,8),(10,42))
                line((10,25),(35,25))
                if ch=='E':
                    line((10,42),(38,42))
            if ch=='S':
                line((37,8),(11,8),(11,25),(37,25),(37,42),(11,42))
            if ch=='D':
                line((10,8),(10,42),(31,42),(38,35),(38,15),(31,8),(10,8))
            if ch=='G':
                line((36,8),(10,8),(10,42),(38,42),(38,26),(27,26))
            if ch=='R':
                line((10,42),(10,8),(36,8),(36,24),(10,24),(37,42))
        if ' ' in text:  # narrow space
            mask = np.delete(mask,np.s_[148:180],axis=1)
        mask = np.pad(mask,6)
        thick = cv.dilate(mask,np.ones((11,11),np.uint8))
        gray = np.where(mask>0,ink,np.where(thick>0,border,base)).astype(np.uint8)
        patch = cv.resize(gray,(width,height),interpolation=cv.INTER_AREA)
        bitmap = cv.resize(thick,(width,height),interpolation=cv.INTER_AREA)
        part = rgb[y:y+height,x:x+width]
        part[bitmap>0] = patch[bitmap>0,None]

    paint(word,30,34,80 if word=='TOO LATE' else 40,13,250,16,128)
    if small:
        paint(small,34,55,round(8.5*len(small)),12,28,246,164)
    return Image.fromarray(rgb)


def tail(i=2, q=2., kind='SLIDE', wifi=False):
    return dict(i=i,q=q,kind=kind,label='5',a=0,times=[q-.035,q+.06,q+.155],
                rect=[.2,.2,.3,.3],slide=dict(start=1,route='w5' if wifi else '-5',
                                               shape='wifi' if wifi else 'normal'))


def probabilities(count, label):
    return np.repeat(np.eye(4,dtype=np.float32)[label:label+1],count,axis=0)


def simulate(tile, *, row=None, first=18, n=6, raw=3, masked=1, duplicate=False, fps=30):
    """Feed oriented tiles through grading, timestamp binding and event creation."""
    row = row or tail()
    blank = Image.new('RGB',(180,80),(15,22,29))
    active = range(first+15,first+15+n)
    def network(data):
        if len(data)!=39:
            result = probabilities(len(data),masked)
            if masked==3:  # only one of the two nested crops sees GREAT
                result[::2] = probabilities(len(data)//2,1)
        else:
            result = probabilities(39,3)
            result[list(active)] = probabilities(n,raw)
        return result,
    net = SimpleNamespace(temporal={'strip':network},temporal_info={'strip':{}},model_id='test')
    class Reader:
        def __init__(self,job,review):
            job['sampling'] = dict(bezel=True,frames=39)
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def prune(self,t):
            pass
        def frames(self,meta,area,rows,tile_fn):
            assert tile_fn is sequence.strip
            if duplicate:
                for r in rows:
                    for k in active:
                        r['times'][k] = r['times'][active[0]]
            return {(r['i'],k):tile if k in active else blank for r in rows for k in range(39)}
    job = dict(id='strip-regression',window=(0.,10.),scene='capture',rows=[row],area=[0,0,1,1],
               m={'fps':str(fps)},marks={},pending=set(),sampling={})
    with patch.object(timeline,'Sampler',Reader),patch.object(neural,'load',return_value=net):
        neural.run(job,{})
    return job


@unittest.skipIf(cv is None,'Optional OpenCV unavailable')
class TailFeedback(unittest.TestCase):
    def test_client_reports_active_reader(self):
        info,_ = call('info')
        status = info['tail_feedback']
        self.assertEqual(status['revision'],1)
        self.assertEqual(set(status['methods']),{'too_late','center_strip','printed_grade'})
        self.assertTrue(status['opencv'] and status['dual_view'])

    def test_grey_word_and_report(self):
        for kind in ('SLIDE','BREAK'):
            j = simulate(banner('TOO LATE'),row=tail(kind=kind))
            v = j['final'][2]
            self.assertEqual(v['grade'],'MISS')
            self.assertEqual(v['slide_text'],'TOO LATE')
            self.assertNotIn('score',v)
            self.assertNotIn('box',v)
            self.assertFalse(j['pending'])
            event = j['marks'][2]['event']
            self.assertNotIn('direction',event)
            self.assertNotIn('confidence',event)
            self.assertEqual(event['chart_time'],2.)
            self.assertEqual(event['feedback_time'],2.60)
            self.assertGreater(event['evidence_time'],event['feedback_time'])
            with tempfile.TemporaryDirectory() as root:
                neural.save(j,{'source_stamp':'simulated'},Path(root))
                saved = json.loads((Path(root)/'inference.json').read_text('utf8'))
                self.assertEqual(saved['tail_recovered'],{'too_late':1})
                trace = saved['rows'][0]['sequence']
                self.assertNotIn('_tail_candidate',trace)
                self.assertTrue(trace['tail_check']['applied'])
                with (Path(root)/'inference.csv').open(encoding='utf-8-sig',newline='') as f:
                    record = next(csv.DictReader(f))
                self.assertIn('TOO LATE',record['模型证据'])
                self.assertEqual(record['计入掉分'],'1')
                self.assertEqual(record['快慢'],'')
                self.assertEqual(record['该帧置信度'],'')

    def test_coloured_grades_need_support(self):
        for text,band,grade,channel in [('FAST',PINK,'GREAT',1),('LATE',GREEN,'GOOD',2)]:
            j = simulate(banner(text,band),first=-6,masked=channel)
            self.assertEqual(j['marks'][2]['event']['direction'],text)
            self.assertEqual(j['final'][2]['grade'],grade)
            self.assertEqual(j['final'][2]['strip_method'],'center_strip')
            self.assertIn(2,simulate(banner(text,band),first=-6,masked=3)['pending'])
            self.assertIn(2,simulate(banner(text,band),first=-6,masked=3-channel)['pending'])
        self.assertIn(2,simulate(banner('',PINK),first=-6)['pending'])
        self.assertIn(2,simulate(banner('LATE'),first=9)['pending'])

    def test_timing_only_and_small_grade(self):
        for word,band,grade in [('FAST',BLUE,'GREAT'),('LATE',RED,'GOOD')]:
            j = simulate(banner(word,band,grade),first=1)
            self.assertEqual(j['final'][2]['grade'],grade)
            self.assertEqual(j['final'][2]['direction'],word)
            self.assertEqual(j['final'][2]['strip_method'],'printed_grade')
            self.assertIn(2,simulate(banner(word,band),first=1)['pending'])
        # A red late banner may look pink to a grade model. Never infer
        # GREAT just because the unmasked output was confident.
        for small in ('','GOOD'):
            j = simulate(banner('LATE',RED,small),first=1,raw=1)
            self.assertIn(2,j['pending'])
            self.assertFalse(j['marks'])

    def test_stale_single_duplicate_and_conflicting(self):
        gray = banner('TOO LATE')
        for args in [dict(n=1),dict(duplicate=True),dict(first=-8),dict(fps=12)]:
            self.assertIn(2,simulate(gray,**args)['pending'])
        with patch.object(tail_feedback.slide_review,'_cv',return_value=None):
            self.assertIn(2,simulate(gray)['pending'])
        j = simulate(gray)
        row = j['rows'][0]
        data = [Image.new('RGB',(180,80))]*39
        data[-4:] = [gray]*4
        for span,conflict in [((-1,.7),False),((-2,2),True)]:
            probs = probabilities(39,3)
            if conflict:
                probs[23] = [1,0,0,0]
            self.assertIsNone(tail_feedback.inspect(row,row['sample_times'],data,probs,span,30,None,{}))
        row['slide']['stack_ids'] = [2,3]
        self.assertIn(2,simulate(gray,row=row)['pending'])
        self.assertFalse(tail_feedback.eligible(dict(tail(),kind='TAP')))
        self.assertFalse(tail_feedback.eligible(dict(tail(),label='3')))
        self.assertFalse(tail_feedback.eligible(dict(tail(),slide=dict(start=1,route='-5',shape='wifi'))))

    def test_wifi_and_separate_tap(self):
        # A WiFi arc has one chart id. A simultaneous TAP keeps its own result.
        tile = banner('TOO LATE').rotate(180)
        j = simulate(tile,row=tail(wifi=True))
        self.assertEqual(len(j['marks']),1)
        self.assertEqual(j['marks'][2]['event']['slide_shape'],'wifi')
        j['rows'].insert(0,dict(i=1,kind='TAP',q=2.,label='5'))
        j['final'][1] = dict(noteId=1,grade='MISS')
        before = copy.deepcopy(j['final'])
        sequence._apply_tail_checks(j)
        self.assertEqual(j['final'],before)
        self.assertEqual(sequence.neighbors(j['rows'])[2],(-float('inf'),float('inf')))
        j = simulate(banner('FAST',PINK),row=tail(wifi=True),first=-6,raw=1)
        self.assertEqual(j['final'][2]['grade'],'GREAT')
        self.assertEqual(j['final'][2]['direction'],'FAST')
        self.assertTrue(j['rows'][0]['sequence_trace']['tail_check']['direction_only'])

    def test_camera_tail_only_with_synchronised_tracks(self):
        blank = Image.new('RGB',(180,80))
        empty = simulate(blank)
        side = simulate(banner('TOO LATE'))
        for modify in ('route','timestamps','shape','frames','primary','conflict'):
            a,b = copy.deepcopy(empty),copy.deepcopy(side)
            row = b['rows'][0]
            if modify=='route':
                row['slide']['route']='q5'
            if modify=='shape':
                b['final'][2]['slide_shape']='wifi'
            if modify=='timestamps':
                row['sample_times']=[7.]*39
            if modify=='frames':
                b['final'][2]['track']=[35,36]
            if modify=='primary':
                a['final'][2]=dict(noteId=2,grade='NORMAL')
            if modify=='conflict':
                a['rows'][0]['sequence_trace']['tail_check']=dict(grade='GOOD',partial=True)
            self.assertEqual(dual.merge(a,b)['recovered'],0)
        self.assertEqual(dual.merge(empty,side)['tail_recovered'],1)
        self.assertEqual(empty['final'][2]['view'],'handcam')
        self.assertNotIn('direction',empty['final'][2])
        self.assertEqual(dual.merge(empty,side)['recovered'],0)
        coloured = simulate(banner('FAST',PINK),first=-6)
        for count in (0,2):
            primary = simulate(banner('FAST',PINK),n=count,first=-6)
            self.assertEqual(dual.merge(primary,coloured)['tail_recovered'],1)
            self.assertEqual(primary['final'][2].get('direction'),'FAST' if count else None)

    def test_second_view_cannot_reuse_one_tail_or_invent_a_key(self):
        primary = simulate(Image.new('RGB',(180,80)))
        side = simulate(banner('TOO LATE'))
        for job in (primary,side):
            row = tail(1,1.4)
            row['sample_times'] = [2.61]
            job['rows'].insert(0,row)
            job['final'][1] = dict(noteId=1,grade='MISS',source='strip',frame=1,
                                   track=[1],onset=2.61)
            job['signals'][1] = []
        self.assertEqual(dual.merge(primary,side)['recovered'],0)
        self.assertEqual(primary['final'][2]['grade'],'UNCERTAIN')
        for job in (primary,side):
            job['rows'][0]['label'] = '1'
            job['rows'][0]['slide']['route'] = '-1'
        self.assertEqual(dual.merge(primary,side)['tail_recovered'],1)

    def test_sparse_second_pass_keeps_all_neighbours(self):
        # The other note is deliberately outside the candidate set. Removing
        # it before computing the interval would assign its strip to note 2.
        class Camera:
            def __init__(self,job,mr):
                job['sampling'] = dict(bezel=True,frames=39)
            def __enter__(self):
                return self
            def __exit__(self,*args):
                pass
            def prune(self,t):
                pass
            def frames(self,m,area,rows,tile_fn):
                assert [r['i'] for r in rows]==[2]
                blank,gray = Image.new('RGB',(180,80)),banner('TOO LATE')
                return {(2,k):gray if k>=33 else blank for k in range(39)}
        net = SimpleNamespace(temporal={'strip':lambda batch:(probabilities(len(batch),3),)})
        review = SimpleNamespace(stopped=lambda job:False)
        for q,grade in [(2.75,'UNCERTAIN'),(5.,'MISS')]:
            job = dict(m={},area=[],window=(0.,9.),rows=[tail(),tail(3,q)],sampling={},signals={},final={})
            with patch.object(timeline,'Sampler',Camera):
                sequence.read_selected_tails(job,{2},net,review,30)
            self.assertEqual(job['final'][2]['grade'],grade)
            self.assertNotIn(3,job['final'])
            self.assertTrue(job['sampling']['tails_only'])
            self.assertEqual(job['sampling']['frames'],39)


if __name__=='__main__':
    unittest.main()
