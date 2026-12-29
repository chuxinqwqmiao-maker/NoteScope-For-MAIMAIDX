"""Synthetic dual-view regressions. No player frames, accounts, remote APIs or training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import copy
import json
import math
import unittest

import numpy as np
from test_model import review as mr
import core, dual_review as dual, neural, r61_review as aux, sight, timeline_frames


def geometry():
    return dict(scene='dual', capture=[.08,.16,.34,.68], ring=[.62,.24,.26,.52],
                cabinet=[.5,0,.5,1], quad=None)


def make_fixture(dst, phase=0):
    """A changing sector pattern, physical dots, and an independent lamp strip."""
    import cv2
    rng = np.random.default_rng(77)
    palette = rng.integers(10,222,(160,8,3),dtype=np.uint8)
    writer = cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'MJPG'),30,(768,384))
    if not writer.isOpened():
        raise RuntimeError('OpenCV MJPEG encoder unavailable')
    try:
        for fi in range(324):
            image = np.full((384,768,3),14,np.uint8)
            for index,(cx,radius) in enumerate(((192,119),(576,91))):
                dt = max(0,fi-index*phase)
                cv2.circle(image,(cx,192),radius,(28,28,28),-1)
                for lane in range(8):
                    a = math.radians(22.5+45*lane)
                    def point(r):
                        return (round(cx+radius*r*math.sin(a)),round(192-radius*r*math.cos(a)))
                    color = tuple(int(x) for x in palette[dt//3,lane])
                    cv2.line(image,point(.53),point(.86),color,21)
                    if index:
                        cv2.line(image,point(1.18),point(1.41),(66,126,185) if lane==fi//4%8 else (40,40,40),23)
                cv2.circle(image,(cx,192),radius,(245,245,245),1,cv2.LINE_AA)
                for lane in range(8):
                    a = math.radians(22.5+45*lane)
                    cv2.circle(image,(round(cx+radius*math.sin(a)),round(192-radius*math.cos(a))),
                               3,(251,251,251),-1,cv2.LINE_AA)
            writer.write(image)
    finally:
        writer.release()


def blank_pair(count=24):
    jobs=[]
    for pass_no in (0,1):
        j = dict(rows=[], sampling={'bezel':bool(pass_no)}, window=(0.,11.), final={}, signals={})
        for i in range(1,count+1):
            q = .6+.38*(i-1)
            row = dict(i=i,kind='TAP',label=str(1+(i-1)%8),q=q,rect=[.63 if pass_no else .12,.2,.08,.1],
                       sample_times=[q-.05,q+.02,q+.06,q+.10],
                       sequence_trace=dict(votes=[0,0,0,0,0,.99]))
            j['rows'].append(row)
            j['signals'][i] = []
            j['final'][i] = (dict(noteId=i,grade='NORMAL',score=.995,track=[2,3,4],frame=3,
                                    source='feedback',effect='yellow',onset=q+.02) if pass_no else
                             neural.pending(i,'连续帧无法确认判定字'))
        jobs.append(j)
    return jobs


class Dual(unittest.TestCase):
    def test_alignment_rejects_wrong_sources(self):
        rng = np.random.default_rng(36)
        a = rng.normal(90,40,(72,8,3,3)).astype('f')
        b = a*.63+22+rng.normal(0,10,a.shape)
        stamps = (np.arange(len(a))/30).tolist()
        self.assertTrue(dual.agreement(stamps,a,b)['matched'])
        for bad in (b[:,::-1], np.roll(b,5,axis=0), np.roll(b,1,axis=1),
                    rng.uniform(0,255,a.shape), b*0+24):
            self.assertFalse((dual.agreement(stamps,a,bad) or {}).get('matched'))
        too_slow = (np.arange(len(a))/8).tolist()
        self.assertIsNone(dual.agreement(too_slow,a,b))
        # Eye-catching flashes across the entire screen are not lane matches.
        uniform = np.repeat(a[:,:1],8,axis=1)
        self.assertIsNone(dual.agreement(stamps,uniform,uniform))

    def test_merge_keeps_conflicts_unknown(self):
        j,cam = blank_pair()
        j['final'][1]=dict(cam['final'][1],grade='GREAT')
        j['rows'][1]['sequence_trace']['votes']=[.8,.1,0,0,0,.1]
        j['rows'][2]['slide']={}
        j['rows'][3]['kind']=cam['rows'][3]['kind']='TOUCH'
        cam['final'][5].update(score=.79)
        cam['final'][6].update(grade='MISS')
        cam['final'][7].update(grade='GOOD',direction='LATE',effect='green')
        j['final'][8]['reason']='帧间判定冲突'
        j['signals'][9]=[dict(grade='GREAT')]
        cam['final'][10].update(track=[2,2])
        cam['final'][11].update(grade='GREAT',source='sequence',box=[1,1,150,111],box_score=.87)
        j['rows'][11]['kind']=cam['rows'][11]['kind']='BREAK'
        cam['final'][12]['source']='motion'
        cam['final'][13].update(onset=55.)
        cam['final'][14].update(source='sequence',grade='GREAT',box_score=.72)
        j['rows'][14]['q']=cam['rows'][14]['q']=j['rows'][0]['q']+.09
        j['rows'][14]['label']=cam['rows'][14]['label']=j['rows'][0]['label']
        info=dual.merge(j,cam)
        self.assertEqual(info['grades'],{'GOOD':1,'GREAT':1,'NORMAL':9})
        self.assertEqual(j['final'][1]['grade'],'GREAT')
        self.assertNotIn('view',j['final'][1])
        for i in (2,3,4,5,6,8,9,10,12,13,14,15):
            self.assertEqual(j['final'][i]['grade'],'UNCERTAIN')
        self.assertEqual(j['rows'][6]['rect'][0],.63)
        self.assertEqual(j['rows'][6]['sequence_trace']['primary_blank'],.99)
        self.assertIn('实体手元',neural.decision_source(j['final'][7]))

    def test_box_and_word_evidence_for_hidden_display(self):
        from PIL import Image
        from types import SimpleNamespace
        job,_=blank_pair()
        r=job['rows'][0]
        r['sample_times']=[r['q']+n/30 for n in range(-3,10)]
        r['sequence_trace']['letter']=[5]*13
        photos={(1,k):Image.new('RGB',(180,140),(k,0,0)) for k in range(13)}
        grade=3
        def classify(crops):
            return (np.repeat(np.eye(6)[grade:grade+1],len(crops),axis=0),)
        network=SimpleNamespace(temporal={'glyph':classify})
        good=dict(grade='GOOD',score=.87,box=[54,36,128,71])
        before=dict(grade='GOOD',score=.71,box=[140,124,180,140])
        direct={k:[good] for k in range(4,9)}
        direct[3]=[before]
        def find(net,im):
            return direct.get(im.getpixel((0,0))[0],[])
        def detect():
            return dual._letter_track(r,photos,network,find,30)
        vote,hits=detect()
        self.assertEqual((vote['grade'],vote['source'],vote['track']),('GOOD','word_track',[5,6,7]))
        self.assertEqual(len(hits),3)
        self.assertTrue(dual._strong(r,vote,job['window']))
        # A class conflict, a static overlay or one repeated timestamp must not score.
        for conflict in ({5:[dict(good,grade='GREAT')]},{5:[dict(good,ambiguous=True)]},
                         {4:[dict(good,score=.71)]},{k:[good] for k in range(10)},
                         {6:[good,dict(good,grade='GREAT')]},{5:[dict(good,box=[85,20,127,67])]}):
            with patch.dict(direct,conflict):
                self.assertIsNone(detect())
        grade=2
        self.assertIsNone(detect())
        grade=3
        with patch.dict(r,sample_times=[r['q']]*13):
            self.assertIsNone(detect())
        args=(job,[r],photos,network,{1:(-.55,.55)},30,find)
        with patch.dict(r,nearby=[{'noteId':2}]):
            dual.read_hidden_words(*args)
            self.assertEqual(job['final'][1]['grade'],'UNCERTAIN')
        dual.read_hidden_words(*args)
        self.assertEqual(job['final'][1]['grade'],'GOOD')
        self.assertEqual(job['sampling']['word_probes'],1)

    def test_readout_warning_for_low_coverage(self):
        j,_=blank_pair()
        j.update(model_id='fixture',id='fixture',pending=set(range(1,13)))
        self.assertTrue(neural.summary(j)['low_coverage'])
        j['pending'].remove(1)
        self.assertFalse(neural.summary(j)['low_coverage'])

    def test_clock_direction_needs_both_views(self):
        j,side=blank_pair()
        r,cam=j['rows'][0],side['rows'][0]
        vote=dict(side['final'][1],direction='FAST')
        for row in (r,cam):
            row['sequence_trace'].update(timing=[0,1,1,1],timing_strength=[.98]*4)
        self.assertTrue(dual._direction_agrees(r,cam,vote))
        r['sequence_trace']['timing']=[0,2,2,2]
        self.assertFalse(dual._direction_agrees(r,cam,vote))

    def test_supplemental_word_conflict_and_repeated_frames(self):
        _,cam=blank_pair()
        row=cam['rows'][0]
        v=dict(cam['final'][1],source='sequence',grade='CRITICAL_PERFECT')
        def test():
            return dual._strong(row,v,cam['window'])
        self.assertFalse(test())
        scores=np.eye(6)[[5,3,3,3]]
        dual.check_words(row,v,scores)
        self.assertFalse(test())  # repeated GOOD, even when a normal vote is confident
        v.update(box=[20,25,110,59],box_score=.89)
        self.assertFalse(test())
        v.pop('box')
        scores=np.eye(6)[[5,0,0,5]]
        dual.check_words(row,v,scores)
        self.assertTrue(test())
        row['sample_times'][2]=row['sample_times'][1]
        dual.check_words(row,v,scores)
        self.assertEqual(row['sequence_trace']['word_support'],{'CRITICAL_PERFECT':1})
        self.assertFalse(test())
        row['kind']='BREAK'
        dual.check_words(row,v,np.eye(6)[[5,1,1,1]])
        self.assertFalse(test())

    def test_failed_second_pass_is_atomic(self):
        j,cam=blank_pair()
        before=copy.deepcopy(j)
        cam['rows'][-1]['q']+=.08
        with self.assertRaises(ValueError):
            dual.merge(j,cam)
        self.assertEqual(j,before)

    def test_gates(self):
        if timeline_frames.cv2 is None:
            self.skipTest('OpenCV not available')
        from types import SimpleNamespace
        j,cam=blank_pair()
        j.update(m={},scene='dual')
        net=SimpleNamespace(temporal={'feedback':True})
        def attempt():
            dual.recover(j,{'notes':[1]},geometry(),{},net,mr,evaluate,30)
            return j['sampling']['dual_review']['state']
        def evaluate(*args):
            raise AssertionError('unexpected second inference')
        alias=dict(geometry(),ring=geometry()['capture'])
        details={}
        self.assertIsNone(dual.alignment(j,alias,mr,details))
        self.assertEqual(details['state'],'uncertain_geometry')
        with patch.object(dual,'_plane',side_effect=ValueError('unusable camera')):
            self.assertEqual(attempt(),'secondary_error')
            self.assertEqual(sum(v['grade']=='UNCERTAIN' for v in j['final'].values()),24)
        with patch.object(dual,'_plane',return_value=None):
            self.assertEqual(attempt(),'uncertain_geometry')
        with patch.object(dual,'_plane',return_value={'quad':[]}),patch.object(dual,'sync',return_value=[{'matched':True}]*2+[{'matched':False}]):
            self.assertEqual(attempt(),'unverified_sync')
            j['cancel']=True
            with self.assertRaisesRegex(ValueError,'NS_TASK_STOPPED'):
                attempt()
            j['cancel']=False
        for row in j['rows'][:8]:
            row['sequence_trace']['votes']=[.99,0,0,0,0,.01]
        self.assertEqual(attempt(),'not_needed')
        self.assertEqual(j['sampling']['dual_review']['recovered'],0)

    @unittest.skipIf(timeline_frames.cv2 is None, 'OpenCV not available')
    def test_native_dual_fixture(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'test.avi'
            make_fixture(f)
            m=core.probe(str(f))
            view=geometry()
            j,_=blank_pair()
            j.update(m=m,window=(0.,m['duration']))
            plane=dual._plane(m,view['ring'])
            self.assertIsNotNone(plane)
            checks=dual.sync(j,view,plane,mr)
            self.assertEqual(len(checks),3,checks)
            self.assertTrue(all(z['matched'] for z in checks))
            g=Path(tmp)/'unsynced.avi'
            make_fixture(g,phase=5)
            j['m']=core.probe(str(g))
            failed=dual.sync(j,view,plane,mr)
            self.assertFalse(failed[0]['matched'])

    def test_auxiliary_identity_and_clips(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            video=root/'test.avi'
            video.write_bytes(b'test source stamp')
            stamp=aux.stamp(video)
            meta=dict(method='onnx_only',mode='test',model_id=aux.JUDGE_SHA,review_id='local',
                      total=2,uncertain=[2,3],window=[1.,4.])
            p=dict(scene='dual',clip=True,model_review=meta,duration=6.,window=[1.,4.],
                   capture=geometry()['capture'],source_stamp=stamp,offset=0.,
                   notes=[dict(t=t,k=i,type='tap',len=0) for i,t in enumerate([.5,1.1,2.5,4.],1)])
            raw=dict(meta,schema='NoteScope/Inference-1',source=stamp,min_score=.8,ocr=False,
                     visual_review=False,area=p['capture'],rows=[])
            for i in (2,3):
                raw['rows'].append(dict(noteId=i,kind='TAP',position=str(i),q=p['notes'][i-1]['t'],
                                        decision=dict(grade='UNCERTAIN')))
            def save():
                (root/'review.notescope.json').write_text(json.dumps(p),'utf8')
                (root/'inference.json').write_text(json.dumps(raw),'utf8')
            save()
            seq,_,_=aux.read_project(video,root)
            self.assertEqual([item['id'] for item in seq],[2,3])
            with patch.object(aux,'status',return_value={'state':'enabled'}):
                def fake(video,p,r,seq,ids,guard):
                    self.assertEqual(ids,[1])  # no context outside the selected interval
                    yield ids,np.zeros((1,18,40,64,3),'uint8'),np.array([aux.OFFSETS])+2.5
                with patch.object(aux,'extract_batches',fake), patch.object(aux,'Network'), patch.object(aux,'decisions',return_value=[None]):
                    result=aux.assist(video,root,p)
                self.assertEqual((result['state'],result['examined'],result['changes_applied']),('complete',1,0))
                self.assertEqual(result['rows'][0]['reason'],'window_edge')
                raw['area']=geometry()['ring']
                save()
                self.assertEqual(aux.brief(aux.assist(video,root,p))['reason'],'evidence_mismatch')
                raw['area']=p['capture']
                for field,value in [('total',1),('window',[1.,4.1]),('uncertain',[2]),('source','other'),('rows',raw['rows'][1:])]:
                    with patch.dict(raw,{field:value}):
                        save()
                        with self.assertRaises(ValueError):
                            aux.read_project(video,root)
                save()
                (root/'inference.json').unlink()
                self.assertEqual(aux.brief(aux.assist(video,root,p))['reason'],'missing_inference')
                self.assertNotIn('reason',aux.brief(dict(state='skipped',reason='private text')))

    def test_long_evidence_keeps_selected_time_and_camera(self):
        import workflow
        area=geometry()['ring']
        view=geometry()
        side=dict(state='complete',area=area,quad=dual._corners(area))
        source=dict(schema='NoteScope/Inference-1',window=[0.,8.],
                    sampling=dict(source='native_pts',dual_review=side))
        for n,grade,frame in ((39,'NORMAL',14),(13,'GREAT',4),(13,'MISS',13)):
            times=[round(2+(k-(n//3))/30,6) for k in range(n)]
            old=dict(noteId=1,kind='TAP',position='1',q=2.,rect=area,times=times,
                     decision=dict(grade=grade,noteId=1,view='handcam',frame=frame,track=[frame-1,frame]),
                     sequence=dict(center=[.2,.3,22.5]),detections=[dict(frame=frame,grade=grade)])
            initial=copy.deepcopy(old)
            row=dict(i=1,kind='TAP',label='1',q=2.)
            page=workflow._review_samples(row,old,source,view)
            self.assertEqual(old,initial)
            self.assertTrue(row['native_page'])
            self.assertEqual(row['quad'],side['quad'])
            self.assertEqual(tuple(row['review_area']),tuple(area))
            self.assertEqual(row['u'],.2)
            self.assertLessEqual(len(page['times']),8)
            idx=page['decision']['frame']
            self.assertEqual(page['times'][idx-1],times[frame-1])
            self.assertEqual(page['detections'][0]['frame'],idx)
            self.assertIn(idx,page['decision']['track'])
            self.assertEqual(idx>3,grade=='MISS')
            for invalid in (dict(q=3.),dict(kind='BREAK'),dict(times=times[::-1]),
                            dict(times=times[:-1]+[float('nan')]),dict(decision=dict(old['decision'],frame=101))):
                with self.assertRaises(ValueError):
                    workflow._review_samples(row,dict(old,**invalid),source,view)
            with self.assertRaises(ValueError):
                workflow._review_samples(row,old,source,dict(view,scene='handcam'))

    @unittest.skipIf(timeline_frames.cv2 is None, 'OpenCV not available')
    def test_selected_camera_loss_survives_export(self):
        from types import SimpleNamespace
        j,cam=blank_pair()
        view=geometry()
        j.update(m=dict(fps='30'),area=view['capture'],scene='dual',id='fixture',
                 model_id='test',pending=set(),marks={},temporal_models={'feedback':'test'})
        for r in j['rows']+cam['rows']:r['a']=0.
        cam['final'][1].update(grade='GREAT',direction='FAST',effect='pink')
        cam['final'][2].update(grade='GREAT',direction='FAST',effect='green')
        cam['final'][3].update(grade='GOOD',direction='LATE',effect='green',track=[2,3])
        net=SimpleNamespace(temporal={'feedback':True})
        calls=[]
        def evaluate(job,options,network,review,fps):
            self.assertIs(network,net)
            calls.append(job['scene'])
            if job['scene']=='handcam':job.update(cam)
        p=dict(view,offset=0.,source_stamp='synthetic',notes=[
            dict(t=r['q'],len=0.,type='tap',k=int(r['label'])) for r in j['rows']])
        with patch.object(neural,'load',return_value=net),patch.object(neural,'_evaluate',evaluate), \
             patch.object(dual,'_plane',return_value={'quad':dual._corners(view['ring'])}), \
             patch.object(dual,'sync',return_value=[{'matched':True}]*3),patch.object(mr,'make_rows',return_value=cam['rows']):
            result,_=neural.run(j,{},project=p,view=view)
        self.assertEqual(calls,['dual','handcam'])
        self.assertEqual(result['sampling']['dual_review']['recovered'],22)
        self.assertEqual(result['pending_count'],2)
        self.assertEqual(result['marks'],1)
        self.assertEqual(j['area'],view['capture'])
        mark=j['marks'][1]
        self.assertEqual(mark['event']['evidence_view'],'handcam')
        self.assertEqual(mark['event']['grade'],'GREAT')
        self.assertEqual(mark['rect'],cam['rows'][0]['rect'])
        with patch.object(sight,'sig',return_value='synthetic'):
            tok=sight.bind_review(j['m'],mark['event'],mark['rect'],0,independent=True)
            try:
                p['model_review']=result
                sight.filter_events(j['m'],p,0.,11.,[dict(mark['event'],evidence_id=tok)])
                self.assertEqual((len(p['events']),p['discarded']),(1,0))
                self.assertEqual(p['events'][0]['evidence_region'],mark['rect'])
            finally:
                sight.tickets.pop(tok,None)
        with TemporaryDirectory() as tmp:
            neural.save(j,p,Path(tmp))
            raw=json.loads((Path(tmp)/'inference.json').read_text('utf8'))
            self.assertEqual(raw['rows'][0]['decision']['view'],'handcam')
            self.assertEqual(raw['rows'][1]['decision']['grade'],'UNCERTAIN')
            self.assertIn('实体手元复查',(Path(tmp)/'inference.csv').read_text('utf-8-sig'))

    @unittest.skipIf(timeline_frames.cv2 is None, 'OpenCV not available')
    def test_overlapping_native_batches(self):
        from contextlib import closing
        import cv2
        # More than three groups. Same-lane pairs straddle the group boundaries.
        size = aux.CROP_BATCH
        count = 3*size + 5
        seq = [dict(q=.5 + ((i+1)//2)*.0625, pos=str(1+((i+1)//2)%2)) for i in range(count)]
        indices = list(range(count))
        path, meta = Path('mock.mp4'), dict(width=2, height=2, duration=8.)
        pts = [i/64 for i in range(512) if i%7!=4]
        maps = {str(x+1): np.array([[[x,0]]],np.float32) for x in (0,1)}
        class Source:
            def __init__(self, n):
                self.idx=-1
                self.limit=n
                self.released=False
            def isOpened(self):return True
            def grab(self):
                self.idx+=1
                return self.idx<self.limit
            def get(self,prop):
                return 64 if prop==cv2.CAP_PROP_FPS else 1000*pts[self.idx]
            def retrieve(self):
                val=round(pts[self.idx]*64)
                return True,np.array([[[val%256,val//256,lane] for lane in (1,2)]]*2,dtype=np.uint8)
            def release(self):self.released=True
        def check(part, frames, times):
            q=np.array([seq[i]["q"] for i in part])[:,None]
            target=q+np.array(aux.OFFSETS)
            # Nearest native timestamp, with ties going to the earlier frame.
            expected=np.array(pts)[np.abs(target[:,:,None]-pts).argmin(axis=2)]
            np.testing.assert_array_equal(times,expected)
            self.assertEqual(frames.shape,(len(part),18,40,64,3))
            pixels=frames[:,:,10,18,:].astype(int)
            np.testing.assert_array_equal(pixels[:,:,0]+256*pixels[:,:,1],expected*64)
            np.testing.assert_array_equal(pixels[:,:,2],np.tile([[int(seq[i]['pos'])] for i in part],(1,18)))
        source=Source(len(pts))
        with patch.object(aux,'projection',return_value=maps),patch.object(cv2,'VideoCapture',return_value=source) as load:
            sizes=[]
            with closing(aux.extract_batches(path,meta,{},seq,indices)) as stream:
                for part,frames,times in stream:
                    check(part,frames,times)
                    sizes.append(len(part))
                    del frames, times
            self.assertEqual(sizes,[size,size,size,5])
            load.assert_called_once()
            self.assertTrue(source.released)
            self.assertEqual(list(aux.extract_batches(path,meta,{},seq,[])),[])
            with self.assertRaises(aux.VideoError):
                next(aux.extract_batches(path,meta,{},seq,[count-1,0]))
            load.assert_called_once()
            # Explicit tensor API preserves legacy caller order and duplicates.
            subset=[count-1,0,63,64,0]
            load.return_value=Source(len(pts))
            check(subset,*aux.extract(path,meta,{},seq,subset))
            self.assertTrue(load.return_value.released)
            # Both early close and errors in later batches must release the decoder.
            for mode in ('exit','cancel','truncated'):
                cap=load.return_value=Source(220 if mode=='truncated' else len(pts))
                def guard():
                    if mode=='cancel' and cap.idx>=200:raise InterruptedError()
                with closing(aux.extract_batches(path,meta,{},seq,indices,guard)) as stream:
                    first=next(stream)[0]
                    self.assertEqual(len(first),size)
                    if mode!='exit':
                        with self.assertRaises(InterruptedError if mode=='cancel' else aux.VideoError):
                            for _ in stream:pass
                self.assertTrue(cap.released)

    def test_local_decoder_option_and_legacy_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        fallback = object()
        api = SimpleNamespace(CAP_FFMPEG=7, error=RuntimeError, VideoCapture=Mock(return_value=fallback))
        self.assertIs(aux._open_video(api, "src"), fallback)
        api.VideoCapture.assert_called_once_with("src", 7)
        api.CAP_PROP_N_THREADS = 15
        for issue in (None, False, TypeError(), RuntimeError()):
            decoder = Mock()
            decoder.isOpened.return_value = issue is None
            api.VideoCapture = Mock(side_effect=[issue if isinstance(issue,Exception) else decoder, fallback])
            self.assertIs(aux._open_video(api, "src"), decoder if issue is None else fallback)
            self.assertEqual(api.VideoCapture.call_args_list[0].args, ("src", 7, [15, 2]))
            if issue is None:
                self.assertEqual(api.VideoCapture.call_count, 1)
            else:
                api.VideoCapture.assert_called_with("src", 7)
            self.assertEqual(decoder.release.call_count, int(issue is False))

    def test_late_batch_failure_never_changes_first_pass(self):
        import r8_review as r8
        j,_=blank_pair(66)
        j.update(mode_name='test',scene='handcam',window=(0.,28.),
                 m=dict(video='mock.mp4',duration=28.))
        initial=copy.deepcopy(j['final'])
        project=dict(notes=[{} for _ in j['rows']])
        profile=dict(r8=dict(state="ready"),matches_public=True)
        for exc in (aux.VideoError("truncated"),InterruptedError()):
            closed=[]
            def batches(video,area,job,seq,indices,guard):
                try:
                    assert len(indices)==66
                    rows=indices[:64]
                    times=np.array([seq[i]['q'] for i in rows])[:,None]+np.asarray(aux.OFFSETS)
                    yield rows, np.zeros((64,18,1,1,3),np.uint8),times
                    raise exc
                finally:closed.append(True)
            def vote(seq,i,readings,times,images):
                return dict(grade='GREAT',score=.99,times=times[5:7].tolist(),stages=['relay'])
            with patch.object(aux,'extract_batches',batches),patch.object(r8,'network',return_value=None), \
                 patch.object(r8,'predict',return_value=[{}]*16) as predict, patch.object(r8,'consensus',vote):
                args=(j,project,geometry(),{},profile,lambda _:False)
                if isinstance(exc,InterruptedError):
                    with self.assertRaisesRegex(ValueError,"NS_TASK_STOPPED"):r8.review(*args)
                else:
                    r8.review(*args)
                    self.assertEqual(j['sampling']['r8']['state'],'unavailable')
                    self.assertEqual(j['sampling']['r8']['applied'],0)
                self.assertEqual(predict.call_count,4)
            self.assertEqual(closed,[True])
            self.assertEqual(j["final"],initial)
            self.assertFalse(any("r8_review" in r for r in j["rows"]))

    def test_quality_is_not_a_grade(self):
        j,_=blank_pair()
        j.update(model_id='fixture',id='fixture',pending=set(range(1,25)))
        summary=neural.summary(j)
        self.assertTrue(summary['low_coverage'])
        self.assertEqual(summary['grades'],{'UNCERTAIN':24})
        self.assertEqual(summary['recognized'],0)


if __name__=='__main__':
    unittest.main()
