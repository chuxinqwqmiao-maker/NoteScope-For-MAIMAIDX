"""Small offline checks for local execution, score traces and host metering."""
import json,os,time,tempfile,uuid,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from test_model import call,review as mr
import core,focused,score_local,studio,run_usage,detector,server,session_store
from test_beta import fixture

class LocalChecks(unittest.TestCase):
    def test_stratified_source_split(self):
        labels={}
        for src,counts in [('a',[6,7,20,3,0]),('b',[4,0,0,0,0]),('c',[0,0,0,0,1])]:
            for ix,n in enumerate(counts):
                for _ in range(n):labels[len(labels)]=(None,str(ix)+' 0 0 0 0',src)
        val,train,test=studio.split_groups(labels)
        self.assertEqual(val,{'b'})
        self.assertEqual(set(train),set(range(5)))
        self.assertEqual((sum(train.values()),sum(test.values())),(37,4))
        self.assertFalse(studio.split_groups({0:(None,'0','b'),1:(None,'1','a')})[0])

    def test_local_only_conflicting_or_mismatched_results_defer(self):
        import local_review
        r=dict(i=1,q=1.,kind='TAP',label='1',rect=[.1,.2,.2,.2],a=0,times=[.96,1.06,1.155])
        p=dict(title='demo',difficulty='Master',bpm=120,offset=0,notes=[dict(t=1.,len=0,type='tap',k=1)])
        great=dict(grade='GREAT',score=.99,ocr='GREAT',ocr_score=.98,box=[45,55,135,88])
        def check(drop,signals=None):
            engine=MagicMock()
            engine.predict.side_effect=[[],signals or [great],[great]]
            j=dict(m=dict(fps='30'),area=[0,0,1,1],rows=[r],project=p,first={},signals={},marks={},why={},
                   training=False,mode_name='analyzeByAI',judge_display='auto',mode='auto',scan=dict(total=100),
                   engine=engine,local_trace=[dict(t=.5,until=1.03,value=1000000),dict(t=1.07,until=1.5,value=1000000-drop)])
            with patch.object(mr,'frames',return_value={(1,k):None for k in range(3)}):local_review.screen(j)
            return j
        self.assertEqual(local_review.count(check(200000)),1)
        self.assertEqual(local_review.count(check(50000)),0)
        self.assertEqual(local_review.count(check(200000,[great,dict(great,grade='GOOD',ocr='GOOD')])),0)

    def test_local_provider_fallback(self):
        import onnxruntime as ort
        with tempfile.TemporaryDirectory() as root:
            file=Path(root)/'fixture.onnx';fixture(file)
            creator=ort.InferenceSession
            def cpu_only(*args,**kwargs):
                if 'CUDAExecutionProvider' in kwargs['providers']:raise RuntimeError('unavailable')
                return creator(*args,**kwargs)
            with patch.object(ort,'get_available_providers',return_value=['CPUExecutionProvider','CUDAExecutionProvider']),patch.object(ort,'InferenceSession',side_effect=cpu_only),patch.dict(os.environ,NOTESCOPE_DEVICE='auto'):
                net=detector.Detector(file,ocr=False)
                self.assertEqual(net.provider,'CPUExecutionProvider')
                self.assertTrue(net.provider_warning)
                self.assertEqual(net.predict(Image.new('RGB',(180,140)))[0]['grade'],'GREAT')
            with patch.dict(os.environ,NOTESCOPE_JUDGE_MODEL=str(file)):
                job={}
                detector.attach(job,dict(pipeline='auto'))
                self.assertTrue(job['model_id'] and job['engine'].selective)
                detector.attach(job,dict(pipeline='vision'))
                self.assertIsNone(job['engine'])
                detector.attach(job,dict(pipeline='compare'))
                job['engine'].predict=MagicMock(side_effect=RuntimeError('inference failed'))
                self.assertRaises(ValueError,detector.observe,job,{(1,1):Image.new('RGB',(180,140))})

    def test_dispatch_modes(self):
        project=dict(notes=[dict(k=1,type='tap',t=0,len=0)],source_stamp='test')
        view=dict(scene='handcam',ring=[0.,0.,1.,1.],capture=None,cabinet=[0.,0.,1.,1.])
        row=dict(i=1,q=1.,label='1',kind='TAP')
        with patch.object(mr,'require'),patch.object(mr.sight,'layout',return_value=view),patch.object(mr,'make_rows',return_value=[row]),patch.object(mr,'sig'),patch.object(mr,'binding'),patch.object(mr.calibrate,'init') as init,patch.object(mr,'remember'),patch('dx_scan.attach'),patch.object(focused,'setup',return_value=({},None)):
            for mode,scan,expected in [('analyzeByAI',False,'vision'),('analyzeByAI',True,'auto'),('practice',False,'auto'),('practice',True,'auto')]:
                mr.start(dict(duration=2),project,dict(scan_id='local' if scan else None),mode)
                self.assertEqual(init.call_args.args[1]['pipeline'],expected)

    def test_score_ocr(self):
        try:import cv2
        except ImportError:self.skipTest('optional OpenCV')
        nums=[1010000,1009876,1006521,1005432,1004567,1003210,1001234]
        def frame(n):
            im=Image.new('L',(192,54))
            d=ImageDraw.Draw(im)
            for x,ch in zip(score_local.COLS,str(n)):
                d.text((x+9,28),ch,font=ImageFont.load_default(size=25),fill=240,anchor='mm')
            return np.array(im)
        pics=[frame(v) for v in nums for _ in range(4)]
        points={4*i/30:v for i,v in enumerate(nums[:-1])}
        trace=score_local.recognize(pics,points)
        self.assertEqual([z['value'] for z in trace],nums)
        self.assertFalse(score_local.recognize(pics,{}))
        self.assertRaises(ValueError,score_local.geometry,[0,0]*4)
        self.assertEqual(score_local.geometry([0,0,1,1]),[0,0,1,0,0,1,1,1])

    def test_caps_and_schema(self):
        for name,prop in [('notescope_model_read','marks'),('notescope_verify','decisions')]:
            schema=next(t for t in server.tools if t['name']==name)['inputSchema']['properties']
            self.assertTrue({'slide_shape','slide_text','stacked'}<=set(schema[prop]['items']['properties']))
        schema=next(t for t in server.tools if t['name']=='notescope_reconcile')['inputSchema']['properties']
        self.assertNotIn('continue_review',schema)
        j=dict(closed=True,limited=True,pages_sent=12,splits=32)
        self.assertRaises(ValueError,focused.reconcile,j,dict(action='next',continue_review=True))
        self.assertEqual(j['pages_sent'],12)

    def test_late_color(self):
        import dx_scan
        row=dict(at_frame=30,label='5',kind='BREAK',q=1.,dx=dict(pink=[36,37,38],yellow=[30,31,32],red_led=[35,36,37]))
        self.assertEqual(dx_scan.late_color(row),[dict(color='pink',start=36,end=38)])
        self.assertFalse(dx_scan.late_color(dict(row,nearby=[dict(q=1.1)])))
        self.assertFalse(dx_scan.late_color(dict(row,slide={})))

    def test_isolate_same_lane_conflict(self):
        def row(i,label):
            return dict(i=i,kind='BREAK',a=0,q=1.,label=label,at_frame=30,scan_start=0,
                        times=[.965,1.06,1.155],rect=[int(label)/10,.3,.2,.2])
        rows={2:row(2,'5'),3:row(3,'6')}
        old={1:dict(rect=rows[2]['rect'],rotation=0,event=dict(noteId=1,t=1.005,grade='PERFECT',direction='LATE'))}
        votes=[dict(noteId=2,grade='PERFECT',frame=2,direction='LATE',keyframe=31,effect='yellow'),
               dict(noteId=3,grade='GREAT',frame=3,direction='LATE',keyframe=39,effect='pink')]
        reasons={}
        marks,pending=mr.record(dict(marks=old,verify=True),rows,votes,[],conflicts=reasons)
        self.assertEqual(list(marks),[3])
        self.assertEqual(pending,{2})
        self.assertIn('#1',reasons[2])
        self.assertEqual(marks[3]['event']['grade'],'GREAT')
        self.assertRaises(ValueError,mr.record,dict(marks=old),rows,votes,[],conflicts={},protected={2})
        self.assertRaises(ValueError,mr.record,dict(marks=old),rows,votes,[])

    def test_local_only_double_read(self):
        import local_review
        r=dict(i=1,q=1.,kind='TAP',label='1',rect=[.1,.2,.2,.2],a=0,times=[.96,1.06,1.155])
        p=dict(title='demo',difficulty='Master',bpm=120,offset=0,notes=[dict(t=1.,len=0,type='tap',k=1)])
        word=dict(grade='GREAT',score=.99,ocr='GREAT',ocr_score=.98,box=[45,55,135,88])
        def test(training=False,drop=200000,ocr='GREAT',previous=False,style='text'):
            engine=MagicMock()
            engine.predict.side_effect=[([word] if previous else []),[word],[dict(word,ocr=ocr)]]
            j=dict(m=dict(fps='30'),area=[0,0,1,1],rows=[r],project=p,first={},signals={},marks={},why={},
                   training=training,mode_name='practice' if training else 'analyzeByAI',judge_display=style,mode='auto',scan=dict(total=100),engine=engine,
                   local_trace=[dict(t=.5,until=1.03,value=1000000),dict(t=1.07,until=1.5,value=1000000-drop)])
            with patch.object(mr,'frames',return_value={(1,k):None for k in range(3)}):local_review.screen(j)
            return j
        j=test()
        self.assertEqual(local_review.count(j),1)
        self.assertEqual(j['marks'][1]['event']['grade'],'GREAT')
        self.assertEqual(test(training=True)['screened'],1)
        for cfg in [dict(training=True),dict(drop=500000),dict(ocr='GOOD'),dict(previous=True),dict(style='fast_late')]:
            self.assertFalse(test(**cfg)['marks'])

    def test_direct_meter(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,HOME=folder,USERPROFILE=folder):
            usage=Path(folder)/'.notescope'/'usage';refs=usage/'refs';refs.mkdir(parents=True)
            task=str(uuid.uuid4());key=str(uuid.uuid4());rid=uuid.uuid4().hex
            file=usage/(key+'.json')
            data=dict(task_id=task,status='running',mode='direct',input_tokens=66,output_tokens=4,cached_input_tokens=33,child_usage_partial=True)
            file.write_text(json.dumps(data),'utf8')
            (refs/('review_id-'+rid+'.json')).write_text(json.dumps(dict(usage_id=key,time=time.time()*1000)),'utf8')
            self.assertFalse(run_usage.linked_run(dict(review_id='../invalid')))
            run=run_usage.linked_run(dict(review_id=rid))
            self.assertEqual(run_usage.snapshot(run)['status'],'partial')
            result,_=run_usage.dispatch('DSH',lambda *_:({},None),'notescope_reconcile',dict(review_id=rid,action='finish'))
            self.assertEqual(result['usage']['total_tokens'],70)
            file.write_text(json.dumps(dict(data,status='completed')),'utf8')
            self.assertFalse(run_usage.linked_run(dict(review_id=rid)))

if __name__=='__main__':unittest.main()
