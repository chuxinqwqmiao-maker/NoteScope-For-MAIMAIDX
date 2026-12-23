"""Chart and evidence regression. No real frames or private weights required."""
import copy,json,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from test_model import call,review as mr
import core,focused,slide_review as slide,miss_review,neural,score_review,calibrate,sight,studio,server

class SlideChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        home=Path(self.temp.name)
        env=patch.dict(os.environ,NOTESCOPE_TASK_HOME=str(home/'tasks'),NOTESCOPE_LIBRARY=str(home/'lib.db'),
                       NOTESCOPE_JUDGE_MODEL=str(home/'none.onnx'))
        env.start();self.addCleanup(env.stop)
        self.chart=home/'chart.txt'
        self.chart.write_text('(120){4}1-5[4:1]*w5[4:1]*-5[4:1]b,2b-6[4:1],3w7[4:1],E','utf8')
        video=home/'test.mp4';video.write_bytes(b'local sample')
        self.meta=dict(video=str(video),width=720,height=1280,duration=5,fps='30')
        self.p,w=core.project(self.meta,str(self.chart),offset=.1)
        self.assertEqual(w,0)
        self.view=dict(scene='handcam',ring=[0.,0.,1.,1.],capture=None,cabinet=[0.,0.,1.,1.],quad=None)
        self.rows=mr.make_rows(self.meta,self.p,self.view,{})
        self.group=[r for r in self.rows if r.get('slide',{}).get('stack_ids')]
        self.ids=[r['i'] for r in self.group]

    def test_chart(self):
        self.assertEqual(len(self.rows),8)
        self.assertEqual(len(self.ids),3)
        self.assertEqual([r['slide']['branch'] for r in self.group],[1,2,3])
        self.assertEqual([r['slide']['shape'] for r in self.group],['normal','wifi','normal'])
        self.assertEqual([r['kind'] for r in self.group],['SLIDE','SLIDE','BREAK'])
        self.assertEqual(sum(r.get('slide',{}).get('shape')=='wifi' for r in self.rows),2)
        self.assertEqual(core.flatten(self.p['notes']),self.p['notes'])
        self.assertTrue(slide.same_stack(self.p,self.ids[0],self.ids[1]))
        self.assertFalse(slide.same_stack(self.p,self.ids[0],self.ids[0]))
        self.assertFalse(slide.same_stack(self.p,1,2))
        intro=[dict(i=k) for k in (21,22)]
        self.assertEqual(focused.page_ids(intro+self.group,[21,22]+self.ids),[21,22])
        self.assertEqual(focused.page_ids(self.group,self.ids),self.ids)

    def test_words(self):
        r=self.group[0]
        v=calibrate.validate(r,dict(grade='GREAT',frame=2,slide_text='TOO LATE',direction='LATE'),'fast_late')
        self.assertEqual(v['grade'],'MISS')
        self.assertNotIn('direction',v)
        self.assertEqual(calibrate.validate(r,v,'fast_late'),v)
        for word in ('FAST','LATE'):
            self.assertEqual(calibrate.validate(r,dict(grade='GREAT',frame=2,slide_text=word))['grade'],'UNCERTAIN')
            for g in ('GREAT','GOOD'):
                v=calibrate.validate(r,dict(grade=g,frame=2,slide_text=word+' '+g),'fast_late')
                self.assertEqual((v['grade'],v['direction']),(g,word))
                self.assertFalse(slide.reason(r,v,'fast_late'))
        self.assertTrue(slide.reason(r,dict(grade='GREAT',frame=2),'fast_late'))
        self.assertTrue(slide.reason(r,dict(grade='GREAT',frame=2,slide_shape='wifi'),'text'))
        for vote in (dict(grade='MISS',slide_text='TOO LATE',box=[2,2,55,50]),
                     dict(grade='GOOD',slide_text='FAST GREAT'),dict(grade='GREAT',effect='pink')):
            self.assertRaises(ValueError,calibrate.validate,r,dict(vote,frame=2))
        self.assertRaises(ValueError,calibrate.validate,self.rows[0],dict(grade='MISS',frame=2,slide_text='TOO LATE'))
        self.assertRaises(ValueError,calibrate.validate,self.rows[-1],dict(grade='GREAT',frame=2,stacked=True))

    def test_stacked_scoring(self):
        table={r['i']:r for r in self.group}
        answers=[dict(noteId=i,grade='MISS',frame=2,slide_text='TOO LATE',stacked=True) for i in self.ids]
        marks,_=mr.record(dict(marks={}),table,answers,[])
        self.assertEqual(len(marks),3)
        first=dict(self.group[0],miss_hint={'shared_with':self.ids[1:],'frames':[2]})
        self.assertFalse(miss_review.conflicts(first,answers[0],answers,{},[]))
        self.assertTrue(miss_review.conflicts(first,answers[0],[answers[0],dict(answers[1],stacked=False)],{},[]))
        self.assertRaises(ValueError,mr.record,dict(marks={}),table,[answers[0],dict(answers[1],stacked=False)],[])
        one,_=mr.record(dict(marks={}),table,[dict(answers[0],stacked=False)],[])
        self.assertEqual(len(one),1)
        p=self.p
        p.update(window=[0,5],clip=False,events=[])
        for i,m in marks.items():
            token='ticket-'+str(i)
            sight.tickets[token]=(mr.sig(self.meta),m['event']['t'],m['rect'],m['rotation'])
            p['events'].append(dict(m['event'],evidence_id=token))
        sight.filter_events(self.meta,p,0.,5.,list(p['events']))
        self.assertEqual(p['discarded'],0)
        core.enrich(p)
        self.assertTrue(all(e['direction']=='—' and e['slide_text']=='TOO LATE' for e in p['events']))
        info=core.summary(p)
        loss=2*core.cost(info,'SLIDE','MISS')[0]+core.cost(info,'BREAK','MISS')[0]
        t=self.group[0]['q']
        trace=[dict(t=0.,until=t+.02,value=1010000),dict(t=t+.06,until=t+.1,value=round((101-loss)*10000)),
               dict(t=t+.13,until=t+.2,value=round((101-loss-.01)*10000))]
        report=score_review.compare(p,101-loss,trace,'top',full=True)
        self.assertEqual(report['intervals'][0]['matched'],self.ids)
        self.assertAlmostEqual(report['known_loss'][0],loss,6)
        self.assertEqual(report['first']['at'],t+.13)

    def test_onnx_needs_distinct_tracks(self):
        rows=self.group[:2];ids=self.ids[:2]
        for r in rows:r['slide']['stack_ids']=ids
        hits=[dict(grade='MISS',score=.95,frame=f,box=box) for f in (2,3) for box in ([40,50,87,82],[93,50,140,82])]
        job=dict(rows=rows,signals={i:hits for i in ids},final={})
        neural.resolve_stacks(job,30.)
        self.assertTrue(all(v.get('stacked') for v in job['final'].values()))
        job['signals']={i:hits[::2] for i in ids}
        neural.resolve_stacks(job,30.)
        self.assertTrue(all(v['grade']=='UNCERTAIN' for v in job['final'].values()))

    def test_focus_export(self):
        token='slide-review'
        mr.verified[token]=mr.time.monotonic()
        def fake(m,area,rows):
            return {(r['i'],k):Image.new('RGB',(180,140)) for r in rows for k in range(len(r['times']))}
        with patch.object(server,'probe',return_value=self.meta),patch.object(sight,'layout',return_value=self.view),patch.object(mr,'frames',side_effect=fake),patch.object(server,'sheet',return_value=Image.new('RGB',(480,128))):
            args=dict(video=self.meta['video'],vision_id=token,scene='handcam',chart=str(self.chart),offset=.1)
            data,image=call('practice',judge_display='fast_late',note_ids=self.ids,chain=True,**args)
            self.assertTrue(image and data['state']=='verify')
            key=data['review_id'];j=mr.get(key)
            decisions=[dict(noteId=i,frame=2,grade='MISS',slide_text='TOO LATE',stacked=True) for i in self.ids]
            data,_=call('verify',review_id=key,code=j['verify_code'],decisions=decisions)
            self.assertEqual(len(j['marks']),3)
            out=Path(self.temp.name)/'out';out.mkdir()
            calibrate.save(j,dict(window=[0,5],source_stamp=j['stamp']),out)
            result=studio.report(out)
            self.assertEqual(sum(bool(r.get('slide')) for r in result['rows']),5)
            self.assertIn('TOO LATE',(out/'audit.html').read_text('utf8'))
            doc=dict(review_id=key,window=[0,5],source=j['stamp'],revision=0,decisions=[dict(noteId=self.ids[-1],grade='NORMAL')])
            self.assertEqual(studio.revise(copy.deepcopy(result),doc)[self.ids[-1]]['grade'],'NORMAL')

if __name__=='__main__':unittest.main()
