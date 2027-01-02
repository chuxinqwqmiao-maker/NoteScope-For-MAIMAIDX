"""Offline test-path checks. No recordings, external services or trained weights required."""
from pathlib import Path
from unittest.mock import patch
from importlib.util import find_spec
import os,json,shutil,tempfile,unittest,uuid
import numpy as np
from PIL import Image
from test_model import call,blocked
import core,server,sight,neural,run_usage,test_prep as prep

class Preparation(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        env=patch.dict(os.environ,NOTESCOPE_CHARTS=str(self.root/'shelf'),HOME=str(self.root),
                       USERPROFILE=str(self.root),DSH_HOME=str(self.root/'home'),
                       NOTESCOPE_TASK_HOME=str(self.root/'tasks'))
        env.start()
        self.addCleanup(env.stop)
        self.file=self.root/'demo.mp4'
        self.file.write_bytes(b'local-fixture')
        self.meta=dict(video=str(self.file),audio='aac',width=480,height=960,duration=24.)
        self.csv=self.root/'test.csv'
        self.csv.write_text('0,6,tap,0\n3,5,tap,0\n6,4,tap,0\n','utf8')
        self.opts=dict(video=str(self.file),chart=str(self.csv),scene='handcam')
        prep.tickets.clear()

    def test_shelf_only(self):
        sample='&title=Local Demo\n&lv_6=14.1\n&inote_5=(180){1},,E\n&inote_6=(180){1}1,2,3,E\n'
        (self.root/'private.txt').write_text(sample,'utf8')
        (self.root/'maidata_blank.txt').write_text('&inote_5=(100){8},,E','utf8')
        self.assertEqual(prep.candidates(self.meta),[])
        store=self.root/'shelf'
        store.mkdir()
        (store/'maidata_one.txt').write_text(sample,'utf8')
        (store/'bad.txt').write_bytes(b'\xff')
        found=prep.candidates(self.meta)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0]['levels'],{'6':'14.1'})
        self.assertEqual(found[0]['title'],'Local Demo')
        self.assertNotIn('inote',str(found))
        for i in range(19):(store/(str(i)+'.simai')).write_text(sample,'utf8')
        self.assertEqual(len(prep.candidates(self.meta)),8)

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_esm_installed_reader(self):
        for name in ('chart-reader.cjs','chart.js','scoring.js'):shutil.copyfile(core.HOME/name,self.root/name)
        (self.root/'package.json').write_text('{"type":"module"}','utf8')
        chart=self.root/'maidata.txt'
        chart.write_text('&title=Tiny\n&inote_5=(180){4}1,2,3,E\n&inote_6=(180){4}4,5,6,7,E\n','utf8')
        with patch.object(core,'HOME',self.root):
            project,w=core.project(self.meta,str(chart),offset=0,level=6)
            self.assertEqual((len(project['notes']),w),(4,0))
            with self.assertRaisesRegex(ValueError,'NS_CHART_LEVEL'):core.project(self.meta,str(chart),level=4)

    def test_status_waits_only_for_live_test_and_returns_progress(self):
        from unittest.mock import Mock
        import subprocess,model_review
        job='job-local'
        m=Mock()
        m.poll.return_value=None
        m.wait.side_effect=subprocess.TimeoutExpired('renderer',.01)
        (self.root/'log.txt').write_text('{"stage":"render","percent":41}\n','utf8')
        record=(m,self.root,False,None,'review-local',None)
        with patch.dict(server.jobs,{job:record}),patch.dict(model_review.sessions,{'review-local':dict(mode_name='test')}):
            out,_=server.handle('notescope_status',dict(job=job))
            m.wait.assert_called_once_with(timeout=120 if server.HOST=='DSH' else 20)
            self.assertEqual((out['job'],out['next_action'],out['percent'],out['state']),(job,'notescope_status',41,'running'))
            m.wait.reset_mock()
            server.handle('notescope_status',dict(job=job,wait_seconds=0))
            model_review.sessions['review-local']['mode_name']='practice'
            server.handle('notescope_status',dict(job=job))
            m.wait.assert_not_called()
            model_review.sessions['review-local']['mode_name']='test'
            for value in (-1,121,'10',True,1.5):
                with self.assertRaises(ValueError):server.handle('notescope_status',dict(job=job,wait_seconds=value))
            m.poll.return_value=75
            paused,_=server.handle('notescope_status',dict(job=job))
            self.assertEqual(paused['state'],'paused')
            m.wait.assert_not_called()

    def test_export_failure_keeps_checkpoint_and_never_serves_a_partial_viewer(self):
        from unittest.mock import Mock
        import session_store
        job='failed-local'
        m=Mock()
        m.poll.return_value=1
        file=self.root/'log.txt'
        file.write_text('disk full\n{"state":"done","files":["html"],"viewer":{"html":"wrong"}}\n','utf8')
        record=(m,self.root,False,'task-fixture','review-local',7)
        saved=dict(run_id=7,state='failed',saved_reviews=69,current_page=4,snapshot={'secret':True})
        with patch.dict(server.jobs,{job:record}),patch.object(session_store,'status',return_value=saved),\
             patch.object(session_store,'fail_export') as fail:
            out,pic=server.status(job)
            self.assertFalse(pic)
            self.assertEqual((out['state'],out['next_action'],out['task_id']),('failed','stop','task-fixture'))
            self.assertEqual(out['checkpoint']['saved_reviews'],69)
            self.assertFalse({'files','folder','viewer','present_args'}&set(out))
            self.assertNotIn('snapshot',out['checkpoint'])
            self.assertIn('disk full',out['error'])
            fail.assert_called_once()
            m.poll.return_value=0
            missing,_=server.status(job)
            self.assertEqual(missing['state'],'failed')
            self.assertIn('NS_EXPORT_INCOMPLETE',missing['error'])
            file.unlink()
            m.poll.return_value=17
            gone,_=server.status(job)
            self.assertIn('17',gone['error'])
            saved['run_id']=8
            self.assertNotIn('checkpoint',server.status(job)[0])
        fail.reset_mock()
        with patch.dict(server.jobs,{job:(m,self.root,True,None,None,None)}):
            out,_=server.status(job)
            self.assertEqual((out['state'],out['stage']),('failed','preview'))
        failure=server.rpc(dict(method='tools/call',params=dict(name='notescope_status',arguments={'job':'invalid-job'})))
        self.assertTrue(failure['isError'])
        message=json.loads(failure['content'][0]['text'])
        self.assertIn('invalid-job',message['message'])
        self.assertEqual(message['next_action'],'stop')
        self.assertNotIn('checkpoint',message)

    def test_verified_audio_echo(self):
        import time,music_source
        token=uuid.uuid4().hex
        self.addCleanup(music_source.verified.pop,token,None)
        plan=dict(reference=str(self.file),offset=17.0605,rate=1.,ref_from=0.,ref_to=149.056)
        music_source.verified[token]=dict(at=time.monotonic(),signature=music_source.sig(self.meta),mix=plan)
        args=dict(reference_id=token,require_music=True,audio_offset=17.0605)
        for prior in (None,dict(soundtrack=plan,params={},ref_id=token)):
            self.assertEqual(server.resolve_audio(self.meta,args,prior),plan)
            self.assertEqual(server.resolve_audio(self.meta,dict(args,ref_from=0,ref_to=149.056),prior),plan)
            for other in [dict(audio_offset=18.669),dict(ref_from=.1),dict(ref_from=False),
                          dict(audio_offset='17.0605'),dict(audio_anchors=[[1,2]])]:
                with self.assertRaises(ValueError):
                    server.resolve_audio(self.meta,dict(args,**other),prior)
        self.assertEqual(plan['offset'],17.0605)

    def test_test_parameter_recovery(self):
        test=next(t for t in server.tools if t['name']=='notescope_test')
        render=next(t for t in server.tools if t['name']=='notescope_render')
        for t in (test,render):
            props=t['inputSchema']['properties']
            self.assertEqual(props['chart_type']['enum'],['dx','standard'])
            self.assertEqual(props['note_total']['minimum'],1)
        args=dict(self.opts,offset=1,chart_type='dx',note_total=3)
        with patch.object(server,'probe',return_value=self.meta),patch.object(neural,'run') as run:
            for invalid in [dict(extra=True),dict(test_id='wrong'),dict(note_total=True),
                            dict(note_total=0),dict(chart_type='invalid'),dict(scene='unknown'),
                            dict(anchors=[[18.669,18.669]]),dict(anchors=[[0,1],[1,1]]),
                            dict(anchors=[[0,1],[2,3,4]]),dict(anchors=None)]:
                result=server.rpc(dict(method='tools/call',params=dict(name='notescope_test',arguments={**args,**invalid})))
                self.assertTrue(result['isError'])
                value=json.loads(result['content'][0]['text'])
                self.assertEqual(value['code'],'NS_TEST_ARGUMENTS')
                self.assertNotIn('review_id',value)
            with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                call('test',**dict(args,note_total=4))
            with patch.object(server,'resolve_audio',return_value=dict(identity=dict(chart_type='standard'))):
                with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                    call('test',**args)
            run.assert_not_called()

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_assisted_ring_confirmation(self):
        import cv2,button_rim,chart_source,model_review,pending_review
        from test_layout import physical_keys
        cv2.setNumThreads(1)
        mats=[physical_keys(n=n,tilt=.05,dx=147)[0] for n in range(7)]
        samples=np.stack(mats)
        # Several narrow obstructions break the contour into disconnected arcs.
        for i in range(5):samples[:,:,i::42]=222
        self.assertFalse(button_rim.recover(samples))
        meta=dict(self.meta,width=400,height=400)
        panels=[]
        def sheet(m,times,rect,width,cols):
            panels.append((list(times),rect,width,cols))
            return Image.new('RGB',(width*cols,width+22))
        with (patch.object(core,'probe',return_value=meta),patch.object(server,'probe',return_value=meta),
              patch.object(neural,'ready',return_value=dict(ready=True)) as ready,
              patch.object(sight,'frames',return_value=samples.astype('f')),
              patch.object(sight,'locate',return_value=[]),patch.object(sight,'moving_layout',return_value=None),
              patch.object(sight,'marker_fit',return_value=None),patch.object(server,'sheet',side_effect=sheet),
              patch.object(chart_source,'resolve',side_effect=AssertionError('unexpected catalog request')),
              patch.object(server.music_source,'search',return_value=dict(diagnostics=[])) as music):
            start,image=call('ready',video=str(self.file))
            self.assertEqual((start['state'],start['next_action']),('ring_review','notescope_chart'))
            self.assertFalse(start.get('stopped'))
            key=start['test_id']
            args=start['ring_args']
            self.assertEqual(args,dict(video=str(self.file),test_id=key,scene='handcam'))
            self.assertTrue(image and start['full_frame'])
            self.assertEqual((len(panels[0][0]),panels[0][1],panels[0][3]),(3,None,3))
            token=dict(video=str(self.file),test_id=key)
            replay,pic=call('chart',**token,replay='overview')
            self.assertEqual((replay['state'],pic,len(panels)),('ring_review',image,1))
            blocked('chart',**token,replay='title')
            blocked('chart',**token,title='Demo',chart_type='dx',difficulty='MASTER')
            blocked('chart',**token,identify=True)
            lookup=dict(video=str(self.file),title='Demo',chart_type='dx',difficulty='MASTER',chart=str(self.csv))
            blocked('music_search',**lookup)
            for wrong in ([0,0,1,1],[0,.1,.3,.5],[1,.1,.2,.1],[False,.15,.45,.3],[0,0,0,0],
                          [0.,0.,float('nan'),.3],'invalid',[0,1,2]):
                blocked('chart',**args,hand_ring=wrong)
            music.assert_not_called()
            coarse=[.57,.25,.43,.50]
            blocked('chart',**args,hand_ring=coarse,quad=[0,0,1,0,0,1,1,1])
            blocked('chart',**token,scene='dual',hand_ring=coarse)
            with patch.object(server,'probe',return_value=dict(meta,video=str(self.csv))):
                blocked('chart',**args,hand_ring=coarse)
            approved,pic=call('chart',**args,hand_ring=coarse)
            self.assertEqual((approved['state'],approved['test_id']),('ring_verified',key))
            self.assertEqual(approved['screening']['ring_fit']['fit'],'guided_arcs')
            final=approved['layout_args']['hand_ring']
            self.assertNotEqual(final,coarse)
            self.assertEqual(prep.bind_ring(dict(hand_ring=[round(z,3) for z in final]),
                                            prep.tickets[key])['hand_ring'],final)
            self.assertTrue(pic)
            self.assertEqual(call('chart',**token,replay='overview')[1],pic)
            call('music_search',**lookup)
            music.assert_called_once()
            blocked('chart',**self.opts,test_id=key,offset=1.,hand_ring=[.1,.2,.3,.4])
            calibrated,_=call('chart',**token,chart=str(self.csv),offset=1.)
            ready.assert_called_once()
            self.assertEqual(len(calibrated['sync_checks']),3)
            synced=prep.bind_sync(calibrated['test_args'])
            self.assertEqual(synced['hand_ring'],final)
            view=sight.layout(meta,synced)
            with patch.dict(sight._guided_fits,{},clear=True):
                self.assertEqual(sight.layout(meta,synced),view)
            blocked('test',**calibrated['test_args'],hand_ring=coarse)
            rows=[]
            for k in range(1,9):
                u,v,_=model_review.slot(dict(k=k),None)
                rows.append(dict(i=k,u=u,v=v,q=.5))
            job=dict(rows=rows,final={r['i']:dict(grade='MISS') for r in rows})
            neural.guard_clipped(job,view)
            hidden=[r['i'] for r in rows if r.get('outside_frame')]
            self.assertEqual(hidden,[2,3])
            self.assertTrue(all(job['final'][i]['grade']=='UNCERTAIN' for i in hidden))
            self.assertEqual(job['final'][6]['grade'],'MISS')
            self.assertEqual(pending_review.read_vote(job,rows[1],dict(noteId=2,grade='MISS',frames=[2,3]),None),
                             (None,'outside_frame'))
            self.file.write_bytes(b'replaced')
            self.assertFalse(sight.has_guided_fit(meta))
            blocked('chart',**token,replay='overview')
            with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):prep.bind_sync(calibrated['test_args'])

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_guided_detail_reuse(self):
        from io import BytesIO
        import button_rim
        frame=BytesIO()
        Image.new('L',(540,960)).save(frame,'PNG')
        hint=[.2,.18,.5,.3]
        other=dict(self.meta,video=str(self.csv))
        with (patch.dict(sight._arc_detail,{},clear=True),
              patch.object(sight,'frames',return_value=np.zeros((7,410,230),np.float32)),
              patch.object(sight,'frame',return_value=frame.getvalue()) as decode,
              patch.object(button_rim,'recover',return_value=[])):
            sight._arc_fits(self.meta)
            sight._arc_fits(self.meta,hint)
            self.assertEqual(decode.call_count,7)
            self.assertFalse(sight._arc_detail)
            sight._arc_fits(self.meta)
            sight._arc_fits(other,hint)
            self.assertEqual(decode.call_count,21)
            sight._arc_fits(self.meta)
            with patch.object(sight.time,'monotonic',return_value=10**15):
                sight._arc_fits(self.meta,hint)
            self.assertEqual(decode.call_count,35)

    def test_ready_chart(self):
        layout=dict(scene='handcam',ring=[.1,.2,.8,.4],capture=None)
        with (patch.object(neural,'ready',return_value={'ready':True}),
              patch.object(server,'probe',return_value=self.meta),
              patch.object(core,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}),
              patch.object(sight,'layout',return_value=layout),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))) as sheet):
            result,pic=call('ready',video=str(self.file))
            self.assertEqual(pic['type'],'image')
            key=result['test_id']
            self.assertIn('检索公开谱面',result['message'])
            self.assertEqual(len(key),32)
            self.assertIn('read_image',result['message'])
            before=sheet.call_count
            args=dict(video=str(self.file),test_id=key)
            self.assertEqual(call('chart',**args,replay='overview')[1],pic)
            self.assertEqual(sheet.call_count,before)
            blocked('chart',**args,replay='sync')
            blocked('chart',**args,replay=str(self.csv))
            blocked('chart',video=str(self.file),replay='overview')
            blocked('chart',video=str(self.file),test_id='other',replay='overview')
            blocked('chart',**self.opts)
            blocked('chart',**self.opts,offset=1,check_sync=True)
            blocked('test',**self.opts,test_id=key,offset=1)
            blocked('chart',**self.opts,test_id=key,check_sync=True)
            blocked('chart',**self.opts,test_id='unknown',offset=1)
            with patch.object(prep,'audio_offset',return_value=None):
                blocked('chart',**self.opts,test_id=key)
            with patch.object(prep,'audio_offset',return_value=dict(audio_s=1.,ambiguous=False)):
                response,pic=call('chart',**self.opts,test_id=key)
            self.assertEqual(response['offset'],1.)
            self.assertEqual(len(response['sync_checks']),3)
            self.assertTrue(response['timing_hint']['requires_confirmation'])
            self.assertEqual(len(sheet.call_args.args[1]),9)
            self.assertEqual(pic['type'],'image')
            before=sheet.call_count
            again,image=call('chart',**args,replay='sync')
            self.assertEqual((image,again['offset'],again['chart']),(pic,1.,str(self.csv)))
            self.assertEqual(sheet.call_count,before)
            for i in range(12):
                r,_=call('chart',**self.opts,test_id=key,offset=1+i/10)
                self.assertEqual(r['offset'],1+i/10)
            other=call('ready',video=str(self.file))[0]['test_id']
            self.file.write_bytes(b'changed')
            blocked('chart',**self.opts,test_id=other,offset=1.)
            blocked('chart',**args,replay='sync')
            expired=call('ready',video=str(self.file))[0]['test_id']
            prep.tickets[expired]['at']-=prep.TTL
            blocked('chart',**self.opts,test_id=expired,offset=1.)
            blocked('chart',video=str(self.file),test_id=expired,replay='overview')

    def test_portrait_opening_and_extra_gallery(self):
        with (patch.object(neural,'ready',return_value={'ready':True}),
              patch.object(server,'sheet',return_value=Image.new('RGB',(96,96))) as sheet):
            for cy,duration in ((452,136.35),(458,186.55)):
                meta=dict(self.meta,width=576,height=1280,duration=duration)
                info=dict(code='OK',layout='handcam',hand_ring=[.09,(cy-209)/1280,.82,418/1280])
                with (patch.object(core,'probe',return_value=meta),patch.object(server,'probe',return_value=meta),
                      patch.object(sight,'describe',return_value=info)):
                    sheet.reset_mock()
                    ready,_=call('ready',video=str(self.file))
                    top,full=sheet.call_args_list
                    self.assertEqual(top.args[1],[5.5,8,11.5])
                    rect=top.args[2]
                    self.assertEqual(rect,ready['song_preview']['region'])
                    self.assertEqual(rect[:3],[0,0,1])
                    self.assertGreater(rect[-1]*1280,cy+209+40)
                    self.assertEqual(full.args[1],[duration*t for t in (.22,.66,.94)])
                    self.assertIsNone(full.args[2])
                    args=dict(video=str(self.file),test_id=ready['test_id'],replay='title')
                    for bad in [dict(identify=True),dict(times=[1]),dict(region=rect),dict(offset=1),
                                dict(chart_id=11234),dict(chart_region='jp')]:
                        blocked('chart',**args,**bad)
                    self.assertEqual(sheet.call_count,2)
                    more,img=call('chart',**args)
                    self.assertEqual(more['test_id'],args['test_id'])
                    self.assertEqual(more['sample_s'],[.8,3,6.75,9.6,13.5,duration-2])
                    self.assertTrue(more['full_frame'])
                    self.assertIsNone(sheet.call_args.args[2])
                    self.assertGreaterEqual(sheet.call_args.args[3],420)
                    self.assertEqual(call('chart',**args)[1],img)
                    self.assertEqual(sheet.call_count,3)
                    prep.tickets[args['test_id']]['at']-=prep.TTL
                    blocked('chart',**args)
            for bad in [None,{},dict(hand_ring=[0,0,0,0]),dict(hand_ring=[0,0,.02,.04]),
                        dict(hand_ring=[0,.3,.9,.7]),dict(hand_ring=[0,-.2,.9,.6])]:
                self.assertIsNone(prep.title_region(meta,bad))
            self.assertIsNone(prep.title_region(dict(meta,width=1600),info))
            self.assertGreater(prep.title_region(meta,dict(info,capture=[.02,.5,.95,.28]))[-1],.78)
            for extra in (False,True):
                points=prep.title_times(dict(meta,duration=1.),extra)
                self.assertTrue(0<min(points)<max(points)<1)
                self.assertEqual(points,sorted(set(points)))

    def test_public_model_profile_is_not_a_filename_check(self):
        from types import SimpleNamespace
        import sequence_review
        net=SimpleNamespace(model_id='a'*64)
        one=neural.model_profile(net)
        self.assertEqual((one['loaded'],one['expected'],len(one['missing'])),(1,14,13))
        self.assertFalse(one['matches_public'])
        net.temporal_info={k:{'sha256':'b'*64} for k in sequence_review.SHAPES}
        full=neural.model_profile(net)
        self.assertEqual((full['loaded'],full['missing']),(14,[]))
        self.assertFalse(full['matches_public'])
        self.assertNotIn(str(self.root),str(full))

    def levels_file(self, body=None):
        path=self.root/'maidata.txt'
        path.write_text(body or ('&title=Demo!\n&lv_4=13.8\n&lv_5=14.7\n'
            '&inote_4=(180){4}1,2,3,4,E\n&inote_5=(180){4}7,8,E\n'
            '&inote_6=(180){4}4,5,6,E\n'),encoding='utf8')
        return str(path)

    def test_local_selection(self):
        import chart_source as charts
        path=self.levels_file()
        def select(**kw):
            return core.project(self.meta,path,**kw)[0]
        for label,slot,n in [('红谱',4,4),('Expert',4,4),('紫谱',5,2),('Re:MASTER',6,3)]:
            p=select(difficulty=label)
            self.assertEqual((p['difficulty'],p['inote'],len(p['notes'])),
                             (charts.music.LEVELS[slot-2],slot,n))
        for kw in ({},dict(level=5,difficulty='EXPERT'),dict(level=True),dict(level=1),
                   dict(difficulty='BASIC'),dict(level=4.0)):
            with self.assertRaisesRegex(ValueError,'NS_CHART_'):select(**kw)
        p=select(level=4)
        self.assertEqual(p['chart_level'],'13.8')
        for x,verified in ((dict(level=5),{}), (dict(difficulty='MASTER'),{}),
                           (dict(note_total=2),{}), ({},dict(difficulty='MASTER'))):
            with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                charts.check_submission(self.meta,x,p,verified)
        self.levels_file('&inote_5=(120){4},,E\n&inote_4=(120){4}3,4,E')
        self.assertEqual(select()['inote'],4)
        with self.assertRaisesRegex(ValueError,'NS_CHART_LEVEL'):select(difficulty='MASTER')
        self.levels_file('&inote_4=(120){4}1,E\n&inote_4=(120){4}2,E')
        with self.assertRaisesRegex(ValueError,'NS_CHART_LEVEL'):select(level=4)
        self.levels_file('&inote_7=(120){4}1,E')
        self.assertEqual(select(difficulty='Custom')['inote'],7)
        self.levels_file('(120){4}2,3,E')
        self.assertNotIn('inote',select(difficulty='EXPERT'))
        self.assertNotIn('inote',core.project(self.meta,str(self.csv))[0])

    def test_selection_lifecycle(self):
        import model_review
        path=self.levels_file()
        with (patch.object(neural,'ready',return_value={}),patch.object(core,'probe',return_value=self.meta),
              patch.object(server,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value=dict(code='OK',layout='handcam')),
              patch.object(sight,'layout',return_value=dict(scene='handcam',ring=[0,0,1,1])),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))),
              patch.object(prep,'audio_offset',return_value=dict(audio_s=1.,ambiguous=False)) as audio,
              patch.object(model_review,'start',side_effect=RuntimeError('before inference')) as start):
            token=call('ready',video=str(self.file))[0]['test_id']
            opts=dict(self.opts,chart=path,difficulty='红谱')
            for timing in ({},dict(offset=1.),dict(anchors=[[0,1],[2,3]])):
                answer=call('chart',test_id=token,**opts,**timing)[0]
                self.assertEqual((answer['total'],answer['level'],answer['difficulty']),(4,4,'EXPERT'))
                sync=answer['test_args']
                self.assertEqual(prep.bind_sync(sync)['level'],4)
                with self.assertRaisesRegex(ValueError,'NS_TEST_ARGUMENTS'):
                    prep.bind_sync(dict(sync,difficulty='MASTER'))
                with self.assertRaisesRegex(RuntimeError,'before inference'):call('test',**sync)
                self.assertEqual(len(start.call_args.args[1]['notes']),4)
                token=call('ready',video=str(self.file))[0]['test_id']
            self.assertEqual(len(audio.call_args.args[1]),4)
            with self.assertRaisesRegex(RuntimeError,'before inference'):
                call('test',**opts,offset=1.)
            self.assertEqual(start.call_args.args[1]['inote'],4)
            start.reset_mock()
            for extra in (dict(level=5),dict(note_total=2),dict(played_difficulty='紫谱')):
                with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                    call('test',**opts,offset=1.,**extra)
            start.assert_not_called()

    def test_bound_card_conflict(self):
        import song_match,model_review
        charts,get=self.public_chart()
        path=self.levels_file()
        with (patch.object(neural,'ready',return_value={}),patch.object(core,'probe',return_value=self.meta),
              patch.object(server,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value=dict(code='OK',layout='handcam')),
              patch.object(sight,'layout',return_value=dict(scene='handcam',ring=[0,0,1,1])),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))),
              patch.object(song_match,'_read_cards',return_value=['Demo!','EXPERT','DX EXPERT']) as read,
              patch.object(model_review,'start') as start):
            tok=call('ready',video=str(self.file))[0]['test_id']
            base=dict(video=str(self.file),test_id=tok)
            opts=dict(self.lookup,test_id=tok,scene='handcam')
            old=call('chart',**opts,offset=1.)[0]['test_args']
            found=call('chart',**base,identify=True)[0]
            self.assertEqual(found['card_hints']['difficulty'],'EXPERT')
            with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):call('test',**old)
            get.reset_mock()
            for req in (opts,dict(opts,chart=path,level=5)):
                for timing in ({},dict(offset=1.),dict(anchors=[[0,1],[2,3]])):
                    with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                        call('chart',**req,**timing)
            get.assert_not_called()
            start.assert_not_called()
            with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):prep.bind_sync(old)
            for label in ('EXPERT','Re:MASTER'):
                if label=='EXPERT':
                    rep=call('chart',**dict(opts,difficulty=label,chart=path,offset=1.))[0]
                    self.assertEqual(rep['difficulty_check']['source'],'opening_card')
                else:
                    read.return_value=['Demo!','EXPERT','MASTER']
                    call('chart',**base,identify=True)
                    rep=call('chart',**dict(opts,difficulty=label,chart=path,offset=1.))[0]
                    self.assertEqual(rep['level'],6)
            read.return_value=['Demo!','EXPERT','DX EXPERT']
            call('chart',**base,identify=True)
            answer=call('chart',**dict(opts,title='Another!',chart=self.levels_file(
                '&title=Another!\n&inote_5=(120){4}1,2,E'),offset=1.))[0]
            self.assertEqual(answer['difficulty_check']['source'],'unconfirmed')

    def test_project_difficulty_and_warp(self):
        p,_=core.project(self.meta,self.levels_file(),difficulty='EXPERT',anchors=[[0,1],[1,2.05],[3,4]])
        p.update(window=[0.,10.], review_chart=dict(difficulty='EXPERT',level='13+'))
        path=self.root/'saved.notescope.json'
        path.write_text(json.dumps(p),'utf8')
        with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
            core.project(self.meta,str(path),level=5)
        with (patch.object(neural,'ready',return_value={}),patch.object(core,'probe',return_value=self.meta),
              patch.object(server,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value=dict(code='OK',layout='handcam')),
              patch.object(sight,'layout',return_value=dict(scene='handcam',ring=[0,0,1,1])),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90)))):
            key=call('ready',video=str(self.file))[0]['test_id']
            ans=call('chart',**dict(self.opts,chart=str(path),test_id=key))[0]
            saved=prep.bind_sync(ans['test_args'])
            self.assertNotIn('offset',saved)
            self.assertEqual(saved['level'],4)
        p.pop('inote')
        old=dict(p,difficulty='')
        path.write_text(json.dumps(old),'utf8')
        self.assertEqual(core.project(self.meta,str(path))[0]['difficulty'],'EXPERT')
        p['review_chart']['difficulty']='MASTER'
        path.write_text(json.dumps(p),'utf8')
        with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):core.project(self.meta,str(path))

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_badge_requires_title_and_independent_frames(self):
        import song_match
        def sample(col=0,label='EXPERT',other=False,red=True):
            image=np.full((220,220,3),col*10,dtype='uint8')
            if red:image[88:116,40:160]=[10,20,220]
            lines=[([[60,64],[152,64],[152,80],[60,80]],'Demo!','0.97'),
                   ([[65,90],[142,90],[142,110],[65,110]],label,'0.97')]
            if other:lines.append((lines[1][0],'MASTER',.95))
            return song_match._card(image,lines,[0,0,1,1],col)
        self.assertFalse(sample(other=True))
        self.assertFalse(sample(red=False))
        for second,expected in [(sample(),None),(sample(1),'EXPERT'),(sample(1,'Re:MASTER'),None)]:
            item=dict(card_box=[0,0,1,1])
            with patch.object(song_match,'_read_cards',return_value=[
                    dict(words=[],card=sample()),dict(words=[],card=second)]):
                self.assertEqual(song_match.badge_check(item,'Demo!','dx','EXPERT'),expected)
                self.assertIsNone(song_match.badge_check(item,'Other','dx','MASTER'))
                if expected:
                    with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                        song_match.badge_check(item,'Demo!','dx','MASTER')

    def test_card_cache_is_bound_to_this_ticket_and_these_images(self):
        import song_match
        image=lambda v:server.picture(Image.new('RGB',(50,50),(v,0,0)))
        item=dict(overview=image(40),card_box=[0,0,1,1],opening_height=32)
        query=lambda data:song_match._queries(data,lambda msg:None)
        row=dict(words=['Example','EXPERT'],card=None)
        with patch.object(song_match,'_read_cards',return_value=[row]) as reader:
            self.assertIsNone(song_match.badge_check(item,'Example','dx','MASTER'))
            names,_,hints=query(item)
            self.assertEqual((names,hints),(['Example'],dict(difficulty='EXPERT')))
            names.clear()
            hints.clear()
            self.assertEqual(query(item),(['Example'],'read',dict(difficulty='EXPERT')))
            self.assertEqual(reader.call_count,1)
            self.assertEqual(query(dict(item))[1],'read')
            self.assertEqual(reader.call_count,2)
            item['badge_proof']=[('example','EXPERT','dx')]
            with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                song_match.badge_check(item,'Example','dx','MASTER')
            item['title']=image(92)
            reader.return_value=[dict(words=['Second','MASTER'],card=None)]
            self.assertIsNone(song_match.badge_check(item,'Example','dx','MASTER'))
            self.assertEqual(query(item),(['Second'],'read',dict(difficulty='MASTER')))
            self.assertEqual(reader.call_count,3)
            item['title']['data']=image(130)['data']
            query(item)
            item['overview']=image(188)
            query(item)
            item['card_box'][0]=.02
            query(item)
            item['opening_height']=28
            query(item)
            self.assertEqual(reader.call_count,7)

    def test_badge_timeout_does_not_repeat_but_identify_can_retry(self):
        import song_match,subprocess
        item=dict(overview=server.picture(Image.new('RGB',(50,50))),card_box=[0,0,1,1])
        query=lambda:song_match._queries(item,lambda msg:None)
        badge=lambda:song_match.badge_check(item,'Example','dx','MASTER')
        with patch.object(song_match,'_read_cards',side_effect=[
                subprocess.TimeoutExpired('reader',30),ImportError,[],[dict(words=['EXPERT'])],
                [dict(words=['Example'])]]) as read:
            self.assertIsNone(badge())
            self.assertIsNone(badge())
            self.assertEqual(read.call_count,1)
            self.assertEqual(query()[1],'unavailable')
            self.assertEqual(query()[1],'empty')
            self.assertEqual(query()[1],'empty')
            self.assertEqual(query(),(['Example'],'read',{}))
            self.assertEqual(query(),(['Example'],'read',{}))
            self.assertEqual(read.call_count,5)

    def test_played_difficulty_scope(self):
        for tool in server.tools:
            self.assertEqual('played_difficulty' in tool['inputSchema']['properties'],
                             tool['name'] in ('notescope_chart','notescope_test'),tool['name'])

    def test_generic_block_is_not_a_rank(self):
        import chart_source as charts
        one=self.levels_file('&title=Fixture\n&lv_1=12+\n&inote_1=(120){4}1,2,3,E\n')
        for args,rank in [({},''), (dict(level=5),''), (dict(level=1),''),
                          (dict(difficulty='EXPERT'),'EXPERT'),
                          (dict(difficulty='红谱',level=1),'EXPERT')]:
            p,w=core.project(self.meta,one,offset=0,**args)
            bound=charts.bind_selection(args,p)
            self.assertEqual((p['inote'],bound['level'],p['difficulty'],p['chart_level'],len(p['notes']),w),
                             (1,1,rank,'12+',3,0))
            if rank:
                with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                    charts.check_submission(self.meta,dict(args,chart=one),p,dict(difficulty='MASTER'))
        for args in (dict(level=8),dict(level=5,difficulty='EXPERT')):
            with self.assertRaisesRegex(ValueError,'NS_CHART_'):core.project(self.meta,one,**args)
        self.levels_file('&inote_1=(120){4}3,E\n&inote_4=(120){4}4,5,E\n')
        self.assertEqual(core.project(self.meta,one,difficulty='EXPERT')[0]['inote'],4)
        with self.assertRaisesRegex(ValueError,'NS_CHART_'):
            core.project(self.meta,one,level=1,difficulty='EXPERT')
        self.levels_file('&inote_5=(120){4},||unused 1234 &inote_6=6,E\n,E\n&inote_4=(120){4}4,5,E\n')
        self.assertEqual(core.project(self.meta,one)[0]['inote'],4)
        for args in (dict(level=5),dict(difficulty='MASTER'),dict(level=6,difficulty='Re:MASTER')):
            with self.assertRaisesRegex(ValueError,'NS_CHART_LEVEL'):core.project(self.meta,one,**args)
        for path in (self.levels_file('(120){4}3,4,E'), str(self.csv)):
            opts=dict(chart=path,difficulty='EXPERT')
            p,_=core.project(self.meta,**opts)
            self.assertNotIn('level',charts.bind_selection(opts,p))

    @staticmethod
    def badge_frame(col, words, *, rank='EXPERT', score=.98, frame=None, at=0, width=68):
        import song_match
        data=np.full((240,240,3),10*(col if frame is None else frame),dtype=np.uint8)
        data[65:98,47:193]=[10,20,210] if rank.endswith('EXPERT') else [196,10,127]
        def line(x,y,w,h,name,conf):
            return [[x,y],[x+w,y],[x+w,y+h],[x,y+h]],name,conf
        lines=[line(55,70,130,23,rank,.99)]
        dx=width//len(words)
        for i,word in enumerate(words):
            lines.append(line(120-width//2+i*dx+at,115,dx-1,22,word,score))
        card=song_match._card(data,lines,[0,0,1,1],col)
        return dict(words=[rank,*words],card=card)

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_separate_title_boxes_and_incomplete_badges(self):
        import song_match
        def compare(rows, title='系ぎて', rank='MASTER', confirmed=False):
            item=dict(card_box=[0,0,1,1])
            with patch.object(song_match,'_read_cards',return_value=rows) as reader:
                result=song_match.badge_check(item,title,'dx',rank,confirmed=confirmed)
                self.assertEqual(result,song_match.badge_check(item,title,'dx',rank,confirmed=confirmed))
                self.assertEqual(reader.call_count,1)
                return result
        frame=self.badge_frame
        split=[frame(0,['系','ぎ','て']),frame(1,['系ぎ','て'])]
        self.assertEqual(compare(split,rank='EXPERT'),'EXPERT')
        with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):compare(split)
        self.assertIsNone(compare(split,'系ぎ'))
        self.assertIsNone(compare([frame(i,['Orbit','Plus']) for i in range(3)],'Orbit'))
        one=[frame(i,['系']) for i in range(3)]
        two=[frame(i,['系ぎ']) for i in range(2)]
        for rows in (one,two):
            with self.assertRaisesRegex(ValueError,'部分文字'):compare(rows)
            self.assertIsNone(compare(rows,rank='EXPERT'))
            self.assertIsNone(compare(rows,confirmed=True))
            self.assertIsNone(compare(rows,'星ぎて'))
        for rows in (one[:2], one[:2]+[frame(2,['系'],frame=1)], [frame(i,['系'],width=22) for i in range(3)],
                     [frame(i,['系'],score=.83) for i in range(3)], [frame(i,['ぎ']) for i in range(3)],
                     [frame(i,['系ぎ'],rank='ST EXPERT') for i in range(3)],
                     [frame(0,['系ぎて']),frame(1,['系ぎて'],at=42)]):
            self.assertIsNone(compare(rows))
        self.assertIsNone(compare(one,'系統'))
        self.assertIsNone(compare(two,'系ぎて外伝'))
        mixed=split+[frame(2,['系ぎて'],rank='MASTER')]
        with self.assertRaisesRegex(ValueError,'不同难度徽标'):compare(mixed)
        self.assertIsNone(compare(mixed,confirmed=True))

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_partial_badge_guards_ticket_and_direct_test(self):
        import song_match,model_review
        charts,get=self.public_chart()
        video=str(self.file)
        info=dict(code='OK',layout='handcam',hand_ring=[0.,0.,1.,1.])
        path=self.levels_file('&title=系ぎて\n&inote_4=(180){4}1,2,3,4,E\n&inote_5=(180){4}7,8,E')
        opts=dict(video=video,title='系ぎて',scene='handcam',chart_type='dx',difficulty='MASTER',offset=1.)
        cards=[self.badge_frame(i,['系']) for i in range(3)]
        with (patch.object(neural,'ready',return_value={}),patch.object(core,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value=info),patch.object(sight,'layout',return_value=dict(scene='handcam',ring=info['hand_ring'])),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))),
              patch.object(prep,'overview',return_value=Image.new('RGB',(1260,720))),
              patch.object(song_match,'_read_cards',return_value=cards) as reader,
              patch.object(model_review,'start') as start):
            key=call('ready',video=video)[0]['test_id']
            for extra in (dict(chart_region='jp'),dict(chart=path)):
                with self.assertRaisesRegex(ValueError,'部分文字'):
                    call('chart',**opts,test_id=key,**extra)
            self.assertFalse(prep.tickets[key].get('sync_id'))
            get.assert_not_called()
            self.assertEqual(reader.call_count,1)
            with self.assertRaisesRegex(ValueError,'部分文字'):call('test',**opts,chart=path)
            self.assertEqual(reader.call_count,2)
            ans=call('chart',video=video,scene='handcam',chart=path,played_difficulty='红谱',test_id=key,offset=1.)[0]
            self.assertEqual((ans['level'],ans['total'],ans['difficulty_check']['source']),(4,4,'player'))
            saved=prep.bind_sync(ans['test_args'])
            self.assertEqual((saved['title'],saved['difficulty'],saved['played_difficulty']),('系ぎて','EXPERT','红谱'))
            item=prep.tickets[key]
            item['badge_proof']=[('系ぎて','MASTER','dx')]
            for tool,params in (('chart',dict(video=video,test_id=key,replay='sync')),('test',ans['test_args'])):
                with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):call(tool,**params)
            self.assertEqual(reader.call_count,2)
            start.assert_not_called()
            get.assert_not_called()


    def public_chart(self):
        import chart_source as charts
        self.lookup=dict(video=str(self.file),title='Demo!',chart_type='dx',difficulty='MASTER')
        self.row=dict(difficulty=3,level='14+',notes={'tap':3,'hold':0,'slide':0,'touch':0,'break':0,'total':3})
        self.song=dict(title='Demo!',artist='Test',id=1234,bpm=180,difficulties={'dx':[self.row],'standard':[self.row]})
        self.cn=[self.song]
        self.sega=[dict(title='Demo!',artist='Test',sort='9888',dx_lev_mas='14+',lev_mas='14+')]
        self.sheet=dict(type='dx',difficulty='master',level='14+',internalLevel='14.7',
                        regions={'jp':True},isSpecial=False,noteCounts=dict(self.row['notes']))
        self.jp=[dict(title='Demo!',artist='Test',bpm=180,sheets=[self.sheet])]
        self.pages={808:41,32:27}
        self.document=('<h2 id="pagetitle">Demo!</h2><div id="wikibody">'
                       '<h2>EXPERT</h2><div>(180){4}1,E</div>'
                       '<h2>MASTER</h2><div>(180)<br>{4}1,2,3,E</div><hr>'
                       '<script>untrusted_text</script></div>')
        def fetch(url,limit):
            if url==charts.music.CAT:
                return json.dumps({'songs':self.cn}).encode()
            if url in (charts.WMC.format(11234),charts.WMC.format(1234)):
                raise OSError('backup unavailable')
            if url==charts.JP_SONGS:
                return json.dumps(self.sega).encode()
            if url==charts.JP_CHARTS:
                return json.dumps({'songs':self.jp}).encode()
            for idx,page in self.pages.items():
                if url==charts.PAGE.format(idx):
                    return (f'<div id="wikibody"><a href="https://invalid.example/simai/pages/13.html">Demo!</a>'
                            f'<a href="//w.atwiki.jp/simai/pages/{page}.html">Demo!</a>'
                            f'<a href="//w.atwiki.jp/simai/pages/{page}.html#MASTER">14+</a></div>').encode()
                if url==charts.PAGE.format(page):return self.document.encode()
            raise AssertionError(url)
        for patcher in (patch.object(server,'probe',return_value=self.meta),
                        patch.object(charts.music,'cache',None),
                        patch.object(charts,'_indexes',{})):
            patcher.start()
            self.addCleanup(patcher.stop)
        get=patch.object(charts.music,'get',side_effect=fetch)
        self.addCleanup(get.stop)
        return charts,get.start()

    def test_short_titles_and_numeric_titles_need_evidence(self):
        import song_match
        charts,get=self.public_chart()
        with patch.object(song_match,'_read_cards') as read:
            read.return_value=['DX','TRACK 2','39','竹','ロキ','怒槌','EXPERT']
            names,status,hints=song_match._queries({},lambda s:None)
            self.assertEqual((set(names),status,hints),({'ロキ','怒槌'},'read',{'difficulty':'EXPERT'}))
            read.return_value+=['39','竹','DX EXPERT']
            names,status,hints=song_match._queries({},lambda s:None)
            self.assertEqual(set(names),{'ロキ','怒槌','39','竹'})
            self.assertEqual(hints,{'difficulty':'EXPERT','chart_type':'dx'})
            self.assertEqual(song_match._rank(('39','39'),'39'),4)
            self.assertEqual(song_match._rank(('39','39'),'39!'),0)
            self.assertEqual(song_match._rank(('x','x'),'[X]'),0)
            read.return_value=['ST MASTER','DX','ロキ']
            self.assertEqual(song_match._queries({},lambda s:None)[2],
                             {'chart_type':'standard','difficulty':'MASTER'})
        get.assert_not_called()

    def test_short_score_fix_is_scoped_to_legacy_decoder_only(self):
        import song_match
        from types import SimpleNamespace
        class Decoder:
            def __init__(self, extra):self.extra=extra
            def decode(self,*args,**kwargs):return [('a',1/(1+self.extra))]
            def __call__(self,preds):
                return [('竹',.96/(1+self.extra)),('45',1.64/(2+self.extra)),('',0)]
        rec=SimpleNamespace(postprocess_op=Decoder(1))
        reader=SimpleNamespace(text_recognizer=rec)
        song_match._fix_short_scores(reader)
        preds=np.eye(3)[[[0,1,1,0],[2,0,2,0],[0,0,0,0]]]
        unpack=rec.postprocess_op
        scores=[r[1] for r in unpack(preds)]
        np.testing.assert_allclose(scores,[.96,.82,0.])
        song_match._fix_short_scores(reader)
        self.assertIs(rec.postprocess_op,unpack)
        rec.postprocess_op=current=Decoder(0)
        song_match._fix_short_scores(reader)
        self.assertIs(rec.postprocess_op,current)
        song_match._fix_short_scores(object())

    def test_multilingual_card_weights_are_local_and_verified(self):
        import song_match,hashlib
        dest=self.root/'tasks'/'card-reader'/song_match.CARD_FILE
        self.assertEqual(song_match._card_model(),(None,'absent'))
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(b'broken')
        self.assertEqual(song_match._card_model(),(None,'invalid'))
        h=hashlib.sha256(b'public').hexdigest()
        with patch.object(song_match,'CARD_BYTES',6),patch.object(song_match,'CARD_HASH',h):
            self.assertEqual(song_match._card_model(),(None,'invalid'))
            dest.write_bytes(b'public')
            self.assertEqual(song_match._card_model(),(str(dest),'verified'))
            status=call('info')[0]['song_lookup']
            self.assertEqual((status['multilingual_weights'],status['card_reader_revision']),('verified',2))
            self.assertNotIn(dest.name,str(status))

    @unittest.skipUnless(find_spec('cv2'),'optional OpenCV')
    def test_small_card_retries_are_bounded_and_never_cross_frames(self):
        from unittest.mock import Mock
        import song_match
        reader=Mock()
        f=np.zeros((180,900,3),np.uint8)
        reader.get_crop_img_list.return_value=[f[18:34,22:230]]
        reader.text_recognizer.return_value=([('文字認識試験用',.94)],0.)
        def line(x,title='文字認',conf=.83):
            return [[[x,20],[x+185,20],[x+185,36],[x,36]],title,conf]
        data=[line(150),line(0,'Latent'),line(20,conf=.995)]
        self.assertEqual(list(song_match._reread_small(reader,f,data)),[])
        reader.text_recognizer.assert_not_called()
        data=[line(22)]*8
        self.assertEqual(len(list(song_match._reread_small(reader,f,data))),3)
        self.assertEqual(reader.text_recognizer.call_count,3)
        reader.text_recognizer.return_value=([('別曲名候補',.99)],0.)
        self.assertFalse(list(song_match._reread_small(reader,f,[line(22)])))
        reader.text_recognizer.return_value=([('文字認識試験用',.8)],0.)
        self.assertFalse(list(song_match._reread_small(reader,f,[line(22)])))

    def test_kana_and_long_omissions_only_suggest_candidates(self):
        import song_match
        cn=[dict(title='へべれけジャンキー',id=4321,difficulties={'dx':[dict(difficulty=3)]})]
        heard='ヘベれけジャンキー'
        hits=list(song_match._matches(cn,[(heard,heard)],'dx','MASTER','cn',None))
        self.assertEqual(hits[0][1]['match'],'similar')
        self.assertNotEqual(song_match.charts.normalized(heard),
                            song_match.charts.normalized(cn[0]['title']))
        long='恋の氷結おてんば湯けむりチルノ温泉'
        heard='恋の結てば湯けむル温泉'
        self.assertTrue(0 < song_match._rank((heard,heard),long) < .82)
        for miss in ('恋の結てば湯けむル温風','恋の結湯ばてけむル温泉','恋の湯泉'):
            self.assertEqual(song_match._rank((miss,miss),long),0)
        self.assertEqual(song_match._rank(('abcdefghi','abcdefghi'),'abCDGReFGklhi'),0)

    def test_player_short_cjk_fragment_does_not_enable_short_ocr_matches(self):
        import song_match
        self.assertEqual(song_match._rank(('六兆','六兆'),'六兆年と一夜物語'),0)
        self.assertEqual(song_match._rank(('六兆','六兆'),'六兆年と一夜物語',from_player=True),2)
        self.assertEqual(song_match._rank(('ヤミナ','ヤミナ'),'ヤミナベ!!!!',from_player=True),2)
        self.assertEqual(song_match._rank(('夜','夜'),'夜に駆ける',from_player=True),0)
        self.assertEqual(song_match._rank(('ap','ap'),'Apollo',from_player=True),0)
        charts,get=self.public_chart()
        self.song['title']='六兆年と一夜物語'
        choices=call('chart',video=str(self.file),title='六兆',identify=True,chart_type='dx')[0]
        self.assertTrue(choices['needs_confirmation'])
        self.assertEqual(choices['song_candidates'][0]['title'],self.song['title'])
        self.assertEqual(choices['song_candidates'][0]['match'],'partial')
        self.assertFalse(charts.shelf().exists())

    def test_inexact_song_candidates_do_not_select_wrong_family_or_send_text(self):
        import song_match
        charts,get=self.public_chart()
        self.song['title']='Latent Kingdom'
        self.cn.append(dict(self.song,title='Last Kingdom',id=1235))
        args=dict(video=str(self.file),identify=True)
        for invalid in (dict(title=' \nDemo!'),dict(title=self.file.as_posix()),dict(title='https://invalid/'),
                        dict(title='Demo!',difficulty='unknown'),dict(title='Demo!',note_total=True),
                        dict(title='Demo!',chart_type='unknown'),dict(title='Demo!',offset=0),{}):
            blocked('chart',**args,**invalid)
        get.assert_not_called()
        with patch.object(charts.shutil,'which',return_value=None),patch.object(song_match,'_read_cards') as read:
            listed,pic=call('chart',**args,title='ＬＡＴＥＮＴ Kingdom',difficulty='紫谱')
            self.assertIsNone(pic)
            self.assertTrue(listed['needs_confirmation'])
            self.assertEqual([r['chart_id'] for r in listed['song_candidates']],[11234,1234])
            self.assertEqual(listed['song_candidates'][0]['levels'][0]['difficulty'],'MASTER')
            self.assertEqual(call('chart',**args,title='Latent Kingdorn',chart_type='dx')[0]['song_candidates'][0]['match'],'similar')
            self.assertEqual(call('chart',**args,title='Latent',chart_type='standard')[0]['song_candidates'][0]['chart_id'],1234)
            self.assertEqual(call('chart',**args,title='Latent Kingdom',note_total=2)[0]['song_candidates'],[])
            read.assert_not_called()
        self.assertTrue({c.args[0] for c in get.call_args_list}<={charts.music.CAT,charts.JP_SONGS})
        self.assertFalse(charts.shelf().exists())

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_complete_but_misread_title_offers_cached_corrections(self):
        charts,get=self.public_chart()
        self.song['title']='Latent Kingdom'
        self.song['difficulties'].pop('standard')
        self.sega[0]['title']='Other'
        with (patch.object(neural,'ready',return_value={'ready':True}),
              patch.object(core,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))),
              patch.object(prep,'timing') as timing,patch.object(neural,'run') as run):
            key=call('ready',video=str(self.file))[0]['test_id']
            opts=dict(self.lookup,title='Latent Kingdorn',test_id=key,scene='handcam')
            hints=call('chart',**opts)[0]
            self.assertEqual((hints['test_id'],hints['needs_confirmation'],hints['reason']),
                             (key,True,'NS_CHART_NOT_FOUND'))
            self.assertNotIn('test_args',hints)
            self.assertEqual(hints['song_candidates'][0]['title'],'Latent Kingdom')
            self.assertEqual(hints['song_candidates'][0]['match'],'similar')
            wrong=call('chart',**dict(opts,title='Latent Kingdom',chart_type='standard'))[0]
            self.assertEqual(wrong['song_candidates'][0]['chart_type'],'dx')
            self.assertEqual([r.args[0] for r in get.call_args_list],[charts.music.CAT,charts.JP_SONGS])
            self.assertFalse(charts.shelf().exists())
            timing.assert_not_called()
            run.assert_not_called()

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_title_suggestions_same_ticket_and_stale_sync(self):
        import song_match
        charts,get=self.public_chart()
        layout=dict(scene='handcam',ring=[.1,.2,.8,.4],capture=None)
        with (patch.object(neural,'ready',return_value={'ready':True}),
              patch.object(core,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}),
              patch.object(sight,'layout',return_value=layout),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))),
              patch.object(neural,'run') as run,patch.object(song_match,'_read_cards') as read):
            key=call('ready',video=str(self.file))[0]['test_id']
            args=dict(video=str(self.file),test_id=key)
            blocked('chart',video=str(self.file),test_id='bad',identify=True)
            get.assert_not_called()
            read.assert_not_called()
            read.side_effect=ImportError
            absent=call('chart',**args,identify=True)[0]
            self.assertEqual((absent['test_id'],absent['card_reader']),(key,'unavailable'))
            get.assert_not_called()
            import subprocess
            read.side_effect=subprocess.TimeoutExpired('card-reader',30,output=b'private-raw-text')
            slow=call('chart',**args,identify=True)[0]
            self.assertEqual((slow['test_id'],slow['card_reader'],slow['song_candidates']),(key,'timeout',[]))
            self.assertNotIn('private-raw-text',str(slow))
            self.assertIn('部分',slow['message'])
            self.assertEqual(call('info')[0]['song_lookup']['card_reader_timeout_s'],30)
            get.assert_not_called()
            read.side_effect=None
            read.return_value=['TRACK 02','private-username','Demo!','MASTER','DX MASTER']
            opts=call('chart',**args,identify=True)[0]
            self.assertTrue(opts['needs_confirmation'])
            self.assertEqual(opts['card_hints'],dict(chart_type='dx',difficulty='MASTER'))
            read.return_value=['Demo!','DX','EXPERT','MASTER']
            self.assertNotIn('card_hints',call('chart',**args,identify=True)[0])
            self.assertNotIn('private-username',str(opts))
            self.assertNotIn(str(self.root),str(opts))
            self.assertEqual(opts['test_id'],key)
            self.assertEqual([s['title'] for s in opts['song_candidates']],['Demo!','Demo!'])
            manual=call('chart',**args,title='Demo!',difficulty='Master')[0]
            self.assertTrue(manual['needs_confirmation'])
            self.assertEqual(manual['test_id'],key)
            self.assertFalse(charts.shelf().exists())
            confirmed=call('chart',**args,title='demo!',difficulty='master',chart_type='dx',scene='handcam',offset=1)[0]
            sync=confirmed['test_args']
            self.assertEqual(prep.bind_sync(sync)['title'],'Demo!')
            call('chart',**args,replay='title')
            self.assertEqual(call('chart',**args,replay='sync')[0]['test_args'],sync)
            blocked('chart',**args,title='Other',difficulty='Master',chart_type='dx',scene='handcam',offset=1)
            with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):prep.bind_sync(sync)
            blocked('chart',**args,replay='sync')
            self.assertEqual(call('chart',**args,title='Demo!')[0]['test_id'],key)
            run.assert_not_called()

    def second_source(self):
        charts,get=self.public_chart()
        original=get.side_effect
        self.document=self.document.replace('1,2,3','1,2')
        self.row['level_value']=14.8
        self.backup=('&title=[DX] Demo!\n&artist=Test\n&wholebpm=180\n&shortid=11234\n'
                     '&lv_5=14.8\n&inote_5=(180){4}1,2,3,E\n')
        def fetch(url,limit):
            if url in (charts.WMC.format(11234),charts.WMC.format(1234)):
                self.assertEqual(limit,1_000_000)
                return self.backup.encode()
            return original(url,limit)
        get.side_effect=fetch
        return charts,get

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_verified_secondary_source_reuses_only_bound_cache(self):
        charts,get=self.second_source()
        found=call('chart',**self.lookup)[0]
        self.assertEqual((found['chart_id'],found['provider'],found['fallback_reason']),(11234,'wmc','verification'))
        self.assertNotIn('page',found)
        self.assertEqual(found['source'],charts.WMC.format(11234))
        self.assertEqual(found['total'],3)
        self.assertEqual(get.call_args.args[0],found['source'])
        path=Path(found['chart'])
        original=path.read_bytes()
        self.assertNotIn(b'&artist=',original)
        with patch.object(charts.music,'get',side_effect=OSError) as fail:
            self.assertEqual(call('chart',**self.lookup)[0]['cache'],'hit')
            fail.assert_not_called()
            self.assertEqual(call('chart',**self.lookup,refresh_chart=True)[0]['cache'],'offline')
        local=dict(self.opts,chart=str(path),offset=0,level=5)
        for other in (dict(title='Different'),dict(difficulty='expert'),dict(chart_type='standard'),dict(note_total=2)):
            with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):call('chart',**local,**other)
        self.backup=self.backup.replace('1,2,3','1,2,3b')
        with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):call('chart',**self.lookup,refresh_chart=True)
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(list(path.parent.iterdir()),[path])
        path.write_bytes(original.replace(b'1,2,3',b'1,2,4'))
        self.assertIsNone(charts.read_cache(self.meta,path))

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_secondary_rejects_conflicts_and_wrong_blocks(self):
        charts,get=self.second_source()
        expected=charts.catalog_row(self.cn,charts.identity(self.lookup))
        numeric=charts.chart_row(charts.identity(self.lookup),'Demo!',1234,'14',180,self.row['notes'],14)
        self.assertEqual(numeric['level_value'],14.0)
        whole=self.backup.replace('14.8','14.0').encode()
        self.assertTrue(charts._wmc_body(whole,numeric,'Test'))
        del numeric['level_value']
        with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):charts._wmc_body(whole,numeric,'Test')
        for field,wrong in [('Demo!','Demo'),('[DX]','[ST]'),('Test','Someone else'),('11234','1234'),
                            ('180','190'),('14.8','14.5'),('lv_5','lv_4'),('inote_5','inote_6'),
                            (',E',',E,2,E'),(',E',''),('1,2','1&title=X,2'),('3,E','3,E\n&lv_5=14.8')]:
            with self.subTest(field=field,wrong=wrong),self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                charts._wmc_body(self.backup.replace(field,wrong).encode(),expected,'Test')
        blocked('chart',**self.lookup,note_total=2)
        self.assertNotIn(charts.WMC.format(11234),[a.args[0] for a in get.call_args_list])
        self.backup=self.backup.replace('[DX]','[ST]').replace('11234','1234')
        blocked('chart',**self.lookup)
        self.assertFalse(list(charts.shelf().rglob('*.txt')))
        found=call('chart',**dict(self.lookup,chart_type='standard'))[0]
        self.assertEqual((found['chart_id'],found['source']),(1234,charts.WMC.format(1234)))

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_id_selection_only_after_confirming_the_song(self):
        charts,get=self.second_source()
        self.cn.append(dict(self.song,id=1235,bpm=202,artist='Other'))
        with (patch.object(neural,'ready',return_value={'ready':True}),
              patch.object(core,'probe',return_value=self.meta),
              patch.object(sight,'layout',return_value=dict(scene='handcam',ring=[.1,.2,.8,.4],capture=None)),
              patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}),
              patch.object(server,'sheet',return_value=Image.new('RGB',(96,96)))):
            key=call('ready',video=str(self.file))[0]['test_id']
            opts=dict(self.lookup,test_id=key,scene='handcam')
            hints=call('chart',**opts)[0]
            self.assertEqual([(r['chart_id'],r['artist'],r['bpm']) for r in hints['song_candidates']],
                             [(11234,'Test',180),(11235,'Other',202)])
            self.assertEqual(hints['test_id'],key)
            self.assertEqual([o.args[0] for o in get.call_args_list],[charts.music.CAT])
            self.assertNotIn('test_args',hints)
            self.assertFalse(charts.shelf().exists())
            a=call('chart',**opts,chart_id=11234,offset=0)[0]
            self.assertIn('test_args',a)
            self.assertEqual(a['chart_source']['chart_id'],11234)
            self.assertEqual(a['chart_source']['provider'],'wmc')
            self.assertTrue(a['chart_source']['require_number'])
            self.assertFalse(any('atwiki' in o.args[0] for o in get.call_args_list))
            with patch.dict(prep.tickets[key],started=True):
                with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):prep.bind_sync(a['test_args'])
            blocked('chart',**opts,chart_id=11235,bpm=180,offset=0)
            with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):prep.bind_sync(a['test_args'])
        for val in (True,1234,10000,0,11234.0,'11234',11236,20000,None):
            blocked('chart',**self.lookup,chart_id=val)
        blocked('chart',**dict(self.lookup,title='Other'),chart_id=11234)
        blocked('chart',**self.lookup,identify=True,chart_id=11234)
        self.assertEqual(call('chart',**self.lookup,chart_id=11234)[0]['cache'],'hit')
        blocked('chart',**self.lookup)

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_distinct_spelling_and_nameless_selection(self):
        charts,get=self.second_source()
        self.cn.append(dict(self.song,title='De mo!',id=1235,artist='Two'))
        blocked('chart',**self.lookup)
        correct=call('chart',**self.lookup,chart_id=11234)[0]
        self.assertEqual(correct['title'],'Demo!')
        blocked('chart',**dict(self.lookup,title='De mo!'),chart_id=11234)
        self.song['title']='　'
        self.backup=self.backup.replace('[DX] Demo!', '[DX] ')
        x=dict(self.lookup,chart_id=11234)
        del x['title']
        row=call('chart',**x,refresh_chart=True)[0]
        self.assertEqual((row['provider'],row['chart_id'],row['untitled']),('wmc',11234,True))
        self.assertNotEqual(row['chart'],correct['chart'])
        self.assertEqual(call('chart',**x)[0]['cache'],'hit')
        self.assertEqual(call('chart',**x,title=row['title'])[0]['chart_id'],11234)
        self.backup=self.backup.replace('[DX] ', '[DX] Another')
        blocked('chart',**x,refresh_chart=True)

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_explicit_region_and_archive_filters(self):
        charts,get=self.second_source()
        self.backup=self.backup.replace('[DX]','[OC]')
        row=call('chart',**self.lookup)[0]
        self.assertTrue(row['archived'])
        self.assertEqual(row['region'],'cn')
        for v in ('any',False,None):blocked('chart',**self.lookup,chart_region=v)
        self.sheet['internalLevel']='14.8'
        blocked('chart',**self.lookup,chart_region='jp')
        self.document=self.document.replace('1,2,E','1,2,3,E')
        jp=call('chart',**self.lookup,chart_region='jp',chart_id=11234)[0]
        self.assertEqual((jp['region'],jp['chart_id'],jp['provider']),('jp',11234,'simai'))
        self.assertNotEqual(row['chart'],jp['chart'])
        self.assertEqual(call('chart',**self.lookup)[0]['chart'],row['chart'])
        for data,path in [(dict(chart_id=11235),row),(dict(chart_region='cn'),jp)]:
            blocked('chart',video=str(self.file),chart=path['chart'],level=5,offset=0,**data)
        self.document=self.document.replace('1,2,3,E','1,2,E')
        self.backup=self.backup.replace('14.8','14+')
        blocked('chart',**self.lookup,refresh_chart=True)
        self.song['title']='Different'
        get.reset_mock()
        blocked('chart',**self.lookup,refresh_chart=True,chart_region='cn')
        self.assertEqual({o.args[0] for o in get.call_args_list},{charts.music.CAT})

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_explicit_jp_has_independent_evidence_when_cn_offline(self):
        charts,get=self.public_chart()
        fetch=get.side_effect
        def offline(url,limit):
            if url==charts.music.CAT:raise OSError('no CN connection')
            return fetch(url,limit)
        get.side_effect=offline
        blocked('chart',**self.lookup)
        blocked('chart',**self.lookup,chart_region='cn')
        blocked('chart',**self.lookup,chart_region='jp',chart_id=11234)
        self.assertEqual({v.args[0]for v in get.call_args_list},{charts.music.CAT})
        jp=call('chart',**self.lookup,chart_region='jp')[0]
        self.assertEqual((jp['region'],jp['total'],jp['chart_id']),('jp',3,None))
        self.assertEqual([s.args[0] for s in get.call_args_list][-4:],
                         [charts.JP_SONGS,charts.JP_CHARTS,charts.PAGE.format(808),charts.PAGE.format(41)])
        self.sheet['noteCounts']['tap']=1
        blocked('chart',**self.lookup,chart_region='jp',refresh_chart=True)

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_version_index_for_missing_jp_text(self):
        charts,get=self.second_source()
        self.song.update(title='Other',id=9000)
        self.jp[0]['version']='CiRCLE PLUS'
        self.sheet['internalLevel']='14.8'
        self.backup+='&version=CiRCLE PLUS\n'
        index=charts.WMC_INDEX.format('CiRCLE%20PLUS')
        row=dict(type='DX',artist='Test',title='Demo!',shortid='011234',isOc=False,
                 version='CiRCLE PLUS',bpm=180,levels={'5':dict(raw='14.8',num=14.8)})
        listing=dict(charts=[row],page=1,pages=1,matched=1,count=1,applied={'version':row['version']})
        fetch=get.side_effect
        get.side_effect=lambda url,limit: json.dumps(listing).encode() if url==index else fetch(url,limit)
        args=dict(self.lookup,chart_region='jp')
        result=call('chart',**args)[0]
        self.assertEqual((result['region'],result['index_version'],result['chart_id'],result['provider']),
                         ('jp',row['version'],11234,'wmc'))
        self.assertEqual([s.args[0] for s in get.call_args_list],
                         [charts.music.CAT,charts.JP_SONGS,charts.JP_CHARTS,charts.PAGE.format(808),
                          charts.PAGE.format(41),index,charts.WMC.format(11234)])
        get.reset_mock()
        self.assertEqual(call('chart',**args)[0]['cache'],'hit')
        get.assert_not_called()
        original=Path(result['chart']).read_bytes()
        for obj,changes in [(listing,dict(pages=2)),(listing,dict(applied={'version':'Other'})),
                            (listing,dict(count=2,matched=2,charts=[row,row])),
                            (row,dict(shortid='000123')),(row,dict(type='ST')),(row,dict(isOc=True)),
                            (row,dict(bpm=120)),(row,dict(artist='Other')),(row,dict(version='Other')),
                            (row,dict(levels={'5':dict(raw='14.7',num=14.7)}))]:
            with self.subTest(changes=changes),patch.dict(obj,changes):
                get.reset_mock()
                blocked('chart',**args,refresh_chart=True)
                self.assertNotIn(charts.WMC.format(11234),[s.args[0] for s in get.call_args_list])
        self.backup=self.backup.replace('CiRCLE PLUS','Other')
        blocked('chart',**args,refresh_chart=True)
        self.assertEqual(original,Path(result['chart']).read_bytes())

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_blank_credit_requires_multi_level_agreement(self):
        charts,get=self.second_source()
        self.song['artist']=' '
        self.backup=self.backup.replace('artist=Test','artist=')+'&lv_2=5.0\n&lv_3=8.5\n'
        blocked('chart',**self.lookup)
        self.song['difficulties']['dx'] += [dict(difficulty=0,level_value=5),dict(difficulty=1,level_value=8.5)]
        found=call('chart',**self.lookup,refresh_chart=True)[0]
        self.assertEqual((found['chart_id'],found['total'],found['provider']),(11234,3,'wmc'))
        for k,v in [('lv_2=5.0','lv_2=6.0'),('lv_3=8.5','lv_3=8.0'),('&artist=','&missing='),
                    ('&artist=','&artist=Someone'),('14.8','14+'),('1,2,3','1,2,3b')]:
            original=self.backup
            self.backup=self.backup.replace(k,v)
            blocked('chart',**self.lookup,refresh_chart=True)
            self.backup=original

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_lookup_explains_delays_without_leaking_paths(self):
        charts,get=self.public_chart()
        with patch.object(charts.shutil,'which',return_value=None):
            error=call('info',check_chart=True)[0]
            self.assertEqual(error['code'],'NS_CHART_NODE')
            get.assert_not_called()
        # A cached file must not be discarded or re-downloaded when the
        # current client cannot invoke Node, even if an earlier one could.
        path=Path(call('chart',**self.lookup)[0]['chart'])
        original=path.read_bytes()
        get.reset_mock()
        with patch.object(charts.shutil,'which',return_value=None):
            with self.assertRaises(sight.Reject) as failure:
                call('chart',**self.lookup)
            self.assertEqual(failure.exception.code,'NS_CHART_NODE')
            get.assert_not_called()
        self.assertEqual(path.read_bytes(),original)
        self.song.update(title="World's end BLACKBOX")
        with self.assertRaisesRegex(ValueError,"World's end BLACKBOX"):
            call('chart',**dict(self.lookup,title='BLACK BOX',refresh_chart=True))
        self.assertEqual([entry.args[0] for entry in get.call_args_list],[charts.music.CAT,charts.JP_SONGS])
        self.assertEqual(path.read_bytes(),original)
        for token in ('request',0,None):
            sent=[]
            get.side_effect=OSError(str(self.file))
            meta={'progressToken':token} if token is not None else {}
            params=dict(name='notescope_info',arguments={'check_chart':True},_meta=meta)
            response=server.rpc(dict(method='tools/call',params=params),sent.append)
            data=json.loads(response['content'][0]['text'])
            self.assertEqual(data['code'],'NS_CHART_UNAVAILABLE')
            self.assertIn('maimai.lxns.net',data['message'])
            self.assertNotIn('demo.mp4',str(response)+str(sent))
            self.assertEqual(len(sent),len(data['steps']) if meta else 0)
            for i,msg in enumerate(sent,1):
                self.assertEqual(msg['method'],'notifications/progress')
                self.assertEqual(msg['params']['progressToken'],token)
                self.assertEqual(msg['params']['progress'],i)

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_diagnostic_is_separate_from_playback(self):
        charts,get=self.public_chart()
        # Give the diagnostic its fixed public title in the offline fixture.
        fetch=get.side_effect
        get.side_effect=lambda url,limit:fetch(url,limit).replace(b'Demo!',b'Trrricksters!!')
        data=call('info',check_chart=True)[0]
        self.assertTrue(data['ok'],data)
        self.assertEqual(data['total'],3)
        self.assertEqual(len(data['steps']),6)
        self.assertIsNone(charts.music.cache)
        self.assertFalse(charts._indexes)
        self.assertFalse(charts.shelf().exists())
        self.assertFalse((self.root/'tasks'/'music-facts-v1.json').exists())
        self.assertNotIn(str(self.root),str(data))

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_stalled_transport_has_deadline_no_late_writes(self):
        import threading,time
        charts,get=self.public_chart()
        release=threading.Event()
        done=threading.Event()
        fetch=get.side_effect
        def stalled(url,limit):
            try:
                release.wait(5)
                return fetch(url,limit)
            finally:
                done.set()
        get.side_effect=stalled
        started=time.monotonic()
        try:
            with patch.object(charts,'NETWORK_SECONDS',.15):
                with self.assertRaisesRegex(ValueError,'超时'):
                    call('chart',**self.lookup)
            self.assertLess(time.monotonic()-started,2.)
        finally:
            release.set()
        self.assertTrue(done.wait(2))
        self.assertFalse(charts.shelf().exists())
        self.assertIsNone(charts.music.cache)
        get.side_effect=fetch
        self.assertEqual(call('chart',**self.lookup)[0]['cache'],'downloaded')

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_chart_source(self):
        charts,get=self.public_chart()
        schema=next(t for t in server.tools if t['name']=='notescope_chart')['inputSchema']
        self.assertNotIn('chart',schema['required'])
        self.assertTrue({'replay','difficulty','chart_type','refresh_chart','test_id'}<=schema['properties'].keys())
        a,pic=call('chart',**self.lookup)
        self.assertEqual(a['region'],'cn')
        path=Path(a['chart'])
        self.assertIsNone(pic)
        self.assertEqual((a['chart_id'],a['level'],a['total'],a['cache']),(11234,5,3,'downloaded'))
        original=path.read_bytes()
        self.assertNotIn(b'untrusted_text',original)
        self.assertNotIn(b'mp4',original)
        self.assertEqual([c.args[0] for c in get.call_args_list],
                         [charts.music.CAT,charts.PAGE.format(808),charts.PAGE.format(41)])
        other,_=call('chart',**dict(self.lookup,chart_type='standard'))
        self.assertEqual((other['chart_id'],other['page']),(1234,27))
        self.assertNotEqual(other['chart'],a['chart'])
        get.reset_mock()
        hit,_=call('chart',**dict(self.lookup,title='Ｄｅｍｏ！'))
        self.assertEqual((hit['cache'],hit['chart']),('hit',a['chart']))
        blocked('chart',**self.lookup,note_total=4)
        blocked('chart',**self.lookup,bpm=160)
        blocked('chart',**self.lookup,level=6)
        blocked('chart',**dict(self.lookup,title=str(self.file)))
        blocked('chart',**dict(self.lookup,title='https://example.test/'))
        blocked('chart',**self.lookup,test_id='wrong')
        call('chart',**self.opts,offset=1.)
        get.assert_not_called()
        # A failed refresh cannot publish a conflicting chart over a verified file.
        for bad in (self.document.replace('1,2,3','1,2'),self.document.replace('Demo!','Other!'),
                    self.document.replace('1,2,3','1,2,3h[4:1]'),self.document.replace(',E',''),
                    self.document.replace('1,2,3','1,2,3&inote_5=2'),self.document.replace('MASTER','EXPERT')):
            with patch.object(self,'document',bad):
                blocked('chart',**self.lookup,refresh_chart=True)
                self.assertEqual(path.read_bytes(),original)
        # Expired cache remains usable offline only when its bytes still verify.
        os.utime(path,(1,1))
        get.side_effect=OSError('synthetic disconnect')
        self.assertEqual(call('chart',**self.lookup)[0]['cache'],'offline')
        path.write_bytes(original.replace(b'"page":41',b'"page":42'))
        blocked('chart',**self.lookup)
        path.write_bytes(original.replace(b'1,2,3',b'8,7,6'))
        blocked('chart',**self.lookup)
        self.assertFalse(list(path.parent.glob('tmp*.txt')))

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_jp_lookup_cache_and_offline_project(self):
        import recap
        charts,get=self.public_chart()
        self.assertEqual(call('info')[0]['chart_regions'],['cn','jp'])
        self.song['title']='Other'
        found,_=call('chart',**self.lookup)
        self.assertEqual([o.args[0] for o in get.call_args_list],
                         [charts.music.CAT,charts.JP_SONGS,charts.JP_CHARTS,
                          charts.PAGE.format(808),charts.PAGE.format(41)])
        self.assertEqual((found['region'],found['level_value'],found['total']),('jp',14.7,3))
        self.assertIsNone(found['song_id'])
        self.assertIsNone(found['chart_id'])  # neither SEGA sort nor wiki page
        path=Path(found['chart'])
        original=path.read_bytes()
        get.reset_mock()
        hit,_=call('chart',**dict(self.lookup,title='Ｄｅｍｏ！'))
        self.assertEqual((hit['region'],hit['cache'],hit['chart']),('jp','hit',str(path)))
        blocked('chart',**self.lookup,note_total=4)
        blocked('chart',**self.lookup,bpm=150)
        with self.assertRaisesRegex(ValueError,'Demo!'):
            call('chart',**dict(self.lookup,title='Demo'))
        project,warn=core.project(self.meta,chart=str(path),level=5)
        self.assertEqual((warn,project['bpm'],project['difficulty']),(0,180,'MASTER'))
        info=recap.chart_info(project,[dict(self.song,title='Demo!')])
        self.assertEqual((info['region'],info['chart_type'],info['level_value'],info['chart_id']),
                         ('jp','dx','14.7',None))
        get.assert_not_called()
        os.utime(path,(1,1))
        fetch=get.side_effect
        def disconnected(url,limit):
            if url==charts.JP_CHARTS:raise TimeoutError(str(self.file))
            return fetch(url,limit)
        get.side_effect=disconnected
        offline,_=call('chart',**self.lookup,refresh_chart=True)
        self.assertEqual((offline['cache'],offline['region']),('offline','jp'))
        self.assertEqual(path.read_bytes(),original)
        # Once CN gets this chart, a refresh must switch back without contacting JP.
        self.song['title']='Demo!'
        get.reset_mock()
        cn,_=call('chart',**self.lookup,refresh_chart=True)
        self.assertEqual((cn['cache'],cn['region'],cn['chart_id']),('downloaded','cn',11234))
        self.assertEqual([o.args[0] for o in get.call_args_list],
                         [charts.music.CAT,charts.PAGE.format(808),charts.PAGE.format(41)])

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_jp_missing_family_or_rank(self):
        charts,get=self.public_chart()
        del self.song['difficulties']['dx']
        dx,_=call('chart',**self.lookup)
        self.assertEqual((dx['chart_id'],dx['region']),(11234,'jp'))
        standard=dict(self.lookup,chart_type='standard')
        cn,_=call('chart',**standard)
        self.assertEqual((cn['chart_id'],cn['region']),(1234,'cn'))
        self.assertNotEqual(cn['chart'],dx['chart'])
        self.song['difficulties']['standard']=[dict(self.row,difficulty=2)]
        self.sheet.update(type='std',noteCounts=dict(self.row['notes'],touch=None))
        jp,_=call('chart',**standard,refresh_chart=True)
        self.assertEqual((jp['chart_id'],jp['region'],jp['counts']['TOUCH']),(1234,'jp',0))
        self.sega[0]['lev_remas']='14+'
        self.sheet['difficulty']='remaster'
        self.document=self.document.replace('>MASTER<','>Re:MASTER<')
        remas,_=call('chart',**dict(standard,difficulty='Re:MASTER'),refresh_chart=True)
        self.assertEqual((remas['level'],remas['region'],remas['chart_type']),(6,'jp','standard'))
        self.assertNotIn(remas['chart'],(cn['chart'],dx['chart']))

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_chart_conflicts_do_not_switch_region(self):
        charts,get=self.public_chart()
        for conflict in (dict(note_total=4),dict(bpm=155)):
            blocked('chart',**self.lookup,**conflict)
        self.cn.append(dict(self.song,id=1235))
        blocked('chart',**self.lookup,refresh_chart=True)
        self.cn.pop()
        self.row['notes']['tap']=1
        blocked('chart',**self.lookup,refresh_chart=True)
        self.assertEqual({o.args[0] for o in get.call_args_list},{charts.music.CAT})
        self.assertFalse(charts.shelf().exists())

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_jp_rejects_inconsistent_data_and_preserves_cache(self):
        charts,get=self.public_chart()
        self.song['title']='Other'
        path=Path(call('chart',**self.lookup)[0]['chart'])
        saved=path.read_bytes()
        get.reset_mock()
        for row,override in [
                (self.sega[0],{'dx_lev_mas':None}), (self.sega[0],{'artist':'Wrong'}),
                (self.sheet,{'regions':{'jp':False}}), (self.sheet,{'type':'std'}),
                (self.sheet,{'difficulty':'expert'}), (self.sheet,{'level':'14'}),
                (self.sheet,{'isSpecial':True}),
                (self.sheet,{'noteCounts':dict(self.row['notes'],touch=None)}),
                (self.sheet,{'noteCounts':dict(self.row['notes'],total=99)}),
                (self.jp[0],{'sheets':[self.sheet,self.sheet]})]:
            with self.subTest(override=override),patch.dict(row,override):
                blocked('chart',**self.lookup,refresh_chart=True)
                self.assertEqual(saved,path.read_bytes())
        self.assertFalse(any('atwiki' in o.args[0] for o in get.call_args_list))
        # Same total but different families must also fail the local parse.
        self.sheet['noteCounts'].update(tap=2,hold=1)
        with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
            call('chart',**self.lookup,refresh_chart=True)
        self.assertEqual(saved,path.read_bytes())
        get.side_effect=TimeoutError(str(self.file))
        path.write_bytes(saved.replace(b'"region":"jp"',b'"region":"cn"'))
        blocked('chart',**self.lookup)

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_jp_network_stage_and_wiki_boundaries(self):
        charts,get=self.public_chart()
        self.song['title']='Other'
        fetch=get.side_effect
        for target,domain in [(charts.JP_SONGS,'maimai.sega.jp'),(charts.JP_CHARTS,'cloudfront.net')]:
            def fail(url,limit):
                if url==target:raise TimeoutError(str(self.file))
                return fetch(url,limit)
            get.side_effect=fail
            with self.assertRaisesRegex(sight.Reject,domain) as err:
                call('chart',**self.lookup,refresh_chart=True)
            self.assertEqual(err.exception.code,'NS_CHART_UNAVAILABLE')
            self.assertNotIn(str(self.file),str(err.exception))
            self.assertFalse(charts.shelf().exists())
        get.side_effect=fetch
        for bad in ('1,2,3,','1,2,3,# イントロ,E','1,2,3,\n# &inote_5=1\nE'):
            with patch.object(self,'document',self.document.replace('1,2,3,E',bad)):
                blocked('chart',**self.lookup)
        self.document=self.document.replace('1,2,3,E','\n# イントロ\n1,2,3,').replace('<hr>','<h2>Re:MASTER</h2>')
        found,_=call('chart',**self.lookup)
        self.assertEqual((found['total'],found['region']),(3,'jp'))
        self.assertTrue(Path(found['chart']).read_bytes().endswith(b'1,2,3,E\n'))

    @unittest.skipUnless(shutil.which('node'),'requires Node.js')
    def test_chart_first_or_music_first(self):
        charts,get=self.public_chart()
        with (patch.object(neural,'ready',return_value={'ready':True}),
              patch.object(core,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}),
              patch.object(sight,'layout',return_value=dict(scene='handcam',ring=[0,0,1,1])),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))),
              patch.object(prep,'audio_offset',return_value=dict(audio_s=1.,ambiguous=False)),
              patch.object(charts.music,'lookup',return_value=[])):
            token=call('ready',video=str(self.file))[0]['test_id']
            audio,_=call('music_search',**self.lookup)
            self.assertEqual(audio['identity']['note_total'],3)
            self.assertEqual(audio['chart_source']['cache'],'downloaded')
            get.reset_mock()
            r,pic=call('chart',**self.lookup,test_id=token,scene='handcam')
            self.assertEqual((r['chart'],r['level'],r['total'],r['offset']),(audio['chart'],5,3,1.))
            self.assertEqual(r['chart_source']['cache'],'hit')
            request=r['test_args']
            self.assertEqual(set(request),{'video','sync_id'})
            self.assertNotEqual(request['sync_id'],token)
            args=prep.bind_sync(request)
            replay,_=call('chart',video=str(self.file),test_id=token,replay='sync')
            self.assertEqual(replay['test_args'],request)
            self.assertEqual((args['chart'],args['level'],args['chart_type'],args['note_total'],args['offset']),
                             (r['chart'],5,'dx',3,1.))
            self.assertNotIn('test_id',args)
            with patch.object(server,'probe',return_value=self.meta):
                with self.assertRaisesRegex(ValueError,'NS_CHART_MISMATCH'):
                    call('test',**dict({k:v for k,v in args.items() if k!='sync_id'},chart_type='standard'))
                with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):
                    call('test',**dict(request,video=str(self.csv)))
                with self.assertRaisesRegex(ValueError,'NS_TEST_ARGUMENTS'):
                    call('test',**dict(request,anchors=[[18.669,18.669]]))
                with self.assertRaisesRegex(ValueError,'NS_TEST_ARGUMENTS'):
                    call('test',**dict(request,offset=18.669))
                import model_review
                with patch.object(model_review,'start',side_effect=RuntimeError('entered ONNX')) as start:
                    with self.assertRaisesRegex(RuntimeError,'entered ONNX'):
                        call('test',**request)
                    start.assert_called_once()
                    self.assertEqual(start.call_args.args[2]['offset'],1.)
                    with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):
                        call('test',**request)
                    start.assert_called_once()
            self.assertEqual(pic['type'],'image')
            get.assert_not_called()
            # Original-audio mode can acquire the chart and align in one call.
            # CN only has DX here. JP Standard must follow the same ticket path.
            del self.song['difficulties']['standard']
            self.sheet.update(type='std',noteCounts=dict(self.row['notes'],touch=None))
            b,_=call('chart',**dict(self.lookup,chart_type='standard'),test_id=token,scene='handcam',refresh_chart=True)
            self.assertEqual(b['chart_source']['cache'],'downloaded')
            self.assertEqual(b['chart_source']['region'],'jp')
            bound=prep.bind_sync(b['test_args'])
            self.assertEqual((bound['chart_type'],bound['note_total'],bound['chart']),('standard',3,b['chart']))
            self.assertNotEqual(b['chart'],r['chart'])
            with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):
                prep.bind_sync(request)
            Path(b['chart']).write_text('edited','utf8')
            with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):
                prep.bind_sync(b['test_args'])

    def test_calibrated_multi_anchor_replay(self):
        layout=dict(scene='handcam',ring=[0,0,1,1])
        points=[[0.,1.],[3.,4.01],[6.,7.03]]
        with (patch.object(neural,'ready',return_value={'ready':True}),
              patch.object(server,'probe',return_value=self.meta),
              patch.object(core,'probe',return_value=self.meta),
              patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}),
              patch.object(sight,'layout',return_value=layout),
              patch.object(server,'sheet',return_value=Image.new('RGB',(90,90)))):
            token=call('ready',video=str(self.file))[0]['test_id']
            reply,_=call('chart',**self.opts,test_id=token,anchors=points,mirror='left-right')
            linked=prep.bind_sync(reply['test_args'])
            self.assertEqual(linked['anchors'],points)
            self.assertEqual(linked['mirror'],'left-right')
            self.assertNotIn('offset',linked)
            linked['anchors'][0][1]=99
            self.assertEqual(prep.bind_sync(reply['test_args'])['anchors'][0][1],1.)
            prep.tickets[token]['at']-=prep.TTL+1
            with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):
                prep.bind_sync(reply['test_args'])

    def test_audio_timing(self):
        rng=np.random.default_rng(535)
        times=np.r_[0,np.cumsum(rng.integers(16,54,60))/100]
        notes=[dict(t=t,type='tap',k=3,part='') for t in times]
        pcm=np.zeros(24*8000,dtype='f')
        for t in times:
            first=int(8000*(t+1.23))
            pcm[first:first+240]=rng.normal(0,.3,240)
        with patch.object(prep.audio_mix,'pcm',return_value=pcm):
            hint=prep.audio_offset(self.meta,notes)
            self.assertAlmostEqual(hint['audio_s'],1.23,delta=.035)
            self.assertFalse(hint['ambiguous'])
            self.assertIsNone(prep.audio_offset(self.meta,notes[:20]))
            self.assertIsNone(prep.audio_offset(dict(self.meta,audio=None),notes))
            self.assertIsNone(prep.audio_offset(dict(self.meta,duration=601),notes))
        with patch.object(prep.audio_mix,'pcm',return_value=np.zeros_like(pcm)):
            self.assertIsNone(prep.audio_offset(self.meta,notes))
        curves=np.eye(16)
        with patch.object(prep,'motion_peak',side_effect=[curves[4],curves[12],curves[3]]):
            prep.refine(self.meta,{},notes,hint)
        self.assertEqual(hint['agreeing_windows'],2)
        with patch.object(prep,'motion_peak',side_effect=[curves[5],curves[12],None]):
            mismatch={'audio_s':1.23}
            prep.refine(self.meta,{},notes,mismatch)
        self.assertNotIn('motion_s',mismatch)

    def test_tilt_support(self):
        arr=np.random.default_rng(10).uniform(0,250,(7,200,100)).astype('f')
        fit=dict(ring=[.2,.25,.6,.4],rim_coverage=.65,rim_error=.012,roundness=.75)
        with (patch.object(sight,'dark_regions',return_value=[(50,90,30,40)]),
              patch.object(sight,'rim_shape',return_value=fit)):
            self.assertEqual(len(list(sight.confirmed_rim(arr,None,None,self.meta))),1)
            self.assertFalse(list(sight.confirmed_rim(arr*0,None,None,self.meta)))
            self.assertFalse(list(sight.confirmed_rim(arr.transpose(0,2,1),None,None,self.meta)))
        with (patch.object(sight,'dark_regions',return_value=[(50,90,30,40)]),
              patch.object(sight,'rim_shape',side_effect=[fit,fit]+[None]*6)):
            self.assertFalse(list(sight.confirmed_rim(arr,None,None,self.meta)))

    def test_explicit_only(self):
        import session_store as store
        self.assertIsNone(store.default_budget('Codex'))
        self.assertIsNone(store.task_budget('Codex',None,1000000))
        self.assertEqual(store.task_budget('Codex',2400,1000000),2400)
        schemas={t['name']:t['inputSchema']['properties'] for t in server.tools}
        for name in ('ready','vision','test','task','scan','resume'):
            prop=schemas['notescope_'+name]['token_budget']
            self.assertNotIn('default',prop)
        for bad in (True,0,-1,999,100000001,1.2,'1200'):
            with self.assertRaises(ValueError):store.check_budget(bad)
        def send(name,**x):
            return run_usage.dispatch('Codex',lambda n,a:({'accepted':True,**a},None),'notescope_'+name,x)[0]
        high=dict(total_tokens=2373900,status='snapshot')
        with patch.object(run_usage,'snapshot',return_value=high):
            for name in ('ready','test','scan','analyze_by_ai','practice','vision'):
                r=send(name,video=str(self.file))
                self.assertTrue(r['accepted'])
                self.assertNotIn('token_budget',r)
                r=send(name,video=str(self.file),token_budget=1000000)
                self.assertTrue(r['budget_exhausted'])
                self.assertEqual(r['consumed'],2373900)
            self.assertTrue(send('test',video=str(self.file))['accepted'])
        with patch.object(run_usage,'snapshot',return_value=dict(total_tokens=1199)):
            token=uuid.uuid4().hex
            send('ready',video=str(self.file),test_id=token,token_budget=1200)
            vision=uuid.uuid4().hex
            send('vision',vision_id=vision,token_budget=1200)
            self.assertEqual(send('practice',vision_id=vision)['token_budget'],1200)
            with self.assertRaises(ValueError):send('practice',vision_id=vision,token_budget=1300)
        with patch.object(run_usage,'snapshot',return_value=dict(total_tokens=1200)):
            self.assertTrue(send('chart',test_id=token)['budget_exhausted'])
            self.assertTrue(send('practice',vision_id=vision)['budget_exhausted'])

    def test_test_budget_is_scoped_to_turn(self):
        import codex_usage
        ctx=codex_usage._Context(self.root/'synthetic',str(uuid.uuid4()),'turn1')
        def send(name,**x):
            return run_usage.dispatch('Codex',lambda n,a:({'accepted':True,**a},None),
                                      'notescope_'+name,dict(video=str(self.file),**x))[0]
        with patch.object(codex_usage,'begin',return_value=ctx) as active, \
             patch.object(codex_usage,'read',return_value=dict(total_tokens=300)) as meter:
            send('ready',test_id=uuid.uuid4().hex,token_budget=1200)
            meter.return_value=dict(total_tokens=1200)
            for action in ('chart','music_search','test'):
                self.assertTrue(send(action)['budget_exhausted'])
            active.return_value=ctx._replace(turn='turn2')
            self.assertTrue(send('test')['accepted'])
            active.return_value=ctx._replace(thread=str(uuid.uuid4()))
            self.assertTrue(send('test')['accepted'])

    def test_preparation_budget(self):
        key=str(uuid.uuid4())
        f=Path.home()/'.notescope/usage'/(key+'.json')
        f.parent.mkdir(parents=True)
        meta=dict(status='running',task_id=key,mode='test',token_budget=1200,total_tokens=1200)
        f.write_text(json.dumps(meta),'utf8')
        reject=lambda *_:self.fail('budget did not intercept preparation')
        x=dict(video=str(self.file),usage_id=key)
        result,_=run_usage.dispatch('DSH',reject,'notescope_ready',x)
        self.assertTrue(result['stopped'])
        self.assertEqual(result['budget'],1200)
        f.write_text(json.dumps(dict(meta,total_tokens=300)),'utf8')
        key2=uuid.uuid4().hex
        run_usage.dispatch('DSH',lambda *_:({'test_id':key2},None),'notescope_ready',x)
        f.write_text(json.dumps(meta),'utf8')
        for name in ('notescope_chart','notescope_music_search','notescope_music_verify'):
            result,_=run_usage.dispatch('DSH',reject,name,dict(self.opts,test_id=key2))
            self.assertTrue(result['budget_exhausted'])
        result,_=run_usage.dispatch('DSH',reject,'notescope_chart',dict(self.opts,test_id=key2,replay='overview'))
        self.assertTrue(result['budget_exhausted'])
        self.assertIsNone(result['usage']['input_tokens'])
        self.assertFalse((self.root/'tasks'/'dsh'/key/'pause.json').exists())

if __name__=='__main__':unittest.main(verbosity=2)
