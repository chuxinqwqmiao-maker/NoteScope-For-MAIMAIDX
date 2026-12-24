"""Offline test-path checks. No recordings, external services or trained weights required."""
from pathlib import Path
from unittest.mock import patch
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
        env=patch.dict(os.environ,NOTESCOPE_CHARTS=str(self.root/'shelf'),DSH_HOME=str(self.root/'home'),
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
        for name in ('ready','vision','test','task','practice','analyze_by_ai','scan','resume'):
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
        f=Path(os.environ['DSH_HOME'])/'notescope/usage'/(key+'.json')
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
