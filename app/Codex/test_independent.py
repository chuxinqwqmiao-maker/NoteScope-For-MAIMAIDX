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
        self.song=dict(title='Demo!',id=1234,bpm=180,difficulties={'dx':[self.row],'standard':[self.row]})
        self.pages={808:41,32:27}
        self.document=('<h2 id="pagetitle">Demo!</h2><div id="wikibody">'
                       '<h2>EXPERT</h2><div>(180){4}1,E</div>'
                       '<h2>MASTER</h2><div>(180)<br>{4}1,2,3,E</div><hr>'
                       '<script>untrusted_text</script></div>')
        def fetch(url,limit):
            if url==charts.music.CAT:
                return json.dumps({'songs':[self.song]}).encode()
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
    def test_chart_source(self):
        charts,get=self.public_chart()
        schema=next(t for t in server.tools if t['name']=='notescope_chart')['inputSchema']
        self.assertNotIn('chart',schema['required'])
        self.assertTrue({'replay','difficulty','chart_type','refresh_chart','test_id'}<=schema['properties'].keys())
        a,pic=call('chart',**self.lookup)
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
            self.assertEqual(pic['type'],'image')
            get.assert_not_called()
            # Original-audio mode can acquire the chart and align in one call.
            b,_=call('chart',**dict(self.lookup,chart_type='standard'),test_id=token,scene='handcam')
            self.assertEqual(b['chart_source']['cache'],'downloaded')
            self.assertNotEqual(b['chart'],r['chart'])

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
