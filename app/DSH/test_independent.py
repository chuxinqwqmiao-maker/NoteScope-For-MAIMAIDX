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

    def test_installer_node_outside_parent_path(self):
        import setup_dsh
        folder=self.root/'DSH runtime'/'bin'
        folder.mkdir(parents=True)
        binary=folder/('node.exe' if os.name=='nt' else 'node')
        binary.touch()
        with patch.object(shutil,'which',return_value=None):
            self.assertEqual(setup_dsh.runtime_node([str(self.root/'absent'),str(folder)]),str(binary.resolve()))
            with self.assertRaisesRegex(ValueError,'Node.js'):setup_dsh.runtime_node([])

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
            call('chart',**self.opts,test_id=key,offset=1.1)
            blocked('chart',**self.opts,test_id=key,offset=1.)
            self.assertEqual(prep.tickets[key]['tries'],3)
            other=call('ready',video=str(self.file))[0]['test_id']
            self.file.write_bytes(b'changed')
            blocked('chart',**self.opts,test_id=other,offset=1.)
            expired=call('ready',video=str(self.file))[0]['test_id']
            prep.tickets[expired]['at']-=prep.TTL
            blocked('chart',**self.opts,test_id=expired,offset=1.)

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

    def test_local_budget_preference(self):
        import session_store as store
        base=Path(os.environ['DSH_HOME'])/'notescope'
        usage=base/'usage'
        usage.mkdir(parents=True)
        opt=base/'settings.json'
        opt.write_text('{"token_budget_enabled":false}','utf8')
        self.assertIsNone(store.default_budget('DSH'))
        self.assertIsNone(store.task_budget('DSH',None,1000000))
        self.assertEqual(store.task_budget('DSH',2400,1000000),2400)
        self.assertIsNone(store.task_budget('Codex',None))
        key=str(uuid.uuid4())
        meter=usage/(key+'.json')
        base_data=dict(status='running',task_id=key,mode='direct',token_budget=None,total_tokens=161234567)
        meter.write_text(json.dumps(base_data),'utf8')
        request=dict(video=str(self.file),usage_id=key,token_budget=1000000)
        calls=[]
        def local(name,x):
            self.assertNotIn('token_budget',x)
            calls.append(name)
            return dict(state='ok'),None
        for name in ('notescope_ready','notescope_practice','notescope_test'):
            out,_=run_usage.dispatch('DSH',local,name,request)
            self.assertEqual(out['state'],'ok')
        self.assertEqual(len(calls),3)
        self.assertEqual(out['usage']['total_tokens'],161234567)
        meter.write_text(json.dumps(dict(base_data,mode='test',token_budget=1400)),'utf8')
        result,_=run_usage.dispatch('DSH',local,'notescope_ready',request)
        self.assertTrue(result['budget_exhausted'])
        self.assertEqual(result['budget'],1400)
        self.assertEqual(len(calls),3)
        run_usage.dispatch('DSH',local,'notescope_ready',dict(video=str(self.file),token_budget=1000000))
        self.assertEqual(len(calls),4)
        opt.write_text('{}','utf8')
        self.assertIsNone(store.task_budget('DSH',None,None))
        opt.write_text('{"token_budget_enabled":true}','utf8')
        self.assertIsNone(store.default_budget('DSH'))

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
        result,_=run_usage.dispatch('DSH',reject,'notescope_chart',dict(self.opts,test_id=key2))
        self.assertTrue(result['budget_exhausted'])
        self.assertIsNone(result['usage']['input_tokens'])
        self.assertFalse((self.root/'tasks'/'dsh'/key/'pause.json').exists())

if __name__=='__main__':unittest.main(verbosity=2)
