"""Offline persistence and scoped-stop smoke tests using synthetic task state."""
import os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).parent
HOST='DSH' if (ROOT/'dsh').is_dir() else 'Codex'
sys.path.insert(0,str(ROOT/'plugins'/'notescope'))
if HOST=='DSH':sys.path.insert(0,str(ROOT/'dsh'))
import session_store,music_source

class TaskStoreTests(unittest.TestCase):
    def test_roundtrip_stop_resume_and_input_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            os.environ['NOTESCOPE_TASK_HOME']=temp
            video=Path(temp)/'synthetic.mp4';video.write_bytes(b'fixture')
            meta={'video':str(video),'duration':1.0}
            job={'id':'review-1','host':HOST,'mode_name':'analyzeByAI','m':meta,
                 'rows':[{'i':1,'kind':'TAP','label':'1','q':.2,'times':[.1,.2,.3],
                          'rect':[.1,.1,.2,.2],'a':0}],
                 'at':0,'marks':{},'pending':set(),'area':[0,0,1,1],
                 'source':music_source.sig(meta),'bind':'fixed','window':(.0,1.0),'project':{'notes':[]},
                 'closed':True,'focused':True,'queue':[],'requested':set(),
                 'verified_ids':set(),'reviewed_ids':set(),'first':{1:{'noteId':1,'grade':'UNREVIEWED'}},
                 'why':{1:[]},'final':{},'manual_points':{},'trace':[]}
            try:
                with patch('core.source_stamp',return_value='stamp'):
                    created=session_store.create(job,HOST)
                    self.assertEqual(created['state'],'running')
                    tid=created['task_id']
                    session_store.fail_export(HOST,tid,job['task_run_id']+1,'stale')
                    self.assertEqual(session_store.status(HOST,tid)['state'],'running')
                    job['verified_ids'].add(1)
                    session_store.checkpoint(job)
                    session_store.fail_export(HOST,tid,job['task_run_id'],'encoder failed')
                    saved=session_store.checkpoint(job)
                    self.assertEqual((saved['state'],saved['error'],saved['saved_reviews']),('failed','encoder failed',1))
                    job=session_store.restore(HOST,tid,meta)
                    self.assertEqual(job['verified_ids'],{1})
                    self.assertNotIn('delivery',session_store.status(HOST,tid))
                    self.assertNotIn('error',session_store.status(HOST,tid))
                    session_store.cancel(HOST,created['task_id'])
                    session_store.fail_export(HOST,tid,job['task_run_id'],'late failure')
                    self.assertEqual(session_store.status(HOST,tid)['state'],'paused')
                    restored=session_store.restore(HOST,created['task_id'],meta)
                self.assertEqual(restored['id'],'review-1')
                self.assertEqual(restored['source'],music_source.sig(meta))
                self.assertFalse(restored['paused'])
                self.assertEqual(session_store.status(HOST,created['task_id'])['state'],'running')
                video.write_bytes(b'changed')
                with patch('core.source_stamp',return_value='different'):
                    with self.assertRaisesRegex(ValueError,'原视频'):
                        session_store.restore(HOST,created['task_id'],meta)
            finally:
                os.environ.pop('NOTESCOPE_TASK_HOME',None)

    def test_uuid_and_path_safety(self):
        with self.assertRaises(ValueError):session_store.uid('../escape')
        with tempfile.TemporaryDirectory() as temp:
            os.environ['NOTESCOPE_TASK_HOME']=temp
            try:
                with self.assertRaises(ValueError):session_store.directory(HOST,'../escape')
            finally:os.environ.pop('NOTESCOPE_TASK_HOME',None)

if __name__=='__main__':unittest.main()
