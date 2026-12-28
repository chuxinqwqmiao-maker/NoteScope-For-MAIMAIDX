"""Synthetic metering tests. No model, host profile, video or remote calls."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import patch
import test_model
import run_usage as usage
import usage_stages as stages


def reading(n):
    return dict(input_tokens=10*n,cached_input_tokens=7*n,output_tokens=2*n,
                reasoning_output_tokens=n,total_tokens=12*n,status='snapshot')


class StageUsage(unittest.TestCase):
    def setUp(self):
        usage.RUNS.clear()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_ring_only_call_is_framing(self):
        params=dict(video='fixture',scene='handcam',test_id='ticket',hand_ring=[.1,.2,.6,.7])
        self.assertEqual(stages.category('notescope_chart',params),'inspect')
        self.assertEqual(stages.category('notescope_chart',dict(params,title='Demo')),'chart')

    def test_end_to_end(self):
        key=str(uuid.uuid4())
        ctx=('opaque',key,'turn')
        def begin(host,x):
            return dict(host=host,start=0,codex=ctx,meter=stages.Meter())
        current=reading(1)
        def send(name,result,**args):
            return usage.dispatch('Codex',lambda *_:(result,None),'notescope_'+name,args)[0]
        with patch.object(usage,'begin',begin),patch.object(usage,'snapshot',side_effect=lambda _:dict(current)):
            first=send('ready',dict(test_id=key),video='private')
            current.update(reading(3))
            send('chart',{},test_id=key)
            current.update(reading(4))
            send('music_search',dict(search_id='search'),meter_ref=first['meter_ref'])
            current.update(reading(6))
            send('music_verify',dict(reference_id='music'),search_id='search')
            current.update(reading(7))
            a=send('test',dict(review_id=key),video='private')
            self.assertEqual(a['usage']['total_tokens'],84)
            current.update(reading(8))
            send('render',dict(job='draft',state='done',folder=str(self.root)),review_id=key,preview=True)
            self.assertFalse((self.root/'usage.json').exists())
            current.update(reading(10))
            send('render',dict(job='movie',state='running'),review_id=key)
            current.update(reading(11))
            send('status',dict(job='movie',state='running'),job='movie')
            current.update(reading(13))
            done=dict(job='movie',state='done',folder=str(self.root),render_elapsed_seconds=12.35,render_frames=247,video_seconds=6.175)
            final=send('status',dict(done),job='movie')
            current.update(reading(99))
            later=send('status',dict(done),job='movie')
        self.assertEqual(final['usage'],later['usage'])
        detail=json.loads((self.root/'usage.json').read_text('utf8'))
        self.assertEqual(detail,final['usage'])
        self.assertNotIn('private',str(detail))
        items={r['stage']:r for r in detail['stages']}
        self.assertEqual(items['initial']['total_tokens'],12)
        self.assertIsNone(items['ready']['total_tokens'])
        self.assertEqual(items['chart']['total_tokens'],24)
        self.assertEqual(items['test']['total_tokens'],12)
        self.assertEqual(items['test']['local_llm_tokens'],0)
        self.assertEqual(items['music_verify']['total_tokens'],24)
        self.assertEqual(items['status']['tool_calls'],2)
        self.assertEqual(items['status']['total_tokens'],36)
        self.assertEqual(items['render']['render_seconds'],12.35)
        self.assertEqual(detail['render_fps'],20)
        self.assertEqual(detail['render_realtime_factor'],.5)
        self.assertEqual(items['preview']['total_tokens'],12)
        for k in ('input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens','total_tokens'):
            self.assertEqual(sum(r[k] or 0 for r in items.values()),detail[k])
        with (self.root/'usage-stages.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.reader(f))
        self.assertEqual(len(rows),1+len(items))
        self.assertEqual(sum(int(r[-2] or 0) for r in rows[1:]),156)

    def test_rate_units_and_missing(self):
        metrics=stages.render_metrics(dict(render_elapsed_seconds=12,render_frames=90,video_seconds=3))
        self.assertEqual((metrics['render_fps'],metrics['render_realtime_factor']),(7.5,.25))
        run=dict(host='Codex',meter=stages.Meter(),render_metrics=metrics)
        data=usage.report(run,dict(reading(4),elapsed_seconds=2))
        self.assertEqual([data[k+'_tokens_per_wall_second'] for k in ('input','output','total')],[20,4,24])
        self.assertEqual(data['render_fps'],7.5)
        zero=usage.report(run,dict(reading(0),elapsed_seconds=2))
        self.assertEqual(zero['output_tokens_per_wall_second'],0)
        self.assertIsNone(usage.report(run,dict(reading(4),elapsed_seconds=0))['total_tokens_per_wall_second'])
        missing=usage.report(run,dict(status='unavailable',elapsed_seconds=20))
        self.assertIsNone(missing['input_tokens_per_wall_second'])
        self.assertIn('未知',missing['meter_note'])
        self.assertEqual(usage.report(run,dict(total_tokens=7,status='partial',elapsed_seconds=2))['total_tokens_per_wall_second'],3.5)

    def test_request_thread_metadata(self):
        if not (Path(__file__).parent/'plugins'/'notescope'/'codex_usage.py').exists():
            return
        import server
        a,b,c=[str(uuid.uuid4()) for _ in range(3)]
        folder=self.root/'sessions'/'2026'/'12'/'01'
        folder.mkdir(parents=True)
        def create(thread,n):
            rows=[dict(type='event_msg',payload=dict(type='task_started',turn_id='live'))]
            if n is not None:
                rows.append(dict(type='token_usage_record',payload=dict(thread_id=thread,turn_id='live',
                      turn_token_usage=reading(n))))
            log=folder/f'rollout-synthetic-{thread}.jsonl'
            log.write_text(''.join(json.dumps(r)+chr(10) for r in rows),'utf8')
        create(a,3)
        create(b,5)
        def query(meta):
            result=server.rpc(dict(method='tools/call',params=dict(name='notescope_ready',arguments={},_meta=meta)))
            self.assertFalse(result.get('isError'),result)
            raw=result['content'][0]['text']
            for secret in (a,b,c,str(self.root)):self.assertNotIn(secret,raw)
            return json.loads(raw)
        with patch.dict(os.environ,CODEX_HOME=str(self.root),CODEX_THREAD_ID=''), \
             patch.object(server,'HOST','Codex'),patch.object(server,'handle',lambda n,x:(usage.report(usage.begin('Codex',x)),None)):
            self.assertEqual(query({'threadId':a,'sessionId':b})['total_tokens'],36)
            self.assertEqual(query({'threadId':b})['total_tokens'],60)
            self.assertEqual(query({'sessionId':b})['meter_reason'],'no_thread')
            self.assertEqual(query({'threadId':c})['meter_reason'],'no_rollout')
            self.assertEqual(query({'threadId':'../invalid'})['meter_reason'],'invalid_thread')
            create(c,None)
            self.assertEqual(query({'threadId':c})['meter_reason'],'no_turn_counts')
            with patch.dict(os.environ,CODEX_THREAD_ID=b):
                self.assertEqual(query({'threadId':a})['total_tokens'],36)
                self.assertEqual(query({})['total_tokens'],60)
                self.assertIsNone(query({'threadId':False})['total_tokens'])

    def test_gaps_and_reset(self):
        m=stages.Meter()
        m.observe('ready',reading(2))
        m.tool('ready',1)
        m.observe('chart',{})
        m.tool('chart',2)
        m.observe('test',reading(6))
        m.tool('test',3)
        report=m.report(reading(6))
        items={r['stage']:r for r in report['stages']}
        self.assertEqual(items['gap']['total_tokens'],48)
        self.assertIsNone(items['test']['input_tokens'])
        m.observe('verify',reading(1))
        r=m.report(reading(1))
        self.assertIn('回退',r['stage_note'])
        self.assertEqual(sum(z['total_tokens'] or 0 for z in r['stages']),12)
        m.observe('render',{})
        self.assertTrue(all(z['total_tokens'] is None for z in m.report({})['stages']))

    def test_dsh_snapshot(self):
        key=str(uuid.uuid4())
        path=self.root/'.notescope/usage'/(key+'.json')
        path.parent.mkdir(parents=True)
        raw=dict(status='running',calls=2,reported_calls=2,mode='test',task_id=key,
                 input_tokens=40,output_tokens=8,cached_input_tokens=28,total_tokens=48,
                 stages=dict(ready=dict(reading(1),calls=1),test=dict(reading(3),calls=1)))
        path.write_text(json.dumps(raw),'utf8')
        with patch.dict(os.environ,{'HOME':str(self.root),'USERPROFILE':str(self.root)}):
            data=usage.dispatch('DSH',lambda *_:({},None),'notescope_test',dict(usage_id=key))[0]
        info=data['usage']
        self.assertEqual(info['stage_method'],'host_messages')
        self.assertEqual([r['total_tokens'] for r in info['stages']],[12,36])
        raw['stages']['test']['total_tokens']=800
        self.assertIsNone(stages.messages(raw))
        self.assertIsNone(stages.messages(dict(raw,stages={'fake':{}})))

    def test_no_host_and_error(self):
        with patch.dict(os.environ,{'HOME':str(self.root),'USERPROFILE':str(self.root)}):
            first,_=usage.dispatch('DSH',lambda *_:({'test_id':'prepared'},None),'notescope_ready',{})
            usage.dispatch('DSH',lambda *_:({},None),'notescope_chart',{'test_id':'prepared'})
            def fail(*_):raise ValueError('no reference')
            with self.assertRaises(ValueError) as err:
                usage.dispatch('DSH',fail,'notescope_test',dict(meter_ref=first['meter_ref']))
        r=err.exception.notescope_usage
        self.assertEqual([s['stage'] for s in r['stages']],['ready','chart','test'])
        self.assertTrue(all(s['total_tokens'] is None and s['local_llm_tokens']==0 for s in r['stages']))

if __name__=='__main__':unittest.main(verbosity=2)
