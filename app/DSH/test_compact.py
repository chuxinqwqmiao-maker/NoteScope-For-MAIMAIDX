# SPDX-License-Identifier: MIT
"""Offline checks of the MCP boundary. No model, files or recording required."""
from copy import deepcopy
import json
import os
import unittest
from unittest.mock import patch

from test_model import ds
import core
import sight
from usage_stages import FIELDS


server = ds.server
CPU = 'CPUExecutionProvider'
IMAGE = dict(type='image', mimeType='image/jpeg', data='fixture')


def manifest():
    return dict(provider=CPU, model_id='a'*64, temporal_models={
        name: dict(sha256=digit*64, provider=CPU) for name, digit in [('rim','1'), ('strike','2')]})


def review():
    r8 = dict(state='complete', examined=38, applied=1, skipped={'conflicting_stages': 2})
    r16 = dict(state='unavailable', error='ValueError', applied=0)
    ai = dict(state='skipped', reason='pending_rate_exceeded', limit_percent=8,
              initial=61, total=100, remaining=61, notice='超过 8%，已跳过 AI 复核。')
    return dict(**manifest(), review_id='review', mode='test', low_coverage=True,
                recognized=39, total=100, coverage=.39, reasons={'出画':61}, ai_review=ai,
                grades=dict(NORMAL=38, GREAT=1, UNCERTAIN=61), uncertain=[1,2,3],
                r8=r8, r16=r16, sampling=dict(r8=deepcopy(r8), r16=deepcopy(r16), outside_frame=61))


def meter():
    empty = dict.fromkeys(FIELDS)
    return dict(**empty, status='unavailable', meter_note='本轮 token 未上报。', meter_reason='no_thread',
                stages=[dict(**empty, stage='test', status='unavailable', tool_calls=1,
                             tool_seconds=2.4, local_llm_tokens=0)])


class Compact(unittest.TestCase):
    def setUp(self):
        guard = patch.dict(os.environ, NOTESCOPE_FULL_REPLY='')
        guard.start()
        self.addCleanup(guard.stop)

    def rpc(self, name, data, meta=None):
        original = deepcopy(data)
        params = dict(name='notescope_'+name, arguments={}, _meta=meta)
        with patch.object(server, 'handle', return_value=(data, IMAGE)) as run:
            out = server.rpc(dict(method='tools/call', params=params))
        run.assert_called_once_with(params['name'], {})
        self.assertFalse(out.get('isError'), out)
        text, image = out['content']
        self.assertEqual(image, IMAGE)
        self.assertEqual(data, original)
        return json.loads(text['text'])

    def test_ready_and_diagnostic_paths(self):
        ready = dict(**manifest(), ready=True, model_profile=dict(matches_public=True, loaded=3,
                     r8=dict(state='ready'), r16=dict(state='ready')), message='确认画面',
                     test_id='ticket', meter_ref='meter', ring_args={'video':'fixture'})
        out = self.rpc('ready', ready)
        self.assertEqual(out.pop('temporal_model_names'), ['rim','strike'])
        self.assertEqual(out, {k:v for k,v in ready.items() if k!='temporal_models'})
        for item in (dict(ready, ready=False), dict(ready, provider_warning='GPU fallback'),
                     dict(ready, model_profile=dict(matches_public=False)), dict(ready, stopped=True),
                     dict(ready, test_id=None), dict(ready, code='NS_MODEL_UNAVAILABLE')):
            self.assertEqual(self.rpc('ready',item), item)
        self.assertEqual(self.rpc('info',ready), ready)

    def test_mixed_providers_and_extra_diagnostics(self):
        for changed in (dict(provider='CUDAExecutionProvider'),dict(error='reader failed'),
                        dict(sha256='unknown'),dict(provider=None)):
            item = dict(**manifest(),ready=True,test_id='ticket',model_profile=dict(matches_public=True))
            item['temporal_models']['rim'].update(changed)
            self.assertEqual(self.rpc('ready',item),item)

    def test_empty_chart_only(self):
        data = dict(counts=dict(TAP=89), total=89, sync_checks=[1,2,3], test_args=dict(sync_id='sync'),
                    events=0, statistics=core.statistics([]), mirror='both', video_mirror='none')
        self.assertEqual(self.rpc('chart',data), {k:v for k,v in data.items() if k!='statistics'})
        for item in (dict(data,events=1), dict(data,test_args={}),
                     dict(data,statistics=core.statistics([dict(nt='TAP', pending=True)]))):
            self.assertEqual(self.rpc('chart',item),item)

    def test_judgements_and_exact_duplicate_reports(self):
        item = dict(**review(), state='done', task_id='task', instruction='保留待核', notice='告知用户',
                    next_action='notescope_render', render_args=dict(review_id='review', output_dir='output'),
                    output_fallback=True, output_notice='已切换目录', last_page=dict(retained=dict(unclear=1)))
        for name in ('test','pending'):
            out = self.rpc(name,item)
            expected = dict(item, sampling=dict(outside_frame=61),temporal_model_names=['rim','strike'])
            del expected['temporal_models']
            self.assertEqual(out, expected)
        item['sampling']['r16']['error'] = 'another failure'
        self.assertEqual(self.rpc('test',item)['sampling']['r16'], item['sampling']['r16'])
        page = dict(state='pending_review',notes=[1],review_id='review',action='submit',
                    ai_review=dict(remaining=1),instruction='读图')
        self.assertEqual(self.rpc('pending',page),page)

    def test_metrics_no_unknown_as_zero(self):
        for status in ('partial','snapshot','unavailable'):
            details = meter()
            details['status'] = status
            details['stages'].append(dict(details['stages'][0],input_tokens=0))
            data = dict(**review(), state='pending_review', usage=details,
                        next_action='notescope_pending', pending_args=dict(review_id='review',action='show'))
            out = self.rpc('test',data)
            self.assertEqual(out['pending_args'], data['pending_args'])
            usage = out['usage']
            if status != 'unavailable':
                self.assertEqual(usage,details)
                continue
            self.assertEqual(usage['stages'][1], details['stages'][1])
            first = usage['stages'][0]
            self.assertEqual(first['local_llm_tokens'],0)
            self.assertEqual(first['status'],'unavailable')
            self.assertFalse(set(FIELDS).intersection(first))
            self.assertEqual(dict(first,**dict.fromkeys(FIELDS)), details['stages'][0])
            self.assertEqual(dict(usage,stages=details['stages']),details)

    def test_delivery_and_legacy_modes(self):
        data = dict(state='done', job='job', task_id='task', folder='project', output_dir='output',
                    files=['video','html','png','zip','usage-stages.csv'], viewer=dict(summary='png'),
                    present_args=dict(files=[{'path':'png'}]), next_action='present', instruction='present',
                    statistics=core.statistics([]),audio_check=dict(verified=True),
                    model_review=review(),usage=meter())
        for name in ('render','status'):
            out = self.rpc(name,data)
            self.assertEqual(dict(out, model_review=data['model_review'], usage=data['usage']),data)
            self.assertEqual(out['model_review']['ai_review'],data['model_review']['ai_review'])
            self.assertNotIn('temporal_models',out['model_review'])
            for state in ('failed','paused','running'):
                item=dict(data,state=state)
                self.assertEqual(self.rpc(name,item),item)
            for mode in ('practice','analyzeByAI','review','resume'):
                item=dict(data,model_review=dict(review(),mode=mode))
                self.assertEqual(self.rpc(name,item),item)
        for name in ('task','info','practice','analyze_by_ai','resume'):
            self.assertEqual(self.rpc(name,data),data)

    def test_full_detail_per_request_or_process(self):
        item = dict(**review(), state='done', usage=meter())
        self.assertEqual(self.rpc('test',item,{'notescope/fullReply':True}),item)
        with patch.dict(os.environ,NOTESCOPE_FULL_REPLY='1'):
            self.assertEqual(self.rpc('test',item),item)
        self.assertNotIn('temporal_models',self.rpc('test',item,{'notescope/fullReply':'false'}))
        self.assertNotIn('temporal_models',self.rpc('test',item))

    def test_optional_formatting_failure(self):
        item = dict(**review(), state='done', usage=meter())
        with patch.object(server.compact_reply,'_review',side_effect=RuntimeError('formatting failed')):
            self.assertEqual(self.rpc('test',item),item)

    def test_original_error_and_replay(self):
        exc = sight.Reject('NS_TEST_ARGUMENTS','本页未提交')
        exc.notescope_replay = dict(review_id='review',action='show')
        exc.notescope_usage = meter()
        with patch.object(server,'handle',side_effect=exc):
            def fail(meta):
                return server.rpc(dict(method='tools/call',params=dict(name='notescope_pending',
                    arguments={'review_id':'review'},_meta=meta)))
            error = fail({})
            self.assertTrue(error['isError'])
            self.assertEqual(error,fail({'notescope/fullReply':True}))
            data=json.loads(error['content'][0]['text'])
            self.assertEqual(data['replay_args'],exc.notescope_replay)
            self.assertEqual(data['usage'],exc.notescope_usage)


if __name__ == '__main__':
    unittest.main()
