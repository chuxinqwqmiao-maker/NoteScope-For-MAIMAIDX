"""Chart mirror regressions. All positions and timings are synthetic."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_model import review
import core
import sequence_review


# Indexed by original lane, starting at 1. D/E straddle the regular lanes.
LANES = {
    'none':       ('12345678', '12345678'),
    'left-right': ('87654321', '18765432'),
    'up-down':    ('43218765', '54321876'),
    'both':       ('56781234', '56781234'),
}


class MirrorTests(unittest.TestCase):
    def test_sampling_positions(self):
        for mode, (keys, gaps) in LANES.items():
            for area in ('', 'A', 'B', 'D', 'E'):
                with self.subTest(mode=mode, area=area):
                    notes = [dict(k=k, zone=area+str(k) if area else None) for k in range(1, 9)]
                    before = [review.slot(n, None) for n in notes]
                    core.reflect_chart(dict(notes=notes), mode)
                    expected = gaps if area in ('D', 'E') else keys
                    for n, digit, (x, y, _) in zip(notes, expected, before):
                        self.assertEqual(n['k'], int(digit))
                        self.assertEqual(n['zone'], area+digit if area else None)
                        u, v, _ = review.slot(n, None)
                        self.assertAlmostEqual(u, 1-x if mode in ('left-right', 'both') else x)
                        self.assertAlmostEqual(v, 1-y if mode in ('up-down', 'both') else y)
            center = [dict(k=0, zone=z) for z in ('C', 'C1', 'C2')]
            p = dict(notes=deepcopy(center))
            core.reflect_chart(p, mode)
            self.assertEqual(p['notes'], center)

    def test_slide_reading_direction(self):
        # The meaning of < and > depends on the starting half of the *last* arc.
        for route in ('>3', '<7', 'pp6>4', '-5<2', '^3', 'p4', 'q6', 'pp4', 'qq6', 's5', 'z5', 'V36'):
            original = dict(k=int(route[-1]), slide=dict(start=1, route=route))
            angle = sequence_review.direction(original['slide'])
            for mode in LANES:
                with self.subTest(route=route, mode=mode):
                    n = deepcopy(original)
                    core.reflect_chart(dict(notes=[n]), mode)
                    expected = angle
                    if mode in ('left-right', 'up-down'):
                        expected = -angle if abs(angle) == 1 else 180-angle
                    self.assertEqual(sequence_review.direction(n['slide']), expected)
                    self.assertEqual(n['k'], int(n['slide']['route'][-1]))

    def test_wifi_and_dual_frames(self):
        import numpy as np
        import dual_review, tail_feedback
        rng=np.random.default_rng(49)
        source=rng.normal(90,35,(72,8,3,3))
        stamps=np.arange(72)/30
        for mode,(keys,_) in LANES.items():
            for tok in ('w','W'):
                n=dict(k=5,slide=dict(start=1,route=tok+'5',shape='wifi'))
                core.reflect_chart(dict(notes=[n]),mode)
                self.assertEqual(sequence_review.direction(n['slide']),0)
                self.assertTrue(tail_feedback.eligible(dict(kind='SLIDE',label=str(n['k']),slide=n['slide'])))
            # Automatic dual-view recovery may only use already aligned feeds.
            other=source[:,[int(k)-1 for k in keys]]
            self.assertEqual(dual_review.agreement(stamps,source,other)['matched'],mode=='none')

    def test_fork_save_reload_and_switch(self):
        routes = {
            'none':       ('1pp6>4V27', '1w5', '1s5'),
            'left-right': ('8qq3<5V72', '8w4', '8z4'),
            'up-down':    ('4qq7>1V36', '4w8', '4z8'),
            'both':       ('5pp2<8V63', '5w1', '5s1'),
        }
        with TemporaryDirectory() as tmp, patch.object(core, 'source_stamp', return_value='synthetic'):
            meta = dict(width=720, height=1280, duration=6.)
            chart = Path(tmp)/'chart.txt'
            chart.write_text('(120){4}1pp6>4V27[4:1]*w5[4:1]*s5[4:1]b,E', encoding='utf8')
            old, warnings = core.project(meta, str(chart), offset=.5, mirror='left-right')
            self.assertEqual(warnings, 0)
            saved = Path(tmp)/'old.json'
            saved.write_text(json.dumps(old), encoding='utf8')
            for mode, labels in routes.items():
                with self.subTest(mode=mode):
                    p, _ = core.project(meta, str(saved), mirror=mode)
                    direct, _ = core.project(meta, str(chart), offset=.5, mirror=mode)
                    core.reflect_chart(p, mode)
                    self.assertEqual(p['notes'], direct['notes'])
                    self.assertEqual(p['slide_timing'], old['slide_timing'])
                    head, *tails = p['notes']
                    self.assertEqual([n['type'] for n in tails], ['slide', 'slide', 'break'])
                    for branch, (tail, label) in enumerate(zip(tails, labels), 1):
                        slide = tail['slide']
                        self.assertEqual((slide['start'], slide['head_id'], slide['branch']), (head['k'], 1, branch))
                        event = {}
                        core.chart_identity(event, tail)
                        self.assertEqual(event['slide_route'], label)

    def test_missing_start_and_guardrails(self):
        p = dict(notes=[dict(k=2, slide=dict(start=None, route='-2'))])
        core.reflect_chart(p, 'up-down')
        self.assertEqual(p['notes'][0], dict(k=3, slide=dict(start=None, route='-3')))
        for field in ('events', 'model_review', 'score_review'):
            graded = dict(p, **{field: [dict(noteId=1)]})
            before = deepcopy(graded)
            core.reflect_chart(graded, 'up-down')
            with self.assertRaises(ValueError):
                core.reflect_chart(graded, 'both')
            self.assertEqual(graded, before)
        with self.assertRaises(ValueError):
            core.reflect_chart(p, 'diagonal')

    def test_frame_orientation(self):
        # Four different colors make a reflection and 180° rotation distinguishable.
        from types import SimpleNamespace
        import io
        import numpy as np
        from PIL import Image
        import server, sight, timeline_frames as timeline
        meta=dict(width=320,height=320,duration=3.)
        ring=[0.,0.,1.,1.]
        corner=[0.,0.,1.,0.,0.,1.,1.,1.]
        info=dict(code='OK',hand_ring=ring,candidates=[dict(ring=ring,motion=1.,strength=1.)])
        bezel=dict(method='button_rings',quad=corner.copy())
        colors=np.uint8([[[255,0,0],[0,255,0]],[[0,0,255],[255,255,0]]])
        original=colors.repeat(160,0).repeat(160,1)
        with (patch.object(sight,'describe',return_value=info),
              patch.object(sight,'marker_fit',return_value=None),
              patch.object(sight,'button_fit',return_value=bezel)):
            for mode,rows,cols in [('none',1,1),('left-right',1,-1),('up-down',-1,1),('both',-1,-1)]:
                with self.subTest(mode=mode):
                    view=sight.layout(meta,dict(scene='handcam',video_mirror=mode))
                    quad=view['quad'] or corner
                    self.assertEqual(core.mirror_quad(quad,mode),corner)
                    self.assertEqual(view['left_view']['quad'],quad)
                    self.assertEqual(bezel['quad'],corner)
                    # A real video flip must move both the letters and the raw evidence box.
                    rect=review.source_rect(ring,.7,.2,.1,mode)
                    self.assertAlmostEqual(rect[0]+.1,.7 if cols>0 else .3)
                    self.assertAlmostEqual(rect[1]+.1,.2 if rows>0 else .8)
                    raw=original[::rows,::cols].copy()
                    buf=io.BytesIO()
                    Image.fromarray(raw).save(buf,'PNG')
                    with patch.object(server,'frame',return_value=buf.getvalue()):
                        sheet=server.sheet(meta,[1.],ring,320,1,video_mirror=mode)
                    np.testing.assert_array_equal(np.asarray(sheet)[22:],original)
                    if timeline.cv2 is not None:
                        reader=SimpleNamespace(meta=meta,area=ring,quad=view['quad'],side=320,track=None,lamps=False)
                        timeline._init_view(reader,False)
                        desk,_=timeline._desk(reader,raw,1.)
                        np.testing.assert_array_equal(np.asarray(desk)[80::160,80::160],colors)

    def test_service_mirror_binding(self):
        from PIL import Image
        import server, test_prep, sight, neural
        from test_model import call
        for name in ('notescope_chart','notescope_test','notescope_render'):
            fields=next(t for t in server.tools if t['name']==name)['inputSchema']['properties']
            for field in ('mirror','video_mirror'):
                self.assertEqual(set(fields[field]['enum']),set(LANES))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.mp4'
            path.write_bytes(b'fixture')
            chart=Path(tmp)/'chart.csv'
            chart.write_text('0,1,tap,0\n1,3,tap,0\n2,8,tap,0\n',encoding='utf8')
            meta=dict(video=str(path),width=480,height=720,duration=4.)
            ring=[.1,.2,.8,.5]
            info=dict(code='OK',layout='handcam',hand_ring=ring,
                      candidates=[dict(ring=ring,motion=1.,strength=1.)])
            with (patch.object(server,'probe',return_value=meta),
                  patch.object(core,'probe',return_value=meta),
                  patch.object(sight,'describe',return_value=info),
                  patch.object(sight,'marker_fit',return_value=None),
                  patch.object(sight,'button_fit',return_value=None),
                  patch.object(neural,'ready',return_value={'ready':True}),
                  patch.object(test_prep,'overview',return_value=Image.new('RGB',(90,90))),
                  patch.object(server,'sheet',return_value=Image.new('RGB',(90,90))) as sheet):
                for mode,(keys,_) in LANES.items():
                    token=call('ready',video=str(path))[0]['test_id']
                    req=dict(video=str(path),test_id=token)
                    result,_=call('chart',**req,chart=str(chart),scene='handcam',offset=.5,
                                  mirror=mode,video_mirror='up-down')
                    self.assertEqual(sheet.call_args.kwargs['video_mirror'],'up-down')
                    replay,_=call('chart',**req,replay='sync')
                    self.assertEqual(replay['mirror'],mode)
                    self.assertEqual(replay['video_mirror'],'up-down')
                    self.assertEqual([n['key'] for n in replay['sync_checks']],[int(keys[i]) for i in (0,2,7)])
                    args=result['test_args']
                    self.assertEqual(set(args),{'sync_id','video'})
                    for changed in (dict(mirror='both' if mode!='both' else 'none'),dict(video_mirror='none')):
                        with self.assertRaisesRegex(ValueError,'NS_TEST_ARGUMENTS'):
                            call('test',**args,**changed)
                    with patch.object(review,'start',side_effect=RuntimeError('before inference')) as start:
                        with self.assertRaisesRegex(RuntimeError,'before inference'):
                            call('test',**args)
                        _,project,params,_=start.call_args.args
                        self.assertEqual(params['video_mirror'],'up-down')
                        self.assertEqual([n['k'] for n in project['notes']],[int(keys[i]) for i in (0,2,7)])
                        self.assertEqual(project['offset'],.5)
                    test_prep.tickets.pop(token,None)

    def test_synthetic_export(self):
        import os
        import subprocess
        from test_beta import fixture
        from test_modes import finish
        from test_model import call
        import sight
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            video=root/'inverted.mp4'
            chart=root/'test.csv'
            chart.write_text('0,1,tap,0\n.4,4,touch,0,B4\n.8,6,break,0\n',encoding='utf8')
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=400x400:duration=1.5:rate=30',
                            '-vf','hflip','-pix_fmt','yuv420p','-c:v','libx264',str(video)],check=True)
            net=root/'fixed.onnx'
            fixture(net)
            ring=[.1,.1,.8,.8]
            info=dict(code='OK',layout='handcam',hand_ring=ring,
                      candidates=[dict(ring=ring,motion=1.,strength=1.)])
            with (patch.dict(os.environ,NOTESCOPE_JUDGE_MODEL=str(net)),
                  patch.object(sight,'describe',return_value=info),
                  patch.object(sight,'marker_fit',return_value=None),
                  patch.object(sight,'button_fit',return_value=None)):
                opts=dict(video=str(video),scene='handcam')
                token=call('ready',video=str(video))[0]['test_id']
                result,_=call('chart',**opts,chart=str(chart),offset=.15,test_id=token,
                              mirror='both',video_mirror='left-right')
                tested,_=call('test',**result['test_args'],ai_review=False)
                key=tested['review_id']
                self.assertEqual((tested['mirror'],tested['video_mirror']),('both','left-right'))
                for field in ('mirror','video_mirror'):
                    with self.assertRaisesRegex(ValueError,'NS_TIMING_UNCERTAIN'):
                        call('render',**opts,review_id=key,mode='test',output_dir=tmp,**{field:'none'})
                # Render uses only the saved job, not a second set of transformations.
                folder=finish(key,opts,root,'test')
                saved=core.load_json(folder/'review.notescope.json')
                self.assertEqual((saved['mirror'],saved['video_mirror']),('both','left-right'))
                self.assertEqual([n['k'] for n in saved['notes']],[5,8,2])
                self.assertEqual(saved['notes'][1]['zone'],'B8')
                self.assertEqual(saved['quad'],[.9,.1,.1,.1,.9,.9,.1,.9])
                self.assertEqual(saved['left_view']['quad'],saved['quad'])
                report=core.load_json(folder/'inference.json')
                self.assertEqual([r['position'] for r in report['rows']],['5','B8','2'])
                self.assertEqual(report['total'],3)
                self.assertEqual(len(report['uncertain']),saved['statistics']['pending'])
                self.assertGreater(len(saved['events']),0)

if __name__ == '__main__':
    unittest.main()
