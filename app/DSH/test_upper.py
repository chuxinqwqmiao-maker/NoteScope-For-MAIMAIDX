"""Portrait handcam regressions with generated arrays and isolated local files."""
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
from importlib.util import find_spec

import numpy as np
from PIL import Image
from test_model import call
import core, neural, server, sight, test_prep as prep


TOP=(.1555,.1668,.3134,.1921)
LOW=(.1765,.4538,.6202,.4187)
TIMES=(16.679,80.561,135.149)


def samples(contrast=46,buttons=False):
    # Two animated regions with independently controllable contrast. Only
    # the cabinet variant has a second physical boundary and moving keys.
    y,x=np.mgrid[:410,:231]
    result=np.full((7,410,231),108,dtype='f')
    for top,(a,b,w,h) in [(True,TOP),(False,LOW)]:
        dx=(x/231-a-w/2)*2.27/w
        dy=(y/410-b-h/2)*2.27/h/(1.014 if top else 1)
        radius=np.hypot(dx,dy)
        angle=np.arctan2(dx,-dy)
        inside=radius<1
        for i,change in enumerate((-1,0,1,1,-1,0,0)):
            image=result[i]
            if not top and buttons:
                image[inside]=(128-contrast+23*np.sin(angle*5+2*radius+i))[inside]
                keys=(radius>1)&(radius<=1.325)
                image[keys]=(128+17*np.cos(4*angle+i))[keys]
                image[keys&(np.cos(8*angle)>.995)]=57
            else:
                image[inside]=108+(140 if top else contrast)+24*change
                image[(radius>1.04)&(radius<1.30)]=108+31*change
    return result


class Portrait(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        file=root/'fixture.mp4'
        file.write_bytes(b'offline')
        chart=root/'notes.csv'
        chart.write_text('0,6,tap,0\n63.882,5,tap,0\n118.47,4,tap,0\n',encoding='utf8')
        self.meta=dict(width=231,height=410,duration=153.55,video=str(file),audio='aac')
        self.opts=dict(scene='handcam',chart=str(chart),level=5,offset=TIMES[0])
        self.panels=[]
        self.images=samples()
        def panel(meta,times,region,width,cols,**kw):
            self.panels.append((times,region,width,cols))
            return Image.new('RGB',(width*cols,128))
        for obj,attr,kw in (
                (sight,'frames',dict(side_effect=lambda meta:self.images)),
                (sight,'marker_fit',dict(return_value=None)),
                (sight,'_arc_plane',dict(return_value=None)),
                (core,'probe',dict(return_value=self.meta)),
                (server,'probe',dict(return_value=self.meta)),
                (server,'sheet',dict(side_effect=panel)),
                (neural,'ready',dict(return_value=dict(ready=True)))):
            stub=patch.object(obj,attr,**kw)
            stub.start()
            self.addCleanup(stub.stop)

    def prepare(self):
        info,_=call('ready',video=self.meta['video'])
        self.request=dict(video=self.meta['video'],test_id=info['test_id'])
        return info['screening']

    def sync(self,**extra):
        data,image=call('chart',**self.request,**self.opts,**extra)
        times,rect,width,cols=self.panels[-1]
        self.assertEqual((width,cols),(296,3))
        self.assertTrue(np.allclose(times,[t+dt for t in TIMES for dt in (-.08,0,.08)]))
        x,y,w,h=rect
        self.assertGreater(y,TOP[1]+TOP[3])
        self.assertTrue(x<LOW[0] and y<LOW[1] and x+w>LOW[0]+LOW[2] and y+h>LOW[1]+LOW[3],rect)
        self.assertEqual(call('chart',**self.request,replay='sync')[1],image)
        with self.assertRaisesRegex(ValueError,'NS_TEST_ARGUMENTS'):
            prep.bind_sync(dict(data['test_args'],hand_ring=list(TOP)))
        print('nine-panel sync',tuple(round(float(t),6) for t in rect))
        return data['test_args']

    def test_weak_lower_needs_explicit_choice(self):
        screen=self.prepare()
        self.assertEqual(screen['code'],'NS_LAYOUT_UNCLEAR')
        self.assertNotIn('hand_ring',screen)
        self.assertIn('顶屏',screen['message'])
        self.assertTrue(all(rect is None for _,rect,_,_ in self.panels))
        with self.assertRaisesRegex(ValueError,'NS_LAYOUT_UNCLEAR'):
            call('chart',**self.request,**self.opts)
        with self.assertRaisesRegex(ValueError,'NS_LAYOUT_UNCLEAR'):
            sight.layout(self.meta,dict(scene='handcam',hand_ring=[.78,.08,.16,.10]))
        old=self.sync(hand_ring=list(LOW))
        self.assertEqual(prep.bind_sync(old)['hand_ring'],list(LOW))
        self.sync(hand_ring=list(LOW))
        with self.assertRaisesRegex(ValueError,'NS_TEST_EXPIRED'):
            prep.sync_record(old)
        with self.assertRaisesRegex(ValueError,'NS_RING_BOX'):
            prep.bind_ring(dict(hand_ring=list(TOP)),dict(verified_ring=list(LOW)))
        dual=sight.layout(self.meta,dict(scene='dual',capture=list(TOP),hand_ring=list(LOW)))
        self.assertTrue(dual['ring'][1]>.4 and dual['capture'][1]<.2)

    def test_dim_is_only_a_veto(self):
        for contrast in (0,20,32,34,36):
            with self.subTest(contrast=contrast):
                self.images=samples(contrast)
                sight.layouts.clear()
                self.panels.clear()
                raw=sight.locate(self.meta)
                if contrast<=32:self.assertEqual(len(raw),1)
                screen=self.prepare()
                self.assertEqual(screen['code'],'NS_RING_REVIEW')
                self.assertNotIn('hand_ring',screen)
                self.assertTrue(all(rect is None for _,rect,_,_ in self.panels))
                with self.assertRaisesRegex(ValueError,'NS_RING_REVIEW'):
                    call('chart',**self.request,**self.opts)
                with self.assertRaisesRegex(ValueError,'NS_RING_UNVERIFIED'):
                    call('chart',**self.request,scene='handcam',hand_ring=list(LOW))
                self.assertNotIn('sync_id',prep.tickets[self.request['test_id']])

    def test_bottom_activity_is_not_enough(self):
        # A static lower circle or a moving rectangular overlay is insufficient.
        self.images[:,161:]=self.images[0,161:]
        self.assertTrue(np.allclose(self.prepare()['hand_ring'],TOP,atol=.01))
        self.images[:,161:]=108
        self.images[:,210:345,54:178]=np.arange(7)[:,None,None]*20
        sight.layouts.clear()
        self.assertTrue(np.allclose(self.prepare()['hand_ring'],TOP,atol=.01))

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_two_physical_screens(self):
        self.images=samples(49,buttons=True)
        y,x=np.mgrid[:410,:231]
        a,b,w,h=TOP
        dx=(x/231-a-w/2)*2.27/(w*1.17)
        dy=(y/410-b-h/2)*2.27/(h*1.014*1.17)
        r=np.hypot(dx,dy)
        angle=np.arctan2(dx,-dy)
        self.images[:,:161]=108
        keys=(r>1)&(r<=1.325)
        for i,im in enumerate(self.images):
            im[r<=1]=(32+23*np.sin(angle*5+2*r+i))[r<=1]
            im[keys]=(195+17*np.cos(4*angle+i))[keys]
            im[keys&(np.cos(8*angle)>.995)]=57
        screen=self.prepare()
        self.assertEqual(screen['code'],'NS_LAYOUT_UNCLEAR')
        self.assertNotIn('hand_ring',screen)
        self.images[:,161:]=108
        sight.layouts.clear()
        self.assertLess(self.prepare()['hand_ring'][1],.2)

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_previously_deferred_cabinet(self):
        self.images=samples(100,buttons=True)
        screen=self.prepare()
        self.assertEqual(screen['code'],'OK')
        self.assertGreater(screen['hand_ring'][1],.4)
        self.sync()

    def test_strong_lower(self):
        self.images=samples(95)
        screen=self.prepare()
        self.assertEqual(screen['code'],'OK')
        self.assertTrue(np.allclose(screen['hand_ring'],LOW,atol=.01))
        self.sync()

    @unittest.skipUnless(find_spec('cv2'),'requires OpenCV')
    def test_only_upper_listed(self):
        self.images=samples(49,buttons=True)
        raw=sight.locate(self.meta)
        self.assertEqual(len(raw),1)
        self.assertLess(raw[0]['ring'][1],.2)
        screen=self.prepare()
        self.assertEqual(screen['code'],'OK')
        self.assertGreaterEqual(screen['ring_fit']['votes'],4)
        ring=screen['hand_ring']
        self.assertGreater(ring[1],.4)
        args=self.sync()
        saved=prep.bind_sync(args)
        self.assertEqual(saved['hand_ring'],ring)
        sight.layouts.clear()
        view=sight.layout(self.meta,saved)
        self.assertEqual(view['ring'],ring)
        self.assertEqual(view['left_view']['method'],'button_rings')

    def test_single_upper_and_fallback(self):
        self.images[:,161:]=108
        screen=self.prepare()
        self.assertEqual(screen['code'],'OK')
        self.assertTrue(np.allclose(screen['hand_ring'],TOP,atol=.01))
        self.images=samples()
        low,up=sorted(sight.locate(self.meta),key=lambda c:-c['ring'][1])
        sight.layouts.clear()
        with patch.object(sight,'locate',return_value=[low]), \
             patch.object(sight,'_arc_screening',return_value=None), \
             patch.object(sight,'moving_layout',return_value=sight.classify([up])):
            with self.assertRaisesRegex(ValueError,'NS_LAYOUT_UNCLEAR'):
                sight.layout(self.meta,dict(scene='handcam'))


if __name__=='__main__':
    unittest.main()
