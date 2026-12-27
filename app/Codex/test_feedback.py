"""Synthetic-only regression for the live gauge, judgement pulses and audio clock."""
import json, math, sys, subprocess as sp, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageColor,ImageDraw
from test_model import review as mr
import arcade, audio_mix as sound, core

def sample():
    p=dict(title='Visual check',difficulty='MASTER',bpm=180,offset=0,clip=False,duration=1.2,
           notes=[],events=[],zoom=1,effects=True,ring=[0.,0.,1.,1.],cabinet=[0.,0.,1.,1.],
           judge_style='lettering',theme='circle',model_review={'mode':'practice'})
    for i,(part,kind,grade,t) in enumerate([
        ('星头','break','P1',.10),('','tap','GREAT',.28),('滑尾','slide','GOOD',.46),
        ('滑尾','slide','MISS',.68),('星头','break','PERFECT',.68),('','tap','GREAT',.68),
        ('星头','tap',None,.78),('滑尾','slide',None,.90),('星头','tap',None,1.)],1):
        note=dict(part=part,type=kind,k=(i-1)%8+1,t=t,len=0,zone=None)
        if i==4:note['slide']=dict(shape='wifi')
        p['notes'].append(note)
        if grade:p['events'].append(dict(noteId=i,t=t,grade=grade,direction='—'))
    p['events'][3]['slide_text']='TOO LATE'
    p['events'].append(dict(noteId=9,t=1.,pending=True))
    core.enrich(p)
    return p

def panels():
    p=sample()
    ev=p['events'][:-1]
    assert arcade.remaining_text(core.statistics([]))=='101.0000%'
    assert arcade.remaining_text(core.statistics([]),100.999999)=='100.9999%'
    assert arcade.remaining_text(core.statistics(ev[:1]))=='100.8750%'
    assert ' – ' in arcade.remaining_text(core.statistics(ev))
    assert arcade.remaining_text(p['statistics'])==arcade.remaining_text(core.statistics(ev))
    assert arcade.group(dict(nt='TAP',grade='PERFECT')) is None
    assert arcade.group(dict(nt='BREAK',grade='P2'))==0
    assert arcade.group(dict(nt='BREAK',grade='G2'))==1
    assert arcade.star_label(ev[0])=='BREAK'
    assert arcade.star_label(ev[3])=='WiFi'
    assert arcade.group(ev[3])==3
    for i,h in enumerate(ev[:3]):
        rgb=ImageColor.getrgb(arcade.light[i])
        assert arcade.border(h['t'],ev,i+1,True).getpixel((0,0))==rgb
        assert arcade.border(h['t'],ev,i+1,False).getpixel((0,0))==ImageColor.getrgb(arcade.base)
    # Two rapid orange BREAKs need two separate pulses at either output FPS.
    for fps in (30,60):
        for gap in (.068,.111,.167,.281,.36):
            a=.98746
            pair=[dict(t=x,grade='P1',nt='BREAK') for x in (a,a+gap)]
            starts=[round(q['t']*fps) for q in pair]
            first=arcade.border(starts[0]/fps,pair,1,True).getpixel((0,0))
            last=arcade.border(starts[1]/fps,pair,2,True).getpixel((0,0))
            dip=arcade.border((starts[1]-1)/fps,pair,1,True).getpixel((0,0))
            assert first==last==ImageColor.getrgb(arcade.light[0])
            assert dip[0] < first[0]-40,(fps,gap,first,dip,last)
    # Same-lane GREATs 50 ms apart have room for a dip at 60 fps.
    pair=[dict(t=x,grade='GREAT',nt='TAP') for x in (1.0,1.05)]
    pink=ImageColor.getrgb(arcade.light[1])
    assert arcade.border(1.,pair,1,True).getpixel((0,0))==pink
    assert arcade.border(1.+1/60,pair,1,True).getpixel((0,0))==pink
    assert arcade.border(1.+2/60,pair,1,True).getpixel((0,0))[0]<pink[0]-50
    assert arcade.border(1.05,pair,2,True).getpixel((0,0))==pink
    expected={ImageColor.getrgb(arcade.light[i]) for i in [0,1,3]}
    assert set(v[1] for v in arcade.border(.68,ev,6,True).getcolors())==expected
    assert len(arcade.border(1.17,ev,6,True).getcolors())==1
    j=dict(focused=True,verified_ids={7,8,9},pending={9},rows=[dict(i=k) for k in [7,8,9,1]],
           final={k:dict(grade='CRITICAL_PERFECT',onset=.79) for k in [7,8,9,1]})
    p['star_feedback']=mr.star_feedback(p,j,0,1.2)
    assert [r['noteId'] for r in p['star_feedback']]==[7,8]
    assert [r[1] for r in arcade.star_pulses(p,ev)]==[1,3,4,5,7,8]
    j['final'][7]['grade']='UNREVIEWED'
    assert mr.star_feedback(p,j,0,1.2)==[dict(noteId=8,t=.79)]
    a=Image.new('RGB',(70,70),'black')
    arcade.star_flash(ImageDraw.Draw(a),35,35,0.,2)
    assert a.getpixel((35,35))==(255,255,255)
    with patch.object(arcade,'stage',wraps=arcade.stage) as f:
        arcade.panel(arcade.frame(p,9,9),p,ev,6,.68,True)
        assert [e['noteId'] for e in f.call_args.args[4]['pair']]==[6,5,4]

def intervals():
    p=sample()
    group=dict(notes=[1,5],p2_count=1)
    p['events']=[dict(noteId=i,grade='PERFECT',break_group=group,t=.12*i) for i in (1,5)]
    core.enrich(p)
    assert arcade.remaining_text(p['statistics'])=='100.6250%'
    assert ' – ' in arcade.remaining_text(core.statistics(p['events'][:1]))
    p['events'][1]['pending']=True
    assert ' – ' in arcade.remaining_text(core.statistics(p['events']))
    p.update(clip=True,score_review=dict(start_reading=32.,maximum_window_gain=68.,source='top',
                                         baseline=100.,whole_chart=False))
    assert core.clip_baseline(p)==100.
    p['model_review']['mode']='test'
    assert core.clip_baseline(p) is None
    p['events']=[dict(noteId=3,t=.57,basis='judge',grade='GOOD',feedback_time=.47)]
    core.enrich(p)
    h=p['events'][0]
    assert (h['chart_time'],h['t'],h['evidence_time'])==(.46,.47,.57)

def alignment():
    rng=np.random.default_rng(343)
    y=rng.normal(0,.15,size=39*sound.SR).astype('f')
    lead=2*sound.SR+36
    x=np.r_[np.zeros(lead,'f'),y]+rng.normal(0,.03,size=len(y)+lead).astype('f')
    shift,_,sections=sound.room_alignment(x,y)
    assert abs(shift-lead/sound.SR)<.001 and len(sections)==3
    assert all(z['matches']>=2 and abs(z['residual_ms'])<2 for z in sections)
    for a,b in [(y[:5*sound.SR],y),(rng.normal(0,.2,len(y)).astype('f'),y)]:
        try:sound.room_alignment(a,b)
        except ValueError:pass
        else:raise AssertionError('weak match')
    def fit(stamps):
        data=dict(streams=[dict(codec_name='aac',sample_rate='48000')],
                  packets=[dict(pts_time=str(t)) for t in stamps])
        with patch.object(sound,'run',return_value=json.dumps(data)):
            return sound.camera_clock('none.mp4')
    pts=np.arange(1600)*1024/48000
    assert fit(pts) is None
    assert abs(fit(pts*1.002)['rate']-1.002)<1e-7
    pts[800:]+=.12
    assert fit(pts) is None

def check_credit(pixels):
    # Compare glyphs, not raw RGB. H.264 and the PNG preview use different colour paths.
    ref=Image.new('RGB',(400,16),arcade.navy)
    arcade.txt(ImageDraw.Draw(ref),398,7,f'NoteScope v{core.APP_VERSION} · Designed By chuxin',
               15,'#c9c0e6','rm')
    mask=np.asarray(ref)[:,:,1]>110
    assert mask.sum()>400
    errors=np.count_nonzero((pixels[:,:,:,1]>110)!=mask,axis=(1,2))
    assert errors.max()<.12*mask.sum(),(errors.max(),mask.sum())

def movie(folder,rate):
    meta=core.probe(folder/'test.mp4')
    path=folder/str(rate)
    path.mkdir()
    p=sample()
    p['source_stamp']='synthetic'
    (path/'review.notescope.json').write_text(json.dumps(p),'utf8')
    job=dict(meta=meta,start=0,seconds=1.2,preview=False,mix=None,frame_rate=rate)
    if rate==60:
        job['side_monitor']=[0,0,1,.4]
        (path/'proof').mkdir()
        Image.new('RGB',(180,140),'#fedcba').save(path/'proof/3.png')
    else:
        job['tracked_focus']=True
        sp.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=purple:s=844x844:r=30:d=1.2',
                '-c:v','libx264','-preset','ultrafast',str(path/'tracked-focus.mp4')],check=True)
    (path/'job.json').write_text(json.dumps(job),'utf8')
    sp.run([sys.executable,'-B','-X','utf8',str(Path(arcade.__file__).parent/'render.py'),str(path)],check=True)
    out=path/'NoteScope.mp4'
    info=core.probe(out)
    assert (info['width'],info['height'],info['fps'],info['audio'])==(1920,1080,str(rate)+'/1','aac')
    buf=sp.check_output(['ffmpeg','-v','error','-xerror','-i',str(out),'-an','-vf',
                         'crop=12:884:4:0,format=rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(buf,np.uint8).reshape(-1,884,12,3)
    assert len(frames)==round(1.2*rate)
    credit=core.run(['ffmpeg','-v','error','-i',out,'-an','-vf',
                     'crop=400:16:1500:1058,format=rgb24','-f','rawvideo','-'])
    check_credit(np.frombuffer(credit,np.uint8).reshape(len(frames),16,400,3))
    for e in p['events'][:-1]:
        colors=frames[round(e['t']*rate),::30,4:9,:].mean(1)
        color=ImageColor.getrgb(arcade.light[arcade.group(e)])
        assert np.abs(colors-color).max(1).min()<10

def test_closeup(folder):
    import closeup as detail
    if detail.cv2 is None:
        return
    # The translations are measured in ring radii. A passing arm must not
    # change scale or rotate the whole frame and two dots alone are insufficient.
    delta=np.tile([.008,-.006],(8,1))
    delta[[2,4]]=np.array([[.12,-.22],[-.15,.20]])
    fit=detail.correction(delta,np.ones(8))
    assert np.allclose(fit,[.008,-.006,0],atol=.0001)
    assert np.allclose(detail.rigid(fit)[:2,:2],np.eye(2))
    assert detail.correction(delta,np.r_[1.,1.,np.zeros(6)]) is None
    assert np.allclose(detail.reference([]),np.eye(3))
    smooth=detail.regularize(dict(times=np.arange(6)/15,matrices=np.array([
        [[200+i%2,0,i*3],[0,200+i%2,5],[0,0,1]] for i in range(6)],float)))['matrices']
    assert np.ptp(smooth[:,0,0])<.6
    assert np.allclose(smooth[:,0,2],np.arange(6)*3)
    # Look-ahead must not mix adjacent video frames, freeze the first frame,
    # or drop the tail. Use a colour change as a visible clock in both views.
    out=folder/'closeup'
    out.mkdir()
    raw=out/'clock.mp4'
    sp.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i',
            'color=red:size=384x384:r=30:d=1.2,drawbox=c=blue:t=fill:enable=gte(t\\,.6)',
            '-f','lavfi','-i','sine=f=480:d=1.2','-c:v','libx264','-c:a','aac',str(raw)],check=True)
    p=sample()
    p.update(quad=[0.,0.,1.,0.,0.,1.,1.,1.],scene='handcam')
    (out/'review.notescope.json').write_text(json.dumps(p),'utf8')
    job=dict(meta=core.probe(raw),start=.2,seconds=.8,preview=False,mix=None,frame_rate=30)
    script=Path(arcade.__file__).parent/'render.py'
    for preview in (True,False):
        job['preview']=preview
        (out/'job.json').write_text(json.dumps(job),'utf8')
        sp.run([sys.executable,'-B','-X','utf8',str(script),str(out)],check=True)
    assert (out/'preview.png').is_file() and not (out/'tracked-focus.mp4').exists()
    with Image.open(out/'preview.png') as preview:
        check_credit(np.asarray(preview.crop((1500,1058,1900,1074)).convert('RGB'))[None])
    stats=json.loads((out/'closeup.json').read_text('utf8'))
    assert stats['frames']==24 and stats['locked']==0 and stats['moving'] is False
    video=out/'NoteScope.mp4'
    assert core.probe(video)['audio']=='aac'
    stripe=sp.check_output(['ffmpeg','-v','error','-i',str(video),'-an','-vf',
        'crop=1400:8:0:414,format=rgb24','-f','rawvideo','-'])
    x=np.frombuffer(stripe,np.uint8).reshape(-1,8,1400,3)
    left=x[:,:,405:445].mean((1,2)).argmax(-1)
    right=x[:,:,1100:1150].mean((1,2)).argmax(-1)
    assert np.array_equal(left,right) and list(left)==[0]*12+[2]*12

def test_two_stars_one_key():
    # A pink head and a clean tail can share the same landing frame.
    hits=[(1.052,1,4,None),(1.054,2,4,1),(1.054,3,2,None),(1.082,4,4,None)]
    places=arcade.star_positions(hits,30,1.02)
    assert places=={1:(-32,True),2:(0,True),3:(0,False),4:(0,False)}
    assert arcade.star_positions(hits,60,1.02)==places
    image=Image.new('RGB',(140,80),'black')
    for _,idx,_,grade in hits[:2]:
        dx,grouped=places[idx]
        arcade.star_flash(ImageDraw.Draw(image),88+dx,38,0.,grade,grouped)
    for x,c in [(56,arcade.lemon),(88,arcade.light[1])]:
        colors={rgb for _,rgb in image.crop((x-11,27,x+12,50)).getcolors()}
        assert Image.new('RGB',(1,1),c).getpixel((0,0)) in colors and (255,255,255) in colors


def test_verified_miss_bounds():
    notes=[dict(t=float(i),k=1,type='tap') for i in range(1,7)]
    p=dict(notes=notes,offset=0.,model_review=dict(mode='practice'))
    values={i:dict(grade='PERFECT')for i in range(1,7)}
    values[2]=dict(grade='UNCERTAIN')
    values[4]=dict(grade='MISS')
    data=dict(source='top',predicted=[80.,80.],actual=80.,status='within_range',
              pending=1,unpriced=0,whole_chart=True)
    def bound(**params):
        p['score_review']=dict(data,**params)
        result=core.judgement_chain(p,values)
        p['model_review']['chain']=result
        assert result['pending']==1
        core.constrain_chain(p)
        core.constrain_chain(p)
        assert result['pending']==1 and values[2]['grade']=='UNCERTAIN'
        return core.result_hud(p)
    assert bound()['max_combo']==3
    assert bound(actual=60.)['max_combo_range']==[2,3]
    assert bound(source='unreadable')['max_combo'] is None
    assert bound(unpriced=1)['max_combo'] is None
    assert bound(status='mismatch',actual=79.,conflicts=[{}])['max_combo']==3
    assert bound(status='mismatch',actual=81.,conflicts=[{}])['max_combo'] is None
    assert bound(actual=None,counter={'MISS':1})['max_combo']==3
    assert bound(counter={'MISS':2})['max_combo'] is None
    assert bound(actual=float('nan'))['max_combo'] is None
    p['model_review']['mode']='test'
    assert bound()['max_combo'] is None
    p['model_review']['mode']='practice'
    values[4]['grade']='GOOD'
    assert bound()['combo']=='FC' and bound()['max_combo']==6
    values[4]['grade']='PERFECT'
    assert bound()['combo'] is None
    p.update(clip=True,discarded=1,window=[1.,7.])
    p['notes']=[*notes,dict(t=10.,k=5,type='tap')]
    p['model_review']['chain']=core.judgement_chain(p,values,p['window'])
    p['score_review']=dict(data,whole_chart=False,start_reading=13.)
    core.constrain_chain(p)
    assert core.result_hud(p)['max_combo']==6 and core.result_hud(p)['combo'] is None
    # A possible hit that straddles the observed MISS must keep both orders.
    p.update(notes=notes,clip=False,discarded=0)
    values[4]=dict(grade='MISS',onset=2.12)
    assert bound()['max_combo_range']==[3,4]


def test_combo_and_routes():
    p=sample()
    ev=p['events']
    notes=p['notes']
    notes[2]['k']=5
    notes[2]['slide']=dict(start=1,route='z5',shape='normal')
    core.chart_identity(ev[2],notes[2])
    assert arcade.star_label(ev[2])=='★1z5★'
    for route,key in [('V35',5),('pp7',7),('qq2',2),('w5',5),('>6',6),('v7-4',4)]:
        note=dict(type='slide',slide=dict(start=1,route=route),part='滑尾',k=key)
        core.chart_identity(ev[2],note)
        assert arcade.star_label(ev[2])=='★1'+route+'★'
    head=dict(nt='BREAK',slide_route='1z5',slide_shape='normal')
    core.chart_identity(head,notes[0])
    assert arcade.star_label(head)=='BREAK' and 'slide_route' not in head
    assert arcade.star_label(dict(nt='TAP',star_head=True))=='TAP'
    # A missing path never turns into a guessed route, and opposite angles
    # stay distinct when two tails hit one key at once.
    core.chart_identity(ev[2],dict(type='slide',k=3,slide=dict(start=1,route='z5')))
    assert 'slide_route' not in ev[2]
    p=dict(offset=0,notes=[dict(t=i*.1,len=0.,type='tap',k=1) for i in range(6)],
           model_review=dict(mode='test'),max_combo=6,combo='AP+',achievement=101.)
    values={i:dict(grade='CRITICAL_PERFECT') for i in range(1,7)}
    values[2]['grade']='PERFECT'
    def run():
        p['model_review']['chain']=core.judgement_chain(p,values)
        return core.result_hud(p)
    result=run()
    assert result['max_combo']==6 and result['combo']=='AP' and result['achievement'] is None
    values[3]['grade']='GREAT'
    values[5]['grade']='GOOD'
    result=run()
    assert result['combo']=='FC' and result['max_combo']==6
    values[2]['grade']='MISS'
    result=run()
    assert result['combo'] is None and result['max_combo']==4
    # A late MISS resets only after the three intervening hits.
    values[2]['onset']=.405
    result=run()
    assert result['max_combo']==4
    values[2]['onset']=.51
    assert run()['max_combo']==5
    values[4]['grade']='UNCERTAIN'
    result=run()
    assert result['max_combo'] is None and result['max_combo_range']==[2,5]
    values[2]['grade']='NORMAL'
    result=run()
    assert result['combo'] is None and result['max_combo_range']==[3,6]
    values[4]['grade']='PERFECT'
    p['clip']=True
    assert run()['combo'] is None
    p['clip']=False
    values[5]['grade']='P1'
    values[3]['grade']='NORMAL'
    assert run()['combo']=='AP'
    job=dict(closed=True,rows=[dict(i=k) for k in values],final=values,window=[0.,2.])
    assert core.review_chain(p,job)['badge']=='AP'
    assert core.review_chain(p,dict(job,focused=True)) is None
    assert core.review_chain(p,dict(job,unassigned=[1])) is None
    values.pop(1)
    assert core.review_chain(p,job) is None
    # Appearance is exactly the same for a star head and a regular TAP.
    p=sample()
    t=arcade.frame(p,9,9)
    # Every header marker has a solid, text-free centre above its count.
    for column, colour in enumerate(arcade.light):
        x=179+41*column
        area=t.crop((x-8,380,x+9,397)).convert('RGB')
        assert area.getcolors()==[(17*17, ImageColor.getrgb(colour))]
    hit=dict(p['events'][1])
    a=arcade.panel(t,p,[hit],1,hit['t'],True)
    b=arcade.panel(t,p,[dict(hit,star_head=True)],1,hit['t'],True)
    assert a.tobytes()==b.tobytes()
    with patch.object(arcade,'note_label',wraps=arcade.note_label) as label:
        e=dict(p['events'][2],slide_route='1z5')
        arcade.panel(t,p,[e],1,e['t'],True)
        assert [v.args[3]for v in label.call_args_list].count('★1z5★')==2




def test_button_export(folder):
    """Run actual preview and encoding on a moving machine with its line off."""
    try:import cv2,button_rim
    except ImportError:return
    import sight
    from test_layout import physical_keys
    out=folder/'buttons'
    out.mkdir()
    raw=out/'machine.mp4'
    # Use a real codec so this covers time sampling, sensing and both render paths.
    cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','gray','-s','400x400',
         '-framerate','30','-i','-','-c:v','libx264','-threads','2','-crf','15','-pix_fmt','yuv420p',str(raw)]
    with sp.Popen(cmd,stdin=sp.PIPE) as pipe:
        for n in range(36):
            im,_=physical_keys(n=n,dx=round(1.8*math.sin(n/6)),cover=9<n<19)
            pipe.stdin.write(im.tobytes())
        pipe.stdin.close()
        assert pipe.wait(timeout=30)==0
    meta=core.probe(raw)
    view=sight.layout(meta,dict(scene='handcam'))
    assert view['left_view']['method']=='button_rings',view
    p=sample()
    p.update(view)
    (out/'review.notescope.json').write_text(json.dumps(p),'utf8')
    job=dict(meta=meta,start=.10,seconds=.6,preview=True,mix=None,frame_rate=30)
    for preview in (True,False):
        job['preview']=preview
        (out/'job.json').write_text(json.dumps(job),'utf8')
        sp.run([sys.executable,'-B','-X','utf8',str(Path(arcade.__file__).parent/'render.py'),str(out)],check=True)
    stats=json.loads((out/'closeup.json').read_text('utf8'))
    assert stats['frames']==18 and stats['locked']>=15 and stats['method']=='button_rings',stats
    assert (out/'review.html').is_file() and (out/'NoteScope.mp4').stat().st_size>0
    with Image.open(out/'preview.png') as image:
        assert image.size==(1920,1080)
        check_credit(np.asarray(image.crop((1500,1058,1900,1074)).convert('RGB'))[None])
    print('PASS no-judgement-line preview + video',stats)


if __name__=='__main__':
    test_verified_miss_bounds()
    test_combo_and_routes()
    test_two_stars_one_key()
    panels()
    intervals()
    alignment()
    with tempfile.TemporaryDirectory() as name:
        folder=Path(name)
        sp.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=blue:s=480x480:d=1.2:r=60',
                '-f','lavfi','-i','sine=f=320:d=1.2','-c:v','libx264','-c:a','aac',str(folder/'test.mp4')],check=True)
        for rate in (30,60):movie(folder,rate)
        test_closeup(folder)
        test_button_export(folder)
    print('PASS 101% live gauge, BREAK bounds, frame colors, star and WiFi feedback, camera clock and mux')
