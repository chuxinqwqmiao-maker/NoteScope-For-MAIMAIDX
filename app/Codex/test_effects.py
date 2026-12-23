"""Synthetic judgement tiles and offline MCP round trips, with an isolated library."""
import json,math,os,subprocess as sp,tempfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
from test_model import call,blocked,review as mr
import calibrate,hit_effect as he,practice_db,server,sight

def tile(color=None,direction='FAST',ring=False):
    im=Image.new('RGB',(180,140),'#1a1526')
    draw=ImageDraw.Draw(im)
    draw.line((0,30,180,30),'white',2)
    draw.text((71,67),direction,fill='#008aff' if direction=='FAST' else '#fa3030')
    if ring:draw.ellipse((73,12,107,46),outline='#ff448f',width=5)
    if color:
        for x,y in ((61,14),(115,23),(67,42),(102,49)):
            draw.polygon([(x+r*math.sin(i*math.pi/5),y-r*math.cos(i*math.pi/5))
                          for i in range(10) for r in [4 if i%2 else 9]],color)
    return im

pink,green,yellow='#ff448f','#38e566','#fada19'
base=tile()
def test(folder):
    os.environ['NOTESCOPE_LIBRARY']=str(folder/'isolated.sqlite3')
    schema={t['name']:t['inputSchema']['properties'] for t in server.tools}
    for key in ('analyze_by_ai','practice','model_start'):
        assert 'fast_late' in schema['notescope_'+key]['judge_display']['enum']
    assert 'judge_display' not in schema['notescope_test']
    blocked('test',judge_display='fast_late')
    for tool,field in [('model_read','marks'),('verify','decisions')]:
        assert set(schema['notescope_'+tool][field]['items']['properties']['effect']['enum'])=={'pink','green','yellow'}
    r=dict(i=1,kind='TAP',label='3',times=[.965,1.06,1.155],q=1)
    for im in (tile(yellow),tile(ring=True),tile(direction='LATE'),tile('#00c8ed')):
        assert not he.inspect(r,[base,im,im])
    assert not he.inspect(r,[tile(pink)]*3)
    assert not he.inspect(dict(r,kind='SLIDE'),[base,tile(pink),tile(pink)])
    good=dict(noteId=2,grade='GOOD',direction='LATE',frame=3,effect='green')
    great=dict(noteId=1,grade='GREAT',direction='FAST',frame=2,effect='pink')
    assert he.reason(r,{'green':[3]},good)
    assert he.reason(r,{'green':[2,3],'pink':[1,2]},good)
    assert he.reason(dict(r,times=[.9,1.06,1.06]),{'green':[2,3]},good)
    near=dict(r,nearby=[dict(q=.81)])
    assert he.reason(near,{'pink':[2,3]},great)
    assert he.reason(near,{'pink':[1,2,3]},dict(great,fresh=True))
    assert not he.reason(near,{'pink':[2,3]},dict(great,fresh=True))
    vid=folder/'fixture.mp4';chart=folder/'chart.csv'
    sp.run(['ffmpeg','-v','error','-f','lavfi','-i','color=size=400x400:duration=4:rate=30','-c:v','libx264',str(vid)],check=True)
    chart.write_text('0,1,tap,0\n.5,2,tap,0\n1,3,break,0\n1.5,4,tap,0\n2,5,tap,0\n2.2,5,tap,0\n','utf8')
    ask,_=call('vision');cid=ask['check_id']
    vidid=call('vision',check_id=cid,code=mr.checks[cid][1])[0]['vision_id']
    args=dict(video=str(vid),chart=str(chart),scene='handcam',offset=1,vision_id=vidid)
    geom=dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
    frames={1:[base,tile(pink),tile(pink)],2:[base,tile(green,'LATE'),tile(green,'LATE')],
            3:[base,tile(yellow),tile(yellow)],4:[base]*3,5:[base]*3,6:[base,tile(pink),tile(pink)]}
    imgs={(i,k):im for i,tiles in frames.items() for k,im in enumerate(tiles)}
    def fixture_frames(meta,area,rows):
        return {(r['i'],k):imgs.get((r['i'],k),base) for r in rows for k in range(len(r['times']))}
    with patch.object(sight,'layout',return_value=geom),patch.object(mr,'frames',side_effect=fixture_frames):
        blocked('analyze_by_ai',judge_display='bad',**args)
        for display,mode in [('auto','analyze_by_ai'),('fast_late','analyze_by_ai'),('text','analyze_by_ai'),('fast_late','practice')]:
            start,_=call(mode,review_scope='full',**args,**({} if display=='auto' else dict(judge_display=display)))
            key=start['review_id'];j=mr.get(key)
            assert start['judge_display']==display and 'effect_candidates' not in str(start)
            read=dict(review_id=key,code=j['pin'])
            if display=='text':
                assert not j['effect_hints']
                blocked('model_read',**read,marks=[great])
                continue
            blocked('model_read',**read,marks=[dict(great,effect='green')])
            page,_=call('model_read',**read,marks=[great],uncertain=[4])
            assert page['items'][0]['first']['effect']=='pink'
            assert page['items'][1]['effect_candidates']=={'green':[2,3]}
            assert page['items'][-1]['nearby'][0]['noteId']==5
            opts=dict(review_id=key,code=j['verify_code'])
            votes={1:great,2:good,3:dict(noteId=3,grade='NORMAL'),
                   4:dict(noteId=4,grade='GREAT',frame=2,**({'effect':'pink'} if display=='auto' else {})),
                   5:dict(noteId=5,grade='NORMAL'),6:dict(great,noteId=6)}
            visible=[votes[x['noteId']] for x in page['items']]
            blocked('verify',**opts,decisions=[dict(great,box=[11,11,50,36]),*visible[1:]])
            done,_=call('verify',**opts,decisions=visible)
            assert done['effect_count']==2 and done['marks']==2
            assert done['uncertain']==([4,6] if display=='auto' else [3,4,6])
            if mode=='practice':
                assert not done.get('collection') and practice_db.stats()['samples']==0
            else:
                assert not practice_db.path().exists()
                out=folder/display;out.mkdir()
                calibrate.save(j,dict(window=[0,4],source_stamp=j['stamp']),out)
                report=json.loads((out/'calibration.json').read_text('utf8'))
                assert report['rows'][1]['decision']==good
                assert '绿色星簇' in j['marks'][2]['event']['memo']
                assert (out/'audit.html').is_file()
    print('PASS effect candidates, timing, duplicate protection, text mode, audit, training and ONNX isolation')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:test(Path(tmp))
