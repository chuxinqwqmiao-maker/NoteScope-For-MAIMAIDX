"""Offline protocol regression tests. No API requests or OCR."""
import sys,tempfile,subprocess as sp,os,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'plugins'/'notescope'))
import codex_server as ds
ds.server.serve=lambda name:None
ds.main()
review=ds.model
# Exercise archived algorithms in-process. Never register their tools with MCP.
_LEGACY={'notescope_model_start':'review','notescope_practice':'practice','notescope_analyze_by_ai':'analyzeByAI'}
def _fixture(name,x):
    if name not in _LEGACY:return ds.execute(name,x)
    if name!='notescope_model_start' and set(x)&{'pipeline','training','judge_model'}:
        raise ValueError('旧流程的模式参数不兼容')
    return ds.server._route(name,x,_LEGACY)

def call(n,**x):
    name='notescope_'+n
    if name in _LEGACY or n in ('reconcile','verify','task','status','render'):
        import practice_delivery
        return ds.run_usage.dispatch(ds.server.HOST,lambda k,a:practice_delivery.execute(_fixture,k,a),name,x)
    return ds.dispatch(name,x)
def blocked(n,**x):
    try:call(n,**x)
    except ValueError:return
    raise AssertionError(n+' should not succeed')
def test():
    info,_=call('info')
    assert info['ai_review'] and 'notescope_pending' in info['tools']
    assert info['ai_review_limit_percent']==8 and info['r16']['expected']==10
    assert info['natural_workflow']=='test' and info['delivery_policy']=='notescope_only'
    assert info.get('natural_first_tool',info.get('first_tool'))=='notescope_ready'
    assert info['local_judgement'] and len(info['tools'])==20
    version=json.loads((Path(__file__).resolve().parent/'plugins'/'notescope'/'.codex-plugin'/'plugin.json').read_text('utf-8-sig'))['version']
    assert info['version']==info['workflow']==ds.server.SERVICE_VERSION==version
    verdict=next(t for t in ds.server.tools if t['name']=='notescope_verify')['inputSchema']['properties']['decisions']['items']
    assert 'text_issue' not in verdict['properties']
    assert info['default_workflow']=='test' and info['modes']=={'test':'onnx_then_review'}
    assert set(info['tools']).isdisjoint(_LEGACY)
    for name in _LEGACY:
        try:ds.dispatch(name,{})
        except ValueError as e:assert '/ns test' in str(e)
        else:raise AssertionError(name)
    assert info['platform']=='Codex' and info['default_token_budget'] is None and info['token_budget_enabled'] is False
    assert not any('changes' in t or 'local_scan' in t for t in info['tools'])
    blocked('inspect',video='invalid')
    challenge,img=call('vision')
    assert img['type']=='image'
    blocked('vision',**dict(check_id=challenge['check_id'],code='invalid'))
    a,img=call('vision')
    key=a['check_id']
    ticket=review.checks[key][1]
    assert ticket not in str(a)
    vid=call('vision',check_id=key,code=ticket)[0]['vision_id']
    blocked('vision',check_id=key,code=ticket)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'fixture.mp4'
        sp.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=400x400:duration=4:rate=30','-c:v','libx264',str(path)],check=True)
        chart=Path(tmp)/'chart.csv'
        chart.write_text('\n'.join(f'{i/10},{1+i%8},tap,0' for i in range(42)),encoding='utf8')
        x=dict(video=str(path),pipeline='vision',scene='handcam',chart=str(chart),offset=-.5,start=.1,seconds=3.4)
        # Simulate geometry only. Model answers below are test data.
        review.sight.layout=lambda m,z:dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
        blocked('model_start',**x)
        a,im=call('model_start',review_scope='full',vision_id=vid,**x)
        assert im['mimeType']=='image/jpeg' and a['count']==30 and a['pages']==2
        k=a['review_id']
        j=review.get(k)
        assert j['pin'] not in str(a)
        blocked('model_read',review_id=k,code='000000',marks=[])
        blocked('render',review_id=k,output_dir=tmp,**x)
        blocked('model_read',review_id=k,code=j['pin'],marks=[dict(noteId=32,frame=2,grade='PERFECT')])
        blocked('model_read',review_id=k,code=j['pin'],marks=[dict(noteId=1,frame=2,grade='GOOD')])
        assert j['at']==0
        old=j['pin']
        a,im=call('model_read',review_id=k,code=old,marks=[dict(noteId=10,frame=2,grade='GREAT')],uncertain=[11])
        assert a['page']==2 and im and a['count']>0
        blocked('model_read',review_id=k,code='invalid',marks=[])
        a,_=call('model_read',review_id=k,code=j['pin'],marks=[])
        assert a['state']=='verify'
        blocked('render',review_id=k,output_dir=tmp,**x)
        blocked('verify',review_id=k,code=j['verify_code'],decisions=[])
        a,_=call('verify',review_id=k,code=j['verify_code'],decisions=[dict(noteId=10,frame=2,grade='GREAT'),dict(noteId=11,grade='UNCERTAIN')])
        assert a['state']=='done' and a['marks']==1 and a['uncertain']==[11]
        args=dict(x,review_id=k,output_dir=tmp,preview=True)
        blocked('render',**dict(args,offset=-.42))
        blocked('render',**dict(args,events=[dict(noteId=7,grade='GOOD')]))
        out,img=call('render',**args)
        assert out['statistics']['confirmed']==1 and out['statistics']['pending']==1 and img
    r={i:dict(kind='TAP',rect=[.1,.2,.3,.3],a=0,times=[t]*3) for i,t in [(1,.3),(2,.352)]}
    a=dict(noteId=1,frame=1,grade='GREAT',direction='FAST')
    b=dict(a,noteId=2,grade='GOOD')
    assert len(review.record(dict(marks={}),r,[a,b],[])[0])==2
    try:review.record(dict(marks={}),r,[a,dict(b,grade='GREAT')],[])
    except ValueError:pass
    else:raise AssertionError('duplicate same label')
    print('PASS | visual check | no OCR fallback | coverage | clip binding | model responses | pending')
if __name__=='__main__':test()
