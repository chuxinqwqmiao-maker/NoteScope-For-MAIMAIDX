"""Exercise preflight, late denial and recovery through the real MCP surface."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_model import ds, review
import export_dir
import music_source
import neural
import session_store
import sight
import test_prep

server=ds.server


def rpc(tool, *, error=False, **args):
    reply=server.rpc(dict(method='tools/call',params=dict(name='notescope_'+tool,arguments=args)))
    message=reply['content'][0]['text']
    assert bool(reply.get('isError'))==error,message[:700]
    return json.loads(message)


def synthetic(job,*args,**kwargs):
    job.update(final={},signals={},sampling={},model_id='synthetic',closed=True,at=len(job['rows']))
    for row in job['rows']:
        i=row['i']
        job['signals'][i]=[]
        job['final'][i]=(neural.pending(i,'uncertain') if i==2 else
                         dict(noteId=i,grade='NORMAL',source='feedback',score=.98,frame=2))
        neural.record(job,row)
    return neural.response(job)


def run(root):
    schemas={t['name']:t['inputSchema'] for t in server.tools}
    for name in ('ready','test','render','task'):
        schema=schemas['notescope_'+name]
        assert 'output_dir' in schema['properties'] and 'output_dir' not in schema['required']
    video,chart=root/'input.mp4',root/'test.csv'
    subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i','color=blue:s=480x480:r=30:d=2',
                    '-an','-pix_fmt','yuv420p',str(video)],check=True)
    chart.write_text(''.join(f'{k*.06:.3f},{k%8+1},TAP\n' for k in range(25)),'utf8')
    args=dict(video=str(video),chart=str(chart),scene='handcam',offset=.25,level=4)
    view=dict(scene='handcam',ring=[.1,.1,.8,.8],capture=None,cabinet=[0,0,1,1])
    blocked,first,second,third=(root/p for p in ('不可写','预检目录','预览目录','成片目录'))
    blocked.write_bytes(b'keep me')
    only_bad=patch.object(export_dir,'candidates',return_value=[blocked])
    with only_bad, patch.object(neural,'ready',side_effect=AssertionError('late preflight')), \
            patch.object(review,'start',side_effect=AssertionError('analysis started')):
        for name,x in [('ready',dict(video=str(video))),('test',args)]:
            result=rpc(name,error=True,**x)
            assert result['code']=='NS_OUTPUT_UNAVAILABLE' and result['stage']=='output_preflight'
    # Keep the calibration ticket small and the output choice separate from timing.
    with patch.object(export_dir,'candidates',return_value=[first,second]), \
            patch.object(neural,'ready',return_value={}),patch.object(sight,'describe',return_value={'code':'OK'}), \
            patch.object(test_prep,'overview',return_value=server.Image.new('RGB',(64,64))), \
            patch.object(test_prep,'candidates',return_value=[]):
        prepared=rpc('ready',video=str(video),output_dir=str(blocked))
    assert prepared['output_fallback'] and prepared['output_dir']==str(first)
    ticket=test_prep.tickets[prepared['test_id']]
    ticket.update(sync_id=prepared['test_id'],calibrated=args,chart_sig=music_source.sig({'video':str(chart)}))
    short=dict(video=str(video),sync_id=ticket['sync_id'],ai_review=False)
    with patch.object(sight,'layout',return_value=view),patch.object(neural,'run',side_effect=synthetic) as infer:
        result=rpc('test',**short)
        assert infer.call_count==1
        assert result['output_fallback'] and result['output_dir']==result['render_args']['output_dir']==str(first)
        tid=result['task_id']
        snap=session_store.document(server.HOST,tid)['snapshot']
        assert snap['destination']['output_dir']==str(first)
        review.sessions.clear()
        # Simulate a pre-upgrade checkpoint without any saved output settings.
        state=session_store.document(server.HOST,tid)
        state['snapshot'].pop('destination')
        folder=session_store.directory(server.HOST,tid)
        session_store.save(folder/'task.json',state)
        with patch.object(export_dir,'candidates',return_value=[blocked]):
            err=rpc('task',error=True,action='resume',task_id=tid)
            assert err['code']=='NS_OUTPUT_UNAVAILABLE' and err['task_id']==tid
            assert state==session_store.document(server.HOST,tid)
        with patch.object(export_dir,'candidates',return_value=[first]):
            old=rpc('task',action='resume',task_id=tid,output_dir=str(blocked))
        assert old['render_args']['output_dir']==str(first) and old['output_fallback']
        render=old['render_args']
        before=session_store.document(server.HOST,tid)
        with patch.object(export_dir,'candidates',return_value=[blocked]):
            err=rpc('render',error=True,**dict(render,output_dir=str(blocked),preview=True))
            assert err['code']=='NS_OUTPUT_UNAVAILABLE' and err['stage']=='preview' and err['task_id']==tid
            assert not server.jobs and not sight.tickets
            assert before==session_store.document(server.HOST,tid)
        resolve=Path.resolve
        def deny(path,*args,**kw):
            if path.parent==first and path.name.startswith('NoteScope-') and kw.get('strict'):
                raise PermissionError('synthetic late denial')
            return resolve(path,*args,**kw)
        opened=[]
        real_open=Path.open
        def deny_reopen(path,mode='r',*args,**kw):
            if path.name=='log.txt' and mode[0] in 'wax':
                if path.exists():
                    raise PermissionError(13,'cannot reopen',str(path))
                stream=real_open(path,mode,*args,**kw)
                opened.append(stream)
                return stream
            return real_open(path,mode,*args,**kw)
        with patch.object(Path,'resolve',deny),patch.object(Path,'open',deny_reopen), \
                patch.object(export_dir,'candidates',return_value=[second]):
            preview=rpc('render',**render,preview=True)
        assert len(opened)==1 and opened[0].closed
        assert preview['state']=='done' and preview['output_dir']==str(second) and preview['output_fallback']
        assert Path(preview['folder']).parent==second and not list(first.iterdir())
        assert rpc('task',task_id=tid,action='status')['output_dir']==str(second)
        review.sessions.clear()
        resumed=rpc('task',action='resume',task_id=tid)
        assert resumed['render_args']['output_dir']==str(second)
        opts=resumed['render_args'].copy()
        opts.pop('output_dir')
        original=Path.mkdir
        def refuse(path,*args,**kw):
            if path.parent==second and path.name.startswith('NoteScope-'):
                raise PermissionError('denied after preview')
            return original(path,*args,**kw)
        with patch.object(Path,'mkdir',refuse),patch.object(export_dir,'candidates',return_value=[third]):
            job=rpc('render',**opts,preview=False)
        assert job['output_fallback'] and job['output_dir']==str(third)
        out=rpc('status',job=job['job'],wait_seconds=90)
        assert out['state']=='done' and out['output_dir']==str(third),out.get('error')
        dest=Path(out['folder'])
        project=json.loads((dest/'review.notescope.json').read_text('utf8'))
        assert project['model_review']['uncertain']==[2] and not project['discarded']
        assert all((dest/p).stat().st_size for p in ('NoteScope.mp4','review.html','inference.json'))
        assert infer.call_count==1 and blocked.read_bytes()==b'keep me'
        last=session_store.document(server.HOST,tid)['snapshot']
        for key in ('marks','pending','pending_review','final','params','bind'):
            assert last[key]==snap[key],key


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        os.environ['NOTESCOPE_TASK_HOME']=str(root/'tasks')
        run(root)
    print('OK export preflight, resume, preview and late fallback')
