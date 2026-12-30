# SPDX-License-Identifier: MIT
"""Offline end-to-end star-tail regression against the published v1.0.3.3 weights.

Only generated, silent footage is accepted. This script never opens a player
recording. The chart and the camera geometry are known by construction.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]/'app'
BUNDLE = '3a543fd150cbbd91f950645bd6e82c4fbee62e853cfae40adbb7e21a9f67964f'


def isolate(tmp, models):
    config = json.loads((models/'judge.bundle.json').read_text('utf-8-sig'))
    payload = json.dumps(config,sort_keys=True,separators=(',',':')).encode()
    if hashlib.sha256(payload).hexdigest()!=BUNDLE:
        raise ValueError('请使用 v1.0.3.3 完整公开包的 models 目录。')
    if hashlib.sha256((models/'judge.onnx').read_bytes()).hexdigest()!=config['judge']:
        raise ValueError('判定权重与清单不一致。')
    for key in ('NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY','NOTESCOPE_DX_MODEL','NOTESCOPE_HOME',
                'NOTESCOPE_STATIC','NOTESCOPE_CHARTS','NOTESCOPE_R61_MODELS','DSH_HOME','CODEX_HOME',
                'HOME','USERPROFILE','TMP','TEMP','TMPDIR','APPDATA','LOCALAPPDATA'):
        os.environ[key] = str(tmp/key.lower())
        if not key.startswith('NOTESCOPE_'):
            Path(os.environ[key]).mkdir(exist_ok=True)
    os.environ.update(NOTESCOPE_R8_MODELS=str(models.parent/'supplements/r8/models'),
                      NOTESCOPE_R16_MODELS=str(models.parent/'supplements/r16/models'),
                      NOTESCOPE_JUDGE_MODEL=str(models/'judge.onnx'),NOTESCOPE_DEVICE='cpu',
                      NOTESCOPE_TEST='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    os.environ.pop('CODEX_THREAD_ID',None)
    sys.dont_write_bytecode = True


def fixture(tmp):
    import numpy as np
    import cv2
    import sequence_review as sequence
    from test_tail_feedback import banner
    video = tmp/'simulation.mp4'
    chart = tmp/'simulation.txt'
    chart.write_text('(120){4}1-5[4:1],,,8-4[4:1],,,3-7[4:1],,E','utf8')
    blank = np.full((640,640,3),22,np.uint8)
    panels = {}
    # Only the tails receive evidence. The three heads must stay uncertain.
    for key,start,tile in [(5,77,banner('TOO LATE')), (4,99,banner('FAST',(235,58,162))),
                          (7,145,banner('FAST',(28,70,216),'GREAT'))]:
        pixels = np.array(tile)
        if key==4:
            # A yellow interference pattern surrounds the pink FAST banner.
            pixels[:21] = (250,191,28)
            pixels[58:] = (245,180,19)
        matrix = np.asarray(sequence._strip_map(640,key,90)).reshape(2,3)
        img = cv2.warpAffine(pixels,matrix,(640,640),borderValue=(22,22,22))
        for frame in range(start,start+6):
            panels[frame] = img
    cmd = ['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24',
           '-s','640x640','-r','30','-i','-','-an','-c:v','libx264','-threads','1',
           '-preset','ultrafast','-crf','13','-pix_fmt','yuv420p',str(video)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for frame in range(210):
            proc.stdin.write(panels.get(frame,blank).tobytes())
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError('合成测试视频生成失败。')
    return video,chart


def run(tmp,client,models):
    isolate(tmp,models)
    sys.path.insert(0,str(ROOT/client))
    from test_model import call
    import server
    import sight
    import cv2
    cv2.setNumThreads(1)
    video,chart = fixture(tmp)
    geom = dict(scene='handcam',ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1],quad=None)
    info,_ = call('info')
    assert info['version']=='1.0.3.3'
    assert info['tail_feedback']['revision']==1 and info['tail_feedback']['opencv']
    with (patch.object(sight,'describe',return_value={'code':'OK','layout':'handcam'}),
          patch.object(sight,'layout',return_value=geom),
          patch.object(server.music_source,'get',side_effect=AssertionError('offline only'))):
        ready,_ = call('ready',video=str(video))
        sync,_ = call('chart',test_id=ready['test_id'],video=str(video),chart=str(chart),
                      scene='handcam',chart_type='dx',offset=1.,start=0.,seconds=7.,scope='full')
        result,_ = call('test',**sync['test_args'])
        assert result['r16']['state']=='complete' and result['r16']['applied']==0
        assert result['grades']=={'UNCERTAIN':3,'MISS':1,'GREAT':2},result['grades']
        assert result['tail_recovered']=={'too_late':1,'center_strip':1,'printed_grade':1}
        assert result['next_action']=='notescope_render' and result['ai_review']['initial']==3
        assert result['ai_review']['reason']=='pending_rate_exceeded' and 'pending_args' not in result
        assert '3/6' in result['notice'] and '8%' in result['notice']
        assert result['ai_review']['remaining']==3 and result['ai_review']['applied']==0
        args = dict(result['render_args'],output_dir=str(tmp),chart_type='dx',note_total=6,scope='full')
        preview,_ = call('render',**args,preview=True)
        assert preview and "3/6" in preview["notice"]
        task,_ = call('render',**args)
        reply,_ = call('status',job=task['job'],wait_seconds=110)
        assert reply['state']=='done',str(reply)[:420]
    folder = Path(reply['folder']).resolve()
    assert folder.is_relative_to(tmp)
    report = json.loads((folder/'inference.json').read_text('utf8'))
    assert report['tail_recovered']==result['tail_recovered']
    with (folder/'events.csv').open(encoding='utf-8-sig',newline='') as f:
        events = [e for e in csv.DictReader(f) if e['状态']=='星星判定条复查']
    assert [(e['位置'],e['判定'],e['快慢']) for e in events]==[
        ('5键','MISS','—'),('4键','GREAT','FAST'),('7键','GREAT','FAST')]
    assert [round(float(e['扣分下限']),4) for e in events]==[25,5,5]
    assert all(e['扣分下限']==e['扣分上限'] for e in events)
    assert "3/6" in reply["notice"] and "8%" in reply["notice"]
    assert reply["model_review"]["ai_review"]["pages"] == 0
    assert "pending_rate_exceeded" in (folder/"review.html").read_text("utf8")
    viewer = reply['viewer']
    assert all(Path(viewer[k]).is_file() for k in ('html','zip','video'))
    with ZipFile(viewer['zip']) as archive:
        assert archive.testzip() is None
    assert not Path(os.environ['NOTESCOPE_LIBRARY']).exists()
    print(client,'通过 · 合成视频 7 秒，三颗星星尾按预期计分，三颗无证据星头待核。')


if __name__=='__main__':
    if not __debug__:
        sys.exit('请在开启断言的 Python 环境中运行。')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client',choices=('Codex','DSH'),required=True)
    parser.add_argument('--models',type=Path,required=True)
    opts = parser.parse_args()
    with TemporaryDirectory(prefix='ns-tail-') as folder:
        run(Path(folder).resolve(),opts.client,opts.models.resolve(strict=True))
