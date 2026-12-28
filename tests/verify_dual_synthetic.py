# SPDX-License-Identifier: MIT
"""Optional CPU integration check. Accept model files only, never a player video."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]/'app'
BUNDLE = '3a543fd150cbbd91f950645bd6e82c4fbee62e853cfae40adbb7e21a9f67964f'
PATTERNS = [
    ('CRITICAL_PERFECT',96,18,65), ('GREAT',66,17,55), ('GOOD',72,18,55),
    ('CRITICAL_PERFECT',112,20,65), ('GREAT',72,18,55), ('PERFECT',96,18,55),
    ('CRITICAL_PERFECT',112,18,65), ('blank',0,0,0),
]


def chip(grade,w,h,y):
    import arcade
    from PIL import Image
    colors = {'CRITICAL_PERFECT':'#ffdd19','PERFECT':'#ffbd14','GREAT':'#ff339c','GOOD':'#52f552'}
    text = 'PERFECT' if grade=='CRITICAL_PERFECT' else grade
    base = Image.new('RGB',(180,140),'#232038')
    word = arcade.letters(text,colors[grade]).resize((w,h),Image.Resampling.LANCZOS)
    base.paste(word,(90-w//2,y-h//2),word)
    if grade=='CRITICAL_PERFECT':
        small = arcade.letters('CRITICAL','#ffea24').resize((round(w*.64),round(h*.57)),Image.Resampling.LANCZOS)
        base.paste(small,(90-small.width//2,y-h//2-small.height+1),small)
    return base


def fixture(tmp,notes,expected):
    import cv2
    import numpy as np
    import test_dual_review
    cv2.setNumThreads(2)
    src = tmp/'base.avi'
    target = tmp/'words.avi'
    test_dual_review.make_fixture(src)
    cap = cv2.VideoCapture(str(src))
    size = (1536,768)
    wr = cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'MJPG'),30,size)
    overlays = []
    try:
        if not cap.isOpened() or not wr.isOpened():
            raise RuntimeError('MJPEG encoder unavailable')
        for i,n in enumerate(notes,1):
            if expected[i][0]=='blank':
                continue
            a = math.radians(22.5+(n['k']-1)*45)
            img = np.asarray(chip(*expected[i]))[:,:,::-1].copy()
            mat = np.float32([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
            step = 182/.454*.41/180.
            dest = np.float32([1152,384])+np.float32([math.sin(a),-math.cos(a)])*182/.454*.348
            aff = np.hstack([step*mat,(dest-step*mat@np.float32([90,70]))[:,None]])
            # Only the right panel contains letters. The two panels share lane motion.
            mask = np.any(img!=img[0,0],axis=2).astype(np.uint8)
            mask = cv2.dilate(mask,np.ones((9,9),np.uint8))
            px = cv2.warpAffine(img,aff,size)
            yx = np.nonzero(cv2.warpAffine(mask,aff,size,flags=cv2.INTER_NEAREST))
            overlays.append((round((n['t']+.6)*30)+1,yx,px[yx].copy()))
        for t in range(324):
            ok,im = cap.read()
            if not ok:
                raise ValueError('Missing synthetic frame')
            frame = cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
            for start,yx,data in overlays:
                if start<=t<start+7:
                    frame[yx] = data
            wr.write(frame)
    finally:
        wr.release()
        cap.release()
    return target


def run(tmp,client,models):
    for key in ('NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY','NOTESCOPE_DX_MODEL','NOTESCOPE_CHARTS',
                'NOTESCOPE_R61_MODELS','DSH_HOME','CODEX_HOME'):
        os.environ[key] = str(tmp/key.lower())
    os.environ.update(NOTESCOPE_R8_MODELS=str(models.parent/'supplements/r8/models'),
                      NOTESCOPE_R16_MODELS=str(models.parent/'supplements/r16/models'),
                      NOTESCOPE_JUDGE_MODEL=str(models/'judge.onnx'),NOTESCOPE_DEVICE='cpu',
                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      NOTESCOPE_STATIC=str(tmp/'empty'),NOTESCOPE_DISPLAY_FONT='')
    cfg = json.loads((models/'judge.bundle.json').read_text('utf-8-sig'))
    if hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=BUNDLE:
        raise ValueError('Expected the public base model bundle')
    if hashlib.sha256((models/'judge.onnx').read_bytes()).hexdigest()!=cfg['judge']:
        raise ValueError('Detector mismatch')
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(ROOT/client))
    import test_dual_review
    import core, neural, model_review as mr
    view = test_dual_review.geometry()
    notes = [dict(type='tap',len=0.,t=round(.38*i,5),k=i%8+1) for i in range(24)]
    expected = {i+1:PATTERNS[(i+i//8*3)%8] for i in range(24)}
    p = dict(notes=notes,offset=.6,**view)
    m = core.probe(str(fixture(tmp,notes,expected)))
    options = dict(start=0.,seconds=10.8)
    job = dict(m=m,window=(0.,10.8),area=view['capture'],scene='dual',
               rows=mr.make_rows(m,p,view,options),signals={},pending=set(),marks={},
               sampling={},final={},id='fixture')
    then = monotonic()
    response,_ = neural.run(job,options,project=p,view=view)
    print(client,response['grades'],round(monotonic()-then,2),'s')
    for i,pattern in expected.items():
        raw = pattern[0]
        vote = job['final'][i]
        if raw=='blank':
            valid = vote['grade']=='UNCERTAIN'
        elif raw in ('PERFECT','CRITICAL_PERFECT'):
            valid = vote['grade'] in ('NORMAL',raw)
        else:
            valid = vote['grade']==raw and job['marks'][i]['event']['evidence_view']=='handcam'
        if not valid or vote.get('direction'):
            raise AssertionError((i,raw,vote))
    side = response['sampling']['dual_review']
    if not (side['state']=='complete' and side['recovered']==21 and response['marks']==9):
        raise AssertionError(side)
    print('PASS · 仅验证固定合成场景的识别路径，无真实玩家数据。')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',required=True,type=Path)
    parser.add_argument('--client',required=True,choices=['Codex','DSH'])
    opts = parser.parse_args()
    with TemporaryDirectory(prefix='ns-dual-synthetic-') as temp:
        run(Path(temp),opts.client,opts.models.resolve())
