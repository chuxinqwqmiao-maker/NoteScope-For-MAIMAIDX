"""Offline training-material regression. No user video, model, library or network."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import numpy as np

base=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(base/'engine'),str(base/'plugins'/'Codex')]


@contextmanager
def rejected(*types):
    try:
        yield
    except types or (ValueError,):
        return
    raise AssertionError('invalid material was accepted')


def run(root):
    import training_media as tm
    import studio
    media, work = root/'vid',root/'work'
    media.mkdir()
    for i in range(3):
        (media/f'{i}.mp4').write_bytes(bytes([i+1])*234)
    (media/'sub').mkdir()
    (media/'sub'/'copy.MOV').write_bytes((media/'0.mp4').read_bytes())
    (media/'new.mov').write_bytes(b'')
    def probe(path):
        return dict(video=path,width=720,height=720,duration=4.,fps='10/1',audio=None)
    with patch.object(tm.core,'probe',side_effect=probe):
        with rejected():
            tm.inventory(media,media/'inside',0)
        a = tm.inventory(media,work,0)
        assert len(a['videos'])==len(a['added'])==3 and len(a['copies'])==len(a['pending'])==1
        (media/'1.mp4').rename(media/'renamed.mp4')
        assert not tm.inventory(media,work,0)['added']
        (media/'new.mov').write_bytes(b'valid')
        assert len(tm.inventory(media,work,0)['added'])==1
        (media/'new.mov').write_bytes(b'')
        data = tm.inventory(media,work,0)
        assert len(data['absent'])==1
    assert len(tm.propose_new(work,{})['unplanned'])==3
    assert len(tm.slots())==8
    with rejected():
        tm.slots([0]*23)
    assert tm.annotation('BACKGROUND',None)==''
    for grade,box in [('FAST',[1,1,8,9]),('PERFECT',[-1,6,16,20]),('GOOD',[0,0,float('nan'),20]),
                      ('BACKGROUND',[1,2,50,41]),('GREAT',None),('MISS',[1,2,3,4])]:
        with rejected():
            tm.annotation(grade,box)

    votes = dict(sources=[])
    for group,(meta,split) in enumerate(zip(data['videos'],('train','val','test'))):
        folder = work/'samples'/meta['sha256']
        folder.mkdir(parents=True)
        items,marks = [],[]
        for i in (1,2):
            image = folder/f'{i:04d}.png'
            Image.new('RGB',tm.SIZE,(100+group*20,i*53,10)).save(image)
            digest = tm.digest_file(image)
            items.append(dict(id=i,digest=digest,t=i/2,lane=1,proposal=None))
            marks.append(dict(id=i,verified=True,digest=digest,grade='GREAT' if i==1 else 'BACKGROUND',
                              box=[45,50,135,85] if i==1 else None))
        tm.save(folder/'candidates.json',dict(schema=tm.SCHEMA,source=meta['source'],sha256=meta['sha256'],
                                              items=items,rate=6,segments=[dict(region=[0,0,1,1])]))
        votes['sources'].append(dict(sha256=meta['sha256'],group=f'group-{group}',split=split,
                                     batches=[dict(name='samples',labels=marks)]))
    assert tm.review_sheet(folder,[1,2],cols=2).size==(384,165)
    plans = {meta['source']:dict(segments=[dict(region=[0,0,1,1])])}
    assert tm.propose_new(work,plans)['existing']==[meta['source']]
    plans[meta['source']]['rate']=8
    assert tm.propose_new(work,plans)['changed']==[meta['source']]
    with rejected():
        tm.review_sheet(folder,[0])
    before = image.read_bytes()
    image.write_bytes(b'not-an-image')
    with rejected():
        tm.build_dataset(work,votes,root/'tamper')
    image.write_bytes(before)
    for change in ('verified','digest','group','split','duplicate','grade','batch'):
        bad = deepcopy(votes)
        src = bad['sources'][1]
        batch = src['batches'][0]
        mark = batch['labels'][0]
        if change=='verified':mark['verified']=False
        if change=='digest':mark['digest']='bad'
        if change=='group':src['group']='group-0'
        if change=='split':src['split']='train'
        if change=='duplicate':batch['labels'].append(mark)
        if change=='grade':mark['grade']='GOOD'
        if change=='batch':batch['name']='../extra'
        with rejected():
            tm.build_dataset(work,bad,root/change)
        assert not (root/change).exists()
    training = root/'set'
    stats = tm.build_dataset(work,votes,training)
    assert all(c['GREAT']==1 and c['BACKGROUND']==1 for c in stats.values())
    assert len(list((training/'images').rglob('*.png')))==4
    assert len(list((training/'holdout'/'images').rglob('*.png')))==2
    assert not (training/'images'/'test').exists()
    studio.check_split(training)
    with rejected(FileExistsError):
        tm.build_dataset(work,votes,training)
    labels = training/'labels'/'train'/'00000001.txt'
    label = labels.read_bytes()
    labels.write_bytes(b'')
    with rejected():
        studio.check_split(training)
    labels.write_bytes(label)
    holdout = training/'holdout'/'manifest.jsonl'
    audit = holdout.read_bytes()
    holdout.write_text(json.dumps(dict(source='different',group='group-0',sha256='different',split='test')),'utf8')
    with rejected():
        studio.check_split(training)
    holdout.write_bytes(audit)
    prediction = dict(grade='GREAT',score=.90,box=[45,50,135,85])
    class LocalPredictor:
        named = True
        provider = 'synthetic'
        model_id = 'synthetic'
        def predict(self,img):
            return [prediction] if img.getpixel((50,60))[1]==53 else []
    with patch.object(tm.detector,'Detector',return_value=LocalPredictor()):
        result = tm.evaluate(training,image,'test')
        assert result['images']==2 and result['metrics']['total']['tp']==1
        assert result['metrics']['backgrounds_with_detections']==0
        target = next((training/'holdout'/'labels'/'test').glob('*.txt'))
        original = target.read_bytes()
        target.write_bytes(b'bad')
        with rejected():
            tm.evaluate(training,image,'test')
        target.write_bytes(original)
    truth = dict(grade='GREAT',box=[45,50,135,85])
    metrics = tm.metrics([
        dict(truth,predictions=[prediction,prediction]),
        dict(truth,predictions=[dict(prediction,grade='MISS')]),
        dict(truth,predictions=[dict(prediction,score=.79)]),
        dict(truth,predictions=[dict(prediction,ambiguous=True)]),
        dict(grade='BACKGROUND',box=None,predictions=[prediction])])
    assert metrics['total']==dict(samples=4,tp=1,fp=3,fn=3,precision=.25,recall=.25)
    assert metrics['classes']['MISS']['recall'] is None
    if __import__('importlib.util').util.find_spec('cv2'):
        frames = [(1.25,np.zeros((720,720,3),np.uint8)),(1.35,np.ones((720,720,3),np.uint8))]
        with patch.object(tm,'frames',return_value=frames):
            h = dict(lane=1,region=[0,0,1,1],start=1,end=1.5)
            paths = {meta['source']:dict(nearby=dict(segments=[h]))}
            assert tm.propose_new(work,paths,'nearby')['created'][meta['source']]=={'nearby':2}
            assert tm.propose_new(work,paths,'nearby')['existing']==[meta['source']]
            for flag in (True,False):
                tm.propose(meta,[h],work/('test'+str(flag)),rate=4,limit=5,detail=flag)
        cache = training/'images'/'train'/'00000001.npy'
        np.save(cache,np.zeros((140,180,3),np.uint8))
        with rejected():
            studio.check_split(training)
    Path(meta['video']).write_bytes(b'changed')
    with rejected():
        list(tm.approved_rows(work,votes))
    assert not Path(os.environ['NOTESCOPE_LIBRARY']).exists()
    print('PASS training_media: inventory, explicit review, provenance, splits, holdout, metrics')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        isolated = {key:str(base/key) for key in ('NOTESCOPE_HOME','NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY',
                     'NOTESCOPE_JUDGE_MODEL','NOTESCOPE_DX_MODEL','DSH_HOME','CODEX_HOME')}
        with patch.dict(os.environ,isolated):
            run(base)
