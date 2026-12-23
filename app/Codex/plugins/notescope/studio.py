"""Local operator tools. Model calibration, human corrections and YOLO training."""
from pathlib import Path
import slide_review
import sys,json,uuid,collections,shutil,subprocess as sp,argparse,os
import core,detector,calibrate as c,practice_db
def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))
def report(folder):
    d=read(folder/'calibration.json')
    if d['schema'] not in (core.CALIBRATION_SCHEMA,'NoteScope/3-beta'):raise ValueError('记录版本不兼容')
    return d
def revise(data,doc):
    if any(doc[k]!=data[k] for k in ('review_id','window','source')) or doc['revision']!=data.get('revision',0):
        raise ValueError('修订不属于当前视频或已过期')
    rows={r['noteId']:r for r in data['rows']};edits={}
    for a in doc['decisions']:
        i=a['noteId']
        if type(i)!=int or i not in rows or i in edits:raise ValueError('无效编号')
        row=rows[i]
        if row.get('captured') is False:raise ValueError(f'#{i} 缺少原图，请用 notescope_resume 指定该编号复核')
        if a.get('shared_miss'):raise ValueError('未归属的 MISS 需返回视觉复核')
        if 'keyframe' in a and a['keyframe']!=row['decision'].get('keyframe'):raise ValueError('修改关键帧请返回视觉复核')
        target=dict(i=i,kind=row['kind'],times=row['times'],slide=row.get('slide'))
        edits[i]=c.validate(target,a,data.get('judge_display','auto'))
        shape=edits[i].get('slide_shape')
        if shape and (row.get('slide') or {}).get('shape','unknown') not in ('unknown',shape):
            raise ValueError('滑尾形状与谱面不符，请核实判定归属')
    if not edits:raise ValueError('没有修改')
    for i,v in edits.items():
        if v['grade']!='MISS':continue
        for other in rows[i].get('miss_hint',{}).get('shared_with',[]):
            if other in rows and edits.get(other,rows[other]['decision'])['grade']=='MISS':
                if slide_review.confirmed_pair(dict(rows[i],i=i),v,other,edits.get(other,rows[other]['decision'])):continue
                raise ValueError('一处 MISS 文字只能计一次，请同时修订重叠判定')
    for i,v in edits.items():
        r=rows[i];r.setdefault('ai',r['decision'])
        r['decision']=v;r['human']=True;r['verified']=True
    data['verified']=sum(bool(r.get('verified')) for r in rows.values())
    data['revision']=data.get('revision',0)+1
    data.setdefault('changes',[]).append(doc['decisions'])
    return edits
def apply(folder,decisions,video):
    folder=folder.resolve()
    p=read(folder/'review.notescope.json');data=report(folder);m=core.probe(str(video.resolve()))
    if core.source_stamp(m)!=data['source'] or p['source_stamp']!=data['source'] or p['window']!=data['window']:
        raise ValueError('请选择该次复核的原视频和对应输出目录')
    edits=revise(data,read(decisions))
    start,end=data['window']
    # An explicit assignment resolves the old shared observation once.
    def replaced(e):
        ids=e.get('candidate_ids',[])
        return (e.get('noteId') in edits or any(edits.get(k,{}).get('grade')=='MISS' for k in ids)
                or ids and all(k in edits and edits[k]['grade']!='UNCERTAIN' for k in ids))
    p['events']=[e for e in p['events'] if not replaced(e)]
    for r in data['rows']:
        i=r['noteId']
        if i not in edits:continue
        v=edits[i];g=v['grade']
        if not c.loss(r['kind'],g) and g!='UNCERTAIN':continue
        t=r['times'][v['frame']-1] if g!='UNCERTAIN' else r['q']
        if not start<=t<end:raise ValueError('所选帧不在导出区间内，请换一帧')
        ev=dict(noteId=i,t=t,basis='manual_review',memo='人工复核',direction=v.get('direction'))
        if v.get('effect'):ev.update(effect=v['effect'],effect_frame=v['frame'],memo='人工复核 · '+{'pink':'粉星','green':'绿星','yellow':'绝赞黄星'}[v['effect']])
        if g=='MISS' and v['frame']>3:ev['miss_frame']=v['frame']
        slide_review.decorate(ev,r,v)
        if g=='UNCERTAIN':ev['pending']=True
        else:ev['grade']=g
        p['events'].append(ev)
    p['model_review']['uncertain']=[e['noteId'] for e in p['events'] if e.get('pending')]
    p['model_review']['effect_count']=sum(bool(e.get('effect')) for e in p['events'])
    p['model_review']['human_revision']=data['revision']
    p['model_review']['verified']=data['verified']
    core.enrich(p)
    import score_review
    score_review.refresh(p)
    data['score_check']=p['model_review'].get('score_check')
    dest=folder.parent/('NoteScope-Revision-'+uuid.uuid4().hex[:10]);dest.mkdir()
    core.save(p,dest)
    shutil.copytree(folder/'frames',dest/'frames')
    (dest/'calibration.json').write_text(json.dumps(data,ensure_ascii=False),'utf8')
    c.make_page(dest,data)
    job=dest/'job.json'
    job.write_text(json.dumps(dict(meta=m,start=start,seconds=end-start,preview=False,mix=None)),'utf8')
    try:
        sp.run([sys.executable,'-B','-X','utf8',str(core.HOME/'render.py'),str(dest)],check=True)
        if p.get('mix'):
            tmp=dest/'restored.mp4'
            sp.run(['ffmpeg','-v','error','-i',str(dest/'NoteScope.mp4'),'-i',str(folder/'NoteScope.mp4'),'-map','0:v','-map','1:a:0','-c','copy','-movflags','+faststart',str(tmp)],check=True)
            tmp.replace(dest/'NoteScope.mp4')
    finally:job.unlink(missing_ok=True)
    if data.get('mode')=='practice':
        result=practice_db.collect(data,dest/'frames',edits)
        (dest/'collection.json').write_text(json.dumps(result,indent=2),'utf8')
        print(result)
    print(dest)
    return dest

def dataset(dest,folders):
    labels={};reviews=set()
    for folder in folders:
        data=report(folder);key=data['review_id']
        if key in reviews:raise ValueError('同一复核任务请仅传入最新修订目录')
        reviews.add(key)
        for r in data['rows']:
            if r.get('captured') is False or not(r['verified'] or r.get('human')):continue
            v=c.validate(dict(i=r['noteId'],kind=r['kind'],times=r['times'],slide=r.get('slide')),r['decision'],data.get('judge_display','auto'))
            if 'box' not in v:continue
            i=v['noteId'];k=v['frame']
            if type(i)!=int or i<=0:raise ValueError('编号错误')
            fn=folder/'frames'/f'{i}-{k}.png'
            digest,_=practice_db.sample(fn)
            add_label(labels,digest,fn,v,data['source'],int(bool(r.get('human'))),key,data['host'])
    return write_dataset(dest,labels,lambda fn,target,digest:shutil.copyfile(fn,target))

def add_label(labels,digest,ref,v,source,human,review,host):
    x,y,X,Y=v['box']
    lab='%d %.7f %.7f %.7f %.7f'%(detector.CLASSES.index(v['grade']),(x+X)/360,(y+Y)/280,(X-x)/180,(Y-y)/140)
    if digest in labels:
        old=labels[digest]
        if old[3]>human:return
        if old[3]==human and old[1]!=lab:raise ValueError('同帧有冲突标签，需重新核实')
    labels[digest]=(ref,lab,source,human,v['noteId'],review,host)

def split_groups(labels):
    # Split by video, not by crop. Prefer preserving all training classes,
    # then validation diversity and a validation size near 20%.
    grouped=collections.defaultdict(collections.Counter)
    for _,lab,source,*_ in labels.values():grouped[source][int(lab.split()[0])]+=1
    all_counts=sum(grouped.values(),collections.Counter())
    val=set()
    counts=collections.Counter()
    while len(val)<max(1,len(grouped)//5) and len(grouped)-len(val)>1:
        choices=[]
        for source,row in grouped.items():
            if source in val:continue
            trial=counts+row
            if len(all_counts-trial)!=len(all_counts):continue
            fraction=sum(trial.values())/sum(all_counts.values())
            skew=sum(abs(trial[k]/n-.2) for k,n in all_counts.items())/len(all_counts)
            choices.append((abs(fraction-.2)+skew*.4-.04*len(trial),source))
        if not choices:break
        _,source=min(choices)
        val.add(source)
        counts.update(grouped[source])
    return val,all_counts-counts,counts

def write_dataset(dest,labels,copy_crop):
    import hashlib
    if not labels:raise ValueError('没有有效字框。用 /ns practice 采集并标出单个清晰判定字')
    val,train_counts,val_counts=split_groups(labels)
    dest=dest.resolve();dest.mkdir(parents=True,exist_ok=False)
    for kind in ['images','labels']:
        for split in ['train','val']:(dest/kind/split).mkdir(parents=True)
    stats=collections.Counter()
    with (dest/'manifest.jsonl').open('w',encoding='utf8') as audit:
        for ix,(digest,(fn,lab,src,human,note,review,host)) in enumerate(labels.items(),1):
            stem=f'{ix:08d}'
            split='val' if src in val else 'train'
            copy_crop(fn,dest/'images'/split/(stem+'.png'),digest)
            raw=(lab+'\n').encode('utf8')
            (dest/'labels'/split/(stem+'.txt')).write_bytes(raw)
            audit.write(json.dumps(dict(image=stem,sha256=digest,source=src,noteId=note,review=review,host=host,split=split,
                                         label_sha256=hashlib.sha256(raw).hexdigest(),origin='human' if human else 'assistant'))+'\n')
            stats[split]+=1
    cfg=dict(path=dest.as_posix(),train='images/train',val='images/val',names=detector.CLASSES)
    (dest/'data.yaml').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),'utf8')
    print(dict(stats))
    coverage={s:{name:cnt[ix] for ix,name in enumerate(detector.CLASSES)}
              for s,cnt in [('train',train_counts),('val',val_counts)]}
    (dest/'coverage.json').write_text(json.dumps(coverage,indent=2),'utf8')
    if not val:print('没有可独立留出且不损失训练类别的原视频，请补充其他视频后重建数据集。')
    elif any(not v for v in coverage['val'].values()):print('独立验证集类别不全，不能据此认定五类可靠。',coverage)
    return stats

def check_split(data):
    import hashlib
    seen=set()
    sources={}
    groups={}
    expected=set()
    labels=set()
    cfg=read(data/'data.yaml')
    if Path(cfg['path']).resolve()!=data.resolve() or cfg['names']!=detector.CLASSES or any(cfg[s]!='images/'+s for s in ('train','val')):
        raise ValueError('请使用 studio 导出的原始数据集')
    for line in (data/'manifest.jsonl').read_text('utf8').splitlines():
        r=json.loads(line)
        src,split=r['source'],r['split']
        if not isinstance(r['image'],str) or not r['image'].isdecimal():raise ValueError('数据集图片编号无效')
        im=data/'images'/split/(r['image']+'.png')
        label=data/'labels'/split/(r['image']+'.txt')
        if split not in ('train','val') or sources.setdefault(src,split)!=split or groups.setdefault(r.get('group',src),split)!=split:
            raise ValueError('同一原片或场次不能跨集合')
        digest=hashlib.sha256(im.read_bytes()).hexdigest()
        if digest in seen or digest!=r['sha256']:raise ValueError('训练帧重复或已变化')
        if not label.is_file() or ('label_sha256' in r and hashlib.sha256(label.read_bytes()).hexdigest()!=r['label_sha256']):
            raise ValueError('训练标签缺失或已变化')
        seen.add(digest)
        expected.add(im)
        labels.add(label)
    # Ultralytics can add labels/*.cache on a previous training run.
    if not expected or expected!=set((data/'images').glob('**/*.png')) or labels!=set((data/'labels').glob('**/*.txt')) or set(sources.values())!={'train','val'}:
        raise ValueError('需要非空、独立且与清单一致的训练集和验证集')
    for f in (data/'images').rglob('*'):
        if f.is_file() and f not in expected:
            if f.suffix!='.npy' or f.with_suffix('.png') not in expected:
                raise ValueError('清单外的训练图片')
            # Ultralytics may reuse disk cache even when cache=False.
            import cv2,numpy as np
            pixels=cv2.imdecode(np.frombuffer(f.with_suffix('.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            if not np.array_equal(np.load(f,allow_pickle=False),pixels):
                raise ValueError('训练图磁盘缓存已过期，请重新导出数据集')
    holdout=data/'holdout'/'manifest.jsonl'
    if holdout.parent.exists() and not holdout.is_file():
        raise ValueError('留出测试集缺少原始清单')
    if holdout.is_file():
        for line in holdout.read_text('utf8').splitlines():
            r=json.loads(line)
            if r['split']!='test' or r['source'] in sources or r.get('group',r['source']) in groups or r['sha256'] in seen:
                raise ValueError('留出测试集与训练或验证集重叠')
            seen.add(r['sha256'])

def train(data,epochs,device='auto',batch=8,cache='auto'):
    check_split(data)
    if epochs<1 or batch<1:raise ValueError('训练轮数和批量必须为正整数')
    # No pretrained or AMP-check downloads. Keep data, logs and checkpoints local.
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['YOLO_CONFIG_DIR']=str((data/'runs'/'local-config').resolve())
    os.environ['WANDB_MODE']='disabled'
    os.environ['COMET_MODE']='DISABLED'
    import torch
    if device=='auto':
        device='cpu'
        if torch.cuda.is_available():
            try:
                torch.zeros(1,device='cuda:0').add_(1)
                torch.cuda.synchronize()
                device='0'
            except (RuntimeError,OSError) as exc:print('GPU 自检失败，使用 CPU。',str(exc)[:120])
    from ultralytics import YOLO,settings
    # Use private per-dataset preferences. No experiment tracking or uploads.
    settings.update({k:False for k in ('sync','clearml','comet','dvc','hub','mlflow','neptune','raytune','wandb')
                     if k in settings})
    count=sum(1 for _ in (data/'images'/'train').glob('*.png'))
    if cache=='auto':cache='ram' if count<2048 else False
    if cache=='none':cache=False
    print('本地训练',dict(device=device,gpu=torch.cuda.get_device_name(0) if device=='0' else None,
                        epochs=epochs,batch=batch,cache=cache,images=count),flush=True)
    if not (data/'data.yaml').is_file() or not all(any((data/'images'/s).glob('*.png')) for s in ['train','val']):
        raise ValueError('需要非空且独立的训练集和验证集')
    net=YOLO('yolo11n.yaml')
    def progress(trainer):
        import time
        from session_store import save
        save(Path(trainer.save_dir)/'progress.json',dict(pid=os.getpid(),epoch=min(epochs,int(trainer.epoch)+1),
             epochs=epochs,device=str(trainer.device),updated=time.time(),samples=count,state='training'))
    net.add_callback('on_fit_epoch_end',progress)
    net.train(data=str((data/'data.yaml').resolve()),imgsz=320,epochs=epochs,batch=batch,device=device,
              workers=0,cache=cache,amp=False,fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,pretrained=False,
              project=str((data/'runs').resolve()),name='notescope')
    best=YOLO(str(net.trainer.best))
    file=best.export(format='onnx',imgsz=320,batch=1,dynamic=False,nms=False,simplify=False)
    import neural
    result=neural.ready({'judge_model':str(Path(file).resolve())})
    from session_store import save
    progress_file=Path(net.trainer.save_dir)/'progress.json'
    if progress_file.exists():
        save(progress_file,dict(read(progress_file),state='completed',model_id=result['model_id'],deployed=False))
    print('导出完成，已通过本地推理自检。先在独立视频上校验，再决定是否启用。',file,result['model_id'])
if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('apply');a.add_argument('folder',type=Path);a.add_argument('decisions',type=Path);a.add_argument('video',type=Path)
    a=sub.add_parser('dataset');a.add_argument('dest',type=Path);a.add_argument('folders',type=Path,nargs='+')
    sub.add_parser('stats')
    sub.add_parser('export').add_argument('dest',type=Path)
    sub.add_parser('undo').add_argument('batch')
    a=sub.add_parser('train');a.add_argument('data',type=Path);a.add_argument('--epochs',type=int,default=60);a.add_argument('--device',default='auto')
    a.add_argument('--batch',type=int,default=8);a.add_argument('--cache',choices=('auto','ram','disk','none'),default='auto')
    a=parser.parse_args()
    if a.cmd=='stats':print(json.dumps(practice_db.stats(),ensure_ascii=False,indent=2))
    elif a.cmd=='export':practice_db.export(a.dest)
    elif a.cmd=='undo':print('已撤销',practice_db.undo(a.batch),'条变更')
    elif a.cmd=='dataset':dataset(a.dest,a.folders)
    elif a.cmd=='train':train(a.data,a.epochs,a.device,a.batch,a.cache)
    else:apply(a.folder,a.decisions,a.video)
