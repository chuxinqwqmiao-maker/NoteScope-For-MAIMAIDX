"""YOLO inference with optional OCR for visual comparisons only."""
from pathlib import Path
import hashlib, json, math, os, re
import numpy as np
from PIL import Image
CLASSES=['CRITICAL_PERFECT','PERFECT','GREAT','GOOD','MISS']
DEFAULT=Path.home()/'.notescope'/'models'/'judge.onnx'

def default_path():
    return Path(os.getenv('NOTESCOPE_JUDGE_MODEL') or DEFAULT).expanduser()

def normalize(text):
    plain=re.sub('[^A-Z]','',text.upper())
    return next((k for k in CLASSES if k.replace('_','')==plain),None)

def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def decode(raw,side,scale,pad,wh):
    # Raw Ultralytics detect head, NMS disabled, five ordered classes, no objectness.
    a=np.asarray(raw)
    if a.ndim!=3 or a.shape[0]!=1 or 9 not in a.shape[1:]:
        raise ValueError('需要 YOLO 原始输出 [1,9,N] 或 [1,N,9]，五类、nms=False')
    a=a[0].T if a.shape[1]==9 else a[0]
    if not np.isfinite(a).all() or np.min(a[:,4:])<0 or np.max(a[:,4:])>1.001:
        raise ValueError('检测输出无效')
    probs=a[:,4:].max(1);out=[]
    for i in np.argsort(-probs)[:50]:
        if probs[i]<.35:break
        x,y,w,h=map(float,a[i,:4])
        if w<=0 or h<=0:continue
        rect=[round(max(0,min(wh[j%2],(z-pad[j%2])/scale[j%2]))) for j,z in enumerate((x-w/2,y-h/2,x+w/2,y+h/2))]
        if rect[2]-rect[0]<6 or rect[3]-rect[1]<4:continue
        grade=CLASSES[int(a[i,4:].argmax())]
        old=next((c for c in out if overlap(rect,c['box'])>.45),None)
        if old:
            if old['grade']!=grade and probs[i]>=.50:old['ambiguous']=True
            continue
        item=dict(grade=grade,score=round(float(probs[i]),4),box=rect)
        if np.partition(a[i,4:],-2)[-2]>=.5:item['ambiguous']=True
        out.append(item)
        if len(out)>=3:break
    return out

class Detector:
    def __init__(self,path,ocr=True):
        if not path.is_absolute() or path.suffix.lower()!='.onnx' or str(path).startswith(('\\\\','//')) or not path.is_file():
            raise ValueError('请选择可信本地 YOLO ONNX 文件的绝对路径')
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        # Never select remote execution providers. Use the actual provider
        # after session creation, since ORT may fall back on its own.
        self.provider_warning=None
        requested=os.getenv('NOTESCOPE_DEVICE','auto').lower()
        if requested not in ('auto','cpu','cuda'):raise ValueError('NOTESCOPE_DEVICE 仅支持 auto、cpu、cuda')
        cuda='CUDAExecutionProvider' in ort.get_available_providers() and requested!='cpu'
        cpu=['CPUExecutionProvider']
        if cuda:
            try:
                if hasattr(ort,'preload_dlls'):ort.preload_dlls()
                self.net=ort.InferenceSession(str(path),opts,providers=['CUDAExecutionProvider',*cpu])
            except Exception:
                self.net=ort.InferenceSession(str(path),opts,providers=cpu)
        else:self.net=ort.InferenceSession(str(path),opts,providers=cpu)
        self.provider=self.net.get_providers()[0]
        if self.provider!='CUDAExecutionProvider' and (cuda or requested=='cuda'):
            self.provider_warning='CUDA 不可用，已使用本机 CPU。'
        inputs=self.net.get_inputs()
        if len(inputs)!=1 or len(self.net.get_outputs())!=1:raise ValueError('需要单输入单输出 YOLO 模型')
        inp=inputs[0];shape=inp.shape
        if inp.type!='tensor(float)' or len(shape)!=4 or shape[:2]!=[1,3] or not isinstance(shape[2],int) or not 160<=shape[2]<=960 or shape[2]!=shape[3]:
            raise ValueError('输入应为 float32 [1,3,S,S]，160≤S≤960')
        self.name=inp.name;self.side=shape[2]
        names=self.net.get_modelmeta().custom_metadata_map.get('names')
        self.named=bool(names)
        if names:
            import ast
            labels=ast.literal_eval(names)
            if isinstance(labels,dict):labels=[labels[i] for i in range(len(labels))]
            if labels!=CLASSES:raise ValueError('ONNX 类别顺序与 NoteScope 不符')
        self.ocr=None
        self.selective=False
        if ocr:
            from rapidocr_onnxruntime import RapidOCR
            self.ocr=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
        with path.open('rb') as f:
            h=hashlib.sha256()
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        self.model_id=h.hexdigest()
    def predict(self,img):
        side=self.side;f=side/max(img.size)
        size=tuple(round(x*f) for x in img.size);pad=tuple((side-x)//2 for x in size)
        canvas=Image.new('RGB',(side,side),(114,114,114))
        canvas.paste(img.resize(size,Image.Resampling.BILINEAR),pad)
        tensor=np.ascontiguousarray(np.asarray(canvas,dtype=np.float32).transpose(2,0,1)[None]/255)
        raw=self.net.run(None,{self.name:tensor})[0]
        found=decode(raw,side,[a/b for a,b in zip(size,img.size)],pad,img.size)
        if self.ocr is None:return found
        for item in found:
            if self.selective and item['grade'] in ('CRITICAL_PERFECT','PERFECT') and item['score']>=.92 and not item.get('ambiguous'):
                continue
            x,y,X,Y=item['box']
            part=img.crop((max(x-2,0),max(y-2,0),min(X+2,img.width),min(Y+2,img.height)))
            part=part.resize((part.width*2,part.height*2),Image.Resampling.BICUBIC)
            # Recognition only on detected text. Never read score counters.
            words,_=self.ocr.text_recognizer([np.asarray(part)[:,:,::-1].copy()])
            if words:
                text,conf=words[0]
                item.update(ocr=normalize(text),ocr_score=round(float(conf),4))
        return found

def attach(job,x):
    mode=x.get('pipeline','auto')
    if mode not in ('auto','vision','compare'):raise ValueError('未知 pipeline')
    path=Path(x['judge_model']) if x.get('judge_model') else default_path()
    job.update(mode=mode,engine=None,signals={},model_id=None,warning=None,provider=None)
    if mode=='vision':return
    if not path.is_file() and mode=='auto' and not x.get('judge_model'):
        job['warning']='未部署五类 judge.onnx。保留本地扫描和逐段视觉复核，不进行 YOLO 推理。';return
    try:
        net=Detector(path)
        if not net.named:raise ValueError('缺少五类判定 names 元数据，不能确定类别顺序。')
        net.selective=mode=='auto'
        job.update(engine=net,model_id=net.model_id,provider=net.provider,warning=net.provider_warning)
    except Exception as ex:
        if mode=='compare' or x.get('judge_model'):raise ValueError('NS_MODEL_UNAVAILABLE · '+str(ex)[:240]) from ex
        job['warning']='无法加载检测器，仅由会话模型核验。'+str(ex)[:160]

def observe(job,imgs):
    if not job.get('engine'):return
    try:
        batch={}
        for (i,k),img in imgs.items():
            batch.setdefault(i,[]).extend(dict(v,frame=k+1) for v in job['engine'].predict(img))
        job['signals'].update(batch)
    except Exception as ex:
        if job['mode']=='compare':raise ValueError('NS_INFERENCE_FAILED · '+str(ex)[:240]) from ex
        job.update(engine=None,provider=None,model_id=None,signals={},warning='推理失败，已丢弃整轮机器结果，仅使用会话模型。'+str(ex)[:140])
