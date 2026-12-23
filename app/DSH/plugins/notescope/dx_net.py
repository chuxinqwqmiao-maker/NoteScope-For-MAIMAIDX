"""Private, optional DX Simple candidate networks. No pickle and no updates to judge.onnx."""
from pathlib import Path
import os,json
import numpy as np
from PIL import Image

COLORS=('other','pink','green','yellow')
TIMING=('none','FAST','LATE')
def location():
    return Path(os.getenv('NOTESCOPE_DX_MODEL') or Path.home()/'.notescope/models/dx-simple.npz')

def train(x,y,classes,steps=230):
    """Two-layer classifier with tanh units. Balance distinct labels in a small set."""
    x=np.asarray(x,np.float32)
    y=np.asarray(y,int)
    if set(y)!=set(range(classes)) or len(x)!=len(y):raise ValueError('训练缺少类别或标签')
    rng=np.random.default_rng(328)
    params=[rng.normal(size=(x.shape[1],32)).astype('f')/np.sqrt(float(x.shape[1])),
            np.zeros(32,'f'),rng.normal(size=(32,classes)).astype('f')*.15,np.zeros(classes,'f')]
    means=[0]*4;variances=[0]*4
    weight=(1/np.bincount(y)[y]/classes).astype('f')[:,None]
    for step in range(1,steps+1):
        a,b,c,d=params
        h=np.tanh(x@a+b);z=h@c+d
        p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        p[np.arange(len(y)),y]-=1
        p*=weight
        dh=(p@c.T)*(1-h*h)
        for k,g in enumerate((x.T@dh+.0002*a,dh.sum(0),h.T@p+.0002*c,p.sum(0))):
            means[k]=.9*means[k]+.1*g
            variances[k]=.999*variances[k]+.001*g*g
            params[k]-=(.004 if classes==10 else .016)*(means[k]/(1-.9**step))/(np.sqrt(variances[k]/(1-.999**step))+1e-7)
    return [v.astype('f') for v in params]

def predict(weights,x):
    a,b,c,d=weights
    z=np.tanh(np.asarray(x,dtype='f')@a+b)@c+d
    exp=np.exp(z-z.max(-1,keepdims=True))
    return exp/exp.sum(-1,keepdims=True)

def load():
    file=location()
    if not file.is_file():return {}
    with np.load(file,allow_pickle=False) as data:
        if int(data['schema'])!=1:raise ValueError('DX 模型版本不兼容')
        return {key:[data[key+str(k)] for k in range(4)] for key in ('color','timing','score') if key+'0' in data}

def save(file,models):
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('xb') as f:
        np.savez_compressed(f,schema=1,**{key+str(k):w for key,net in models.items() for k,w in enumerate(net)})

def digits(im):
    # A rectified 3.4-digit percentage. The decimal point and percent sign are excluded.
    rgb=np.asarray(im,dtype='f')
    # Local contrast keeps the thin digit contours under camera colour shifts.
    from PIL import ImageFilter
    x=rgb[:,:,1]*.6+rgb[:,:,0]*.4
    img=Image.fromarray(x.clip(0,255).astype('uint8'))
    value=((x-np.asarray(img.filter(ImageFilter.GaussianBlur(2.1))))/70.).clip(-1.5,1.5)
    boxes=[(5,2,24,39),(24,2,45,39),(45,2,66,39)]+[(x,7,x+18,39) for x in (78,96,114,132)]
    arr=Image.fromarray(value)
    return np.array([np.asarray(arr.crop(box).resize((10,15),Image.Resampling.BILINEAR)).flatten() for box in boxes])

def read(net,im):
    v=digits(im)
    if min(v.max(1))<.14:return None
    p=predict(net,v)
    ids=p.argmax(1)
    n=int(''.join(map(str,ids)))
    return n if n<=1010000 and p.max(1).min()>=.62 else None

def features(tiles,lamps):
    # Input per key: rotated 96x96 timing area + actual cabinet LED patch.
    rgb=np.asarray(tiles,dtype=np.int16)
    r,g,b=np.moveaxis(rgb[:,:54],-1,0)
    pink=(r>105)&(r>g+32)&(b>g+9)&(r>b-12)
    green=(g>88)&(g>r+22)&(g>b+13)
    gold=(g>91)&(r>78)&(np.minimum(r,g)>b+25)&(g<r+42)
    a,z,c=np.moveaxis(np.asarray(lamps,dtype=np.int16),-1,0)
    lamp=((a>153)&(a-z>58)&(a>c+6)&(c>50)).mean((1,2))
    amber=((a>120)&(z>135)&(np.minimum(a,z)>c+32)).mean((1,2))
    fx=[lamp[:,None],amber[:,None]]
    for mask in (pink,green,gold):
        fx.append(mask.reshape(len(mask),3,18,4,24).mean((2,4)).reshape(len(mask),12))
    r,g,b=np.moveaxis(rgb[:,42:90,12:84],-1,0)
    blue=(b>99)&(b>r+38)&(b>g+15)
    red=(r>98)&(r>g+38)&(r>b+25)
    txt=[mask.reshape(len(mask),6,8,9,8).mean((2,4)).reshape(len(mask),54) for mask in (blue,red)]
    return np.concatenate(fx,1).astype('f'),np.concatenate(txt,1).astype('f')

def classify(nets,tiles,leds):
    fx,txt=features(tiles,leds)
    cp=predict(nets['color'],fx) if 'color' in nets else None
    tp=predict(nets['timing'],txt) if 'timing' in nets else None
    result=[]
    for i,v in enumerate(fx):
        labels={}
        for k,name in enumerate(COLORS[1:]):
            m=v[2+k*12:14+k*12].reshape(3,4)
            if m.sum()>.085 and m[:2].sum()>.035 and (m[:,0].sum()+m[:,-1].sum()>.025):
                labels[name]=round(float(m.sum()),3)
        if v[0]>.065:
            labels['red_led']=round(float(v[0]),3)
            # A glove can hide all but a very small pink fragment.
            if v[2:14].sum()>.035:labels['pink_fragment']=True
        if v[1]>.10:labels['amber_led']=round(float(v[1]),3)
        if cp is not None and cp[i,1:].max()>.7:
            labels['network']=COLORS[int(cp[i].argmax())]
        if tp is not None and tp[i,1:].max()>.77:labels['timing']=TIMING[int(tp[i].argmax())]
        result.append(labels)
    return result
