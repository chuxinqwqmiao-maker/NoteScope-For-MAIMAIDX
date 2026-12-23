"""Fit compact candidate networks to manually reviewed local key crops and score digits."""
from pathlib import Path
import json,sys,os
import numpy as np
from PIL import Image
import dx_net as net

def fit(directory,out):
    base=Path(directory)
    data=np.load(base/'parts.npz',allow_pickle=False)
    tiles,leds,scores=[data[k] for k in ('tiles','leds','scores')]
    labels=json.loads((base/'labels.json').read_text('utf8'))
    samples={'timing':([],[]),'color':([],[]),'score':([],[])}
    rng=np.random.default_rng(795)
    for item in labels['effects']:
        i,key,color,timing=item
        tile=tiles[i,key-1];led=leds[i,key-1]
        for _ in range(8):
            shift=rng.integers(-3,4,2)
            image=np.roll(tile,shift,(0,1))
            fx,txt=net.features([np.clip(image*rng.uniform(.91,1.09),0,255).astype('uint8')],[led])
            for name,value,table,x in [('color',color,net.COLORS,fx),('timing',timing,net.TIMING,txt)]:
                if value is None:continue
                samples[name][0].append(x[0]);samples[name][1].append(table.index(value))
    for i,value in labels['scores']:
        for dx,dy in [(0,0),(-1,0),(1,0),(0,1),(0,-1)]:
            image=Image.fromarray(np.roll(scores[i],(dy,dx),(0,1)))
            samples['score'][0].extend(net.digits(image))
            samples['score'][1].extend(int(n) for n in value)
    models={}
    for name,(x,y) in samples.items():
        if not x:continue
        models[name]=net.train(x,y,dict(color=4,timing=3,score=10)[name],steps=520 if name=="score" else 230)
        print(name,'training inputs',len(x),'in-sample matches',int((net.predict(models[name],x).argmax(1)==y).sum()))
    net.save(Path(out),models)

if __name__=='__main__':fit(sys.argv[1],sys.argv[2])
