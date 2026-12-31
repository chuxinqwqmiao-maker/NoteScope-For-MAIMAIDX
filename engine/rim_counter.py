"""Optional CPU reader for the five counter cells above a handcam playfield.

The reader sees a narrow annulus only. It never sees judgement labels, the
result table, or the final percentage. All timestamps are native video PTS.
"""
import hashlib

import numpy as np

import dx_net
from gauge_review import GRADES


def location():
    return dx_net.location().with_suffix('.counter.onnx')


def _engine(path):
    import onnxruntime as ort
    if path.is_symlink() or not 0 < path.stat().st_size < 8*1024*1024:
        raise ValueError('圆屏计数模型文件异常')
    data = path.read_bytes()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession(data, opts, providers=['CPUExecutionProvider'])
    meta = net.get_modelmeta().custom_metadata_map
    if (meta.get('notescope.schema') != 'NoteScope/RimCounter-1'
            or meta.get('notescope.kind') != 'counter'
            or [i.name for i in net.get_inputs()] != ['digit']
            or net.get_inputs()[0].shape[1:] != [1, 15, 13]
            or [i.name for i in net.get_outputs()] != ['logits']
            or net.get_outputs()[0].shape[1:] != [11]):
        raise ValueError('圆屏计数模型格式不匹配')
    return net, hashlib.sha256(data).hexdigest()


def coordinates(quad, width, height):
    import cv2
    import timeline_frames
    matrix = timeline_frames._initial(quad, width, height)
    angle, radius = np.meshgrid(np.linspace(-.39, .39, 336), np.linspace(1.17, .96, 64))
    unit = np.stack([np.sin(angle), -np.cos(angle)], -1) * radius[:, :, None]
    xy = cv2.perspectiveTransform(unit.astype('f'), matrix)
    if not np.isfinite(xy).all():
        raise ValueError('无法定位圆屏上沿')
    return xy


def _highpass(crop):
    import cv2
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype('f')
    return gray - cv2.GaussianBlur(gray, (0, 0), 3.)


def _reference(median):
    """Register on the six fixed dividers, excluding the changing digits."""
    import cv2
    gray = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY).astype('f')
    line = np.mean(gray[19:36], axis=0)
    nominal = np.array([38, 90, 141, 195, 247, 298])
    offsets = np.arange(-28, 29)
    shifts = line[nominal[:, None]+offsets].sum(0)
    shift = int(offsets[shifts.argmax()])
    edges = np.array([int(np.argmax(line[k-5:k+6]))+k-5 for k in nominal+shift])
    contrast = line[edges] - (line[edges-5]+line[edges+5])/2
    if ((np.diff(edges)<45).any() or (np.diff(edges)>59).any()
            or np.count_nonzero(contrast>16)<4):
        raise ValueError('圆屏上方没有稳定可见的五列判定计数')
    mask = median.copy()
    for left, right in zip(edges, edges[1:]):
        mask[21:36, left+7:right-6] = np.median(median[20:36, left+4:left+9], axis=(0,1))
    x = (edges[1:]+edges[:-1])/2 + [11.5, 10.6, 9.8, 9.6, 9.8]
    y = np.array([28.55, 28.1, 27.7, 27.5, 27.6])
    # The rail below the five cells provides the vertical translation.
    stripe = gray[45:56, 50:290].mean(1)
    if stripe.max()-stripe.min()>35:
        y += np.clip(int(np.argmax(stripe))-5,-2,2)
    u,v = np.meshgrid(np.arange(40)-24, np.arange(15)-7)
    slots = np.concatenate([np.stack([u+a,v+b],-1) for a,b in zip(x,y)], axis=1)
    return _highpass(mask)[11:48,25:-25].copy(), slots.astype('f')


def align_zeros(frames, grid, reference):
    """Find the centres of the five zeros shown just before the first note.

    The bezel can be slanted even when the judgement ring is well aligned.
    Use only centres that repeat in the pre-roll. The classifier still sees
    the original camera pixels for every subsequent digit.
    """
    if len(frames)<4:
        return reference
    cells = [c for frame in frames for c,q in [extract(frame,grid,reference)] if q>.55]
    if len(cells)<4:
        return reference
    light = np.asarray(cells)[:,:,1:13,16:32].mean(4)
    bg = np.percentile(light,10,axis=(2,3))
    weight = np.maximum(0,light-bg[:,:,None,None]-22)
    y,x = np.indices(light.shape[2:])
    mass = weight.sum((2,3))
    offsets = np.stack([(weight*x).sum((2,3))/np.maximum(1,mass)+16,
                        (weight*y).sum((2,3))/np.maximum(1,mass)+1],axis=-1)
    centres = np.median(offsets,axis=0)
    reliable = ((np.median(mass,axis=0)>900) &
                (np.median(np.abs(offsets-centres),axis=0).max(1)<.85))
    target = np.float32([[21.9,6.25],[21.4,6.2],[22.35,6.45],[23.15,6.45],[22.4,5.75]])
    delta = centres-target
    if reliable.sum()<4 or np.max(np.abs(delta[reliable]))>5:
        return reference
    slots = reference[1].copy()
    for k,d in enumerate(delta):
        if reliable[k]:
            slots[:,40*k:40*(k+1)] += np.clip(d,-3.,3.)
    return reference[0],slots


def _offset(match):
    import cv2
    _, best, _, (x,y) = cv2.minMaxLoc(match)
    def shift(a,b,c):
        return .5*(a-c)/min(-1.e-7,a-2*b+c)
    dx = shift(*match[y,x-1:x+2]) if 0<x<match.shape[1]-1 else 0.
    dy = shift(*match[y-1:y+2,x]) if 0<y<match.shape[0]-1 else 0.
    return np.float32([x+dx-25, y+dy-11]), best


def extract(frame, grid, reference):
    import cv2
    template, slots = reference
    area = cv2.remap(frame,grid,None,cv2.INTER_CUBIC)
    delta,q = _offset(cv2.matchTemplate(_highpass(area),template,cv2.TM_CCORR_NORMED))
    # Resample the source once. A second warp would blur six-pixel numbers.
    centres = cv2.remap(grid,slots+delta,None,cv2.INTER_LINEAR)
    cells = cv2.remap(frame,centres,None,cv2.INTER_CUBIC)
    return cells.reshape(15,5,40,3).transpose(1,0,2,3),q


def _digit_batch(cells, alignment):
    # Require contrast both against the cell background and the unlit strip
    # above the number. Reflections and passing gloves fail independently.
    rgb = np.asarray(cells, dtype='f')[:,:,:,:34]
    intensity = rgb.mean(4)*.36 + rgb.max(4)*.64
    dark = np.percentile(intensity[:,:,2:13,1:31],9,axis=(2,3)).astype('f')
    bright = np.percentile(intensity[:,:,3:11,6:30],94,axis=(2,3)).astype('f')
    amp = bright-dark
    ink = (intensity-dark[:,:,None,None])/np.maximum(amp,47)[:,:,None,None]
    ink = ink.clip(-.15,1.3)
    centre = ink[:,:,4:10,19:28].mean((2,3))
    above = ink[:,:,1:3,3:31].mean((2,3))
    quality = np.clip((centre-above)*2.6,0,1)*np.clip((150-dark)/65,0,1)*np.clip((amp-15)/70,0,1)
    quality *= np.clip((np.asarray(alignment)[:,None]-.12)/.35,0,1)
    parts = np.stack([ink[...,k:k+13] for k in (1,10,19)],axis=-3)
    return parts.reshape(-1,1,15,13), quality


def recognize(net,cells,alignment):
    parts,quality = _digit_batch(cells,alignment)
    logits = net.run(None,{'digit':parts})[0].reshape(len(cells),5,3,11)
    if not np.isfinite(logits).all():
        raise ValueError('圆屏计数识别异常')
    return logits,quality

def _path(s, quality, ceiling):
    """Find a monotone path through the digit likelihoods, including blanks."""
    size = min(1000,1+int(ceiling[-1]))
    count = np.arange(size)
    digits = [np.where(count<100,10,count//100),np.where(count<10,10,count//10%10),count%10]
    prev = np.zeros(size,'f')
    prev[1:] = -1e6
    back = np.zeros((len(s),size),'i1')
    centred = s-s.max(-1,keepdims=True)
    for first in range(1,len(s),256):
        rows = centred[first:first+256]
        score = sum(rows[:,k,d] for k,d in enumerate(digits))
        score = np.maximum(score,-8)*quality[first:first+len(rows),None]
        for j,row in enumerate(score,first):
            step = prev.copy()
            for diff,penalty in ((1,.03),(2,.44),(3,1.39),(4,2.72)):
                candidate = prev[:-diff]-penalty
                back[j,diff:][candidate>step[diff:]] = diff
                np.maximum(step[diff:],candidate,out=step[diff:])
            prev = step + row
            prev[ceiling[j]+1:] = -1e6
    best = np.zeros(len(s),int)
    best[-1] = prev.argmax()
    for j in range(len(s)-1,0,-1):
        best[j-1] = best[j]-back[j,best[j]]
    return best


def decode(times,logits,quality,note_times):
    """Only return observed, repeated digits. A path through a gap is not a reading."""
    t = np.asarray(times,float)
    z = np.sort(np.asarray(note_times,float))
    if (z.ndim!=1 or t.ndim!=1 or not len(z) or len(t)<8 or not np.all(np.diff(t)>0) or
            not np.isfinite(t).all() or not np.isfinite(z).all()):
        raise ValueError('圆屏计数时间序列不完整')
    if (logits.shape!=(len(t),5,3,11) or quality.shape!=(len(t),5) or
            not np.isfinite(logits).all() or not np.isfinite(quality).all()):
        raise ValueError('圆屏计数帧或数字块不完整')
    if t[0] >= z[0] or t[-1] <= z[-1]:
        raise ValueError('缺少开头或结尾，无法校准累计计数')
    ceiling = np.searchsorted(z,t+.60)
    path = np.stack([_path(logits[:,k],quality[:,k],ceiling) for k in range(5)],axis=1)
    digits = logits.argmax(-1)
    raw = np.where(digits==10,0,digits) @ [100,10,1]
    readable = ((digits[...,2]!=10)&((digits[...,1]!=10)|(digits[...,0]==10))
                &(digits[...,0]!=0)&((digits[...,1]!=0)|(digits[...,0]!=10)))
    ranks = np.sort(logits,axis=-1)
    confident = (ranks[:,:,:,-1]-ranks[:,:,:,-2]).min(2)>=1.8
    valid = readable & confident & (quality>.53) & (path==raw)
    # Check the total against the chart clock without comparing any predicted
    # grade. Poor framing and other display layouts fail this test.
    close = ((np.searchsorted(z,t-.50)<=path.sum(1)) &
             (path.sum(1)<=np.searchsorted(z,t+.30)))
    if np.mean(close)<.70:
        raise ValueError('五档计数合计与谱面进度不一致，停用本次圆屏识别')
    valid[:,:2] &= close[:,None]
    points = {}
    support = {}
    for c,g in enumerate(GRADES):
        plateaus = 0
        for n in np.unique(path[:,c]):
            ix = np.flatnonzero((path[:,c]==n)&valid[:,c])
            if len(ix)<2:
                continue
            groups = np.split(ix,np.where(np.diff(t[ix])>.103)[0]+1)
            observed = [block for block in groups if len(block)>=2]
            if not observed:
                continue
            plateaus += 1
            for j in (observed[0][0], observed[-1][-1]):
                points.setdefault(round(float(t[j]),6),{})[g] = int(n)
        support[g] = plateaus
    if not all(support[g] for g in GRADES[2:]):
        raise ValueError('未能分别核实 GREAT、GOOD、MISS 计数栏')
    rows = [dict(t=k,counts=points[k]) for k in sorted(points)]
    return rows,dict(frames=len(t),clock_agreement=round(float(np.mean(close)),5),
                     plateaus=support,observations=len(rows))


def scan(meta,quad,note_times,window,path,stopped):
    import cv2
    import time
    from gauge_review import checked_counts
    started = time.monotonic()
    at = np.sort(np.asarray(note_times,float))
    grid = coordinates(quad,meta['width'],meta['height'])
    low = np.maximum(0,np.floor(grid.min((0,1)))-3).astype(int)
    high = np.minimum([meta['width'],meta['height']],np.ceil(grid.max((0,1)))+4).astype(int)
    if min(high-low)<28 or np.prod(high-low)>1500000:
        raise ValueError('圆屏上沿区域过小或取景异常')
    grid -= np.float32(low)
    begin = max(window[0],at[0]-1.2)
    end = min(window[1],at[-1]+1.55)
    net,signature = _engine(path)
    cap = cv2.VideoCapture(str(meta['video']),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    try:
        if not cap.isOpened():
            raise ValueError('无法读取圆屏计数的原始视频帧')
        if begin>0:
            cap.set(cv2.CAP_PROP_POS_MSEC,max(0,begin-.25)*1000)
        batch,reference,times,outputs = [],None,[],[]
        def flush():
            nonlocal reference
            if reference is None:
                samples = [cv2.remap(a,grid,None,cv2.INTER_CUBIC) for a in batch[::max(1,len(batch)//48)]]
                reference = _reference(np.median(samples,axis=0).astype(np.uint8))
                before = [a for a,t in zip(batch,times) if t<at[0]-.12]
                reference = align_zeros(before,grid,reference)
            cells,alignment = zip(*(extract(a,grid,reference) for a in batch))
            outputs.append(recognize(net,cells,alignment))
            batch.clear()
        block = max(12,min(96,int(64000000//(3*np.prod(high-low)))))
        while cap.grab():
            if len(times)%24==0 and stopped():
                raise InterruptedError('圆屏计数分析暂停')
            ok,frame = cap.retrieve()
            if not ok: break
            sec = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if sec<begin or times and sec<=times[-1]:continue
            if sec>end:break
            batch.append(frame[low[1]:high[1],low[0]:high[0]].copy())
            times.append(sec)
            if len(batch)>=block:flush()
        if batch:flush()
    finally:
        cap.release()
    if not outputs:
        raise ValueError('没有可用的圆屏帧')
    rows,proof = decode(times,*(np.concatenate(col) for col in zip(*outputs)),at)
    points = checked_counts(rows,window,len(at))
    proof.update(method='rim_counter_onnx',model=signature,elapsed=round(time.monotonic()-started,3))
    return points,proof


def prefer_manual(j,x,obs):
    """An inconsistent automatic column must not block a verified board."""
    status=j.get('counter_status',{})
    if 'counter_points' in x:
        return
    if status.get('method')!='rim_counter_onnx' or not obs.get('counter_points'):
        return
    if not obs.get('whole_chart',j.get('whole_chart')) or obs.get('result_table') is None:
        return
    import core
    from gauge_review import finish_table
    totals=finish_table(core.summary(j['project']),obs['result_table'])['counts']
    remove={g for r in obs['counter_points'] for g,n in r['counts'].items() if n>totals[g]}
    if remove:
        filtered=[]
        for row in obs['counter_points']:
            values={g:v for g,v in row['counts'].items() if g not in remove}
            if values:filtered.append(dict(t=row['t'],counts=values))
        obs['counter_points']=filtered
        j['counter_status']=dict(status,ignored=sorted(remove),observations=len(filtered))


def attach(j):
    """This is deliberately outside test mode and the judgement model."""
    if (j.get('mode_name') not in ('analyzeByAI','practice','resume') or j.get('counter_status')
            or not j.get('whole_chart') or 'counter_points' in j.get('observed',{})
            or j.get('score_finished') or not j.get('rows')):
        return
    import session_store
    project = j['project']
    quad = j.get('counter_quad') or project.get('quad') or j.get('params',{}).get('quad')
    path = location()
    if not quad or not path.is_file() or project.get('scene')=='capture':
        return
    try:
        rows,proof = scan(j['m'],quad,[r['q'] for r in j['rows']],j['window'],path,
                           lambda:session_store.stopped(j))
        j.setdefault('observed',{})['counter_points'] = rows
        j['counter_status'] = proof
    except InterruptedError:
        raise
    except Exception as exc:
        j['counter_status'] = dict(method='unavailable',reason=str(exc)[:160])
