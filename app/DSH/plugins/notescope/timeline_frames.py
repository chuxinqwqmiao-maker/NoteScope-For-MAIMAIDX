"""Sample distinct presentation timestamps for a temporal ONNX model.
No FPS conversion. All images stay in the requested interval and are fed to the
same local models. When available, OpenCV can follow the eight rim fiducials.
"""
from bisect import bisect_left
from collections import deque
from contextlib import closing
from queue import Queue, Empty
from threading import Thread
import math
import re
import subprocess

import numpy as np
from PIL import Image

import core

try:
    import cv2
except ImportError:
    cv2 = None

_RADIUS = .454
_TIMING = re.compile(rb'^\[Parsed_showinfo_\d+ [^]]+\]\s+n:\s*(\d+)\s+pts:\s*\S+\s+pts_time:\s*(\S+)')
_A = np.radians(np.arange(8)*45. + 22.5)
_MARKS = np.float32(np.stack((np.sin(_A), -np.cos(_A)), axis=-1))
_GRID = np.float32(np.mgrid[-26:27, -26:27][::-1].transpose(1, 2, 0)/185.)
_ROT = np.float32([[[-y, -x], [x, -y]] for x, y in _MARKS])
_PATCHES = np.einsum('nij,hwj->nhwi', _ROT, _GRID) + _MARKS[:, None, None, :]
_DY, _DX = np.mgrid[-12:13, -12:13]
_TEMPLATE = np.uint8(np.where((abs(_DY) <= 1) | (_DX**2+_DY**2 < 38), 220, 40))
_PENALTY = np.float32(.00058*(np.mgrid[-14:15,-14:15]**2).sum(0))


def _decode(meta, start, end, vf, shape):
    """Associate each raw frame with its PTS, including VFR and clip seeks."""
    timestamps = Queue()
    cmd = ['ffmpeg','-hide_banner','-nostats','-v','info','-nostdin','-xerror',
           '-copyts','-start_at_zero','-ss',str(max(0.,start)),'-t',str(end-max(0.,start)),
           '-protocol_whitelist','file','-i',meta['video'],'-map','0:V:0',
           '-an','-sn','-dn','-vf','showinfo=checksum=0,'+vf,'-fps_mode','passthrough','-f','rawvideo','-']
    failure = '连续帧解码失败或时间戳不完整。'
    def listen(stream):
        try:
            for line in stream:
                result = _TIMING.match(line)
                if result:
                    timestamps.put((int(result[1]), float(result[2])))
        finally:
            timestamps.put(None)
    size = math.prod(shape)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        worker = Thread(target=listen, args=(proc.stderr,), daemon=True)
        worker.start()
        prev = -math.inf
        index = 0
        try:
            while True:
                data = proc.stdout.read(size)
                stamp = timestamps.get(timeout=20)
                if not data:
                    if stamp is not None or proc.wait(timeout=15):
                        raise ValueError(failure)
                    break
                if len(data) != size or stamp is None or stamp[0] != index or not math.isfinite(stamp[1]):
                    raise ValueError(failure)
                index += 1
                t = stamp[1]
                if t < prev-.0001:
                    raise ValueError('时间戳倒退，无法可靠区分判定帧。')
                if t <= prev+.0001 or t < start or t >= end:
                    continue
                prev = t
                yield t, np.frombuffer(data, np.uint8).reshape(shape)
        except (Empty, subprocess.TimeoutExpired) as err:
            raise ValueError(failure) from err
        finally:
            if proc.poll() is None:
                proc.kill()
            worker.join(timeout=4)


def _project(mat, points):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1,1,2), mat).reshape(points.shape)


def _refine(gray, mat, template):
    locations = _project(mat, _PATCHES)
    chips = cv2.remap(gray,locations.reshape(-1,53,2),None,cv2.INTER_LINEAR).reshape(8,53,53)
    fit, score = [], []
    for n, patch in enumerate(chips):
        c = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        c = cv2.GaussianBlur(c, (3,3), .58) - _PENALTY
        _, value, _, (x,y) = cv2.minMaxLoc(c)
        score.append(value)
        fit.append(locations[n,12+y,12+x])
    before = _project(mat, _MARKS)
    delta = np.array(fit)-before
    ok = np.array(score) > .52
    if ok.sum() >= 2:
        shift = np.median(delta[ok], axis=0)
        radius = np.median(np.linalg.norm(before-before.mean(0), axis=1))
        ok &= np.linalg.norm(delta-shift,axis=1) < max(3., radius*.052)
        if ok.sum() >= 2:
            target = before + shift*.48
            target[ok] = np.array(fit)[ok]
            updated, _ = cv2.findHomography(_MARKS, .36*before+.64*target, 0)
            if updated is not None and np.isfinite(updated).all():
                mat = updated
    return mat, int(ok.sum()), float(np.mean(np.sort(score)[-5:]))


def _flow(a, b, mat):
    # Only points outside the playfield can vote for camera motion.
    angle = np.arange(0, math.pi*2, .12)
    radii = np.arange(1.025, 1.68, .07)
    ring = np.stack((np.sin(angle), -np.cos(angle)), axis=1)
    points = _project(mat, (ring[None, :, :]*radii[:, None, None]).reshape(-1, 2))
    h, w = a.shape
    good = ((points[:,0]>6) & (points[:,0]<w-6) & (points[:,1]>6) & (points[:,1]<h-6))
    points = points[good][::2].copy()
    if len(points)<20:
        return mat
    dest, status, err = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(21,21), maxLevel=3)
    valid = (status.ravel()==1) & (err.ravel()<15)
    if valid.sum() < 12:
        return mat
    aff, inliers = cv2.estimateAffinePartial2D(points[valid], dest[valid], method=cv2.RANSAC, ransacReprojThreshold=1.9)
    if aff is None or not .93 < np.linalg.det(aff[:,:2]) < 1.07 or inliers.sum() < 12:
        return mat
    if inliers.sum() >= 32:
        keep = inliers.ravel().astype(bool)
        more, _ = cv2.estimateAffine2D(points[valid][keep], dest[valid][keep], ransacReprojThreshold=1.8)
        if more is not None and np.linalg.norm(more[:,:2]-aff[:,:2]) < .025:
            aff = .75*aff + .25*more
    return np.vstack([aff,[0,0,1]]) @ mat


def _initial(quad, w, h):
    points = np.float32(quad).reshape(4,2)*np.float32([w,h])
    return cv2.getPerspectiveTransform(np.float32([[-1,-1],[1,-1],[-1,1],[1,1]])/(2*_RADIUS), points)


def _gray(meta, start, end, w, h, rate):
    # Motion estimation only. Never use decimated frames for reading grades.
    cmd = ['ffmpeg','-v','error','-nostdin','-xerror','-ss',str(start),'-t',str(end-start),
           '-protocol_whitelist','file','-i',meta['video'],'-map','0:V:0','-an','-sn','-dn',
           '-vf',f'fps={rate},scale={w}:{h},format=gray','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        try:
            k = 0
            while True:
                buf = proc.stdout.read(w*h)
                if not buf:
                    break
                if len(buf)!=w*h:
                    raise ValueError('镜头定位帧不完整。')
                yield start+(k+.5)/rate, np.frombuffer(buf,np.uint8).reshape(h,w)
                k += 1
            if proc.wait(timeout=10):
                raise ValueError('无法读取镜头定位帧。')
        finally:
            if proc.poll() is None:
                proc.kill()


def movement(meta, quad, window, stopped):
    """Follow a moving hand camera only when rim features corroborate the motion."""
    start, end = window
    if not quad or cv2 is None or end-start < 1.:
        return None
    w0,h0 = meta['width'],meta['height']
    s = min(1., 900./max(w0,h0))
    w, h = round(w0*s), round(h0*s)
    mat = _initial(quad, w, h)
    template = cv2.GaussianBlur(_TEMPLATE,(5,5),1.)
    index = []
    with closing(_gray(meta,start,end,w,h,1)) as sample:
        for t, gray in sample:
            if stopped():
                raise ValueError('NS_TASK_STOPPED · 已取消取景校准。')
            _, valid, value = _refine(gray, mat, template)
            index.append((valid,value,t))
    # If the original quad is consistently aligned, keep it exactly as supplied.
    good = [z for z in index if z[0]>=4]
    if len(good)<2 or len(good)>.82*len(index):
        return None
    anchor = max(good, key=lambda row: (row[0],row[1]))[2]
    times, matrices, quality = [], [], []
    # Decode small overlapping blocks. Backward/forward starts at the strongest
    # match. Only a few seconds of grayscale samples stay alive at once.
    rate = 15
    for sign in (-1, 1):
        last, transform = None, mat
        t0 = anchor
        while start <= t0 <= end:
            if stopped():
                raise ValueError('NS_TASK_STOPPED · 已取消取景校准。')
            t1 = min(end, max(start, t0+sign*10.))
            if abs(t1-t0)<.05:
                break
            with closing(_gray(meta,min(t0,t1),max(t0,t1),w,h,rate)) as seq:
                block = list(seq)
            if sign == -1:
                block.reverse()
            for t, gray in block:
                if last is not None:
                    transform = _flow(last,gray,transform)
                transform, valid, _ = _refine(gray,transform,template)
                last = gray
                positions = _project(transform,_MARKS)
                if (not np.isfinite(positions).all() or
                        np.max(abs(positions-_project(mat,_MARKS))) > .36*max(w,h)):
                    return None
                times.append(t)
                matrices.append(transform)
                quality.append(valid)
            t0 = t1
    if not times or np.mean(np.array(quality)>=3)<.45:
        return None
    order = np.argsort(times)
    mats = np.asarray(matrices)[order]
    positions = np.stack([_project(a,_MARKS) for a in mats])
    radius = np.median(np.linalg.norm(positions-positions.mean(1,keepdims=True),axis=2))
    travel = np.linalg.norm(positions-np.median(positions,axis=0),axis=2)
    amount = float(np.quantile(travel,.92)/max(1.,radius))
    if amount < .065:
        return None
    scale = np.diag([w0/w,h0/h,1.])
    return dict(times=np.asarray(times)[order], matrices=scale @ mats, motion=round(amount,5),
                fraction=round(float(np.mean(np.array(quality)>=3)),5))

def _matrix(track, t):
    times = track['times']
    k = int(np.searchsorted(times, t))
    if k <= 0:
        return track['matrices'][0]
    if k >= len(times):
        return track['matrices'][-1]
    mix = (t-times[k-1])/(times[k]-times[k-1])
    return track['matrices'][k-1]*(1.-mix)+track['matrices'][k]*mix



def _lamps():
    a,r = np.meshgrid(np.linspace(-np.pi/8,np.pi/8,52,endpoint=False),np.linspace(1.941,1.001,55))
    a = a[None]+_A[:,None,None]
    return np.float32(np.stack([r*np.sin(a),-r*np.cos(a)],-1))


_BEZEL = _lamps()


def _init_view(reader, need_lamps):
    w,h = reader.meta['width'],reader.meta['height']
    if reader.quad:
        quad = reader.quad
    else:
        x,y,a,b = reader.area
        quad = [x,y,x+a,y,x,y+b,x+a,y+b]
    base = _initial(quad,w,h)
    # Decode just the cabinet when it is one panel of a large composite video.
    x0,y0,x1,y1 = 0,0,w,h
    if not reader.track:
        points = _project(base,_BEZEL) if need_lamps else np.float32(quad).reshape(4,2)*[w,h]
        xy = points.reshape(-1,2)
        x0,y0 = (max(0,2*(int(n)//2)-10) for n in xy.min(0))
        x1,y1 = (min(size,2*math.ceil(n/2)+10) for size,n in zip((w,h),xy.max(0)))
    if x1-x0<80 or y1-y0<80:
        raise ValueError('机台取景过小或超出画面。')
    dx,dy = x1-x0,y1-y0
    scale = min(1.,1700./max(dx,dy))
    ow,oh = round(dx*scale),round(dy*scale)
    vf = f'crop={dx}:{dy}:{x0}:{y0}:exact=1,scale={ow}:{oh}:flags=bilinear,format=rgb24'
    reader.roi = np.float64([[ow/dx,0,-x0*ow/dx],[0,oh/dy,-y0*oh/dy],[0,0,1.]])
    reader.initial = reader.roi @ base
    step = 1./(reader.side*_RADIUS)
    c = reader.side/2
    reader.to_unit = np.array([[step,0,-c*step],[0,step,-c*step],[0,0,1.]])
    reader.outer = None
    if need_lamps and not reader.track:
        reader.outer = _project(reader.initial,_BEZEL).reshape(-1,52,2)
    return vf,(oh,ow,3)


def _desk(reader, frame, stamp):
    mat = reader.roi @ _matrix(reader.track, stamp) if reader.track else reader.initial
    picture = cv2.warpPerspective(frame,mat @ reader.to_unit,(reader.side,reader.side),
                                  flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    bezel = None
    if reader.lamps:
        xy = reader.outer
        if xy is None:
            xy = _project(mat,_BEZEL).reshape(-1,52,2)
        bezel = cv2.remap(frame,xy,None,cv2.INTER_LINEAR).reshape(8,55,52,3)
    return Image.fromarray(picture), bezel


def _patch(pic, row, bezel):
    """Two optical cues on the same source frame. Never read the score."""
    a = math.radians(row['a'])
    c,s = math.cos(a),math.sin(a)
    scale = _RADIUS*pic.width
    x,y = pic.width/2+scale*s,pic.height/2-scale*c
    step = .47*scale/90.
    coords = (step*c,-step*s,x-step*(48*c-26*s),step*s,step*c,y-step*(48*s+26*c))
    img = pic.transform((96,96),Image.Transform.AFFINE,coords,Image.Resampling.BILINEAR)
    result = Image.new('RGB',(64,96))
    if cv2 is None:
        result.paste(img.resize((64,64), Image.Resampling.BOX))
    else:
        result.paste(Image.fromarray(cv2.resize(np.asarray(img),(64,64),interpolation=cv2.INTER_AREA)))
        if bezel is not None:
            band = bezel[int(row['label'])-1]
            result.paste(Image.fromarray(cv2.resize(band,(64,32),interpolation=cv2.INTER_AREA)),(0,64))
    return result


def panel(pic, row, bezel=None):
    return _patch(pic, row, bezel)


def camera_motion(job, quad, stopped):
    """Keep a single track for this job, including a completed static result.

    Pages are decoded in small groups. The motion scan, in contrast, spans the
    entire gameplay window. Share only geometry, not images, between groups.
    """
    if stopped():
        raise ValueError('NS_TASK_STOPPED · 已取消取景校准。')
    from pathlib import Path
    meta = job['m']
    window = tuple(job['window'])
    try:
        video = Path(meta['video']).resolve()
        info = video.stat()
    except (KeyError, OSError, TypeError, ValueError):
        return movement(meta, quad, window, stopped)
    key = (video, info.st_size, info.st_mtime_ns, meta['width'], meta['height'],
           window, tuple(quad), tuple(job['area']), job.get('scene'), cv2 is not None)
    cache = job.setdefault('_motion_cache', {})
    if cache.get('key') == key:
        return cache['track']
    track = movement(meta, quad, window, stopped)
    if stopped():
        raise ValueError('NS_TASK_STOPPED · 已取消取景校准。')
    cache.update(key=key, track=track)
    return track


class Sampler:
    """Consume successive small batches. Output times refer to actual frames."""
    def __init__(self, job, review):
        self.job, self.review = job, review
        self.meta = job['m']
        self.area = job['area']
        self.quad = job['rows'][0].get('quad')
        self.track = None
        self.history = deque()
        self.done = False
        self.stream = None
        self.side = 640
        self.keep = 0.
        self.last_t = None
        self.stats = dict(source='native_pts', stabilized=False, frames=0, max_gap=0.)
        self.job['sampling'] = self.stats

    def __enter__(self):
        start, stop = self.job['window']
        # Do not track a separate, already stable digital capture.
        if self.quad and self.job.get('scene') != 'dual':
            self.track = camera_motion(self.job,self.quad,lambda: self.review.stopped(self.job))
        if self.track:
            self.stats.update(stabilized=True, motion=self.track['motion'], support=self.track['fraction'])
        start = max(start,self.job['rows'][0]['q']-.66)
        end = min(stop,self.job['rows'][-1]['q']+1.)
        self.keep = start
        self.lamps = (cv2 is not None and 'feedback' in self.job['temporal_models']
                      and self.job.get('scene')!='dual')
        self.stats['bezel'] = self.lamps
        if cv2 is not None:
            vf, shape = _init_view(self,self.lamps)
        else:
            vf = core.focus_filter(self.meta,self.area,self.quad,self.side)+',format=rgb24'
            shape = (self.side,self.side,3)
        self.stream = _decode(self.meta,start,end,vf,shape)
        return self

    def __exit__(self, *exc):
        self.stream.close()
        self.history.clear()

    def prune(self, q):
        # A late miss and an early slide may fall on opposite sides of q.
        self.keep = max(self.keep,q-.62)
        while len(self.history)>1 and self.history[1][0]<self.keep:
            self.history.popleft()

    def _next(self):
        if self.done:
            return None
        count = self.stats['frames']
        if count % 60 == 0 and self.review.stopped(self.job):
            raise ValueError('NS_TASK_STOPPED · 连续帧推理已取消。')
        frame = next(self.stream, None)
        if frame is None:
            self.done = True
            return None
        s, _ = frame
        if self.last_t is not None:
            self.stats['max_gap'] = round(max(s - self.last_t, self.stats['max_gap']), 6)
        self.last_t = s
        self.stats['frames'] = count + 1
        return frame

    def _project_frame(self, stamp, data):
        if cv2 is None:
            return Image.fromarray(data), None
        return _desk(self, data, stamp)

    def _advance(self, t):
        while not self.history or self.history[-1][0] < t:
            frame = self._next()
            if frame is None:
                break
            s, data = frame
            if s < self.keep-.1:
                continue
            photo, lights = self._project_frame(s, data)
            self.history.append((s,photo,lights))
            if len(self.history)>420:
                raise ValueError('连续帧过多，无法安全处理本批。')
        if not self.history:
            raise ValueError('指定视频区间没有有效源帧。')

    def _sparse_tiles(self, tasks, rows):
        """One review page, one forward read. Warp only the selected native frames."""
        if self.last_t is not None or self.done:
            raise ValueError('单次取图需要新的采样器。')
        left, right = None, self._next()
        if right is None:
            raise ValueError('指定视频区间没有有效源帧。')
        last, picture, tiles = None, None, {}
        for t, idx, k in tasks:
            while right is not None and right[0] < t:
                left, right = right, self._next()
            # Equal distances select the earlier frame, just like the full reader.
            stamp, data = (left if right is None or
                           (left is not None and t - left[0] <= right[0] - t) else right)
            if stamp != last:
                picture, _ = self._project_frame(stamp, data)
                last = stamp
            row = rows[idx]
            row['times'][k] = stamp
            tiles[row['i'], k] = self.review.tile(picture, row)
        return tiles

    def frames(self, meta, area, rows, tile_fn=None, *, single_pass=False):
        tasks = sorted((t,idx,k) for idx,row in enumerate(rows) for k,t in enumerate(row['times']))
        if not tasks:
            return {}
        if single_pass:
            if tile_fn is not None:
                raise ValueError('单次取图只用于待核页。')
            return self._sparse_tiles(tasks, rows)
        self._advance(tasks[-1][0])
        times = [e[0] for e in self.history]
        tiles = {}
        for t,idx,k in tasks:
            row = rows[idx]
            pos = bisect_left(times, t)
            if pos and (pos == len(times) or t - times[pos-1] <= times[pos] - t):
                pos -= 1
            stamp, pic, bezel = self.history[pos]
            # Clamped times and duplicated samples share the same source timestamp.
            row['times'][k] = stamp
            if tile_fn is panel:
                value = panel(pic,row,bezel)
            else:
                value = (tile_fn or self.review.tile)(pic,row)
            tiles[row['i'],k] = value
        return tiles

    def late_frames(self, meta, area, rows, window):
        times = self.review.delayed_times(rows,window)
        clips = [dict(row,times=times[row['i']]) for row in rows]
        return times, self.frames(meta,area,clips)


def batches(rows):
    """Bound both chart density and time span. Keep overlapping source frames."""
    pos = 0
    while pos<len(rows):
        end = pos+1
        while end < min(pos+48,len(rows)) and rows[end]['q']-rows[pos]['q'] < 1.8:
            end += 1
        yield rows[pos:end]
        pos = end
