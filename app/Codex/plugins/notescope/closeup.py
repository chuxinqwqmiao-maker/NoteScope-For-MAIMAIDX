"""Stream the camera close-up without intermediate files or repeated rescaling."""

from collections import deque
from contextlib import closing
import math
import subprocess

import numpy as np
from PIL import Image

import timeline_frames as view

cv2 = view.cv2
SIDE = 844
R = SIDE * view._RADIUS
TO_UNIT = np.float64([[1 / R, 0.0, -SIDE * 0.5 / R], [0.0, 1 / R, -SIDE * 0.5 / R], [0.0, 0.0, 1.0]])
_TARGET = view._MARKS
_ROTATE = np.column_stack((-_TARGET[:, 1], _TARGET[:, 0]))


def correction(delta, scores):
    mask = scores > 0.55
    if mask.sum() < 3:
        return None
    d = np.median(delta[mask], axis=0)
    mask &= np.linalg.norm(delta - d, axis=1) < 0.036
    if mask.sum() < 3:
        return None
    for _ in range(2):
        bins = _ROTATE[mask]
        spread = bins - bins.mean(0)
        power = (spread**2).sum()
        if power < 1.6:
            return None
        angle = float(np.sum(spread * delta[mask]) / power)
        shift = np.median(delta[mask] - bins * angle, axis=0)
        errors = np.linalg.norm(delta - shift - _ROTATE * angle, axis=1)
        mask &= errors < 0.014
        if mask.sum() < 3:
            return None
    if np.linalg.norm(shift) > 0.069 or abs(angle) > 0.038:
        return None
    return np.array([*shift, angle])


def rigid(v):
    x, y, theta = v
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def reference(samples):
    """Fit a *single* calibration for a stationary camera, with outlier rejection."""
    if len(samples) < 4:
        return np.eye(3)
    deltas, scores = map(np.asarray, zip(*samples))
    has = scores > 0.60
    enough = has.sum(0) >= max(3, 0.17 * len(scores))
    if enough.sum() < 6:
        return np.eye(3)
    shifts = np.array([np.median(deltas[has[:, i], i], 0) for i in np.flatnonzero(enough)])
    points = _TARGET[enough]
    if np.max(np.linalg.norm(shifts, axis=1)) > 0.039:
        return np.eye(3)
    h, _ = cv2.findHomography(points, points + shifts, 0)
    if h is None or not np.isfinite(h).all():
        return np.eye(3)
    residual = np.linalg.norm(view._project(h, points) - points - shifts, axis=1)
    corners = np.float32([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    if (
        max(residual) > 0.008
        or np.linalg.norm(view._project(h, corners) - corners, axis=1).max() > 0.052
    ):
        return np.eye(3)
    return h


def regularize(track):
    """Damp noisy changes in the apparent scale, retaining real camera movement."""
    times = track['times']
    m = track['matrices']
    if len(times) < 4:
        return track
    m = m / m[:, 2:3, 2:3]
    centers = m[:, :2, 2].copy()
    shape = m.copy()
    shape[:, :2, :] -= centers[:, :, None] * m[:, 2:3, :]
    result = []
    for k, t in enumerate(times):
        lo, hi = np.searchsorted(times, [t - 0.2, t + 0.2])
        weights = np.exp(-0.5 * ((times[lo:hi] - t) / 0.084) ** 2)
        geometry = np.average(shape[lo:hi], axis=0, weights=weights)
        geometry[:2, :] += centers[k, :, None] * geometry[2:3, :]
        result.append(geometry)
    return dict(track, matrices=np.array(result))


def restore(rgb):
    """Bound local contrast enhancement, preserving colours and real plate detail."""
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    low = cv2.GaussianBlur(y, (7, 7), 1.25)
    delta = cv2.addWeighted(y, 1.0, low, -1.0, 128.0)
    # Zero out sensor noise. Limit overshoot at white glyphs and lamp edges.
    gain = cv2.LUT(delta, _LUT)
    return cv2.addWeighted(rgb, 1.0, cv2.cvtColor(gain, cv2.COLOR_GRAY2RGB), 1.0, -128.0)


_levels = np.arange(256, dtype=float) - 128.0
_LUT = np.uint8(128.0 + np.rint(np.sign(_levels) * np.clip((abs(_levels) - 1.5) * 0.46, 0, 9)))


def warp(rgb, matrix, *, clipped=False):
    tile = cv2.warpPerspective(
        rgb,
        matrix @ TO_UNIT,
        (SIDE, SIDE),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT if clipped else cv2.BORDER_REPLICATE,
    )
    return restore(tile)


def stabilise(source, matrix, ratio, fps, stats):
    """Follow plastic keys only. A covered frame inherits the last valid pose."""
    import button_rim
    history = deque()
    last = np.zeros(3)
    guide = np.zeros(3)
    look = max(2, round(0.073 * fps))
    index = count = 0
    scale = 2 * view._RADIUS * button_rim.MARGIN
    physical = matrix @ np.diag([1./scale,1./scale,1.])

    def emit(index, prior):
        sample = next(v for v in history if v[0] == index)
        _, rgb, measured = sample
        sample[1] = None  # retain past pose data, release the source pixels
        valid = [(v[0]-index,v[2]) for v in history if abs(v[0]-index)<=look and v[2] is not None]
        pose = prior
        if valid:
            dist, obs = map(np.asarray,zip(*valid))
            mid = np.median(obs,axis=0)
            weights = (look+1-abs(dist))*np.minimum(1., .009/np.maximum(.00001,np.linalg.norm(obs-mid,axis=1)))
            pose = np.average(obs,axis=0,weights=weights)
            if measured is not None and np.linalg.norm(measured-mid)<.018:
                pose[:2] = .68*measured[:2] + .32*pose[:2]
        stats['frames'] += 1
        if measured is not None:
            stats['locked'] += 1
            if np.linalg.norm(measured[:2])>.022 or abs(measured[2])>.02:stats['moving']=True
        move=button_rim.placement(pose)
        move[:2,2]/=scale
        return pose, warp(rgb, matrix @ move, clipped=stats.get('clipped',False))

    for _, frame in source:
        corr=None
        if ratio:
            gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
            corr=button_rim.follow(gray,physical,ratio,guide)
            if corr is None and np.linalg.norm(guide)>.024:
                corr=button_rim.follow(gray,physical,ratio,np.zeros(3))
            if corr is not None:guide=corr
        if count == 0:
            look = min(look, max(1, (60 << 20) // frame.nbytes))
        history.append([count,frame,corr])
        count+=1
        if count>index+look:
            last,tile=emit(index,last)
            yield tile
            index+=1
            while history and history[0][0]<index-look:history.popleft()
    while index<count:
        last,tile=emit(index,last)
        yield tile
        index+=1


def frames(meta, start, count, fps, window, guard):
    x, y, w, h = window
    # Keep the camera and the second (overview) branch on precisely the same
    # ffmpeg presentation clock. The look-ahead never delays the output PTS.
    vf = (
        f'setpts=PTS-STARTPTS,fps={fps},crop={w}:{h}:{x}:{y}:exact=1,'
        'tpad=stop_mode=clone:stop=2,format=rgb24'
    )
    cmd = [
        'ffmpeg',
        '-v',
        'error',
        '-nostdin',
        '-xerror',
        '-ss',
        str(start),
        '-protocol_whitelist',
        'file',
        '-i',
        meta['video'],
        '-map',
        '0:V:0',
        '-an',
        '-sn',
        '-dn',
        '-vf',
        vf,
        '-threads',
        '2',
        '-frames:v',
        str(count),
        '-f',
        'rawvideo',
        '-',
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for k in range(count):
                guard()
                buf = proc.stdout.read(w * h * 3)
                if len(buf) != w * h * 3:
                    raise ValueError('左侧近景解码缺帧，已停止导出。')
                yield start + (k + 0.5) / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            if proc.wait(timeout=15):
                raise ValueError('左侧近景解码失败。')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def stream(task, quad, fps, stats, guard, left_view=None, *, as_array=False):
    meta = task['meta']
    start = task['start']
    width, height = meta['width'], meta['height']
    count = 1 if task['preview'] else max(1, round(task['seconds'] * fps))
    cv2.setNumThreads(min(3, max(1, cv2.getNumThreads())))
    guard()
    base=view._initial(quad,width,height)
    plan=left_view or {}
    ratio=plan.get('ratio') if plan.get('method')=='button_rings' else None
    window = (0, 0, width, height)
    # Include the whole annulus and a movement allowance. Bound pipe traffic
    # on tall recordings and wide camera feeds, without any extra rescaling.
    points = np.asarray(quad).reshape(4, 2) * [width, height]
    if ratio:
        import button_rim
        extent = (ratio * 1.12 + .36) / (2 * view._RADIUS * button_rim.MARGIN)
        boundary = button_rim.project(base,button_rim.RAYS * extent)
        points = np.vstack([points,boundary])
    margin = (0.01 if ratio else 0.10) * max(np.ptp(points, axis=0)) + 8
    x, y = np.maximum(0, 2 * np.floor((points.min(axis=0) - margin) / 2)).astype(int)
    a, b = np.minimum([width, height], 2 * np.ceil((points.max(axis=0) + margin) / 2)).astype(int)
    if min(a - x, b - y) >= 96:
        window = (x, y, a - x, b - y)
        base = np.float64([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ base
    stats.update(method=plan.get('method','fixed_quad'), size=SIDE, frames=0, locked=0, moving=False, fps=fps)
    if ratio:stats.update({k:plan[k] for k in ('ratio','inner','outer','votes','residual','fit','clipped','calibration','markers','marker_error_px','outer_visible') if k in plan})
    with closing(frames(meta, start, count, fps, window, guard)) as source:
        for image in stabilise(source, base, ratio, fps, stats):
            yield image if as_array else Image.fromarray(image)
