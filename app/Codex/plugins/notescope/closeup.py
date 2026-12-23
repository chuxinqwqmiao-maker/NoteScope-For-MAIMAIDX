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
_TEMPLATE = cv2.GaussianBlur(view._TEMPLATE, (5, 5), 1.0) if cv2 is not None else None


def locate(gray, matrix):
    """Find the fixed buttons in a local tangent frame. Ignore the hands and playfield."""
    xy = view._project(matrix, view._PATCHES)
    patches = cv2.remap(gray, xy.reshape(-1, 53, 2), None, cv2.INTER_LINEAR).reshape(8, 53, 53)
    displacements = np.zeros((8, 2))
    scores = np.zeros(8)
    for i, chip in enumerate(patches):
        score = cv2.matchTemplate(chip, _TEMPLATE, cv2.TM_CCOEFF_NORMED)
        score = cv2.GaussianBlur(score, (3, 3), 0.55)
        _, peak, _, (x, y) = cv2.minMaxLoc(score - view._PENALTY * 0.42)
        if peak < 0.51 or min(x, y, 28 - x, 28 - y) < 1:
            continue
        near = score[y - 1 : y + 2, x - 1 : x + 2]
        gradients = np.array([near[1, 2] - near[1, 0], near[2, 1] - near[0, 1]])
        curvature = 2 * near[1, 1] - np.array([near[1, 0] + near[1, 2], near[0, 1] + near[2, 1]])
        offset = np.clip(0.5 * gradients / np.maximum(curvature, 0.001), -0.65, 0.65)
        displacements[i] = (view._ROT[i] @ (np.array([x - 14, y - 14]) + offset)) / 185.0
        scores[i] = peak
    return displacements, scores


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


def warp(rgb, matrix):
    tile = cv2.warpPerspective(
        rgb,
        matrix @ TO_UNIT,
        (SIDE, SIDE),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return restore(tile)


# For moving shots, verify the translation against short arcs halfway
# between the fiducials. Flickering outer lamps are outside the search area.
_dir = np.arange(8) * math.pi / 4
_arc = np.stack([np.sin(_dir), -np.cos(_dir)], axis=1)
_offset = np.arange(-9, 10)
_rays = _dir[:, None] + np.radians([-2.0, 0.0, 2.0])
_probes = np.float32(
    np.stack([np.sin(_rays), -np.cos(_rays)], axis=-1)[:, :, None, :]
    * (1.0 + _offset[None, None, :, None] / R)
)


def rim_shift(gray, base, pose):
    if pose is None:
        return None
    pos = view._project(base @ rigid(pose), _probes)
    samples = (
        cv2.remap(gray, pos.reshape(-1, len(_offset), 2), None, cv2.INTER_LINEAR)
        .reshape(8, 3, -1)
        .astype(np.float32)
    )
    values = np.median(samples, axis=1)
    contrast = values[:, 4:-4] - 0.5 * (values[:, :-8] + values[:, 8:])
    weight = np.maximum(contrast - 18.0, 0.0) ** 1.5
    strength = weight.sum(1)
    keep = (strength > 185) & (values.max(1) > 116)
    if keep.sum() < 4:
        return pose
    delta = (weight @ _offset[4:-4]) / np.maximum(strength, 0.1)
    good = _arc[keep]
    if np.linalg.norm(good.mean(0)) > 0.53 or np.linalg.cond(good) > 2.3:
        return pose
    design = np.column_stack((good, np.ones(len(good))))
    shift = np.linalg.lstsq(design, delta[keep], rcond=None)[0]
    if np.max(abs(design @ shift - delta[keep])) > 1.28 or np.linalg.norm(shift[:2]) > 3.7:
        return pose
    adjusted = pose.copy()
    adjusted[:2] += shift[:2] * 0.73 / R
    return adjusted


def stabilise(source, matrix, track, fps, stats):
    """Use short, centred windows for camera pose only. Pixels come from one frame."""
    history = deque()
    last = np.zeros(3)
    look = max(2, round(0.073 * fps))
    index = 0

    def emit(index, last):
        _, rgb, base, measured = next(v for v in history if v[0] == index)
        valid = [(v[0] - index, v[3]) for v in history if abs(v[0] - index) <= look and v[3] is not None]
        pose = last
        if valid:
            dist, obs = map(np.asarray, zip(*valid))
            mid = np.median(obs, axis=0)
            w = (look + 1 - abs(dist)).astype(float)
            w *= np.minimum(1.0, 0.007 / np.maximum(0.00001, np.linalg.norm(obs - mid, axis=1)))
            pose = np.average(obs, axis=0, weights=w)
            if measured is not None and np.linalg.norm(measured - mid) < 0.012:
                # Correct genuine shake even at the highest frame rate.
                pose = 0.76 * measured + 0.24 * pose
            elif measured is not None and np.linalg.norm(measured - last) < 0.009:
                pose = measured
        stats['frames'] += 1
        if measured is not None:
            stats['locked'] += 1
        return pose, warp(rgb, base @ rigid(pose))

    count = 0
    for stamp, frame in source:
        base = view._matrix(track, stamp) if track else matrix
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        corr = correction(*locate(gray, base))
        if track:
            corr = rim_shift(gray, base, corr)
        history.append((count, frame, base, corr))
        count += 1
        if count > index + look:
            last, tile = emit(index, last)
            yield tile
            index += 1
            while history and history[0][0] < index - look:
                history.popleft()
    while index < count:
        last, tile = emit(index, last)
        yield tile
        index += 1


def layout(meta, quad, start, seconds, guard, preview):
    w, h = meta['width'], meta['height']
    base = view._initial(quad, w, h)
    end = min(meta['duration'], start + seconds)
    # The most reliable rim can precede the selected excerpt by several
    # seconds. Only the pose pass may read beyond the requested crop.
    if meta['duration'] < 1.0:
        return base, None
    if preview:
        end = min(meta['duration'], start + 2.0)
    if start > 0.0 or end < meta['duration'] - 0.01:
        start = max(0.0, start - 20.0)
        end = min(meta['duration'], end + 20.0)
    # A fixed over-the-shoulder recording should not follow a moving sleeve.
    # If possible estimate the shape once for the whole take. Correct only
    # the in-plane pose from live frames. Full tracking is for substantial travel.
    scale = min(1.0, 960 / max(w, h))
    sw, sh = round(w * scale), round(h * scale)
    sample_matrix = view._initial(quad, sw, sh)
    samples = []
    with closing(view._gray(meta, start, end, sw, sh, 1)) as stream:
        for _, gray in stream:
            guard()
            samples.append(locate(gray, sample_matrix))
    reliable = sum(correction(*a) is not None for a in samples)
    if 2 <= reliable < 0.78 * len(samples):

        def cancelled():
            guard()
            return False

        track = view.movement(meta, quad, (start, end), cancelled)
        if track is not None:
            return base, regularize(track)
    return base @ reference(samples), None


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


def stream(task, quad, fps, stats, guard):
    meta = task['meta']
    start = task['start']
    width, height = meta['width'], meta['height']
    count = 1 if task['preview'] else max(1, round(task['seconds'] * fps))
    cv2.setNumThreads(min(3, max(1, cv2.getNumThreads())))
    base, track = layout(meta, quad, start, task['seconds'], guard, task['preview'])
    window = (0, 0, width, height)
    if track is None:
        # Crop only to reduce pipe traffic. No rescaling until the final warp.
        points = np.asarray(quad).reshape(4, 2) * [width, height]
        margin = 0.10 * max(np.ptp(points, axis=0)) + 8
        x, y = np.maximum(0, 2 * np.floor((points.min(axis=0) - margin) / 2)).astype(int)
        a, b = np.minimum([width, height], 2 * np.ceil((points.max(axis=0) + margin) / 2)).astype(int)
        if min(a - x, b - y) >= 96:
            window = (x, y, a - x, b - y)
            base = np.float64([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ base
    stats.update(method='rim_pose', size=SIDE, frames=0, locked=0, moving=track is not None, fps=fps)
    with closing(frames(meta, start, count, fps, window, guard)) as source:
        for image in stabilise(source, base, track, fps, stats):
            yield Image.fromarray(image)
