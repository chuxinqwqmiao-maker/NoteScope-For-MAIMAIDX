"""Physical maimai button annulus. This is display geometry, never judgement evidence.

The two circles are concentric on the cabinet plane. Their image ellipses need
not share a centre after perspective projection. The fit uses the two radial
steps across the plastic keys, not the white timing line or its eight dots.
"""
import math
import cv2
import numpy as np

MARGIN = 1.045  # leave the entire round screen and a narrow band of plastic
N = 160
_angles = np.arange(N) * (math.tau / N)
RAYS = np.float32(np.stack((np.sin(_angles), -np.cos(_angles)), axis=1))
CORNERS = np.float32([[-1, -1], [1, -1], [-1, 1], [1, 1]])
LO, HI = 1.19, 1.49


def project(matrix, xy):
    return cv2.perspectiveTransform(np.float32(xy).reshape(-1, 1, 2), matrix).reshape(xy.shape)


def _sample(gray, matrix, points):
    pos = project(matrix, points)
    height, width = gray.shape
    valid = ((pos[..., 0] >= 1) & (pos[..., 0] < width-2) &
             (pos[..., 1] >= 1) & (pos[..., 1] < height-2))
    data = cv2.remap(gray, pos.reshape(-1, pos.shape[-2], 2), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).reshape(valid.shape)
    return data.astype(np.float32, copy=False), valid


def _profile(gray, matrix, radii, rays=RAYS):
    # A long and a short baseline must agree. A thin luminous stripe typically
    # returns to the previous level on its far side and gets no such support.
    points = rays[:, None, :] * radii[..., None]
    v, ok = _sample(gray, matrix, points)
    fine = v[..., 12:-8] - v[..., 8:-12]
    left = .5*(v[..., :-20] + v[..., 2:-18])
    right = .5*(v[..., 20:] + v[..., 18:-2])
    wide = right-left
    # Reject both sides of a thin bright line, including its blurred slopes.
    near = np.maximum.reduce([v[..., i:i-20] for i in (7,9,10,11,13)])
    ridge = near > np.maximum(left,right) + 27.
    strength = np.minimum(np.abs(fine), np.abs(wide)*.94)
    return np.where((fine * wide > 0) & ~ridge & ok[..., 20:] & ok[..., :-20],
                    np.minimum(strength, 84.), 0.)


def _seeds(gray, matrix):
    radii = np.arange(.43, 1.756, .006, dtype=np.float32)
    strength = _profile(gray, matrix, radii)
    peaks = cv2.dilate(strength, np.ones((1, 9), np.uint8))
    s = (np.minimum(strength / 32., 1.) * .4 + np.minimum(peaks / 32., 1.) * .6)
    sectors = s.reshape(8, -1, s.shape[-1]).mean(axis=1)
    scores = s.mean(axis=0) * .72 + np.sort(sectors, axis=0)[2] * .28
    slots = []
    for i in np.argsort(-scores):
        if scores[i] < .14 or len(slots) >= 12:
            break
        r = float(radii[i+10])
        if all(abs(v-r) > .044 for v, _ in slots):
            slots.append((r, float(scores[i])))
    pairs = []
    for a, sa in slots:
        if not .53 < a < 1.19:
            continue
        for b, sb in slots:
            if not LO-.035 < b/a < HI+.035:
                continue
            score = (.54*sa + .46*sb - .50*abs(b/a-1.335) - .16*abs(a-.91))
            pairs.append((score, a, b/a))
    # A clipped outer rim can split a broad score peak around the correct
    # radius. Bracket the centre of the mechanical range for the best inner
    # edges; every proposal still needs two independent physical edge fits.
    ranked = sorted(pairs,reverse=True)[:6]
    for a in list(dict.fromkeys(r for _,r,_ in ranked))[:2]:
        for k in (1.30, 1.34, 1.38):
            if all(abs(a-x)>.005 or abs(k-y)>.008 for _,x,y in ranked):
                ranked.append((0.,a,k))
    return ranked


def _edges(gray, matrix, ratio, span, rays=RAYS):
    n = max(3, int(round(span/.006)))
    offsets = np.arange(-n-10, n+11, dtype=np.float32) * .006
    radii = np.float32([1., ratio])[:, None, None] + offsets
    strength = _profile(gray, matrix, radii, rays)
    offsets = offsets[10:-10]
    score = strength / (1.+(offsets / max(.013, .80*span))**2)
    peak = score.argmax(axis=-1)
    take = lambda values, i: np.take_along_axis(values, i[..., None], axis=-1)[..., 0]
    s = take(score, peak)
    a = take(score, np.maximum(0, peak-1))
    b = take(score, np.minimum(2*n, peak+1))
    delta = .5*(b-a)/np.maximum(2*s-a-b, .01)
    err = offsets[peak] + .006*np.clip(delta, -.5, .5)
    return err, take(strength, peak)


def _design(ratio):
    # Linearised radial displacement under translation, symmetric strain,
    # perspective and outer radius adjustment. The last two terms of the
    # homography can only be solved because we measured two distinct radii.
    x, y = np.tile(RAYS, (2, 1)).T
    outer = np.repeat([0., 1.], N)
    r = 1. + (ratio-1.)*outer
    return np.column_stack((x,y,r*x*x,r*y*y,2*r*x*y,-r*r*x,-r*r*y,outer))


def _refine(gray, seed, ratio):
    matrix = seed.copy()
    for span in (.105, .084, .060, .046, .032, .026):
        err, strength = _edges(gray, matrix, ratio, span)
        ok = strength > 9.
        if min(ok.mean(axis=1)) < .31:
            return
        A = _design(ratio)
        y = err.ravel()
        w = np.sqrt(np.clip((strength.ravel()-8.) / 32., 0., 1.))
        # Suppress hands, screws, panel joins and short partially covered arcs.
        for _ in range(3):
            lhs = A*w[:,None]
            regularizer = np.diag([.15, .15, .15, .15, .20, 1., 1., .30])
            v = np.linalg.solve(lhs.T@lhs+regularizer, lhs.T@(y*w))
            w *= np.minimum(1., max(.008, .31*span)/np.maximum(abs(A@v-y), 1e-6))
        x,y,sx,sy,skew,p,q,dr = v
        if np.linalg.norm([p,q]) > .13 or max(abs(sx),abs(sy),abs(skew)) > .14:
            return
        matrix = matrix @ np.array([[1.+sx, skew,x],[skew,1.+sy,y],[p,q,1.]])
        matrix /= matrix[2,2]
        ratio += dr
        if not LO-.04 < ratio < HI+.04 or np.linalg.norm(matrix[2,:2]) > .24:
            return
    if not LO < ratio < HI or not np.isfinite(matrix).all():
        return
    frame = np.linalg.inv(seed) @ matrix
    if np.linalg.norm(frame[:2,2]) > .25 or np.linalg.det(frame[:2,:2]) < .57:
        return
    return matrix, float(ratio)


def _support(gray, matrix, ratio, tolerance):
    err, strength = _edges(gray, matrix, ratio, max(.027, tolerance*1.6))
    mask = (abs(err)<tolerance) & (strength>11.)
    # Both rings need broad coverage including opposite sides. Don't extend a
    # short crescent behind a sleeve into a whole circle.
    groups = mask.reshape(2, 8, -1).mean(2)
    support = mask.mean(1)
    if (min(support)<.36 or np.min((groups>.20).sum(1))<5
            or (mask[0]&mask[1]).mean()<.19):
        return
    residual = float(np.median(abs(err[mask])))
    weight = float((np.minimum(strength/37.,1.) * mask).mean())
    return support, residual, weight


def detect(frames, rect):
    """Joint fit on a temporal median, independently witnessed in source frames."""
    if len(frames)<3:
        return
    h,w = frames[0].shape
    x,y,a,b = np.array(rect,dtype=float)*[w,h,w,h]
    if min(a,b)<75 or not .50<a/b<2. or not np.isfinite([x,y,a,b]).all():
        return
    seed = np.float64([[a/2,0,x+a/2],[0,b/2,y+b/2],[0,0,1]])
    gray = np.median(frames,axis=0).astype(np.float32)
    strongest = None
    for _,r,k in _seeds(gray,seed):
        fitted = _refine(gray,seed@np.diag([r,r,1.]),k)
        if fitted is None:
            continue
        matrix,k = fitted
        quality = _support(gray,matrix,k,.020)
        if quality is None:
            continue
        support,noise,weight = quality
        if support[0]<.51 or support[1]<.40 or noise>.0105:
            continue
        quad = project(matrix,CORNERS*MARGIN)/[w,h]
        inner = project(matrix,RAYS)/[w,h]
        if (not np.isfinite(quad).all() or quad.min()<-.295 or quad.max()>1.295 or
                inner.min()<-.045 or inner.max()>1.045):
            continue
        score = weight + .30*min(support) - 5*noise - .48*abs(k-1.335)
        if score<.365 or (strongest and score<=strongest[0]):
            continue
        witnesses = sum(_support(im,matrix,k,.033) is not None for im in frames)
        if witnesses<max(2,math.ceil(len(frames)*.40)):
            continue
        strongest = (score, dict(method='button_rings',quad=quad.ravel().round(9).tolist(),
                                 ratio=round(k,5),inner=round(float(support[0]),3),
                                 outer=round(float(support[1]),3),votes=witnesses,
                                 residual=round(noise,5)))
    if strongest:
        return strongest[1]


def follow(gray, matrix, ratio, previous):
    """Track translation and slow scale changes using both physical boundaries."""
    rays = RAYS[::2]
    A = np.column_stack((np.tile(rays,(2,1)),np.repeat([1.,ratio],len(rays))))
    delta = np.array(previous,dtype=float)
    for span in (.058,.027):
        base = matrix @ placement(delta)
        err, strength = _edges(gray,base,ratio,span,rays)
        w = np.sqrt(np.clip((strength.ravel()-8.)/38.,0.,1.))
        if min((strength>10).mean(axis=1))<.32:
            return
        flat = err.ravel()
        for _ in range(3):
            v = np.linalg.lstsq(A*w[:,None],flat*w,rcond=None)[0]
            diff = np.abs(flat-A@v)
            w *= np.minimum(1., max(.009,span*.27)/np.maximum(diff,1e-6))
        inliers = ((strength>10) & (diff.reshape(err.shape)<max(.013,span*.32)))
        if (min(inliers.mean(1))<.29 or
                min((inliers.reshape(2,8,-1).mean(2)>.16).sum(1))<5):
            return
        delta += (1.+delta[2])*v
    if not np.isfinite(delta).all() or np.linalg.norm(delta[:2])>.24 or abs(delta[2])>.12:
        return
    return delta


def placement(delta):
    x,y,s = delta
    return np.float64([[1.+s,0,x],[0,1.+s,y],[0,0,1]])
