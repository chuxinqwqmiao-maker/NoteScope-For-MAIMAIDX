"""Physical maimai button annulus. Geometry only, never judgement evidence.

The two circles are concentric on the cabinet plane. Their image ellipses need
not share a centre after perspective projection. The fit uses the two radial
steps across the plastic keys. For steep guided shots, recurrent display
markers can calibrate the viewing angle; both physical edges are still required.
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


def _support(gray, matrix, ratio, tolerance, *, partial=False):
    err, strength = _edges(gray, matrix, ratio, max(.027, tolerance*1.6))
    mask = (abs(err)<tolerance) & (strength>11.)
    # Both rings need broad coverage including opposite sides. Don't extend a
    # short crescent behind a sleeve into a whole circle.
    groups = mask.reshape(2, 8, -1).mean(2)
    support = mask.mean(1)
    if min(support)<.36 or (mask[0]&mask[1]).mean()<.19:
        return
    for n in np.flatnonzero((groups>.20).sum(1)<5):
        # A corner crop can split two well-observed arcs exactly at sector
        # boundaries. Only retry with a half-sector rotation if MORE than
        # half the entire boundary has been measured (guarantees opposition).
        if not partial or support[n]<=.5:
            return
        rotated = np.roll(mask[n], N//16).reshape(8,-1).mean(1)
        if (rotated>.20).sum()<5:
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


def _without_chords(path):
    """Drop long straight spans from a closed contour (crop edges, sleeves, overlays)."""
    xy = path.reshape(-1,2)
    polygon = cv2.approxPolyDP(path,1.15,True).reshape(-1,2)
    if len(polygon)<4:
        return
    edges = np.roll(polygon,-1,axis=0)-polygon
    lengths = np.linalg.norm(edges,axis=1)
    # With the same polygon tolerance a circle's chord length scales as sqrt(radius).
    long = lengths > max(32.,2.8*math.sqrt(float(np.ptp(xy,axis=0).max())))
    if not long.any() or long.sum()>12:
        return
    keep = np.ones(len(xy),dtype=bool)
    for origin,step,length in zip(polygon[long],edges[long],lengths[long]):
        x,y = (xy-origin).T
        dx,dy = step/length
        along = x*dx+y*dy
        keep &= (along < -1.) | (along > length+1.) | (abs(x*dy-y*dx)>1.8)
    return xy[keep]


def _ellipse_seed(points, size):
    """Fit visible points only. Border pixels close a clipped contour with a fake chord."""
    w, h = size
    xy = points.reshape(-1, 2)
    xy = xy[((xy > 1) & (xy < [w-2, h-2])).all(1)]
    if len(xy) < 75:
        return
    # Keep the pixel-space ellipse, including its unobserved part. The positive
    # symmetric square root undoes tilt without rotating the eight lanes.
    for _ in range(2):
        (x, y), (a, b), degrees = cv2.fitEllipse(xy)
        if (not 0 < x < w or not 0 < y < h or min(a,b) < 72 or
                max(a,b) > min(w,h)*1.95 or min(a,b) < .55*max(a,b)):
            return
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        axes = np.float64([[c,-s],[s,c]])
        basis = (axes * [a*.5,b*.5]) @ axes.T
        unit = (xy-[x,y]) @ np.linalg.inv(basis)
        deviation = np.abs(np.linalg.norm(unit,axis=1)-1.)
        keep = deviation < max(.034, 3./min(a,b))
        if keep.sum() < 70:
            return
        xy = xy[keep]
    # Dense points along one short arc are a poor predictor of the far side.
    angles = np.arctan2(*unit[keep].T) / math.tau
    coverage = np.unique(np.floor(angles*32).astype(int) % 32).size / 32.
    if coverage < .44:
        return
    matrix = np.eye(3)
    matrix[:2,:2], matrix[:2,2] = basis, (x,y)
    return coverage - 3.*float(np.median(deviation[keep])), matrix


def _arc_seeds(gray):
    """Find open arcs even when the original, fully-inscribed circle search found nothing."""
    h,w = gray.shape
    smooth = cv2.GaussianBlur(np.uint8(gray),(5,5),1.1)
    proposals = []
    # Thresholds find dark glass or light plastic. Edge chains also work across
    # uneven cabinet illumination. Never use these contours as proof by themselves.
    levels = [56, 88, 120, 155, 192]
    for level in [*levels,None]:
        if level is None:
            binary = cv2.Canny(smooth,35,95)
        else:
            binary = cv2.threshold(smooth,level,255,cv2.THRESH_BINARY_INV)[1]
            binary = cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        contours = cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[-2]
        for path in sorted(contours,key=len,reverse=True)[:12]:
            if len(path)<85:
                break
            fit = _ellipse_seed(path,(w,h))
            if fit:
                proposals.append(fit)
            if not fit or fit[0]<.80:
                curves = _without_chords(path)
                if curves is not None:
                    cleaned = _ellipse_seed(curves,(w,h))
                    if cleaned:
                        proposals.append(cleaned)
    chosen = []
    for _,seed in sorted(proposals,key=lambda p:-p[0]):
        scale = np.linalg.norm(seed[:2,:2])
        if any(np.linalg.norm(seed-old)<.055*scale for old in chosen):
            continue
        chosen.append(seed)
        if len(chosen)==8:
            break
    return chosen


def _bounds(matrix, size):
    arc = project(matrix,RAYS) / size
    low, high = np.min(arc,axis=0),np.max(arc,axis=0)
    l,t = low.clip(0,1)
    r,b = high.clip(0,1)
    return np.array([l,t,r-l,b-t]), low, high


def _agreement(rect, hint):
    a,b = np.array(rect),np.array(hint)
    shared = np.prod(np.maximum(0.,np.minimum(a[:2]+a[2:],b[:2]+b[2:])-np.maximum(a[:2],b[:2])))
    return shared / max(1.e-8, np.prod(a[2:])+np.prod(b[2:])-shared)


def _hint_seeds(hint,size):
    """The hint is an approximate *visible* box. Try the missing side away from the chord."""
    w,h = size
    x,y,a,b = np.array(hint)*[w,h,w,h]
    if min(a,b)<40:
        return
    for dx,dy in ((0.,0.),(max(0,b*1.10-a),0.),(0.,max(0.,a*.93-b))):
        if dx and min(x,w-x-a)>.10*a or dy and min(y,h-y-b)>.10*b:
            continue
        cx = x+.5*a+(.5 if x>w-x-a else -.5)*dx
        cy = y+.5*b+(.5 if y>h-y-b else -.5)*dy
        yield np.float64([[(a+dx)*.5,0,cx],[0,(b+dy)*.5,cy],[0,0,1]])


def _step_mask(frames, gray, matrix, ratio, span):
    """Require persistent steps at fixed radii, not random local gradient peaks."""
    radii = np.float32([1.,ratio])[:,None]+np.float32([-span,-.027,.027,span])
    points = RAYS[:,None,None,:]*radii[None,:,:,None]
    def step(im):
        values,valid = _sample(im,matrix,points)
        before,after = values[:,:,:2],values[:,:,2:]
        light = after.min(2)-before.max(2)
        dark = before.min(2)-after.max(2)
        return (np.maximum(light,0.)-np.maximum(dark,0.))*valid.all(2),valid.all(2)
    reference,visible = step(gray)
    consistent = np.stack([step(im)[0]*np.sign(reference)>10 for im in frames])
    supported = (abs(reference)>13) & (consistent.mean(0)>=.55)
    return supported.T,visible.T,reference.T


def _stable_steps(frames, gray, matrix, ratio):
    mask,_,_ = _step_mask(frames,gray,matrix,ratio,.052)
    supported = mask.T
    return (supported.mean(0).min()>=.26 and
            np.min((supported.reshape(8,-1,2).mean(1)>.12).sum(0))>=4)


def _activity(frames, matrix, ratio):
    # Measure only visible pixels, independently inside the screen and across
    # the keys. A changing background, film grain or an exposure jump isn't play.
    radii = np.r_[np.linspace(.22,.90,10),np.linspace(1.045,ratio-.045,6)]
    points = RAYS[::2,None,:]*np.float32(radii)[None,:,None]
    values, valid = zip(*(_sample(im,matrix,points) for im in frames))
    mask = valid[0]
    area = np.stack(values)
    def moving(part, threshold):
        data = area[:,:,part][:,mask[:,part]]
        if data.shape[1]<60:
            return 0.
        centered = data - np.median(data,axis=1,keepdims=True)
        if part.start is None:
            # Repeated stills or two alternating frames are not independent observations.
            seen=[]
            for row in centered:
                if all(np.mean(abs(row-prior)>12)>.05 for prior in seen):
                    seen.append(row)
                if len(seen)>=3:
                    break
            if len(seen)<3:
                return 0.
        return float((np.std(centered,axis=0)>threshold).mean())
    return moving(slice(None,10),9.),moving(slice(10,None),5.5)


def _arc_evidence(frames, gray, matrix, k, hint):
    h,w = gray.shape
    size = [w,h]
    rect, low, high = _bounds(matrix,size)
    span = high-low
    # Keep the bounds for the visible ROI separate from the actual projection.
    # Reject off-centre slivers even if an ellipse could pass through their pixels.
    if (min(span*size)<75 or span[1]<.15 or np.min(rect[2:]/span)<2/3 or
            (hint is not None and _agreement(rect,hint)<.53)):
        return
    quad = project(matrix,CORNERS*MARGIN)/size
    if not np.isfinite(quad).all() or quad.min()<-.295 or quad.max()>1.295:
        return
    quality = _support(gray,matrix,k,.020,partial=True)
    if quality is None:
        return
    support,noise,weight = quality
    # More than half the inner contour should normally be measured. When
    # part of it is outside the sensor, require a high fraction of *both*
    # visible arcs plus a tighter fit and stronger temporal agreement.
    sparse = support[0]<.51
    if support[0]<.46 or support[1]<.40 or noise>.0105:
        return
    if sparse:
        _,visible = _sample(gray,matrix,RAYS[:,None,:]*np.float32([1.,k])[None,:,None])
        if (visible[:,0].mean()>.82 or (support<.64*visible.mean(0)).any() or
                noise>.006 or abs(k-1.335)>.09):
            return
    score = weight + .30*min(support) - 5*noise - .48*abs(k-1.335)
    if score<.365:
        return
    motion, outer = _activity(frames,matrix,k)
    if motion<.12 or outer<.055 or not _stable_steps(frames,gray,matrix,k):
        return
    votes = sum(_support(im,matrix,k,.033,partial=True) is not None for im in frames)
    if votes < max(3, math.ceil((.75 if sparse else .5)*len(frames))):
        return
    # The left view shows a margin of plastic. The sampling plane is the
    # full, unpadded inner screen. Do not squash a partial view to fit the frame.
    plane = project(matrix,CORNERS)/size
    if plane.min()<-.295 or plane.max()>1.295:
        return
    center = matrix[:2,2]/size
    view = dict(method='button_rings',quad=quad.ravel().round(9).tolist(),ratio=round(k,5),
                inner=round(float(support[0]),3),outer=round(float(support[1]),3),
                votes=votes,residual=round(noise,5),fit='guided_arcs' if hint is not None else 'arcs',
                center=center.round(7).tolist(),radii=(span/2).round(7).tolist(),
                clipped=bool((low<0).any() or (high>1).any()))
    return score,dict(ring=rect.round(7).tolist(),motion=round(motion,3),outer=round(outer,3),
                      strength=round(float(min(1.,score)),3),physical=view,plane=plane.ravel().round(9).tolist())



def _inner_surface(gray, dots):
    """The plastic ring sits above the display. Fit its own centre and radius
    in the marker plane instead of forcing the measured disks onto the bezel.
    """
    surface = np.array([0.,0.,1.095])
    for span in (.14,.105,.075,.055,.042,.030):
        x,y,r = surface
        matrix = dots @ np.float64([[r,0,x],[0,r,y],[0,0,1]])
        matrix /= matrix[2,2]
        offsets,strength = _edges(gray,matrix,1.34,span)
        keep = (strength[0]>12.) & (abs(offsets[0])<span*.97)
        if keep.mean()<.52:
            return
        design = np.column_stack([RAYS,np.ones(N)])[keep]
        errors = offsets[0,keep]*r
        weight = np.minimum(strength[0,keep]/42.,1.)
        for _ in range(3):
            shift = np.linalg.lstsq(design*weight[:,None],errors*weight,rcond=None)[0]
            weight *= np.minimum(1.,max(.011,.36*span)/np.maximum(abs(design@shift-errors),1e-6))
        surface += shift
        if not 1.025<surface[2]<1.23 or np.linalg.norm(surface[:2])>.15:
            return
    if surface[2]-np.linalg.norm(surface[:2])<.99:
        return
    x,y,r = surface
    matrix = dots @ np.float64([[r,0,x],[0,r,y],[0,0,1]])
    return matrix / matrix[2,2]


def _oblique(frames, gray, hint):
    """Guided only. Severe perspective can hide most of the outside edge.

    Require a recurrent marker grid AND the observed physical edges. The
    projection from the display is only used to sample note evidence.
    """
    import rim_alignment
    measured = rim_alignment.spot_plane(frames,gray,hint)
    if not measured:
        return
    dots,count,error = measured
    matrix = _inner_surface(gray,dots)
    if matrix is None:
        return
    h,w = gray.shape
    rect,low,high = _bounds(matrix,[w,h])
    quad = project(matrix,CORNERS*MARGIN)/[w,h]
    plane = project(dots,CORNERS*1.095)/[w,h]
    coords = np.concatenate([quad,plane])
    if (not np.isfinite(coords).all() or coords.min()<-.295 or coords.max()>1.295
            or np.min(rect[2:]/(high-low))<.87 or _agreement(rect,hint)<.69):
        return
    # A narrow highlight or a bright row of notes must not pass for plastic.
    # Check signed contrast in the same angular bins across independent frames.
    candidates = []
    for k in np.arange(1.24,1.451,.01):
        err,strength = _edges(gray,matrix,k,.045)
        persistent,visible,signed = _step_mask(frames,gray,matrix,k,.058)
        inner = persistent[0] & (strength[0]>11) & (abs(err[0])<.03)
        outer = persistent[1] & (strength[1]>11) & (abs(err[1])<.041)
        if inner.mean()<.58 or (inner & (signed[0]>0)).mean()<.50:
            continue
        if (inner.reshape(8,-1).mean(1)>.22).sum()<6:
            continue
        # A substantial part of the outer ring must actually be off camera.
        # Require several separated supporting segments on the visible part.
        shown = visible[1].mean()
        if (not .28<=shown<.80 or outer.mean()<max(.12,.24*shown)
                or (outer.reshape(8,-1).mean(1)>.15).sum()<3 or
                (outer & inner).mean()<.10):
            continue
        residual = float(np.median(abs(err[0,inner])))
        if residual>.016:
            continue
        value = float(inner.mean()+outer.mean()-.75*abs(k-1.34)-residual)
        candidates.append((value,float(k),inner.mean(),outer.mean(),residual,shown))
    if not candidates:
        return
    _,k,inner,outer,residual,shown = max(candidates)
    motion,keys = _activity(frames,matrix,k)
    if motion<.12 or keys<.055:
        return
    votes = 0
    for im in frames:
        err,strength = _edges(im,matrix,k,.048)
        both = ((strength>11)&(abs(err)<.044)).mean(1)
        votes += int(both[0]>=.45 and both[1]>=.09)
    if votes<max(4,math.ceil(.55*len(frames))):
        return
    view = dict(method='button_rings',quad=quad.ravel().round(9).tolist(),ratio=round(k,5),
                inner=round(float(inner),3),outer=round(float(outer),3),votes=votes,
                residual=round(residual,5),fit='guided_arcs',calibration='fixed_dots',
                markers=count,marker_error_px=round(error,3),outer_visible=round(float(shown),3),
                center=(matrix[:2,2]/[w,h]).round(7).tolist(),radii=((high-low)/2).round(7).tolist(),
                clipped=bool((low<0).any() or (high>1).any()))
    return dict(ring=rect.round(7).tolist(),motion=round(motion,3),outer=round(keys,3),
                strength=round(float(inner),3),physical=view,plane=plane.ravel().round(9).tolist())


def recover(frames, hint=None, *, edge_seed=None):
    """Recover cabinet geometry from incomplete arcs. Hints only propose search areas."""
    if len(frames)<3:
        return []
    gray = np.median(frames,axis=0).astype(np.float32)
    seeds = _arc_seeds(gray)
    # A weak detector box only proposes additional starting positions. It
    # cannot authorize guided calibration, narrow the search or choose a view.
    if edge_seed is not None and hint is None:
        seeds = list(_hint_seeds(edge_seed,gray.shape[::-1])) + seeds
    # The corrected ROI is also the key used after a restart. Measure once
    # more from that key, so re-opening a review reproduces the same matrix.
    for _ in range(3):
        found = _search(frames,gray,seeds,hint)
        if not found and hint is not None:
            steep = _oblique(frames,gray,hint)
            if steep:
                found = [steep]
        if hint is None or len(found)!=1:
            return found
        rect = found[0]['ring']
        if max(abs(a-b) for a,b in zip(rect,hint)) <= .0005:
            found[0]['ring'] = list(hint)
            return found
        hint = rect
    return []


def _search(frames,gray,proposals,hint):
    h,w = gray.shape
    if hint is not None:
        proposals = list(_hint_seeds(hint,(w,h))) + proposals
    trials = []
    for seed in proposals:
        if hint is not None and _agreement(_bounds(seed,[w,h])[0],hint)<.34:
            continue
        for strength,r,k in _seeds(gray,seed)[:4]:
            matrix = seed @ np.diag([r,r,1.])
            trials.append((strength,matrix,k))
    accepted = []
    for _,seed,k in sorted(trials,key=lambda p:-p[0])[:18]:
        if accepted:
            rect,low,high = _bounds(seed,[w,h])
            # Overlap of the visible boxes does not imply equal full circles.
            # Score the extrapolated solution too before merging duplicates.
            clipped = bool((low<0).any() or (high>1).any())
            if any(clipped==other['physical']['clipped'] and
                   _agreement(rect,other['ring'])>.78 for _,other in accepted):
                continue
        refined = _refine(gray,seed,k)
        if refined is None:
            continue
        result = _arc_evidence(frames,gray,*refined,hint)
        if result:
            accepted.append(result)
    found = []
    for _,candidate in sorted(accepted,key=lambda p:-p[0]):
        if not any(_agreement(candidate['ring'],c['ring'])>.7 for c in found):
            found.append(candidate)
    return found


def _display_seeds(gray, prior, ratio):
    if ratio:
        yield prior, ratio
    # A cropped candidate sometimes hugs three sides but misses the
    # fourth. Bracket each axis in either direction, before scoring both
    # concentric arcs. Never change the crop on the strength of a box alone.
    for axis in (0, 1):
        for side in (-1, 1):
            expand = np.eye(3)
            expand[axis,axis] += .15
            expand[axis,2] = side*.15
            for k in (1.335, 1.38):
                yield prior @ expand, k
    ellipses = _arc_seeds(gray)
    for inner in ellipses:
        # To first order the displacement of a projected circle's centre
        # is proportional to radius squared. Use the difference to seed
        # both perspective coefficients, then fit both edges jointly.
        for outer in ellipses:
            k = math.sqrt(np.linalg.det(outer) / np.linalg.det(inner))
            if not LO < k < HI + .05:
                continue
            shift = np.linalg.solve(inner[:2,:2], inner[:2,2] - outer[:2,2]) / (k*k - 1.)
            if np.linalg.norm(shift) > .24:
                continue
            tilt = np.eye(3)
            tilt[2,:2] = tilt[:2,2] = shift
            yield inner @ tilt, min(k, HI)
        # The other edge may be broken into short arcs by hands or cropping.
        yield inner, 1.335
        yield inner @ np.diag([1/1.335, 1/1.335, 1.]), 1.335


def display_fit(frames, prior, ratio, *, retry=None):
    """Retry weak initial probes in different time windows, keeping the same evidence tests."""
    current, score, best = _display_candidate(frames, prior, ratio)
    if (retry is None or current or
            (best and best[1]['inner'] >= .80 and best[1]['outer'] >= .45)):
        return best
    # A sleeve may hide the same sectors throughout one part of the clip.
    # Use at most four additional seeks, reusing samples for the two ends.
    extra = retry()
    if extra:
        for group in (frames + extra, extra, [extra[0], frames[0], extra[1]],
                      [extra[2], frames[-1], extra[3]]):
            verified, strength, candidate = _display_candidate(group, prior, ratio)
            if verified and not candidate:
                return
            if candidate and (best is None or strength > score):
                score, best = strength, candidate
    return best


def _display_candidate(frames, prior, ratio):
    """Verify a rendered close-up independently of note sampling and marker fits.

    Start at both sides of the plastic annulus. With steep perspective the
    screen and outer edge have different apparent centres. A local fit from
    the original box alone can lock onto one side of each and miss the rest.
    """
    size = frames[0].shape[::-1]
    gray = np.median(frames, axis=0).astype(np.uint8)
    hint = _bounds(prior, size)[0]

    def quality(matrix, k):
        evidence = _support(gray, matrix, k, .016)
        if evidence is None:
            return
        (inner, outer), noise, weight = evidence
        if inner < .60 or outer < .40 or noise > .0075:
            return
        # Require sustained, signed steps on separated sectors of both
        # rings. A thin animated lane, glare or a single outline cannot vote.
        if not _stable_steps(frames, gray, matrix, k):
            return
        score = weight + .30 * min(inner, outer) - 5 * noise
        return score, dict(inner=round(float(inner), 3), outer=round(float(outer), 3),
                           residual=round(noise, 5), ratio=round(k, 5))

    current = quality(prior, ratio) if ratio else None
    if current and current[0] >= .90:
        return True, current[0], None
    best = None
    threshold = max(.52, current[0] + .07 if current else 0.)
    # Use contours only to propose starting positions. Verify a complete
    # screen near the original selection, never substitute a second cabinet.
    for seed, initial_ratio in _display_seeds(gray, prior, ratio):
        if _agreement(_bounds(seed, size)[0], hint) < .54:
            continue
        trial = _refine(gray, seed, initial_ratio)
        if trial is None:
            continue
        matrix, k = trial
        rect, low, high = _bounds(matrix, size)
        if low.min() < 0 or high.max() > 1 or _agreement(rect, hint) < .62:
            continue
        result = quality(matrix, k)
        if not result or result[0] <= threshold:
            continue
        # A circle has no preferred orientation. Keep the orthogonal
        # component of the original local map, including video mirrors.
        delta = np.linalg.solve(matrix, prior)
        delta /= delta[2, 2]
        local = delta[:2, :2] - np.outer(delta[:2, 2], delta[2, :2])
        u, _, vt = np.linalg.svd(local)
        aligned = matrix.copy()
        aligned[:, :2] = matrix[:, :2] @ (u @ vt)
        threshold, metrics = result
        best = aligned, metrics
    return bool(current and current[0] >= .60), threshold, best


class CabinetMotion:
    """Track fixed screw heads and seams relative to a single camera frame."""
    def __init__(self, gray, matrix, ratio):
        h, w = gray.shape
        self.factor = min(1., 720/max(h,w))
        self.center = matrix[:2,2] / matrix[2,2]
        self.radius = float(np.median(np.linalg.norm(project(matrix, RAYS)-self.center, axis=1)))
        self.reference = self._small(gray)
        # Exclude the screen and illuminated lips of BOTH contours. Light
        # reflected on a straight edge is not a stationary corner.
        mask = np.zeros_like(self.reference)
        for r, color in ((ratio-.075, 255), (1.075, 0)):
            pts = project(matrix, RAYS*r) * self.factor
            cv2.fillConvexPoly(mask, np.int32(np.rint(pts)), color)
        corners = cv2.goodFeaturesToTrack(self.reference, 48, .015, 8, mask=mask, blockSize=5)
        pts = corners.reshape(-1,2) if corners is not None else np.empty((0,2), np.float32)
        border = np.array(self.reference.shape[::-1])
        pts = pts[((pts>=7)&(pts<border-7)).all(1)]
        strength = cv2.cornerMinEigenVal(self.reference, 5)
        self.points = pts[strength[tuple(np.int32(pts).T[::-1])] > .001]
        self.xy = (self.points/self.factor-self.center) / self.radius
        self.sectors = np.floor(np.arctan2(*self.xy.T) * (4/math.pi)).astype(int) % 8
        self.textured = np.unique(self.sectors).size >= 4

    def _small(self, gray):
        if self.factor == 1.:
            return gray
        return cv2.resize(gray, None, fx=self.factor, fy=self.factor, interpolation=cv2.INTER_AREA)

    def measure(self, gray):
        """Absolute template matches allow recovery after a complete occlusion."""
        image = self._small(gray)
        unit = self.radius*self.factor
        reach = round(.20*unit) + 6
        delta = np.zeros_like(self.points)
        valid = np.zeros(len(delta), bool)
        for i, (x, y) in enumerate(np.int32(self.points)):
            patch = self.reference[y-6:y+7, x-6:x+7]
            l, t = max(0, x-reach), max(0, y-reach)
            area = image[t:y+reach+1, l:x+reach+1]
            scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (a, b) = cv2.minMaxLoc(scores)
            if peak < .82 or not (0 < a < scores.shape[1]-1 and 0 < b < scores.shape[0]-1):
                continue
            low = np.array([scores[b,a-1], scores[b-1,a]])
            high = np.array([scores[b,a+1], scores[b+1,a]])
            sub = .5*(high-low) / np.maximum(2*peak-low-high, 1.e-5)
            delta[i] = (sub + [l+a+6-x, t+b+6-y])/unit
            valid[i] = True
        # Fit translation and zoom in sensor coordinates. Require separated
        # sectors so a single moving sleeve cannot move the entire cabinet.
        for tolerance in (.12, .035, max(.005, .85/unit), max(.004, .65/unit)):
            if np.unique(self.sectors[valid]).size < 3:
                return
            xy = self.xy[valid]
            deviations = xy - xy.mean(0)
            scale = np.sum(deviations * delta[valid]) / np.sum(deviations**2)
            shift = np.median(delta[valid] - scale*xy, axis=0)
            residual = np.linalg.norm(delta - shift - scale*self.xy, axis=1)
            valid &= residual < tolerance
        if (np.unique(self.sectors[valid]).size < 3 or
                np.linalg.norm(shift)>.24 or abs(scale)>.12):
            return
        return np.r_[shift, scale]

    def matrix(self, pose):
        move = placement(pose)
        move[:2,2] = self.radius * pose[:2] - self.center * pose[2]
        return move


def precise_motion(gray, matrix, ratio, guide):
    """On plain plastic follow only unambiguous, coherent dual-edge motion."""
    edge = follow(gray, matrix, ratio, guide)
    if edge is None and np.linalg.norm(guide) > .024:
        edge = follow(gray, matrix, ratio, np.zeros(3))
    if edge is None:
        return
    offset, strength = _edges(gray, matrix @ placement(edge), ratio, .027)
    strong = strength > 15.
    precise = strong & (abs(offset) < .004)
    if min(precise.mean(1)) >= .36 and precise.sum() >= .89*strong.sum():
        return edge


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
